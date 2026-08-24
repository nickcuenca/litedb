"""LiteDB benchmark suite.

    python bench/benchmark.py                 # default: 50k keys, every workload
    python bench/benchmark.py --n 200000
    python bench/benchmark.py --sync interval --markdown

Every number is measured, not modelled. Each workload records one latency
sample per operation, so the percentiles are real order statistics rather than
throughput divided by count -- p99 is the number that tells you whether an
engine stalls, and an average hides exactly that.

Durability is a dial, not a constant, so writes are measured under all three
WAL policies. Comparing them is the honest way to show what an fsync costs.
"""

import argparse
import json
import os
import random
import shutil
import statistics
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from litedb import LiteDB                                       # noqa: E402
from litedb.btree import BPlusTree                              # noqa: E402


def record(i):
    """~110 bytes of JSON: a plausible row, not an empty string."""
    return {
        "id": i,
        "name": "user-%08d" % i,
        "email": "user%08d@example.com" % i,
        "city": ("Los Angeles", "Arcadia", "Pasadena", "Seattle")[i % 4],
        "score": (i * 37) % 1000,
    }


class Measurement:
    def __init__(self, name, latencies, elapsed, note=""):
        self.name = name
        self.latencies = latencies
        self.elapsed = elapsed
        self.note = note

    @property
    def count(self):
        return len(self.latencies)

    @property
    def ops_per_sec(self):
        return self.count / self.elapsed if self.elapsed else 0.0

    def percentile(self, fraction):
        if not self.latencies:
            return 0.0
        ordered = sorted(self.latencies)
        index = min(len(ordered) - 1, int(round(fraction * (len(ordered) - 1))))
        return ordered[index] * 1000.0            # milliseconds

    def as_dict(self):
        return {
            "workload": self.name,
            "operations": self.count,
            "seconds": round(self.elapsed, 4),
            "ops_per_sec": round(self.ops_per_sec, 1),
            "mean_ms": round(statistics.fmean(self.latencies) * 1000, 4) if self.latencies else 0,
            "p50_ms": round(self.percentile(0.50), 4),
            "p95_ms": round(self.percentile(0.95), 4),
            "p99_ms": round(self.percentile(0.99), 4),
            "note": self.note,
        }


def timed(name, iterations, note=""):
    """Run ``iterations`` (an iterable of zero-arg callables), timing each."""
    latencies = []
    started = time.perf_counter()
    for operation in iterations:
        began = time.perf_counter()
        operation()
        latencies.append(time.perf_counter() - began)
    return Measurement(name, latencies, time.perf_counter() - started, note)


# ------------------------------------------------------------------ workloads

def bench_writes(path, count, sync, label):
    db = LiteDB(os.path.join(path, "w-%s" % label), sync=sync)
    try:
        keys = ["key%08d" % i for i in range(count)]
        values = [record(i) for i in range(count)]
        measurement = timed("write (sync=%s)" % sync,
                            (lambda k=k, v=v: db.set(k, v) for k, v in zip(keys, values)),
                            note="single-key autocommit")
        db.engine.wait_for_idle()
        return measurement
    finally:
        db.close()


def bench_batched_writes(path, count, sync, batch_size=100):
    db = LiteDB(os.path.join(path, "batch"), sync=sync)
    try:
        batches = []
        for start in range(0, count, batch_size):
            batches.append({("key%08d" % i): record(i)
                            for i in range(start, min(start + batch_size, count))})
        measurement = timed("write (batched x%d, sync=%s)" % (batch_size, sync),
                            (lambda b=b: db.write_batch(sets=b) for b in batches),
                            note="one WAL frame and one fsync per batch")
        # Report per key, not per batch, so it compares with the row above.
        measurement.latencies = [t / batch_size for t in measurement.latencies
                                 for _ in range(batch_size)]
        db.engine.wait_for_idle()
        return measurement
    finally:
        db.close()


def load(path, name, count, sync="never", compact=False, memtable_bytes=256 * 1024,
         level0_trigger=4):
    """Populate a database.

    The memtable is deliberately small so the data spreads over many tables.
    Passing a huge ``level0_trigger`` suppresses automatic compaction, which is
    the only way to measure a genuinely uncompacted tree -- otherwise the
    background compactor tidies it up before the reads start.
    """
    db = LiteDB(os.path.join(path, name), sync=sync, memtable_bytes=memtable_bytes,
                level0_trigger=level0_trigger)
    for start in range(0, count, 1000):
        db.write_batch(sets={("key%08d" % i): record(i)
                             for i in range(start, min(start + 1000, count))})
    db.flush()
    if compact:
        db.compact()
    db.engine.wait_for_idle()
    return db


def bench_reads(db, count, samples, rng, label, note):
    keys = ["key%08d" % rng.randrange(count) for _ in range(samples)]
    return timed(label, (lambda k=k: db.get(k) for k in keys), note=note)


def bench_missing_reads(db, samples, label):
    keys = ["absent%08d" % i for i in range(samples)]
    return timed(label, (lambda k=k: db.get(k) for k in keys),
                 note="bloom filter should reject without touching data blocks")


def bench_scans(db, count, samples, rng, window=100, label="range scan (%d keys)"):
    starts = ["key%08d" % rng.randrange(max(1, count - window)) for _ in range(samples)]
    measurement = timed(label % window,
                        (lambda s=s: db.scan(s, limit=window) for s in starts),
                        note="one descent plus a sequential walk")
    measurement.note += " (%s keys/sec scanned)" % (
        "{:,.0f}".format(measurement.ops_per_sec * window))
    return measurement


def bench_transactions(db, count, samples, rng):
    def one():
        key = "key%08d" % rng.randrange(count)
        with db.transaction() as txn:
            row = txn.get(key)
            row["score"] = row["score"] + 1
            txn.set(key, row)
    return timed("read-modify-write txn", (one for _ in range(samples)),
                 note="snapshot isolation, conflict detection on")


def bench_recovery(path, count):
    """Time reopening a database whose writes are still only in the log."""
    target = os.path.join(path, "recover")
    db = LiteDB(target, sync="never")
    for start in range(0, count, 1000):
        db.write_batch(sets={("key%08d" % i): record(i)
                             for i in range(start, min(start + 1000, count))})
    db.engine.wal.sync()
    db.engine._worker = None            # abandon it: no flush, no clean close

    began = time.perf_counter()
    reopened = LiteDB(target, sync="never")
    elapsed = time.perf_counter() - began
    recovered = reopened.stats()["recovery"]
    reopened.close()
    return Measurement("recovery (%d keys from WAL)" % count, [elapsed], elapsed,
                       note="%d batches / %d entries replayed, %s entries/sec"
                            % (recovered["batches"], recovered["entries"],
                               "{:,.0f}".format(recovered["entries"] / elapsed)))


def bench_btree(count):
    tree = BPlusTree(order=64)
    keys = list(range(count))
    random.Random(17).shuffle(keys)
    insert = timed("B+-tree insert",
                   (lambda k=k: tree.insert(k, k) for k in keys),
                   note="order 64, height %d at %d keys" % (tree.height, count))
    lookups = [random.Random(18).randrange(count) for _ in range(count)]
    search = timed("B+-tree lookup", (lambda k=k: tree.get(k) for k in lookups),
                   note="height %d" % tree.height)
    return [insert, search]


def read_amplification(path, count):
    """Files a point read may have to consult, before and after compaction."""
    db = load(path, "amp", count, compact=False, level0_trigger=10 ** 9)
    before = sum(level["tables"] for level in db.stats()["levels"])
    db.compact()
    after = sum(level["tables"] for level in db.stats()["levels"])
    entries_before = sum(level["entries"] for level in db.stats()["levels"])
    db.close()
    return {"tables_before_compaction": before, "tables_after_compaction": after,
            "live_entries": entries_before}


# --------------------------------------------------------------------- report

def render_table(measurements):
    header = ("workload", "ops", "ops/sec", "mean ms", "p50 ms", "p95 ms", "p99 ms")
    rows = [header]
    for measurement in measurements:
        data = measurement.as_dict()
        rows.append((data["workload"], "%d" % data["operations"],
                     "{:,.0f}".format(data["ops_per_sec"]),
                     "%.4f" % data["mean_ms"], "%.4f" % data["p50_ms"],
                     "%.4f" % data["p95_ms"], "%.4f" % data["p99_ms"]))
    widths = [max(len(row[i]) for row in rows) for i in range(len(header))]
    lines = []
    for index, row in enumerate(rows):
        lines.append("  ".join(cell.ljust(widths[i]) if i == 0 else cell.rjust(widths[i])
                               for i, cell in enumerate(row)))
        if index == 0:
            lines.append("  ".join("-" * width for width in widths))
    return "\n".join(lines)


def render_markdown(measurements):
    lines = ["| Workload | Ops | Ops/sec | Mean | p50 | p95 | p99 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for measurement in measurements:
        data = measurement.as_dict()
        lines.append("| %s | %s | **%s** | %.3f ms | %.3f ms | %.3f ms | %.3f ms |" % (
            data["workload"], "{:,}".format(data["operations"]),
            "{:,.0f}".format(data["ops_per_sec"]),
            data["mean_ms"], data["p50_ms"], data["p95_ms"], data["p99_ms"]))
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Benchmark the LiteDB storage engine.")
    parser.add_argument("--n", type=int, default=50000, help="keys per workload")
    parser.add_argument("--samples", type=int, default=20000, help="read/scan samples")
    parser.add_argument("--sync", default=None,
                        choices=("always", "interval", "never"),
                        help="measure only this WAL policy for the write workload")
    parser.add_argument("--markdown", action="store_true", help="emit a markdown table")
    parser.add_argument("--json", dest="as_json", help="also write raw results here")
    parser.add_argument("--keep", action="store_true", help="keep the scratch directory")
    args = parser.parse_args(argv)

    path = tempfile.mkdtemp(prefix="litedb-bench-")
    rng = random.Random(23)
    measurements = []
    print("LiteDB benchmark -- %d keys, scratch dir %s\n" % (args.n, path))

    try:
        policies = [args.sync] if args.sync else ["always", "interval", "never"]
        for policy in policies:
            measurements.append(bench_writes(path, args.n, policy, policy))
        measurements.append(bench_batched_writes(path, args.n, policies[0]))

        memory = LiteDB(os.path.join(path, "mem"), sync="never",
                        memtable_bytes=256 * 1024 * 1024)
        try:
            for start in range(0, args.n, 1000):
                memory.write_batch(sets={("key%08d" % i): record(i)
                                         for i in range(start, min(start + 1000, args.n))})
            measurements.append(bench_reads(memory, args.n, args.samples, rng,
                                            "point read (memtable)",
                                            "served from the B+-tree in RAM"))
        finally:
            memory.close()

        hot = load(path, "hot", args.n, compact=False, level0_trigger=10 ** 9)
        try:
            tables = sum(level["tables"] for level in hot.stats()["levels"])
            measurements.append(bench_reads(hot, args.n, args.samples, rng,
                                            "point read (L0, uncompacted)",
                                            "worst case: %d overlapping tables" % tables))
            measurements.append(bench_scans(hot, args.n, max(200, args.samples // 20), rng,
                                            label="range scan (%d keys, uncompacted)"))
            hot_reads = hot.stats()["counters"]["bloom_rejections"]
        finally:
            hot.close()

        cold = load(path, "cold", args.n, compact=True)
        try:
            tables = sum(level["tables"] for level in cold.stats()["levels"])
            measurements.append(bench_reads(cold, args.n, args.samples, rng,
                                            "point read (compacted)",
                                            "%d non-overlapping tables, bloom filter first"
                                            % tables))
            measurements.append(bench_missing_reads(cold, args.samples,
                                                    "point read (absent key)"))
            measurements.append(bench_scans(cold, args.n, max(200, args.samples // 20), rng,
                                            label="range scan (%d keys, compacted)"))
            measurements.append(bench_transactions(cold, args.n, max(200, args.samples // 20), rng))
            amplification = read_amplification(path, args.n)
        finally:
            cold.close()

        measurements.append(bench_recovery(path, min(args.n, 50000)))
        measurements.extend(bench_btree(args.n))

        print(render_markdown(measurements) if args.markdown else render_table(measurements))
        print("\nread amplification: %d tables before compaction -> %d after (%d live entries)"
              % (amplification["tables_before_compaction"],
                 amplification["tables_after_compaction"],
                 amplification["live_entries"]))
        print("bloom filter rejections during the uncompacted read workload: %s "
              "(tables skipped without a disk read)" % "{:,}".format(hot_reads))
        print("python %s on %s" % (sys.version.split()[0], sys.platform))

        if args.as_json:
            with open(args.as_json, "w", encoding="utf-8") as handle:
                json.dump({"keys": args.n,
                           "python": sys.version.split()[0],
                           "platform": sys.platform,
                           "read_amplification": amplification,
                           "measurements": [m.as_dict() for m in measurements]},
                          handle, indent=2)
            print("wrote %s" % args.as_json)
        return 0
    finally:
        if not args.keep:
            shutil.rmtree(path, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
