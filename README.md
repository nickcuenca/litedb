# LiteDB

[![tests](https://github.com/nickcuenca/litedb/actions/workflows/ci.yml/badge.svg)](https://github.com/nickcuenca/litedb/actions/workflows/ci.yml)
[![python](https://img.shields.io/badge/python-3.9%20%7C%203.10%20%7C%203.11%20%7C%203.12-blue)](https://github.com/nickcuenca/litedb)
[![license](https://img.shields.io/badge/license-MIT-green)](LICENSE)

A storage engine written from scratch in Python — B+-tree index, write-ahead log,
LSM tree with leveled compaction, MVCC snapshot isolation, and a small SQL-like
query language. **No external dependencies. Standard library only.**

```python
from litedb import LiteDB

db = LiteDB("mydb")
db.set("user:1", {"name": "Nick", "role": "swe"})
db.get("user:1")                      # {'name': 'Nick', 'role': 'swe'}
db.prefix("user:")                    # ordered range scan

with db.transaction() as txn:         # snapshot isolation, first-committer-wins
    txn.set("balance", txn.get("balance", 0) + 10)
```

## Why

Most engineers use a database without knowing what happens between `INSERT` and
the disk. LiteDB is my attempt to find out by building one: every layer that a
real engine has, implemented rather than imported, and tested against the
failures those layers exist to survive — power loss mid-write, torn records,
concurrent readers racing a compactor, two transactions writing the same key.

## What's in it

| Layer | Module | What it does |
|---|---|---|
| Query | [`sql.py`](litedb/sql.py) | Hand-written tokeniser + recursive-descent parser for LiteQL |
| API | [`db.py`](litedb/db.py) | Key/value access, batches, transactions, snapshots, import/export |
| MVCC | [`mvcc.py`](litedb/mvcc.py) | Snapshots, transactions, conflict detection, GC watermark |
| Engine | [`lsm.py`](litedb/lsm.py) | Memtable → L0 → leveled compaction, manifest, recovery |
| Storage | [`sstable.py`](litedb/sstable.py) | Immutable sorted tables, bloom filter, sparse index, k-way merge |
| Durability | [`wal.py`](litedb/wal.py) | Checksummed append-only log, segment rotation, torn-tail recovery |
| Index | [`btree.py`](litedb/btree.py) | B+-tree with node splitting, merging and sibling borrowing |
| Buffer | [`memtable.py`](litedb/memtable.py) | The write buffer, indexed by the B+-tree |
| Encoding | [`codec.py`](litedb/codec.py) | LEB128 varints, length-prefixed blobs, entry/batch framing |

## How a write works

```
db.set(k, v)
   │
   ├─ 1. encode         key → bytes, value → JSON bytes
   ├─ 2. sequence       one monotonic number per transaction
   ├─ 3. WAL frame      crc32 + length + the whole batch, then fsync   ← durable here
   ├─ 4. memtable       insert (key, -seq) into the B+-tree
   └─ 5. publish        bump last_sequence; the write is now visible

   ... later, off the critical path ...
       memtable fills → frozen → flushed to an L0 SSTable → WAL segment dropped
       L0 fills       → compacted into L1, dropping shadowed versions
```

The mutation is acknowledged the moment step 3 completes. Everything after it is
rebuildable from the log, which is why a crash costs nothing that was
acknowledged.

## How a read works

A read at sequence *s* walks the levels newest-first and stops at the first
version it can see:

```
active memtable → frozen memtables → L0 tables (newest first) → L1 → L2 → ...
```

Two structures keep this from turning into a file-by-file search:

- **Bloom filter** — each table answers "definitely not here" in one hash, so a
  miss usually costs zero disk reads. In the benchmark below, an uncompacted
  25-table tree rejected **237,364** tables this way during 20,000 reads.
- **Sparse index** — held in memory, it narrows a hit to one block, so a hit is
  one seek plus a short scan instead of a search over the whole file.

A tombstone counts as an answer, not a miss — that is what makes a delete
shadow an older value living in a deeper level.

## Design decisions worth defending

**One WAL frame per transaction.** The checksum covers an entire commit batch,
so a torn write loses the whole transaction rather than half of it. There is no
state in which two of three keys survived a crash — [tested here](tests/test_recovery.py).

**Recovery trusts a prefix, not a file.** Replay stops at the first frame that
fails its CRC. Trusting bytes past a checksum failure would be worse than losing
them, so the tail is truncated and the log becomes appendable again.

**MVCC via sequence numbers, not version chains.** Entries are keyed by
`(key, -sequence)`. All versions of a key are therefore adjacent and sorted
newest-first, so "read at snapshot *s*" is a single descent followed by taking
the first entry with `seq <= s`. The same key layout gives the SSTable writer
and the compaction merge exactly the order they need — one design choice paying
for three features.

**Readers never block writers.** Writers serialise on a short commit latch that
holds the WAL append and its fsync. Readers never touch that latch: they pin an
immutable `Version` by refcount and read SSTables with no lock at all. A
compaction can retire files underneath a running reader, and the files are only
unlinked once the last version referencing them is released.

**Compaction installs atomically.** New tables are written, then the manifest is
replaced with a temp-file-plus-rename. A crash mid-compaction leaves an orphan
file that the next startup sweeps, because a table the manifest does not name is
unreachable by definition.

## Benchmarks

50,000 records (~110 bytes of JSON each), Python 3.10.11, Windows 11, consumer
NVMe SSD. Reproduce with `python bench/benchmark.py --n 50000`. Percentiles are
real order statistics over per-operation samples, not throughput divided by count.

| Workload | Ops/sec | p50 | p95 | p99 |
|---|---:|---:|---:|---:|
| Write, fsync per commit (`sync=always`) | 2,343 | 0.410 ms | 0.534 ms | 0.625 ms |
| Write, batched ×100, fsync per batch | 80,365 | 0.011 ms | 0.019 ms | 0.023 ms |
| Write, OS-buffered (`sync=never`) | 82,517 | 0.008 ms | 0.013 ms | 0.054 ms |
| Point read, memtable | 206,104 | 0.004 ms | 0.007 ms | 0.008 ms |
| Point read, compacted tables | 22,423 | 0.042 ms | 0.078 ms | 0.104 ms |
| Point read, absent key (bloom filter) | 360,201 | 0.002 ms | 0.004 ms | 0.005 ms |
| Range scan, 100 keys (compacted) | 2,388 | 0.397 ms | 0.569 ms | 0.672 ms |
| Read-modify-write transaction | 8,682 | 0.108 ms | 0.185 ms | 0.262 ms |
| B+-tree insert (in-memory, order 64) | 697,512 | 0.001 ms | 0.002 ms | 0.003 ms |
| B+-tree lookup (in-memory, order 64) | 1,532,065 | 0.000 ms | 0.001 ms | 0.001 ms |

Recovery of 50,000 keys from the log: **~170 ms** (≈290,000 entries/sec).

**What the numbers say.** An fsync costs about 0.4 ms, so durable single-key
writes cap out near 2.3K/sec — batching amortises that flush across 100 keys and
buys a **34× improvement** at the same durability level. Compaction is worth
**2.5× on range scans** (25 tables → 3), but barely moves point reads, because
the bloom filter was already rejecting the irrelevant tables without touching
them. That asymmetry is the clearest thing the benchmark taught me: read
amplification hurts scans far more than it hurts point lookups.

## Tests

**234 tests, no test dependencies.**

```bash
python tests/run_tests.py          # stdlib runner, no install needed
pytest -q                          # same suite, if you have pytest
```

| Area | What is covered |
|---|---|
| B+-tree | Every invariant re-validated after every insert and delete, across orders 3–64 |
| Codec | Round-trips, truncation, corrupt framing, `None` vs tombstone |
| WAL | Segment lifecycle, torn tails, bit flips, missing magic, oversized frames |
| SSTable | Bloom accuracy, sparse-index lookups, values spanning read chunks, k-way merge |
| LSM | Flush, compaction, version GC, tombstone dropping, manifest reload, orphan sweep |
| MVCC | Snapshot stability, isolation, first-committer-wins, GC watermark |
| Recovery | Real process kills — `os._exit` and `Process.kill()` |
| Concurrency | Readers vs compactor, parallel writers, mixed workloads |
| LiteQL | Tokeniser, parser errors, every statement, REPL behaviour |

The crash tests kill an actual child process. An in-process "simulated crash"
still runs `finally` blocks and flushes buffered files, so it proves almost
nothing; `os._exit` proves that whatever comes back was made durable by the log.

## LiteQL

```sql
SET user:1 = {"name": "Nick", "role": "swe"}
GET user:1
SCAN PREFIX user: LIMIT 10
SCAN FROM user:1 TO user:9
COUNT PREFIX user:
DELETE user:1
BEGIN / COMMIT / ROLLBACK
FLUSH / COMPACT / STATS
```

```bash
python -m litedb mydb                          # REPL (transactions span prompts)
python -m litedb mydb "SCAN PREFIX user:"      # one statement
python -m litedb mydb --stats
```

## Install

There is nothing to install — clone it and import it, since the engine uses only
the standard library. For a `litedb` command on your PATH:

```bash
pip install -e .
```

## Layout

```
litedb/                the engine, one module per layer
tests/                 234 tests + a stdlib runner + the crash-test child process
bench/                 benchmark suite and its most recent results.json
.github/workflows/     CI: the suite on Linux and Windows, Python 3.9-3.12
```

CI runs the tests on both Linux and Windows, because file deletion and process
termination differ between them and the crash tests depend on both.

## Limitations

Honest about what this is not: single-process (no network protocol or client
library), values are JSON so there is no schema or secondary index, compaction
runs on one background thread, and the write path is bounded by Python — the
architecture matters here, not the constant factor. Snapshot isolation is
implemented; serialisable isolation is not.

## Roadmap

- [x] Phase 1 — key-value store with JSON persistence
- [x] Phase 2 — B+-tree index with splitting, merging and range scans
- [x] Phase 3 — write-ahead log with checksums and crash recovery
- [x] Phase 4 — LSM tree: memtable, SSTables, leveled compaction
- [x] Phase 5 — MVCC snapshots, transactions, conflict detection
- [x] Phase 6 — LiteQL query language and CLI
- [ ] Phase 7 — secondary indexes and a network protocol
