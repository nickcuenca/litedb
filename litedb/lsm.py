"""The LSM storage engine: memtable, levels, compaction, recovery.

Shape of a write::

    commit -> WAL frame (fsync) -> memtable -> [freeze] -> L0 SSTable -> compaction

Nothing is ever updated in place. That is what makes writes sequential -- the
only random-access structure is the memtable, which lives in RAM -- and it is
also what makes MVCC nearly free, since older versions are simply entries that
a newer sequence number has moved in front of.

Shape of a read at sequence *s*: active memtable, then frozen memtables newest
first, then L0 tables newest first, then one table per level below. The first
version with ``seq <= s`` wins, and a tombstone counts as a win -- it means
"deleted", not "keep looking".

Concurrency
-----------

* ``_commit_lock`` serialises writers. The WAL append and its fsync happen
  under this lock and *only* this lock.
* ``_lock`` guards the mutable index state -- active memtable, the frozen
  queue, the current version pointer. Both readers and writers take it, but
  only for pointer swaps and a memtable probe, never across I/O.
* SSTables are immutable, so reads of them need no lock at all. A reader pins
  a :class:`Version` by refcount; compaction may retire tables underneath it,
  and the files are only unlinked once the last reader holding them is gone.

Nobody waits on disk while holding a lock a reader needs, which is what makes
"concurrent reads without blocking writes" true rather than aspirational.
"""

import json
import os
import threading
import time

from .codec import NOT_FOUND, decode_value
from .memtable import Memtable
from .mvcc import ConflictError, Snapshot, SnapshotRegistry, Transaction
from .sstable import SSTable, SSTableWriter, merge_sorted
from .wal import RecoveryReport, WriteAheadLog

MANIFEST = "MANIFEST"
MANIFEST_TMP = "MANIFEST.tmp"
MAX_LEVELS = 7


class Options:
    """Tuning knobs. The defaults suit a laptop; the tests shrink them hard so
    that flushes and compactions happen after a handful of keys."""

    def __init__(self, memtable_bytes=4 * 1024 * 1024, target_file_bytes=2 * 1024 * 1024,
                 level0_trigger=4, base_level_bytes=8 * 1024 * 1024, level_multiplier=10,
                 btree_order=64, block_interval=32, bloom_fp_rate=0.01,
                 sync="always", sync_interval_ms=20, background_compaction=True):
        self.memtable_bytes = memtable_bytes
        self.target_file_bytes = target_file_bytes
        self.level0_trigger = level0_trigger
        self.base_level_bytes = base_level_bytes
        self.level_multiplier = level_multiplier
        self.btree_order = btree_order
        self.block_interval = block_interval
        self.bloom_fp_rate = bloom_fp_rate
        self.sync = sync
        self.sync_interval_ms = sync_interval_ms
        self.background_compaction = background_compaction

    def level_budget(self, level):
        if level <= 0:
            return 0
        return self.base_level_bytes * (self.level_multiplier ** (level - 1))


class Version:
    """An immutable view of which tables live at which level.

    Installing a compaction result means publishing a new Version, never
    editing one. Readers hold a reference to whichever Version was current when
    they started, so they keep seeing a consistent tree even as files are
    replaced beneath them.
    """

    __slots__ = ("levels", "refs")

    def __init__(self, levels):
        self.levels = levels            # list[list[SSTable]]
        self.refs = 0

    def tables(self):
        for level in self.levels:
            for table in level:
                yield table

    def level_bytes(self, level):
        if level >= len(self.levels):
            return 0
        return sum(table.size_bytes for table in self.levels[level])

    def clone(self):
        return Version([list(level) for level in self.levels])


class LSMEngine:
    """Log-structured merge tree with a write-ahead log and MVCC reads."""

    def __init__(self, directory, options=None):
        self.dir = directory
        self.options = options or Options()
        os.makedirs(self.dir, exist_ok=True)

        self._lock = threading.RLock()
        self._commit_lock = threading.Lock()
        self._cond = threading.Condition(self._lock)

        self._mem = Memtable(order=self.options.btree_order)
        self._immutables = []               # [(memtable, sealed wal segment id)]
        self._version = Version([[] for _ in range(MAX_LEVELS)])
        self._version.refs = 1
        self._live_versions = [self._version]
        self._pending_delete = []

        self._next_seq = 1
        self._last_seq = 0
        self._next_file = 1
        self._manifest_seq = 0
        self.snapshots = SnapshotRegistry()

        self.stats_counters = {
            "writes": 0, "reads": 0, "conflicts": 0, "flushes": 0,
            "compactions": 0, "bytes_compacted": 0, "versions_dropped": 0,
            "tombstones_dropped": 0, "bloom_rejections": 0,
        }

        self.wal = WriteAheadLog(self.dir, sync=self.options.sync,
                                 sync_interval_ms=self.options.sync_interval_ms)
        self.recovery = RecoveryReport()
        self._load_manifest()
        self._recover()

        self._closing = False
        self._bg_error = None
        self._bg_busy = False
        self._worker = None
        if self.options.background_compaction:
            self._worker = threading.Thread(target=self._background_loop,
                                            name="litedb-compactor", daemon=True)
            self._worker.start()
        self._maybe_schedule()

    # ------------------------------------------------------------- durability

    def _manifest_path(self):
        return os.path.join(self.dir, MANIFEST)

    def _load_manifest(self):
        path = self._manifest_path()
        if not os.path.exists(path):
            return
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        self._next_file = data.get("next_file", 1)
        self._last_seq = data.get("last_sequence", 0)
        self._next_seq = self._last_seq + 1
        self._manifest_seq = data.get("manifest_seq", 0)

        levels = [[] for _ in range(MAX_LEVELS)]
        referenced = set()
        for level, names in enumerate(data.get("levels", [])):
            for name in names:
                table_path = os.path.join(self.dir, name)
                if not os.path.exists(table_path):
                    raise IOError("manifest references missing table %s" % name)
                levels[level].append(SSTable(table_path))
                referenced.add(name)
        for level in range(1, MAX_LEVELS):
            levels[level].sort(key=lambda t: t.min_key or b"")
        self._version = Version(levels)
        self._version.refs = 1
        self._live_versions = [self._version]

        # A table on disk that the manifest does not name is the debris of a
        # flush or compaction that crashed before its atomic install. It is
        # unreachable by definition, so it goes.
        for name in os.listdir(self.dir):
            if name.endswith(".sst") and name not in referenced:
                try:
                    os.remove(os.path.join(self.dir, name))
                except OSError:
                    pass

    def _save_manifest(self):
        """Publish the level layout atomically: temp file, fsync, rename."""
        with self._lock:
            self._manifest_seq += 1
            payload = {
                "version": 1,
                "manifest_seq": self._manifest_seq,
                "next_file": self._next_file,
                "last_sequence": self._last_seq,
                "levels": [[os.path.basename(t.path) for t in level]
                           for level in self._version.levels],
            }
        tmp = os.path.join(self.dir, MANIFEST_TMP)
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, self._manifest_path())

    def _recover(self):
        """Rebuild the memtable from whatever the log still holds.

        WAL segments are only deleted once their contents are durable in an
        SSTable, so replaying every surviving frame restores exactly the writes
        that the manifest does not already account for.
        """
        replayed = 0
        for commit_seq, entries in self.wal.replay(self.recovery):
            for key, value, seq in entries:
                self._mem.add(key, value, seq)
                self._last_seq = max(self._last_seq, seq)
            replayed += 1
        self._next_seq = self._last_seq + 1
        if not self.recovery.clean:
            # Drop the unreadable tail so the log is appendable again.
            self.recovery.truncated_bytes = self.wal.truncate_corruption()
        self.recovery.replayed_batches = replayed
        return self.recovery

    # ------------------------------------------------------------ write path

    def commit_transaction(self, txn):
        """Commit an explicit transaction, checking for write-write races."""
        return self._commit(txn.writes, txn if txn.detect_conflicts else None)

    def apply(self, writes):
        """Autocommit path for single-statement writes: one key, one sequence,
        one log frame, no conflict check (there is no snapshot to conflict with)."""
        return self._commit(writes, None)

    def _commit(self, writes, conflict_txn):
        """Assign a sequence, log it, apply it. The only mutation entry point."""
        with self._commit_lock:
            if conflict_txn is not None:
                self._detect_conflicts(conflict_txn)

            seq = self._next_seq
            self._next_seq += 1
            entries = [(key, writes[key], seq) for key in sorted(writes)]

            # Durability point: past this line the transaction survives a crash.
            self.wal.append(seq, entries)

            with self._lock:
                for key, value, entry_seq in entries:
                    self._mem.add(key, value, entry_seq)
                self._last_seq = seq        # publishes the writes to readers
                self.stats_counters["writes"] += len(entries)
                needs_freeze = self._mem.size_bytes >= self.options.memtable_bytes
            if needs_freeze:
                self._freeze_memtable()
            return seq

    def _detect_conflicts(self, txn):
        """First-committer-wins: reject if any written key moved since the snapshot."""
        for key in txn.writes:
            found = self._lookup(key, None)
            if found is not NOT_FOUND and found[1] > txn.read_seq:
                self.stats_counters["conflicts"] += 1
                raise ConflictError(
                    "key %r was modified at sequence %d, after this transaction's "
                    "snapshot at %d" % (key, found[1], txn.read_seq))

    def _freeze_memtable(self):
        """Seal the active memtable and the log segment describing it."""
        with self._lock:
            if self._mem.entries == 0:
                return
            sealed_segment = self.wal.rotate()
            self._immutables.append((self._mem, sealed_segment))
            self._mem = Memtable(order=self.options.btree_order)
        self._maybe_schedule()

    # ------------------------------------------------------------- read path

    def _pin(self):
        """Grab a refcounted handle on the current level layout."""
        with self._lock:
            version = self._version
            version.refs += 1
            return version

    def _unpin(self, version):
        with self._lock:
            version.refs -= 1
            if version.refs <= 0 and version is not self._version:
                if version in self._live_versions:
                    self._live_versions.remove(version)
                self._collect_garbage()

    def _collect_garbage(self):
        """Delete retired tables no live version references any more."""
        live = set()
        for version in self._live_versions + [self._version]:
            for table in version.tables():
                live.add(table.path)
        still_pending = []
        for table in self._pending_delete:
            if table.path in live:
                still_pending.append(table)
                continue
            try:
                table.close()
                os.remove(table.path)
            except OSError:
                still_pending.append(table)     # Windows may hold it briefly
        self._pending_delete = still_pending

    def _lookup(self, key, seq):
        """Newest ``(value, seq)`` visible at ``seq``, or ``NOT_FOUND``.

        A tombstone is returned as ``(None, seq)``: it is an answer, not a miss.
        """
        with self._lock:
            found = self._mem.get(key, seq)
            if found is None:
                for memtable, _ in reversed(self._immutables):
                    found = memtable.get(key, seq)
                    if found is not None:
                        break
            version = self._version
            version.refs += 1
        if found is not None:
            self._unpin(version)
            return found

        try:
            for table in reversed(version.levels[0]):       # newest L0 table first
                if not table.may_contain(key):
                    # The whole point of the filter: an L0 tree can be dozens
                    # of tables deep and a miss still costs no disk read.
                    self.stats_counters["bloom_rejections"] += 1
                    continue
                found = table.get(key, seq)
                if found is not None:
                    return found
            for level in range(1, len(version.levels)):
                table = self._find_table(version.levels[level], key)
                if table is None:
                    continue
                if not table.may_contain(key):
                    self.stats_counters["bloom_rejections"] += 1
                    continue
                found = table.get(key, seq)
                if found is not None:
                    return found
            return NOT_FOUND
        finally:
            self._unpin(version)

    @staticmethod
    def _find_table(tables, key):
        """Binary search a sorted, non-overlapping level for the table owning ``key``."""
        lo, hi = 0, len(tables)
        while lo < hi:
            mid = (lo + hi) // 2
            if tables[mid].max_key is not None and tables[mid].max_key < key:
                lo = mid + 1
            else:
                hi = mid
        if lo < len(tables) and tables[lo].min_key is not None and tables[lo].min_key <= key:
            return tables[lo]
        return None

    def get(self, key, seq=None):
        """Decoded value for ``key``, or ``NOT_FOUND``."""
        self.stats_counters["reads"] += 1
        found = self._lookup(key, seq)
        if found is NOT_FOUND or found[0] is None:
            return NOT_FOUND
        return decode_value(found[0])

    @staticmethod
    def decode_stored(raw):
        """Turn a stored blob into a user value; a tombstone reads as a miss."""
        return NOT_FOUND if raw is None else decode_value(raw)

    def newest_seq(self, key):
        found = self._lookup(key, None)
        return None if found is NOT_FOUND else found[1]

    def scan(self, start=None, end=None, limit=None, seq=None):
        """Ordered ``(key, value)`` pairs over ``[start, end)`` at ``seq``.

        Merges every level into one stream and keeps the first version of each
        key, which is the newest visible one.
        """
        version = self._pin()
        try:
            with self._lock:
                sources = [list(self._mem.range(start, end))]
                for memtable, _ in reversed(self._immutables):
                    sources.append(list(memtable.range(start, end)))
            for table in reversed(version.levels[0]):
                sources.append(table.range_scan(start))
            for level in range(1, len(version.levels)):
                for table in version.levels[level]:
                    if table.overlaps(start, end):
                        sources.append(table.range_scan(start))

            results = []
            last_key = None
            for key, value, entry_seq in merge_sorted(sources):
                if end is not None and key >= end:
                    break
                if start is not None and key < start:
                    continue
                if key == last_key:
                    continue                    # older version of a key already decided
                if seq is not None and entry_seq > seq:
                    continue                    # invisible at this snapshot
                last_key = key
                if value is None:
                    continue                    # tombstone: the key is deleted
                results.append((key, decode_value(value)))
                if limit is not None and len(results) >= limit:
                    break
            return results
        finally:
            self._unpin(version)

    # ---------------------------------------------------------- transactions

    def begin(self, detect_conflicts=True):
        with self._lock:
            read_seq = self._last_seq
        return Transaction(self, self.snapshots, read_seq, detect_conflicts=detect_conflicts)

    def snapshot(self):
        with self._lock:
            return Snapshot(self, self._last_seq, self.snapshots)

    # --------------------------------------------------- flush & compaction

    def _background_loop(self):
        while True:
            with self._cond:
                while not self._closing and not self._work_pending():
                    self._cond.wait(timeout=0.5)
                if self._closing and not self._work_pending():
                    return
                self._bg_busy = True
            try:
                self._do_one_unit()
            except Exception as exc:            # keep the thread alive, surface later
                self._bg_error = exc
            finally:
                with self._cond:
                    self._bg_busy = False
                    self._cond.notify_all()

    def _work_pending(self):
        if self._immutables:
            return True
        return self._pick_compaction() is not None

    def _do_one_unit(self):
        if self._immutables:
            self._flush_one()
            return True
        job = self._pick_compaction()
        if job is not None:
            self._run_compaction(*job)
            return True
        return False

    def _maybe_schedule(self):
        """Kick the compactor, or do the work inline when running single-threaded."""
        if self.options.background_compaction:
            with self._cond:
                self._cond.notify_all()
            return
        guard = 0
        while self._do_one_unit():
            guard += 1
            if guard > 1000:
                break

    def wait_for_idle(self, timeout=30.0):
        """Block until flushes and compactions have caught up (tests, benchmarks)."""
        if not self.options.background_compaction:
            self._maybe_schedule()
            return True
        deadline = time.monotonic() + timeout
        with self._cond:
            while time.monotonic() < deadline:
                if not self._work_pending() and not self._bg_busy:
                    return True
                self._cond.notify_all()
                self._cond.wait(timeout=0.02)
        return False

    def _allocate_table(self):
        with self._lock:
            number = self._next_file
            self._next_file += 1
        return os.path.join(self.dir, "%06d.sst" % number)

    def _flush_one(self):
        """Turn the oldest frozen memtable into an L0 table."""
        with self._lock:
            if not self._immutables:
                return
            memtable, segment = self._immutables[0]

        writer = SSTableWriter(self._allocate_table(),
                               expected_entries=max(1, len(memtable.tree)),
                               block_interval=self.options.block_interval,
                               false_positive_rate=self.options.bloom_fp_rate)
        try:
            for key, value, seq in memtable.scan():
                writer.add(key, value, seq)
            table = writer.finish()
        except Exception:
            writer.abort()
            raise

        with self._lock:
            version = self._version.clone()
            version.levels[0].append(table)         # highest file number == newest
            self._install(version)
            self._immutables.pop(0)
            self.stats_counters["flushes"] += 1
        self._save_manifest()
        # Only now is the data durable outside the log, so the segment can go.
        self.wal.release_through(segment)
        self._maybe_schedule()

    def _install(self, version):
        """Publish a new level layout; retire the tables it dropped."""
        with self._lock:
            old = self._version
            version.refs = 1
            self._version = version
            self._live_versions.append(version)

            new_paths = {table.path for table in version.tables()}
            for table in old.tables():
                if table.path not in new_paths:
                    self._pending_delete.append(table)
            old.refs -= 1
            if old.refs <= 0:
                if old in self._live_versions:
                    self._live_versions.remove(old)
            self._collect_garbage()

    def _pick_compaction(self):
        """Choose the next compaction, or None. Returns ``(level, inputs, targets)``."""
        with self._lock:
            version = self._version
            if len(version.levels[0]) >= self.options.level0_trigger:
                inputs = list(version.levels[0])
                start, end = self._key_span(inputs)
                targets = [t for t in version.levels[1] if t.overlaps(start, _successor(end))]
                return 0, inputs, targets

            for level in range(1, MAX_LEVELS - 1):
                budget = self.options.level_budget(level)
                if version.level_bytes(level) <= budget or not version.levels[level]:
                    continue
                # Round-robin over the level by picking its largest table; keeps
                # compaction work spread across the key space instead of
                # hammering one hot range.
                victim = max(version.levels[level], key=lambda t: t.size_bytes)
                start, end = self._key_span([victim])
                targets = [t for t in version.levels[level + 1]
                           if t.overlaps(start, _successor(end))]
                return level, [victim], targets
            return None

    @staticmethod
    def _key_span(tables):
        keys = [t.min_key for t in tables if t.min_key is not None]
        highs = [t.max_key for t in tables if t.max_key is not None]
        if not keys:
            return None, None
        return min(keys), max(highs)

    def _run_compaction(self, level, inputs, targets, target_level=None):
        """Merge ``inputs`` (level N) with ``targets`` into new tables.

        Compaction is where the LSM tree pays down its read amplification: a
        key that had versions in five files ends up in one, and versions no
        snapshot can reach stop occupying space at all.

        ``target_level`` defaults to ``level + 1``. Passing ``level`` rewrites a
        level in place, which is how a full compaction reclaims garbage once
        everything already lives in the deepest level.
        """
        target_level = level + 1 if target_level is None else target_level
        bottom_most = all(not self._version.levels[lower]
                          for lower in range(target_level + 1, MAX_LEVELS))
        min_snapshot = self.snapshots.oldest(default=self._last_seq)

        sources = []
        for table in reversed(inputs):          # newest input first on ties
            sources.append(table.range_scan(None))
        for table in targets:
            sources.append(table.range_scan(None))

        outputs = []
        writer = None
        dropped_versions = dropped_tombstones = 0
        last_key = None
        satisfied_oldest = False
        expected = sum(t.entry_count for t in inputs + targets) or 1

        try:
            for key, value, seq in merge_sorted(sources):
                if key != last_key:
                    last_key = key
                    satisfied_oldest = False
                elif satisfied_oldest:
                    dropped_versions += 1
                    continue                    # shadowed: no snapshot can reach it
                if seq <= min_snapshot:
                    # The oldest live reader needs this one, and nothing older.
                    satisfied_oldest = True
                    if value is None and bottom_most:
                        dropped_tombstones += 1
                        continue                # no older version can survive below
                if writer is None:
                    writer = SSTableWriter(self._allocate_table(), expected_entries=expected,
                                           block_interval=self.options.block_interval,
                                           false_positive_rate=self.options.bloom_fp_rate)
                writer.add(key, value, seq)
                if writer._offset >= self.options.target_file_bytes:
                    outputs.append(writer.finish())
                    writer = None
            if writer is not None:
                outputs.append(writer.finish())
                writer = None
        except Exception:
            if writer is not None:
                writer.abort()
            for table in outputs:
                table.close()
                try:
                    os.remove(table.path)
                except OSError:
                    pass
            raise

        # The retired tables are NOT closed here: a concurrent reader may still
        # be scanning them through a pinned version. _collect_garbage closes and
        # unlinks each one only once the last version referencing it is gone.
        with self._lock:
            version = self._version.clone()
            retired = {t.path for t in inputs + targets}
            version.levels[level] = [t for t in version.levels[level] if t.path not in retired]
            version.levels[target_level] = [
                t for t in version.levels[target_level] if t.path not in retired]
            version.levels[target_level].extend(outputs)
            version.levels[target_level].sort(key=lambda t: t.min_key or b"")
            self._install(version)
            self.stats_counters["compactions"] += 1
            self.stats_counters["bytes_compacted"] += sum(
                t.size_bytes for t in inputs + targets)
            self.stats_counters["versions_dropped"] += dropped_versions
            self.stats_counters["tombstones_dropped"] += dropped_tombstones
        self._save_manifest()
        self._maybe_schedule()

    def compact_all(self):
        """Merge every level into one.

        Read amplification is "how many files might I have to look in for one
        key"; once all data sits in a single level of non-overlapping tables,
        that number is one. Repeatedly pushing the shallowest populated level
        into the next terminates because each pass empties a level.
        """
        self.flush()
        while True:
            with self._lock:
                version = self._version
                populated = [i for i, level in enumerate(version.levels) if level]
                if len(populated) <= 1:
                    break
                level = populated[0]
                if level + 1 >= MAX_LEVELS:
                    break
                inputs = list(version.levels[level])
                start, end = self._key_span(inputs)
                targets = [t for t in version.levels[level + 1]
                           if t.overlaps(start, _successor(end))]
            self._run_compaction(level, inputs, targets)

        # Everything now sits in one level, but that level may still hold
        # versions and tombstones that no live snapshot can reach. One in-place
        # pass rewrites it without them.
        with self._lock:
            populated = [i for i, level in enumerate(self._version.levels) if level]
            if not populated:
                return
            level = populated[0]
            inputs = list(self._version.levels[level])
        self._run_compaction(level, inputs, [], target_level=level)

    def flush(self):
        """Freeze and flush the active memtable; returns when it is on disk."""
        self._freeze_memtable()
        if self.options.background_compaction:
            self.wait_for_idle()
        else:
            while self._immutables:
                self._flush_one()

    # ----------------------------------------------------------------- admin

    def stats(self):
        with self._lock:
            version = self._version
            levels = []
            for index, level in enumerate(version.levels):
                if not level and index > 0:
                    continue
                levels.append({
                    "level": index,
                    "tables": len(level),
                    "bytes": sum(t.size_bytes for t in level),
                    "entries": sum(t.entry_count for t in level),
                })
            payload = {
                "sequence": self._last_seq,
                "memtable": self._mem.stats(),
                "frozen_memtables": len(self._immutables),
                "levels": levels,
                "wal": self.wal.stats(),
                "active_snapshots": self.snapshots.active(),
                "counters": dict(self.stats_counters),
                "recovery": {
                    "batches": self.recovery.batches,
                    "entries": self.recovery.entries,
                    "truncated_bytes": self.recovery.truncated_bytes,
                    "clean": self.recovery.clean,
                },
            }
        return payload

    def raise_background_error(self):
        if self._bg_error is not None:
            error, self._bg_error = self._bg_error, None
            raise error

    def close(self, flush=True):
        """Shut down cleanly. ``flush=False`` leaves recovery to the WAL, which
        is how the crash tests reopen a database that was never closed."""
        flush_error = None
        if flush:
            try:
                self.flush()
            except Exception as exc:
                # Shutdown must still release the worker, the handles and the
                # log, but a failed flush is not something to hide: the data is
                # still in the WAL, and the caller needs to know it got there
                # that way rather than into an SSTable.
                flush_error = exc
        with self._cond:
            self._closing = True
            self._cond.notify_all()
        if self._worker is not None:
            self._worker.join(timeout=5.0)
            self._worker = None
        with self._lock:
            for version in self._live_versions + [self._version]:
                for table in version.tables():
                    table.close()
            for table in self._pending_delete:
                table.close()
            self._pending_delete = []
        self.wal.close()
        if flush_error is not None:
            raise flush_error


def _successor(key):
    """Smallest key strictly greater than ``key``; used to make an inclusive
    upper bound work with the half-open ``overlaps`` test."""
    return None if key is None else key + b"\x00"
