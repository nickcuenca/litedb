"""Multi-version concurrency control: snapshots, transactions, conflicts.

LiteDB never overwrites a value in place. A write appends a new version tagged
with the sequence number of the transaction that produced it, and a read is
"give me the newest version at or below sequence *s*". Three properties follow:

* **Readers never block writers, writers never block readers.** A reader holds
  one integer -- its snapshot sequence -- and touches only immutable state
  (frozen memtables and SSTables) plus a lock-free view of the active one.
  Writers serialise on a short commit latch that no reader ever waits on.
* **Snapshot isolation.** A transaction sees the database exactly as it stood
  when it began, plus its own uncommitted writes, for its whole lifetime.
* **First-committer-wins.** At commit, each written key is checked for a newer
  version than the transaction's snapshot; if one exists the two transactions
  raced on that key and the later one is rejected rather than silently
  clobbering the winner.

Old versions cannot be discarded while any snapshot might still need them, so
:class:`SnapshotRegistry` tracks the live ones and compaction only garbage
collects below the oldest.
"""

import threading


class ConflictError(Exception):
    """Raised when a transaction loses a write-write race under snapshot isolation."""


class TransactionClosed(Exception):
    """Raised when a committed or rolled-back transaction is used again."""


class SnapshotRegistry:
    """Tracks the sequence numbers live readers still depend on."""

    def __init__(self):
        self._lock = threading.Lock()
        self._counts = {}

    def acquire(self, seq):
        with self._lock:
            self._counts[seq] = self._counts.get(seq, 0) + 1
        return seq

    def release(self, seq):
        with self._lock:
            remaining = self._counts.get(seq)
            if remaining is None:
                return
            if remaining <= 1:
                del self._counts[seq]
            else:
                self._counts[seq] = remaining - 1

    def oldest(self, default=None):
        """Lowest sequence any live reader can still see, or ``default``."""
        with self._lock:
            return min(self._counts) if self._counts else default

    def active(self):
        with self._lock:
            return sum(self._counts.values())


class Snapshot:
    """A stable read view. Release it (or use ``with``) so GC can move on."""

    def __init__(self, engine, seq, registry):
        self.engine = engine
        self.seq = seq
        self._registry = registry
        self._released = False
        registry.acquire(seq)

    def get(self, key):
        return self.engine.get(key, seq=self.seq)

    def scan(self, start=None, end=None, limit=None):
        return self.engine.scan(start=start, end=end, limit=limit, seq=self.seq)

    def release(self):
        if not self._released:
            self._released = True
            self._registry.release(self.seq)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()

    def __del__(self):
        try:
            self.release()
        except Exception:
            pass


class Transaction:
    """Snapshot-isolated read-write transaction.

    Writes accumulate in a private buffer and become visible to everyone at
    once when :meth:`commit` assigns them a single sequence number -- so no
    reader can ever observe half a transaction.
    """

    ACTIVE, COMMITTED, ABORTED = "active", "committed", "aborted"

    def __init__(self, engine, registry, read_seq, detect_conflicts=True):
        self.engine = engine
        self.read_seq = read_seq
        self.state = self.ACTIVE
        self.writes = {}                    # key -> value bytes, or None for a delete
        self.reads = set()
        self.commit_seq = None
        self.detect_conflicts = detect_conflicts
        self._registry = registry
        registry.acquire(read_seq)

    # ------------------------------------------------------------------ guts

    def _check_open(self):
        if self.state != self.ACTIVE:
            raise TransactionClosed("transaction is already %s" % self.state)

    def get(self, key):
        """Read-your-own-writes, then fall back to the snapshot."""
        self._check_open()
        if key in self.writes:
            return self.engine.decode_stored(self.writes[key])
        self.reads.add(key)
        return self.engine.get(key, seq=self.read_seq)

    def set(self, key, value):
        self._check_open()
        self.writes[key] = value

    def delete(self, key):
        self._check_open()
        self.writes[key] = None

    def scan(self, start=None, end=None, limit=None):
        """Range scan over the snapshot, merged with this transaction's writes."""
        self._check_open()
        merged = {}
        for key, value in self.engine.scan(start=start, end=end, seq=self.read_seq):
            merged[key] = value
        for key, raw in self.writes.items():
            if start is not None and key < start:
                continue
            if end is not None and key >= end:
                continue
            if raw is None:
                merged.pop(key, None)       # deleted in this transaction
            else:
                merged[key] = self.engine.decode_stored(raw)
        results = sorted(merged.items())
        return results[:limit] if limit is not None else results

    # ------------------------------------------------------------- lifecycle

    def commit(self):
        """Atomically publish every write, or raise :class:`ConflictError`."""
        self._check_open()
        try:
            if not self.writes:
                self.state = self.COMMITTED
                return None
            self.commit_seq = self.engine.commit_transaction(self)
            self.state = self.COMMITTED
            return self.commit_seq
        except Exception:
            self.state = self.ABORTED
            raise
        finally:
            self._registry.release(self.read_seq)

    def rollback(self):
        """Discard the write buffer. Nothing was published, so nothing to undo."""
        if self.state == self.ACTIVE:
            self.state = self.ABORTED
            self.writes.clear()
            self._registry.release(self.read_seq)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is not None:
            self.rollback()
        elif self.state == self.ACTIVE:
            self.commit()
        return False

    def __repr__(self):
        return "Transaction(read_seq=%s, writes=%d, state=%s)" % (
            self.read_seq, len(self.writes), self.state)
