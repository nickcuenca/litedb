"""The in-memory write buffer at the top of the LSM tree.

Every write lands here first (after the WAL). When it grows past a threshold it
is frozen, flushed to an SSTable, and replaced -- so the memtable turns a
stream of random-order writes into one sequential file write.

It is indexed by the same B+-tree used elsewhere in LiteDB, keyed by
``(key, -sequence)``. Two things fall out of that key shape for free:

* all versions of a key are adjacent, newest first, so a read at sequence *s*
  is a single descent to ``(key, -s)`` followed by looking at one entry;
* iterating the tree already yields the ``(key asc, seq desc)`` order that the
  SSTable writer and the compaction merge both require.
"""

import sys

from .btree import BPlusTree

# Sequence numbers are bounded by this in key comparisons; using a sentinel
# rather than float("inf") keeps every key component an int.
MAX_SEQ = 1 << 62


class Memtable:
    def __init__(self, order=64):
        self.tree = BPlusTree(order=order)
        self.size_bytes = 0
        self.entries = 0
        self.smallest_seq = None
        self.largest_seq = None

    def __len__(self):
        return len(self.tree)

    def add(self, key, value, seq):
        """Record one version. ``value is None`` records a tombstone."""
        self.tree.insert((key, -seq), value)
        self.entries += 1
        # Rough charge for the entry: payload plus per-entry overhead. Exact
        # accounting is not worth a heap walk; the flush threshold is a
        # heuristic either way.
        self.size_bytes += len(key) + (len(value) if value is not None else 0) + 48
        self.smallest_seq = seq if self.smallest_seq is None else min(self.smallest_seq, seq)
        self.largest_seq = seq if self.largest_seq is None else max(self.largest_seq, seq)

    def get(self, key, max_seq=None):
        """Newest ``(value, seq)`` visible at ``max_seq``, or None if absent."""
        start = (key, -(max_seq if max_seq is not None else MAX_SEQ))
        for (entry_key, negseq), value in self.tree.range(start, (key, MAX_SEQ),
                                                          inclusive_end=True):
            if entry_key != key:
                return None
            return value, -negseq
        return None

    def newest_seq(self, key):
        """Sequence of the most recent version of ``key``, ignoring snapshots.

        Used by conflict detection: if this is newer than a transaction's
        snapshot, somebody else committed underneath it.
        """
        found = self.get(key, None)
        return found[1] if found is not None else None

    def scan(self):
        """Yield ``(key, value, seq)`` in ``(key asc, seq desc)`` order."""
        for (key, negseq), value in self.tree.items():
            yield key, value, -negseq

    def range(self, start=None, end=None):
        """Yield entries whose user key falls in ``[start, end)``."""
        low = (start, -MAX_SEQ) if start is not None else None
        high = (end, -MAX_SEQ) if end is not None else None
        for (key, negseq), value in self.tree.range(low, high):
            yield key, value, -negseq

    @property
    def min_key(self):
        first = self.tree.min_key()
        return first[0] if first else None

    @property
    def max_key(self):
        last = self.tree.max_key()
        return last[0] if last else None

    def stats(self):
        return {
            "entries": self.entries,
            "distinct_versions": len(self.tree),
            "size_bytes": self.size_bytes,
            "index": self.tree.stats(),
            "python_overhead_bytes": sys.getsizeof(self.tree),
        }
