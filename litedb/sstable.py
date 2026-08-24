"""Immutable sorted string tables, plus the bloom filter that guards them.

An SSTable is written once, never modified, and deleted only when a compaction
has replaced it. That immutability is what lets readers work without locks: a
reader that has a handle on a table is safe no matter what the compactor is
doing to the rest of the tree.

File layout::

    magic "LITESST1"
    data      entries sorted by (key asc, seq desc), varint framed
    index     sparse: one (key, offset) sample every `block_interval` entries
    bloom     bit array + k, for "definitely absent / probably present"
    footer    fixed-width offsets and counts, checksummed, magic trailer

Two structures keep a lookup from touching the data block at all:

* the **bloom filter** answers "is this key definitely not here?" in one hash,
  so a miss usually costs no disk read;
* the **sparse index** lives in memory and narrows a hit to a single block, so
  a hit costs one seek and a short scan rather than a binary search over the
  file.

Versions of the same key sort newest-first, so a read at sequence ``s`` scans
forward from the key's first version and takes the first entry with
``seq <= s`` -- that is the whole of MVCC visibility at the storage layer.
"""

import hashlib
import math
import os
import struct
import threading
import zlib

from .codec import (CorruptRecord, decode_blob, decode_entry, decode_varint,
                    encode_blob, encode_entry, encode_varint)

MAGIC = b"LITESST1"
FOOTER = struct.Struct("<QQQQQI")   # index_off, index_len, bloom_off, bloom_len, count, crc
READ_CHUNK = 64 * 1024


class BloomFilter:
    """Classic bit-array bloom filter with double hashing.

    ``blake2b`` supplies both base hashes: it is stable across processes and
    Python versions, unlike ``hash()``, which is randomised per interpreter and
    would make a persisted filter meaningless after a restart.
    """

    def __init__(self, bits, hashes, data=None):
        self.bits = max(8, bits)
        self.hashes = max(1, hashes)
        self.data = bytearray(data) if data is not None else bytearray((self.bits + 7) // 8)

    @classmethod
    def for_entries(cls, expected, false_positive_rate=0.01):
        expected = max(1, expected)
        bits = int(math.ceil(-expected * math.log(false_positive_rate) / (math.log(2) ** 2)))
        hashes = max(1, int(round(bits / expected * math.log(2))))
        return cls(bits, hashes)

    def _positions(self, key):
        digest = hashlib.blake2b(key, digest_size=16).digest()
        h1 = int.from_bytes(digest[:8], "little")
        h2 = int.from_bytes(digest[8:], "little") | 1
        for i in range(self.hashes):
            yield (h1 + i * h2) % self.bits

    def add(self, key):
        for pos in self._positions(key):
            self.data[pos >> 3] |= 1 << (pos & 7)

    def __contains__(self, key):
        for pos in self._positions(key):
            if not self.data[pos >> 3] & (1 << (pos & 7)):
                return False
        return True

    def serialise(self):
        return encode_varint(self.bits) + encode_varint(self.hashes) + encode_blob(bytes(self.data))

    @classmethod
    def deserialise(cls, buf):
        bits, offset = decode_varint(buf, 0)
        hashes, offset = decode_varint(buf, offset)
        data, _ = decode_blob(buf, offset)
        return cls(bits, hashes, data)

    @property
    def size_bytes(self):
        return len(self.data)


class SSTableWriter:
    """Streams entries to disk in sorted order. Entries must arrive sorted."""

    def __init__(self, path, expected_entries=1024, block_interval=32,
                 false_positive_rate=0.01):
        self.path = path
        self.block_interval = block_interval
        self.bloom = BloomFilter.for_entries(expected_entries, false_positive_rate)
        self._file = open(path, "wb")
        self._file.write(MAGIC)
        self._offset = len(MAGIC)
        self._index = []
        self._count = 0
        self._last = None
        self.min_key = None
        self.max_key = None
        self.smallest_seq = None
        self.largest_seq = None

    def add(self, key, value, seq):
        order = (key, -seq)
        if self._last is not None and order <= self._last:
            raise ValueError("SSTable entries must be added in (key asc, seq desc) order")
        self._last = order

        if self._count % self.block_interval == 0:
            self._index.append((key, self._offset))
        blob = encode_entry(key, value, seq)
        self._file.write(blob)
        self._offset += len(blob)
        self._count += 1

        self.bloom.add(key)
        if self.min_key is None:
            self.min_key = key
        self.max_key = key
        self.smallest_seq = seq if self.smallest_seq is None else min(self.smallest_seq, seq)
        self.largest_seq = seq if self.largest_seq is None else max(self.largest_seq, seq)

    def finish(self):
        """Write index, bloom and footer, fsync, and return an open reader."""
        index_off = self._offset
        parts = [encode_varint(len(self._index))]
        for key, offset in self._index:
            parts.append(encode_blob(key))
            parts.append(encode_varint(offset))
        # Key/sequence bounds ride along with the index so that opening a table
        # is O(index) rather than O(entries), and so the LSM tree can skip a
        # whole table by range without reading any of its data.
        parts.append(encode_blob(self.min_key or b""))
        parts.append(encode_blob(self.max_key or b""))
        parts.append(encode_varint(self.smallest_seq or 0))
        parts.append(encode_varint(self.largest_seq or 0))
        index_blob = b"".join(parts)
        self._file.write(index_blob)

        bloom_off = index_off + len(index_blob)
        bloom_blob = self.bloom.serialise()
        self._file.write(bloom_blob)

        fields = (index_off, len(index_blob), bloom_off, len(bloom_blob), self._count)
        head = struct.pack("<QQQQQ", *fields)
        self._file.write(FOOTER.pack(*fields, zlib.crc32(head) & 0xFFFFFFFF))
        self._file.write(MAGIC)
        self._file.flush()
        os.fsync(self._file.fileno())
        self._file.close()
        return SSTable(self.path)

    def abort(self):
        try:
            self._file.close()
        finally:
            if os.path.exists(self.path):
                os.remove(self.path)


class SSTable:
    """Read-only handle on a finished table."""

    MAX_POOLED_HANDLES = 4

    def __init__(self, path):
        self.path = path
        self.size_bytes = os.path.getsize(path)
        # Each concurrent scan needs its own file position, so handles are
        # pooled rather than shared: two threads seeking one handle would read
        # each other's bytes.
        self._pool = []
        self._pool_lock = threading.Lock()
        self._closed = False
        self._load_metadata()

    # -------------------------------------------------------------- metadata

    def _load_metadata(self):
        with open(self.path, "rb") as handle:
            if handle.read(len(MAGIC)) != MAGIC:
                raise ValueError("%s is not an SSTable" % self.path)
            tail = FOOTER.size + len(MAGIC)
            handle.seek(-tail, os.SEEK_END)
            raw = handle.read(FOOTER.size)
            if handle.read(len(MAGIC)) != MAGIC:
                raise ValueError("%s has a damaged footer" % self.path)
            index_off, index_len, bloom_off, bloom_len, count, crc = FOOTER.unpack(raw)
            head = struct.pack("<QQQQQ", index_off, index_len, bloom_off, bloom_len, count)
            if zlib.crc32(head) & 0xFFFFFFFF != crc:
                raise ValueError("%s has a corrupt footer checksum" % self.path)

            handle.seek(index_off)
            index_blob = handle.read(index_len)
            handle.seek(bloom_off)
            self.bloom = BloomFilter.deserialise(handle.read(bloom_len))

        self.entry_count = count
        self._data_end = index_off
        self._index_keys = []
        self._index_offsets = []
        n, offset = decode_varint(index_blob, 0)
        for _ in range(n):
            key, offset = decode_blob(index_blob, offset)
            block_offset, offset = decode_varint(index_blob, offset)
            self._index_keys.append(key)
            self._index_offsets.append(block_offset)

        min_key, offset = decode_blob(index_blob, offset)
        max_key, offset = decode_blob(index_blob, offset)
        self.smallest_seq, offset = decode_varint(index_blob, offset)
        self.largest_seq, offset = decode_varint(index_blob, offset)
        self.min_key = min_key if count else None
        self.max_key = max_key if count else None

    # ------------------------------------------------------------------ read

    def _borrow_handle(self):
        with self._pool_lock:
            if self._pool:
                return self._pool.pop()
        return open(self.path, "rb")

    def _return_handle(self, handle):
        with self._pool_lock:
            if not self._closed and len(self._pool) < self.MAX_POOLED_HANDLES:
                self._pool.append(handle)
                return
        handle.close()

    def may_contain(self, key):
        return key in self.bloom

    def _block_start(self, key):
        """Offset of the first block that could hold ``key``."""
        keys = self._index_keys
        if not keys:
            return None
        lo, hi = 0, len(keys)
        while lo < hi:                      # last sample with sample_key <= key
            mid = (lo + hi) // 2
            if keys[mid] <= key:
                lo = mid + 1
            else:
                hi = mid
        idx = lo - 1
        if idx < 0:
            return None                     # key sorts before everything here
        while idx > 0 and keys[idx - 1] == key:
            idx -= 1                        # versions of one key can span blocks
        return self._index_offsets[idx]

    def get(self, key, max_seq=None):
        """Newest ``(value, seq)`` for ``key`` with ``seq <= max_seq``.

        Returns ``None`` when this table says nothing about the key, and
        ``(None, seq)`` when the newest visible version is a tombstone -- the
        caller must treat those two cases differently, since a tombstone stops
        the search from falling through to an older table.
        """
        if self.min_key is None or key < self.min_key or key > self.max_key:
            return None
        if key not in self.bloom:
            return None
        start = self._block_start(key)
        if start is None:
            return None
        entries = self._iter_from(start)
        try:
            for entry_key, value, seq in entries:
                if entry_key > key:
                    return None
                if entry_key == key and (max_seq is None or seq <= max_seq):
                    return value, seq
            return None
        finally:
            entries.close()     # hands the file handle straight back to the pool

    def scan(self, start_offset=None):
        """Yield every ``(key, value, seq)`` in sorted order."""
        return self._iter_from(len(MAGIC) if start_offset is None else start_offset)

    def range_scan(self, start=None):
        """Yield entries with ``key >= start``, seeking via the sparse index.

        The index is sparse, so the seek lands on the start of the block that
        *contains* ``start``; the few earlier entries in that block are skipped
        here rather than left for every caller to filter.
        """
        if start is None:
            return self.scan()
        offset = self._block_start(start)
        entries = self._iter_from(len(MAGIC) if offset is None else offset)
        return ((key, value, seq) for key, value, seq in entries if key >= start)

    def overlaps(self, start, end):
        """Does this table's key range intersect ``[start, end)``?"""
        if self.min_key is None:
            return False
        if start is not None and self.max_key < start:
            return False
        if end is not None and self.min_key >= end:
            return False
        return True

    def _iter_from(self, offset):
        """Decode entries from ``offset`` up to the end of the data block.

        Reads in chunks and walks a cursor through the buffer, compacting only
        once the cursor has passed most of it -- re-slicing per entry would
        turn a linear scan into a quadratic one.
        """
        handle = self._borrow_handle()
        try:
            handle.seek(offset)
            buffer = b""
            cursor = 0
            position = offset
            exhausted = False

            def refill():
                """Pull the next chunk in, dropping bytes already consumed."""
                nonlocal buffer, cursor, position, exhausted
                if cursor:
                    buffer = buffer[cursor:]
                    cursor = 0
                want = min(READ_CHUNK, self._data_end - position)
                chunk = handle.read(want) if want > 0 else b""
                if chunk:
                    buffer += chunk
                    position += len(chunk)
                else:
                    exhausted = True

            while True:
                if not exhausted and len(buffer) - cursor < 512:
                    refill()
                    continue
                if cursor >= len(buffer):
                    return
                try:
                    key, value, seq, nxt = decode_entry(buffer, cursor)
                except CorruptRecord:
                    # A value bigger than one chunk: not damage, just an entry
                    # that has not finished arriving yet.
                    if exhausted:
                        return
                    refill()
                    continue
                cursor = nxt
                yield key, value, seq
        finally:
            self._return_handle(handle)

    def close(self):
        """Release every pooled handle. Only safe once no reader holds a
        version referencing this table -- the engine's refcounting guarantees
        that before it ever calls this."""
        with self._pool_lock:
            self._closed = True
            pool, self._pool = self._pool, []
        for handle in pool:
            handle.close()

    def __repr__(self):
        return "SSTable(%s, entries=%d, bytes=%d)" % (
            os.path.basename(self.path), self.entry_count, self.size_bytes)


def merge_sorted(iterators):
    """K-way merge of sorted ``(key, value, seq)`` streams.

    Ordering is ``(key asc, seq desc)``, so for any key the newest version is
    produced first -- which is exactly what compaction needs in order to drop
    everything shadowed behind it.
    """
    import heapq

    heap = []
    for rank, source in enumerate(iterators):
        iterator = iter(source)
        head = next(iterator, None)
        if head is not None:
            key, value, seq = head
            # `rank` breaks ties so the heap never has to compare the payload,
            # and so equal (key, seq) pairs resolve toward the newer table.
            heapq.heappush(heap, ((key, -seq, rank), value, iterator))
    while heap:
        (key, negseq, rank), value, iterator = heapq.heappop(heap)
        yield key, value, -negseq
        head = next(iterator, None)
        if head is not None:
            nkey, nvalue, nseq = head
            heapq.heappush(heap, ((nkey, -nseq, rank), nvalue, iterator))
