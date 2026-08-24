"""Write-ahead log.

The rule the whole engine leans on: **a mutation is only acknowledged once its
bytes are in the log**. The memtable, the SSTables and the compactor are all
rebuildable; the log is the one thing that must survive a crash, so it is the
only structure written on the critical path of a commit.

Layout
------

A log is a directory of append-only segments, ``wal-000001.log`` and up. Each
segment opens with an 8-byte magic and then holds a sequence of frames::

    +-----------+------------+---------------------------+
    | crc32 u32 | length u32 | payload (one commit batch)|
    +-----------+------------+---------------------------+

One frame carries one whole transaction (see :func:`litedb.codec.encode_batch`),
so a commit is atomic by construction: the CRC covers every entry in the
transaction at once. A torn write at the tail -- the normal outcome of losing
power mid-``write`` -- fails its checksum, and recovery stops cleanly at the
last intact frame rather than trusting a half-written record.

Durability policy
-----------------

``sync="always"``  fsync on every commit. Survives OS crash *and* power loss;
                   costs one device flush per transaction.
``sync="interval"`` fsync at most every ``sync_interval_ms``. Group-commit
                   style: bounded data loss, far higher throughput.
``sync="never"``   hand bytes to the OS page cache only. Survives a process
                   crash (the tests rely on this) but not a power cut.
"""

import os
import re
import struct
import zlib

from .codec import CorruptRecord, decode_batch, encode_batch

MAGIC = b"LITEWAL1"
FRAME_HEADER = struct.Struct("<II")
MAX_FRAME_BYTES = 64 * 1024 * 1024
SEGMENT_RE = re.compile(r"^wal-(\d{6})\.log$")


def segment_name(seq):
    return "wal-%06d.log" % seq


class RecoveryReport:
    """What replay found, so callers can log it instead of guessing."""

    def __init__(self):
        self.segments = 0
        self.batches = 0
        self.entries = 0
        self.bytes_read = 0
        self.truncated_bytes = 0
        self.corrupt_segment = None

    @property
    def clean(self):
        return self.truncated_bytes == 0

    def __repr__(self):
        return (
            "RecoveryReport(segments=%d, batches=%d, entries=%d, "
            "bytes=%d, truncated=%d, clean=%s)"
            % (self.segments, self.batches, self.entries, self.bytes_read,
               self.truncated_bytes, self.clean)
        )


class WriteAheadLog:
    def __init__(self, directory, sync="always", sync_interval_ms=20):
        if sync not in ("always", "interval", "never"):
            raise ValueError("sync must be 'always', 'interval' or 'never'")
        self.dir = directory
        self.sync_policy = sync
        self.sync_interval = sync_interval_ms / 1000.0
        os.makedirs(self.dir, exist_ok=True)

        self._file = None
        self._segment_id = 0
        self._last_sync = 0.0
        self._pending_sync = False
        self.bytes_written = 0
        self.frames_written = 0
        self.syncs = 0

        existing = self.segment_ids()
        self._segment_id = existing[-1] if existing else 1
        self._open_segment(self._segment_id, append=bool(existing))

    # ---------------------------------------------------------------- layout

    def segment_ids(self):
        ids = []
        for name in os.listdir(self.dir):
            match = SEGMENT_RE.match(name)
            if match:
                ids.append(int(match.group(1)))
        return sorted(ids)

    def _path(self, seq):
        return os.path.join(self.dir, segment_name(seq))

    def _open_segment(self, seq, append):
        path = self._path(seq)
        fresh = not append or not os.path.exists(path) or os.path.getsize(path) == 0
        self._file = open(path, "ab")
        if fresh:
            self._file.write(MAGIC)
            self._file.flush()
        self._segment_id = seq

    @property
    def segment_id(self):
        return self._segment_id

    # ----------------------------------------------------------------- write

    def append(self, commit_seq, entries):
        """Durably record one transaction. Returns the frame size in bytes."""
        payload = encode_batch(commit_seq, entries)
        if len(payload) > MAX_FRAME_BYTES:
            raise ValueError("transaction exceeds the %d byte frame limit" % MAX_FRAME_BYTES)
        frame = FRAME_HEADER.pack(zlib.crc32(payload) & 0xFFFFFFFF, len(payload)) + payload
        self._file.write(frame)
        self.bytes_written += len(frame)
        self.frames_written += 1
        self._pending_sync = True
        self._maybe_sync()
        return len(frame)

    def _maybe_sync(self):
        if self.sync_policy == "always":
            self.sync()
        elif self.sync_policy == "interval":
            import time
            now = time.monotonic()
            if now - self._last_sync >= self.sync_interval:
                self.sync()
                self._last_sync = now

    def sync(self):
        """Flush userspace buffers and force the device to persist them."""
        if self._file is None or not self._pending_sync:
            return
        self._file.flush()
        os.fsync(self._file.fileno())
        self._pending_sync = False
        self.syncs += 1

    def rotate(self):
        """Seal the current segment and start a new one.

        Called when a memtable is frozen: everything the sealed segment
        describes is about to be written into an SSTable, after which the
        segment can be dropped.
        """
        self.sync()
        sealed = self._segment_id
        self._file.close()
        self._open_segment(sealed + 1, append=False)
        return sealed

    def release_through(self, segment_id):
        """Delete sealed segments whose contents are now durable elsewhere."""
        removed = 0
        for seq in self.segment_ids():
            if seq <= segment_id and seq != self._segment_id:
                try:
                    os.remove(self._path(seq))
                    removed += 1
                except OSError:
                    pass    # another reader still holds it; retry next time
        return removed

    # --------------------------------------------------------------- recover

    def replay(self, report=None):
        """Yield ``(commit_seq, entries)`` for every intact frame, in order.

        Stops at the first damaged frame in a segment: a log is only meaningful
        as a prefix, so trusting bytes past a checksum failure would be worse
        than losing them.
        """
        report = report or RecoveryReport()
        if self._file is not None:
            # Under a deferred sync policy the newest frames may still be in
            # this process's buffer; a reader opening the file would miss them.
            self._file.flush()
        for seq in self.segment_ids():
            path = self._path(seq)
            report.segments += 1
            with open(path, "rb") as handle:
                data = handle.read()
            if not data.startswith(MAGIC):
                report.corrupt_segment = seq
                report.truncated_bytes += len(data)
                break
            offset = len(MAGIC)
            while True:
                header = data[offset:offset + FRAME_HEADER.size]
                if len(header) < FRAME_HEADER.size:
                    report.truncated_bytes += len(data) - offset
                    break
                crc, length = FRAME_HEADER.unpack(header)
                start = offset + FRAME_HEADER.size
                end = start + length
                if length > MAX_FRAME_BYTES or end > len(data):
                    report.truncated_bytes += len(data) - offset
                    report.corrupt_segment = seq
                    break
                payload = data[start:end]
                if zlib.crc32(payload) & 0xFFFFFFFF != crc:
                    report.truncated_bytes += len(data) - offset
                    report.corrupt_segment = seq
                    break
                try:
                    commit_seq, entries = decode_batch(payload)
                except CorruptRecord:
                    report.truncated_bytes += len(data) - offset
                    report.corrupt_segment = seq
                    break
                report.batches += 1
                report.entries += len(entries)
                report.bytes_read += end - offset
                offset = end
                yield commit_seq, entries
        self.last_report = report

    def truncate_corruption(self):
        """Drop the unreadable tail so the log can be appended to again.

        Recovery replays a prefix; this rewrites each segment to exactly that
        prefix, which is what makes a database usable again after a torn write
        instead of merely readable.
        """
        trimmed = 0
        for seq in self.segment_ids():
            path = self._path(seq)
            with open(path, "rb") as handle:
                data = handle.read()
            good = self._good_prefix(data)
            if good < len(data):
                trimmed += len(data) - good
                reopen = seq == self._segment_id
                if reopen:
                    self._file.close()
                with open(path, "r+b") as handle:
                    handle.truncate(good)
                    handle.flush()
                    os.fsync(handle.fileno())
                if reopen:
                    self._open_segment(seq, append=True)
        return trimmed

    @staticmethod
    def _good_prefix(data):
        if not data.startswith(MAGIC):
            return 0
        offset = len(MAGIC)
        while True:
            header = data[offset:offset + FRAME_HEADER.size]
            if len(header) < FRAME_HEADER.size:
                return offset
            crc, length = FRAME_HEADER.unpack(header)
            end = offset + FRAME_HEADER.size + length
            if length > MAX_FRAME_BYTES or end > len(data):
                return offset
            if zlib.crc32(data[offset + FRAME_HEADER.size:end]) & 0xFFFFFFFF != crc:
                return offset
            offset = end

    # ----------------------------------------------------------------- admin

    def stats(self):
        return {
            "sync_policy": self.sync_policy,
            "segments": len(self.segment_ids()),
            "active_segment": self._segment_id,
            "bytes_written": self.bytes_written,
            "frames_written": self.frames_written,
            "syncs": self.syncs,
        }

    def close(self):
        if self._file is not None:
            self.sync()
            self._file.close()
            self._file = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
