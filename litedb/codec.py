"""Binary encoding shared by the write-ahead log and the SSTable writer.

Everything below the public API speaks ``bytes``. Keys are UTF-8, values are
JSON-encoded so any JSON-able Python object round-trips, and a value of
``None`` at the engine level means *tombstone* -- the marker a deletion leaves
behind so that a delete can shadow an older value living in a lower level of
the LSM tree.

Integers use LEB128 varints. Most keys, values and lengths in a real workload
are small, and a varint spends one byte on them instead of eight.
"""

import json

# Entry kinds stored in the log and in SSTables.
KIND_SET = 0
KIND_DELETE = 1


class _NotFound:
    """Distinguishes "no such key" from a stored value of ``None``.

    ``db.set("k", None)`` is legal, so a bare ``None`` cannot double as the
    miss signal anywhere in the engine.
    """

    __slots__ = ()

    def __repr__(self):
        return "NOT_FOUND"

    def __bool__(self):
        return False


NOT_FOUND = _NotFound()


class CorruptRecord(Exception):
    """Raised when a byte range cannot be decoded as a valid record."""


# ---------------------------------------------------------------- primitives

def encode_varint(n):
    """LEB128-encode a non-negative integer."""
    if n < 0:
        raise ValueError("varints are unsigned")
    out = bytearray()
    while True:
        byte = n & 0x7F
        n >>= 7
        if n:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def decode_varint(buf, offset=0):
    """Decode a varint at ``offset``; return ``(value, next_offset)``."""
    result = 0
    shift = 0
    while True:
        if offset >= len(buf):
            raise CorruptRecord("varint runs past the end of the buffer")
        byte = buf[offset]
        offset += 1
        result |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return result, offset
        shift += 7
        if shift > 63:
            raise CorruptRecord("varint is implausibly long")


def encode_blob(data):
    return encode_varint(len(data)) + data


def decode_blob(buf, offset=0):
    length, offset = decode_varint(buf, offset)
    end = offset + length
    if end > len(buf):
        raise CorruptRecord("blob length runs past the end of the buffer")
    return bytes(buf[offset:end]), end


# ------------------------------------------------------------------- entries

def encode_entry(key, value, seq):
    """Encode one versioned entry. ``value is None`` encodes a tombstone."""
    kind = KIND_DELETE if value is None else KIND_SET
    parts = [bytes([kind]), encode_varint(seq), encode_blob(key)]
    if kind == KIND_SET:
        parts.append(encode_blob(value))
    return b"".join(parts)


def decode_entry(buf, offset=0):
    """Decode one entry; return ``(key, value, seq, next_offset)``."""
    if offset >= len(buf):
        raise CorruptRecord("entry starts past the end of the buffer")
    kind = buf[offset]
    offset += 1
    if kind not in (KIND_SET, KIND_DELETE):
        raise CorruptRecord("unknown entry kind %r" % kind)
    seq, offset = decode_varint(buf, offset)
    key, offset = decode_blob(buf, offset)
    if kind == KIND_DELETE:
        return key, None, seq, offset
    value, offset = decode_blob(buf, offset)
    return key, value, seq, offset


def encode_batch(commit_seq, entries):
    """Encode a whole transaction as one atomic unit.

    A batch is the unit the WAL checksums, so a commit either replays in full
    or not at all -- there is no state in which half a transaction survives a
    crash.
    """
    parts = [encode_varint(commit_seq), encode_varint(len(entries))]
    for key, value, seq in entries:
        parts.append(encode_entry(key, value, seq))
    return b"".join(parts)


def decode_batch(buf, offset=0):
    """Decode a batch; return ``(commit_seq, [(key, value, seq), ...])``."""
    commit_seq, offset = decode_varint(buf, offset)
    count, offset = decode_varint(buf, offset)
    if count > len(buf):
        raise CorruptRecord("batch claims more entries than bytes")
    entries = []
    for _ in range(count):
        key, value, seq, offset = decode_entry(buf, offset)
        entries.append((key, value, seq))
    return commit_seq, entries


# --------------------------------------------------- user value <-> engine bytes

def encode_key(key):
    """Normalise a user key to bytes so ordering is well defined."""
    if isinstance(key, bytes):
        return key
    if isinstance(key, str):
        return key.encode("utf-8")
    raise TypeError("keys must be str or bytes, got %s" % type(key).__name__)


def decode_key(key):
    try:
        return key.decode("utf-8")
    except UnicodeDecodeError:
        return key


def encode_value(value):
    """Serialise a user value. ``None`` is a legal stored value, so it is
    wrapped in JSON rather than being confused with a tombstone."""
    return json.dumps(value, separators=(",", ":"), sort_keys=True).encode("utf-8")


def decode_value(raw):
    return json.loads(raw.decode("utf-8"))
