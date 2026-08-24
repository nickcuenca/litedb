"""Binary framing: varints, blobs, entries, batches."""

import random

from helpers import raises

from litedb import codec
from litedb.codec import (CorruptRecord, decode_batch, decode_blob, decode_entry,
                          decode_value, decode_varint, encode_batch, encode_blob,
                          encode_entry, encode_key, encode_value, encode_varint)


def test_varint_round_trip():
    for n in [0, 1, 127, 128, 300, 65535, 2 ** 32, 2 ** 62]:
        assert decode_varint(encode_varint(n)) == (n, len(encode_varint(n)))


def test_small_varints_are_one_byte():
    assert len(encode_varint(0)) == 1
    assert len(encode_varint(127)) == 1
    assert len(encode_varint(128)) == 2


def test_negative_varint_is_rejected():
    with raises(ValueError):
        encode_varint(-1)


def test_truncated_varint_is_corruption():
    with raises(CorruptRecord):
        decode_varint(b"\x80\x80")


def test_absurd_varint_is_corruption():
    with raises(CorruptRecord):
        decode_varint(b"\x80" * 12)


def test_blob_round_trip():
    for payload in [b"", b"x", b"hello world", bytes(range(256))]:
        assert decode_blob(encode_blob(payload))[0] == payload


def test_blob_length_past_end_is_corruption():
    with raises(CorruptRecord):
        decode_blob(encode_varint(50) + b"short")


def test_entry_round_trip():
    key, value, seq, _ = decode_entry(encode_entry(b"k", b"v", 7))
    assert (key, value, seq) == (b"k", b"v", 7)


def test_tombstone_round_trip():
    key, value, seq, _ = decode_entry(encode_entry(b"gone", None, 12))
    assert value is None and key == b"gone" and seq == 12


def test_entry_offset_advances_exactly():
    buf = encode_entry(b"a", b"1", 1) + encode_entry(b"b", b"2", 2)
    key, _, _, offset = decode_entry(buf, 0)
    assert key == b"a"
    key2, _, _, end = decode_entry(buf, offset)
    assert key2 == b"b" and end == len(buf)


def test_unknown_entry_kind_is_corruption():
    with raises(CorruptRecord, match="unknown entry kind"):
        decode_entry(b"\x7f" + encode_varint(1) + encode_blob(b"k"))


def test_batch_round_trip():
    entries = [(b"a", b"1", 5), (b"b", None, 5), (b"c", b"3", 5)]
    seq, decoded = decode_batch(encode_batch(5, entries))
    assert seq == 5 and decoded == entries


def test_empty_batch_round_trip():
    seq, entries = decode_batch(encode_batch(1, []))
    assert seq == 1 and entries == []


def test_batch_with_impossible_count_is_corruption():
    with raises(CorruptRecord):
        decode_batch(encode_varint(1) + encode_varint(10 ** 6))


def test_value_encoding_preserves_json_types():
    for value in [1, 1.5, "text", True, False, None, [1, 2, 3], {"a": {"b": [1]}}]:
        assert decode_value(encode_value(value)) == value


def test_stored_none_is_not_a_tombstone():
    """``set(k, None)`` must survive as a value, not read back as a deletion."""
    assert encode_value(None) == b"null"
    assert decode_value(encode_value(None)) is None


def test_keys_accept_str_and_bytes():
    assert encode_key("abc") == b"abc"
    assert encode_key(b"abc") == b"abc"


def test_non_string_key_is_rejected():
    with raises(TypeError, match="keys must be"):
        encode_key(42)


def test_unicode_keys_round_trip():
    assert codec.decode_key(encode_key("clé:☃")) == "clé:☃"


def test_key_byte_order_matches_string_order_for_ascii():
    words = sorted(["apple", "apricot", "banana", "Banana", "b"])
    assert sorted(encode_key(w) for w in words) == [encode_key(w) for w in words]


def test_not_found_sentinel_is_falsey_and_distinct():
    assert not codec.NOT_FOUND
    assert codec.NOT_FOUND is not None
    assert repr(codec.NOT_FOUND) == "NOT_FOUND"


def test_random_batches_survive_round_trip():
    rng = random.Random(4)
    for _ in range(100):
        entries = []
        for _ in range(rng.randrange(1, 12)):
            key = bytes(rng.randrange(256) for _ in range(rng.randrange(1, 20)))
            value = None if rng.random() < 0.3 else bytes(
                rng.randrange(256) for _ in range(rng.randrange(0, 40)))
            entries.append((key, value, rng.randrange(1, 10 ** 6)))
        entries.sort()
        seq = rng.randrange(1, 10 ** 6)
        assert decode_batch(encode_batch(seq, entries)) == (seq, entries)
