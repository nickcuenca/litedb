"""SSTables, bloom filters, sparse index lookups and the k-way merge."""

import os
import random

from helpers import raises, temp_dir

from litedb.sstable import BloomFilter, SSTable, SSTableWriter, merge_sorted


def build(path, pairs, **kwargs):
    """pairs: iterable of (key, value, seq), already in (key asc, seq desc) order."""
    pairs = list(pairs)
    writer = SSTableWriter(path, expected_entries=max(1, len(pairs)), **kwargs)
    for key, value, seq in pairs:
        writer.add(key, value, seq)
    return writer.finish()


def rows(count, seq=1):
    return [(b"key%05d" % i, b'"v%d"' % i, seq) for i in range(count)]


# ----------------------------------------------------------------- bloom filter

def test_bloom_never_reports_a_false_negative():
    bloom = BloomFilter.for_entries(1000)
    keys = [b"k%d" % i for i in range(1000)]
    for key in keys:
        bloom.add(key)
    assert all(key in bloom for key in keys)


def test_bloom_false_positive_rate_is_near_target():
    bloom = BloomFilter.for_entries(5000, false_positive_rate=0.01)
    for i in range(5000):
        bloom.add(b"present%d" % i)
    misses = sum(1 for i in range(5000) if b"absent%d" % i in bloom)
    assert misses / 5000 < 0.03      # target 1%, allow slack for sampling noise


def test_bloom_survives_serialisation():
    bloom = BloomFilter.for_entries(100)
    for i in range(100):
        bloom.add(b"k%d" % i)
    restored = BloomFilter.deserialise(bloom.serialise())
    assert all(b"k%d" % i in restored for i in range(100))
    assert restored.bits == bloom.bits and restored.hashes == bloom.hashes


def test_bloom_hashing_is_stable_across_instances():
    """Persisted filters would be meaningless if hashing were randomised."""
    first = BloomFilter(1024, 3)
    second = BloomFilter(1024, 3)
    assert list(first._positions(b"key")) == list(second._positions(b"key"))


# ----------------------------------------------------------------- table basics

def test_write_then_read_every_key():
    with temp_dir() as path:
        table = build(os.path.join(path, "t.sst"), rows(200))
        for i in range(200):
            assert table.get(b"key%05d" % i) == (b'"v%d"' % i, 1)
        table.close()


def test_absent_key_returns_none():
    with temp_dir() as path:
        table = build(os.path.join(path, "t.sst"), rows(50))
        assert table.get(b"nothing") is None
        assert table.get(b"key99999") is None
        assert table.get(b"aaa") is None            # sorts before every key
        table.close()


def test_metadata_is_recorded():
    with temp_dir() as path:
        table = build(os.path.join(path, "t.sst"), rows(100))
        assert table.entry_count == 100
        assert table.min_key == b"key00000" and table.max_key == b"key00099"
        assert table.size_bytes > 0
        assert "SSTable" in repr(table)
        table.close()


def test_out_of_order_writes_are_rejected():
    with temp_dir() as path:
        writer = SSTableWriter(os.path.join(path, "t.sst"))
        writer.add(b"b", b"1", 1)
        with raises(ValueError, match="must be added in"):
            writer.add(b"a", b"1", 1)
        writer.abort()


def test_duplicate_key_seq_is_rejected():
    with temp_dir() as path:
        writer = SSTableWriter(os.path.join(path, "t.sst"))
        writer.add(b"a", b"1", 5)
        with raises(ValueError):
            writer.add(b"a", b"2", 5)
        writer.abort()


def test_abort_removes_the_partial_file():
    with temp_dir() as path:
        target = os.path.join(path, "t.sst")
        writer = SSTableWriter(target)
        writer.add(b"a", b"1", 1)
        writer.abort()
        assert not os.path.exists(target)


def test_empty_table_is_valid():
    with temp_dir() as path:
        table = build(os.path.join(path, "t.sst"), [])
        assert table.entry_count == 0
        assert table.min_key is None and table.get(b"anything") is None
        assert list(table.scan()) == []
        table.close()


def test_reopening_reads_the_same_data():
    with temp_dir() as path:
        target = os.path.join(path, "t.sst")
        build(os.path.join(path, "t.sst"), rows(100)).close()
        table = SSTable(target)
        assert table.entry_count == 100
        assert table.get(b"key00050") == (b'"v50"', 1)
        table.close()


def test_a_non_sstable_file_is_rejected():
    with temp_dir() as path:
        target = os.path.join(path, "junk.sst")
        with open(target, "wb") as handle:
            handle.write(b"not a table at all, really")
        with raises(ValueError):
            SSTable(target)


def test_damaged_footer_is_detected():
    with temp_dir() as path:
        target = os.path.join(path, "t.sst")
        build(target, rows(20)).close()
        with open(target, "r+b") as handle:
            handle.seek(-4, os.SEEK_END)
            handle.write(b"XXXX")
        with raises(ValueError, match="footer"):
            SSTable(target)


# -------------------------------------------------------------------- versions

def test_versions_of_a_key_are_stored_newest_first():
    with temp_dir() as path:
        table = build(os.path.join(path, "t.sst"),
                      [(b"k", b"3", 30), (b"k", b"2", 20), (b"k", b"1", 10)])
        assert [seq for _, _, seq in table.scan()] == [30, 20, 10]
        table.close()


def test_read_at_a_sequence_sees_the_right_version():
    with temp_dir() as path:
        table = build(os.path.join(path, "t.sst"),
                      [(b"k", b"3", 30), (b"k", b"2", 20), (b"k", b"1", 10)])
        assert table.get(b"k") == (b"3", 30)
        assert table.get(b"k", max_seq=25) == (b"2", 20)
        assert table.get(b"k", max_seq=10) == (b"1", 10)
        assert table.get(b"k", max_seq=5) is None
        table.close()


def test_tombstones_are_returned_as_answers():
    with temp_dir() as path:
        table = build(os.path.join(path, "t.sst"), [(b"k", None, 9), (b"k", b"v", 4)])
        assert table.get(b"k") == (None, 9)
        assert table.get(b"k", max_seq=5) == (b"v", 4)
        table.close()


# ----------------------------------------------------------------- index/scan

def test_sparse_index_finds_keys_in_every_block():
    with temp_dir() as path:
        table = build(os.path.join(path, "t.sst"), rows(1000), block_interval=8)
        assert len(table._index_keys) == 125
        for i in random.Random(9).sample(range(1000), 200):
            assert table.get(b"key%05d" % i) is not None
        table.close()


def test_range_scan_starts_at_the_right_place():
    with temp_dir() as path:
        table = build(os.path.join(path, "t.sst"), rows(500), block_interval=8)
        scanned = [key for key, _, _ in table.range_scan(b"key00250")]
        assert scanned[0] == b"key00250" and len(scanned) == 250
        table.close()


def test_range_scan_before_the_first_key_reads_everything():
    with temp_dir() as path:
        table = build(os.path.join(path, "t.sst"), rows(100))
        assert len(list(table.range_scan(b"aaa"))) == 100
        table.close()


def test_overlaps_bounds_check():
    with temp_dir() as path:
        table = build(os.path.join(path, "t.sst"), rows(100))
        assert table.overlaps(None, None)
        assert table.overlaps(b"key00050", b"key00060")
        assert not table.overlaps(b"zzz", None)
        assert not table.overlaps(None, b"aaa")
        table.close()


def test_scan_returns_entries_in_order():
    with temp_dir() as path:
        table = build(os.path.join(path, "t.sst"), rows(300))
        keys = [key for key, _, _ in table.scan()]
        assert keys == sorted(keys) and len(keys) == 300
        table.close()


def test_large_values_span_read_chunks():
    with temp_dir() as path:
        payload = b'"' + b"x" * 200000 + b'"'
        table = build(os.path.join(path, "t.sst"),
                      [(b"a", payload, 1), (b"b", payload, 1)])
        assert table.get(b"b") == (payload, 1)
        assert len(list(table.scan())) == 2
        table.close()


# ------------------------------------------------------------------- k-way merge

def test_merge_orders_by_key_then_newest_sequence():
    left = [(b"a", b"1", 5), (b"c", b"3", 5)]
    right = [(b"a", b"2", 9), (b"b", b"4", 1)]
    merged = list(merge_sorted([left, right]))
    assert [(k, s) for k, _, s in merged] == [(b"a", 9), (b"a", 5), (b"b", 1), (b"c", 5)]


def test_merge_handles_empty_and_single_sources():
    assert list(merge_sorted([])) == []
    assert list(merge_sorted([[], []])) == []
    assert list(merge_sorted([[(b"a", b"1", 1)]])) == [(b"a", b"1", 1)]


def test_merge_of_many_tables_is_fully_sorted():
    with temp_dir() as path:
        tables = []
        for t in range(5):
            data = [(b"key%05d" % i, b"%d" % t, t + 1)
                    for i in range(t, 500, 5)]
            tables.append(build(os.path.join(path, "t%d.sst" % t), data))
        merged = list(merge_sorted([t.scan() for t in tables]))
        keys = [k for k, _, _ in merged]
        assert keys == sorted(keys) and len(keys) == 500
        for table in tables:
            table.close()
