"""Memtable: versioned entries on top of the B+-tree."""

from litedb.memtable import Memtable


def test_empty_memtable_finds_nothing():
    table = Memtable(order=4)
    assert table.get(b"k") is None
    assert list(table.scan()) == []
    assert table.min_key is None and table.max_key is None


def test_add_then_get():
    table = Memtable(order=4)
    table.add(b"k", b"v", 1)
    assert table.get(b"k") == (b"v", 1)


def test_newer_version_wins_by_default():
    table = Memtable(order=4)
    table.add(b"k", b"old", 1)
    table.add(b"k", b"new", 5)
    assert table.get(b"k") == (b"new", 5)


def test_reading_at_a_sequence_sees_the_older_version():
    table = Memtable(order=4)
    table.add(b"k", b"old", 1)
    table.add(b"k", b"new", 5)
    assert table.get(b"k", max_seq=4) == (b"old", 1)
    assert table.get(b"k", max_seq=0) is None


def test_tombstone_is_a_visible_version():
    table = Memtable(order=4)
    table.add(b"k", b"v", 1)
    table.add(b"k", None, 2)
    assert table.get(b"k") == (None, 2)
    assert table.get(b"k", max_seq=1) == (b"v", 1)


def test_lookup_does_not_leak_into_the_next_key():
    table = Memtable(order=4)
    table.add(b"aaa", b"1", 1)
    table.add(b"bbb", b"2", 2)
    assert table.get(b"aab") is None


def test_scan_orders_by_key_then_newest_first():
    table = Memtable(order=4)
    for key, seq in [(b"b", 1), (b"a", 2), (b"b", 3), (b"a", 4)]:
        table.add(key, b"v", seq)
    assert [(k, s) for k, _, s in table.scan()] == [
        (b"a", 4), (b"a", 2), (b"b", 3), (b"b", 1)]


def test_range_filters_by_user_key():
    table = Memtable(order=4)
    for i in range(10):
        table.add(b"k%d" % i, b"v", i + 1)
    keys = [key for key, _, _ in table.range(b"k3", b"k6")]
    assert keys == [b"k3", b"k4", b"k5"]


def test_range_includes_every_version_in_the_window():
    table = Memtable(order=4)
    table.add(b"k", b"1", 1)
    table.add(b"k", b"2", 2)
    assert len(list(table.range(b"k", b"l"))) == 2


def test_size_accounting_grows_with_payload():
    table = Memtable(order=4)
    before = table.size_bytes
    table.add(b"key", b"x" * 1000, 1)
    assert table.size_bytes > before + 1000


def test_tombstones_are_cheap_to_account_for():
    table = Memtable(order=4)
    table.add(b"key", None, 1)
    assert 0 < table.size_bytes < 200


def test_entry_and_version_counts_differ_on_overwrite():
    table = Memtable(order=4)
    for seq in range(1, 6):
        table.add(b"k", b"v", seq)
    assert table.entries == 5
    assert len(table.tree) == 5         # every version is retained
    assert table.get(b"k")[1] == 5


def test_sequence_bounds_are_tracked():
    table = Memtable(order=4)
    for seq in (7, 3, 11):
        table.add(b"k%d" % seq, b"v", seq)
    assert table.smallest_seq == 3 and table.largest_seq == 11


def test_key_bounds_are_tracked():
    table = Memtable(order=4)
    for key in (b"m", b"a", b"z"):
        table.add(key, b"v", 1)
    assert table.min_key == b"a" and table.max_key == b"z"


def test_newest_seq_ignores_snapshots():
    table = Memtable(order=4)
    table.add(b"k", b"v", 4)
    table.add(b"k", b"v", 9)
    assert table.newest_seq(b"k") == 9
    assert table.newest_seq(b"absent") is None


def test_stats_expose_the_underlying_index():
    table = Memtable(order=4)
    for i in range(100):
        table.add(b"k%03d" % i, b"v", i + 1)
    stats = table.stats()
    assert stats["entries"] == 100
    assert stats["index"]["height"] >= 2
    assert stats["size_bytes"] > 0
