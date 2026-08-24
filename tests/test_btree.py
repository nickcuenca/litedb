"""B+-tree: ordering, splitting, merging, and the invariants that prove it."""

import random

from helpers import raises

from litedb.btree import BPlusTree


def test_empty_tree_reports_nothing():
    tree = BPlusTree(order=4)
    assert len(tree) == 0
    assert tree.get("missing") is None
    assert list(tree.items()) == []
    assert tree.min_key() is None and tree.max_key() is None
    tree.validate()


def test_order_below_three_is_rejected():
    with raises(ValueError, match="order"):
        BPlusTree(order=2)


def test_insert_and_get_round_trip():
    tree = BPlusTree(order=4)
    for i in range(50):
        tree.insert(i, "v%d" % i)
    assert all(tree.get(i) == "v%d" % i for i in range(50))
    assert tree.get(999) is None
    assert tree.get(999, "fallback") == "fallback"


def test_insert_returns_whether_key_was_new():
    tree = BPlusTree(order=4)
    assert tree.insert("a", 1) is True
    assert tree.insert("a", 2) is False
    assert tree.get("a") == 2
    assert len(tree) == 1


def test_overwrite_does_not_grow_the_tree():
    tree = BPlusTree(order=4)
    for _ in range(100):
        tree.insert("same", 1)
    assert len(tree) == 1
    assert tree.height == 1


def test_keys_come_back_sorted_regardless_of_insert_order():
    tree = BPlusTree(order=5)
    keys = list(range(200))
    random.Random(7).shuffle(keys)
    for key in keys:
        tree.insert(key, key)
    assert [key for key, _ in tree.items()] == sorted(keys)


def test_splitting_increases_height():
    tree = BPlusTree(order=3)
    assert tree.height == 1
    for i in range(100):
        tree.insert(i, i)
    assert tree.height > 3
    assert tree.splits > 0


def test_invariants_hold_after_every_insert():
    tree = BPlusTree(order=3)
    for i in random.Random(1).sample(range(300), 300):
        tree.insert(i, i)
        tree.validate()


def test_invariants_hold_after_every_delete():
    tree = BPlusTree(order=3)
    keys = list(range(200))
    for key in keys:
        tree.insert(key, key)
    random.Random(2).shuffle(keys)
    for key in keys:
        assert tree.delete(key) is True
        tree.validate()
    assert len(tree) == 0


def test_delete_missing_key_is_a_no_op():
    tree = BPlusTree(order=4)
    tree.insert("a", 1)
    assert tree.delete("zzz") is False
    assert len(tree) == 1


def test_deletes_trigger_merges_and_borrows():
    tree = BPlusTree(order=5)       # min 2 keys per node, so underflow is reachable
    for i in range(120):
        tree.insert(i, i)
    for i in range(0, 120, 2):
        tree.delete(i)
    tree.validate()
    assert tree.merges > 0 or tree.borrows > 0
    assert sorted(k for k, _ in tree.items()) == list(range(1, 120, 2))


def test_tree_shrinks_back_to_a_single_leaf():
    tree = BPlusTree(order=3)
    for i in range(50):
        tree.insert(i, i)
    tall = tree.height
    for i in range(50):
        tree.delete(i)
    assert tall > 1 and tree.height == 1
    tree.validate()


def test_range_scan_is_half_open():
    tree = BPlusTree(order=4)
    for i in range(20):
        tree.insert(i, i)
    assert [k for k, _ in tree.range(5, 9)] == [5, 6, 7, 8]
    assert [k for k, _ in tree.range(5, 9, inclusive_end=True)] == [5, 6, 7, 8, 9]


def test_range_scan_handles_open_ends():
    tree = BPlusTree(order=4)
    for i in range(20):
        tree.insert(i, i)
    assert [k for k, _ in tree.range(None, 3)] == [0, 1, 2]
    assert [k for k, _ in tree.range(17, None)] == [17, 18, 19]
    assert len(list(tree.range())) == 20


def test_range_scan_spans_many_leaves():
    tree = BPlusTree(order=3)
    for i in range(500):
        tree.insert(i, i)
    assert [k for k, _ in tree.range(100, 400)] == list(range(100, 400))


def test_range_start_between_existing_keys():
    tree = BPlusTree(order=4)
    for i in range(0, 100, 10):
        tree.insert(i, i)
    assert [k for k, _ in tree.range(35, 65)] == [40, 50, 60]


def test_min_and_max_keys():
    tree = BPlusTree(order=3)
    for i in random.Random(3).sample(range(100), 100):
        tree.insert(i, i)
    assert tree.min_key() == 0
    assert tree.max_key() == 99


def test_tuple_keys_sort_by_component():
    """The engine keys the memtable by ``(key, -seq)``; that must order right."""
    tree = BPlusTree(order=4)
    for key in [(b"b", -2), (b"a", -1), (b"b", -1), (b"a", -3)]:
        tree.insert(key, key)
    assert [k for k, _ in tree.items()] == [(b"a", -3), (b"a", -1), (b"b", -2), (b"b", -1)]


def test_dict_style_access():
    tree = BPlusTree(order=4)
    tree["k"] = "v"
    assert tree["k"] == "v"
    assert "k" in tree and "nope" not in tree
    del tree["k"]
    assert "k" not in tree
    with raises(KeyError):
        tree["k"]


def test_clear_empties_the_tree():
    tree = BPlusTree(order=3)
    for i in range(50):
        tree.insert(i, i)
    tree.clear()
    assert len(tree) == 0 and list(tree.items()) == []
    tree.validate()


def test_stats_report_structure():
    tree = BPlusTree(order=4)
    for i in range(100):
        tree.insert(i, i)
    stats = tree.stats()
    assert stats["size"] == 100
    assert stats["leaf_nodes"] >= 1
    assert stats["height"] == tree.height
    assert stats["splits"] > 0


def test_height_grows_logarithmically_not_linearly():
    """A B+-tree of order 64 should stay shallow: that is the whole point."""
    tree = BPlusTree(order=64)
    for i in range(20000):
        tree.insert(i, i)
    assert tree.height <= 4
    tree.validate()


def test_interleaved_inserts_and_deletes_stay_consistent():
    tree = BPlusTree(order=3)
    reference = {}
    rng = random.Random(11)
    for step in range(2000):
        key = rng.randrange(60)
        if rng.random() < 0.6:
            tree.insert(key, step)
            reference[key] = step
        else:
            expected = key in reference
            assert tree.delete(key) is expected
            reference.pop(key, None)
        if step % 50 == 0:
            tree.validate()
    tree.validate()
    assert dict(tree.items()) == reference


def test_leaf_chain_survives_heavy_churn():
    tree = BPlusTree(order=3)
    rng = random.Random(5)
    keys = list(range(300))
    for key in keys:
        tree.insert(key, key)
    for key in rng.sample(keys, 150):
        tree.delete(key)
    for key in rng.sample(keys, 100):
        tree.insert(key, key)
    tree.validate()
    scanned = [k for k, _ in tree.items()]
    assert scanned == sorted(set(scanned))
