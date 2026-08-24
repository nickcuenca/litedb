"""Snapshots, transactions, conflict detection and version garbage collection."""

import threading

from helpers import kv, raises, temp_db

from litedb import ConflictError
from litedb.mvcc import SnapshotRegistry, TransactionClosed


# ------------------------------------------------------------ snapshot registry

def test_registry_tracks_the_oldest_live_snapshot():
    registry = SnapshotRegistry()
    assert registry.oldest(default=-1) == -1
    registry.acquire(10)
    registry.acquire(4)
    assert registry.oldest() == 4
    registry.release(4)
    assert registry.oldest() == 10


def test_registry_counts_duplicate_snapshots():
    registry = SnapshotRegistry()
    registry.acquire(7)
    registry.acquire(7)
    registry.release(7)
    assert registry.oldest() == 7 and registry.active() == 1
    registry.release(7)
    assert registry.oldest() is None


def test_releasing_an_unknown_snapshot_is_harmless():
    registry = SnapshotRegistry()
    registry.release(99)
    assert registry.active() == 0


# -------------------------------------------------------------------- snapshots

def test_snapshot_does_not_see_later_writes():
    with temp_db() as db:
        db.set("k", "first")
        snapshot = db.snapshot()
        db.set("k", "second")
        assert snapshot.get("k") == "first"
        assert db.get("k") == "second"
        snapshot.release()


def test_snapshot_does_not_see_later_deletes():
    with temp_db() as db:
        db.set("k", "value")
        with db.snapshot() as snapshot:
            db.delete("k")
            assert snapshot.get("k") == "value"
            assert db.get("k") is None


def test_snapshot_scan_is_stable_while_writes_continue():
    with temp_db() as db:
        db.write_batch(sets=kv(20))
        with db.snapshot() as snapshot:
            before = snapshot.scan()
            db.write_batch(sets=kv(20, start=100))
            assert snapshot.scan() == before
            assert len(db.scan()) == 40


def test_snapshot_survives_a_flush_and_compaction():
    with temp_db(memtable_bytes=256, level0_trigger=2) as db:
        db.write_batch(sets=kv(50))
        with db.snapshot() as snapshot:
            for key in kv(50):
                db.set(key, "changed")
            db.compact()
            assert snapshot.get("key00010") == 10
        assert db.get("key00010") == "changed"


def test_snapshots_hold_back_version_collection():
    with temp_db(memtable_bytes=256, level0_trigger=2) as db:
        db.write_batch(sets=kv(40))
        db.flush()
        snapshot = db.snapshot()
        for _ in range(4):
            for key in kv(40):
                db.set(key, "new")
        db.compact()
        held = sum(level["entries"] for level in db.stats()["levels"])
        assert snapshot.get("key00000") == 0        # old version still reachable
        snapshot.release()

        db.compact()
        after = sum(level["entries"] for level in db.stats()["levels"])
        assert after < held                          # now it can be collected


# ----------------------------------------------------------------- transactions

def test_transaction_commits_on_clean_exit():
    with temp_db() as db:
        with db.transaction() as txn:
            txn.set("a", 1)
            txn.set("b", 2)
        assert db.get("a") == 1 and db.get("b") == 2


def test_transaction_rolls_back_on_exception():
    with temp_db() as db:
        db.set("a", "before")
        with raises(RuntimeError):
            with db.transaction() as txn:
                txn.set("a", "after")
                raise RuntimeError("boom")
        assert db.get("a") == "before"


def test_explicit_rollback_discards_writes():
    with temp_db() as db:
        txn = db.transaction()
        txn.set("a", 1)
        txn.rollback()
        assert db.get("a") is None


def test_transaction_reads_its_own_writes():
    with temp_db() as db:
        with db.transaction() as txn:
            txn.set("a", 1)
            assert txn.get("a") == 1
            txn.delete("a")
            assert txn.get("a") is None


def test_uncommitted_writes_are_invisible_to_others():
    with temp_db() as db:
        txn = db.transaction()
        txn.set("secret", 1)
        assert db.get("secret") is None
        txn.commit()
        assert db.get("secret") == 1


def test_transaction_scan_merges_its_own_writes():
    with temp_db() as db:
        db.write_batch(sets={"a": 1, "b": 2})
        with db.transaction() as txn:
            txn.set("c", 3)
            txn.delete("a")
            assert txn.scan() == [("b", 2), ("c", 3)]


def test_a_closed_transaction_cannot_be_reused():
    with temp_db() as db:
        txn = db.transaction()
        txn.set("a", 1)
        txn.commit()
        with raises(TransactionClosed):
            txn.set("a", 2)


def test_empty_transaction_commits_without_a_sequence():
    with temp_db() as db:
        txn = db.transaction()
        assert txn.commit() is None
        assert txn.state == "committed"


def test_transaction_is_atomic_across_many_keys():
    with temp_db() as db:
        with db.transaction() as txn:
            for key, value in kv(50).items():
                txn.set(key, value)
        assert len(db.scan()) == 50
        # One transaction, one sequence number for every key it wrote.
        assert db.stats()["sequence"] == 1


# ------------------------------------------------------------ conflict handling

def test_write_write_conflict_is_rejected():
    with temp_db() as db:
        db.set("balance", 100)
        first = db.transaction()
        second = db.transaction()
        first.set("balance", 90)
        second.set("balance", 80)
        first.commit()
        with raises(ConflictError, match="modified at sequence"):
            second.commit()
        assert db.get("balance") == 90


def test_conflicting_transaction_ends_aborted():
    with temp_db() as db:
        db.set("k", 1)
        first, second = db.transaction(), db.transaction()
        first.set("k", 2)
        second.set("k", 3)
        first.commit()
        with raises(ConflictError):
            second.commit()
        assert second.state == "aborted"
        assert db.stats()["counters"]["conflicts"] == 1


def test_disjoint_transactions_both_commit():
    with temp_db() as db:
        first, second = db.transaction(), db.transaction()
        first.set("a", 1)
        second.set("b", 2)
        first.commit()
        second.commit()
        assert db.get("a") == 1 and db.get("b") == 2


def test_conflict_detection_can_be_switched_off():
    """Last writer wins when the caller opts out of the check."""
    with temp_db() as db:
        db.set("k", 0)
        first = db.transaction(detect_conflicts=False)
        second = db.transaction(detect_conflicts=False)
        first.set("k", 1)
        second.set("k", 2)
        first.commit()
        second.commit()
        assert db.get("k") == 2


def test_deletes_participate_in_conflict_detection():
    with temp_db() as db:
        db.set("k", 1)
        first, second = db.transaction(), db.transaction()
        first.delete("k")
        second.set("k", 2)
        first.commit()
        with raises(ConflictError):
            second.commit()


def test_concurrent_increments_lose_no_updates():
    """The classic lost-update race: every loser must be told it lost."""
    with temp_db(sync="never") as db:
        db.set("counter", 0)
        committed = []
        conflicts = []
        barrier = threading.Barrier(8)

        def worker():
            barrier.wait()
            for _ in range(20):
                txn = db.transaction()
                try:
                    txn.set("counter", txn.get("counter") + 1)
                    txn.commit()
                    committed.append(1)
                    return
                except ConflictError:
                    conflicts.append(1)
            txn.rollback()

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        assert db.get("counter") == len(committed)
        assert len(committed) == 8          # every worker eventually succeeded


def test_readers_are_never_blocked_by_a_writer():
    """A long-lived writer must not stall readers, and must not be seen early."""
    with temp_db(sync="never") as db:
        db.set("k", "initial")
        txn = db.transaction()
        txn.set("k", "pending")
        reads = []
        for _ in range(200):
            reads.append(db.get("k"))
        assert set(reads) == {"initial"}
        txn.commit()
        assert db.get("k") == "pending"
