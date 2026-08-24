"""Concurrency: readers against writers, and readers against the compactor.

The claim these tests defend is that a read never waits on a write and a write
never waits on a read. What can be tested deterministically is the consequence
of that design -- that no thread observes a torn, missing or stale-forever
value while flushes and compactions rearrange the files underneath it.
"""

import os
import random
import threading

from helpers import kv, small_options, temp_dir

from litedb import ConflictError, LiteDB


def concurrent_db(path, **overrides):
    settings = small_options(sync="never", memtable_bytes=512, level0_trigger=2,
                             background_compaction=True)
    settings.update(overrides)
    return LiteDB(os.path.join(path, "db"), **settings)


def run_all(workers):
    threads = [threading.Thread(target=worker) for worker in workers]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()


def test_parallel_readers_agree_with_the_writer():
    with temp_dir() as path:
        db = concurrent_db(path)
        try:
            db.write_batch(sets=kv(200))
            errors = []
            stop = threading.Event()

            def reader():
                rng = random.Random(threading.get_ident())
                try:
                    while not stop.is_set():
                        index = rng.randrange(200)
                        value = db.get("key%05d" % index)
                        assert value == index, "read %r for key %d" % (value, index)
                except Exception as exc:
                    errors.append(exc)

            readers = [reader] * 6
            threads = [threading.Thread(target=worker) for worker in readers]
            for thread in threads:
                thread.start()
            for i in range(200, 1200):
                db.set("key%05d" % i, i)
            stop.set()
            for thread in threads:
                thread.join()

            assert errors == []
            db.engine.raise_background_error()
        finally:
            db.close()


def test_scans_stay_sorted_while_compaction_runs():
    with temp_dir() as path:
        db = concurrent_db(path)
        try:
            db.write_batch(sets=kv(300))
            errors = []
            stop = threading.Event()

            def scanner():
                try:
                    while not stop.is_set():
                        keys = [key for key, _ in db.scan(limit=50)]
                        assert keys == sorted(keys)
                        assert len(keys) == len(set(keys)), "a key appeared twice"
                except Exception as exc:
                    errors.append(exc)

            threads = [threading.Thread(target=scanner) for _ in range(2)]
            for thread in threads:
                thread.start()
            for i in range(300, 900):
                db.set("key%05d" % i, i)
            db.compact()
            stop.set()
            for thread in threads:
                thread.join()

            assert errors == []
            db.engine.raise_background_error()
        finally:
            db.close()


def test_parallel_writers_do_not_lose_writes():
    with temp_dir() as path:
        db = concurrent_db(path)
        try:
            def writer(worker_id):
                def run():
                    for i in range(150):
                        db.set("w%d:%04d" % (worker_id, i), i)
                return run

            run_all([writer(worker) for worker in range(6)])
            db.engine.raise_background_error()
            assert len(db.scan()) == 900
            for worker in range(6):
                assert len(db.prefix("w%d:" % worker)) == 150
        finally:
            db.close()


def test_mixed_workload_stays_consistent():
    """Readers, writers and deleters at once; the survivors must be exact."""
    with temp_dir() as path:
        db = concurrent_db(path)
        try:
            db.write_batch(sets=kv(400))
            errors = []

            def deleter():
                try:
                    for i in range(0, 400, 4):
                        db.delete("key%05d" % i)
                except Exception as exc:
                    errors.append(exc)

            def updater():
                try:
                    for i in range(1, 400, 4):
                        db.set("key%05d" % i, "updated")
                except Exception as exc:
                    errors.append(exc)

            def reader():
                try:
                    for _ in range(500):
                        db.scan(limit=20)
                except Exception as exc:
                    errors.append(exc)

            run_all([deleter, updater, reader, reader])
            db.engine.wait_for_idle()
            db.engine.raise_background_error()

            assert errors == []
            assert len(db.scan()) == 300
            assert all(db.get("key%05d" % i) is None for i in range(0, 400, 4))
            assert all(db.get("key%05d" % i) == "updated" for i in range(1, 400, 4))
        finally:
            db.close()


def test_snapshot_isolation_holds_under_load():
    with temp_dir() as path:
        db = concurrent_db(path)
        try:
            db.write_batch(sets=kv(100))
            snapshot = db.snapshot()
            expected = snapshot.scan()

            def churner():
                for cycle in range(5):
                    for i in range(100):
                        db.set("key%05d" % i, "cycle%d" % cycle)

            run_all([churner, churner])
            db.engine.wait_for_idle()
            assert snapshot.scan() == expected
            snapshot.release()
            db.engine.raise_background_error()
        finally:
            db.close()


def test_transactions_under_contention_either_commit_or_conflict():
    with temp_dir() as path:
        db = concurrent_db(path)
        try:
            db.set("counter", 0)
            outcomes = {"committed": 0, "conflicted": 0}
            lock = threading.Lock()

            def worker():
                for _ in range(30):
                    txn = db.transaction()
                    try:
                        txn.set("counter", txn.get("counter") + 1)
                        txn.commit()
                        result = "committed"
                    except ConflictError:
                        result = "conflicted"
                    with lock:
                        outcomes[result] += 1

            run_all([worker] * 5)
            db.engine.raise_background_error()
            # Every commit incremented exactly once; conflicts changed nothing.
            assert db.get("counter") == outcomes["committed"]
            assert outcomes["committed"] + outcomes["conflicted"] == 150
        finally:
            db.close()


def test_data_is_intact_after_a_concurrent_run_and_reopen():
    with temp_dir() as path:
        db = concurrent_db(path)
        try:
            def writer(offset):
                def run():
                    for i in range(200):
                        db.set("key%05d" % (offset + i), offset + i)
                return run

            run_all([writer(0), writer(200), writer(400)])
            db.engine.wait_for_idle()
        finally:
            db.close()

        db = LiteDB(os.path.join(path, "db"), **small_options(sync="never"))
        try:
            assert dict(db.scan()) == kv(600)
        finally:
            db.close()
