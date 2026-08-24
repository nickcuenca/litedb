"""Crash recovery.

These tests kill real processes. An in-process "simulated crash" still runs
``finally`` blocks, flushes buffered files and lets destructors go, so it proves
almost nothing; ``os._exit`` and ``Process.kill()` prove that whatever comes
back was made durable by the write-ahead log itself.
"""

import os
import subprocess
import sys
import time

from helpers import CHILD, ROOT, kv, run_child, small_options, temp_dir

from litedb import LiteDB
from litedb.wal import WriteAheadLog, segment_name


def reopen(path, **kwargs):
    settings = small_options(**kwargs)
    settings.pop("sync", None)
    return LiteDB(path, sync=kwargs.get("sync", "always"), **{
        key: value for key, value in settings.items() if key != "sync"})


def test_committed_writes_survive_a_killed_process():
    with temp_dir() as path:
        target = os.path.join(path, "db")
        proc = run_child([CHILD, target, "200", "exit-after-writes"])
        assert proc.returncode == 9         # died without closing the database

        db = reopen(target)
        assert len(db.scan()) == 200
        assert db.get("key00199") == {"i": 199}
        db.close()


def test_recovery_reports_a_clean_log():
    with temp_dir() as path:
        target = os.path.join(path, "db")
        run_child([CHILD, target, "50", "exit-after-writes"])
        db = reopen(target)
        recovery = db.stats()["recovery"]
        assert recovery["clean"] is True
        assert recovery["entries"] >= 50
        db.close()


def test_a_prefix_survives_a_crash_mid_run():
    with temp_dir() as path:
        target = os.path.join(path, "db")
        proc = run_child([CHILD, target, "100", "exit-mid-batch"])
        written = int(proc.stdout.split()[-1])

        db = reopen(target)
        for i in range(written):
            assert db.get("key%05d" % i) == {"i": i}, "lost an acknowledged write"
        db.close()


def test_database_is_writable_after_a_crash():
    with temp_dir() as path:
        target = os.path.join(path, "db")
        run_child([CHILD, target, "60", "exit-after-writes"])

        db = reopen(target)
        db.set("written-after-recovery", True)
        db.close()

        db = reopen(target)
        assert db.get("written-after-recovery") is True
        assert db.get("key00059") == {"i": 59}
        db.close()


def test_externally_killed_writer_loses_nothing_acknowledged():
    """SIGKILL equivalent: the process gets no chance to clean up at all."""
    with temp_dir() as path:
        target = os.path.join(path, "db")
        env = dict(os.environ, PYTHONPATH=ROOT)
        proc = subprocess.Popen([sys.executable, CHILD, target, "0", "forever"],
                                stdout=subprocess.PIPE, text=True, env=env)
        try:
            reported = 0
            deadline = time.time() + 30
            while reported < 50 and time.time() < deadline:
                line = proc.stdout.readline()
                if not line:
                    break
                reported = int(line.strip())
        finally:
            proc.kill()
            proc.wait(timeout=30)

        assert reported >= 50, "child never got going"
        db = reopen(target)
        for i in range(reported):
            assert db.get("key%05d" % i) == {"i": i}
        db.close()


def test_recovery_is_idempotent():
    with temp_dir() as path:
        target = os.path.join(path, "db")
        run_child([CHILD, target, "80", "exit-after-writes"])
        for _ in range(3):
            db = reopen(target)
            assert len(db.scan()) == 80
            db.close(flush=False)


def test_a_torn_tail_costs_only_the_torn_record():
    with temp_dir() as path:
        target = os.path.join(path, "db")
        run_child([CHILD, target, "40", "exit-after-writes"])

        segments = sorted(name for name in os.listdir(target) if name.startswith("wal-"))
        newest = os.path.join(target, segments[-1])
        with open(newest, "r+b") as handle:         # simulate a half-written frame
            handle.truncate(os.path.getsize(newest) - 5)

        db = reopen(target)
        assert db.stats()["recovery"]["clean"] is False
        assert len(db.scan()) >= 39                 # only the torn record is lost
        db.set("still-usable", 1)
        db.close()

        db = reopen(target)
        assert db.get("still-usable") == 1
        assert db.stats()["recovery"]["clean"] is True
        db.close()


def test_a_half_written_transaction_is_never_partially_applied():
    """One frame per transaction means a torn frame loses all of it, not half."""
    with temp_dir() as path:
        target = os.path.join(path, "db")
        db = LiteDB(target, **small_options(sync="always"))
        db.set("before", 1)
        db.close()

        log = WriteAheadLog(target, sync="always")
        log.append(999, [(b"a", b"1", 999), (b"b", b"2", 999), (b"c", b"3", 999)])
        log.close()

        path_to_segment = os.path.join(target, segment_name(log.segment_id))
        with open(path_to_segment, "r+b") as handle:
            handle.truncate(os.path.getsize(path_to_segment) - 4)

        db = LiteDB(target, **small_options(sync="always"))
        assert db.get("before") == 1
        assert db.get("a") is None and db.get("b") is None and db.get("c") is None
        db.close()


def test_flushed_data_survives_without_any_wal():
    """Once a flush completes, the SSTables alone hold the data."""
    with temp_dir() as path:
        target = os.path.join(path, "db")
        db = LiteDB(target, **small_options(sync="always"))
        db.write_batch(sets=kv(50))
        db.flush()
        db.close()

        for name in os.listdir(target):
            if name.startswith("wal-"):
                os.remove(os.path.join(target, name))

        db = LiteDB(target, **small_options(sync="always"))
        assert len(db.scan()) == 50
        db.close()


def test_crash_between_flush_and_manifest_leaves_no_debris():
    """The install is a rename, so a crash before it just orphans a file."""
    with temp_dir() as path:
        target = os.path.join(path, "db")
        db = LiteDB(target, **small_options())
        db.write_batch(sets=kv(30))
        db.flush()
        db.close()

        stray = os.path.join(target, "090909.sst")
        with open(stray, "wb") as handle:
            handle.write(b"LITESST1 half a table and then nothing")

        db = LiteDB(target, **small_options())
        assert not os.path.exists(stray)
        assert len(db.scan()) == 30
        db.close()


def test_recovery_replays_many_segments():
    with temp_dir() as path:
        target = os.path.join(path, "db")
        db = LiteDB(target, **small_options(sync="never", memtable_bytes=256))
        expected = kv(300)
        for key, value in expected.items():
            db.set(key, value)
        db.engine.wal.sync()
        db.engine._freeze_memtable()            # frozen, but never flushed
        db.engine.wal.sync()

        db = LiteDB(target, **small_options(sync="never"))
        assert dict(db.scan()) == expected
        db.close()


def test_sequence_numbers_keep_climbing_after_recovery():
    with temp_dir() as path:
        target = os.path.join(path, "db")
        run_child([CHILD, target, "25", "exit-after-writes"])
        db = reopen(target)
        before = db.stats()["sequence"]
        db.set("next", 1)
        assert db.stats()["sequence"] > before
        db.close()
