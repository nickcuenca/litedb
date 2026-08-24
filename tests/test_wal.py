"""Write-ahead log: framing, durability, segment lifecycle, torn-write recovery."""

import os

from helpers import raises, temp_dir

from litedb.wal import MAGIC, WriteAheadLog, segment_name


def entries(*keys):
    return [(k if isinstance(k, bytes) else k.encode(), b"v", 1) for k in keys]


def test_new_log_starts_with_one_segment():
    with temp_dir() as path:
        log = WriteAheadLog(path, sync="never")
        assert log.segment_ids() == [1]
        assert os.path.getsize(os.path.join(path, segment_name(1))) == len(MAGIC)
        log.close()


def test_invalid_sync_policy_is_rejected():
    with temp_dir() as path:
        with raises(ValueError, match="sync must be"):
            WriteAheadLog(path, sync="sometimes")


def test_append_then_replay_returns_what_went_in():
    with temp_dir() as path:
        log = WriteAheadLog(path, sync="never")
        log.append(1, entries("a", "b"))
        log.append(2, entries("c"))
        log.close()

        log = WriteAheadLog(path, sync="never")
        batches = list(log.replay())
        assert [seq for seq, _ in batches] == [1, 2]
        assert [e[0] for e in batches[0][1]] == [b"a", b"b"]
        log.close()


def test_replay_of_an_empty_log_yields_nothing():
    with temp_dir() as path:
        log = WriteAheadLog(path, sync="never")
        assert list(log.replay()) == []
        log.close()


def test_reopening_appends_rather_than_truncating():
    with temp_dir() as path:
        log = WriteAheadLog(path, sync="never")
        log.append(1, entries("a"))
        log.close()
        log = WriteAheadLog(path, sync="never")
        log.append(2, entries("b"))
        log.close()
        log = WriteAheadLog(path, sync="never")
        assert len(list(log.replay())) == 2
        log.close()


def test_sync_always_fsyncs_every_commit():
    with temp_dir() as path:
        log = WriteAheadLog(path, sync="always")
        for i in range(5):
            log.append(i, entries("k%d" % i))
        assert log.syncs == 5
        log.close()


def test_sync_never_defers_every_fsync():
    with temp_dir() as path:
        log = WriteAheadLog(path, sync="never")
        for i in range(5):
            log.append(i, entries("k%d" % i))
        assert log.syncs == 0
        log.close()
        assert log.syncs == 1       # one flush on close


def test_rotate_seals_a_segment_and_starts_the_next():
    with temp_dir() as path:
        log = WriteAheadLog(path, sync="never")
        log.append(1, entries("a"))
        sealed = log.rotate()
        assert sealed == 1 and log.segment_id == 2
        log.append(2, entries("b"))
        assert log.segment_ids() == [1, 2]
        log.close()


def test_replay_spans_segments_in_order():
    with temp_dir() as path:
        log = WriteAheadLog(path, sync="never")
        for i in range(1, 6):
            log.append(i, entries("k%d" % i))
            log.rotate()
        assert [seq for seq, _ in log.replay()] == [1, 2, 3, 4, 5]
        log.close()


def test_release_drops_sealed_segments_only():
    with temp_dir() as path:
        log = WriteAheadLog(path, sync="never")
        log.append(1, entries("a"))
        sealed = log.rotate()
        log.append(2, entries("b"))
        assert log.release_through(sealed) == 1
        assert log.segment_ids() == [2]
        assert [seq for seq, _ in log.replay()] == [2]
        log.close()


def test_release_never_deletes_the_active_segment():
    with temp_dir() as path:
        log = WriteAheadLog(path, sync="never")
        log.append(1, entries("a"))
        assert log.release_through(99) == 0
        assert log.segment_ids() == [1]
        log.close()


def test_torn_tail_is_ignored_and_the_prefix_survives():
    """A half-written frame is what losing power mid-write actually leaves."""
    with temp_dir() as path:
        log = WriteAheadLog(path, sync="never")
        log.append(1, entries("a"))
        log.append(2, entries("b"))
        log.close()

        target = os.path.join(path, segment_name(1))
        with open(target, "r+b") as handle:      # chop the last frame in half
            size = os.path.getsize(target)
            handle.truncate(size - 6)

        log = WriteAheadLog(path, sync="never")
        recovered = list(log.replay())
        assert [seq for seq, _ in recovered] == [1]
        assert not log.last_report.clean
        log.close()


def test_bit_flip_fails_the_checksum():
    with temp_dir() as path:
        log = WriteAheadLog(path, sync="never")
        log.append(1, entries("first"))
        log.append(2, entries("second"))
        log.close()

        target = os.path.join(path, segment_name(1))
        with open(target, "r+b") as handle:
            handle.seek(-4, os.SEEK_END)         # corrupt the payload, not the header
            handle.write(b"\x00\x00\x00\x00")

        log = WriteAheadLog(path, sync="never")
        assert [seq for seq, _ in log.replay()] == [1]
        log.close()


def test_truncating_corruption_makes_the_log_writable_again():
    with temp_dir() as path:
        log = WriteAheadLog(path, sync="never")
        log.append(1, entries("a"))
        log.close()
        with open(os.path.join(path, segment_name(1)), "ab") as handle:
            handle.write(b"garbage that is not a frame")

        log = WriteAheadLog(path, sync="never")
        list(log.replay())
        trimmed = log.truncate_corruption()
        assert trimmed > 0
        log.append(2, entries("b"))
        log.close()

        log = WriteAheadLog(path, sync="never")
        assert [seq for seq, _ in log.replay()] == [1, 2]
        assert log.last_report.clean
        log.close()


def test_missing_magic_makes_a_segment_unreadable():
    with temp_dir() as path:
        log = WriteAheadLog(path, sync="never")
        log.append(1, entries("a"))
        log.close()
        with open(os.path.join(path, segment_name(1)), "r+b") as handle:
            handle.seek(0)
            handle.write(b"XXXXXXXX")

        log = WriteAheadLog(path, sync="never")
        assert list(log.replay()) == []
        assert log.last_report.corrupt_segment == 1
        log.close()


def test_oversized_transaction_is_refused():
    with temp_dir() as path:
        log = WriteAheadLog(path, sync="never")
        huge = [(b"k", b"x" * (65 * 1024 * 1024), 1)]
        with raises(ValueError, match="frame limit"):
            log.append(1, huge)
        log.close()


def test_recovery_report_counts_what_it_read():
    with temp_dir() as path:
        log = WriteAheadLog(path, sync="never")
        log.append(1, entries("a", "b", "c"))
        log.append(2, entries("d"))
        log.close()

        log = WriteAheadLog(path, sync="never")
        list(log.replay())
        report = log.last_report
        assert report.batches == 2 and report.entries == 4
        assert report.bytes_read > 0 and report.clean
        assert "clean=True" in repr(report)
        log.close()


def test_stats_track_write_volume():
    with temp_dir() as path:
        log = WriteAheadLog(path, sync="never")
        written = sum(log.append(i, entries("k%d" % i)) for i in range(10))
        stats = log.stats()
        assert stats["frames_written"] == 10
        assert stats["bytes_written"] == written
        assert stats["sync_policy"] == "never"
        log.close()


def test_context_manager_closes_the_log():
    with temp_dir() as path:
        with WriteAheadLog(path, sync="never") as log:
            log.append(1, entries("a"))
        assert log._file is None
