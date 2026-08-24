"""LSM engine: flushing, levels, compaction, garbage collection, manifest."""

import os

from helpers import kv, small_options, temp_db, temp_dir

from litedb import LiteDB


def levels(db):
    return {level["level"]: level["tables"] for level in db.stats()["levels"]}


def test_writes_land_in_the_memtable_first():
    with temp_db() as db:
        db.set("a", 1)
        assert db.stats()["memtable"]["entries"] == 1
        assert levels(db).get(0, 0) == 0


def test_flush_moves_the_memtable_to_level_zero():
    with temp_db() as db:
        db.write_batch(sets=kv(20))
        db.flush()
        assert levels(db)[0] >= 1
        assert db.stats()["memtable"]["entries"] == 0


def test_data_is_readable_after_a_flush():
    with temp_db() as db:
        db.write_batch(sets=kv(50))
        db.flush()
        assert db.get("key00025") == 25
        assert len(db.scan()) == 50


def test_memtable_freezes_itself_when_it_fills():
    with temp_db(memtable_bytes=512) as db:
        for key, value in kv(200).items():
            db.set(key, value)
        assert db.stats()["counters"]["flushes"] > 1


def test_level_zero_pressure_triggers_compaction():
    with temp_db(memtable_bytes=256, level0_trigger=2) as db:
        for key, value in kv(300).items():
            db.set(key, value)
        db.flush()
        assert db.stats()["counters"]["compactions"] > 0
        assert levels(db).get(1, 0) > 0


def test_compaction_preserves_every_live_key():
    with temp_db(memtable_bytes=256, level0_trigger=2) as db:
        expected = kv(400)
        for key, value in expected.items():
            db.set(key, value)
        db.compact()
        assert dict(db.scan()) == expected


def test_compaction_drops_shadowed_versions():
    with temp_db(memtable_bytes=256, level0_trigger=2) as db:
        for round_number in range(6):
            for key in kv(40):
                db.set(key, round_number)
        db.compact()
        stats = db.stats()
        assert stats["counters"]["versions_dropped"] > 0
        # Six versions of forty keys collapse toward one version each.
        assert sum(level["entries"] for level in stats["levels"]) <= 80
        assert all(value == 5 for _, value in db.scan())


def test_compaction_drops_tombstones_at_the_bottom_level():
    with temp_db(memtable_bytes=256, level0_trigger=2) as db:
        for key in kv(60):
            db.set(key, 1)
        for key in list(kv(60))[:30]:
            db.delete(key)
        db.compact()
        assert db.stats()["counters"]["tombstones_dropped"] > 0
        assert len(db.scan()) == 30


def test_deleted_keys_stay_deleted_through_compaction():
    with temp_db(memtable_bytes=256, level0_trigger=2) as db:
        db.write_batch(sets=kv(100))
        db.flush()
        db.delete("key00050")
        db.compact()
        assert db.get("key00050") is None
        assert "key00050" not in db


def test_compaction_leaves_one_populated_level():
    with temp_db(memtable_bytes=256, level0_trigger=2) as db:
        for key, value in kv(300).items():
            db.set(key, value)
        db.compact()
        populated = [level for level in db.stats()["levels"] if level["tables"]]
        assert len(populated) == 1


def test_reads_fall_through_the_levels_in_order():
    """The newest version must win even when an older one lives deeper."""
    with temp_db(memtable_bytes=256, level0_trigger=2) as db:
        db.set("k", "old")
        db.flush()
        db.set("k", "new")
        db.flush()
        assert db.get("k") == "new"
        db.compact()
        assert db.get("k") == "new"


def test_manifest_is_written_and_reloaded():
    with temp_dir() as path:
        target = os.path.join(path, "db")
        db = LiteDB(target, **small_options())
        db.write_batch(sets=kv(50))
        db.flush()
        db.close()
        assert os.path.exists(os.path.join(target, "MANIFEST"))

        db = LiteDB(target, **small_options())
        assert db.get("key00010") == 10
        assert sum(level["tables"] for level in db.stats()["levels"]) >= 1
        db.close()


def test_orphan_tables_are_swept_at_startup():
    """A table the manifest does not name is debris from a crashed flush."""
    with temp_dir() as path:
        target = os.path.join(path, "db")
        db = LiteDB(target, **small_options())
        db.write_batch(sets=kv(20))
        db.flush()
        db.close()

        orphan = os.path.join(target, "999999.sst")
        with open(orphan, "wb") as handle:
            handle.write(b"debris")

        db = LiteDB(target, **small_options())
        assert not os.path.exists(orphan)
        db.close()


def test_wal_segments_are_released_once_data_is_durable():
    with temp_dir() as path:
        target = os.path.join(path, "db")
        db = LiteDB(target, **small_options(memtable_bytes=256))
        for key, value in kv(200).items():
            db.set(key, value)
        db.flush()
        segments = [name for name in os.listdir(target) if name.startswith("wal-")]
        assert len(segments) == 1       # only the active one survives
        db.close()


def test_scan_merges_memtable_and_disk():
    with temp_db(memtable_bytes=256) as db:
        db.write_batch(sets=kv(30, prefix="a"))
        db.flush()
        db.write_batch(sets=kv(30, prefix="b"))
        keys = [key for key, _ in db.scan()]
        assert keys == sorted(keys) and len(keys) == 60


def test_scan_respects_limit_and_bounds():
    with temp_db() as db:
        db.write_batch(sets=kv(100))
        assert len(db.scan(limit=10)) == 10
        window = db.scan("key00020", "key00030")
        assert [key for key, _ in window] == ["key%05d" % i for i in range(20, 30)]


def test_bloom_filters_reject_absent_keys():
    with temp_db(memtable_bytes=256, level0_trigger=2) as db:
        db.write_batch(sets=kv(200))
        db.compact()
        for i in range(200):
            assert db.get("absent%05d" % i) is None


def test_engine_survives_many_flush_compact_cycles():
    with temp_db(memtable_bytes=256, level0_trigger=2) as db:
        expected = {}
        for cycle in range(10):
            batch = kv(30, start=cycle * 30)
            expected.update(batch)
            db.write_batch(sets=batch)
            db.flush()
        db.compact()
        assert dict(db.scan()) == expected


def test_background_compaction_reaches_the_same_state():
    with temp_dir() as path:
        db = LiteDB(os.path.join(path, "db"),
                    **small_options(background_compaction=True, memtable_bytes=256))
        expected = kv(400)
        for key, value in expected.items():
            db.set(key, value)
        db.engine.wait_for_idle()
        db.engine.raise_background_error()
        assert dict(db.scan()) == expected
        db.close()


def test_stats_report_engine_internals():
    with temp_db() as db:
        db.write_batch(sets=kv(10))
        stats = db.stats()
        assert stats["sequence"] >= 1
        assert stats["wal"]["frames_written"] >= 1
        assert "counters" in stats and "levels" in stats
        assert stats["recovery"]["clean"] is True
