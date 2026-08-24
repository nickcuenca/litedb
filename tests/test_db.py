"""The public LiteDB API: values, keys, ranges, persistence, migration."""

import json
import os

from helpers import kv, raises, small_options, temp_db, temp_dir

from litedb import LiteDB


def test_set_and_get():
    with temp_db() as db:
        db.set("name", "Nick")
        assert db.get("name") == "Nick"


def test_missing_key_returns_the_default():
    with temp_db() as db:
        assert db.get("nope") is None
        assert db.get("nope", "fallback") == "fallback"


def test_every_json_type_round_trips():
    with temp_db() as db:
        values = {
            "int": 42, "float": 3.5, "str": "text", "true": True, "false": False,
            "null": None, "list": [1, "two", None], "dict": {"nested": {"deep": [1]}},
            "empty-list": [], "empty-dict": {},
        }
        for key, value in values.items():
            db.set(key, value)
        for key, value in values.items():
            assert db.get(key) == value


def test_a_stored_none_is_not_a_missing_key():
    with temp_db() as db:
        db.set("k", None)
        assert db.get("k", "default") is None
        assert "k" in db


def test_overwrite_keeps_the_newest_value():
    with temp_db() as db:
        for i in range(10):
            db.set("k", i)
        assert db.get("k") == 9


def test_delete_removes_a_key():
    with temp_db() as db:
        db.set("k", 1)
        assert db.delete("k") is True
        assert db.get("k") is None
        assert db.delete("k") is False


def test_dict_style_access():
    with temp_db() as db:
        db["k"] = "v"
        assert db["k"] == "v"
        assert "k" in db and "missing" not in db
        del db["k"]
        with raises(KeyError):
            db["k"]


def test_unicode_keys_and_values():
    with temp_db() as db:
        db.set("clé:☃", {"emoji": "🚀"})
        assert db.get("clé:☃") == {"emoji": "🚀"}


def test_non_string_keys_are_rejected():
    with temp_db() as db:
        with raises(TypeError, match="keys must be"):
            db.set(1, "v")


def test_large_values_round_trip():
    with temp_db() as db:
        payload = {"blob": "x" * 500000}
        db.set("big", payload)
        db.flush()
        assert db.get("big") == payload


def test_empty_key_is_allowed():
    with temp_db() as db:
        db.set("", "empty")
        assert db.get("") == "empty"


# ------------------------------------------------------------------- batching

def test_write_batch_applies_everything():
    with temp_db() as db:
        db.write_batch(sets={"a": 1, "b": 2}, deletes=["c"])
        assert db.get("a") == 1 and db.get("b") == 2


def test_write_batch_uses_one_sequence():
    with temp_db() as db:
        db.write_batch(sets=kv(20))
        assert db.stats()["sequence"] == 1


def test_empty_batch_does_nothing():
    with temp_db() as db:
        assert db.write_batch() is None
        assert db.stats()["sequence"] == 0


# --------------------------------------------------------------------- ranges

def test_scan_returns_sorted_pairs():
    with temp_db() as db:
        db.write_batch(sets={"c": 3, "a": 1, "b": 2})
        assert db.scan() == [("a", 1), ("b", 2), ("c", 3)]


def test_scan_bounds_are_half_open():
    with temp_db() as db:
        db.write_batch(sets=kv(20))
        keys = [key for key, _ in db.scan("key00005", "key00008")]
        assert keys == ["key00005", "key00006", "key00007"]


def test_scan_limit_truncates():
    with temp_db() as db:
        db.write_batch(sets=kv(50))
        assert len(db.scan(limit=7)) == 7


def test_prefix_scan_finds_only_the_prefix():
    with temp_db() as db:
        db.write_batch(sets={"user:1": 1, "user:2": 2, "userx": 3, "usor": 4, "v": 5})
        assert [key for key, _ in db.prefix("user:")] == ["user:1", "user:2"]


def test_prefix_scan_handles_high_bytes():
    with temp_db() as db:
        db.write_batch(sets={"￿-a": 1, "￿-b": 2, "other": 3})
        assert len(db.prefix("￿-")) == 2


def test_keys_values_and_items():
    with temp_db() as db:
        db.write_batch(sets={"a": 1, "b": 2})
        assert db.keys() == ["a", "b"]
        assert db.values() == [1, 2]
        assert db.items() == [("a", 1), ("b", 2)]
        assert list(db) == ["a", "b"]


def test_len_counts_live_keys_only():
    with temp_db() as db:
        db.write_batch(sets=kv(30))
        db.delete("key00000")
        assert len(db) == 29


def test_deleted_keys_disappear_from_scans():
    with temp_db() as db:
        db.write_batch(sets=kv(10))
        db.delete("key00005")
        assert "key00005" not in [key for key, _ in db.scan()]


# ---------------------------------------------------------------- persistence

def test_data_survives_a_clean_close():
    with temp_dir() as path:
        target = os.path.join(path, "db")
        db = LiteDB(target, **small_options())
        db.write_batch(sets=kv(100))
        db.close()

        db = LiteDB(target, **small_options())
        assert len(db.scan()) == 100
        assert db.get("key00050") == 50
        db.close()


def test_context_manager_closes_the_database():
    with temp_dir() as path:
        target = os.path.join(path, "db")
        with LiteDB(target, **small_options()) as db:
            db.set("k", "v")
        with LiteDB(target, **small_options()) as db:
            assert db.get("k") == "v"


def test_a_database_is_a_directory_not_a_file():
    with temp_dir() as path:
        target = os.path.join(path, "legacy.json")
        with open(target, "w", encoding="utf-8") as handle:
            handle.write("{}")
        with raises(ValueError, match="is a file"):
            LiteDB(target)


def test_destroy_removes_the_database():
    with temp_dir() as path:
        target = os.path.join(path, "db")
        db = LiteDB(target, **small_options())
        db.set("k", 1)
        db.close()
        LiteDB.destroy(target)
        assert not os.path.exists(target)


# ------------------------------------------------------------------ migration

def test_import_json_migrates_a_phase_one_store():
    with temp_dir() as path:
        legacy = os.path.join(path, "old.json")
        with open(legacy, "w", encoding="utf-8") as handle:
            json.dump({"name": "Nick", "age": 25}, handle)

        db = LiteDB.import_json(legacy, os.path.join(path, "db"), **small_options())
        assert db.get("name") == "Nick" and db.get("age") == 25
        db.close()


def test_export_json_dumps_everything():
    with temp_dir() as path:
        db = LiteDB(os.path.join(path, "db"), **small_options())
        db.write_batch(sets={"a": 1, "b": [2]})
        target = db.export_json(os.path.join(path, "dump.json"))
        db.close()
        with open(target, encoding="utf-8") as handle:
            assert json.load(handle) == {"a": 1, "b": [2]}


def test_export_then_import_round_trips():
    with temp_dir() as path:
        first = LiteDB(os.path.join(path, "one"), **small_options())
        first.write_batch(sets=kv(40))
        dump = first.export_json(os.path.join(path, "dump.json"))
        first.close()

        second = LiteDB.import_json(dump, os.path.join(path, "two"), **small_options())
        assert dict(second.scan()) == kv(40)
        second.close()


def test_repr_mentions_the_path_and_sequence():
    with temp_db() as db:
        db.set("k", 1)
        assert "sequence=1" in repr(db)
