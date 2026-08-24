"""LiteDB's public interface.

A database is a directory. Inside it live the write-ahead log segments, the
SSTables, and a MANIFEST naming which tables are current::

    mydb/
      MANIFEST          which SSTables form the current tree
      wal-000007.log    writes not yet folded into an SSTable
      000012.sst        immutable sorted tables
      000013.sst

Everything below this module is the storage engine; everything here is
ergonomics -- key/value encoding, dict-style access, transactions, and the
SQL-ish console.
"""

import json
import os
import shutil

from .codec import NOT_FOUND, decode_key, encode_key, encode_value
from .lsm import LSMEngine, Options
from .mvcc import ConflictError, TransactionClosed

__all__ = ["LiteDB", "ConflictError", "TransactionClosed", "Options"]


class LiteDB:
    """An embedded, crash-safe, MVCC key-value store.

    >>> db = LiteDB("mydb")
    >>> db.set("name", "Nick")
    >>> db.get("name")
    'Nick'
    >>> with db.transaction() as txn:
    ...     txn.set("balance", 100)
    >>> db.close()
    """

    def __init__(self, path, sync="always", memtable_bytes=4 * 1024 * 1024,
                 background_compaction=True, options=None, **overrides):
        if os.path.isfile(path):
            raise ValueError(
                "%s is a file; a LiteDB database is a directory. Use "
                "LiteDB.import_json(%r, 'mydb') to migrate a phase-1 JSON store."
                % (path, path))
        self.path = path
        if options is None:
            options = Options(sync=sync, memtable_bytes=memtable_bytes,
                              background_compaction=background_compaction, **overrides)
        self.options = options
        self.engine = LSMEngine(path, options)

    # ------------------------------------------------------------- key/value

    def get(self, key, default=None):
        """Return the value stored under ``key``, or ``default``."""
        value = self.engine.get(encode_key(key))
        return default if value is NOT_FOUND else value

    def set(self, key, value):
        """Durably store ``value`` under ``key``."""
        self.engine.apply({encode_key(key): encode_value(value)})

    put = set

    def delete(self, key):
        """Remove ``key``. Returns True if it existed."""
        encoded = encode_key(key)
        existed = self.engine.get(encoded) is not NOT_FOUND
        self.engine.apply({encoded: None})
        return existed

    def write_batch(self, sets=None, deletes=()):
        """Apply many mutations atomically in one log frame.

        Either every mutation survives a crash or none does; there is no
        intermediate state a reader or a recovery can observe.
        """
        writes = {}
        for key, value in (sets or {}).items():
            writes[encode_key(key)] = encode_value(value)
        for key in deletes:
            writes[encode_key(key)] = None
        if not writes:
            return None
        return self.engine.apply(writes)

    def __getitem__(self, key):
        value = self.engine.get(encode_key(key))
        if value is NOT_FOUND:
            raise KeyError(key)
        return value

    __setitem__ = set
    __delitem__ = delete

    def __contains__(self, key):
        return self.engine.get(encode_key(key)) is not NOT_FOUND

    def __len__(self):
        return sum(1 for _ in self.items())

    def __iter__(self):
        return iter(self.keys())

    # ---------------------------------------------------------------- ranges

    def scan(self, start=None, end=None, limit=None):
        """Ordered ``(key, value)`` pairs with ``start <= key < end``."""
        pairs = self.engine.scan(
            start=None if start is None else encode_key(start),
            end=None if end is None else encode_key(end),
            limit=limit)
        return [(decode_key(k), v) for k, v in pairs]

    def prefix(self, prefix, limit=None):
        """Every pair whose key starts with ``prefix``.

        Works because the engine stores keys in sorted byte order: a prefix
        scan is just the range from the prefix to its immediate successor.
        """
        start = encode_key(prefix)
        return [(decode_key(k), v)
                for k, v in self.engine.scan(start=start, end=_prefix_end(start), limit=limit)]

    def keys(self, start=None, end=None, limit=None):
        return [key for key, _ in self.scan(start, end, limit)]

    def items(self, start=None, end=None, limit=None):
        return self.scan(start, end, limit)

    def values(self, start=None, end=None, limit=None):
        return [value for _, value in self.scan(start, end, limit)]

    # ---------------------------------------------------------- transactions

    def transaction(self, detect_conflicts=True):
        """Begin a snapshot-isolated transaction.

        >>> with db.transaction() as txn:      # doctest: +SKIP
        ...     balance = txn.get("balance")
        ...     txn.set("balance", balance - 10)

        Leaving the block commits; raising inside it rolls back. A concurrent
        writer that touched the same key first makes the commit raise
        :class:`ConflictError`.
        """
        return _EncodedTransaction(self.engine.begin(detect_conflicts=detect_conflicts))

    def snapshot(self):
        """A stable read-only view of the database as of right now."""
        return _EncodedSnapshot(self.engine.snapshot())

    # ----------------------------------------------------------------- admin

    def execute(self, statement):
        """Run one LiteQL statement (see :mod:`litedb.sql`)."""
        from .sql import execute
        return execute(self, statement)

    def flush(self):
        """Push the memtable into an SSTable."""
        self.engine.flush()

    def compact(self):
        """Merge every level into one. Collapses read amplification and drops
        versions no live snapshot can reach."""
        self.engine.compact_all()

    def stats(self):
        return self.engine.stats()

    def close(self, flush=True):
        self.engine.close(flush=flush)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def __repr__(self):
        return "LiteDB(%r, sequence=%d)" % (self.path, self.engine._last_seq)

    # ------------------------------------------------------------- migration

    @classmethod
    def import_json(cls, json_path, db_path, **kwargs):
        """Load a phase-1 flat JSON store into a real LiteDB directory."""
        with open(json_path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        db = cls(db_path, **kwargs)
        db.write_batch(sets=data)
        db.flush()
        return db

    def export_json(self, json_path):
        """Dump the whole database to a JSON file (backup / inspection)."""
        with open(json_path, "w", encoding="utf-8") as handle:
            json.dump(dict(self.scan()), handle, indent=2, sort_keys=True)
        return json_path

    @staticmethod
    def destroy(path):
        """Delete a database directory and everything in it."""
        if os.path.isdir(path):
            shutil.rmtree(path)


class _EncodedTransaction:
    """Wraps an engine transaction so callers deal in str keys and JSON values."""

    def __init__(self, txn):
        self._txn = txn

    @property
    def read_seq(self):
        return self._txn.read_seq

    @property
    def state(self):
        return self._txn.state

    @property
    def commit_seq(self):
        return self._txn.commit_seq

    def get(self, key, default=None):
        value = self._txn.get(encode_key(key))
        return default if value is NOT_FOUND else value

    def set(self, key, value):
        self._txn.set(encode_key(key), encode_value(value))

    def delete(self, key):
        self._txn.delete(encode_key(key))

    def scan(self, start=None, end=None, limit=None):
        pairs = self._txn.scan(
            start=None if start is None else encode_key(start),
            end=None if end is None else encode_key(end),
            limit=limit)
        return [(decode_key(key), value) for key, value in pairs]

    def commit(self):
        return self._txn.commit()

    def rollback(self):
        self._txn.rollback()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return self._txn.__exit__(exc_type, exc, tb)

    def __repr__(self):
        return repr(self._txn)


class _EncodedSnapshot:
    def __init__(self, snapshot):
        self._snapshot = snapshot

    @property
    def seq(self):
        return self._snapshot.seq

    def get(self, key, default=None):
        value = self._snapshot.get(encode_key(key))
        return default if value is NOT_FOUND else value

    def scan(self, start=None, end=None, limit=None):
        pairs = self._snapshot.scan(
            start=None if start is None else encode_key(start),
            end=None if end is None else encode_key(end),
            limit=limit)
        return [(decode_key(k), v) for k, v in pairs]

    def release(self):
        self._snapshot.release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()
        return False


def _prefix_end(prefix):
    """The first key that sorts after every key beginning with ``prefix``."""
    raw = bytearray(prefix)
    while raw:
        if raw[-1] != 0xFF:
            raw[-1] += 1
            return bytes(raw)
        raw.pop()
    return None
