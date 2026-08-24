"""LiteDB -- a storage engine built from scratch in Python.

    from litedb import LiteDB

    db = LiteDB("mydb")
    db.set("user:1", {"name": "Nick"})
    db.get("user:1")

    with db.transaction() as txn:       # snapshot isolation
        txn.set("balance", txn.get("balance", 0) + 10)

The pieces, bottom to top:

    codec      varint/blob framing shared by every on-disk structure
    btree      B+-tree used as the in-memory index
    memtable   the write buffer at the top of the LSM tree
    sstable    immutable sorted files, bloom filter, sparse index
    wal        write-ahead log, checksummed, crash-recoverable
    mvcc       snapshots, transactions, conflict detection
    lsm        levels, flush, compaction, recovery
    db         the public API
    sql        a small SQL-like query language over all of it
"""

from .btree import BPlusTree, BTree
from .codec import NOT_FOUND
from .db import LiteDB
from .lsm import LSMEngine, Options
from .memtable import Memtable
from .mvcc import ConflictError, Snapshot, Transaction, TransactionClosed
from .sstable import BloomFilter, SSTable, SSTableWriter
from .wal import WriteAheadLog

__version__ = "1.0.0"

__all__ = [
    "LiteDB", "Options", "LSMEngine",
    "BPlusTree", "BTree", "Memtable",
    "SSTable", "SSTableWriter", "BloomFilter",
    "WriteAheadLog",
    "Transaction", "Snapshot", "ConflictError", "TransactionClosed",
    "NOT_FOUND", "__version__",
]
