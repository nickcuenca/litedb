# LiteDB

A database engine built from scratch in Python. No external database libraries.

## Why

Most engineers use databases without understanding how they work. 
LiteDB is my attempt to build one from the ground up — storage engine, 
indexing, crash recovery, and concurrency — to understand every layer deeply.

## Architecture

- `litedb.py` — core database class, public interface (get, set, delete)
- `btree.py` — B-tree index for O(log n) lookups (phase 2)
- `wal.py` — write-ahead log for crash recovery (phase 3)
- `lsm.py` — LSM tree with SSTables and compaction (phase 4)

## Progress

- [x] Phase 1: Key-value store with JSON persistence
- [ ] Phase 2: B-tree index
- [ ] Phase 3: Write-ahead log
- [ ] Phase 4: LSM tree
- [ ] Phase 5: Versioned record isolation (MVCC)

## Usage

```python
from litedb import LiteDB

db = LiteDB("mydb.json")
db.set("name", "Nick")
print(db.get("name"))  # "Nick"
db.delete("name")
```

## Benchmarks

Coming after phase 2.