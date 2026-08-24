"""Child process used by the crash-recovery tests.

Writes keys into a database and then dies the way a real process dies -- via
``os._exit``, which skips ``atexit`` handlers, ``finally`` blocks, buffered-file
flushing and destructors. Whatever the parent can read afterwards was made
durable by the write-ahead log alone, not by an orderly shutdown.

    python crash_writer.py <db-path> <count> <mode>

modes:
    exit-after-writes   write `count` keys, then vanish
    exit-mid-batch      write half a batch, vanish inside the loop
    forever             keep writing until the parent kills us
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from litedb import LiteDB     # noqa: E402


def main():
    path, count, mode = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    sync = sys.argv[4] if len(sys.argv) > 4 else "always"
    db = LiteDB(path, sync=sync, memtable_bytes=4096, level0_trigger=2,
                background_compaction=False)

    if mode == "exit-after-writes":
        for i in range(count):
            db.set("key%05d" % i, {"i": i})
        sys.stdout.write("wrote %d\n" % count)
        sys.stdout.flush()
        os._exit(9)             # no close(), no flush, no cleanup

    if mode == "exit-mid-batch":
        for i in range(count):
            db.set("key%05d" % i, {"i": i})
            if i == count // 2:
                sys.stdout.write("wrote %d\n" % (i + 1))
                sys.stdout.flush()
                os._exit(9)

    if mode == "forever":
        i = 0
        while True:
            db.set("key%05d" % i, {"i": i})
            if i % 25 == 0:
                sys.stdout.write("%d\n" % i)
                sys.stdout.flush()
            i += 1

    raise SystemExit("unknown mode %r" % mode)


if __name__ == "__main__":
    main()
