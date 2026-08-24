"""Command line front end: ``python -m litedb <database> [statement]``.

With a statement it runs it and exits; without one it opens a REPL over the
same :class:`litedb.sql.Session`, so transactions span prompts.
"""

import argparse
import json
import sys

from .db import LiteDB
from .sql import QueryError, Session

BANNER = """LiteDB {version} -- {path}
Type a LiteQL statement, HELP for the grammar, or .quit to exit."""


def _run_statement(session, text):
    try:
        result = session.execute(text)
    except QueryError as exc:
        return "error: %s" % exc
    except Exception as exc:                        # engine-level failure
        return "%s: %s" % (type(exc).__name__, exc)
    return result.format()


def repl(db, stream=None, out=None):
    from . import __version__
    stream = stream or sys.stdin
    out = out or sys.stdout
    session = Session(db)
    interactive = stream.isatty() if hasattr(stream, "isatty") else False
    if interactive:
        out.write(BANNER.format(version=__version__, path=db.path) + "\n")
    while True:
        if interactive:
            out.write("litedb%s> " % ("*" if session.in_transaction else ""))
            out.flush()
        line = stream.readline()
        if not line:
            break
        line = line.strip()
        if not line or line.startswith("--"):
            continue
        if line in (".quit", ".exit", "\\q"):
            break
        out.write(_run_statement(session, line) + "\n")
    if session.in_transaction:
        session.txn.rollback()          # never leave an implicit commit behind
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="litedb", description="LiteDB -- a storage engine built from scratch.")
    parser.add_argument("database", help="path to the database directory")
    parser.add_argument("statement", nargs="*", help="LiteQL statement to run, then exit")
    parser.add_argument("--sync", default="always", choices=("always", "interval", "never"),
                        help="WAL durability policy (default: always)")
    parser.add_argument("--stats", action="store_true", help="print engine stats and exit")
    parser.add_argument("--compact", action="store_true", help="compact every level and exit")
    args = parser.parse_args(argv)

    db = LiteDB(args.database, sync=args.sync)
    try:
        if args.stats:
            print(json.dumps(db.stats(), indent=2, default=str))
            return 0
        if args.compact:
            db.compact()
            print("compacted; %d level(s) in use"
                  % sum(1 for level in db.stats()["levels"] if level["tables"]))
            return 0
        if args.statement:
            print(_run_statement(Session(db), " ".join(args.statement)))
            return 0
        return repl(db)
    finally:
        db.close()


if __name__ == "__main__":
    sys.exit(main())
