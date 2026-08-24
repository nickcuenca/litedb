"""LiteQL -- a small SQL-flavoured language over the key-value engine.

Hand-written tokeniser and recursive-descent parser; no parser generator and no
``eval``. The grammar is deliberately small, but it is a real parser: it reports
the position of a syntax error, it understands quoted keys and JSON values, and
it keeps transaction state across statements so a session can ``BEGIN``, do
work, and ``COMMIT``.

    SET user:1 = {"name": "Nick", "role": "swe"}
    GET user:1
    DELETE user:1
    EXISTS user:1
    SCAN FROM user: TO user:z LIMIT 10
    SCAN PREFIX user: LIMIT 10
    KEYS PREFIX user:
    COUNT PREFIX user:
    BEGIN / COMMIT / ROLLBACK
    FLUSH / COMPACT / STATS / HELP

Values are JSON, so ``SET k = 3`` stores the integer 3 while ``SET k = "3"``
stores the string.
"""

import json
import re

from .mvcc import ConflictError

KEYWORDS = {
    "SET", "GET", "DELETE", "EXISTS", "SCAN", "KEYS", "COUNT",
    "FROM", "TO", "PREFIX", "LIMIT", "BEGIN", "COMMIT", "ROLLBACK",
    "FLUSH", "COMPACT", "STATS", "HELP",
}

TOKEN_RE = re.compile(r"""
      (?P<space>\s+)
    | (?P<string>"(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*')
    | (?P<eq>=)
    | (?P<word>[^\s=]+)
""", re.VERBOSE)


class QueryError(Exception):
    """Raised for a syntax error or an unusable statement."""


class Token:
    __slots__ = ("kind", "text", "pos")

    def __init__(self, kind, text, pos):
        self.kind = kind
        self.text = text
        self.pos = pos

    @property
    def upper(self):
        return self.text.upper()

    def __repr__(self):
        return "Token(%s, %r)" % (self.kind, self.text)


class Result:
    """What a statement produced: rows, a scalar, or just a message."""

    def __init__(self, rows=None, message=None, value=None, count=None):
        self.rows = rows or []
        self.message = message
        self.value = value
        self.count = count if count is not None else len(self.rows)

    def __iter__(self):
        return iter(self.rows)

    def __len__(self):
        return len(self.rows)

    def __eq__(self, other):
        if isinstance(other, Result):
            return self.rows == other.rows and self.value == other.value
        return NotImplemented

    def format(self):
        """Render for a terminal."""
        if self.rows:
            width = max(len(str(key)) for key, _ in self.rows)
            lines = ["%-*s  %s" % (width, key, json.dumps(value)) for key, value in self.rows]
            lines.append("(%d row%s)" % (len(self.rows), "" if len(self.rows) == 1 else "s"))
            return "\n".join(lines)
        if self.message:
            return self.message
        if self.value is not None:
            return json.dumps(self.value, indent=2)
        return "(empty)"

    def __repr__(self):
        return "Result(rows=%d, value=%r, message=%r)" % (
            len(self.rows), self.value, self.message)


def tokenize(text):
    tokens = []
    pos = 0
    while pos < len(text):
        match = TOKEN_RE.match(text, pos)
        if match is None:
            raise QueryError("unexpected character %r at position %d" % (text[pos], pos))
        pos = match.end()
        if match.lastgroup == "space":
            continue
        tokens.append(Token(match.lastgroup, match.group(), match.start()))
    return tokens


def _unquote(token):
    if token.kind == "string":
        body = token.text[1:-1]
        return body.replace('\\"', '"').replace("\\'", "'").replace("\\\\", "\\")
    return token.text


class Session:
    """Executes statements against a database, remembering transaction state."""

    def __init__(self, db):
        self.db = db
        self.txn = None

    # ------------------------------------------------------------ dispatching

    @property
    def in_transaction(self):
        return self.txn is not None

    def _target(self):
        """Whatever reads and writes should go through right now."""
        return self.txn if self.txn is not None else self.db

    def execute(self, statement):
        tokens = tokenize(statement)
        if not tokens:
            return Result(message="")
        head = tokens[0].upper
        handler = getattr(self, "_do_" + head.lower(), None)
        if handler is None or head not in KEYWORDS:
            raise QueryError("unknown statement %r" % tokens[0].text)
        return handler(tokens[1:])

    def execute_script(self, text):
        """Run every ``;``-separated statement, returning the last result."""
        result = Result(message="")
        for chunk in text.split(";"):
            if chunk.strip():
                result = self.execute(chunk)
        return result

    # ------------------------------------------------------------- statements

    def _do_set(self, tokens):
        if len(tokens) < 3 or tokens[1].kind != "eq":
            raise QueryError("expected: SET <key> = <value>")
        key = _unquote(tokens[0])
        raw = " ".join(t.text for t in tokens[2:])
        self._target().set(key, _parse_value(raw))
        return Result(message="SET %s" % key)

    def _do_get(self, tokens):
        if len(tokens) != 1:
            raise QueryError("expected: GET <key>")
        key = _unquote(tokens[0])
        missing = object()
        value = self._target().get(key, missing)
        if value is missing:
            return Result(message="(not found)")
        return Result(rows=[(key, value)], value=value)

    def _do_delete(self, tokens):
        if len(tokens) != 1:
            raise QueryError("expected: DELETE <key>")
        key = _unquote(tokens[0])
        existed = self._target().delete(key)
        return Result(message="DELETE %s%s" % (key, "" if existed is not False else " (absent)"))

    def _do_exists(self, tokens):
        if len(tokens) != 1:
            raise QueryError("expected: EXISTS <key>")
        key = _unquote(tokens[0])
        missing = object()
        found = self._target().get(key, missing) is not missing
        return Result(value=found, message="true" if found else "false")

    def _do_scan(self, tokens):
        start, end, limit = _parse_range(tokens)
        rows = self._target().scan(start=start, end=end, limit=limit)
        return Result(rows=rows)

    def _do_keys(self, tokens):
        start, end, limit = _parse_range(tokens)
        rows = self._target().scan(start=start, end=end, limit=limit)
        return Result(rows=[(key, None) for key, _ in rows], value=[k for k, _ in rows])

    def _do_count(self, tokens):
        start, end, limit = _parse_range(tokens)
        rows = self._target().scan(start=start, end=end, limit=limit)
        return Result(value=len(rows), message=str(len(rows)), count=len(rows))

    def _do_begin(self, tokens):
        if self.txn is not None:
            raise QueryError("a transaction is already open")
        self.txn = self.db.transaction()
        return Result(message="BEGIN (snapshot at sequence %d)" % self.txn.read_seq)

    def _do_commit(self, tokens):
        if self.txn is None:
            raise QueryError("no transaction is open")
        txn, self.txn = self.txn, None
        try:
            seq = txn.commit()
        except ConflictError as exc:
            return Result(message="ROLLBACK -- %s" % exc)
        return Result(message="COMMIT" + (" (sequence %d)" % seq if seq else " (no writes)"))

    def _do_rollback(self, tokens):
        if self.txn is None:
            raise QueryError("no transaction is open")
        txn, self.txn = self.txn, None
        txn.rollback()
        return Result(message="ROLLBACK")

    def _do_flush(self, tokens):
        self.db.flush()
        return Result(message="FLUSH")

    def _do_compact(self, tokens):
        self.db.compact()
        return Result(message="COMPACT")

    def _do_stats(self, tokens):
        return Result(value=self.db.stats())

    def _do_help(self, tokens):
        return Result(message=__doc__.strip())


def _parse_range(tokens):
    """Parse the ``FROM/TO/PREFIX/LIMIT`` clauses shared by the scan family."""
    start = end = limit = None
    index = 0
    while index < len(tokens):
        word = tokens[index].upper
        if word in ("FROM", "TO", "PREFIX"):
            if index + 1 >= len(tokens):
                raise QueryError("%s needs a key" % word)
            value = _unquote(tokens[index + 1])
            if word == "FROM":
                start = value
            elif word == "TO":
                end = value
            else:
                start = value
                end = _prefix_end(value)
            index += 2
        elif word == "LIMIT":
            if index + 1 >= len(tokens):
                raise QueryError("LIMIT needs a number")
            try:
                limit = int(tokens[index + 1].text)
            except ValueError:
                raise QueryError("LIMIT expects an integer, got %r" % tokens[index + 1].text)
            index += 2
        else:
            raise QueryError("unexpected %r in a scan clause" % tokens[index].text)
    return start, end, limit


def _prefix_end(prefix):
    """Upper bound for a prefix scan, in the same string space as the keys."""
    raw = list(prefix)
    while raw:
        last = ord(raw[-1])
        if last < 0x10FFFF:
            raw[-1] = chr(last + 1)
            return "".join(raw)
        raw.pop()
    return None


def _parse_value(raw):
    """JSON first, bare word second -- so ``SET k = hello`` still works."""
    raw = raw.strip()
    try:
        return json.loads(raw)
    except ValueError:
        if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in "'\"":
            return raw[1:-1]
        return raw


def execute(db, statement):
    """Run one statement in a throwaway session."""
    return Session(db).execute(statement)
