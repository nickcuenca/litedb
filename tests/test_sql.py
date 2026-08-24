"""LiteQL: tokeniser, parser, and statement execution."""

import io

from helpers import raises, temp_db

from litedb.cli import repl
from litedb.sql import QueryError, Session, execute, tokenize


def test_tokenizer_splits_on_whitespace():
    assert [t.text for t in tokenize("GET a b")] == ["GET", "a", "b"]


def test_tokenizer_keeps_quoted_strings_whole():
    tokens = tokenize('SET "a key" = 1')
    assert [t.text for t in tokens] == ["SET", '"a key"', "=", "1"]


def test_tokenizer_records_positions():
    tokens = tokenize("GET   key")
    assert tokens[1].pos == 6


def test_tokenizer_treats_equals_as_its_own_token():
    assert [t.kind for t in tokenize("SET a=1")] == ["word", "word", "eq", "word"]


def test_empty_statement_is_harmless():
    with temp_db() as db:
        assert Session(db).execute("   ").rows == []


def test_unknown_statement_is_rejected():
    with temp_db() as db:
        with raises(QueryError, match="unknown statement"):
            Session(db).execute("DROP TABLE users")


def test_set_and_get():
    with temp_db() as db:
        session = Session(db)
        session.execute("SET name = Nick")
        assert session.execute("GET name").value == "Nick"


def test_set_parses_json_values():
    with temp_db() as db:
        session = Session(db)
        session.execute('SET user = {"name": "Ada", "id": 2}')
        assert session.execute("GET user").value == {"name": "Ada", "id": 2}


def test_json_numbers_stay_numbers():
    with temp_db() as db:
        session = Session(db)
        session.execute("SET n = 3")
        session.execute('SET s = "3"')
        assert session.execute("GET n").value == 3
        assert session.execute("GET s").value == "3"


def test_lists_round_trip():
    with temp_db() as db:
        session = Session(db)
        session.execute("SET items = [1, 2, 3]")
        assert session.execute("GET items").value == [1, 2, 3]


def test_quoted_keys_may_contain_spaces():
    with temp_db() as db:
        session = Session(db)
        session.execute('SET "my key" = 1')
        assert session.execute('GET "my key"').value == 1


def test_get_of_a_missing_key_says_so():
    with temp_db() as db:
        assert Session(db).execute("GET nothing").message == "(not found)"


def test_malformed_set_is_rejected():
    with temp_db() as db:
        with raises(QueryError, match="SET <key> = <value>"):
            Session(db).execute("SET onlyakey")


def test_delete_and_exists():
    with temp_db() as db:
        session = Session(db)
        session.execute("SET k = 1")
        assert session.execute("EXISTS k").value is True
        session.execute("DELETE k")
        assert session.execute("EXISTS k").value is False


def test_scan_returns_rows():
    with temp_db() as db:
        session = Session(db)
        for i in range(5):
            session.execute("SET k%d = %d" % (i, i))
        assert len(session.execute("SCAN").rows) == 5


def test_scan_from_and_to():
    with temp_db() as db:
        session = Session(db)
        for i in range(10):
            session.execute("SET k%d = %d" % (i, i))
        rows = session.execute("SCAN FROM k2 TO k5").rows
        assert [key for key, _ in rows] == ["k2", "k3", "k4"]


def test_scan_prefix():
    with temp_db() as db:
        session = Session(db)
        session.execute("SET user:1 = 1")
        session.execute("SET user:2 = 2")
        session.execute("SET other = 3")
        assert len(session.execute("SCAN PREFIX user:").rows) == 2


def test_scan_limit():
    with temp_db() as db:
        session = Session(db)
        for i in range(20):
            session.execute("SET k%02d = %d" % (i, i))
        assert len(session.execute("SCAN LIMIT 5").rows) == 5


def test_limit_needs_an_integer():
    with temp_db() as db:
        with raises(QueryError, match="LIMIT expects an integer"):
            Session(db).execute("SCAN LIMIT many")


def test_unexpected_scan_clause_is_rejected():
    with temp_db() as db:
        with raises(QueryError, match="unexpected"):
            Session(db).execute("SCAN SIDEWAYS k")


def test_keys_and_count():
    with temp_db() as db:
        session = Session(db)
        for i in range(6):
            session.execute("SET k%d = %d" % (i, i))
        assert session.execute("COUNT").value == 6
        assert len(session.execute("KEYS").value) == 6


def test_transaction_statements_span_calls():
    with temp_db() as db:
        session = Session(db)
        session.execute("SET k = 1")
        session.execute("BEGIN")
        session.execute("SET k = 2")
        assert session.in_transaction
        assert db.get("k") == 1              # not published yet
        session.execute("COMMIT")
        assert db.get("k") == 2


def test_rollback_discards_the_transaction():
    with temp_db() as db:
        session = Session(db)
        session.execute("SET k = 1")
        session.execute("BEGIN")
        session.execute("SET k = 999")
        session.execute("ROLLBACK")
        assert db.get("k") == 1


def test_nested_begin_is_rejected():
    with temp_db() as db:
        session = Session(db)
        session.execute("BEGIN")
        with raises(QueryError, match="already open"):
            session.execute("BEGIN")
        session.execute("ROLLBACK")


def test_commit_without_a_transaction_is_rejected():
    with temp_db() as db:
        with raises(QueryError, match="no transaction"):
            Session(db).execute("COMMIT")


def test_reads_inside_a_transaction_see_its_writes():
    with temp_db() as db:
        session = Session(db)
        session.execute("BEGIN")
        session.execute("SET pending = 7")
        assert session.execute("GET pending").value == 7
        session.execute("ROLLBACK")


def test_admin_statements_run():
    with temp_db() as db:
        session = Session(db)
        session.execute("SET k = 1")
        assert session.execute("FLUSH").message == "FLUSH"
        assert session.execute("COMPACT").message == "COMPACT"
        assert "levels" in session.execute("STATS").value
        assert "SCAN" in session.execute("HELP").message


def test_script_runs_several_statements():
    with temp_db() as db:
        session = Session(db)
        session.execute_script("SET a = 1; SET b = 2; SET c = 3")
        assert len(db.scan()) == 3


def test_module_level_execute_helper():
    with temp_db() as db:
        db.set("k", "v")
        assert execute(db, "GET k").value == "v"
        assert db.execute("GET k").value == "v"


def test_result_formatting_is_readable():
    with temp_db() as db:
        session = Session(db)
        session.execute("SET a = 1")
        rendered = session.execute("SCAN").format()
        assert "a" in rendered and "(1 row)" in rendered
        assert Session(db).execute("GET missing").format() == "(not found)"


# ------------------------------------------------------------------------ repl

def test_repl_executes_piped_statements():
    with temp_db() as db:
        stdin = io.StringIO("SET k = 5\nGET k\n.quit\n")
        stdout = io.StringIO()
        repl(db, stream=stdin, out=stdout)
        assert "5" in stdout.getvalue()
        assert db.get("k") == 5


def test_repl_reports_errors_without_dying():
    with temp_db() as db:
        stdout = io.StringIO()
        repl(db, stream=io.StringIO("NONSENSE\nSET k = 1\n"), out=stdout)
        assert "error:" in stdout.getvalue()
        assert db.get("k") == 1


def test_repl_rolls_back_an_open_transaction_on_exit():
    with temp_db() as db:
        db.set("k", "kept")
        repl(db, stream=io.StringIO("BEGIN\nSET k = discarded\n"), out=io.StringIO())
        assert db.get("k") == "kept"


def test_repl_skips_blank_lines_and_comments():
    with temp_db() as db:
        stdout = io.StringIO()
        repl(db, stream=io.StringIO("\n-- a comment\nSET k = 1\n"), out=stdout)
        assert "error" not in stdout.getvalue()
