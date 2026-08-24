"""Shared test utilities.

The suite runs under pytest *and* under ``python tests/run_tests.py``, so it
sticks to plain functions, plain ``assert``, and the helpers below instead of
fixtures. Anything pytest-specific would break the zero-dependency runner.
"""

import contextlib
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from litedb import LiteDB                                     # noqa: E402


@contextlib.contextmanager
def temp_dir():
    path = tempfile.mkdtemp(prefix="litedb-test-")
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


@contextlib.contextmanager
def temp_db(**kwargs):
    """A database in a throwaway directory, closed and deleted afterwards."""
    with temp_dir() as path:
        db = LiteDB(os.path.join(path, "db"), **small_options(**kwargs))
        try:
            yield db
        finally:
            try:
                db.close()
            except Exception:
                pass


def small_options(**overrides):
    """Defaults that make the engine work hard on tiny data sets.

    Real defaults would keep a few hundred test keys in the memtable forever,
    so nothing would ever flush, compact, or split a node -- exactly the code
    the tests exist to exercise.
    """
    settings = dict(sync="never", memtable_bytes=2048, target_file_bytes=4096,
                    base_level_bytes=8192, level0_trigger=2, btree_order=4,
                    block_interval=4, background_compaction=False)
    settings.update(overrides)
    return settings


@contextlib.contextmanager
def raises(exc_type, match=None):
    """``pytest.raises`` without pytest."""
    try:
        yield
    except exc_type as exc:
        if match is not None and match not in str(exc):
            raise AssertionError("expected %r in %r" % (match, str(exc)))
        return
    raise AssertionError("expected %s to be raised" % exc_type.__name__)


def run_child(script_args, expect_crash=True):
    """Run a helper script in a separate interpreter and return its output.

    A crash test has to be a real process death: killing the process is the
    only way to prove the database survives one, since anything in-process
    still gets to run cleanup handlers.
    """
    env = dict(os.environ, PYTHONPATH=ROOT)
    proc = subprocess.run([sys.executable] + list(script_args),
                          capture_output=True, text=True, env=env, timeout=120)
    if not expect_crash and proc.returncode != 0:
        raise AssertionError("child failed: %s\n%s" % (proc.stdout, proc.stderr))
    return proc


CHILD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "crash_writer.py")


def kv(count, prefix="key", start=0):
    return {"%s%05d" % (prefix, i): i for i in range(start, start + count)}
