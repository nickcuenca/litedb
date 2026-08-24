"""Zero-dependency test runner.

    python tests/run_tests.py [-k pattern] [-v] [-x]

The suite is written as plain functions and plain asserts, so it runs under
pytest as well (``pytest -q``). This runner exists so that the whole project --
engine and tests -- needs nothing but the standard library.
"""

import argparse
import importlib
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for entry in (ROOT, HERE):
    if entry not in sys.path:
        sys.path.insert(0, entry)


def discover(pattern=None):
    for name in sorted(os.listdir(HERE)):
        if not (name.startswith("test_") and name.endswith(".py")):
            continue
        module = importlib.import_module(name[:-3])
        for attribute in sorted(vars(module)):
            if not attribute.startswith("test_"):
                continue
            func = getattr(module, attribute)
            if not callable(func):
                continue
            label = "%s::%s" % (name[:-3], attribute)
            if pattern and pattern not in label:
                continue
            yield label, func


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run the LiteDB test suite.")
    parser.add_argument("-k", dest="pattern", help="only run tests whose name contains this")
    parser.add_argument("-v", dest="verbose", action="store_true", help="one line per test")
    parser.add_argument("-x", dest="exitfirst", action="store_true", help="stop on first failure")
    args = parser.parse_args(argv)

    passed, failures, slowest = 0, [], []
    started = time.time()
    for label, func in discover(args.pattern):
        began = time.time()
        try:
            func()
        except Exception:
            failures.append((label, traceback.format_exc()))
            sys.stdout.write("F" if not args.verbose else "FAIL %s\n" % label)
            if args.exitfirst:
                break
        else:
            passed += 1
            sys.stdout.write("." if not args.verbose else "ok   %s\n" % label)
        finally:
            slowest.append((time.time() - began, label))
        sys.stdout.flush()

    elapsed = time.time() - started
    print("\n")
    for label, tb in failures:
        print("=" * 70)
        print("FAILED %s" % label)
        print(tb)
    if args.verbose:
        print("slowest tests:")
        for duration, label in sorted(slowest, reverse=True)[:5]:
            print("  %6.2fs  %s" % (duration, label))
    print("%d passed, %d failed in %.2fs" % (passed, len(failures), elapsed))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
