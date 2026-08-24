"""Makes ``from helpers import ...`` work when the suite runs under pytest."""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for entry in (ROOT, HERE):
    if entry not in sys.path:
        sys.path.insert(0, entry)
