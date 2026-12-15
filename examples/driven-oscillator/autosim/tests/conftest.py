"""Make AutoSim's Python data plane importable and load this application before any test imports
the registry.

Run from anywhere, with the data plane of an installed AutoSim or of a checkout:

    eval "$(autosim setup --show)"
    AUTOSIM_APP_DIR=<app>/autosim "$AUTOSIM_EVAL_PYTHON" -m pytest <app>/autosim/tests -q
"""

import os
import pathlib
import sys

APP_DIR = pathlib.Path(__file__).resolve().parents[1]
_py = os.environ.get("AUTOSIM_EVAL_PYDIR", "")
if not _py:
    raise RuntimeError('set AUTOSIM_EVAL_PYDIR to the py/ directory of AutoSim: eval "$(autosim setup --show)"')
sys.path.insert(0, _py)
os.environ.setdefault("AUTOSIM_APP_DIR", str(APP_DIR))
