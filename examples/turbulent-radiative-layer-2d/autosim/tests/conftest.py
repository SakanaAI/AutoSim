"""Make AutoSim's Python data plane importable and load this application before any test imports
the registry.

Run from anywhere, with the data plane of an installed AutoSim or of a checkout
(`eval "$(autosim setup --show)"` sets both variables):

    eval "$(autosim setup --show)" && "$AUTOSIM_EVAL_PYTHON" -m pytest <this example>/autosim/tests -q
    AUTOSIM_EVAL_PYDIR=<AutoSim checkout>/py python -m pytest <this example>/autosim/tests -q

`AUTOSIM_APP_DIR` defaults to this application directory when it is unset. The tests that read the
data need `TRL2D_DATA_ROOT` and The Well's loader (`autosim setup --extras well`); they skip without
them.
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
