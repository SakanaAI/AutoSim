"""#20 fit/roll split — `fitHorizon` supervises `fit()` independently of `rolloutHorizon`.

**The bug it closes.** `AUTOSIM_INTERNAL_RP_HORIZON` conflated two depths: how far a candidate is ROLLED and how
deep the supervision it is FITTED on goes (the access builds every split, train included, at the
requested horizon). A per-lead-table candidate — `out[k] = f_k(input_window)`, no state feed-forward —
sizes itself from `train[0]["data_out"].shape[0]`, so it SILENTLY REDEFINES ITSELF when the horizon
moves. Re-probing such a node at T=256 fits a K=256 model and reports its genuineness under a run whose
admitted artifact was K=16: a different object.

With `fitHorizon`, the same node is fitted at its admission depth and rolled long — and it freezes at K,
honestly, exactly as it did in its own run. `LEADTABLE` below is that class in miniature (cf. 67036).

Hermetic: the synthetic rotation access, no the_well, no downloaded data.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PY = Path(__file__).resolve().parents[2]  # py/
sys.path.insert(0, str(PY))

from autosim_eval.decode import EXACT_RMSE_FLOOR  # noqa: E402
from autosim_eval.runner import _apply_fit_horizon, run_eval  # noqa: E402

SEED = PY / "autosim_eval" / "seed"
ACCESS = (SEED / "synthetic_rotation_access.py").read_text()
COMPARISON = (SEED / "rollout_rmse.py").read_text()

#: A direct per-lead map. `fit()` learns how many leads it has; `rollout()` reproduces the exact
#: rotation for k < K and then FREEZES on lead K-1. Nothing depends on out[k-1] — it is not recursive.
LEADTABLE = """
import numpy as np
_K = {}
def fit(train):
    _K["k"] = int(np.asarray(train[0]["data_out"]).shape[0])
def rollout(data, scalars, dt, n_steps):
    K = max(1, int(_K.get("k", 1)))
    re = data[-1, :, :, 0]; im = data[-1, :, :, 1]
    th = scalars[0] * dt; c = np.cos(th); s = np.sin(th)
    out = []; nxt = None
    for k in range(int(n_steps)):
        if k < K:                       # a learned lead
            nxt = np.stack([c*re + s*im, -s*re + c*im], axis=-1)
            re, im = nxt[..., 0], nxt[..., 1]
        out.append(nxt)                 # past K: freeze on the last learned lead
    return np.stack(out, axis=0)
"""


@pytest.fixture(autouse=True)
def _clean_horizon_env():
    """`run_eval` sets `os.environ["AUTOSIM_INTERNAL_RP_HORIZON"]` and never restores it. Harmless in prod (each
    eval is a fresh subprocess) but it LEAKS across these in-process calls and silently changes the
    baked depth a later test observes — which is exactly how the fit/roll conflation bites."""
    import os

    prev = os.environ.pop("AUTOSIM_INTERNAL_RP_HORIZON", None)
    try:
        yield
    finally:
        os.environ.pop("AUTOSIM_INTERNAL_RP_HORIZON", None)
        if prev is not None:
            os.environ["AUTOSIM_INTERNAL_RP_HORIZON"] = prev


def _run(run_code=LEADTABLE, splits=("train", "val"), **over):
    req = {"accessCode": ACCESS, "comparisonCode": COMPARISON, "runCode": run_code,
           "fieldNames": ["re", "im"], "datasetId": "rotation", "splits": list(splits), "fit": True}
    req.update(over)
    return run_eval(req)


# ─────────────────────────────────────────────────── the behaviour the split exists to expose

def test_without_the_split_a_leadtable_re_fits_itself_and_looks_perfect():
    """The bug: rolled to 16, it is also FITTED at 16, so it has 16 leads and never freezes."""
    r = _run(rolloutHorizon=16)
    assert r["ran"] and r["shapeOk"] and r["finite"], r["message"]
    assert r["rolloutHorizon"] == 16
    assert r["valRmse"] < EXACT_RMSE_FLOOR, "a K=16 lead table reproduces a 16-step roll exactly"


def test_with_the_split_the_same_candidate_freezes_past_its_fit_depth():
    """Fit at 4, roll to 16: leads 0-3 are exact, 4-15 are frozen. The freeze is now VISIBLE."""
    r = _run(rolloutHorizon=16, fitHorizon=4)
    assert r["ran"] and r["shapeOk"] and r["finite"], r["message"]
    assert r["rolloutHorizon"] == 16, "the SCORED split still rolls the full requested horizon"
    assert r["valRmse"] > 1e-3, "frozen past lead 4 — the model cannot hide behind a re-fit"
    # Train is rolled at the FIT depth, where the same model is exact — so a shallow fit is not
    # mistaken for a broken model; only the long roll exposes it.
    assert r["trainRmse"] is not None and r["trainRmse"] < EXACT_RMSE_FLOOR


def test_the_split_is_what_changes_the_verdict_not_the_horizon():
    """Same roll, same data, same candidate: only the fit depth differs — and the number moves."""
    deep = _run(rolloutHorizon=16)["valRmse"]
    shallow = _run(rolloutHorizon=16, fitHorizon=4)["valRmse"]
    assert shallow > deep * 1000, f"deep={deep} shallow={shallow}"


# ─────────────────────────────────────────────────── byte-identical defaults + loud refusals

def test_omitting_fit_horizon_is_byte_identical():
    a = _run(rolloutHorizon=16)
    b = _run(rolloutHorizon=16, fitHorizon=16)  # explicit == implicit
    assert a["valRmse"] == b["valRmse"]
    assert a["trainRmse"] == b["trainRmse"]


def test_fit_horizon_deeper_than_the_roll_is_refused():
    r = _run(rolloutHorizon=8, fitHorizon=16)
    assert "fitHorizon 16 exceeds rolloutHorizon 8" in r["message"]
    assert r["valRmse"] is None  # refused, not silently clamped


def test_fit_horizon_deeper_than_the_data_is_refused_not_truncated():
    """No rolloutHorizon => the baked depth (3). Asking to fit at 8 cannot be honoured."""
    r = _run(fitHorizon=8)
    assert "exceeds the train split's available depth 3" in r["message"]
    assert r["valRmse"] is None


def test_fit_horizon_without_a_train_split_is_a_no_op_never_a_silent_mis_fit():
    """Dropping train is how you STARVE fit() — this path must not pretend to have applied a fit depth."""
    r = _run(splits=("val",), rolloutHorizon=16, fitHorizon=4)
    assert r["ran"] and r["finite"], r["message"]
    assert r["rolloutHorizon"] == 16
    assert r["trainRmse"] is None


# ─────────────────────────────────────────────────── the helper, directly

def test_apply_fit_horizon_truncates_targets_and_never_extends():
    import numpy as np

    train = [{"data_out": np.zeros((10, 2, 2, 2))}, {"data_out": np.zeros((10, 2, 2, 2))}]
    assert _apply_fit_horizon(train, 4) is None
    for s in train:
        assert s["data_out"].shape[0] == 4  # sets BOTH the fit supervision and the train roll length


def test_apply_fit_horizon_reports_a_shallow_train_split_rather_than_fitting_short():
    import numpy as np

    train = [{"data_out": np.zeros((3, 2, 2, 2))}]
    err = _apply_fit_horizon(train, 8)
    assert err is not None and "available depth 3" in err
    assert train[0]["data_out"].shape[0] == 3  # untouched


def test_apply_fit_horizon_is_exact_not_off_by_one():
    import numpy as np

    train = [{"data_out": np.arange(10).reshape(10, 1, 1, 1).astype(float)}]
    assert _apply_fit_horizon(train, 4) is None
    assert train[0]["data_out"].shape[0] == 4
    assert pytest.approx(train[0]["data_out"].ravel().tolist()) == [0.0, 1.0, 2.0, 3.0]
