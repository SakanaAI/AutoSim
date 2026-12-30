"""Data-plane runner contract tests (hermetic; numpy only, no the_well)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from autosim_eval.decode import EXACT_RMSE_FLOOR
from autosim_eval.runner import run_eval, _require_rollout_horizon

SEED = Path(__file__).resolve().parents[1] / "seed"


def test_require_rollout_horizon_raises_on_scorable_result_missing_the_field():
    # A SCORABLE result (shape_ok + a real val_rmse) MUST carry a positive rollout_horizon
    # (score_splits always sets >=1). A missing / zero value there means a shim dropped the field —
    # refuse the silent 0 (would leave admissionHorizon unset on an admitted sim). Hardening.
    with pytest.raises(ValueError, match="rollout_horizon"):
        _require_rollout_horizon({"shape_ok": True, "val_rmse": 0.1})  # key absent on a scorable admit
    with pytest.raises(ValueError, match="rollout_horizon"):
        _require_rollout_horizon({"shape_ok": True, "val_rmse": 0.1, "rollout_horizon": 0})  # zero


def test_require_rollout_horizon_allows_zero_on_non_scoring_and_wiped_paths():
    # _default_response paths (compile/runtime/refuse-gate) set shape_ok=False → 0 is legitimate.
    assert _require_rollout_horizon({"shape_ok": False}) == 0
    assert _require_rollout_horizon({"shape_ok": False, "rollout_horizon": 0}) == 0
    # A result whose metrics were WIPED by _horizon_mismatch (val_rmse None) legitimately carries no
    # horizon — must NOT raise (that guard already handled it loudly). This is the shim-guard reconcile.
    assert _require_rollout_horizon({"shape_ok": True, "val_rmse": None}) == 0
    # A normal scorable result returns its horizon verbatim.
    assert _require_rollout_horizon({"shape_ok": True, "val_rmse": 0.0, "rollout_horizon": 16}) == 16
ACCESS = (SEED / "synthetic_rotation_access.py").read_text()
COMPARISON = (SEED / "rollout_rmse.py").read_text()

ROTATION = """
import numpy as np
def rollout(data, scalars, dt, n_steps):
    re = data[-1, :, :, 0]; im = data[-1, :, :, 1]
    th = scalars[0] * dt; c = np.cos(th); s = np.sin(th)
    out = []
    for _ in range(int(n_steps)):
        nxt = np.stack([c*re + s*im, -s*re + c*im], axis=-1)
        out.append(nxt); re = nxt[..., 0]; im = nxt[..., 1]
    return np.stack(out, axis=0)
"""
PERSISTENCE = """
import numpy as np
def rollout(data, scalars, dt, n_steps):
    return np.repeat(data[-1:], int(n_steps), axis=0)
"""
NAN = """
import numpy as np
def rollout(data, scalars, dt, n_steps):
    return np.repeat(data[-1:], int(n_steps), axis=0) * np.nan
"""
WRONG_SHAPE = """
import numpy as np
def rollout(data, scalars, dt, n_steps):
    return data[-1]
"""
COMPILE_ERR = "def rollout(data, scalars, dt, n_steps)\n    return data\n"


def _run(run_code):
    return run_eval({
        "accessCode": ACCESS, "comparisonCode": COMPARISON,
        "runCode": run_code, "fieldNames": ["re", "im"],
    })


@pytest.mark.parametrize("splits", [None, ["train", "val"], ["val", "test"]])
@pytest.mark.parametrize("validation", ["{}", "{'val': []}"])
def test_requested_validation_must_have_its_own_samples(splits, validation):
    access = ACCESS + f"""
def load_samples():
    return dict(train=_samples(2), test=_samples(2), **{validation})
"""
    result = run_eval({
        "accessCode": access, "comparisonCode": COMPARISON, "runCode": ROTATION,
        "fieldNames": ["re", "im"], "splits": splits,
    })
    assert not result["ran"]
    assert result["message"].startswith("access code failed: missing or empty validation")
    assert result["valRmse"] is None and result.get("objectiveScore") is None


@pytest.mark.parametrize("splits", [["train"], ["test"], ["train", "test"]])
def test_reporting_without_requested_validation(splits):
    result = run_eval({
        "accessCode": ACCESS + '\ndef load_samples(): return {"train": _samples(2), "test": _samples(2)}',
        "comparisonCode": COMPARISON, "runCode": ROTATION,
        "fieldNames": ["re", "im"], "splits": splits,
    })
    assert result["ran"] and result["finite"]
    if "test" in splits:
        assert result["testRmse"] < 1e-6


def test_reroll_from_staged_provenance_matches_selection(tmp_path):
    # Regression: the staged artifact must carry the EXACT inputs the selection child fed
    # rollout() — data_in, scalars, dt, horizon — so an eval-side RE-EXECUTION of the identical
    # deterministic code reproduces the scored rollout. Before the fix the reroll driver re-drew from a
    # SEPARATE loader (different dt/scalars/window/scale) and a marginally-stable solver blew up
    # (0.043→1.68). This proves reroll-from-provenance == selection on a deterministic python candidate.
    dump = str(tmp_path / "roll.npz")
    r = run_eval({
        "accessCode": ACCESS, "comparisonCode": COMPARISON, "runCode": ROTATION,
        "fieldNames": ["re", "im"], "dumpRollout": dump,
    })
    assert r["shapeOk"] and r["finite"]
    z = np.load(dump, allow_pickle=True)
    # Provenance round-trips: the new reroll fields are present + consistent.
    assert int(z["artifact_version"]) >= 3  # reroll provenance plus pre-fp16 pressure gauge alignment
    assert float(z["spatial_scale"]) == 1.0
    assert z["dt"].shape[0] == int(z["n_samples"])
    di0, sc0, dt0, steps = z["data_in_0"], z["scalars_0"], float(z["dt"][0]), int(z["requested_steps"])
    # Re-execute the SAME rollout with ONLY the recorded inputs (no dataset re-load).
    ns: dict = {}
    exec(ROTATION, ns)  # noqa: S102 - test fixture code, not untrusted input
    reroll = np.asarray(ns["rollout"](di0.astype(np.float64), sc0, dt0, steps))[: int(z["finite_steps"][0])]
    staged = z["pred_0"].astype(np.float64)  # fp16-on-disk by design
    assert reroll.shape == staged.shape
    assert np.max(np.abs(reroll - staged)) < 1e-3  # fp16 round-off only → reroll == selection


def test_rotation_solver_is_near_zero_error():
    r = _run(ROTATION)
    assert r["ran"] and r["shapeOk"] and r["finite"]
    assert r["valRmse"] is not None and r["valRmse"] < EXACT_RMSE_FLOOR
    assert r["rolloutHorizon"] == 3


def test_persistence_runs_but_is_inaccurate():
    r = _run(PERSISTENCE)
    assert r["ran"] and r["shapeOk"] and r["finite"]
    assert r["valRmse"] > 1e-3


def test_nan_solver_is_not_finite():
    r = _run(NAN)
    assert r["ran"] and r["shapeOk"] and not r["finite"]


def test_wrong_shape_fails_shape_gate():
    r = _run(WRONG_SHAPE)
    assert r["ran"] and not r["shapeOk"]


def test_compile_error_does_not_run():
    r = _run(COMPILE_ERR)
    assert not r["ran"]
    assert "compile failed" in r["message"]


def test_missing_access_function_is_reported():
    r = run_eval({"accessCode": "x = 1", "comparisonCode": COMPARISON, "runCode": ROTATION})
    assert not r["ran"] and "load_samples" in r["message"]


# --- feedback/val/test/ood splits + fittable train -------------------

ACCESS4 = """import numpy as np
def _mk(n, R, seed):
    rng = np.random.default_rng(seed); out = []
    for _ in range(n):
        cur = rng.standard_normal((4, 5, 2))
        out.append({"data_in": np.stack([cur] * 4), "data_out": np.stack([cur] * R),
                    "scalars": np.array([1.0]), "dt": 0.5})
    return out
def load_samples():
    # persistence-friendly: every output frame equals the last input frame.
    return {"train": _mk(3, 2, 0), "val": _mk(3, 2, 1),
            "test": _mk(3, 2, 2), "ood": _mk(2, 4, 3)}  # ood = longer horizon
"""

PERSIST = "import numpy as np\ndef rollout(d,s,dt,n):\n    return np.repeat(d[-1:], int(n), axis=0)\n"

# Depends on fit() having run: rollout KeyErrors if fit() never set _P.
FIT_REQUIRED = """import numpy as np
_P = {}
def fit(train):
    assert all("data_out" in s for s in train)  # train ships WITH targets
    _P["scale"] = 1.0
def rollout(d, s, dt, n_steps):
    return np.repeat((_P["scale"] * d[-1:]), int(n_steps), axis=0)
"""


def _run4(run_code):
    return run_eval({"accessCode": ACCESS4, "comparisonCode": COMPARISON, "runCode": run_code})


def test_four_splits_are_all_scored():
    r = _run4(PERSIST)
    assert r["ran"] and r["shapeOk"] and r["finite"]
    for k in ("trainRmse", "valRmse", "testRmse", "oodRmse"):
        assert r[k] is not None and r[k] < EXACT_RMSE_FLOOR, k  # persistence is exact here


def test_fit_hook_runs_with_train_targets():
    # If fit() did not run (or lacked train targets), rollout would KeyError.
    r = _run4(FIT_REQUIRED)
    assert r["ran"] and r["valRmse"] is not None and r["valRmse"] < EXACT_RMSE_FLOOR


def test_feedback_populates_physics_diagnostics():
    on = run_eval({"accessCode": ACCESS4, "comparisonCode": COMPARISON,
                   "runCode": PERSIST, "feedback": True})
    off = run_eval({"accessCode": ACCESS4, "comparisonCode": COMPARISON,
                    "runCode": PERSIST, "feedback": False})
    assert len(on["errorTrace"]["perField"]) == 2          # per-field RMSE present
    assert "highWavenumberErrorFrac" in on["errorTrace"]["spectral"]
    assert on["errorTrace"]["stability"] is not None
    assert off["errorTrace"]["perField"] == {}             # off => no diagnostics
    assert off["errorTrace"]["stability"] is None


def test_fit_disabled_skips_the_hook():
    # With fit=False, fit() is NOT called, so _P is never set and rollout
    # KeyErrors -> runtime error (ran=True, no score). The control case.
    r = run_eval({"accessCode": ACCESS4, "comparisonCode": COMPARISON,
                  "runCode": FIT_REQUIRED, "fit": False})
    assert r["ran"] and r["valRmse"] is None
