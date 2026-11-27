"""A skipped `fit()` must survive a SUCCESSFUL animation — `animate.py`, the renderer.

The defect class: a diagnostic appended to
a message list that is read **only on the failure path**.

    fit_msg = _maybe_fit(...)          # L469
    if fit_msg: msgs.append(fit_msg)   # L478
    ...
    if not paths:
        out["message"] = "; ".join(msgs) or "no samples rendered"   # THE ONLY READER
        return out
    out.update(ok=True, ..., message=f"rendered {n}/{m} trajectories ...")   # msgs DISCARDED

So the warning survives exactly when nobody needs it (the render produced nothing) and vanishes exactly
when a human is about to trust the picture.

> **A diagnostic that only prints on failure is not a diagnostic; it's an error message.**

This is `animate.py`, the path that produces the mp4 renders. A render whose `fit()` silently
never ran shows the UNFITTED fallback and says nothing. Same class as an eval-side fit that never
runs and the `error_panel.py` discarded `fitWarning`.
"""
import numpy as np

from autosim_render import animate as an
from autosim_render import trajectory as traj_mod

H, W, F, K = 8, 12, 2, 6

SIM = """
import numpy as np
def fit(train):
    pass
def rollout(initial_window, scalars, dt, n_steps):
    frame = np.asarray(initial_window, dtype=float)[-1]
    return np.stack([np.roll(frame, k + 1, axis=0) for k in range(int(n_steps))], axis=0)
"""


def _traj(dataset_id, n_out=24, seed=0, field_names=None, **kw):
    rng = np.random.default_rng(seed)
    return {"data_in": rng.standard_normal((4, H, W, F)),
            "data_out": rng.standard_normal((min(n_out, K), H, W, F)),
            "scalars": np.zeros(1), "dt": 1.0}


def _no_train(dataset_id, n_out=24, seed=0, field_names=None, **kw):
    """Rollout seeds load; the fit() sample seeds (>= _FIT_SEED_BASE) do not."""
    if seed >= an._FIT_SEED_BASE:
        raise RuntimeError("no train data")
    return _traj(dataset_id, n_out=n_out, seed=seed, field_names=field_names)


def test_skipped_fit_is_reported_on_a_SUCCESSFUL_animation(tmp_path, monkeypatch):
    monkeypatch.setattr(traj_mod, "load_trajectory", _no_train)
    out = an.animate({"datasetId": "d", "runCode": SIM, "outPath": str(tmp_path / "a.mp4"),
                      "nSteps": K, "field": 0, "simulationId": "sim-x", "nSamples": 1})
    assert out["ok"], out["message"]          # the render SUCCEEDS — that is the point
    assert "fit" in out.get("message", "").lower(), (
        f"a skipped fit() vanished from a successful animation: {out.get('message')!r}")
    assert out.get("fitWarning"), "carry the fit status as a FIELD, not only buried in prose"


def test_healthy_fit_adds_no_warning(tmp_path, monkeypatch):
    """Negative control: when fit() runs, nothing is announced and the message is unchanged."""
    monkeypatch.setattr(traj_mod, "load_trajectory", _traj)
    out = an.animate({"datasetId": "d", "runCode": SIM, "outPath": str(tmp_path / "b.mp4"),
                      "nSteps": K, "field": 0, "simulationId": "sim-y", "nSamples": 1})
    assert out["ok"], out["message"]
    assert not out.get("fitWarning")
    assert "fit" not in out["message"].lower()


# --- fit_status tri-state ---------------------------------------------------------------
# `fitWarning` is absent for a healthy fit AND for a sim with NO fit() — the two are indistinguishable
# from the response alone (both make `_maybe_fit` return no warning). That ambiguity forced consumers to
# AST-parse `runCode` to learn whether a render is fitted. `fitStatus` resolves it AT THE SOURCE.

SIM_NOFIT = """
import numpy as np
def rollout(initial_window, scalars, dt, n_steps):
    frame = np.asarray(initial_window, dtype=float)[-1]
    return np.stack([np.roll(frame, k + 1, axis=0) for k in range(int(n_steps))], axis=0)
"""

SIM_FITFAIL = """
import numpy as np
def fit(train):
    raise ValueError("boom")
def rollout(initial_window, scalars, dt, n_steps):
    frame = np.asarray(initial_window, dtype=float)[-1]
    return np.stack([np.roll(frame, k + 1, axis=0) for k in range(int(n_steps))], axis=0)
"""


def _animate(tmp_path, sim, name):
    return an.animate({"datasetId": "d", "runCode": sim, "outPath": str(tmp_path / f"{name}.mp4"),
                       "nSteps": K, "field": 0, "simulationId": name, "nSamples": 1})


def test_fitStatus_fitted_when_fit_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(traj_mod, "load_trajectory", _traj)
    out = _animate(tmp_path, SIM, "fitted")
    assert out["ok"], out["message"]
    assert out.get("fitStatus") == "fitted"
    assert not out.get("fitWarning")


def test_fitStatus_no_fit_defined_is_DISTINCT_from_fitted(tmp_path, monkeypatch):
    """THE ambiguity resolver: a sim with no fit() renders unfitted, but `fitWarning` is still absent —
    only `fitStatus` tells the two apart without reading the code."""
    monkeypatch.setattr(traj_mod, "load_trajectory", _traj)
    out = _animate(tmp_path, SIM_NOFIT, "nofit")
    assert out["ok"], out["message"]
    assert out.get("fitStatus") == "no_fit_defined"
    assert not out.get("fitWarning")  # same absence as the fitted case — which is exactly the trap


def test_fitStatus_skipped_no_data(tmp_path, monkeypatch):
    monkeypatch.setattr(traj_mod, "load_trajectory", _no_train)
    out = _animate(tmp_path, SIM, "skipped")
    assert out["ok"], out["message"]
    assert out.get("fitStatus") == "fit_skipped_no_data"
    assert out.get("fitWarning")


def test_fitStatus_failed_when_fit_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(traj_mod, "load_trajectory", _traj)
    out = _animate(tmp_path, SIM_FITFAIL, "failed")
    assert out["ok"], out["message"]
    assert out.get("fitStatus") == "fit_failed"
    assert out.get("fitWarning") and "boom" in out["fitWarning"]


def test_fit_provenance_fields_present(tmp_path, monkeypatch):
    """fit_split / fit_seed_base / fit_horizon travel with every render so the sidecar can attest them."""
    monkeypatch.setattr(traj_mod, "load_trajectory", _traj)
    out = _animate(tmp_path, SIM, "prov")
    assert out.get("fitSplit") == "val_drawn"
    assert out.get("fitSeedBase") == an._FIT_SEED_BASE
    assert out.get("fitHorizon") == an._FIT_HORIZON
