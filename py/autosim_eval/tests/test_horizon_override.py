"""Rollout-horizon override invariant.

**Invariant:** every dataset access code MUST honor the runtime `AUTOSIM_INTERNAL_RP_HORIZON` override, and the
eval MUST refuse to return metrics scored at a horizon it did not actually deliver.

Why this exists: an access template that BAKES the horizon as a literal (`ds = make(16)`) and
silently ignores the override that an application's access file honors. `runner.py` sets the env var on a
`rolloutHorizon` request, so a caller asking for `@256` gets targets at `@16` and labels the result
`@256` (for example `testTerminalRmse`, really rmse@16, next to `terminalHorizon: 256`).
The eval returns the achieved horizon, and this test compares it with the requested one.

Same doctrine as `py/test_fit_invariant.py`: discover every driver by its signal and assert the
contract, so a NEW access code that forgets the override fails CI rather than mis-scoring in silence.
Hermetic — no the_well install, no downloaded data (the_well is stubbed).
"""

from __future__ import annotations

import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest

PY = Path(__file__).resolve().parents[2]  # py/
sys.path.insert(0, str(PY))

from autosim_eval.decode import EXACT_RMSE_FLOOR  # noqa: E402
from autosim_eval.runner import _horizon_mismatch, run_eval  # noqa: E402

SEED = PY / "autosim_eval" / "seed"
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

# An access code shaped like a template that bakes its horizon: it bakes its horizon and never reads the
# override. The guard must catch it rather than let the caller label the numbers `@want`.
IGNORES_OVERRIDE = """
import numpy as np
BAKED = 3
def load_samples():
    def one(seed):
        rng = np.random.default_rng(seed)
        cur = rng.standard_normal((6, 5, 2))
        return {"data_in": np.stack([cur] * 4, axis=0),
                "data_out": np.stack([cur] * BAKED, axis=0),
                "scalars": np.array([0.3]), "dt": 0.4}
    return {"val": [one(i) for i in range(4)]}
"""


@pytest.fixture(autouse=True)
def _clean_horizon_env():
    """`run_eval` sets `os.environ["AUTOSIM_INTERNAL_RP_HORIZON"]` and never restores it (harmless in prod — each
    eval is a fresh subprocess — but it would leak across these in-process calls)."""
    prev = os.environ.pop("AUTOSIM_INTERNAL_RP_HORIZON", None)
    try:
        yield
    finally:
        os.environ.pop("AUTOSIM_INTERNAL_RP_HORIZON", None)
        if prev is not None:
            os.environ["AUTOSIM_INTERNAL_RP_HORIZON"] = prev


def _run(run_code, access=ACCESS, **over):
    req = {"accessCode": access, "comparisonCode": COMPARISON, "runCode": run_code,
           "fieldNames": ["re", "im"], "datasetId": "rotation", "splits": ["val"]}
    req.update(over)
    return run_eval(req)


# ---------------------------------------------------------------- the invariant, driver-discovered

def test_every_shipped_access_code_honors_the_horizon_override():
    """Discovers access codes by filename, like test_fit_invariant discovers rollout drivers."""
    found = sorted(SEED.glob("*_access.py"))
    assert found, "no *_access.py seed files discovered — the glob is wrong"
    for path in found:
        assert "AUTOSIM_INTERNAL_RP_HORIZON" in path.read_text(), (
            f"{path.name} never reads AUTOSIM_INTERNAL_RP_HORIZON: a rolloutHorizon request would be silently "
            f"ignored and its metrics mislabelled. Read the override like the_well access does."
        )


def _well_spec():
    """A the_well-layout dataset as an application would register it (no data needed)."""
    from dataset_registry import ProblemSpec  # noqa: PLC0415

    return ProblemSpec(problem_id="layer_2d", well_dataset_name="layer_2d",
                       field_names=["density", "pressure", "velocity_x", "velocity_y"],
                       scalar_names=["t_cool"], max_horizon=95)


def test_generated_the_well_access_code_honors_the_horizon_override():
    """`the_well` access is GENERATED (a format template in seed_kb), so the glob above can't see it."""
    import dataclasses  # noqa: PLC0415

    import seed_kb  # noqa: PLC0415

    base = _well_spec()
    for spec in (base, dataclasses.replace(base, well_access_by_path=True),
                 dataclasses.replace(base, static_field_names=["mask"])):
        assert "AUTOSIM_INTERNAL_RP_HORIZON" in seed_kb.well_access(spec), (
            f"the_well access code for {spec} bakes its horizon and ignores the override"
        )


# ------------------------------------------------------- the_well template honors it (the_well stubbed)

class _FakeWell:
    """Records the `n_steps_output` each WellDataset is constructed with."""

    requested: list[int] = []

    def __init__(self, **kw):
        _FakeWell.requested.append(int(kw["n_steps_output"]))
        self._n_out = int(kw["n_steps_output"])

    def __len__(self):
        return 4

    def __getitem__(self, i):
        cur = np.zeros((6, 5, 2))
        return {"input_fields": np.stack([cur] * 4, axis=0),
                "output_fields": np.stack([cur] * self._n_out, axis=0),
                "constant_scalars": np.array([0.3]),
                "input_time_grid": np.arange(4, dtype=float),
                "output_time_grid": np.arange(4, 4 + self._n_out, dtype=float)}


def _exec_well_access(monkeypatch, horizon: str | None):
    """Exec the GENERATED the_well access code against a stubbed `the_well`, return the horizons it
    asked WellDataset for. Proves the override reaches `make()` — the exact bug this guards."""
    import seed_kb  # noqa: PLC0415

    pkg, data = types.ModuleType("the_well"), types.ModuleType("the_well.data")
    data.WellDataset = _FakeWell
    pkg.data = data
    monkeypatch.setitem(sys.modules, "the_well", pkg)
    monkeypatch.setitem(sys.modules, "the_well.data", data)
    monkeypatch.setenv("AUTOSIM_INTERNAL_EVAL_SPLITS", "val")  # only the main ds; skip the OOD WellDataset
    if horizon is None:
        monkeypatch.delenv("AUTOSIM_INTERNAL_RP_HORIZON", raising=False)
    else:
        monkeypatch.setenv("AUTOSIM_INTERNAL_RP_HORIZON", horizon)

    spec = _well_spec()
    ns: dict = {}
    _FakeWell.requested = []
    exec(compile(seed_kb.well_access(spec), "<well_access>", "exec"), ns)  # noqa: S102
    ns["load_samples"]()
    return _FakeWell.requested, spec.rollout_horizon


def test_the_well_access_uses_the_baked_horizon_when_unset(monkeypatch):
    requested, baked = _exec_well_access(monkeypatch, None)
    assert requested == [baked]  # byte-identical to the baked behavior when no override is set


def test_the_well_access_uses_the_override_when_set(monkeypatch):
    requested, baked = _exec_well_access(monkeypatch, "64")
    assert requested == [64], f"the_well ignored AUTOSIM_INTERNAL_RP_HORIZON, rolled at {requested} (baked {baked})"


# ------------------------------------------------------------------- the guard, end-to-end + as a unit

def test_rotation_access_delivers_the_requested_horizon():
    r = _run(ROTATION, rolloutHorizon=8)
    assert r["ran"] and r["shapeOk"] and r["finite"], r["message"]
    assert r["rolloutHorizon"] == 8
    assert r["valRmse"] is not None and r["valRmse"] < EXACT_RMSE_FLOOR  # exact solver, longer roll


def test_no_override_keeps_the_baked_horizon_and_never_guards():
    r = _run(ROTATION)
    assert r["rolloutHorizon"] == 3  # unchanged default
    assert "mismatch" not in r["message"]
    assert r["valRmse"] is not None and r["valRmse"] < EXACT_RMSE_FLOOR


def test_guard_rejects_an_access_code_that_ignores_the_override():
    r = _run(ROTATION, access=IGNORES_OVERRIDE, rolloutHorizon=8)
    assert "rollout horizon mismatch" in r["message"]
    assert "requested 8" in r["message"] and "delivered 3" in r["message"]
    # Refused, not silently mis-scored: no metrics come back at the wrong horizon.
    assert r["valRmse"] is None
    assert not r["shapeOk"]


def test_horizon_mismatch_unit():
    assert _horizon_mismatch({}, {"rolloutHorizon": 3}) is None                      # no override
    assert _horizon_mismatch({"rolloutHorizon": 0}, {"rolloutHorizon": 3}) is None   # off
    assert _horizon_mismatch({"rolloutHorizon": 8}, {"rolloutHorizon": 8}) is None   # honored
    msg = _horizon_mismatch({"rolloutHorizon": 256, "datasetId": "trl_2d"}, {"rolloutHorizon": 16})
    assert msg is not None and "trl_2d" in msg and "256" in msg and "16" in msg
