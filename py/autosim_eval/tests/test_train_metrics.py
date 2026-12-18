"""Verify that train-split metrics and dumpTrainRollout are computed and wired through _to_response."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PY = Path(__file__).resolve().parents[2]
if str(PY) not in sys.path:
    sys.path.insert(0, str(PY))

from autosim_eval import runner  # noqa: E402

_NS: dict = {}
exec((PY / "autosim_eval" / "seed" / "rollout_rmse.py").read_text(), _NS)
score_splits = _NS["score_splits"]

H, W, F = 8, 8, 2


def _make_split(steps: int, offset: float, seed: int):
    rng = np.random.default_rng(seed)
    truth = rng.normal(size=(steps, H, W, F)).astype(np.float32)
    preds = (truth + offset)[:, None, ...]
    data_in = rng.normal(size=(4, H, W, F)).astype(np.float32)
    rolled = [{"preds": preds, "finite": True, "shape_ok": True}]
    samples = [{"data_in": data_in, "data_out": truth, "dt": 0.1}]
    return rolled, samples


def test_score_splits_computes_rich_train_metrics_when_val_is_selected():
    train_r, train_s = _make_split(steps=12, offset=0.1, seed=1)
    val_r, val_s = _make_split(steps=12, offset=0.25, seed=2)
    res = score_splits({"train": (train_r, train_s), "val": (val_r, val_s)}, field_names=["u", "v"])

    assert res["val_rmse"] is not None
    assert res["train_rmse"] is not None
    assert res["objective_score"] == res["val_rmse"]
    assert len(res["train_per_step_rmse"]) == 12
    assert res["train_terminal_rmse"] == res["train_per_step_rmse"][-1]
    assert isinstance(res["train_variance_penalty"], float)
    assert isinstance(res["train_dynamics_penalty"], float)
    assert isinstance(res["train_spectral_penalty"], float)
    assert isinstance(res["train_energy_fraction"], float)
    assert isinstance(res["train_terminal_state_correlation"], float)

    wire = runner._to_response(res)
    assert wire["trainPerStepRmse"] == res["train_per_step_rmse"]
    assert wire["trainTerminalRmse"] == res["train_terminal_rmse"]
    assert wire["trainVariancePenalty"] == res["train_variance_penalty"]
    assert wire["trainDynamicsPenalty"] == res["train_dynamics_penalty"]
    assert wire["trainSpectralPenalty"] == res["train_spectral_penalty"]
    assert wire["trainEnergyFraction"] == res["train_energy_fraction"]
    assert wire["trainTerminalStateCorrelation"] == res["train_terminal_state_correlation"]


def test_run_eval_supports_dump_train_rollout(tmp_path):
    val_npz = tmp_path / "val_rollout.npz"
    train_npz = tmp_path / "train_rollout.npz"
    access_code = """
import numpy as np
def load_samples():
    rng = np.random.default_rng(42)
    def mk(n):
        return [
            {
                "data_in": rng.normal(size=(2, 4, 4, 1)).astype(np.float32),
                "data_out": rng.normal(size=(4, 4, 4, 1)).astype(np.float32),
                "scalars": np.array([1.0], dtype=np.float64),
                "dt": 0.1,
            }
            for _ in range(n)
        ]
    return {"train": mk(3), "val": mk(2)}
"""
    comp_code = (PY / "autosim_eval" / "seed" / "rollout_rmse.py").read_text()
    run_code = """
import numpy as np
def rollout(initial_window, scalars, dt, n_steps):
    last = np.asarray(initial_window)[-1]
    return np.repeat(last[None, ...], int(n_steps), axis=0)
"""
    resp = runner.run_eval({
        "simulationId": "s1",
        "datasetId": "d1",
        "runCode": run_code,
        "language": "python",
        "accessCode": access_code,
        "comparisonCode": comp_code,
        "fieldNames": ["u"],
        "splits": ["val", "train"],
        "fit": False,
        "feedback": True,
        "dumpRollout": str(val_npz),
        "dumpTrainRollout": str(train_npz),
    })
    assert resp["shapeOk"] is True
    assert resp["trainRmse"] is not None
    assert resp["valRmse"] is not None
    assert val_npz.exists()
    assert train_npz.exists()
