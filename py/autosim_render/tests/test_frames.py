"""Hermetic test for `autosim_render frames` — the post-hoc GT|sim PNG renderer.

Monkeypatches load_trajectory with a synthetic trajectory (the real cylinder/well data is not
present in unit-test envs), so it exercises step selection + savefig without a data dependency.
"""
import os

import numpy as np

from autosim_render import frames as frames_mod
from autosim_render import trajectory as traj_mod

# A trivial rollout: translate the last input frame downstream by 1 cell/step (np.roll — evolving,
# so gt/pred differ and RMSE is finite). Shape contract: returns [n_steps, LX, LY, F].
SIM = """
import numpy as np
def rollout(initial_window, scalars, dt, n_steps):
    frame = np.asarray(initial_window, dtype=float)[-1]
    out = []
    for k in range(int(n_steps)):
        frame = np.roll(frame, 1, axis=0)
        out.append(frame.copy())
    return np.stack(out, axis=0)
"""

K, H, W, F = 20, 8, 12, 2


def _fake_traj(dataset_id, n_out=24, seed=0, **kw):
    rng = np.random.default_rng(seed)
    return {
        "data_in": rng.standard_normal((4, H, W, F)),
        "data_out": rng.standard_normal((min(n_out, K), H, W, F)),
        "scalars": np.zeros(1),
        "dt": 1.0,
    }


def test_frames_renders_selected_steps_plus_terminal(tmp_path, monkeypatch):
    monkeypatch.setattr(traj_mod, "load_trajectory", _fake_traj)
    out = frames_mod.frames({
        "datasetId": "d", "runCode": SIM, "outDir": str(tmp_path),
        "steps": [0, 8], "nSteps": K, "field": 0, "simulationId": "sim-x",
    })
    assert out["ok"], out["message"]
    # requested 0, 8 + terminal (K-1 = 19) → 3 frames.
    assert out["count"] == 3
    assert out["steps"] == [0, 8, K - 1]
    for p in out["paths"]:
        assert os.path.exists(p) and p.endswith(".png") and os.path.getsize(p) > 0
    assert any(p.endswith("step_000.png") for p in out["paths"])
    assert any(p.endswith(f"step_{K - 1:03d}.png") for p in out["paths"])  # terminal always included
    assert out["meanRmse"] is not None and out["meanRmse"] > 0


def test_frames_default_steps_clamped_to_available(tmp_path, monkeypatch):
    monkeypatch.setattr(traj_mod, "load_trajectory", _fake_traj)
    # Default steps [0,64,128,192,256] all exceed K=20 except 0 → {0} + terminal 19.
    out = frames_mod.frames({"datasetId": "d", "runCode": SIM, "outDir": str(tmp_path), "nSteps": K})
    assert out["ok"], out["message"]
    assert out["steps"] == [0, K - 1]


def test_frames_bad_simulation_reports_error(tmp_path, monkeypatch):
    monkeypatch.setattr(traj_mod, "load_trajectory", _fake_traj)
    out = frames_mod.frames({"datasetId": "d", "runCode": "def not_rollout(): pass", "outDir": str(tmp_path)})
    assert not out["ok"]
    assert "no callable rollout" in out["message"]
