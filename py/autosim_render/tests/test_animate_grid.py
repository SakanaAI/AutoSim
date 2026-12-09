"""Per-channel animated grid. A single-field default draws 1-of-N channels (euler shows
`energy` (1 of 5) and nothing on screen said the other four existed. Grid renders ALL channels and is the
DEFAULT for a multi-channel run, so the fix lands without any caller asking for it."""
import numpy as np

from autosim_render import animate as an
from autosim_render import trajectory as traj_mod

H, W, F, K = 8, 12, 3, 6

SIM = """
import numpy as np
def rollout(initial_window, scalars, dt, n_steps):
    frame = np.asarray(initial_window, dtype=float)[-1]
    return np.stack([np.roll(frame, k + 1, axis=0) for k in range(int(n_steps))], axis=0)
"""


def _traj(dataset_id, n_out=24, seed=0, field_names=None, **kw):
    rng = np.random.default_rng(seed)
    return {"data_in": rng.standard_normal((4, H, W, F)),
            "data_out": rng.standard_normal((min(n_out, K), H, W, F)),
            "scalars": np.zeros(1), "dt": 1.0}


def _animate(tmp_path, name, **extra):
    req = {"datasetId": "d", "runCode": SIM, "outPath": str(tmp_path / f"{name}.mp4"),
           "nSteps": K, "nSamples": 1, "simulationId": name}
    req.update(extra)
    return an.animate(req)


def test_grid_is_default_for_multichannel(tmp_path, monkeypatch):
    monkeypatch.setattr(traj_mod, "load_trajectory", _traj)
    out = _animate(tmp_path, "g", fieldNames=["a", "b", "c"])
    assert out["ok"], out["message"]
    assert out["layout"] == "grid"
    assert out["count"] == 1
    assert out.get("fitStatus") == "no_fit_defined"  # fit provenance still flows on the grid path


def test_grid_renders_ALL_channels_never_reduces(tmp_path, monkeypatch):
    """The whole point: F=3 must not collapse to one channel. `_render_grid` names the channel count in
    its message — a grid that silently dropped to 1ch would be the euler-shows-energy bug wearing a grid."""
    monkeypatch.setattr(traj_mod, "load_trajectory", _traj)
    out = _animate(tmp_path, "g3", fieldNames=["a", "b", "c"])
    assert out["ok"], out["message"]
    assert "3ch" in out["message"], out["message"]


def test_single_channel_stays_single(tmp_path, monkeypatch):
    monkeypatch.setattr(traj_mod, "load_trajectory", _traj)
    out = _animate(tmp_path, "s", fieldNames=["a"])
    assert out["ok"], out["message"]
    assert out["layout"] == "single"


def test_no_field_names_defaults_single(tmp_path, monkeypatch):
    """Without a channel layout we cannot know N, so we do NOT guess a grid."""
    monkeypatch.setattr(traj_mod, "load_trajectory", _traj)
    out = _animate(tmp_path, "s0")
    assert out["ok"], out["message"]
    assert out["layout"] == "single"


def test_explicit_single_overrides_multichannel(tmp_path, monkeypatch):
    """An explicit layout request wins over the N>1 default (back-compat + single-field one-offs)."""
    monkeypatch.setattr(traj_mod, "load_trajectory", _traj)
    out = _animate(tmp_path, "sx", fieldNames=["a", "b"], layout="single")
    assert out["ok"], out["message"]
    assert out["layout"] == "single"


def test_layout_recorded_even_on_bad_request():
    """layout is attested on every return path, including the validation failure."""
    out = an.animate({"datasetId": "d", "runCode": SIM, "fieldNames": ["a", "b"]})  # no outPath
    assert not out["ok"]
    assert out["layout"] == "grid"
