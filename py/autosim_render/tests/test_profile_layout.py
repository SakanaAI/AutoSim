"""Profile clips for a dataset that declares `render_profile` (a tiled one-dimensional field)."""
import os
import sys
import types

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from autosim_render import animate as A  # noqa: E402

PROF = {"x0": -10.0, "dx": 5.0, "xlabel": "distance (m)", "ylabel": "elevation (m)",
        "ylim": [-3.0, 3.0], "unit": "m", "lead_unit": "week", "level": 0.5, "level_label": "level"}
NY, NX, T = 4, 21, 6


def _spec(profile=True):
    return types.SimpleNamespace(render_profile=dict(PROF) if profile else {}, calendar_scalars=True,
                                 calendar_step_days=7, scalar_names=["init_year", "init_day_of_year"],
                                 forcing_scalar_names=[], render_zero_region_label="")


def _tiled(profile_1d):
    return np.repeat(np.asarray(profile_1d, dtype=np.float64)[None, :], NY, axis=0)


def _artifact(path, with_inputs=True):
    x = PROF["x0"] + PROF["dx"] * np.arange(NX)
    base = 2.0 - 0.05 * (x - x[0])
    truth = np.stack([_tiled(base + 0.02 * k) for k in range(T)])[..., None]
    pred = np.stack([_tiled(base + 0.05 * k) for k in range(T)])[..., None]
    arrays = {"truth_0": truth.astype(np.float16), "pred_0": pred.astype(np.float16),
              "n_samples": np.int64(1), "finite_steps": np.asarray([T]), "blowup_step": np.asarray([-1]),
              "val_rmse": np.float64(0.1), "n_channels": np.int64(1), "field_names": np.asarray(["z"]),
              "dataset_id": np.asarray("tiled_obs"), "error_vmax": np.float32(0.3),
              "scalars_0": np.asarray([2005.0, 3.0])}
    if with_inputs:
        arrays["data_in_0"] = np.stack([_tiled(base)] * 2)[..., None].astype(np.float32)
    np.savez(path, **arrays)
    return str(path)


def test_crossing_takes_the_most_seaward_downward_crossing():
    x = np.arange(0.0, 35.0, 5.0)
    z = np.array([3.0, 1.0, 2.0, 1.5, 0.5, 2.0, 2.0])
    # Downward crossings of 1.25 at j=0 and j=3. The seaward one lies between x=15 and x=20.
    assert A.profile_crossing(x, z, 1.25) == pytest.approx(15.0 + 0.25 * 5.0 / 1.0)
    assert np.isnan(A.profile_crossing(x, np.full(7, 3.0), 1.25))
    assert np.isnan(A.profile_crossing(x, np.full(7, 0.0), 1.25))


def test_crossing_on_a_grid_point_counts_the_point_as_above():
    x = np.arange(0.0, 15.0, 5.0)
    assert A.profile_crossing(x, np.array([2.0, 1.25, 0.25]), 1.25) == pytest.approx(5.0)


def test_profile_line_is_the_row_mean():
    plane = np.stack([np.arange(5.0), np.arange(5.0) + 2.0])
    assert np.allclose(A.profile_line(plane), np.arange(5.0) + 1.0)


def test_caption_has_date_lead_week_and_rmse():
    labels = ["2005-01-03", "2005-01-10", "2005-01-17"]
    assert A.profile_caption("tiled_obs-s004", 2, labels, 0.1234, PROF) == \
        "Simulation 4 · 2005-01-17 · lead week 2 · RMSE 0.12 m"
    assert A.profile_caption("tiled_obs-s004", 2, None, 0.5, PROF) == "Simulation 4 · t = 2 · RMSE 0.50 m"


def test_no_built_in_dataset_declares_a_clip_policy(monkeypatch):
    """The render policies are application settings: every built-in dataset renders as before."""
    from dataset_registry import APPLICATIONS, BUILTIN
    builtin = {k: v for k, v in BUILTIN.items() if not getattr(v, "app_dir", "")}
    assert not APPLICATIONS or len(builtin) < len(BUILTIN)
    assert [k for k, v in builtin.items() if v.render_profile or v.render_zero_region_label or v.calendar_scalars] == []
    assert A.profile_spec("layer_ds") is None and A.profile_spec("no_such_dataset") is None
    monkeypatch.setattr(A, "_registry_spec", lambda _id: _spec(True))
    assert A.profile_spec("tiled_obs") == PROF


def test_replay_of_a_profile_dataset_draws_the_profile_figure(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "_registry_spec", lambda _id: _spec(True))
    seen = {}
    real = A._render_profile

    def spy(dataset_id, prof, frames, *a, **kw):
        seen.update(initial=kw.get("initial"), labels=kw.get("step_labels"), n=len(frames[0]))
        return real(dataset_id, prof, frames, *a, **kw)

    monkeypatch.setattr(A, "_render_profile", spy)
    out = A.animate({"datasetId": "tiled_obs", "outPath": str(tmp_path / "clip.mp4"), "layout": "single",
                     "simulationId": "tiled_obs-s001", "replayArtifact": _artifact(tmp_path / "a.npz"),
                     "fieldNames": ["z"], "fps": 4})
    assert out["ok"], out["message"]
    assert out["layout"] == "profile" and out["count"] == 1 and out["steps"] == T
    assert out["meanRmse"] == pytest.approx(0.1)          # the carried scorer value
    assert os.path.getsize(out["path"]) > 0
    assert seen["n"] == T and seen["initial"].shape == (NY, NX)
    assert seen["labels"][0] == "2005-01-03" and seen["labels"][2] == "2005-01-17"


def test_profile_clip_renders_without_staged_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "_registry_spec", lambda _id: _spec(True))
    out = A.animate({"datasetId": "tiled_obs", "outPath": str(tmp_path / "clip.mp4"),
                     "replayArtifact": _artifact(tmp_path / "a.npz", with_inputs=False),
                     "fieldNames": ["z"]})
    assert out["ok"], out["message"]
    assert out["layout"] == "profile"


@pytest.mark.parametrize("request_layout,expected", [("grid", "grid")])
def test_explicit_image_layout_is_kept(tmp_path, monkeypatch, request_layout, expected):
    monkeypatch.setattr(A, "_registry_spec", lambda _id: _spec(True))
    monkeypatch.setattr(A, "_render_profile", lambda *a, **k: pytest.fail("profile drawn"))
    out = A.animate({"datasetId": "tiled_obs", "outPath": str(tmp_path / "clip.mp4"),
                     "layout": request_layout, "replayArtifact": _artifact(tmp_path / "a.npz"),
                     "fieldNames": ["z"]})
    assert out["layout"] == expected


def test_dataset_without_the_switch_keeps_the_image_layout(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "_registry_spec", lambda _id: _spec(False))
    monkeypatch.setattr(A, "_render_profile", lambda *a, **k: pytest.fail("profile drawn"))
    out = A.animate({"datasetId": "tiled_obs", "outPath": str(tmp_path / "clip.mp4"), "layout": "single",
                     "replayArtifact": _artifact(tmp_path / "a.npz"), "fieldNames": ["z"]})
    assert out["ok"], out["message"]
    assert out["layout"] == "single"
