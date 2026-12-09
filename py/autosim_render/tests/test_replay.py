"""Replay reader: the render must REPLAY the scorer's staged rollout, not re-simulate.
Tested against the REAL writer (autosim_eval.rollout_artifact.stage_rollout_artifact) so the reader and
writer share one contract — a hand-built npz would let the two drift."""
import numpy as np
import pytest

from autosim_render import animate as an

sre = pytest.importorskip("autosim_eval.rollout_artifact")

H, W, F = 6, 8, 4


def _stage(tmp_path, k_per_sample=(5, 3), finite=(True, False), val_rmse=0.37, requested=10):
    """Stage a real artifact with 2 samples, the 2nd truncated (a blow-up)."""
    K = max(k_per_sample)
    sel_rolled, sel_samples = [], []
    rng = np.random.default_rng(0)
    for k, fin in zip(k_per_sample, finite):
        preds = rng.standard_normal((k, 1, H, W, F))          # child shape [k,1,*field]
        sel_rolled.append({"preds": preds, "finite": fin})
        sel_samples.append({"data_out": rng.standard_normal((requested, H, W, F))})
    req = {"rolloutHorizon": requested, "fitHorizon": 16, "runCode": "def rollout():\n pass",
           "simulationId": "sim-x", "datasetId": "trl2d", "comparisonCode": "score"}
    resp = {"valRmse": val_rmse}
    path = str(tmp_path / "sim-x.npz")
    sre.stage_rollout_artifact(path, sel_rolled, sel_samples, req, resp,
                               field_names=["density", "vx", "vy", "p"])
    return path


def test_reader_matches_writer_shapes(tmp_path):
    art = an._replay_open(_stage(tmp_path))
    meta = an._replay_meta(art)
    assert meta["replay"] is True and meta["source"] == "scored_rollout"
    assert meta["n_samples"] == 2
    assert meta["val_rmse"] == pytest.approx(0.37)      # scorer number carried, not re-derived
    assert meta["simulation_id"] == "sim-x"
    assert meta["error_vmax"] is not None and meta["error_vmax"] > 0


def test_finite_prefix_is_honored_not_the_array_length(tmp_path):
    """Sample 1 blew up at step 3; its recorded finite prefix (3) governs, not the fp16 array length."""
    art = an._replay_open(_stage(tmp_path, k_per_sample=(5, 3), finite=(True, False)))
    assert an._replay_blowup(art, 0) is None            # finite sample: no blow-up
    assert an._replay_blowup(art, 1) == 3               # -1 sentinel decoded to the step
    gt, pr, errf, rmse = an._replay_frames(art, 1, field=0)
    assert len(gt) == 3 and len(rmse) == 3


def test_replay_frames_single_field(tmp_path):
    art = an._replay_open(_stage(tmp_path))
    gt, pr, errf, rmse = an._replay_frames(art, 0, field=2)
    assert len(gt) == 5
    assert gt[0].shape == (H, W)                        # one field sliced out of F=4
    assert all(np.all(errf[s] >= 0) for s in range(len(errf)))


def test_replay_per_step_is_carried_and_per_sample(tmp_path):
    """opt-b: each sample's carried all-field curve, length = that sample's finite prefix."""
    art = an._replay_open(_stage(tmp_path, k_per_sample=(5, 3), finite=(True, False)))
    c0 = an._replay_per_step(art, 0)
    c1 = an._replay_per_step(art, 1)
    assert c0 is not None and len(c0) == 5      # sample 0 finite
    assert c1 is not None and len(c1) == 3      # sample 1 blew up at step 3 → curve ends there
    assert np.all(np.isfinite(c0))


def test_replay_multifield_all_channels(tmp_path):
    art = an._replay_open(_stage(tmp_path))
    fields, per, rmse = an._replay_multifield(art, 0, [0, 1, 2, 3])
    assert fields == [0, 1, 2, 3]                       # grid replays ALL channels
    assert all(len(per[f]["gt"]) == 5 for f in fields)
    assert len(rmse) == 5


def test_out_of_range_fields_dropped(tmp_path):
    art = an._replay_open(_stage(tmp_path))
    fields, per, rmse = an._replay_multifield(art, 0, [0, 99])
    assert fields == [0]                                # F=4, so field 99 is dropped


# --- replay RENDER path (end-to-end through animate()) ---------------------------------------------
FN = ["density", "vx", "vy", "p"]


def test_replay_render_grid_carries_val_rmse(tmp_path):
    path = _stage(tmp_path, val_rmse=0.37)
    out = an.animate({"datasetId": "trl2d", "outPath": str(tmp_path / "r.mp4"),
                      "replayArtifact": path, "fieldNames": FN, "simulationId": "sim-x"})
    assert out["ok"], out["message"]
    assert out["renderSource"] == "replay" and out["source"] == "scored_rollout"
    assert out["layout"] == "grid"                      # 4ch → grid default
    assert out["count"] == 2                            # 2 samples
    assert out["meanRmse"] == pytest.approx(0.37)       # CARRIED val_rmse, not an fp16 recompute
    assert "REPLAY" in out["message"]


def test_replay_needs_no_runcode(tmp_path):
    path = _stage(tmp_path)
    out = an.animate({"datasetId": "trl2d", "outPath": str(tmp_path / "r.mp4"),
                      "replayArtifact": path, "fieldNames": FN})   # no runCode at all
    assert out["ok"], out["message"]


def test_replay_backfills_datasetid_and_fields_from_npz(tmp_path):
    """#13: a pure replay is self-describing — with NO datasetId and NO fieldNames (the simId-reuse case
    where the KB row was overwritten, so the caller has nothing to pass), the render must backfill both
    from the artifact and still run, instead of returning 'request needs datasetId'. field_names from the
    npz (4 channels) must drive the grid-layout default, proving the backfill reached layout resolution."""
    path = _stage(tmp_path)
    out = an.animate({"outPath": str(tmp_path / "r.mp4"), "replayArtifact": path})  # no datasetId/fieldNames
    assert out["ok"], out["message"]
    assert out["renderSource"] == "replay" and out["source"] == "scored_rollout"
    assert out["layout"] == "grid"                # 4 channels recovered from the npz → grid default
    assert out["count"] == 2                       # 2 samples, drawn straight from the artifact
    assert out["meanRmse"] == pytest.approx(0.37)  # carried val_rmse, no KB record involved


def test_replay_NEVER_calls_maybe_fit(tmp_path, monkeypatch):
    """The load-bearing invariant: a replay must not fit — that call IS the bug it fixes."""
    called = {"v": False}

    def boom(*a, **k):
        called["v"] = True
        return ("fitted", None)

    monkeypatch.setattr(an, "_maybe_fit", boom)
    out = an.animate({"datasetId": "trl2d", "outPath": str(tmp_path / "r.mp4"),
                      "replayArtifact": _stage(tmp_path), "fieldNames": FN})
    assert out["ok"], out["message"]
    assert called["v"] is False


def test_explicit_single_layout_on_replay(tmp_path):
    path = _stage(tmp_path)
    out = an.animate({"datasetId": "trl2d", "outPath": str(tmp_path / "r.mp4"),
                      "replayArtifact": path, "fieldNames": FN, "layout": "single"})
    assert out["ok"], out["message"]
    assert out["layout"] == "single" and out["renderSource"] == "replay"


def test_spatialscale_recorded_and_noted_on_replay(tmp_path):
    """A downsampled run (--spatial-scale 0.1): the render must RECORD spatialScale in provenance so a
    coarse panel isn't later filed as low-res. (The panel is already correct — truth is the artifact's
    downsampled array.)"""
    path = _stage(tmp_path)
    out = an.animate({"datasetId": "trl2d", "outPath": str(tmp_path / "r.mp4"),
                      "replayArtifact": path, "fieldNames": FN, "spatialScale": 0.1})
    assert out["ok"], out["message"]
    assert out["renderSource"] == "replay"
    assert out["spatialScale"] == 0.1          # recorded in the response provenance


def test_spatialscale_one_or_absent_adds_no_note(tmp_path):
    path = _stage(tmp_path)
    out = an.animate({"datasetId": "trl2d", "outPath": str(tmp_path / "r.mp4"),
                      "replayArtifact": path, "fieldNames": FN})   # no spatialScale
    assert out["ok"], out["message"]
    assert out.get("spatialScale") is None


def test_missing_artifact_falls_back_to_reroll(tmp_path, monkeypatch):
    """A replayArtifact path that doesn't exist must NOT block a normal render — renderSource=reroll."""
    from autosim_render import trajectory as traj_mod
    H2, W2, F2, K2 = 6, 8, 4, 5

    def _t(dataset_id, n_out=24, seed=0, field_names=None, **kw):
        rng = np.random.default_rng(seed)
        return {"data_in": rng.standard_normal((4, H2, W2, F2)),
                "data_out": rng.standard_normal((min(n_out, K2), H2, W2, F2)),
                "scalars": np.zeros(1), "dt": 1.0}

    monkeypatch.setattr(traj_mod, "load_trajectory", _t)
    SIM = ("import numpy as np\n"
           "def rollout(initial_window, scalars, dt, n_steps):\n"
           "    frame=np.asarray(initial_window,dtype=float)[-1]\n"
           "    return np.stack([np.roll(frame,k+1,axis=0) for k in range(int(n_steps))],axis=0)\n")
    out = an.animate({"datasetId": "d", "runCode": SIM, "outPath": str(tmp_path / "x.mp4"),
                      "replayArtifact": str(tmp_path / "nope.npz"), "fieldNames": FN,
                      "nSteps": K2, "nSamples": 1})
    assert out["ok"], out["message"]
    assert out["renderSource"] == "reroll"
