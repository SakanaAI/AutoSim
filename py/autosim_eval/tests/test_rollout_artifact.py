"""Rollout-artifact staging tests — the load-bearing invariants:
fp16 frames but fp32 `error_vmax` (recorded pre-cast, so a diverged run's outlier decision survives
the fp16 saturation), pinned `sample_ids`, in-band MEASURED provenance, recorded lengths (finite /
blowup / delivered), and an atomic publish."""

import os

import numpy as np
import pytest

from autosim_eval.rollout_artifact import stage_rollout_artifact


def _rec(preds, finite=True):
    return {"preds": np.asarray(preds, float)[:, None], "finite": finite}  # [k,1,*field]


def _sample(data_out):
    return {"data_out": np.asarray(data_out, float)}


def _stage(tmp_path, rolled, samples, req=None, resp=None):
    path = os.path.join(tmp_path, "rollout.npz")
    stage_rollout_artifact(path, rolled, samples,
                           req or {"simulationId": "d-s001", "runCode": "def rollout(): 1",
                                   "datasetId": "d", "rolloutHorizon": 6},
                           resp or {"valRmse": 0.123}, field_names=["u", "v"])
    return path, np.load(path, allow_pickle=True)


def test_frames_fp16_provenance_and_ids(tmp_path):
    R, H, W, F = 6, 4, 4, 2
    truth = np.random.default_rng(0).standard_normal((R, H, W, F))
    pred = truth + 0.01
    path, z = _stage(str(tmp_path), [_rec(pred)], [_sample(truth)])
    assert z["truth_0"].dtype == np.float16 and z["pred_0"].dtype == np.float16  # VIEWER input
    assert z["truth_0"].shape == (R, H, W, F)  # singleton squeezed
    assert list(z["sample_ids"]) == [0]        # pinned
    assert str(z["simulation_id"]) == "d-s001"
    assert len(str(z["code_md5"])) == 32       # measured from runCode
    assert float(z["val_rmse"]) == pytest.approx(0.123)  # scorer's number CARRIED
    assert int(z["delivered_steps"]) == R and int(z["requested_steps"]) == 6


def test_per_step_rmse_carried_from_scorer(tmp_path):
    """The panel curve draws from the SCORER's per-step RMSE (fp64), not an fp16 recompute."""
    T = np.zeros((4, 2, 2, 1))
    path = str(tmp_path / "r.npz")
    stage_rollout_artifact(path, [_rec(T)], [_sample(T)],
                           {"simulationId": "s", "runCode": "c", "datasetId": "d"},
                           {"valRmse": 0.02, "valPerStepRmse": [0.1, 0.2, 0.3, 0.4]}, field_names=["u"])
    z = np.load(path, allow_pickle=True)
    assert z["val_per_step_rmse"].dtype == np.float64
    assert list(z["val_per_step_rmse"]) == [0.1, 0.2, 0.3, 0.4]
    # per-SAMPLE per-step RMSE (fp32) for the per-sample panels — sample 0 is all-zeros → curve is 0
    assert z["val_per_step_rmse_0"].dtype == np.float32 and len(z["val_per_step_rmse_0"]) == 4
    assert not os.path.exists(path + ".tmp.npz")  # atomic publish, no leftover


def test_pressure_is_gauge_aligned_before_lossy_fp16_view_cast(tmp_path):
    r, h, w = 3, 4, 5
    truth = np.zeros((r, h, w, 4), dtype=float)
    truth[..., 2] = 1e6 + np.arange(w)[None, None, :]
    truth[:, 1:3, 1:3, 3] = 1.0
    pred = truth.copy()
    pred[..., 2] += np.array([100.0, -50.0, 25.0])[:, None, None]
    path = str(tmp_path / "pressure.npz")
    stage_rollout_artifact(
        path, [_rec(pred)], [_sample(truth)],
        {"simulationId": "s", "runCode": "c", "datasetId": "wake_sim"},
        # A legacy seed still used the gauge convention even if the application changed.
        {"valRmse": 0.0, "pressureMode": None}, field_names=["u", "v", "p", "mask"],
        scoring_profile={"pressureMode": "absolute"},
    )
    z = np.load(path, allow_pickle=True)
    # >=, not ==: this asserts the v3 pre-fp16 gauge-alignment guarantee is present, not that the
    # schema has stopped evolving. (v4 added per-channel error_vmax_c.)
    assert int(z["artifact_version"]) >= 3
    assert list(z["pressure_gauge_aligned_fields"]) == ["p"]
    assert str(z["pressure_mode"]) == "gauge"
    stored_truth = np.asarray(z["truth_0"], dtype=np.float32)[..., 2]
    stored_pred = np.asarray(z["pred_0"], dtype=np.float32)[..., 2]
    assert np.isfinite(stored_truth).all() and np.std(stored_truth) > 0.1
    assert np.allclose(stored_pred, stored_truth, atol=2e-3)


def test_absolute_pressure_keeps_the_offset_in_frames_and_curves(tmp_path):
    truth = np.ones((3, 4, 6, 1))
    pred = truth + 0.0625
    path = str(tmp_path / "absolute.npz")
    stage_rollout_artifact(path, [_rec(pred)], [_sample(truth)], {},
                           {"pressureMode": "absolute", "valRmse": 0.0625}, field_names=["pressure"])
    with np.load(path, allow_pickle=True) as z:
        assert int(z["artifact_version"]) >= 6
        assert str(z["pressure_mode"]) == "absolute"
        assert list(z["pressure_gauge_aligned_fields"]) == []
        np.testing.assert_array_equal(z["truth_0"], truth)
        np.testing.assert_array_equal(z["pred_0"], pred)
        np.testing.assert_allclose(z["val_per_step_rmse_0"], 0.0625)


def test_absolute_pressure_masks_solid_cells_even_on_a_fully_solid_frame(tmp_path):
    truth = np.ones((2, 3, 4, 2))
    truth[0, :, 0, 1] = 0.0
    pred = truth.copy()
    pred[..., 0] += 0.0625
    path = str(tmp_path / "masked.npz")
    stage_rollout_artifact(path, [_rec(pred)], [_sample(truth)], {}, {}, field_names=["p", "mask"],
                           scoring_profile={"pressureMode": "absolute"})
    with np.load(path) as z:
        np.testing.assert_array_equal(z["truth_0"][..., 0], 1.0 - truth[..., 1])
        np.testing.assert_array_equal(z["pred_0"][..., 0], (1.0 - truth[..., 1]) * 1.0625)


def test_error_vmax_is_fp32_and_survives_fp16_saturation(tmp_path):
    """A diverged rollout's |error| exceeds fp16's 65504 and saturates to inf in the frames — but
    error_vmax is computed in fp32 BEFORE the cast, so it stays finite (the outlier decision is not
    lost). This is the whole reason it's recorded."""
    R, H, W, F = 3, 2, 2, 1
    truth = np.zeros((R, H, W, F))
    pred = np.full((R, H, W, F), 1e6)  # |error| = 1e6 > 65504 → fp16 saturates
    _, z = _stage(str(tmp_path), [_rec(pred, finite=False)], [_sample(truth)])
    assert z["error_vmax"].dtype == np.float32
    assert np.isfinite(float(z["error_vmax"])) and float(z["error_vmax"]) > 1e5
    assert not np.isfinite(np.asarray(z["pred_0"], dtype=np.float32)).all()  # frames DID saturate


def test_blowup_recorded_not_inferred(tmp_path):
    R, H, W, F = 5, 2, 2, 1
    truth = np.zeros((R, H, W, F))
    # finite sample → blowup -1; a rec flagged non-finite with a 3-frame prefix → blowup 3
    _, z = _stage(str(tmp_path),
                  [_rec(np.zeros((R, H, W, F)), finite=True),
                   _rec(np.zeros((3, H, W, F)), finite=False)],
                  [_sample(truth), _sample(truth)])
    assert int(z["blowup_step"][0]) == -1   # null (no blow-up)
    assert int(z["blowup_step"][1]) == 3    # recorded finite prefix length
    assert list(z["finite_steps"]) == [5, 3]


def test_caps_to_viz_samples(tmp_path):
    R = 4
    truth = np.zeros((R, 2, 2, 1))
    rolled = [_rec(np.zeros((R, 2, 2, 1))) for _ in range(10)]
    samples = [_sample(truth) for _ in range(10)]
    _, z = _stage(str(tmp_path), rolled, samples)
    assert int(z["n_samples"]) == 3  # default VIZ_SAMPLES, not all 10
    assert "pred_2" in z and "pred_3" not in z


# --- float32 frames for a SOLVING candidate -------------------------------------------------------
# fp16 carries ~3 decimal digits of mantissa, so at ordinary field magnitudes it quantizes at roughly
# 1e-5. A candidate whose true error is below that floor is visually uncorroborable: its stored frames
# come back bit-identical to truth and its error panel is quantization speckle. Measured on a
# 2.4e-07 acoustic solve — 99.3-99.6% of cells identical, and an RMSE recomputed from the fp16 frames
# read ~20x the scorer's own value. These tests pin the selective rule and both of its edges.

_SOLVED_BAR = 1e-4


def _stage_dtype(tmp_path, val_rmse, threshold, name="r.npz", **req_extra):
    """Stage one tiny artifact at a given (valRmse, threshold) and return the loaded npz."""
    T = np.linspace(0.0, 1.0, 4 * 2 * 2 * 1).reshape(4, 2, 2, 1)
    path = str(tmp_path / name)
    req = {"simulationId": "s", "runCode": "c", "datasetId": "d"}
    if threshold is not None:
        req["dumpRolloutFp32Rmse"] = threshold
    req.update(req_extra)
    stage_rollout_artifact(path, [_rec(T)], [_sample(T)], req, {"valRmse": val_rmse},
                           field_names=["u"])
    return np.load(path, allow_pickle=True)


def test_solving_candidate_frames_are_float32(tmp_path):
    z = _stage_dtype(tmp_path, 2.4035695e-07, _SOLVED_BAR)
    assert z["truth_0"].dtype == np.float32 and z["pred_0"].dtype == np.float32
    assert str(z["frame_dtype"]) == "float32"
    assert int(z["artifact_version"]) >= 5


def test_non_solving_candidate_frames_stay_float16(tmp_path):
    # The default path, and the reason the rule is selective at all: bundles are pulled across
    # continents and an unconditional 2x on every candidate buys precision nobody looks at.
    z = _stage_dtype(tmp_path, 0.0293709, _SOLVED_BAR)
    assert z["truth_0"].dtype == np.float16 and z["pred_0"].dtype == np.float16
    assert str(z["frame_dtype"]) == "float16"


def test_candidate_exactly_at_the_bar_is_stored_at_float32(tmp_path):
    # Same inclusive edge as the solved-stop criterion, so "solved" and "stored precisely" cannot
    # disagree by one ulp at the boundary.
    assert _stage_dtype(tmp_path, _SOLVED_BAR, _SOLVED_BAR)["truth_0"].dtype == np.float32


def test_no_threshold_means_float16_frames(tmp_path):
    z = _stage_dtype(tmp_path, 1e-12, None)
    assert z["truth_0"].dtype == np.float16
    assert str(z["frame_dtype"]) == "float16"


def test_unscored_candidate_is_never_promoted_to_float32(tmp_path):
    # A missing or non-finite valRmse means nothing scored, which is not a solve. Guarded explicitly
    # because "no value" sorting below a threshold is a classic silent promotion.
    assert _stage_dtype(tmp_path, None, _SOLVED_BAR)["truth_0"].dtype == np.float16
    assert _stage_dtype(tmp_path, float("nan"), _SOLVED_BAR)["truth_0"].dtype == np.float16


def test_float32_actually_resolves_error_below_the_fp16_floor(tmp_path):
    """The point of the change, asserted on the numbers rather than on the dtype label.

    A field at magnitude ~1 with a 2.4e-07 perturbation: under fp16 the perturbed frames come back
    BIT-IDENTICAL to truth (the difference is far below one quantization step), so the error panel
    can show nothing. Under fp32 the difference survives.
    """
    rng = np.random.default_rng(0)
    truth = rng.standard_normal((4, 8, 8, 1))
    pred = truth + 2.4035695e-07

    z16 = _stage_dtype(tmp_path, 1.0, _SOLVED_BAR, name="fp16.npz")  # 1.0 > bar → fp16
    z32 = _stage_dtype(tmp_path, 1e-9, _SOLVED_BAR, name="fp32.npz")  # 1e-9 <= bar → fp32
    assert z16["truth_0"].dtype == np.float16 and z32["truth_0"].dtype == np.float32

    # Restage the REAL arrays at each precision to measure recoverability of the perturbation.
    for name, val in (("q16.npz", 1.0), ("q32.npz", 1e-9)):
        path = str(tmp_path / name)
        stage_rollout_artifact(
            path, [_rec(pred)], [_sample(truth)],
            {"simulationId": "s", "runCode": "c", "datasetId": "d",
             "dumpRolloutFp32Rmse": _SOLVED_BAR},
            {"valRmse": val}, field_names=["u"])
    q16 = np.load(str(tmp_path / "q16.npz"), allow_pickle=True)
    q32 = np.load(str(tmp_path / "q32.npz"), allow_pickle=True)

    identical16 = np.mean(q16["truth_0"] == q16["pred_0"])
    identical32 = np.mean(q32["truth_0"] == q32["pred_0"])
    assert identical16 > 0.99, "fp16 should quantize this perturbation away almost entirely"
    assert identical32 == 0.0, "fp32 must preserve every perturbed cell"

    # And the recomputed error is a faithful magnitude at fp32, junk at fp16.
    err32 = float(np.sqrt(np.mean(
        (q32["pred_0"].astype(np.float64) - q32["truth_0"].astype(np.float64)) ** 2)))
    assert err32 == pytest.approx(2.4035695e-07, rel=0.05)


def test_replay_reader_loads_both_dtypes_to_float64(tmp_path):
    """The render/replay path must handle both, and it must not have to know which it got."""
    from autosim_render.animate import _replay_meta, _replay_sample_arrays

    for name, val, expect in (("s16.npz", 0.5, "float16"), ("s32.npz", 1e-9, "float32")):
        z = _stage_dtype(tmp_path, val, _SOLVED_BAR, name=name)
        truth, pred = _replay_sample_arrays(z, 0)
        assert truth.dtype == np.float64 and pred.dtype == np.float64
        assert _replay_meta(z)["frame_dtype"] == expect


def test_pre_v5_artifact_reports_float16_rather_than_unknown(tmp_path):
    """An artifact with no `frame_dtype` key predates the field; it was fp16 by construction."""
    from autosim_render.animate import _replay_meta

    path = str(tmp_path / "old.npz")
    np.savez_compressed(path, truth_0=np.zeros((2, 2, 2, 1), np.float16), n_samples=np.int64(1))
    assert _replay_meta(np.load(path, allow_pickle=True))["frame_dtype"] == "float16"


def test_per_sample_curve_follows_the_scored_prefix_and_zero_region(tmp_path):
    """For an application dataset (`scopedCaseCurves`) with `nScoredFields` and a declared static
    zero region, the carried per-sample curve covers the same channels and cells as the scorer:
    channel 0 only, and only cells whose truth is not zero at every step. Channel 1 and the zero
    cells must not move it. Without `scopedCaseCurves` (a built-in dataset) the curve is the
    all-field one, as before."""
    rng = np.random.default_rng(3)
    T = rng.standard_normal((5, 3, 4, 2))
    T[:, 0, 0, :] = 0.0                       # static zero region (for example land)
    P = T.copy()
    P[..., 0] += 0.5                          # scored channel error 0.5 everywhere
    P[..., 1] += 100.0                        # unscored channel: huge error, must not count
    P[:, 0, 0, 0] = 7.0                       # prediction inside the zero region: must not count
    path = str(tmp_path / "r.npz")
    stage_rollout_artifact(path, [_rec(P)], [_sample(T)],
                           {"simulationId": "s", "runCode": "c", "datasetId": "d", "nScoredFields": 1},
                           {"valRmse": 0.5}, field_names=["a", "b"],
                           scoring_profile={"excludeStaticZeroCells": True, "scopedCaseCurves": True})
    z = np.load(path, allow_pickle=True)
    assert int(z["per_step_scope"]) == 1
    np.testing.assert_allclose(z["val_per_step_rmse_0"], 0.5, rtol=1e-6)
    builtin = str(tmp_path / "builtin.npz")
    stage_rollout_artifact(builtin, [_rec(P)], [_sample(T)],
                           {"simulationId": "s", "runCode": "c", "datasetId": "d", "nScoredFields": 1},
                           {"valRmse": 0.5}, field_names=["a", "b"],
                           scoring_profile={"excludeStaticZeroCells": True})
    zb = np.load(builtin, allow_pickle=True)
    assert "per_step_scope" not in zb
    want = np.sqrt(np.mean((P - T).reshape(5, -1) ** 2, axis=1)).astype(np.float32)
    np.testing.assert_array_equal(zb["val_per_step_rmse_0"], want)


def test_per_sample_curve_is_unchanged_without_a_scope(tmp_path):
    """No `nScoredFields` and no exclusion: the all-field, all-cell curve, and no scope key."""
    rng = np.random.default_rng(4)
    T = rng.standard_normal((3, 2, 2, 2))
    P = T + rng.standard_normal(T.shape)
    path = str(tmp_path / "r.npz")
    stage_rollout_artifact(path, [_rec(P)], [_sample(T)],
                           {"simulationId": "s", "runCode": "c", "datasetId": "d"},
                           {"valRmse": 1.0}, field_names=["a", "b"])
    z = np.load(path, allow_pickle=True)
    assert "per_step_scope" not in z
    want = np.sqrt(np.mean((P - T).reshape(3, -1) ** 2, axis=1)).astype(np.float32)
    np.testing.assert_array_equal(z["val_per_step_rmse_0"], want)
