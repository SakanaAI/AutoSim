"""Composite-objective facets: stat (variance), spectral (high-k energy), dynamics
(temporal evolution). A faithful rollout scores ~0 on all three; the statistical cheats each
trip the facet meant for them."""
import numpy as np
from autosim_eval.seed.rollout_rmse import (
    _variance_penalty, _spectral_penalty, _dynamics_penalty, _temporal_var_ratio,
    score_splits,
)

K, H, W, F = 8, 16, 16, 2


def _rolled(pred):
    return [{"preds": pred.reshape(K, 1, H, W, F), "finite": True}]


def _by_split(pred, truth):
    rolled = [{"preds": pred.reshape(K, 1, H, W, F), "shape_ok": True, "finite": True}]
    return {"val": (rolled, [{"data_out": truth}])}


def _split(name, pred, truth):
    rolled = [{"preds": pred.reshape(K, 1, H, W, F), "shape_ok": True, "finite": True}]
    return {name: (rolled, [{"data_out": truth}])}


def test_score_splits_report_only_test_pass_populates_test_rmse():
    # Conditional split scoring: the end-of-run pass sends splits=["test"] only. score_splits must
    # land it in test_rmse + test_per_step_rmse (NOT in val_rmse alone), without needing val present.
    rng = np.random.default_rng(21)
    truth = rng.standard_normal((K, H, W, F))
    out = score_splits(_split("test", truth.copy(), truth), objective="rmse")
    assert out["test_rmse"] is not None and out["test_rmse"] < 1e-9          # exact match → ~0
    assert isinstance(out["test_per_step_rmse"], list) and len(out["test_per_step_rmse"]) == K


def test_score_splits_ood_capability_retained():
    # ood scoring stays available for benchmark-dev's long-horizon path (just not requested by the grid).
    rng = np.random.default_rng(22)
    truth = rng.standard_normal((K, H, W, F))
    out = score_splits(_split("ood", truth.copy(), truth), objective="rmse")
    assert out["ood_rmse"] is not None and out["ood_rmse"] < 1e-9


def test_facets_zero_on_perfect_match():
    truth = np.random.default_rng(0).standard_normal((K, H, W, F))
    samples = [{"data_out": truth}]
    r = _rolled(truth)
    assert _variance_penalty(r, samples) < 1e-9
    assert _spectral_penalty(r, samples) < 1e-9
    assert _dynamics_penalty(r, samples) < 1e-9


def test_facets_catch_mmse_shrink():
    truth = np.random.default_rng(1).standard_normal((K, H, W, F))
    samples = [{"data_out": truth}]
    mean = truth.mean(axis=0, keepdims=True)
    shrink = mean + 0.15 * (truth - mean)  # collapses variance, high-k energy, AND temporal change
    r = _rolled(shrink)
    assert _variance_penalty(r, samples) > 0.5
    assert _spectral_penalty(r, samples) > 0.3
    assert _dynamics_penalty(r, samples) > 0.5


def test_dynamics_catches_persistence_that_passes_variance():
    truth = np.random.default_rng(2).standard_normal((K, H, W, F))
    samples = [{"data_out": truth}]
    persistence = np.repeat(truth[:1], K, axis=0)  # a real frame, frozen in time
    r = _rolled(persistence)
    assert _dynamics_penalty(r, samples) > 0.8      # frozen → caught by dynamics
    assert _variance_penalty(r, samples) < 0.3      # real-frame dispersion → variance passes


def test_spectral_facet_generalizes_to_3d():
    # 3D fields ([steps, X, Y, Z, F]) — RTI / TRL-3D / TGC — must get spectral too, not None.
    k3, N, F3 = 6, 8, 2
    truth = np.random.default_rng(3).standard_normal((k3, N, N, N, F3))
    samples = [{"data_out": truth}]
    ident = [{"preds": truth.reshape(k3, 1, N, N, N, F3), "finite": True}]
    mean = truth.mean(axis=0, keepdims=True)
    shrink = mean + 0.15 * (truth - mean)
    sh = [{"preds": shrink.reshape(k3, 1, N, N, N, F3), "finite": True}]
    assert _spectral_penalty(ident, samples) is not None
    assert _spectral_penalty(ident, samples) < 1e-9     # faithful 3D → 0
    assert _spectral_penalty(sh, samples) > 0.3         # 3D shrink → high (high-k collapse)


def test_score_splits_logs_all_facets_under_rmse_objective():
    # The fix: realism facets are logged on EVERY run, not just composite ones, so the
    # per-arm quality comparison needs no slow re-roll. A frozen-in-time persistence cheat
    # must surface its dynamics penalty even when selection is plain RMSE.
    rng = np.random.default_rng(7)
    truth = rng.standard_normal((K, H, W, F))
    persistence = np.repeat(truth[:1], K, axis=0)
    out = score_splits(_by_split(persistence, truth), objective="rmse")
    assert out["val_dynamics_penalty"] is not None and out["val_dynamics_penalty"] > 0.8
    assert out["val_spectral_penalty"] is not None
    assert out["val_variance_penalty"] is not None
    # rmse objective: facets are advisory only — selection score stays the plain val RMSE.
    assert out["objective_score"] == out["val_rmse"]


def test_score_splits_logs_per_step_rmse_profile():
    # Rollout quality across horizons: the val profile has one RMSE per step (t+1 … T)
    # and rises as error accumulates over the rollout.
    rng = np.random.default_rng(11)
    truth = rng.standard_normal((K, H, W, F))
    drift = truth + (np.arange(K)[:, None, None, None] + 1) * 0.1  # error grows each step
    out = score_splits(_by_split(drift, truth), objective="rmse")
    prof = out["per_step_rmse"]
    assert len(prof) == K
    assert prof[-1] > prof[0]
    assert all(prof[i] <= prof[i + 1] + 1e-9 for i in range(K - 1))  # monotone up


def test_score_splits_per_step_for_test_and_ood():
    rng = np.random.default_rng(12)
    truth = rng.standard_normal((K, H, W, F))
    bs = _by_split(truth.copy(), truth)
    bs["test"] = bs["val"]
    bs["ood"] = bs["val"]
    out = score_splits(bs, objective="rmse")
    assert len(out["per_step_rmse"]) == K        # val (selection split)
    assert len(out["test_per_step_rmse"]) == K
    assert len(out["ood_per_step_rmse"]) == K


def test_temporal_var_ratio_separates_frozen_genuine_unstable():
    # The +p episode hole: a near-frozen sim (evolves <25% of the true motion) passes every other
    # facet + high correlation. tempVarRatio bounds TEMPORAL amplitude directly: pred/true temporal
    # std over the full rollout. Frozen → ~0 (<0.5); genuine (=truth) → ~1; unstable (×5 temporal
    # variation) → >2.5. min over fields is the gate signal (any one frozen field trips it).
    truth = np.random.default_rng(31).standard_normal((K, H, W, F))
    samples = [{"data_out": truth}]

    frozen = np.repeat(truth[:1], K, axis=0)          # frame-0 held → temporal_std ≈ 0 → tvr ≈ 0
    fz_mean, fz_min = _temporal_var_ratio(_rolled(frozen), samples)
    assert fz_mean < 0.5 and fz_min < 0.5
    assert fz_mean < 1e-6 and fz_min < 1e-6           # essentially frozen

    gen_mean, gen_min = _temporal_var_ratio(_rolled(truth.copy()), samples)   # = truth → tvr ≈ 1
    assert abs(gen_mean - 1.0) < 1e-6 and abs(gen_min - 1.0) < 1e-6

    mean_t = truth.mean(axis=0, keepdims=True)
    unstable = mean_t + 5.0 * (truth - mean_t)        # 5× the temporal excursion → tvr ≈ 5
    un_mean, un_min = _temporal_var_ratio(_rolled(unstable), samples)
    assert un_mean > 2.5 and un_min > 2.5

    print(f"tempVarRatio  frozen=({fz_mean:.4g},{fz_min:.4g})  "
          f"genuine=({gen_mean:.6g},{gen_min:.6g})  unstable=({un_mean:.4g},{un_min:.4g})")


def test_temporal_var_ratio_none_safe_and_wired_into_score_splits():
    # None-safe when a split has no finite/multi-step data.
    assert _temporal_var_ratio([{"preds": None, "finite": False}], [{"data_out": None}]) == (None, None)
    # Wired onto score_splits output: a frozen persistence cheat surfaces a low min under plain RMSE.
    rng = np.random.default_rng(32)
    truth = rng.standard_normal((K, H, W, F))
    persistence = np.repeat(truth[:1], K, axis=0)
    out = score_splits(_by_split(persistence, truth), objective="rmse")
    assert out["temp_var_ratio_mean"] is not None and out["temp_var_ratio_mean"] < 0.5
    assert out["temp_var_ratio_min"] is not None and out["temp_var_ratio_min"] < 0.5
    # Genuine (=truth) reads ~1 on both reductions.
    out2 = score_splits(_by_split(truth.copy(), truth), objective="rmse")
    assert abs(out2["temp_var_ratio_mean"] - 1.0) < 1e-6
    assert abs(out2["temp_var_ratio_min"] - 1.0) < 1e-6


def test_temporal_var_ratio_respects_n_scored_fields():
    # score_splits slices to n_scored_fields at the top, so tempVarRatio covers the scored channels only. A
    # 3-channel sim frozen in u,v but evolving in the (unscored) 3rd channel must still read frozen.
    rng = np.random.default_rng(33)
    truth3 = rng.standard_normal((K, H, W, 3))
    pred3 = truth3.copy()
    pred3[..., :2] = np.repeat(truth3[:1, ..., :2], K, axis=0)   # freeze u,v; leave channel 2 evolving
    rolled = [{"preds": pred3.reshape(K, 1, H, W, 3), "shape_ok": True, "finite": True}]
    bs = {"val": (rolled, [{"data_out": truth3}])}
    out = score_splits(bs, objective="rmse", n_scored_fields=2)
    assert out["temp_var_ratio_min"] < 0.5 and out["temp_var_ratio_mean"] < 0.5


# ---------------------------------------------------------------------------
# Per-IC facets: tvr (amplitude) + phaseTrack (correlation) + spectral, kept PER initial condition
# so one pathological IC is not hidden behind a healthy median (60495). Always computed, log-only,
# under the `*_ic_obs` keys.
# ---------------------------------------------------------------------------

def _ics(pairs):
    """by_split from a list of (pred, truth) arrays — one initial condition each (variable K)."""
    rolled, samples = [], []
    for p, t in pairs:
        k = p.shape[0]
        rolled.append({"preds": p.reshape(k, 1, *p.shape[1:]), "shape_ok": True, "finite": True})
        samples.append({"data_out": t})
    return {"val": (rolled, samples)}


def test_per_ic_obs_facets_are_always_on():
    # The per-IC amplitude/correlation/spectral reads are computed for every scored selection split,
    # under the `*_ic_obs` keys.
    rng = np.random.default_rng(41)
    t = rng.standard_normal((K, H, W, F))
    out = score_splits(_by_split(t.copy(), t), objective="rmse")
    # (a) the observation facets populate always-on (selection split scored).
    for key in ("temp_var_ratio_min_ic_obs", "temp_var_ratio_max_ic_obs",
                "phase_track_min_ic_obs", "spectral_max_ic_obs"):
        assert out[key] is not None, f"{key} should be always-on when the val split scores"


def test_per_ic_tvr_catches_frozen_ic_hidden_behind_healthy_mean():
    # 60495: two dynamic ICs + one frozen IC. The sample-MEAN tvr (temp_var_ratio_min) stays > 0.5
    # (hides the freeze); the per-IC MIN drops below 0.5 (catches it). This is the whole fix.
    rng = np.random.default_rng(41)
    t0 = rng.standard_normal((K, H, W, F)); t1 = rng.standard_normal((K, H, W, F)); t2 = rng.standard_normal((K, H, W, F))
    frozen = np.repeat(t2[:1], K, axis=0)
    out = score_splits(_ics([(t0.copy(), t0), (t1.copy(), t1), (frozen, t2)]))
    assert out["temp_var_ratio_min_ic_obs"] < 0.5           # per-IC catches the frozen IC
    assert out["temp_var_ratio_min"] > 0.5              # the sample-mean HIDES it (proves the point)


def test_per_ic_tvr_catches_exploding_ic():
    # An amplitude blow-up on one IC (the 60495 exploding-IC 434 class) trips the per-IC MAX.
    rng = np.random.default_rng(42)
    t0 = rng.standard_normal((K, H, W, F)); t1 = rng.standard_normal((K, H, W, F)); t2 = rng.standard_normal((K, H, W, F))
    out = score_splits(_ics([(t0.copy(), t0), (t1.copy(), t1), (t2 * 3.0, t2)]))
    assert out["temp_var_ratio_max_ic_obs"] > 2.5


def test_per_ic_phasetrack_catches_decorrelated_drifter():
    # 60497: a drifter with MATCHING amplitude but no tracking of truth passes the amplitude gate yet
    # reads low genuineness. tvr_min_ic ~1 (amplitude fine); track_vs_replay ~0 (best-match doesn't advance).
    rng = np.random.default_rng(43)
    truth = rng.standard_normal((K, H, W, F))
    drift = rng.standard_normal((K, H, W, F))           # independent field, same amplitude
    out = score_splits(_ics([(drift, truth)]))
    assert out["temp_var_ratio_min_ic_obs"] > 0.5           # amplitude alone would PASS
    assert out["phase_track_min_ic_obs"] < 0.5              # genuineness (track_vs_replay) catches the drift


def test_per_ic_phasetrack_track_vs_replay_separates_genuine_from_replay():
    # track_vs_replay: does the pred's best-match-to-truth frame ADVANCE with time? A genuine sim
    # tracks truth forward (best-match lag rises with k → ~+1); a replay that doesn't advance in step
    # (here time-reversed — the sharpest non-advancing case) has a DEscending lag → ~−1. This is the
    # phase-invariant, horizon-robust separator (57486=0.997 vs drifters ~0.09) that pointwise-r missed.
    rng = np.random.default_rng(47)
    truth = rng.standard_normal((K, H, W, F))
    genuine = truth.copy()
    replay = truth[::-1].copy()                         # runs the true sequence backwards
    g = score_splits(_ics([(genuine, truth)]))["phase_track_min_ic_obs"]
    r = score_splits(_ics([(replay, truth)]))["phase_track_min_ic_obs"]
    assert g > 0.5 > r                                  # genuine passes, replay rejected


def test_per_ic_genuine_tracker_passes_all_facets():
    # A faithful rollout (pred == truth) reads ~1 amplitude and ~1 correlation — admitted.
    rng = np.random.default_rng(44)
    truth = rng.standard_normal((K, H, W, F))
    out = score_splits(_ics([(truth.copy(), truth)]))
    assert 0.9 < out["temp_var_ratio_min_ic_obs"] < 1.1
    assert out["temp_var_ratio_max_ic_obs"] < 2.5
    assert out["phase_track_min_ic_obs"] > 0.9


def test_per_ic_tvr_terminal_window_catches_late_freeze():
    # 60496: dynamic@16 -> frozen@256. Over the TERMINAL window (last frames) a sim that goes static
    # late reads frozen, even though it moved early — the 16-step-from-start proxy would miss it.
    rng = np.random.default_rng(45)
    K2 = 40
    truth = rng.standard_normal((K2, H, W, F))
    pred = truth.copy()
    pred[4:] = truth[4:5]                                # dynamic frames 0-4, then frozen
    out = score_splits(_ics([(pred, truth)]))
    assert out["temp_var_ratio_min_ic_obs"] < 0.5           # terminal window sees the late freeze


def test_score_splits_objective_score_is_rmse_under_the_rmse_objective():
    # The facets are logged behavior, not a loss term: objective_score is RMSE under the `rmse`
    # objective, so a frozen cheat is NOT penalized in the score; its facets describe it instead.
    rng = np.random.default_rng(8)
    truth = rng.standard_normal((K, H, W, F))
    persistence = np.repeat(truth[:1], K, axis=0)
    out = score_splits(_by_split(persistence, truth), objective="rmse")
    assert out["objective_score"] == out["val_rmse"]
    assert out["val_dynamics_penalty"] > 0.8  # facets still logged as behavior
