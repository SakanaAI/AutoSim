"""Reported-only amplitude and target-difficulty facets.

In a visual review, six of seven acoustic best candidates carried only 50-88% of the
truth's fluctuation energy — invisible in every reported metric, and in one run an 18% `valRmse`
improvement (0.0663 -> 0.0544) corresponded to an energy fraction going 0.609 -> 0.988, so RMSE badly
understated the physical improvement. Separately, the `tensor_ds` target's spatial structure
decays ~7x across the scoring window, so late-window RMSE is scored against a near-trivial field.

Both are EXPOSED as metrics and never folded into a scalar objective.
"""
import numpy as np

from autosim_eval.seed.rollout_rmse import (
    _energy_fraction, _homogenized_baseline_rmse, _target_homogenization, score_splits,
)

K, H, W, F = 8, 16, 16, 2


def _pair(pred, truth):
    """(rolled, samples) for the facet helpers, shaped as the scorer delivers them."""
    return ([{"preds": pred.reshape(K, 1, H, W, F), "shape_ok": True, "finite": True}],
            [{"data_out": truth}])


def _val_split(pred, truth):
    rolled, samples = _pair(pred, truth)
    return {"val": (rolled, samples)}


# --- B2: energy fraction -------------------------------------------------------------------------

def test_energy_fraction_reads_one_on_a_perfect_match():
    rng = np.random.default_rng(29)
    truth = rng.standard_normal((K, H, W, F))
    mean, low, per_field = _energy_fraction(*_pair(truth.copy(), truth))
    assert abs(mean - 1.0) < 1e-9 and abs(low - 1.0) < 1e-9
    assert len(per_field) == F


def test_energy_fraction_detects_an_amplitude_deficit_rmse_understates():
    """The acoustic signature: correct structure, deficient amplitude. RMSE moves a little;
    the energy fraction moves a lot, which is the point of reporting it."""
    rng = np.random.default_rng(31)
    truth = rng.standard_normal((K, H, W, F))
    weak = truth * np.sqrt(0.6)      # 60% of the fluctuation energy
    mean, low, _ = _energy_fraction(*_pair(weak, truth))
    assert abs(mean - 0.6) < 1e-6 and abs(low - 0.6) < 1e-6


def test_energy_fraction_is_blind_to_a_uniform_offset():
    """FLUCTUATION energy, not raw mean-square: a constant offset carries no structure and must not
    read as energy the candidate reproduced."""
    rng = np.random.default_rng(37)
    truth = rng.standard_normal((K, H, W, F))
    offset = truth + 100.0
    mean, _, _ = _energy_fraction(*_pair(offset, truth))
    assert abs(mean - 1.0) < 1e-9


def test_energy_fraction_min_exposes_a_single_collapsed_channel():
    """The mean over channels hides a per-channel collapse; the min is why both are reported."""
    rng = np.random.default_rng(41)
    truth = rng.standard_normal((K, H, W, F))
    pred = truth.copy()
    pred[..., 1] = truth[..., 1].mean()        # channel 1 flattened to its own mean
    mean, low, per_field = _energy_fraction(*_pair(pred, truth))
    assert abs(per_field[0] - 1.0) < 1e-9
    assert low < 1e-6 and mean > 0.4           # the mean still looks half-healthy — hence the min


def test_energy_fraction_reaches_score_splits_without_touching_the_objective():
    rng = np.random.default_rng(43)
    truth = rng.standard_normal((K, H, W, F))
    weak = truth * np.sqrt(0.25)
    out = score_splits(_val_split(weak, truth), objective="rmse")
    assert abs(out["val_energy_fraction"] - 0.25) < 1e-6
    assert out["val_energy_fraction_min"] is not None
    assert len(out["val_energy_fraction_per_field"]) == F
    # Standing rule: expose metrics, never impose a scalar objective.
    assert out["objective_score"] == out["val_rmse"]


# --- B3: homogenization-aware context ------------------------------------------------------------

def _decaying_target():
    """A target whose spatial structure decays across the window, like `tensor_ds`."""
    rng = np.random.default_rng(47)
    base = rng.standard_normal((H, W, F))
    truth = np.stack([base * (0.75 ** k) for k in range(K)])
    return truth


def test_target_homogenization_is_flat_for_a_stationary_target():
    rng = np.random.default_rng(53)
    truth = rng.standard_normal((K, H, W, F))
    ratio = _target_homogenization([{"data_out": truth}])
    assert 0.7 < ratio < 1.4           # a stationary random target neither flattens nor sharpens


def test_target_homogenization_detects_a_decaying_target():
    truth = _decaying_target()
    ratio = _target_homogenization([{"data_out": truth}])
    assert abs(ratio - 0.75 ** (K - 1)) < 1e-9      # ~0.13 — the target really does flatten
    assert ratio < 0.2


def test_homogenized_baseline_falls_with_the_target_it_measures():
    """The control's own error shrinks as the target flattens — which is exactly the warning: an
    apparently low val_rmse late in such a window may be no better than predicting the mean."""
    truth = _decaying_target()
    rolled, samples = _pair(np.zeros((K, H, W, F)), truth)
    decaying = _homogenized_baseline_rmse(rolled, samples)

    rng = np.random.default_rng(59)
    flat_truth = rng.standard_normal((K, H, W, F))
    stationary = _homogenized_baseline_rmse(*_pair(np.zeros((K, H, W, F)), flat_truth))
    assert decaying < stationary


def test_homogenized_baseline_is_zero_for_a_spatially_uniform_target():
    truth = np.broadcast_to(np.arange(K, dtype=float)[:, None, None, None],
                            (K, H, W, F)).copy()     # each frame spatially constant
    assert _homogenized_baseline_rmse(*_pair(truth.copy(), truth)) < 1e-12


def test_score_splits_reports_homogenization_context_without_gating():
    truth = _decaying_target()
    rng = np.random.default_rng(61)
    pred = truth + 0.01 * rng.standard_normal(truth.shape)
    out = score_splits(_val_split(pred, truth), objective="rmse")
    assert out["val_target_homogenization"] < 0.2
    assert out["val_homogenized_baseline_rmse"] > out["val_rmse"]   # the candidate beats the control
    assert out["objective_score"] == out["val_rmse"]                # reported only — no gating change
