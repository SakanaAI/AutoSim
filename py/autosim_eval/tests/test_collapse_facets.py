"""Terminal state correlation (B3) and structural amplification (B4).

Both facets exist because `valRmse` and `valVariancePenalty` cannot tell "reproduces the physics"
from "preserves the amplitude spectrum and scrambles the phase". On `tensor_ds` the two
bests were statistically DECORRELATED from the truth in every weighted channel by the end of the
window (|r| <= 0.09) while `valVariancePenalty` read a healthy 0.062-0.095; and the truth's velocity
structure grows 19.19x over the achievable horizon while both bests reproduce 0.048 of that.

Reported per channel and aggregated, never folded into a scalar objective.
"""
import numpy as np
import pytest

from autosim_eval.runner import _to_response
from autosim_eval.seed.rollout_rmse import score_splits

RNG = np.random.default_rng(11)


def _split(pred, truth):
    steps = truth.shape[0]
    rolled = [{"preds": pred.reshape(steps, 1, *truth.shape[1:]), "shape_ok": True, "finite": True}]
    return {"val": (rolled, [{"data_out": truth}])}


def _growing_truth(steps=8, h=8, w=8, growth=4.0):
    """A truth whose spatial structure AMPLIFIES over the window, like the active-matter instability."""
    base = RNG.standard_normal((h, w, 2))
    scale = np.linspace(1.0, growth, steps)[:, None, None, None]
    return base[None] * scale


def test_a_perfect_prediction_correlates_and_amplifies_exactly():
    truth = _growing_truth()
    out = score_splits(_split(truth.copy(), truth), field_names=["a", "b"])
    assert out["terminal_state_correlation"] == pytest.approx(1.0, abs=1e-9)
    assert out["terminal_state_correlation_min"] == pytest.approx(1.0, abs=1e-9)
    assert out["val_structural_amplification"] == pytest.approx(1.0, abs=1e-9)
    assert out["val_structural_ratio_truth_per_field"] == pytest.approx([4.0, 4.0], rel=1e-9)


def test_a_phase_scrambled_prediction_keeps_amplitude_and_loses_correlation():
    """The measured active-matter failure: right variance, no relationship to the truth."""
    truth = _growing_truth()
    scrambled = truth.copy()
    for c in range(truth.shape[-1]):
        flat = truth[..., c].reshape(truth.shape[0], -1)
        perm = RNG.permutation(flat.shape[1])
        scrambled[..., c] = flat[:, perm].reshape(truth.shape[0], *truth.shape[1:-1])
    out = score_splits(_split(scrambled, truth), field_names=["a", "b"])
    # Amplitude is untouched, so the variance penalty says nothing is wrong...
    assert out["val_variance_penalty"] == pytest.approx(0.0, abs=1e-9)
    # ...while the state correlation reports the decorrelation the variance facet cannot see.
    assert abs(out["terminal_state_correlation"]) < 0.5
    # A permutation preserves the per-frame spatial std, so amplification still matches.
    assert out["val_structural_amplification"] == pytest.approx(1.0, abs=1e-9)


def test_a_non_amplifying_prediction_is_caught_by_the_amplification_ratio():
    """B4's sharpest number: the truth grows 4x, the propagator holds its amplitude flat."""
    truth = _growing_truth(growth=4.0)
    flat_pred = np.repeat(truth[:1], truth.shape[0], axis=0)  # frozen at the first frame
    out = score_splits(_split(flat_pred, truth), field_names=["a", "b"])
    assert out["val_structural_ratio_pred_per_field"] == pytest.approx([1.0, 1.0], rel=1e-9)
    assert out["val_structural_ratio_truth_per_field"] == pytest.approx([4.0, 4.0], rel=1e-9)
    assert out["val_structural_amplification"] == pytest.approx(0.25, rel=1e-9)
    assert out["val_structural_amplification_min"] == pytest.approx(0.25, rel=1e-9)


def test_the_worst_channel_is_reported_beside_the_mean():
    truth = _growing_truth(growth=4.0)
    pred = truth.copy()
    pred[..., 1] = np.repeat(truth[:1, ..., 1], truth.shape[0], axis=0)  # only channel 1 collapses
    out = score_splits(_split(pred, truth), field_names=["a", "b"])
    per_field = out["val_structural_amplification_per_field"]
    assert per_field[0] == pytest.approx(1.0, rel=1e-9)
    assert per_field[1] == pytest.approx(0.25, rel=1e-9)
    assert out["val_structural_amplification_min"] == pytest.approx(0.25, rel=1e-9)
    assert out["val_structural_amplification"] == pytest.approx(0.625, rel=1e-9)
    corr = out["terminal_state_correlation_per_field"]
    assert corr[0] == pytest.approx(1.0, abs=1e-9)
    assert out["terminal_state_correlation_min"] == pytest.approx(min(corr))


def test_an_anti_correlated_channel_reports_a_negative_correlation():
    truth = _growing_truth()
    out = score_splits(_split(-truth.copy(), truth), field_names=["a", "b"])
    assert out["terminal_state_correlation"] == pytest.approx(-1.0, abs=1e-9)


def test_the_facets_are_null_when_nothing_scored():
    truth = np.zeros((3, 4, 4, 2))
    rolled = [{"preds": np.zeros((3, 1, 4, 4, 2)), "shape_ok": True, "finite": False}]
    out = score_splits({"val": (rolled, [{"data_out": truth}])}, field_names=["a", "b"])
    assert out["terminal_state_correlation"] is None
    assert out["val_structural_amplification"] is None


def test_the_facets_reach_the_wire_response():
    truth = _growing_truth(growth=4.0)
    flat_pred = np.repeat(truth[:1], truth.shape[0], axis=0)
    wire = _to_response(score_splits(_split(flat_pred, truth), field_names=["a", "b"]))
    assert wire["terminalStateCorrelation"] == pytest.approx(1.0, abs=1e-9)
    assert wire["terminalStateCorrelationMin"] == pytest.approx(1.0, abs=1e-9)
    assert wire["terminalStateCorrelationPerField"] == pytest.approx([1.0, 1.0], abs=1e-9)
    assert wire["valStructuralAmplification"] == pytest.approx(0.25, rel=1e-9)
    assert wire["valStructuralAmplificationMin"] == pytest.approx(0.25, rel=1e-9)
    assert wire["valStructuralAmplificationPerField"] == pytest.approx([0.25, 0.25], rel=1e-9)
    assert wire["valStructuralRatioPredPerField"] == pytest.approx([1.0, 1.0], rel=1e-9)
    assert wire["valStructuralRatioTruthPerField"] == pytest.approx([4.0, 4.0], rel=1e-9)
