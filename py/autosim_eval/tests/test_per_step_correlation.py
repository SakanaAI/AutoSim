"""Per-step state correlation — the horizon-RESOLVED partner of `per_step_rmse`.

`terminal_state_correlation` says only "decorrelated by the end of the window"; the pooled `val_rmse`
says only "this much error on average". Neither can say WHERE the rollout stopped tracking, and on
`tensor_ds` that is the reading that separates the two candidate basins: a frozen shrinkage
regression is correlated with nothing from step 1 and scores the corpus MINIMUM pooled RMSE, while a
working nematic solver tracks for the first half of the window and scores worse — because in the
decorrelated tail an amplitude-matched rollout scores sqrt(2)*sigma and a dead one 1.0*sigma.

Log-only: nothing in the gate, the minimal condition or any objective reads this curve.
"""
import numpy as np
import pytest

from autosim_eval.runner import _to_response
from autosim_eval.seed.rollout_rmse import score_splits

RNG = np.random.default_rng(7)


def _split(pred, truth):
    steps = truth.shape[0]
    rolled = [{"preds": pred.reshape(steps, 1, *truth.shape[1:]), "shape_ok": True, "finite": True}]
    return {"val": (rolled, [{"data_out": truth}])}


def _truth(steps=6, h=8, w=8, fields=2):
    return RNG.standard_normal((steps, h, w, fields))


def test_a_perfect_prediction_correlates_at_every_step():
    truth = _truth()
    out = score_splits(_split(truth.copy(), truth), field_names=["a", "b"])
    curve = out["val_per_step_state_correlation"]
    assert len(curve) == truth.shape[0]
    assert curve == pytest.approx([1.0] * truth.shape[0], abs=1e-9)


def test_it_reports_WHERE_tracking_is_lost_not_only_that_it_was():
    """The discriminating case: right for the first half, unrelated for the second."""
    truth = _truth(steps=8)
    pred = truth.copy()
    pred[4:] = RNG.standard_normal(pred[4:].shape)
    out = score_splits(_split(pred, truth), field_names=["a", "b"])
    curve = out["val_per_step_state_correlation"]
    assert curve[:4] == pytest.approx([1.0] * 4, abs=1e-9)
    assert max(abs(c) for c in curve[4:]) < 0.5
    # The terminal scalar, read on the whole window, cannot separate this from "never tracked".
    assert abs(out["terminal_state_correlation"]) < 0.6


def test_a_frozen_prediction_decorrelates_immediately():
    truth = _truth(steps=6)
    frozen = np.repeat(truth[:1], truth.shape[0], axis=0)
    curve = score_splits(_split(frozen, truth), field_names=["a", "b"])["val_per_step_state_correlation"]
    assert curve[0] == pytest.approx(1.0, abs=1e-9)      # step 1 IS the frame it froze on
    assert max(abs(c) for c in curve[1:]) < 0.5          # …and nothing after it


def test_an_unmeasurable_step_is_null_never_zero():
    """A frame flat on either side has no defined correlation; scoring it 0 would read as
    decorrelation, so it is null and the curve keeps its step alignment."""
    truth = _truth(steps=4)
    truth[2] = 0.0                                        # a spatially flat truth frame
    curve = score_splits(_split(truth.copy(), truth), field_names=["a", "b"])["val_per_step_state_correlation"]
    assert len(curve) == 4
    assert curve[2] is None
    assert curve[1] == pytest.approx(1.0, abs=1e-9)
    assert curve[3] == pytest.approx(1.0, abs=1e-9)


def test_the_curve_is_null_when_nothing_scored():
    truth = np.zeros((3, 4, 4, 2))
    rolled = [{"preds": np.zeros((3, 1, 4, 4, 2)), "shape_ok": True, "finite": False}]
    out = score_splits({"val": (rolled, [{"data_out": truth}])}, field_names=["a", "b"])
    assert out["val_per_step_state_correlation"] is None


def test_the_curve_reaches_the_wire_response_beside_the_rmse_curve():
    truth = _truth(steps=5)
    pred = truth.copy()
    pred[3:] = -pred[3:]
    wire = _to_response(score_splits(_split(pred, truth), field_names=["a", "b"]))
    assert len(wire["valPerStepStateCorrelation"]) == 5
    assert len(wire["valPerStepRmse"]) == 5
    assert wire["valPerStepStateCorrelation"][0] == pytest.approx(1.0, abs=1e-9)
    assert wire["valPerStepStateCorrelation"][-1] == pytest.approx(-1.0, abs=1e-9)
