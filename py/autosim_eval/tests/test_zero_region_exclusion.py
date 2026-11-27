"""Static zero-region scoring: the pressure-gauge log must describe what actually happened, and a
dataset may declare that identically-zero truth cells are not a physics target.

Both halves come from one measurement: the_well acoustic sets name `[pressure, velocity_x,
velocity_y]` and NO `mask` channel, so `_prepare_pressure_for_scoring` found no mask, excluded
nothing, and still printed "solid-mask cells excluded" — while 28.5-38.2 % of every acoustic frame
is a cell whose truth is identically zero for the whole scored window.
"""
import numpy as np
import pytest

from autosim_eval.runner import _to_response
from autosim_eval.seed.rollout_rmse import score_splits

# Channel names with no `pressure` and no `mask`, so the denominator arithmetic below is exactly the
# exclusion under test and not the gauge-alignment path (which recentres and zeroes pressure).
PLAIN = ["a", "b", "c"]
ACOUSTIC = ["pressure", "velocity_x", "velocity_y"]


def _case(names=PLAIN, pred_in_zero=0.0, zero_rows=3, steps=4, h=8, w=8):
    """A three-channel set whose first `zero_rows` rows are identically zero in the truth at every
    step — the acoustic solid-region signature."""
    n = len(names)
    truth = np.zeros((steps, h, w, n), dtype=np.float64)
    yy, xx = np.mgrid[:h, :w]
    live = np.ones((h, w), dtype=bool)
    live[:zero_rows] = False
    for c in range(n):
        truth[:, ..., c] = np.where(live, (xx + 0.5 * yy + c + 1.0), 0.0)
    pred = truth.copy()
    pred[:, :zero_rows, :, :] = pred_in_zero
    rolled = [{"preds": pred.reshape(steps, 1, h, w, n), "shape_ok": True, "finite": True}]
    return {"val": (rolled, [{"data_out": truth}])}


def test_pressure_message_does_not_claim_an_exclusion_that_never_happened():
    out = score_splits(_case(ACOUSTIC), field_names=ACOUSTIC)
    assert "PRESSURE_GAUGE" in out["message"]
    assert "solid-mask cells excluded" not in out["message"]
    assert "no mask channel" in out["message"]


def test_pressure_message_still_reports_a_real_mask_exclusion():
    t, h, w = 3, 6, 6
    truth = np.zeros((t, h, w, 4), dtype=np.float64)
    truth[..., 0] = 1.0
    truth[:, 2:4, 2:4, 3] = 1.0  # the mask channel
    rolled = [{"preds": truth.reshape(t, 1, h, w, 4).copy(), "shape_ok": True, "finite": True}]
    out = score_splits({"val": (rolled, [{"data_out": truth}])},
                       field_names=["pressure", "u", "v", "mask"])
    assert "solid-mask cells excluded" in out["message"]


def test_zero_cells_are_scored_unless_the_dataset_declares_otherwise():
    """The default stays byte-identical: an identically-zero region is part of the denominator."""
    out = score_splits(_case(pred_in_zero=1.0), field_names=PLAIN)
    assert out["val_rmse"] > 0.0
    assert out["val_zero_region_frac"] is None
    assert out["val_zero_region_source"] is None
    assert "ZERO_REGION" not in out["message"]


def test_declared_exclusion_reports_the_region_it_removed():
    out = score_splits(_case(), field_names=PLAIN,
                       scoring_profile={"excludeStaticZeroCells": True})
    assert out["val_rmse"] == pytest.approx(0.0, abs=1e-12)
    assert out["val_zero_region_frac"] == pytest.approx(3 / 8)  # 3 of 8 rows are dead
    assert out["val_zero_region_source"] == "derived-static-zero"
    assert "ZERO_REGION excluded 37.5%" in out["message"]


def test_the_excluded_region_shrinks_the_denominator_not_the_error():
    """An error confined to the LIVE cells must grow when the dead cells stop diluting it."""
    case = _case()
    rolled, samples = case["val"]
    pred = rolled[0]["preds"].copy()
    pred[:, 0, 4:, :, :] += 1.0  # unit error on 4 of 8 rows, all of them live
    rolled[0] = {**rolled[0], "preds": pred}
    scored_all = score_splits({"val": (rolled, samples)}, field_names=PLAIN)
    scored_live = score_splits({"val": (rolled, samples)}, field_names=PLAIN,
                               scoring_profile={"excludeStaticZeroCells": True})
    assert scored_all["val_rmse"] == pytest.approx(np.sqrt(4 / 8))
    assert scored_live["val_rmse"] == pytest.approx(np.sqrt(4 / 5))
    assert scored_live["val_rmse"] > scored_all["val_rmse"]


def test_prediction_leaking_into_the_excluded_region_is_reported_not_hidden():
    """Exclusion must not create a blind spot: what the candidate emits there is still measured."""
    out = score_splits(_case(pred_in_zero=2.0), field_names=PLAIN,
                       scoring_profile={"excludeStaticZeroCells": True})
    assert out["val_rmse"] == pytest.approx(0.0, abs=1e-12)   # the leak is out of the denominator
    assert out["val_zero_region_leak_rms"] == pytest.approx(2.0)  # ...and still on the record


def test_a_gauge_aligned_pressure_channel_cannot_leak_by_construction():
    """Documented consequence: pressure is centred and zeroed inside the excluded region, so it
    contributes nothing to the leak. The velocity channels still do."""
    out = score_splits(_case(ACOUSTIC, pred_in_zero=2.0), field_names=ACOUSTIC,
                       scoring_profile={"excludeStaticZeroCells": True})
    assert out["val_zero_region_leak_rms"] == pytest.approx(np.sqrt((0.0 + 4.0 + 4.0) / 3))


def test_a_wholly_zero_target_is_never_excluded_away():
    """Guard: excluding everything would leave no denominator, so the policy declines and says so."""
    steps, h, w = 3, 5, 5
    truth = np.zeros((steps, h, w, 2), dtype=np.float64)
    rolled = [{"preds": np.ones((steps, 1, h, w, 2)), "shape_ok": True, "finite": True}]
    out = score_splits({"val": (rolled, [{"data_out": truth}])}, field_names=["a", "b"],
                       scoring_profile={"excludeStaticZeroCells": True})
    assert out["val_rmse"] == pytest.approx(1.0)  # every cell still scored
    assert out["val_zero_region_source"] is None
    assert "ZERO_REGION declined" in out["message"]


def test_a_target_with_no_dead_cell_declines_loudly():
    steps, h, w = 3, 4, 4
    truth = np.ones((steps, h, w, 2), dtype=np.float64)
    rolled = [{"preds": truth.reshape(steps, 1, h, w, 2).copy(), "shape_ok": True, "finite": True}]
    out = score_splits({"val": (rolled, [{"data_out": truth}])}, field_names=["a", "b"],
                       scoring_profile={"excludeStaticZeroCells": True})
    assert out["val_zero_region_source"] is None
    assert "ZERO_REGION declined" in out["message"] and "no identically-zero cell" in out["message"]


def test_the_facets_reach_the_wire_response():
    out = score_splits(_case(pred_in_zero=2.0), field_names=PLAIN,
                       scoring_profile={"excludeStaticZeroCells": True})
    wire = _to_response(out)
    assert wire["valZeroRegionFrac"] == pytest.approx(3 / 8)
    assert wire["valZeroRegionLeakRms"] == pytest.approx(2.0)
    assert wire["valZeroRegionSource"] == "derived-static-zero"


