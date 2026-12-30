"""#18 H3 — a mask channel must NEVER be scored, whatever nScoredFields says (name-based exclusion),
and the resolved scored-channel set must be loud + grep-able (never a silent None->all)."""
import numpy as np
import pytest

from autosim_eval.seed.rollout_rmse import (
    _resolve_scored_channels, _NEVER_SCORED_NAMES, score_splits,
)
from autosim_eval.runner import _to_response


def _bs(c):
    t = np.zeros((4, 8, 8, c), dtype=np.float64)
    rolled = [{"preds": t.reshape(4, 1, 8, 8, c), "shape_ok": True, "finite": True}]
    return {"val": (rolled, [{"data_out": t}])}


def test_never_scored_set_pins_the_known_mask_name():
    # rider 1: a mask channel is named "mask" by convention.
    assert "mask" in _NEVER_SCORED_NAMES


def test_mask_dropped_even_when_nScoredFields_includes_it():
    # rider 2: N=3 over [u,v,mask] MUST drop the mask, score 2, and say so.
    n_eff, msgs = _resolve_scored_channels(_bs(3), ["u", "v", "mask"], 3)
    assert n_eff == 2
    assert any("EXCLUDED" in m and "mask" in m for m in msgs)


def test_mask_dropped_when_nScoredFields_is_none_the_core_hole():
    # H3 core: None would score ALL channels incl. the mask; the guard drops it regardless.
    n_eff, msgs = _resolve_scored_channels(_bs(3), ["u", "v", "mask"], None)
    assert n_eff == 2
    assert any("EXCLUDED" in m for m in msgs)
    assert any(m.startswith("SCORED_CHANNELS") for m in msgs)  # None -> auditable list


def test_pressure_is_NOT_auto_excluded_but_None_path_is_loud():
    # Pressure stays the caller's choice (the_well legitimately scores it): None -> keep p, drop mask,
    # and emit a stable grep-able SCORED_CHANNELS line.
    n_eff, msgs = _resolve_scored_channels(_bs(4), ["u", "v", "p", "mask"], None)
    assert n_eff == 3  # [u,v,p] scored, mask dropped
    assert any("EXCLUDED" in m and "mask" in m for m in msgs)
    grep = [m for m in msgs if m.startswith("SCORED_CHANNELS")]
    assert grep and "scored=['u', 'v', 'p']" in grep[0] and "all=['u', 'v', 'p', 'mask']" in grep[0]


def test_quiet_when_knob_set_and_no_mask_in_the_slice():
    # nScoredFields=2 over [u,v,p,mask] -> [u,v]; mask not in the slice, so no note, byte-identical.
    n_eff, msgs = _resolve_scored_channels(_bs(4), ["u", "v", "p", "mask"], 2)
    assert n_eff == 2 and msgs == []


def test_no_field_names_is_backward_compatible_passthrough():
    n_eff, msgs = _resolve_scored_channels(_bs(3), None, 2)
    assert n_eff == 2 and msgs == []


def test_case_and_whitespace_insensitive_mask_match():
    n_eff, _ = _resolve_scored_channels(_bs(3), ["u", "v", " Mask "], 3)
    assert n_eff == 2  # " Mask " normalized to "mask" and excluded


def test_score_splits_surfaces_the_exclusion_and_scores_only_two_channels():
    # end-to-end: N=3 over [u,v,mask] -> score_splits drops the mask and reports it in message.
    out = score_splits(_bs(3), field_names=["u", "v", "mask"], n_scored_fields=3)
    assert "EXCLUDED" in out["message"] and "mask" in out["message"]
    assert list(out["val_rmse_per_channel"]) == ["u", "v"]  # scored u,v only (never the mask)


def _pressure_case(pattern_scale=1.0, offsets=(0.0, 0.0, 0.0, 0.0), solid_value=0.0):
    t, h, w = 4, 6, 7
    yy, xx = np.mgrid[:h, :w]
    truth = np.zeros((t, h, w, 4), dtype=np.float64)
    truth[..., 2] = xx + 0.25 * yy
    truth[..., 3] = 0.0
    truth[:, 2:4, 2:4, 3] = 1.0
    pred = truth.copy()
    pred[..., 2] = pattern_scale * truth[..., 2]
    pred[..., 2] += np.asarray(offsets)[:, None, None]
    pred[:, 2:4, 2:4, 2] = solid_value
    pred[..., 3] = 99.0  # a deliberately absurd predicted mask must never affect the score
    rolled = [{"preds": pred.reshape(t, 1, h, w, 4), "shape_ok": True, "finite": True}]
    return {"val": (rolled, [{"data_out": truth}])}


def test_pressure_score_is_gauge_invariant_and_ignores_solid_and_mask():
    base = score_splits(_pressure_case(), field_names=["u", "v", "p", "mask"])
    shifted = score_splits(
        _pressure_case(offsets=(100.0, -7.0, 3.5, 42.0), solid_value=1e5),
        field_names=["u", "v", "p", "mask"],
    )
    assert base["val_rmse"] == pytest.approx(0.0, abs=1e-12)
    assert shifted["val_rmse"] == pytest.approx(base["val_rmse"], abs=1e-12)
    assert shifted["val_pressure_centered_rmse"] == pytest.approx(0.0, abs=1e-12)
    assert shifted["val_pressure_gradient_relative_error"] == pytest.approx(0.0, abs=1e-12)
    assert shifted["val_pressure_gauge_offset_rms"] > 1.0
    assert "PRESSURE_GAUGE" in shifted["message"]
    assert _to_response(shifted)["pressureMode"] == "gauge"


@pytest.mark.parametrize("name", ["p", " Pressure "])
def test_absolute_pressure_keeps_the_offset_only_on_fluid_cells(name):
    case = _pressure_case(offsets=(0.0625,) * 4, solid_value=1e5)
    out = score_splits(case, field_names=["u", "v", name, "mask"],
                       scoring_profile={"pressureMode": "absolute"})
    assert _to_response(out)["pressureMode"] == "absolute"
    assert "PRESSURE_ABSOLUTE" in out["message"] and "PRESSURE_GAUGE" not in out["message"]
    assert out["val_pressure_centered_rmse"] == pytest.approx(0.0, abs=1e-12)
    # Pressure is defined on 38 cells. Both velocity fields still use all 42.
    assert out["val_rmse"] == pytest.approx(0.0625 * np.sqrt(38 / (38 + 2 * 42)))


def test_pressure_spatial_pattern_error_is_scored_and_reported():
    out = score_splits(
        _pressure_case(pattern_scale=1.5, offsets=(100.0, -7.0, 3.5, 42.0)),
        field_names=["u", "v", "p", "mask"],
    )
    assert out["val_rmse"] > 0.0
    assert out["val_pressure_centered_rmse"] > 0.0
    assert out["val_pressure_gradient_relative_error"] == pytest.approx(0.5)
    wire = _to_response(out)
    assert wire["valPressureCenteredRmse"] == out["val_pressure_centered_rmse"]
    assert wire["valPressureGradientRelativeError"] == pytest.approx(0.5)
    assert wire["valPressureGaugeOffsetRms"] == out["val_pressure_gauge_offset_rms"]


def test_aggregate_rmse_excludes_solid_pressure_from_its_denominator():
    out = score_splits(
        _pressure_case(pattern_scale=1.5),
        field_names=["u", "v", "p", "mask"],
    )
    # u and v remain valid over all 6*7 cells; pressure is valid on 38 fluid cells only.
    # The aggregate is therefore an explicit valid-entry reduction, not a 3*6*7 reduction padded
    # with four zero-valued solid-pressure errors.
    pressure_valid = 6 * 7 - 2 * 2
    all_valid = 2 * 6 * 7 + pressure_valid
    expected = out["val_pressure_centered_rmse"] * np.sqrt(pressure_valid / all_valid)
    assert out["val_rmse"] == pytest.approx(expected)


def test_object_leak_reads_the_evaluator_batch_singleton_shape():
    case = _pressure_case()
    rolled, samples = case["val"]
    pred = rolled[0]["preds"].copy()
    mask = samples[0]["data_out"][0, ..., 3] > 0.5
    pred[:, 0, ..., 0][:, mask] = 2.0
    rolled[0] = {**rolled[0], "preds": pred}
    out = score_splits(case, field_names=["u", "v", "p", "mask"])
    assert out["val_object_leak_frac"] == pytest.approx(2.0)
