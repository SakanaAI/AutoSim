"""Dataset-declared render policies: the neutral zero region (for example land) and calendar labels.

Both are opt-in per dataset in the registry (`render_zero_region_label`, `calendar_scalars`), so
every other dataset must render exactly as before. A monthly gridded dataset with a land region is
stood in for by a registry double named `monthly_obs`."""
import types

import numpy as np
import pytest

from autosim_render import animate as A

MONTHLY = types.SimpleNamespace(render_zero_region_label="land", calendar_scalars=True, calendar_step_days=0,
                                scalar_names=["init_year", "init_month"], forcing_scalar_names=[],
                                render_profile={})


@pytest.fixture(autouse=True)
def registry_double(monkeypatch):
    real = A._registry_spec
    monkeypatch.setattr(A, "_registry_spec", lambda d: MONTHLY if d == "monthly_obs" else real(d))


def _per(gt_frames):
    return {0: {"gt": list(gt_frames), "pred": list(gt_frames), "err": [np.zeros_like(g) for g in gt_frames],
                "rmse": [0.0] * len(gt_frames)}}


def test_zero_region_is_the_cells_zero_in_every_frame_for_a_declaring_dataset():
    rng = np.random.default_rng(0)
    frames = [rng.standard_normal((3, 4)) for _ in range(5)]
    for f in frames:
        f[0, :2] = 0.0                       # land
    frames[2][1, 1] = 0.0                    # zero once only: a live cell
    label, region = A.zero_region("monthly_obs", [0], _per(frames))
    assert label == "land"
    want = np.zeros((3, 4), dtype=bool)
    want[0, :2] = True
    np.testing.assert_array_equal(region, want)


def test_zero_region_is_off_for_datasets_that_do_not_declare_it():
    frames = [np.zeros((3, 4)) + np.eye(3, 4) * k for k in range(1, 4)]
    assert A.zero_region("plume_ds", [0], _per(frames)) == (None, None)
    assert A.zero_region("not_a_dataset", [0], _per(frames)) == (None, None)


def test_rmse_outside_the_region_ignores_region_cells():
    err = [np.ones((2, 2)), np.ones((2, 2))]
    err[0][0, 0] = 100.0
    per = {0: {"err": err, "rmse": [0.0, 0.0]}}
    region = np.zeros((2, 2), dtype=bool)
    region[0, 0] = True
    A._rmse_outside(per, [0], region)
    assert per[0]["rmse"] == [1.0, 1.0]


def test_calendar_labels_count_months_from_the_initialization_month():
    labels = A.calendar_step_labels("monthly_obs", [2011.0, 11.0], 3)
    assert labels == ["2011-11", "2011-12", "2012-01", "2012-02"]
    assert A.simulation_caption("monthly_obs-s022", 2, labels) == "Simulation 22 · 2012-01 · lead 2"


def test_calendar_labels_are_off_for_other_datasets_and_bad_scalars():
    assert A.calendar_step_labels("plume_ds", [2011.0, 11.0], 3) is None
    assert A.calendar_step_labels("monthly_obs", [2011.0, 13.0], 3) is None
    assert A.calendar_step_labels("monthly_obs", [], 3) is None
    assert A.simulation_caption("shear_ds-s022", 32) == "Simulation 22 · t = 32"
