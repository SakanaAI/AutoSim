"""Exogenous forcing scalars and the day-based calendar (opt-in per dataset in the registry).

A dataset with `forcing_scalar_names` stages its forcing as time-varying scalars. The access code
appends the forcing of the input window and of the forecast horizon to each window's `scalars`.
These tests build a small weekly dataset with daily forcing and check, through the real the_well
loader:

1. the layout and order of the forcing block and the calendar scalars,
2. that no future value of a field channel reaches the candidate inputs (`data_in`, `scalars`),
3. that the access code refuses files whose forcing names or values are wrong,
4. that datasets without the flag render no forcing code,
5. the clip labels of a day-based calendar and the observation statistics before the forcing block.
"""
import datetime
import os
import pathlib
import sys
from dataclasses import replace

import numpy as np
import pytest

HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import dataset_registry as reg  # noqa: E402
import seed_kb  # noqa: E402

h5py = pytest.importorskip("h5py")

NAME = "forcing_wave"
N_IN, HORIZON, N_SUB = 3, 4, 7
VARS = ["wave_height", "water_level"]
NY, NX = 4, 6
EPOCH = datetime.date(1970, 1, 1)
# Weekly frames. The first frame of each file, as a date. The train file crosses a year end.
FILES = {"train": (datetime.date(2003, 12, 1), 14), "val": (datetime.date(2005, 1, 3), 12),
         "test": (datetime.date(2011, 1, 3), 10)}


def _spec(**over):
    base = dict(
        problem_id=NAME, well_dataset_name=NAME, well_access_by_path=True, split_by_file=True,
        calendar_scalars=True, calendar_step_days=7, field_names=["z"],
        scalar_names=["init_year", "init_day_of_year"], forcing_scalar_names=list(VARS),
        forcing_scalar_units=["m", "m"], forcing_substeps=N_SUB, n_steps_input=N_IN,
        rollout_horizon=HORIZON, max_horizon=HORIZON, n_train=50, n_val=50, n_test=50, n_ood=0)
    base.update(over)
    return reg.ProblemSpec(**base)


def _state(file_no, n_t):
    """Field values that are unique per file, frame and cell, and exact in float32."""
    t, y, x = np.meshgrid(np.arange(n_t), np.arange(NY), np.arange(NX), indexing="ij")
    return (100000 * (file_no + 1) + 100 * t + 10 * y + x).astype(np.float32)


def _forcing(file_no, n_t):
    """[time, substep, variable]; negative, so no value equals a field value."""
    t, j, v = np.meshgrid(np.arange(n_t), np.arange(N_SUB), np.arange(len(VARS)), indexing="ij")
    return -(1000.0 * (file_no + 1) + 10 * t + j + 0.25 * v)


def _write(path, days, state, forcing, names):
    """One trajectory in the_well layout, forcing as time-varying scalars `[1, time]`."""
    with h5py.File(path, "w") as f:
        f.attrs["dataset_name"] = NAME
        f.attrs["grid_type"] = "cartesian"
        f.attrs["n_spatial_dims"] = 2
        f.attrs["n_trajectories"] = 1
        f.attrs["simulation_parameters"] = []
        dims = f.create_group("dimensions")
        dims.attrs["spatial_dims"] = ["x", "y"]
        t = dims.create_dataset("time", data=np.asarray(days, dtype=np.float32))
        t.attrs["sample_varying"], t.attrs["time_varying"] = False, True
        for name, n in (("x", NY), ("y", NX)):
            c = dims.create_dataset(name, data=np.arange(n, dtype=np.float32))
            c.attrs["sample_varying"], c.attrs["time_varying"] = False, False
        bcs = f.create_group("boundary_conditions")
        for name, n in (("x", NY), ("y", NX)):
            g = bcs.create_group(f"{name}_open")
            g.attrs["associated_dims"] = [name]
            g.attrs["associated_fields"] = []
            g.attrs["bc_type"] = "OPEN"
            g.attrs["sample_varying"], g.attrs["time_varying"] = False, False
            m = np.zeros(n, dtype=bool)
            m[0] = m[-1] = True
            g.create_dataset("mask", data=m)
        sc = f.create_group("scalars")
        sc.attrs["field_names"] = list(names)
        flat = forcing.reshape(forcing.shape[0], -1)
        for k, name in enumerate(names):
            d = sc.create_dataset(name, data=flat[None, :, k].astype(np.float64))
            d.attrs["sample_varying"], d.attrs["time_varying"] = True, True
        t0 = f.create_group("t0_fields")
        t0.attrs["field_names"] = ["z"]
        d = t0.create_dataset("z", data=state[None])
        d.attrs["dim_varying"] = [True, True]
        d.attrs["sample_varying"], d.attrs["time_varying"] = True, True
        for tier in ("t1_fields", "t2_fields"):
            f.create_group(tier).attrs["field_names"] = []


def _stage(tmp_path, names=None, forcing_of=None):
    root = tmp_path / NAME
    (root / "data" / "valid").mkdir(parents=True)
    truth = {}
    for no, (split, (first, n_t)) in enumerate(FILES.items()):
        days = np.array([(first - EPOCH).days + 7 * k for k in range(n_t)])
        state = _state(no, n_t)
        forcing = _forcing(no, n_t) if forcing_of is None else forcing_of(no, n_t, state)
        _write(root / "data" / "valid" / f"{split}.hdf5", days, state, forcing,
               names or seed_kb.forcing_file_names(_spec()))
        truth[split] = dict(days=days, state=state, forcing=forcing)
    return root, truth


def _run_access(root, spec, want="train,val,test"):
    prev = os.environ.get("AUTOSIM_INTERNAL_EVAL_SPLITS")
    os.environ["AUTOSIM_INTERNAL_EVAL_SPLITS"] = want
    try:
        ns: dict = {}
        code = seed_kb.well_access(replace(spec, data_root=str(root.parent)))
        exec(compile(code, "<access>", "exec"), ns)
        return ns["load_samples"]()
    finally:
        if prev is None:
            os.environ.pop("AUTOSIM_INTERNAL_EVAL_SPLITS", None)
        else:
            os.environ["AUTOSIM_INTERNAL_EVAL_SPLITS"] = prev


def _frame_of(rec, truth):
    """Index, in the split's file, of the window's last input frame, from its calendar scalars."""
    d = datetime.date(int(rec["scalars"][0]), 1, 1) + datetime.timedelta(int(rec["scalars"][1]) - 1)
    return list(truth["days"]).index((d - EPOCH).days)


def future_field_values_in_inputs(rec):
    """Future field values (`data_out`) that also occur in what a candidate receives."""
    future = np.unique(np.asarray(rec["data_out"], dtype=np.float64))
    given = np.concatenate([np.asarray(rec["data_in"], dtype=np.float64).ravel(),
                            np.asarray(rec["scalars"], dtype=np.float64).ravel(), [rec["dt"]]])
    return np.intersect1d(future, given)


# --- 1. layout --------------------------------------------------------------------------------

def test_file_names_are_substep_major():
    names = seed_kb.forcing_file_names(_spec())
    assert len(names) == N_SUB * len(VARS)
    assert names[:3] == ["wave_height_sub0", "water_level_sub0", "wave_height_sub1"]
    assert names[-1] == "water_level_sub6"


@pytest.mark.parametrize("order, count", [("", 4), ("file", 4), ("first", 1)])
def test_file_split_overlap_uses_the_requested_windows(tmp_path, monkeypatch, order, count):
    pytest.importorskip("the_well")
    from autosim_eval.well_overlap import frame_overlap

    root, _ = _stage(tmp_path)
    monkeypatch.setenv("AUTOSIM_INTERNAL_EVAL_SPLITS", "test")
    ns = {}
    exec(seed_kb.well_access(_spec(data_root=str(root.parent), split_file_order=order)), ns)
    data = ns["_load_well_draw"]()
    report = frame_overlap(data.pop("_well_draw"))
    assert set(data) == {"test"}
    assert report["policy"] == "files"
    assert report["testWindows"] == len(data["test"]) == count
    assert report["testTargetsInTrain"] == report["testTargetsInVal"] == 0


def test_forcing_block_covers_input_window_and_horizon(tmp_path):
    pytest.importorskip("the_well")
    root, truth = _stage(tmp_path)
    splits = _run_access(root, _spec())
    assert {k: len(v) for k, v in splits.items()} == {"train": 8, "val": 6, "test": 4}
    for split, recs in splits.items():
        for r in recs:
            sc = r["scalars"]
            assert sc.dtype == np.float64 and sc.shape == (2 + (N_IN + HORIZON) * N_SUB * len(VARS),)
            k = _frame_of(r, truth[split])
            np.testing.assert_array_equal(r["data_in"][..., 0], truth[split]["state"][k - N_IN + 1:k + 1])
            block = sc[2:].reshape(N_IN + HORIZON, N_SUB, len(VARS))
            np.testing.assert_array_equal(block, truth[split]["forcing"][k - N_IN + 1:k + HORIZON + 1])
            assert r["data_in"].shape == (N_IN, NY, NX, 1) and r["data_out"].shape == (HORIZON, NY, NX, 1)
            assert r["dt"] == 7.0


def test_calendar_scalars_are_year_and_day_of_year(tmp_path):
    pytest.importorskip("the_well")
    root, truth = _stage(tmp_path)
    recs = _run_access(root, _spec(), want="train")["train"]
    got = sorted((int(r["scalars"][0]), int(r["scalars"][1])) for r in recs)
    first = FILES["train"][0]
    dates = [first + datetime.timedelta(days=7 * k) for k in range(N_IN - 1, N_IN - 1 + len(recs))]
    assert got == sorted((d.year, d.timetuple().tm_yday) for d in dates)
    assert {y for y, _ in got} == {2003, 2004}


def test_the_agent_facing_text_states_layout_units_and_hindcast():
    code = seed_kb.well_access(_spec())
    for text in ("F = scalars[2:]", f"F.reshape(n_steps_input + n_steps, {N_SUB}, {len(VARS)})",
                 "wave_height, water_level", "units, same order: m, m", "OBSERVED forcing",
                 "hindcast", "init_year, init_day_of_year", "days since 1970-01-01"):
        assert text in code, text
    compile(code, "<access>", "exec")
    assert "units, same order: not stated" in seed_kb.well_access(_spec(forcing_scalar_units=[]))


# --- 2. leak check ----------------------------------------------------------------------------

def test_no_future_field_value_reaches_the_candidate_inputs(tmp_path):
    pytest.importorskip("the_well")
    root, _ = _stage(tmp_path)
    splits = _run_access(root, _spec())
    for split, recs in splits.items():
        for r in recs:
            assert future_field_values_in_inputs(r).size == 0, split


def test_the_leak_check_detects_field_values_staged_as_forcing(tmp_path):
    """Control: a staging error that copies the field into the forcing must fail the check."""
    pytest.importorskip("the_well")

    def leaking(no, n_t, state):
        f = _forcing(no, n_t)
        f[:, 0, 0] = state[:, 1, 2]
        return f

    root, _ = _stage(tmp_path, forcing_of=leaking)
    recs = _run_access(root, _spec(), want="val")["val"]
    assert all(future_field_values_in_inputs(r).size == HORIZON for r in recs)


def test_the_fragment_reads_only_the_shape_of_the_output_fields():
    frag = seed_kb.forcing_code(_spec())
    assert frag.count("do.") == 1 and "do.shape[0]" in frag
    assert "output_fields" not in frag and "input_fields" not in frag


# --- 3. refusals ------------------------------------------------------------------------------

def test_access_refuses_wrong_forcing_names(tmp_path):
    pytest.importorskip("the_well")
    names = seed_kb.forcing_file_names(_spec())
    root, _ = _stage(tmp_path, names=names[1:] + names[:1])
    with pytest.raises(ValueError, match="forcing scalar names mismatch"):
        _run_access(root, _spec(), want="val")


def test_access_refuses_non_finite_forcing(tmp_path):
    pytest.importorskip("the_well")

    def gap(no, n_t, state):
        f = _forcing(no, n_t)
        f[5, 3, 1] = np.nan
        return f

    root, _ = _stage(tmp_path, forcing_of=gap)
    with pytest.raises(ValueError, match="non-finite"):
        _run_access(root, _spec(), want="val")


def test_registry_declaration_is_validated():
    with pytest.raises(ValueError, match="forcing_scalar_units"):
        seed_kb.well_access(_spec(forcing_scalar_units=["m"]))
    with pytest.raises(ValueError, match="differ from field names"):
        seed_kb.well_access(_spec(forcing_scalar_names=["z", "water_level"]))
    with pytest.raises(ValueError, match="forcing_substeps"):
        seed_kb.well_access(_spec(forcing_substeps=0))


# --- 4. opt-in --------------------------------------------------------------------------------

def test_datasets_without_the_flag_render_no_forcing_or_day_calendar_code():
    for key, s in reg.BUILTIN.items():
        if s.forcing_scalar_names or s.calendar_step_days:
            continue
        assert seed_kb.forcing_code(s) == "", key
        code = seed_kb.well_access(s)
        assert "input_scalars" not in code and "datetime" not in code, key
    monthly = seed_kb.well_access(_spec(calendar_step_days=0, forcing_scalar_names=[],
                                        forcing_scalar_units=[], scalar_names=["init_year", "init_month"]))
    assert "months since 1970-01" in monthly and "_m % 12 + 1" in monthly
    assert "input_scalars" not in monthly and "datetime" not in monthly


# --- 5. clip labels and observation -----------------------------------------------------------

def test_day_calendar_labels_and_forcing_offset(monkeypatch):
    A = pytest.importorskip("autosim_render.animate")
    specs = {"weekly": _spec(), "weekly_plain": _spec(forcing_scalar_names=[], forcing_scalar_units=[]),
             "monthly": _spec(calendar_step_days=0, forcing_scalar_names=[], forcing_scalar_units=[],
                              scalar_names=["init_year", "init_month"])}
    monkeypatch.setattr(A, "_registry_spec", lambda d: specs.get(d) or reg.BUILTIN.get(d))
    forcing = list(np.linspace(1990.0, 2030.0, 98))
    assert A.calendar_step_labels("weekly", [2003.0, 356.0] + forcing, 3) == [
        "2003-12-22", "2003-12-29", "2004-01-05", "2004-01-12"]
    assert A.calendar_step_labels("weekly_plain", [2004.0, 60.0], 1) == ["2004-02-29", "2004-03-07"]
    assert A.calendar_step_labels("weekly", [2003.0, 400.0] + forcing, 3) is None
    assert A.calendar_step_labels("weekly", [2003.0], 3) is None
    assert A.calendar_step_labels("monthly", [2011.0, 11.0], 3) == [
        "2011-11", "2011-12", "2012-01", "2012-02"]


def test_observation_statistics_stop_before_the_forcing_block(monkeypatch):
    obs = pytest.importorskip("autosim_eval.observation")
    monkeypatch.setitem(reg.BUILTIN, NAME, _spec())
    assert obs._registry_forcing_lead_count(NAME) == 2
    monkeypatch.setitem(reg.BUILTIN, "plain_wave", _spec(problem_id="plain_wave", forcing_scalar_names=[],
                                                        forcing_scalar_units=[]))
    assert obs._registry_forcing_lead_count("plain_wave") is None


# --- 6. the parent/child boundary -------------------------------------------------------------

def test_child_request_holds_the_forcing_and_no_future_field_value(tmp_path):
    """The request file is all a candidate process reads. For a held-out split it must hold the
    forcing block unchanged and no value of the future field frames."""
    pytest.importorskip("the_well")
    runner = pytest.importorskip("autosim_eval.runner")
    child = pytest.importorskip("autosim_eval.simulation_runner")
    root, _ = _stage(tmp_path)
    recs = _run_access(root, _spec(), want="val")["val"]
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    runner._write_request(str(scratch), {"val": recs}, fit_enabled=False)
    z = np.load(scratch / "request.npz", allow_pickle=False)
    future = np.unique(np.concatenate([np.asarray(r["data_out"], dtype=np.float64).ravel() for r in recs]))
    past = np.unique(np.concatenate([np.asarray(r["data_in"], dtype=np.float64).ravel() for r in recs]))
    only_future = np.setdiff1d(future, past)      # windows overlap: a later window's input
    assert only_future.size > 0                   # holds an earlier window's target frames
    for key in z.files:
        assert np.intersect1d(only_future, np.asarray(z[key], dtype=np.float64)).size == 0, key
    got = child._load_request(str(scratch))["val"]
    for r, g in zip(recs, got):
        np.testing.assert_array_equal(g["scalars"], r["scalars"])
        assert g["horizon"] == HORIZON


def test_request_carries_a_long_scalar_vector(tmp_path):
    """Two years of weekly steps with 7 daily values of 7 variables: 2 + 104 * 49 scalars."""
    runner = pytest.importorskip("autosim_eval.runner")
    child = pytest.importorskip("autosim_eval.simulation_runner")
    rng = np.random.default_rng(0)
    n = 2 + 104 * 49
    recs = [dict(data_in=np.zeros((52, NY, NX, 1), np.float32), data_out=np.zeros((52, NY, NX, 1), np.float32),
                 scalars=rng.normal(size=n), dt=7.0) for _ in range(3)]
    runner._write_request(str(tmp_path), {"val": recs}, fit_enabled=False)
    got = child._load_request(str(tmp_path))["val"]
    assert all(g["scalars"].shape == (n,) and g["scalars"].dtype == np.float64 for g in got)
    for r, g in zip(recs, got):
        np.testing.assert_array_equal(g["scalars"], r["scalars"])
