"""The seed-time degenerate-window filter in WELL_ACCESS_TEMPLATE.

These tests EXECUTE THE RENDERED ACCESS CODE — the same string the seed writes and the eval
subprocess runs — against a stubbed `the_well.data.WellDataset`. They do not re-implement the
filter, because a re-implementation tests the copy rather than the thing that runs.

Lives in py/tests/ rather than py/autosim_eval/tests/ deliberately: py/autosim_eval/ is the frozen
scorer surface and this change does not touch it.
"""
import re
import sys
import types
import pathlib

import numpy as np
import pytest

SEED_KB = pathlib.Path(__file__).resolve().parents[1] / "seed_kb.py"


def render(name="pattern_ds", n_train=4, n_val=2, n_test=2, n_ood=2):
    src = SEED_KB.read_text()
    tpl = re.search(r"WELL_ACCESS_TEMPLATE = '''(.*?)'''", src, re.S).group(1)
    # The locator is whatever `seed_kb.well_locator` would emit for a published dataset; the filter
    # under test is downstream of which entry point selected the directory.
    # `group_aware=False` — the degenerate-window filter under test lives on the standard ungrouped
    # draw, which is what every dataset but plume_ds uses. The grouped draw has its own tests in
    # test_group_aware_split.py.
    return tpl.format(well_locator=f"well_base_path='/unused', well_dataset_name={name!r}",
                      name=name, n_in=6, horizon=64, ood_h=128,
                      n_train=n_train, n_val=n_val, n_test=n_test, n_ood=n_ood,
                      static_field_names=[], group_aware=False,
                      # Opt-in fragments (file split, calendar and forcing scalars) off, as for
                      # every dataset that does not declare them.
                      well_extra="", calendar_code="", forcing_code="", file_split_code="")


class FakeDS:
    """Windows 0..n-1; those whose index is in `dead` are CONSTANT in space and time."""

    def __init__(self, n, dead=(), H=4, W=4, F=2, T=8):
        self.n, self.dead, self.shape = n, set(dead), (T, H, W, F)

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        T, H, W, F = self.shape
        if i in self.dead:
            out = np.zeros((T, H, W, F))          # value_range == 0, temporal_std == 0
        else:
            rng = np.random.default_rng(1000 + i)
            out = rng.normal(size=(T, H, W, F))   # genuinely time-varying
        return {
            "input_fields": np.zeros((6, H, W, F)),
            "output_fields": out,
            "input_time_grid": np.arange(6.0),
            "output_time_grid": np.arange(6.0, 6.0 + T),
        }


def run_access(code, ds, ood_ds=None, splits="train,val,test"):
    """Execute the rendered access code with the_well stubbed out. Returns load_samples()."""
    made = {"calls": []}

    def _WellDataset(**kw):
        made["calls"].append(kw)
        n_out = kw.get("n_steps_output")
        return ood_ds if (ood_ds is not None and n_out == 128) else ds

    mod = types.ModuleType("the_well")
    data = types.ModuleType("the_well.data")
    data.WellDataset = _WellDataset
    mod.data = data
    sys.modules["the_well"], sys.modules["the_well.data"] = mod, data
    try:
        ns = {"__name__": "access"}
        import os as _os
        prev = _os.environ.get("AUTOSIM_INTERNAL_EVAL_SPLITS")
        _os.environ["AUTOSIM_INTERNAL_EVAL_SPLITS"] = splits
        try:
            exec(compile(code, "<access>", "exec"), ns)
            return ns["load_samples"]()
        finally:
            if prev is None:
                _os.environ.pop("AUTOSIM_INTERNAL_EVAL_SPLITS", None)
            else:
                _os.environ["AUTOSIM_INTERNAL_EVAL_SPLITS"] = prev
    finally:
        sys.modules.pop("the_well", None)
        sys.modules.pop("the_well.data", None)


def _all_records(sp):
    return [r for v in sp.values() for r in v]


def test_degenerate_windows_are_excluded_from_every_split(capsys):
    # 40 windows, half of them constant — the UNSAFE state, constructed explicitly.
    ds = FakeDS(40, dead=range(0, 40, 2))
    sp = run_access(render(), ds)
    recs = _all_records(sp)
    assert recs, "expected some windows"
    for r in recs:
        do = np.asarray(r["data_out"])
        tstd = max(float(do[..., c].std(axis=0).mean()) for c in range(do.shape[-1]))
        assert tstd > 0.0, "a constant-truth window reached a split"


def test_exclusion_count_is_reported_with_its_denominator(capsys):
    ds = FakeDS(40, dead=range(0, 40, 2))
    run_access(render(), ds)
    err = capsys.readouterr().err
    # never exclude silently
    assert "degenerate-window filter" in err
    assert "EXCLUDED" in err
    m = re.search(r"EXCLUDED (\d+) constant-truth window\(s\) of (\d+) decoded", err)
    assert m, f"count+denominator not reported: {err!r}"
    excluded, decoded = int(m.group(1)), int(m.group(2))
    assert excluded > 0 and decoded >= excluded


def test_clean_dataset_is_a_no_op_and_reports_nothing(capsys):
    ds = FakeDS(40)  # no dead windows — the five non-pattern sets
    sp = run_access(render(), ds)
    err = capsys.readouterr().err
    assert "degenerate-window filter" not in err, "clean dataset should emit no filter line"
    assert len(_all_records(sp)) == 8  # n_train+n_val+n_test, all satisfied


def test_starvation_after_filtering_warns_loudly(capsys):
    # only 3 live windows for an 8-window draw
    ds = FakeDS(20, dead=[i for i in range(20) if i >= 3])
    run_access(render(), ds)
    err = capsys.readouterr().err
    assert "STARVED after filtering" in err
    assert "DATA property, not a scoring result" in err


def test_filter_does_not_scan_the_whole_split():
    """Rejection sampling, not a full scan: decoding all n would dominate seed time
    (pattern has 111,840 windows @H=64)."""
    class CountingDS(FakeDS):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.reads = 0

        def __getitem__(self, i):
            self.reads += 1
            return super().__getitem__(i)

    ds = CountingDS(5000, dead=range(0, 5000, 10))  # 10% degenerate, like pattern
    run_access(render(), ds)
    assert ds.reads < 100, f"decoded {ds.reads} windows for an 8-window draw — that is a scan"


def test_ood_split_is_filtered_too(capsys):
    ds, ood = FakeDS(40), FakeDS(40, dead=range(0, 40, 2))
    sp = run_access(render(), ds, ood_ds=ood, splits="train,val,test,ood")
    for r in sp["ood"]:
        do = np.asarray(r["data_out"])
        assert max(float(do[..., c].std(axis=0).mean()) for c in range(do.shape[-1])) > 0.0


def test_filter_keys_on_measurement_not_metadata():
    """Two windows with IDENTICAL metadata, one live and one dead, must be treated differently.

    This is the refutation made executable: all four dead pattern windows first probed shared
    constant_scalars [0.014, 0.054], which made a parameter filter look four-for-four correct — but
    63908 and 69233 share [0.018, 0.051] and are respectively the most dynamic window sampled and
    fully degenerate. A metadata filter would be wrong in BOTH directions.
    """
    class SameScalarsDS(FakeDS):
        def __getitem__(self, i):
            s = super().__getitem__(i)
            s["constant_scalars"] = np.array([0.018, 0.051])  # identical for every window
            return s

    ds = SameScalarsDS(40, dead=range(0, 40, 2))
    sp = run_access(render(), ds)
    recs = _all_records(sp)
    assert recs
    for r in recs:
        do = np.asarray(r["data_out"])
        assert max(float(do[..., c].std(axis=0).mean()) for c in range(do.shape[-1])) > 0.0
