"""The opt-in recording-aware split, pinned on BOTH polarities.

The standard draw shuffles every window of every trajectory into one pool. A trajectory yields many
OVERLAPPING windows (~129 for a 150-frame recording at H=16), and those are not independent samples
of each other, so the same trajectory reaches train, val AND test. For solver-generated datasets
that has been tolerated; for a dataset whose trajectories are independent physical captures it is
disqualifying, and plume_ds's evaluation contract forbids it outright.

The fix is therefore OPT-IN, and the more important of the two tests here is the one asserting that
turning it OFF changes nothing. An unconditional change would move the windows drawn for every
dataset already recorded, silently breaking comparability with the entire existing corpus — the same
class of era boundary as the decode-precision switch, which was priced deliberately rather than
slipped in. So:

* flag OFF -> the drawn windows are EXACTLY those the pre-existing algorithm drew, in order;
* flag ON  -> no recording contributes to two splits.

The draws are exercised by executing the GENERATED access code against a fake `the_well`, because
the access code is what actually runs — asserting on the template's text would prove
only that a string is unchanged, not that the draw is.
"""
import pathlib
import sys
import types

import numpy as np
import pytest

HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import dataset_registry as reg  # noqa: E402
import seed_kb  # noqa: E402

N_REC = 6            # recordings (one trajectory each, as plume_ds stages them)
W_PER_REC = 10       # windows per recording
N_TOTAL = N_REC * W_PER_REC


class _FakeWell:
    """Enough of `WellDataset` for the access code's draw.

    Window `i` carries its own index in `input_fields[0,0,0,0]`, so the exact set AND ORDER of
    windows a draw selected can be recovered from the returned records.
    """

    def __init__(self, **kw):
        self.n_steps_output = int(kw.get("n_steps_output", 4))
        # Mirrors the library's real tables, including the `[0] = -1` quirk the grouping helper
        # has to compensate for.
        self.file_index_offsets = np.array(
            [-1] + [W_PER_REC * (r + 1) for r in range(N_REC)])
        self.n_windows_per_trajectory = [W_PER_REC] * N_REC
        self.n_trajectories_per_file = [1] * N_REC
        self.n_files = N_REC

    def __len__(self):
        return N_TOTAL

    def __getitem__(self, i):
        n_out = self.n_steps_output
        di = np.zeros((2, 1, 1, 1), dtype=np.float32)
        di[0, 0, 0, 0] = float(i)                      # the recoverable marker
        # output must actually vary in time or the degenerate-window filter drops every window
        do = np.arange(n_out, dtype=np.float32).reshape(n_out, 1, 1, 1) + float(i)
        return {
            "input_fields": di,
            "output_fields": do,
            "input_time_grid": np.array([0.0, 1.0]),
            "output_time_grid": np.arange(2.0, 2.0 + n_out),
        }


def _spec(group_aware: bool):
    return reg.ProblemSpec(
        problem_id="fake", well_dataset_name="fake", well_access_by_path=True,
        group_aware_split=group_aware, field_names=["u"],
        n_steps_input=2, rollout_horizon=4,
        n_train=2, n_val=2, n_test=2, n_ood=0,
    )


def _run_access(group_aware: bool, want="train,val,test"):
    """Execute the generated access code against the fake loader; return {split: [window ids]}."""
    fake_pkg = types.ModuleType("the_well")
    fake_data = types.ModuleType("the_well.data")
    fake_data.WellDataset = _FakeWell
    fake_pkg.data = fake_data
    ns: dict = {}
    saved = {k: sys.modules.get(k) for k in ("the_well", "the_well.data")}
    sys.modules["the_well"], sys.modules["the_well.data"] = fake_pkg, fake_data
    import os
    prev = os.environ.get("AUTOSIM_INTERNAL_EVAL_SPLITS")
    os.environ["AUTOSIM_INTERNAL_EVAL_SPLITS"] = want
    try:
        exec(compile(seed_kb.well_access(_spec(group_aware)), "<access>", "exec"), ns)
        splits = ns["load_samples"]()
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
        if prev is None:
            os.environ.pop("AUTOSIM_INTERNAL_EVAL_SPLITS", None)
        else:
            os.environ["AUTOSIM_INTERNAL_EVAL_SPLITS"] = prev
    return {k: [int(round(float(r["data_in"][0, 0, 0, 0]))) for r in v] for k, v in splits.items()}


def test_flag_off_draws_exactly_what_the_previous_algorithm_drew():
    """THE REGRESSION GUARD. The old draw was `rng.permutation(n)` walked in order until `need`
    non-degenerate windows were found, then sliced train/val/test. Nothing is degenerate in this
    fixture, so it reduces to the first `need` entries of the permutation — reproduced here from
    the same seed, independently of the code under test."""
    got = _run_access(group_aware=False)
    expected = np.random.default_rng(0).permutation(N_TOTAL)[:6]
    assert got["train"] == [int(x) for x in expected[0:2]]
    assert got["val"] == [int(x) for x in expected[2:4]]
    assert got["test"] == [int(x) for x in expected[4:6]]


def test_flag_off_still_mixes_recordings_across_splits():
    """Pins the LATENT LEAKAGE that motivates the flag, so this test starts failing the day the
    ungrouped draw is deliberately changed — rather than the change passing unnoticed. If this ever
    fails, the default draw moved and every recorded dataset's comparability moved with it."""
    got = _run_access(group_aware=False)
    rec = {k: {w // W_PER_REC for w in v} for k, v in got.items()}
    assert rec["train"] & (rec["val"] | rec["test"]), (
        "the ungrouped draw no longer shares recordings across splits — the default changed"
    )


def test_flag_on_never_shares_a_recording_between_splits():
    got = _run_access(group_aware=True)
    rec = {k: {w // W_PER_REC for w in v} for k, v in got.items()}
    assert rec["train"] and rec["val"] and rec["test"], f"an empty split: {got}"
    assert not (rec["train"] & rec["val"])
    assert not (rec["train"] & rec["test"])
    assert not (rec["val"] & rec["test"])


def test_flag_on_still_fills_every_split():
    got = _run_access(group_aware=True)
    assert [len(got[k]) for k in ("train", "val", "test")] == [2, 2, 2]


def test_flag_on_is_deterministic_under_the_seed():
    assert _run_access(group_aware=True) == _run_access(group_aware=True)


def test_too_few_recordings_is_loud_not_a_silent_overlap():
    """A grouped draw over fewer than three recordings cannot be disjoint. It must raise rather than
    quietly degrade to the ungrouped draw — a split that silently shares recordings while the
    registry claims otherwise is worse than no feature at all."""
    global N_REC, W_PER_REC, N_TOTAL
    N_REC, W_PER_REC, N_TOTAL = 2, 10, 20
    try:
        with pytest.raises(ValueError, match="recording"):
            _run_access(group_aware=True)
    finally:
        N_REC, W_PER_REC, N_TOTAL = 6, 10, 60


