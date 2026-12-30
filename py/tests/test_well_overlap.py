"""Exercise the generated loader with the nine-recording geometry of the TRL2D example."""

import sys
import types
from pathlib import Path

import numpy as np
import pytest

PY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PY))

import dataset_registry as reg  # noqa: E402
import seed_kb  # noqa: E402
from autosim_eval.runner import run_eval  # noqa: E402
from autosim_eval.well_overlap import frame_overlap  # noqa: E402


class Well:
    min_dt_stride = max_dt_stride = 1
    dead = set()

    def __init__(self, path, well_split_name, n_steps_input, n_steps_output, **kwargs):
        self.n = n_steps_input
        self.h = n_steps_output
        self.w = 101 - self.n - self.h + 1
        self.file_index_offsets = [-1] + [i * self.w for i in range(1, 10)]
        self.n_windows_per_trajectory = [self.w] * 9
        self.files_paths = [Path(path) / "data" / well_split_name / f"{i}.hdf5" for i in range(9)]

    def __len__(self):
        return self.w * 9

    def __getitem__(self, index):
        file, start = divmod(index, self.w)
        t = start + np.arange(self.n + self.h)
        # Each physical frame has a distinct value, independent of the provenance code.
        x = np.broadcast_to((file * 1000 + t)[:, None, None, None], (len(t), 8, 8, 1))
        return {"input_fields": x[:self.n], "output_fields": x[self.n:] * (index not in self.dead),
                "input_time_grid": t[:self.n], "output_time_grid": t[self.n:]}


@pytest.fixture
def access(tmp_path, monkeypatch):
    data = types.ModuleType("the_well.data")
    data.WellDataset = Well
    monkeypatch.setitem(sys.modules, "the_well.data", data)
    monkeypatch.setenv("AUTOSIM_INTERNAL_EVAL_SPLITS", "test")
    monkeypatch.setenv("AUTOSIM_INTERNAL_EVAL_SEED", "0")
    monkeypatch.delenv("AUTOSIM_INTERNAL_RP_HORIZON", raising=False)

    def render(grouped=False):
        spec = reg.ProblemSpec(
            problem_id="fake", well_dataset_name="fake", data_root=str(tmp_path),
            well_access_by_path=True, group_aware_split=grouped, field_names=["u"],
            n_steps_input=6, rollout_horizon=16, n_train=8, n_val=8, n_test=8,
        )
        ns = {}
        code = seed_kb.well_access(spec)
        exec(code, ns)
        return ns, code

    return render


@pytest.mark.parametrize("grouped,seen,labels,affected,val,unique", [
    (False, 31, 29, 3, 4, 128), (True, 0, 0, 0, 0, 98),
])
def test_seed_zero_test_only_draw(access, grouped, seen, labels, affected, val, unique):
    ns, _ = access(grouped)
    regular = ns["load_samples"]()
    audited = ns["_load_well_draw"]()
    draw = audited.pop("_well_draw")
    assert regular.keys() == audited.keys() == {"test"}
    np.testing.assert_equal(audited, regular)
    assert draw == ns["_load_well_draw"]()["_well_draw"]
    assert frame_overlap(draw) == {
        "policy": "grouped" if grouped else "shared", "status": "available",
        "horizon": 16, "trainHorizon": 16, "testWindows": 8, "testWindowsInTrain": affected,
        "testTargets": 128, "uniqueTestTargets": unique, "testTargetsInTrain": seen,
        "testTargetsInTrainTargets": labels, "testTargetsInVal": 0 if grouped else 34,
        "valTargets": 128, "valTargetsInTrain": val,
    }


def test_degenerate_filter_and_changed_horizon(access, monkeypatch):
    ns, _ = access()
    monkeypatch.setenv("AUTOSIM_INTERNAL_RP_HORIZON", "32")
    monkeypatch.setenv("AUTOSIM_INTERNAL_EVAL_SPLITS", "train,val,test")
    monkeypatch.setattr(Well, "dead", set(np.random.default_rng(0).permutation(9 * 64)[:5]))
    data = ns["_load_well_draw"]()
    report = frame_overlap(data["_well_draw"], fit_horizon=4)
    train = {v for w in data["train"] for k in ("data_in", "data_out")
             for v in w[k][:6 if k == "data_in" else 4, 0, 0, 0]}
    assert report["horizon"] == 32 and report["trainHorizon"] == 4
    assert report["testTargetsInTrain"] == sum(
        v in train for w in data["test"] for v in w["data_out"][:, 0, 0, 0])


def test_adjacent_targets_and_other_trajectories_do_not_overlap():
    draw = dict(policy="shared", horizon=4, nInput=2, train=[(0, 0, 0)], val=[],
                test=[(0, 0, 4), (0, 1, 0), (0, 0, 3)])
    assert frame_overlap(draw)["testTargetsInTrain"] == 1
    assert frame_overlap(draw, fit_horizon=3)["testTargetsInTrain"] == 0


def test_dedicated_dirs_and_unsupported_stride(tmp_path, access, monkeypatch):
    for split in ("train", "valid", "test"):
        directory = tmp_path / "fake" / "data" / split
        directory.mkdir(parents=True)
        (directory / "0.hdf5").touch()
    monkeypatch.setenv("AUTOSIM_INTERNAL_EVAL_SPLITS", "test,train")
    ns, _ = access()
    report = frame_overlap(ns["_load_well_draw"]()["_well_draw"])
    assert report["policy"] == "dedicated" and report["testTargetsInTrain"] == 0
    assert report["valTargets"] is None
    monkeypatch.setenv("AUTOSIM_INTERNAL_EVAL_SPLITS", "test")
    assert frame_overlap(ns["_load_well_draw"]()["_well_draw"]) == report
    monkeypatch.setattr(Well, "max_dt_stride", 3)
    assert frame_overlap(ns["_load_well_draw"]()["_well_draw"]) == {
        "policy": "dedicated", "horizon": 16, "status": "unavailable",
    }


def test_dedicated_train_shares_only_validation_and_test(tmp_path, access):
    directory = tmp_path / "fake" / "data" / "train"
    directory.mkdir(parents=True)
    (directory / "0.hdf5").touch()
    for grouped in (False, True):
        ns, _ = access(grouped)
        report = frame_overlap(ns["_load_well_draw"]()["_well_draw"])
        assert report["testTargetsInTrain"] == report["valTargetsInTrain"] == 0
        assert report["valTargets"] == 128
        assert (report["testTargetsInVal"] == 0) == grouped


def test_held_out_response_and_cache(access, tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOSIM_INTERNAL_EVAL_SPLIT_CACHE", str(tmp_path / "cache"))
    ns, code = access()
    req = dict(accessCode=code, datasetId="fake", fieldNames=["u"], feedback=False,
               splits=["test", "train"], runCode="def rollout(w, s, dt, n_steps): return w[[-1]].repeat(n_steps, axis=0)",
               comparisonCode=(PY / "autosim_eval/seed/rollout_rmse.py").read_text())
    draw = ns["_load_well_draw"]()["_well_draw"]
    assert run_eval(dict(req, fitHorizon=16))["testFrameOverlap"] == frame_overlap(draw)
    # Same draw, shorter supervision. A second decode would invalidate the cache test.
    with monkeypatch.context() as patch:
        patch.setattr(Well, "__getitem__", lambda *_: pytest.fail("unexpected decode"))
        assert run_eval(dict(req, fitHorizon=4))["testFrameOverlap"] == frame_overlap(draw, 4)
        assert "testFrameOverlap" not in run_eval(dict(req, feedback=True))
    selection = run_eval(dict(req, splits=["train", "val"]))
    assert selection["ran"] and "testFrameOverlap" not in selection
