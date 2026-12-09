"""The rollout form of `autosim problem new`, the metric draft and evaluator-only `aux` arrays."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

PY = Path(__file__).resolve().parents[2]  # py/
sys.path.insert(0, str(PY))

from autosim_eval import scaffold  # noqa: E402
from autosim_eval.scaffold import ScaffoldError  # noqa: E402

KEYS = ("AUTOSIM_INTERNAL_EVAL_SEED", "AUTOSIM_INTERNAL_EVAL_SPLITS", "AUTOSIM_APP_DIR", "AUTOSIM_INTERNAL_RP_HORIZON", "AUTOSIM_INTERNAL_STATIC_FIELDS",
        "AUTOSIM_INTERNAL_METRIC_SANDBOX")

DECAY = '''import numpy as np


def rollout(initial_window, scalars, dt, n_steps, static_fields=None):
    x = np.asarray(initial_window)[-1].astype(np.float64)
    out = []
    for _ in range(n_steps):
        x = x * np.exp(-scalars[0] * dt)
        out.append(x.copy())
    return np.stack(out)
'''


@pytest.fixture(autouse=True)
def _clean_env():
    saved = {k: os.environ.get(k) for k in KEYS}
    for k in KEYS:
        os.environ.pop(k, None)
    yield
    for k, v in saved.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


def _trajectories(tmp_path, n=12, t=40, nx=8, name="traj.npz"):
    """u, v decaying at a per-trajectory rate k: u(t) = u0 exp(-k t dt); dt 0.1."""
    rng = np.random.default_rng(0)
    k = rng.uniform(0.2, 1.0, size=n)
    u0, v0 = rng.normal(size=(n, nx)), rng.normal(size=(n, nx))
    time = np.arange(t) * 0.1
    decay = np.exp(-k[:, None] * time[None, :])[:, :, None]
    u, v = u0[:, None, :] * decay, v0[:, None, :] * decay
    site = np.arange(n) % 4
    depth = rng.uniform(1, 2, size=(n, nx))
    weight = rng.uniform(size=n)
    path = tmp_path / name
    np.savez(path, u=u, v=v, k=k, site=site, depth=depth, weight=weight)
    return path


def _draft(tmp_path, **over):
    d = {"schema": "autosim-problem/1", "id": "wave_decay",
         "fields": {"u": {"unit": "m/s"}, "v": {"unit": "m/s"}}, "scalars": {"k": {"unit": "1/s"}},
         "dt": 0.1, "description": "Decaying fields.",
         "windows": {"input": 2, "horizon": 6, "stride": 8},
         "split": {"rule": "trajectory", "seed": 0, "fractions": {"val": 0.25, "test": 0.25}}}
    d.update(over)
    path = tmp_path / "draft.json"
    path.write_text(json.dumps(d))
    return path


def _load(out, **env):
    import dataset_registry as reg
    import seed_kb

    registry: dict = {}
    app = reg.load_application(str(out), registry)
    spec = registry[app.datasets[0]]
    os.environ["AUTOSIM_APP_DIR"] = str(out)
    os.environ.update(env)
    ns: dict = {}
    exec(seed_kb.rollout_access(spec), ns)
    return spec, ns["load_samples"]()


def test_trajectory_split_writes_a_loadable_rollout_problem(tmp_path):
    out = tmp_path / "app"
    report = scaffold.run(str(_trajectories(tmp_path)), str(_draft(tmp_path)), str(out))
    assert report["status"] == "written", report
    assert report["splits"] == {"train": 30, "val": 15, "test": 15}  # 6, 3, 3 trajectories of 5 windows
    assert report["leakage"]["sharedFrames"] == {"train-val": 0, "train-test": 0, "val-test": 0}
    assert any("site" in w for w in report["leakage"]["warnings"])
    assert report["check"]["control"]["name"] == "persistence" and report["check"]["controlValRmse"] > 0
    spec, data = _load(out)
    assert spec.field_names == ["u", "v"] and spec.n_steps_input == 2 and spec.max_horizon == 6
    s = data["val"][0]
    assert s["data_in"].shape == (2, 8, 2) and s["data_out"].shape == (6, 8, 2) and s["scalars"].shape == (1,)
    m = json.loads((out / "data" / "wave_decay" / "split_manifest.json").read_text())
    labels = m["trajectoryLabels"]
    for split, wins in m["windows"].items():
        assert {labels[i] for i, _ in wins} == {split}
    display = json.loads((out / "metrics" / "wave_decay.json").read_text())
    assert display["penalties"] == {"dynamics": True, "variance": True}


def test_a_correct_program_scores_zero_through_the_evaluator(tmp_path):
    import seed_kb

    from autosim_eval import runner

    out = tmp_path / "app"
    scaffold.run(str(_trajectories(tmp_path)), str(_draft(tmp_path)), str(out))
    spec, _ = _load(out)
    req = {"accessCode": seed_kb.rollout_access(spec), "runCode": DECAY, "language": "python",
           "comparisonCode": (Path(seed_kb.SEED) / "rollout_rmse.py").read_text(),
           "fieldNames": ["u", "v"], "splits": ["val", "train"], "fit": False, "seed": 0}
    resp = runner.run_eval(req)
    assert resp["valRmse"] is not None and resp["valRmse"] < 1e-5, resp.get("message")


def test_block_split_of_one_record(tmp_path):
    data = _trajectories(tmp_path, n=1, t=200)
    split = {"rule": "block", "fractions": {"val": 0.2, "test": 0.2}, "gap": 4}
    p = scaffold.plan(str(data), json.loads(_draft(tmp_path, split=split).read_text()), str(tmp_path / "app"))
    w = p["_windows"]
    end = {k: max(s for _, s in v) + 8 for k, v in w.items()}
    start = {k: min(s for _, s in v) for k, v in w.items()}
    assert end["train"] <= start["val"] - 4 and end["val"] <= start["test"] - 4
    assert p["leakage"]["sharedFrames"]["train-val"] == 0 and not p["leakage"]["warnings"]
    p = scaffold.plan(str(data), json.loads(_draft(tmp_path, split=dict(split, gap=0)).read_text()),
                      str(tmp_path / "app"))
    assert any("without a gap" in x for x in p["leakage"]["warnings"])


def test_column_split_with_ood_first_windows_static_fields_and_aux(tmp_path):
    data = _trajectories(tmp_path)
    z = dict(np.load(data))
    z["part"] = np.array(["train"] * 6 + ["val"] * 3 + ["test"] * 2 + ["ood"])
    np.savez(data, **z)
    draft = _draft(tmp_path, split={"rule": "column", "key": "part"}, staticFields={"depth": {"unit": "m"}},
                   windows={"input": 1, "horizon": 10, "perTrajectory": "first", "oodHorizon": 30},
                   aux={"weight": {"description": "per-trajectory weight"}})
    out = tmp_path / "app"
    report = scaffold.run(str(data), str(draft), str(out))
    assert report["status"] == "written", report
    assert report["splits"] == {"train": 6, "val": 3, "test": 2, "ood": 1}
    spec, d = _load(out)
    assert d["ood"][0]["data_out"].shape[0] == 30 and d["val"][0]["data_out"].shape[0] == 10
    assert "static_fields" not in d["val"][0] and "weight" in d["val"][0]["aux"]
    _, d = _load(out, AUTOSIM_INTERNAL_STATIC_FIELDS="on", AUTOSIM_INTERNAL_RP_HORIZON="4")
    assert d["val"][0]["static_fields"].shape == (8, 1) and d["val"][0]["data_out"].shape[0] == 4
    with pytest.raises(ValueError, match="exceeds"):
        _load(out, AUTOSIM_INTERNAL_RP_HORIZON="11")


@pytest.mark.parametrize("over, match", [
    ({"split": {"rule": "random"}}, "overlapping windows"),
    ({"windows": {"input": 2, "horizon": 60}}, "window"),
    ({"fields": {"u": {}, "w": {}}}, "not in the data"),
    ({"dt": -1}, "dt must be"),
])
def test_rollout_refusals(tmp_path, over, match):
    with pytest.raises(ScaffoldError, match=match):
        scaffold.plan(str(_trajectories(tmp_path)), json.loads(_draft(tmp_path, **over).read_text()),
                      str(tmp_path / "app"))


# ── metric draft ─────────────────────────────────────────────────────────────────────────────────

WEIGHTED_METRICS = '''import numpy as np


def weighted_error(pred, truth, sample, profile):
    w = float(sample["aux"]["weight"])
    return float(w * np.mean(np.abs(np.asarray(pred) - np.asarray(truth))))
'''

HELPER = "SCALE = 2.0\n"

METRICS_WITH_HELPER = '''import importlib.util
import os

import numpy as np


def _lib():
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lib", "scale_lib.py")
    spec = importlib.util.spec_from_file_location("scale_lib", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def scaled_error(pred, truth, sample, profile):
    return float(_lib().SCALE * np.mean(np.abs(np.asarray(pred) - np.asarray(truth))))
'''


def _metric_draft(tmp_path, metrics):
    return _draft(tmp_path, metrics=metrics, aux={"weight": {"description": "per-trajectory weight"}})


def test_metric_draft_is_copied_and_checked(tmp_path):
    (tmp_path / "m.py").write_text(WEIGHTED_METRICS)
    metrics = {"file": "m.py", "functions": [{"name": "valWeightedError", "function": "weighted_error", "unit": "1"}]}
    out = tmp_path / "app"
    report = scaffold.run(str(_trajectories(tmp_path)), str(_metric_draft(tmp_path, metrics)), str(out))
    assert report["status"] == "written", report
    check = report["check"]["metricsCheck"]["valWeightedError"]
    assert check["ok"] is True and check["readings"]["identity"] == pytest.approx(0.0)
    assert (out / "metrics" / "wave_decay.py").read_text() == WEIGHTED_METRICS
    display = json.loads((out / "metrics" / "wave_decay.json").read_text())
    assert [m["name"] for m in display["metrics"]] == ["valRmse", "valWeightedError"]


def test_metric_helpers_are_copied_to_lib(tmp_path):
    (tmp_path / "m.py").write_text(METRICS_WITH_HELPER)
    (tmp_path / "scale_lib.py").write_text(HELPER)
    metrics = {"file": "m.py", "helpers": ["scale_lib.py"],
               "functions": [{"name": "valScaledError", "function": "scaled_error"}]}
    out = tmp_path / "app"
    report = scaffold.run(str(_trajectories(tmp_path)), str(_metric_draft(tmp_path, metrics)), str(out))
    assert report["status"] == "written", report
    assert (out / "lib" / "scale_lib.py").read_text() == HELPER
    assert report["check"]["metricsCheck"]["valScaledError"]["ok"] is True


@pytest.mark.parametrize("metrics, match", [
    ({"file": "m.py", "functions": [{"name": "valX", "function": "absent"}]}, "not a top-level function"),
    ({"file": "m.py", "functions": [{"name": "error", "function": "weighted_error"}]}, "must start with `val`"),
    ({"file": "m.py", "functions": [{"name": "valRmse", "function": "weighted_error"}]}, "builtin"),
    ({"file": "missing.py", "functions": [{"name": "valX", "function": "f"}]}, "must be a .py file"),
    ({"file": "m.py", "code": "x", "functions": []}, "takes only"),
])
def test_metric_draft_refusals(tmp_path, metrics, match):
    (tmp_path / "m.py").write_text(WEIGHTED_METRICS)
    with pytest.raises(ScaffoldError, match=match):
        scaffold.plan(str(_trajectories(tmp_path)), json.loads(_metric_draft(tmp_path, metrics).read_text()),
                      str(tmp_path / "app"), base_dir=str(tmp_path))


ROLLOUT_METRICS = '''import numpy as np


def final_error(pred, truth, sample, profile):
    return float(np.sqrt(np.mean((np.asarray(pred)[-1] - np.asarray(truth)[-1]) ** 2)))
'''


def test_rollout_metric_draft_is_checked(tmp_path):
    (tmp_path / "rm.py").write_text(ROLLOUT_METRICS)
    draft = _draft(tmp_path, metrics={"file": "rm.py", "functions": [
        {"name": "valFinalError", "function": "final_error", "description": "RMSE of the last frame"}]},
        penalties={"dynamics": False})
    out = tmp_path / "app"
    report = scaffold.run(str(_trajectories(tmp_path)), str(draft), str(out))
    assert report["status"] == "written", report
    assert report["check"]["metricsCheck"]["valFinalError"]["ok"] is True
    display = json.loads((out / "metrics" / "wave_decay.json").read_text())
    assert display["penalties"] == {"dynamics": False, "variance": True}


def test_cross_split_duplicate_windows_blocked_by_default_and_allowed_when_opted_in(tmp_path):
    """Identical windows across ANY split pair (including train-val) fail unless allowDuplicates is true."""
    rng = np.random.default_rng(7)
    base_u = rng.normal(size=(40, 8))
    base_v = rng.normal(size=(40, 8))
    # All 12 trajectories share the same identical values -> duplicates across train-val and train-test
    u = np.repeat(base_u[None, :, :], 12, axis=0)
    v = np.repeat(base_v[None, :, :], 12, axis=0)
    k = np.full(12, 0.5)
    data_path = tmp_path / "dups.npz"
    np.savez(data_path, u=u, v=v, k=k)

    # Validation-only split (no test split): train-val duplicates must still be blocked by default!
    val_only = _draft(tmp_path, split={"rule": "trajectory", "seed": 0, "fractions": {"val": 0.25, "test": 0.0}})
    with pytest.raises(ScaffoldError, match=r"identical windows across splits.*train-val"):
        scaffold.plan(str(data_path), json.loads(val_only.read_text()), str(tmp_path / "app-refused"))

    # Explicit opt-in succeeds
    allowed = _draft(tmp_path, allowDuplicates=True,
                     split={"rule": "trajectory", "seed": 0, "fractions": {"val": 0.25, "test": 0.0}})
    plan = scaffold.plan(str(data_path), json.loads(allowed.read_text()), str(tmp_path / "app-allowed"))
    assert plan["leakage"]["duplicates"]["train-val"] > 0


@pytest.mark.parametrize("split", [
    {"rule": "trajectory", "seed": 0, "fractions": {"val": 0.25, "test": 0.0}},
    {"rule": "group", "seed": 0, "key": "site", "fractions": {"val": 0.25, "test": 0.0}},
    {"rule": "block", "fractions": {"val": 0.25, "test": 0.0}, "gap": 2},
])
def test_validation_only_import_works_end_to_end(tmp_path, split):
    """fractions.test = 0 omits the test split cleanly without KeyError, and runner reports no test split."""
    import seed_kb
    from autosim_eval import runner

    data = _trajectories(tmp_path, n=12, t=80)
    out = tmp_path / f"app-{split['rule']}"
    report = scaffold.run(str(data), str(_draft(tmp_path, split=split)), str(out))
    assert report["status"] == "written", report
    assert "test" not in report["splits"]
    assert "train-val" in report["leakage"]["sharedFrames"]
    assert "train-test" not in report["leakage"]["sharedFrames"]
    spec, loaded = _load(out)
    assert spec.n_test == 0 and "test" not in loaded

    # Runner requesting test (with or without train) returns an explicit no-test-split message
    req = {"accessCode": seed_kb.rollout_access(spec), "runCode": DECAY, "language": "python",
           "comparisonCode": (Path(seed_kb.SEED) / "rollout_rmse.py").read_text(),
           "fieldNames": ["u", "v"], "splits": ["test", "train"], "fit": True, "seed": 0}
    resp = runner.run_eval(req)
    assert resp["testRmse"] is None
    assert "no test split" in (resp.get("message") or "").lower()


def test_column_split_without_test_labels_omits_test_and_empty_labeled_test_fails(tmp_path):
    data = _trajectories(tmp_path, n=10, t=40)
    z = dict(np.load(data))
    z["part"] = np.array(["train"] * 7 + ["val"] * 3)
    np.savez(data, **z)
    out = tmp_path / "app-col-valonly"
    report = scaffold.run(str(data), str(_draft(tmp_path, split={"rule": "column", "key": "part"})), str(out))
    assert report["status"] == "written" and "test" not in report["splits"]

    # Expected-but-empty ood split: trajectory labeled 'ood' is too short for oodHorizon -> clear error
    z["part"] = np.array(["train"] * 6 + ["val"] * 3 + ["ood"])
    np.savez(data, **z)
    with pytest.raises(ScaffoldError, match="split 'ood' has 0"):
        scaffold.plan(str(data), json.loads(_draft(
            tmp_path, split={"rule": "column", "key": "part"},
            windows={"input": 2, "horizon": 6, "oodHorizon": 50, "perTrajectory": "first"},
        ).read_text()), str(tmp_path / "app-col-empty-ood"))

    # fractions.test > 0 producing < 2 windows raises a clear error (trajectory and block rules)
    few = _trajectories(tmp_path, n=5, t=12, name="few.npz")
    with pytest.raises(ScaffoldError, match="split 'test' has"):
        scaffold.plan(str(few), json.loads(_draft(
            tmp_path,
            windows={"input": 2, "horizon": 6, "perTrajectory": "first"},
            split={"rule": "trajectory", "seed": 0, "fractions": {"val": 0.4, "test": 0.2}},
        ).read_text()), str(tmp_path / "app-few"))

    short_block = _trajectories(tmp_path, n=1, t=40, name="short_block.npz")
    with pytest.raises(ScaffoldError, match="split 'test' has"):
        scaffold.plan(str(short_block), json.loads(_draft(
            tmp_path,
            windows={"input": 2, "horizon": 6, "stride": 4},
            split={"rule": "block", "fractions": {"val": 0.35, "test": 0.1}, "gap": 4},
        ).read_text()), str(tmp_path / "app-short-block"))


def test_0d_time_series_description_avoids_empty_grid(tmp_path):
    rng = np.random.default_rng(1)
    x = rng.normal(size=(12, 40))
    path = tmp_path / "ts0d.npz"
    np.savez(path, x=x)
    draft = {"schema": "autosim-problem/1", "id": "wave_0d",
             "fields": {"x": {"unit": "1"}}, "dt": 1.0, "description": "Scalar series.",
             "windows": {"input": 2, "horizon": 6, "stride": 8},
             "split": {"rule": "trajectory", "seed": 0, "fractions": {"val": 0.25, "test": 0.25}}}
    draft_path = tmp_path / "draft0d.json"
    draft_path.write_text(json.dumps(draft))
    out = tmp_path / "app0d"
    report = scaffold.run(str(path), str(draft_path), str(out))
    assert report["status"] == "written", report
    desc = (out / "descriptions" / "wave_0d.md").read_text()
    assert "on a grid []" not in desc
    assert "time series (no spatial grid)" in desc
