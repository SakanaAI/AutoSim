"""`autosim problem new` (``autosim_eval/scaffold.py``): the steps shared by every problem (data loading,
draft refusals, the plan without writing, data referenced in place, the goal file, the evaluator
environment). The rollout keys, windows and splits are tested in ``test_scaffold_rollout.py``."""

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


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for k in ("AUTOSIM_INTERNAL_EVAL_SEED", "AUTOSIM_INTERNAL_EVAL_SPLITS", "AUTOSIM_APP_DIR", "AUTOSIM_INTERNAL_RP_HORIZON", "AUTOSIM_INTERNAL_STATIC_FIELDS",
              "AUTOSIM_INTERNAL_METRIC_SANDBOX"):
        monkeypatch.delenv(k, raising=False)


def _arrays(n=8, t=24, nx=6, seed=0):
    """A field u decaying at a per-trajectory rate k; dt 0.1."""
    rng = np.random.default_rng(seed)
    k = rng.uniform(0.2, 1.0, size=n)
    decay = np.exp(-k[:, None] * (np.arange(t) * 0.1)[None, :])[:, :, None]
    return {"u": rng.normal(size=(n, nx))[:, None, :] * decay, "k": k}


def _data(tmp_path, name="traj.npz"):
    path = tmp_path / name
    np.savez(path, **_arrays())
    return path


def _draft(tmp_path, **over):
    d = {"schema": "autosim-problem/1", "id": "wave_shared", "fields": {"u": {"unit": "m/s"}},
         "scalars": {"k": {"unit": "1/s"}}, "dt": 0.1, "description": "A decaying field.",
         "windows": {"input": 2, "horizon": 4, "stride": 6},
         "split": {"rule": "trajectory", "seed": 0, "fractions": {"val": 0.25, "test": 0.25}}}
    d.update(over)
    path = tmp_path / "draft.json"
    path.write_text(json.dumps(d))
    return path


def test_check_only_writes_nothing(tmp_path):
    out = tmp_path / "app"
    report = scaffold.run(str(_data(tmp_path)), str(_draft(tmp_path)), str(out), check_only=True)
    assert report["status"] == "planned" and not out.exists()
    assert str(out / "access" / "wave_shared.py") in report["files"]


def test_check_restores_the_evaluator_environment(tmp_path):
    report = scaffold.run(str(_data(tmp_path)), str(_draft(tmp_path)), str(tmp_path / "app"))
    assert report["status"] == "written", report
    leaked = [k for k in ("AUTOSIM_INTERNAL_EVAL_SPLITS", "AUTOSIM_APP_DIR", "AUTOSIM_INTERNAL_EVAL_SEED") if k in os.environ]
    assert leaked == []


def test_the_copied_data_stay_out_of_git_and_the_manifest_stays_in(tmp_path):
    out = tmp_path / "app"
    assert scaffold.run(str(_data(tmp_path)), str(_draft(tmp_path)), str(out))["status"] == "written"
    ignored = [line for line in (out / ".gitignore").read_text().splitlines() if line and not line.startswith("#")]
    assert ignored == ["data/*/trajectories.npz"]
    in_place = tmp_path / "in-place"
    assert scaffold.run(str(_data(tmp_path)), str(_draft(tmp_path)), str(in_place), data_root=True)["status"] == "written"
    assert not (in_place / ".gitignore").exists()


def test_optional_rollout_protocol_key_and_predict_scaffold(tmp_path):
    p = scaffold.plan(str(_data(tmp_path)), json.loads(_draft(tmp_path, protocol="rollout").read_text()),
                      str(tmp_path / "rollout-app"))
    assert p["splits"]["train"] > 0

    rng = np.random.default_rng(1)
    n = 120
    x = rng.uniform(-1, 1, size=(n, 2))
    y = np.stack([2 * x[:, 0] - x[:, 1], x[:, 0] * x[:, 1]], axis=1) + 0.01 * rng.standard_normal((n, 2))
    station = np.arange(n) % 6
    predict_npz = tmp_path / "predict.npz"
    np.savez(predict_npz, aero_inputs=x, sound_db=y, station=station)
    predict_draft = {
        "schema": "autosim-problem/1", "id": "toy_predict", "protocol": "predict",
        "inputs": {"aero_inputs": {"unit": "m"}}, "targets": {"sound_db": {"unit": "dB"}},
        "description": "A toy predict map.",
        "split": {"rule": "group", "key": "station", "seed": 0, "fractions": {"val": 0.2, "test": 0.2}},
        "defaultMetric": "valNormalizedRmse",
    }
    out = tmp_path / "predict-app"
    predict_draft_path = tmp_path / "predict-draft.json"
    predict_draft_path.write_text(json.dumps(predict_draft))
    report = scaffold.run(str(predict_npz), str(predict_draft_path), str(out))
    assert report["status"] == "written", report
    assert report["check"]["controlValRmse"] > 0.2 and report["check"]["ok"] is True
    assert "valNormalizedRmse" in (out / "metrics" / "toy_predict.json").read_text()
    m = json.loads((out / "data" / "toy_predict" / "split_manifest.json").read_text())
    assert m["protocol"] == "predict" and set(m["splits"]) == {"train", "val", "test"}

    # CSV table and unknown protocol refusal
    rows = ["a,b,t"] + [f"{v:.4f},{v*2:.4f},{v*3:.4f}" for v in rng.uniform(size=40)]
    csv_path = tmp_path / "predict.csv"
    csv_path.write_text("\n".join(rows) + "\n")
    csv_draft = {
        "schema": "autosim-problem/1", "id": "toy_csv", "protocol": "predict",
        "inputs": {"features": {"columns": ["a", "b"]}}, "targets": {"output_y": {"columns": ["t"]}},
        "split": {"rule": "random", "seed": 0, "fractions": {"val": 0.2, "test": 0.2}},
    }
    cp = scaffold.plan(str(csv_path), csv_draft, str(tmp_path / "csv-app"))
    assert cp["shapes"] == {"features": [2], "output_y": [1]} and cp["examples"] == 40
    with pytest.raises(ScaffoldError, match="not `predict` or `rollout`"):
        scaffold.plan(str(_data(tmp_path)), json.loads(_draft(tmp_path, protocol="graph").read_text()),
                      str(tmp_path / "bad-proto"))


def test_in_place_data_is_hash_checked(tmp_path):
    data = _data(tmp_path)
    out = tmp_path / "app"
    report = scaffold.run(str(data), str(_draft(tmp_path)), str(out), data_root=True)
    assert report["status"] == "written" and not (out / "data" / "wave_shared" / "trajectories.npz").exists()
    assert str(tmp_path) in (out / "__init__.py").read_text()  # the data directory is the declared data root
    z = dict(np.load(data))
    z["u"] = z["u"] + 1.0
    np.savez(data, **z)
    with pytest.raises(RuntimeError, match="changed since"):
        scaffold.check(str(out))


def test_goal_file_is_written(tmp_path):
    draft = _draft(tmp_path, goal={"question": "q?", "hypothesis": "h.", "criteria": ["c"]})
    out = tmp_path / "app"
    report = scaffold.run(str(_data(tmp_path)), str(draft), str(out))
    assert report["status"] == "written", report
    goal = json.loads((out / "goals" / "wave_shared.json").read_text())
    assert "source" not in goal and goal["schema"] == "autosim-goal/1" and goal["question"] == "q?"


def test_the_default_metric_goes_into_the_metric_display_file(tmp_path):
    out = tmp_path / "app"
    report = scaffold.run(str(_data(tmp_path)), str(_draft(tmp_path, defaultMetric="valRmse")), str(out))
    assert report["status"] == "written", report
    assert json.loads((out / "metrics" / "wave_shared.json").read_text())["defaultMetric"] == "valRmse"
    with pytest.raises(ScaffoldError, match=r"defaultMetric 'valTypo' must be one of \['valRmse', 'objectiveScore'\]"):
        scaffold.plan(str(_data(tmp_path)), json.loads(_draft(tmp_path, defaultMetric="valTypo").read_text()),
                      str(tmp_path / "other"))


def test_a_directory_of_npz_files_is_concatenated(tmp_path):
    d = tmp_path / "parts"
    d.mkdir()
    for i in range(2):
        np.savez(d / f"p{i}.npz", **_arrays(seed=i))
    p = scaffold.plan(str(d), json.loads(_draft(tmp_path).read_text()), str(tmp_path / "app"))
    assert p["trajectories"] == 16


@pytest.mark.parametrize("over, match", [
    ({"evaluator": "x.py"}, "unknown draft keys"),
    ({"inputs": {"u": {}}}, "belong to the `predict` protocol"),
    ({"schema": "autosim-problem/2"}, "schema must be"),
    ({"id": "1bad"}, "identifier"),
    ({"id": "registered_elsewhere"}, "already registered"),
    ({"goal": {"question": "q?"}}, "goal needs"),
    ({"aux": {"k": {}}}, "field, scalar, static field"),
])
def test_refusals(tmp_path, monkeypatch, over, match):
    import dataset_registry as reg  # noqa: PLC0415

    monkeypatch.setitem(reg.BUILTIN, "registered_elsewhere",
                        reg.ProblemSpec(problem_id="registered_elsewhere", well_dataset_name="registered_elsewhere"))
    with pytest.raises(ScaffoldError, match=match):
        scaffold.plan(str(_data(tmp_path)), json.loads(_draft(tmp_path, **over).read_text()), str(tmp_path / "app"))


def test_data_format_and_existing_directory_are_refused(tmp_path):
    (tmp_path / "t.csv").write_text("a,b\n1,2\n")
    with pytest.raises(ScaffoldError, match="a rollout problem needs trajectory arrays"):
        scaffold.plan(str(tmp_path / "t.csv"), json.loads(_draft(tmp_path).read_text()), str(tmp_path / "app"))
    (tmp_path / "t.txt").write_text("hello\n")
    with pytest.raises(ScaffoldError, match="an .npz file, a directory of .npz files, or a .csv table"):
        scaffold.plan(str(tmp_path / "t.txt"), {
            "schema": "autosim-problem/1", "id": "p", "protocol": "predict",
            "inputs": {"x": {}}, "targets": {"y": {}},
        }, str(tmp_path / "app"))
    (tmp_path / "taken").mkdir()
    with pytest.raises(ScaffoldError, match="never overwrites"):
        scaffold.plan(str(_data(tmp_path)), json.loads(_draft(tmp_path).read_text()), str(tmp_path / "taken"))


@pytest.mark.parametrize("name", [
    "u", "y", "T", "h", "_", "0", "12", "_1", "field", "field_0", "Field_1", "fields0", "channel1", "channel_12",
    "ch0", "var2", "variable_3", "feature_4", "col5", "data", "data_1", "value", "signal_2", "f0", "c3", "x1",
    "u_2", "X10",
])
def test_generic_field_names_flags_placeholders(name):
    assert scaffold.generic_field_names([name]) == [name]


@pytest.mark.parametrize("name", [
    "sea_surface_temperature", "velocity", "velocity_x", "u_x", "vx", "prey", "grazer", "co2", "h2o",
    "temperature2m", "density", "fieldwork", "variance", "pressure_1",
])
def test_generic_field_names_keeps_quantity_names(name):
    assert scaffold.generic_field_names([name]) == []


def test_generic_field_names_keeps_the_order_and_only_the_generic_names():
    assert scaffold.generic_field_names(["y", "salinity", "field_0"]) == ["y", "field_0"]


def test_the_report_warns_on_generic_field_names_and_writes_the_same_files(tmp_path):
    out = tmp_path / "app"
    report = scaffold.run(str(_data(tmp_path)), str(_draft(tmp_path)), str(out))
    assert report["status"] == "written", report
    (warning,) = report["warnings"]
    assert warning["message"].startswith("generic field names u (one character")
    assert "agent prompts" in warning["message"]
    assert warning["fix"].startswith("name each field after the quantity it holds (for example sea_surface_temperature)")
    assert warning["fix"].endswith("then rerun autosim problem new")
    # Advisory only: the warning goes into the report, never into the written files.
    for f in (out / "problem.json", out / "data" / "wave_shared" / "split_manifest.json"):
        assert "generic field names" not in f.read_text()
    assert json.loads((out / "problem.json").read_text())["fields"] == {"u": {"unit": "m/s", "description": ""}}
    planned = scaffold.run(str(_data(tmp_path)), str(_draft(tmp_path)), str(tmp_path / "plan"), check_only=True)
    assert planned["warnings"] == report["warnings"]


def test_the_report_has_no_warning_for_quantity_names(tmp_path):
    z = _arrays()
    z["amplitude"] = z.pop("u")
    data = tmp_path / "named.npz"
    np.savez(data, **z)
    report = scaffold.run(str(data), str(_draft(tmp_path, fields={"amplitude": {"unit": "m"}})), str(tmp_path / "app"))
    assert report["status"] == "written", report
    assert report["warnings"] == []
