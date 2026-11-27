"""Goal metrics of a run with a scientific goal (`autosim_eval/goal_metrics.py`).

Every test writes a problem directory under `tmp_path` the way the setup step does:
`<root>/<dataset>/goal.json`, `metrics/goal.json` (schema autosim-metrics/1) and `metrics/goal.py`.
The dataset is the hermetic synthetic rotation problem (two channels rotating by a fixed angle per
step), so the checks and the end-to-end evaluation need no downloaded data.
"""
import io
import json
import os
import pathlib
import sys
import textwrap

import numpy as np
import pytest

PY = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PY))

from autosim_eval import cli, goal_metrics  # noqa: E402
from autosim_eval.runner import run_eval  # noqa: E402

ACCESS = (PY / "autosim_eval" / "seed" / "synthetic_rotation_access.py").read_text()
COMPARE = (PY / "autosim_eval" / "seed" / "rollout_rmse.py").read_text()

# Two metrics a setup agent could write for "is the dynamics a rigid rotation of the state vector?":
# the error of the rotation angle per step, and the relative error of the state norm over the rollout.
MODULE = textwrap.dedent('''
    import numpy as np

    def _angles(x):
        return np.arctan2(x[..., 1], x[..., 0])

    def rotation_angle_error(pred, truth, sample, profile):
        def step_angle(traj):
            d = np.angle(np.exp(1j * (_angles(traj[1:]) - _angles(traj[:-1]))))
            return float(np.median(d))
        if pred.shape[0] < 2:
            return None
        return abs(step_angle(pred) - step_angle(truth))

    def norm_drift_error(pred, truth, sample, profile):
        n_pred = np.linalg.norm(pred, axis=-1).mean(axis=tuple(range(1, pred.ndim - 1)))
        n_true = np.linalg.norm(truth, axis=-1).mean(axis=tuple(range(1, truth.ndim - 1)))
        return float(np.abs(n_pred - n_true).max() / (np.abs(n_true).max() + 1e-12))

    def constant_metric(pred, truth, sample, profile):
        return 1.0

    def raising_metric(pred, truth, sample, profile):
        raise RuntimeError("boom")
''')

GOAL = {
    "schema": "autosim-goal/1",
    "datasetId": "rotation",
    "question": "Is the evolution a rigid rotation of the two-channel state at a constant rate?",
    "hypothesis": "Each cell's state vector rotates by a fixed angle per step and keeps its norm.",
    "criteria": ["the rotation angle per step matches the data", "the state norm is conserved"],
    "metrics": ["valGoalRotationAngleError", "valGoalNormDriftError"],
}


def entry(name, function, direction="lower"):
    return {"name": name, "title": name, "description": f"{name} of the rollout", "unit": "rad",
            "direction": direction, "function": function}


def write_problem(root, dataset="rotation", metrics=None, module=MODULE):
    d = pathlib.Path(root) / dataset
    (d / "metrics").mkdir(parents=True, exist_ok=True)
    (d / "goal.json").write_text(json.dumps(GOAL))
    metrics = metrics if metrics is not None else [
        {"name": "valRmse", "builtin": True},
        entry("valGoalRotationAngleError", "rotation_angle_error"),
        entry("valGoalNormDriftError", "norm_drift_error"),
    ]
    (d / "metrics" / "goal.json").write_text(json.dumps({"schema": "autosim-metrics/1", "metrics": metrics}))
    (d / "metrics" / "goal.py").write_text(module)
    return d


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.setenv("AUTOSIM_AGENT_SANDBOX", "none")
    monkeypatch.delenv(goal_metrics.PROBLEM_ROOT_ENV, raising=False)
    saved = os.environ.get("AUTOSIM_INTERNAL_RP_HORIZON")
    yield
    if saved is None:
        os.environ.pop("AUTOSIM_INTERNAL_RP_HORIZON", None)
    else:
        os.environ["AUTOSIM_INTERNAL_RP_HORIZON"] = saved


def rotation_cases(n=3):
    return goal_metrics.train_cases(ACCESS, n)


ROTATE = '''
def rollout(w, s, dt, n):
    import numpy as np
    th = 0.3 * dt
    c, si = np.cos(th), np.sin(th)
    st = np.asarray(w)[-1].copy()
    out = []
    for _ in range(n):
        re, im = st[..., 0], st[..., 1]
        st = np.stack([c * re + si * im, -si * re + c * im], axis=-1)
        out.append(st.copy())
    return np.stack(out, axis=0)
'''
PERSIST = '''
def rollout(w, s, dt, n):
    import numpy as np
    return np.repeat(np.asarray(w)[-1:], n, axis=0)
'''


def test_no_problem_root_means_no_goal_metrics(tmp_path):
    write_problem(tmp_path)
    assert goal_metrics.problem_root() is None
    assert goal_metrics.problem_dir("rotation") is None
    assert goal_metrics.reading("rotation", [], []) is None
    resp = {"valRmse": 1.0, "valForecastSkill": None, "message": "m"}
    goal_metrics.apply_to_response(resp, None)
    assert resp == {"valRmse": 1.0, "valForecastSkill": None, "message": "m"}


def test_problem_dir_needs_both_metric_files(tmp_path, monkeypatch):
    monkeypatch.setenv(goal_metrics.PROBLEM_ROOT_ENV, str(tmp_path))
    d = write_problem(tmp_path)
    assert goal_metrics.problem_dir("rotation") == str(d)
    assert goal_metrics.problem_dir("other") is None
    (d / "metrics" / "goal.py").unlink()
    assert goal_metrics.problem_dir("rotation") is None


def test_train_cases_load_only_the_training_split():
    cases = rotation_cases(2)
    assert len(cases) == 2
    assert set(cases[0]) >= {"data_in", "data_out", "scalars", "dt"}
    # Assert on a local value: an assert that mentions os.environ prints the whole environment
    # in its failure report (py/conftest.py hides the values as a second guard).
    splits_env = os.environ.get("AUTOSIM_INTERNAL_EVAL_SPLITS")
    assert splits_env is None


def test_check_passes_metrics_that_separate_truth_from_static_fields(tmp_path):
    d = write_problem(tmp_path)
    report = goal_metrics.check(str(d), rotation_cases(), "rotation")
    assert report["error"] is None
    assert set(report["metrics"]) == {"valGoalRotationAngleError", "valGoalNormDriftError"}
    angle = report["metrics"]["valGoalRotationAngleError"]
    assert angle["ok"] is True and angle["readings"]["identity"] == pytest.approx(0.0)
    assert angle["readings"]["persistence"] > 0.1
    norm = report["metrics"]["valGoalNormDriftError"]
    assert norm["finite"] is True and norm["identityNotWorseThanPersistence"] is True
    assert report["ok"] is (norm["ok"] and angle["ok"])


def test_check_reports_each_failure_on_its_own(tmp_path):
    d = write_problem(tmp_path, metrics=[
        entry("valGoalRotationAngleError", "rotation_angle_error"),
        entry("valGoalConstant", "constant_metric"),
        entry("valGoalRaises", "raising_metric"),
        entry("valGoalMissing", "not_defined"),
    ])
    report = goal_metrics.check(str(d), rotation_cases(), "rotation")
    m = report["metrics"]
    assert m["valGoalRotationAngleError"]["ok"] is True
    assert m["valGoalConstant"]["ok"] is False and m["valGoalConstant"]["separatesTruth"] is False
    assert m["valGoalRaises"]["ok"] is False and "boom" in m["valGoalRaises"]["error"]
    assert m["valGoalMissing"]["ok"] is False and "not_defined" in m["valGoalMissing"]["error"]


def test_check_of_a_malformed_file_is_an_error(tmp_path):
    d = write_problem(tmp_path, metrics=[{"name": "badName", "function": "f"}])
    report = goal_metrics.check(str(d), rotation_cases(), "rotation")
    assert report["ok"] is False and "name" in report["error"]
    d2 = write_problem(tmp_path / "b", module="def broken(:\n")
    report2 = goal_metrics.check(str(d2), rotation_cases(), "rotation")
    assert report2["ok"] is False and "SyntaxError" in report2["error"]


def test_goal_check_command_reads_the_dataset_through_its_access_code(tmp_path, monkeypatch, capsys):
    d = write_problem(tmp_path, metrics=[entry("valGoalRotationAngleError", "rotation_angle_error")])
    req = {"problemDir": str(d), "accessCode": ACCESS, "datasetId": "rotation"}
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(req)))
    assert cli.main(["goal-check"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True and out["cases"] == 4
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps({**req, "accessCode": "x = 1"})))
    assert cli.main(["goal-check"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is False and "no load_samples" in out["error"]


def test_metrics_check_takes_cases_from_a_seed_dataset(tmp_path, capsys):
    d = write_problem(tmp_path, metrics=[entry("valGoalRotationAngleError", "rotation_angle_error")])
    seed = tmp_path / "seed.json"
    seed.write_text(json.dumps({"datasets": [{"id": "rotation", "accessCode": ACCESS}]}))
    assert cli.main(["metrics-check", "--app-dir", str(d), "--kind", "goal", "--seed", str(seed),
                     "--dataset", "rotation"]) == 0
    assert json.loads(capsys.readouterr().out)["cases"] == 4
    assert cli.main(["metrics-check", "--app-dir", str(d), "--kind", "goal", "--seed", str(seed),
                     "--dataset", "missing"]) == 2
    assert cli.main(["metrics-check", "--app-dir", str(d), "--kind", "goal"]) == 2


def test_apply_merges_values_and_refuses_reported_names():
    resp = {"valRmse": 0.5, "valForecastSkill": {"valSkill": 0.9}, "message": "val_rmse=0.5"}
    goal_metrics.apply_to_response(resp, {"values": {"valGoalA": 0.1, "valRmse": 9.0, "valSkill": 2.0},
                                          "note": None})
    assert resp["valForecastSkill"] == {"valSkill": 0.9, "valGoalA": 0.1}
    assert resp["valRmse"] == 0.5
    assert "not added: valRmse, valSkill" in resp["message"]


def test_run_eval_reports_goal_metrics_beside_rmse(tmp_path, monkeypatch):
    monkeypatch.setenv(goal_metrics.PROBLEM_ROOT_ENV, str(tmp_path))
    write_problem(tmp_path, metrics=[entry("valGoalRotationAngleError", "rotation_angle_error"),
                                     entry("valGoalRaises", "raising_metric")])
    req = {"datasetId": "rotation", "accessCode": ACCESS, "comparisonCode": COMPARE,
           "splits": ["val", "train"], "fit": False, "seed": 0}
    good = run_eval({**req, "runCode": ROTATE})
    static = run_eval({**req, "runCode": PERSIST})
    assert good["valForecastSkill"]["valGoalRotationAngleError"] == pytest.approx(0.0, abs=1e-5)
    assert static["valForecastSkill"]["valGoalRotationAngleError"] > 0.1
    assert good["valForecastSkill"]["valGoalRaises"] is None
    assert "metric valGoalRaises failed" in good["message"]
    assert good["valRmse"] is not None and good["valRmse"] < static["valRmse"]


def test_run_eval_without_a_goal_is_unchanged(tmp_path):
    req = {"datasetId": "rotation", "accessCode": ACCESS, "comparisonCode": COMPARE,
           "splits": ["val", "train"], "fit": False, "seed": 0, "runCode": ROTATE}
    write_problem(tmp_path)
    resp = run_eval(req)
    assert resp.get("valForecastSkill") is None
    assert "goal" not in str(resp.get("message", ""))


def test_problem_root_is_hidden_from_the_candidate_child(monkeypatch, tmp_path):
    from autosim_eval import sandbox  # noqa: PLC0415
    assert sandbox.problem_roots() == []
    monkeypatch.setenv(goal_metrics.PROBLEM_ROOT_ENV, str(tmp_path))
    assert sandbox.problem_roots() == [str(tmp_path)]
    assert os.path.realpath(tmp_path) in sandbox.blocked_roots(extra=sandbox.problem_roots())
