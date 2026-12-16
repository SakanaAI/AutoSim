"""Goal metrics over a whole split (`skill_metrics`) and the check of the goal metrics
(`autosim_eval/goal_metrics.py`), on the hermetic synthetic rotation problem.
"""
import io
import json
import pathlib
import sys
import textwrap

import pytest

PY = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PY))

import dataset_registry as reg  # noqa: E402
import seed_kb  # noqa: E402
from autosim_eval import cli, goal_metrics  # noqa: E402
from autosim_eval.runner import run_eval  # noqa: E402

ACCESS = (PY / "autosim_eval" / "seed" / "synthetic_rotation_access.py").read_text()
COMPARE = (PY / "autosim_eval" / "seed" / "rollout_rmse.py").read_text()

# A split metric (the mean over cases of the correlation between predicted and true per-step change)
# beside a per-case metric, as a goal module defines them.
MODULE = textwrap.dedent('''
    import numpy as np

    def _pred(rec):
        p = np.asarray(rec["preds"], dtype=float)
        return p[:, 0] if p.ndim >= 2 and p.shape[1] == 1 else p

    def skill_metrics(profile, rolled, samples, field_names):
        xs, ys = [], []
        for rec, s in zip(rolled, samples):
            p, t = _pred(rec), np.asarray(s["data_out"], dtype=float)
            xs.append(np.diff(p, axis=0).ravel()); ys.append(np.diff(t, axis=0).ravel())
        x, y = np.concatenate(xs), np.concatenate(ys)
        if x.std() == 0 or y.std() == 0:
            return {"valGoalChangeCorrelationGap": 1.0}, "static prediction"
        return {"valGoalChangeCorrelationGap": float(1.0 - np.corrcoef(x, y)[0, 1])}, None

    def step_change_error(pred, truth, sample, profile):
        d = lambda a: float(np.mean(np.abs(np.diff(a, axis=0)))) if a.shape[0] > 1 else 0.0
        return abs(d(pred) - d(truth))
''')

GOAL = {"schema": "autosim-goal/1", "question": "Does the state rotate at a fixed rate?",
        "hypothesis": "The state vector turns by a fixed angle per step.", "criteria": ["the per-step change matches"],
        "metrics": []}


def entry(name, function):
    return {"name": name, "title": name, "description": name, "unit": "", "direction": "lower",
            "function": function}


def write_problem(root, dataset, metrics, module=MODULE):
    d = pathlib.Path(root) / dataset
    (d / "metrics").mkdir(parents=True, exist_ok=True)
    (d / "goal.json").write_text(json.dumps(GOAL))
    (d / "metrics" / "goal.json").write_text(json.dumps({"schema": "autosim-metrics/1", "metrics": metrics}))
    (d / "metrics" / "goal.py").write_text(module)
    return d


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.setenv("AUTOSIM_AGENT_SANDBOX", "none")
    for k in (goal_metrics.PROBLEM_ROOT_ENV, "AUTOSIM_INTERNAL_EVAL_SEED", "AUTOSIM_INTERNAL_EVAL_SPLITS", "AUTOSIM_INTERNAL_RP_HORIZON"):
        monkeypatch.delenv(k, raising=False)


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


def test_split_metric_is_computed_once_per_split_beside_case_metrics(tmp_path, monkeypatch):
    monkeypatch.setenv(goal_metrics.PROBLEM_ROOT_ENV, str(tmp_path))
    write_problem(tmp_path, "rotation", [entry("valGoalChangeCorrelationGap", "skill_metrics"),
                                         entry("valGoalStepChangeError", "step_change_error")])
    resp = run_eval({"datasetId": "rotation", "accessCode": ACCESS, "comparisonCode": COMPARE,
                     "splits": ["val", "train"], "fit": False, "seed": 0, "runCode": ROTATE})
    skill = resp["valForecastSkill"]
    assert skill["valGoalChangeCorrelationGap"] == pytest.approx(0.0, abs=1e-4)
    assert skill["valGoalStepChangeError"] == pytest.approx(0.0, abs=1e-4)


def test_split_metric_setup_check_and_a_missing_split_function(tmp_path):
    cases = goal_metrics.train_cases(ACCESS, 3)
    d = write_problem(tmp_path, "rotation", [entry("valGoalChangeCorrelationGap", "skill_metrics"),
                                             entry("valGoalStepChangeError", "step_change_error")])
    report = goal_metrics.check(str(d), cases, "rotation")
    split = report["metrics"]["valGoalChangeCorrelationGap"]
    assert split["split"] is True and split["ok"] is True
    assert split["readings"]["identity"] == pytest.approx(0.0, abs=1e-9)
    assert split["readings"]["persistence"] == pytest.approx(1.0)
    assert report["metrics"]["valGoalStepChangeError"]["ok"] is True
    d2 = write_problem(tmp_path / "b", "rotation", [entry("valGoalChangeCorrelationGap", "skill_metrics")],
                       module="def other(*a):\n    return 0\n")
    r2 = goal_metrics.check(str(d2), cases, "rotation")
    assert r2["metrics"]["valGoalChangeCorrelationGap"]["ok"] is False
    assert "skill_metrics" in r2["metrics"]["valGoalChangeCorrelationGap"]["error"]


CONSTANT_MODULE = textwrap.dedent('''
    import numpy as np

    def abs_error(pred, truth, sample, profile):
        return float(np.mean(np.abs(np.asarray(pred) - np.asarray(truth))))

    def constant(pred, truth, sample, profile):
        return 1.0
''')


def test_goal_check_through_the_cli(tmp_path, monkeypatch, capsys):
    d = write_problem(tmp_path, "rotation", [entry("valGoalAbsError", "abs_error"), entry("valGoalConstant", "constant")],
                      module=CONSTANT_MODULE)
    req = {"problemDir": str(d), "accessCode": ACCESS, "datasetId": "rotation"}
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(req)))
    assert cli.main(["goal-check"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["error"] is None and out["cases"] >= 1
    assert out["metrics"]["valGoalAbsError"]["ok"] is True
    assert set(out["metrics"]["valGoalAbsError"]["readings"]) == {"identity", "persistence", "frozen"}
    assert out["metrics"]["valGoalConstant"]["ok"] is False


def test_direction_none_is_for_builtin_entries_only():
    from autosim_eval import problem_metrics as pm  # noqa: PLC0415
    ok = pm.parse({"metrics": [{"name": "valShiftedCount", "builtin": True, "direction": "none"}]})
    assert ok.metrics[0].direction == "none" and ok.computed() == []
    with pytest.raises(ValueError, match="only for a builtin entry"):
        pm.parse({"metrics": [{"name": "valGoalX", "function": "f", "direction": "none"}]})


SPARSE = textwrap.dedent('''
    import numpy as np

    def defined_late(pred, truth, sample, profile):
        # Defined on few cases: those whose first input value lies in (0.3, 0.6) (none of the first
        # four training cases of the rotation problem, two of its eight).
        v = float(np.asarray(sample["data_in"])[0].ravel()[0])
        if not 0.3 < v < 0.6:
            return None
        return float(np.mean(np.abs(np.diff(pred, axis=0) - np.diff(truth, axis=0))))
''')


def test_a_metric_undefined_on_the_first_cases_is_checked_on_more_cases(tmp_path):
    d = write_problem(tmp_path, "rotation", [entry("valGoalLate", "defined_late")], module=SPARSE)
    first = goal_metrics.check(str(d), goal_metrics.train_cases(ACCESS, 4), "rotation")
    assert not any(v is not None for v in first["metrics"]["valGoalLate"]["readings"].values())
    assert first["metrics"]["valGoalLate"]["definedCases"] == 0
    out = goal_metrics.check_request({"problemDir": str(d), "accessCode": ACCESS, "datasetId": "rotation"})
    r = out["metrics"]["valGoalLate"]
    # The rotation problem has 8 training cases: 4 loaded, then all 8, of which 2 define the metric.
    assert out["casesLoaded"] == 8 and r["cases"] == 8 and r["definedCases"] == 2
    assert r["readings"]["identity"] is not None
    # A metric defined on every case stops the loading at the first 4.
    d2 = write_problem(tmp_path / "b", "rotation", [entry("valGoalStep", "step_change_error")])
    out2 = goal_metrics.check_request({"problemDir": str(d2), "accessCode": ACCESS, "datasetId": "rotation"})
    assert out2["casesLoaded"] == 4 and out2["metrics"]["valGoalStep"]["definedCases"] == 4


PREDICT_ID = "toy_predict_goal"

PREDICT_MODULE = textwrap.dedent('''
    import numpy as np

    def abs_error(pred, truth, sample, profile):
        return float(np.mean(np.abs(np.asarray(pred) - np.asarray(truth))))

    def constant(pred, truth, sample, profile):
        return 1.0
''')


def _predict_spec(tmp_path, monkeypatch):
    app = tmp_path / "predict_app"
    (app / "access").mkdir(parents=True, exist_ok=True)
    (app / "access" / f"{PREDICT_ID}.py").write_text(textwrap.dedent("""
        import os
        import numpy as np

        def load_samples():
            rng = np.random.default_rng(int(os.environ.get("AUTOSIM_INTERNAL_EVAL_SEED", "0")))
            wanted = [s for s in os.environ.get("AUTOSIM_INTERNAL_EVAL_SPLITS", "train,val").split(",") if s]
            out = {}
            for split in wanted:
                xs = rng.uniform(0.5, 2.5, size=(12, 2))
                ys = np.column_stack([2.0 * xs[:, 0], xs[:, 1] ** 2])
                out[split] = [{"inputs": {"x": xs[i]}, "targets": {"y": ys[i]}} for i in range(len(xs))]
            return out
    """))
    spec = reg.ProblemSpec(
        problem_id=PREDICT_ID,
        well_dataset_name=PREDICT_ID,
        protocol="predict",
        entry_function="predict",
        input_names=["x"],
        output_names=["y"],
        access_file=f"access/{PREDICT_ID}.py",
        app_dir=str(app),
    )
    monkeypatch.setitem(reg.BUILTIN, PREDICT_ID, spec)
    return spec


def test_predict_goal_check_uses_training_examples(tmp_path, monkeypatch, capsys):
    spec = _predict_spec(tmp_path, monkeypatch)
    d = write_problem(tmp_path / "prob", PREDICT_ID,
                      [entry("valGoalAbsError", "abs_error"), entry("valGoalConstant", "constant")],
                      module=PREDICT_MODULE)
    req = {"problemDir": str(d), "accessCode": seed_kb.predict_access(spec), "datasetId": PREDICT_ID,
           "protocol": spec.protocol_record(), "maxCases": 6}
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(req)))
    assert cli.main(["goal-check"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["error"] is None and out["cases"] >= 1
    assert out["metrics"]["valGoalAbsError"]["ok"] is True
    assert set(out["metrics"]["valGoalAbsError"]["readings"]) == {"identity", "trainMean", "firstExample"}
    assert out["metrics"]["valGoalConstant"]["ok"] is False
