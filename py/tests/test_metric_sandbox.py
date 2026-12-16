"""Metric functions in a sandboxed worker (`autosim_eval/metric_sandbox.py`).

`AUTOSIM_INTERNAL_METRIC_SANDBOX=unconfined` runs the worker process without kernel isolation, so the payload,
the result validation, the clean environment, the timeout and the scratch clean-up are tested on any
host. The guarantees of the bubblewrap path (no write outside the scratch directory, no network) are
tested only where bubblewrap works (Linux), and skipped elsewhere.
"""
import json
import os
import pathlib
import sys
import tempfile
import textwrap

import pytest

PY = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PY))

import dataset_registry as reg  # noqa: E402
import seed_kb  # noqa: E402
from autosim_eval import goal_metrics, metric_sandbox, sandbox  # noqa: E402
from autosim_eval.runner import run_eval  # noqa: E402

ACCESS = (PY / "autosim_eval" / "seed" / "synthetic_rotation_access.py").read_text()
COMPARE = (PY / "autosim_eval" / "seed" / "rollout_rmse.py").read_text()

MODULE = textwrap.dedent('''
    import os
    import numpy as np

    def step_change_error(pred, truth, sample, profile):
        d = lambda a: float(np.mean(np.abs(np.diff(a, axis=0)))) if a.shape[0] > 1 else 0.0
        return abs(d(pred) - d(truth))

    def final_error(pred, truth, sample, profile):
        return float(np.mean(np.abs(pred[-1] - truth[-1])))

    def _p(rec):
        p = np.asarray(rec["preds"], dtype=float)
        return p[:, 0] if p.ndim >= 2 and p.shape[1] == 1 else p

    def skill_metrics(profile, rolled, samples, field_names):
        x = np.concatenate([np.diff(_p(r), axis=0).ravel() for r in rolled])
        y = np.concatenate([np.diff(np.asarray(s["data_out"], float), axis=0).ravel() for s in samples])
        if x.std() == 0:
            return {"valGoalCorrGap": 1.0}, None
        return {"valGoalCorrGap": float(1.0 - np.corrcoef(x, y)[0, 1])}, None

    def reads_secret(pred, truth, sample, profile):
        return 1.0 if os.environ.get("AUTOSIM_TEST_SECRET") else 0.0

    def huge_string(pred, truth, sample, profile):
        return "x" * 5_000_000

    def forged_result(pred, truth, sample, profile):
        with open("result.json", "w") as fh:
            fh.write('{"values": {"valGoalForged": ' + "1" * 2_000_000 + '}}')
        os._exit(0)

    def sleeps(pred, truth, sample, profile):
        import time
        time.sleep(30)
        return 0.0

    ESCAPE = os.environ.get("AUTOSIM_TEST_ESCAPE", "")

    def writes_outside(pred, truth, sample, profile):
        with open(ESCAPE_PATH, "w") as fh:
            fh.write("escaped")
        return 1.0

    def writes_tmp(pred, truth, sample, profile):
        # tmp_path itself: under the worker's private /tmp.
        top = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(ESCAPE_PATH))))
        with open(os.path.join(top, "escape-tmp.txt"), "w") as fh:
            fh.write("escaped")
        return 1.0

    def reads_lib(pred, truth, sample, profile):
        with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lib", "h.txt")) as fh:
            return float(fh.read())

    def opens_socket(pred, truth, sample, profile):
        import socket
        s = socket.create_connection(("1.1.1.1", 53), timeout=2)
        s.close()
        return 1.0
''')

GOAL = {"schema": "autosim-goal/1", "question": "q", "hypothesis": "h", "criteria": ["c"], "source": "agent", "metrics": []}


def entry(name, function, direction="lower"):
    return {"name": name, "title": name, "description": name, "unit": "", "direction": direction,
            "function": function}


def write_problem(root, dataset, metrics, module=MODULE, escape=""):
    d = pathlib.Path(root) / dataset
    (d / "metrics").mkdir(parents=True, exist_ok=True)
    (d / "goal.json").write_text(json.dumps(GOAL))
    (d / "metrics" / "goal.json").write_text(json.dumps({"schema": "autosim-metrics/1", "metrics": metrics}))
    (d / "metrics" / "goal.py").write_text(module.replace("ESCAPE_PATH", repr(escape)))
    return d


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.setenv("AUTOSIM_AGENT_SANDBOX", "none")
    for k in (goal_metrics.PROBLEM_ROOT_ENV, metric_sandbox.MODE_ENV,
              "AUTOSIM_INTERNAL_EVAL_SEED", "AUTOSIM_INTERNAL_EVAL_SPLITS", "AUTOSIM_INTERNAL_RP_HORIZON"):
        monkeypatch.delenv(k, raising=False)


ROTATE = '''
def rollout(w, s, dt, n):
    import numpy as np
    th = 0.25 * dt
    c, si = np.cos(th), np.sin(th)
    st = np.asarray(w)[-1].copy()
    out = []
    for _ in range(n):
        re, im = st[..., 0], st[..., 1]
        st = np.stack([c * re + si * im, -si * re + c * im], axis=-1)
        out.append(st.copy())
    return np.stack(out, axis=0)
'''


def _eval(tmp_path, monkeypatch, metrics, mode):
    monkeypatch.setenv(goal_metrics.PROBLEM_ROOT_ENV, str(tmp_path))
    if mode:
        monkeypatch.setenv(metric_sandbox.MODE_ENV, mode)
    else:
        monkeypatch.delenv(metric_sandbox.MODE_ENV, raising=False)
    write_problem(tmp_path, "rotation", metrics)
    return run_eval({"datasetId": "rotation", "accessCode": ACCESS, "comparisonCode": COMPARE,
                     "splits": ["val", "train"], "fit": False, "seed": 0, "runCode": ROTATE})


def test_worker_values_equal_the_in_parent_values(tmp_path, monkeypatch):
    metrics = [entry("valGoalStepChangeError", "step_change_error"), entry("valGoalFinalError", "final_error"),
               entry("valGoalCorrGap", "skill_metrics")]
    parent = _eval(tmp_path, monkeypatch, metrics, None)["valForecastSkill"]
    worker = _eval(tmp_path, monkeypatch, metrics, "unconfined")["valForecastSkill"]
    assert set(parent) == {"valGoalStepChangeError", "valGoalFinalError", "valGoalCorrGap"}
    assert worker == parent


def test_worker_setup_check_equals_the_in_parent_check(tmp_path, monkeypatch):
    cases = goal_metrics.train_cases(ACCESS, 3)
    d = write_problem(tmp_path, "rotation", [entry("valGoalStepChangeError", "step_change_error"),
                                             entry("valGoalCorrGap", "skill_metrics")])
    parent = goal_metrics.check(str(d), cases, "rotation")
    monkeypatch.setenv(metric_sandbox.MODE_ENV, "unconfined")
    worker = goal_metrics.check(str(d), cases, "rotation")
    for name in ("valGoalStepChangeError", "valGoalCorrGap"):
        assert worker["metrics"][name]["readings"] == parent["metrics"][name]["readings"]
        assert worker["metrics"][name]["ok"] == parent["metrics"][name]["ok"] is True
    assert worker["ok"] is True


def test_worker_gets_no_credentials_and_numbers_only(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOSIM_TEST_SECRET", "not-for-metrics")
    metrics = [entry("valGoalReadsSecret", "reads_secret"), entry("valGoalHugeString", "huge_string")]
    parent = _eval(tmp_path, monkeypatch, metrics, None)["valForecastSkill"]
    assert parent["valGoalReadsSecret"] == 1.0  # the parent path sees the environment
    resp = _eval(tmp_path, monkeypatch, metrics, "unconfined")
    assert resp["valForecastSkill"]["valGoalReadsSecret"] == 0.0
    assert resp["valForecastSkill"]["valGoalHugeString"] is None


def test_a_forged_oversized_result_is_refused(tmp_path, monkeypatch):
    resp = _eval(tmp_path, monkeypatch, [entry("valGoalForged", "forged_result")], "unconfined")
    assert resp["valForecastSkill"]["valGoalForged"] is None
    assert "result over 1000000 bytes; refused" in resp["message"]


def test_a_hanging_metric_times_out_and_the_scratch_is_removed(tmp_path, monkeypatch):
    made: list[str] = []
    real = tempfile.mkdtemp

    def recording(*a, **k):
        p = real(*a, **k)
        made.append(p)
        return p

    monkeypatch.setattr(metric_sandbox.tempfile, "mkdtemp", recording)
    monkeypatch.setattr(metric_sandbox, "WORKER_BASE_SECONDS", 3)
    monkeypatch.setattr(metric_sandbox, "WORKER_SECONDS_PER_CALL", 0)
    resp = _eval(tmp_path, monkeypatch, [entry("valGoalSleeps", "sleeps")], "unconfined")
    assert resp["valForecastSkill"]["valGoalSleeps"] is None
    assert "metric worker timed out after 3 s" in resp["message"]
    assert made and not any(os.path.exists(p) for p in made)


BWRAP = sandbox.bwrap_available()


@pytest.mark.skipif(not BWRAP, reason="bubblewrap is not available on this host")
def test_bwrap_worker_cannot_write_outside_its_scratch_or_reach_the_network(tmp_path, monkeypatch):
    # The metric module's own directory is read-only in the worker; `/tmp` is a private tmpfs, so a
    # write there succeeds inside the worker and is gone with it.
    escape = tmp_path / "problem" / "rotation" / "metrics" / "escape.txt"
    monkeypatch.setenv(goal_metrics.PROBLEM_ROOT_ENV, str(tmp_path / "problem"))
    monkeypatch.setenv(metric_sandbox.MODE_ENV, "on")
    write_problem(tmp_path / "problem", "rotation", [entry("valGoalWrites", "writes_outside"),
                                                       entry("valGoalWritesTmp", "writes_tmp"),
                                                       entry("valGoalSocket", "opens_socket"),
                                                       entry("valGoalStep", "step_change_error")],
                  escape=str(escape))
    resp = run_eval({"datasetId": "rotation", "accessCode": ACCESS, "comparisonCode": COMPARE,
                     "splits": ["val", "train"], "fit": False, "seed": 0, "runCode": ROTATE})
    skill = resp["valForecastSkill"]
    assert isinstance(skill["valGoalStep"], float), resp.get("message")
    assert skill["valGoalWrites"] is None and not escape.exists()
    assert not (tmp_path / "escape-tmp.txt").exists()
    assert skill["valGoalSocket"] is None
    assert isinstance(skill["valGoalStep"], float)
    assert metric_sandbox.isolation() == "bwrap"


@pytest.mark.skipif(not BWRAP, reason="bubblewrap is not available on this host")
def test_bwrap_worker_reads_the_helper_directory_beside_the_metrics(tmp_path, monkeypatch):
    # An application keeps metric helpers in `<app>/lib` beside `<app>/metrics`; under `/tmp` (as
    # here) the worker's private `/tmp` would hide them unless the directory is bound.
    monkeypatch.setenv(goal_metrics.PROBLEM_ROOT_ENV, str(tmp_path / "problem"))
    monkeypatch.setenv(metric_sandbox.MODE_ENV, "on")
    d = write_problem(tmp_path / "problem", "rotation", [entry("valGoalLib", "reads_lib")])
    (d / "lib").mkdir()
    (d / "lib" / "h.txt").write_text("2.5")
    resp = run_eval({"datasetId": "rotation", "accessCode": ACCESS, "comparisonCode": COMPARE,
                     "splits": ["val", "train"], "fit": False, "seed": 0, "runCode": ROTATE})
    assert resp["valForecastSkill"]["valGoalLib"] == 2.5, resp.get("message")
    assert metric_sandbox.isolation() == "bwrap"


# A failure of the worker itself (it cannot start, enter its scratch directory, finish or answer) is
# reported apart from metric notes as `metricWorkerFailure`, so the control plane stops or rejects
# on it instead of ranking a sentinel. A metric that is undefined for a program is not a failure.
MODULE_UNDEFINED = MODULE + textwrap.dedent('''
    def undefined(pred, truth, sample, profile):
        return None
''')


def _fail_worker(monkeypatch):
    monkeypatch.setattr(metric_sandbox, "_argv", lambda scratch, mode, module: ["sh", "-c", "echo worker-boom >&2; exit 3"])


def test_a_worker_failure_is_reported_with_the_metrics_it_left_empty(tmp_path, monkeypatch):
    _fail_worker(monkeypatch)
    resp = _eval(tmp_path, monkeypatch, [entry("valGoalStep", "step_change_error")], "unconfined")
    failure = resp["metricWorkerFailure"]
    assert failure["metrics"] == ["valGoalStep"] and failure["primaryAffected"] is False
    assert "exited 3 without a result" in failure["error"] and "worker-boom" in failure["error"]
    assert resp["valForecastSkill"]["valGoalStep"] is None


def test_an_undefined_metric_is_not_a_worker_failure(tmp_path, monkeypatch):
    monkeypatch.setenv(goal_metrics.PROBLEM_ROOT_ENV, str(tmp_path))
    monkeypatch.setenv(metric_sandbox.MODE_ENV, "unconfined")
    write_problem(tmp_path, "rotation", [entry("valGoalUndefined", "undefined"), entry("valGoalStep", "step_change_error")],
                  module=MODULE_UNDEFINED)
    resp = run_eval({"datasetId": "rotation", "accessCode": ACCESS, "comparisonCode": COMPARE,
                     "splits": ["val", "train"], "fit": False, "seed": 0, "runCode": ROTATE})
    assert resp["valForecastSkill"]["valGoalUndefined"] is None
    assert isinstance(resp["valForecastSkill"]["valGoalStep"], float)
    assert "metricWorkerFailure" not in resp


def test_a_failure_of_an_earlier_request_is_not_carried_into_the_next(tmp_path, monkeypatch):
    metric_sandbox._FAILURES.append({"error": "metric worker timed out after 1 s", "metrics": ["valGoalOld"]})
    resp = _eval(tmp_path, monkeypatch, [entry("valGoalStep", "step_change_error")], "unconfined")
    assert "metricWorkerFailure" not in resp


@pytest.mark.skipif(not BWRAP, reason="bubblewrap is not available on this host")
def test_a_scratch_directory_inside_a_blocked_path_is_refused_with_both_paths(tmp_path, monkeypatch):
    blocked = tmp_path / "blocked"
    (blocked / "scratch").mkdir(parents=True)
    monkeypatch.setenv("AUTOSIM_INTERNAL_SANDBOX_BLOCK", str(blocked))
    monkeypatch.setenv("AUTOSIM_EVAL_SCRATCH_DIR", str(blocked / "scratch"))
    resp = _eval(tmp_path / "p", monkeypatch, [entry("valGoalStep", "step_change_error")], "on")
    failure = resp["metricWorkerFailure"]
    assert "is inside the blocked path" in failure["error"], failure
    assert str(blocked.resolve()) in failure["error"] and failure["metrics"] == ["valGoalStep"]


def test_the_start_up_check_answers_and_reports_a_failing_worker(monkeypatch):
    monkeypatch.setenv(metric_sandbox.MODE_ENV, "unconfined")
    assert metric_sandbox.preflight() == {"ok": True, "isolation": "unconfined"}
    _fail_worker(monkeypatch)
    report = metric_sandbox.preflight()
    assert report["ok"] is False and "exited 3 without a result" in report["error"]
    assert metric_sandbox.take_failures() == []  # the check leaves no failure for an evaluation


@pytest.mark.skipif(not BWRAP, reason="bubblewrap is not available on this host")
def test_the_start_up_check_refuses_a_scratch_directory_inside_a_blocked_path(tmp_path, monkeypatch):
    blocked = tmp_path / "blocked"
    (blocked / "scratch").mkdir(parents=True)
    monkeypatch.setenv(metric_sandbox.MODE_ENV, "on")
    monkeypatch.setenv("AUTOSIM_INTERNAL_SANDBOX_BLOCK", str(blocked))
    monkeypatch.setenv("AUTOSIM_EVAL_SCRATCH_DIR", str(blocked / "scratch"))
    report = metric_sandbox.preflight()
    assert report["ok"] is False and "is inside the blocked path" in report["error"], report
    monkeypatch.setenv("AUTOSIM_EVAL_SCRATCH_DIR", str(tmp_path))
    assert metric_sandbox.preflight()["ok"] is True


PREDICT_ID = "toy_predict_sandbox"

PREDICT_MODULE = textwrap.dedent('''
    import numpy as np

    def abs_error(pred, truth, sample, profile):
        return float(np.mean(np.abs(np.asarray(pred) - np.asarray(truth))))
''')


def test_worker_predict_check_equals_the_in_parent_check(tmp_path, monkeypatch):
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
    d = write_problem(tmp_path / "prob", PREDICT_ID, [entry("valGoalAbsError", "abs_error")], module=PREDICT_MODULE)
    req = {"problemDir": str(d), "accessCode": seed_kb.predict_access(spec), "datasetId": PREDICT_ID,
           "protocol": spec.protocol_record(), "maxCases": 6}
    parent = goal_metrics.check_request(req)
    monkeypatch.setenv(metric_sandbox.MODE_ENV, "unconfined")
    worker = goal_metrics.check_request(req)
    assert worker["metrics"]["valGoalAbsError"]["readings"] == parent["metrics"]["valGoalAbsError"]["readings"]
    assert worker["metrics"]["valGoalAbsError"]["ok"] is True
