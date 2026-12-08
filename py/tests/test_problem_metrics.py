"""Metrics defined per problem in the metric display file (`autosim_eval/problem_metrics.py`).

The fixture is a droplet-style problem: one disk that moves one cell per step and grows. Two domain
metrics are defined the way an expert or a setup agent would write them: the error of the droplet
diameter change over the rollout, and the mean distance between the tracked droplet centres in the
prediction and in the truth. Every test builds its own application directory under `tmp_path` and
loads it into a copy of the registry.
"""
import json
import pathlib
import sys
import textwrap

import numpy as np
import pytest

PY = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PY))

import dataset_registry as reg  # noqa: E402
from autosim_eval import metric_hooks, problem_metrics  # noqa: E402

INIT = textwrap.dedent('''
    NAME = "droplets"

    def problems(registry):
        yield registry.ProblemSpec(
            problem_id="droplet_ds", well_dataset_name="droplet_ds", well_access_by_path=True,
            field_names=["c"], scalar_names=[], n_steps_input=1, rollout_horizon=4,
            metric_kind="drop")
''')
# The metric module an expert or a setup agent writes: one function per metric, one case per call.
METRICS = textwrap.dedent('''
    import numpy as np

    THRESHOLD = 0.5

    def _diameter(frame):
        area = float((frame[..., 0] > THRESHOLD).sum())
        return 2.0 * np.sqrt(area / np.pi)

    def _centre(frame):
        mask = frame[..., 0] > THRESHOLD
        if not mask.any():
            return None
        return np.argwhere(mask).mean(axis=0)

    def droplet_diameter_error(pred, truth, sample, profile):
        change_pred = _diameter(pred[-1]) - _diameter(pred[0])
        change_true = _diameter(truth[-1]) - _diameter(truth[0])
        return abs(change_pred - change_true)

    def droplet_track_error(pred, truth, sample, profile):
        dists = []
        for p, t in zip(pred, truth):
            cp, ct = _centre(p), _centre(t)
            if cp is None or ct is None:
                return None
            dists.append(float(np.linalg.norm(cp - ct)))
        return float(np.mean(dists))

    def broken(pred, truth, sample, profile):
        raise RuntimeError("boom")
''')
DISPLAY = {
    "metrics": [
        {"name": "valRmse", "builtin": True, "direction": "lower",
         "description": "Root mean square error over the scored fields and steps", "unit": "field units"},
        {"name": "valDropletDiameterError", "direction": "lower", "unit": "cells",
         "description": "Absolute error of the droplet diameter change over the rollout",
         "function": "droplet_diameter_error"},
        {"name": "valDropletTrackError", "direction": "lower", "unit": "cells",
         "description": "Mean distance between tracked droplet centres, prediction and truth",
         "function": "droplet_track_error", "aggregate": "mean"},
    ],
}
#: A metric whose function raises, added to a copy of DISPLAY where a test needs it.
BROKEN = {"name": "valBroken", "function": "broken"}


def disk(n=16, cx=5.0, cy=8.0, r=2.0):
    yy, xx = np.mgrid[0:n, 0:n]
    return (((xx - cx) ** 2 + (yy - cy) ** 2) <= r * r).astype(np.float64)


def movie(steps=4, move=1.0, grow=0.5):
    """[steps, 16, 16, 1]: a disk that moves `move` cells right and grows `grow` cells per step."""
    return np.stack([disk(cx=5.0 + move * k, r=2.0 + grow * k) for k in range(1, steps + 1)])[..., None]


def make_app(root: pathlib.Path, display=DISPLAY, metrics=METRICS) -> pathlib.Path:
    app = root / "autosim"
    for sub in ("descriptions", "metrics"):
        (app / sub).mkdir(parents=True, exist_ok=True)
    (app / "__init__.py").write_text(INIT)
    (app / "descriptions" / "droplet_ds.md").write_text("# droplets\n")
    (app / "metrics" / "drop.py").write_text(metrics)
    (app / "metrics" / "drop.json").write_text(json.dumps(display))
    return app


@pytest.fixture()
def registry(monkeypatch):
    copy = dict(reg.BUILTIN)
    monkeypatch.setattr(reg, "BUILTIN", copy)
    monkeypatch.setattr(reg, "APPLICATIONS", [])
    return copy


def profile_of(app, registry):
    reg.APPLICATIONS.append(reg.load_application(str(app), registry))
    return metric_hooks.request_profile(registry["droplet_ds"].metric_profile(), {})


def split(preds, n=2):
    """`n` validation cases with the same truth; `preds` is one prediction for every case."""
    truth = movie()
    samples = [{"data_in": disk(cx=5.0)[None, ..., None], "data_out": truth, "scalars": np.zeros(0),
                "dt": 1.0} for _ in range(n)]
    rolled = [{"preds": np.asarray(preds)[:, None], "shape_ok": True, "finite": bool(np.isfinite(preds).all())}
              for _ in range(n)]
    return rolled, samples


def test_problem_metrics_join_the_keys_and_disabled_ones_do_not(tmp_path, registry):
    profile = profile_of(make_app(tmp_path), registry)
    hook = metric_hooks.hook_for(profile)
    assert hook.keys == ["valDropletDiameterError", "valDropletTrackError"]
    assert "skill_metrics" not in hook.functions
    assert hook.problem.penalties == {"dynamics": True, "variance": True}
    units = {m.name: (m.unit, m.direction) for m in hook.problem.metrics}
    assert units["valDropletTrackError"] == ("cells", "lower") and units["valRmse"][1] == "lower"


def test_droplet_metrics_on_synthetic_droplets(tmp_path, registry):
    profile = profile_of(make_app(tmp_path), registry)
    truth = movie()
    exact = metric_hooks.evaluate(profile, *split(truth), ["c"])
    assert exact["values"] == {"valDropletDiameterError": 0.0, "valDropletTrackError": 0.0}
    assert exact["note"] is None
    # A static droplet: no diameter change and no motion. The truth moves 0, 1, 2, 3 cells from the
    # first frame and changes its diameter by the growth of the disk between the first and last frame.
    static = np.broadcast_to(truth[0], truth.shape).copy()
    reading = metric_hooks.evaluate(profile, *split(static), ["c"])
    d = lambda f: 2.0 * np.sqrt(float((f[..., 0] > 0.5).sum()) / np.pi)  # noqa: E731
    assert reading["values"]["valDropletDiameterError"] == pytest.approx(d(truth[-1]) - d(truth[0]))
    assert reading["values"]["valDropletDiameterError"] > 0
    assert reading["values"]["valDropletTrackError"] == pytest.approx(1.5, abs=0.2)
    # The values reach the eval response next to the harness's metrics, in the hook's map.
    resp = {"valRmse": 0.3, "objectiveScore": 0.3, "valDynamicsPenalty": 0.9, "message": "val_rmse=0.3"}
    metric_hooks.apply_to_response(resp, {"objective": "rmse"}, profile, reading, {"val": split(static)})
    assert resp["valForecastSkill"] == reading["values"]
    assert resp["valRmse"] == resp["objectiveScore"] == 0.3 and resp["valDynamicsPenalty"] == 0.9


def test_an_unscorable_case_or_a_raising_metric_gives_none_and_a_note(tmp_path, registry):
    profile = profile_of(make_app(tmp_path), registry)
    bad = movie()
    bad[2, 0, 0, 0] = np.nan
    reading = metric_hooks.evaluate(profile, *split(bad), ["c"])
    assert reading["values"] == {"valDropletDiameterError": None, "valDropletTrackError": None}
    assert "not scorable" in reading["note"]

    display = json.loads(json.dumps(DISPLAY))
    display["metrics"].append(BROKEN)
    profile = metric_hooks.request_profile(dict(profile, appDir=str(make_app(tmp_path / "b", display))), {})
    reading = metric_hooks.evaluate(profile, *split(movie()), ["c"])
    assert reading["values"]["valBroken"] is None and reading["values"]["valDropletTrackError"] == 0.0
    assert "metric valBroken failed: RuntimeError: boom" in reading["note"]


def test_problem_metrics_sit_beside_a_skill_metrics_hook(tmp_path, registry):
    metrics = METRICS + textwrap.dedent('''
        def skill_metrics(profile, rolled, samples, field_names):
            return {"valCount": float(len(samples))}, "skill note"
    ''')
    display = dict(DISPLAY, keys=["valCount"])
    profile = profile_of(make_app(tmp_path, display, metrics), registry)
    reading = metric_hooks.evaluate(profile, *split(movie()), ["c"])
    assert reading["values"] == {"valCount": 2.0, "valDropletDiameterError": 0.0, "valDropletTrackError": 0.0}
    assert reading["note"] == "skill note"


def test_problem_metrics_reach_the_objective_and_never_replace_framework_metrics(tmp_path, registry):
    metrics = METRICS + textwrap.dedent('''
        def objective(values):
            return values["valDropletTrackError"], None

        def fake_rmse(pred, truth, sample, profile):
            return 123.0
    ''')
    display = json.loads(json.dumps(DISPLAY))
    display["metrics"].append({"name": "valRmse", "function": "fake_rmse"})
    display["metrics"][0]["name"] = "valRmseDescribed"
    profile = profile_of(make_app(tmp_path, display, metrics), registry)
    truth = movie()
    static = np.broadcast_to(truth[0], truth.shape).copy()
    reading = metric_hooks.evaluate(profile, *split(static), ["c"])
    resp = {"valRmse": 0.3, "objectiveScore": 0.3, "message": ""}
    metric_hooks.apply_to_response(resp, {"objective": "application"}, profile, reading, {"val": split(static)})
    assert resp["objectiveScore"] == pytest.approx(reading["values"]["valDropletTrackError"])
    assert resp["valRmse"] == 0.3 and "valRmse" not in resp["valForecastSkill"]
    assert "reuse framework metric names and are not reported: valRmse" in resp["message"]


def test_penalties_default_on_and_switch_off_by_problem_configuration(tmp_path, registry):
    harness = {"valRmse": 0.3, "valDynamicsPenalty": 0.9, "terminalDynamicsPenalty": 0.8,
               "tempVarRatioMin": 0.15, "tempVarRatioMean": 0.25,
               "tempVarRatioMinIcObs": 0.12, "tempVarRatioMaxIcObs": 0.4,
               "valVariancePenalty": 0.2, "terminalVariancePenalty": 0.1, "message": "val_rmse=0.3"}
    profile = profile_of(make_app(tmp_path), registry)
    resp = dict(harness)
    metric_hooks.apply_to_response(resp, {"objective": "rmse"}, profile, None, {})
    assert {k: resp[k] for k in harness if k != "message"} == {k: v for k, v in harness.items() if k != "message"}
    assert "penalties off" not in resp["message"]

    display = dict(DISPLAY, penalties={"dynamics": False})
    app = make_app(tmp_path / "off", display)
    profile = metric_hooks.request_profile(dict(profile, appDir=str(app)), {})
    resp = dict(harness)
    metric_hooks.apply_to_response(resp, {"objective": "rmse"}, profile, None, {})
    assert resp["valDynamicsPenalty"] is None and resp["terminalDynamicsPenalty"] is None
    assert (resp["tempVarRatioMin"] is None and resp["tempVarRatioMean"] is None
            and resp["tempVarRatioMinIcObs"] is None and resp["tempVarRatioMaxIcObs"] is None)
    assert resp["valVariancePenalty"] == 0.2 and resp["terminalVariancePenalty"] == 0.1
    assert resp["valRmse"] == 0.3
    assert "penalties off by problem configuration: dynamics" in resp["message"]


def test_a_display_file_without_metrics_keeps_todays_hook():
    display = {"keys": ["valFx"]}
    assert "metrics" not in display and "penalties" not in display
    # parse() is only called for files that define either entry; without them the hook has no problem
    # metrics and responses keep every penalty (see the hook tests in test_app_dir.py).
    assert problem_metrics.parse({}).metrics == []
    assert problem_metrics.parse({}).penalties == {"dynamics": True, "variance": True}


@pytest.mark.parametrize("entry, match", [
    ({"name": "dropletError", "function": "f"}, "must start with 'val'"),
    ({"name": "valX", "function": "f", "direction": "up"}, "direction"),
    ({"name": "valX", "function": "f", "aggregate": "sum"}, "aggregate"),
    ({"name": "valX"}, "'function' must name"),
    ({"name": "valRmse", "builtin": True, "function": "f"}, "builtin metric names no function"),
    ({"name": "valX", "function": "f", "enabled": True}, "key 'enabled' was removed"),
    ({"name": "valX", "function": "f", "proposedBy": "user"}, "key 'proposedBy' was removed"),
])
def test_malformed_definitions_are_refused(entry, match):
    with pytest.raises(ValueError, match=match):
        problem_metrics.parse({"metrics": [entry]})


def test_malformed_penalties_and_missing_functions_are_refused(tmp_path, registry):
    with pytest.raises(ValueError, match="unknown penalties"):
        problem_metrics.parse({"penalties": {"spectral": False}})
    with pytest.raises(ValueError, match="must be true or false"):
        problem_metrics.parse({"penalties": {"dynamics": "off"}})
    with pytest.raises(ValueError, match="duplicate"):
        problem_metrics.parse({"metrics": [{"name": "valX", "function": "f"}, {"name": "valX", "function": "g"}]})
    display = {"metrics": [{"name": "valMissing", "function": "not_defined"}]}
    profile = profile_of(make_app(tmp_path, display), registry)
    with pytest.raises(ValueError, match="does not define"):
        metric_hooks.hook_for(profile)
    # In an evaluation the load error is a note, never a failure.
    assert "does not define" in metric_hooks.evaluate(profile, *split(movie()), ["c"])["note"]


def test_setup_check_on_known_answers(tmp_path, registry):
    profile = profile_of(make_app(tmp_path), registry)
    hook = metric_hooks.hook_for(profile)
    _, samples = split(movie())
    report = problem_metrics.check(hook.problem, hook.problem_functions, profile, samples)
    assert set(report) == {"valDropletDiameterError", "valDropletTrackError"}
    for name, r in report.items():
        assert r["ok"], (name, r)
        assert r["readings"]["identity"] == 0.0 and r["readings"]["persistence"] > 0.0


def test_metrics_check_command(tmp_path, capsys):
    from autosim_eval import cli

    app = make_app(tmp_path)
    cases = tmp_path / "cases.npz"
    np.savez(cases, data_in=np.stack([disk(cx=5.0)[None, ..., None]] * 2), data_out=np.stack([movie()] * 2))
    assert cli.main(["metrics-check", "--app-dir", str(app), "--kind", "drop", "--cases", str(cases)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["cases"] == 2 and set(out["metrics"]) == {"valDropletDiameterError", "valDropletTrackError"}
    # A metric that raises fails the check (exit 1) with the error in the report.
    display = json.loads(json.dumps(DISPLAY))
    display["metrics"].append(BROKEN)
    app = make_app(tmp_path / "b", display)
    assert cli.main(["metrics-check", "--app-dir", str(app), "--kind", "drop", "--cases", str(cases)]) == 1
    assert "RuntimeError: boom" in json.loads(capsys.readouterr().out)["metrics"]["valBroken"]["error"]
    assert cli.main(["metrics-check", "--app-dir", str(app), "--kind", "none", "--cases", str(cases)]) == 2


def test_the_seed_records_unit_and_direction_of_each_problem_metric(tmp_path, registry):
    import os
    import subprocess

    import seed_kb

    display = json.loads(json.dumps(DISPLAY))
    display.update(schema="autosim-metrics/1", primary="valRmse", updated="2026-11-14T16:10+09:00")
    display["metrics"][1].update(title="Diameter error", definition="def droplet_diameter_error(...): ...")
    app = make_app(tmp_path, display)
    reg.APPLICATIONS.append(reg.load_application(str(app), registry))
    (definitions,) = seed_kb.app_metric_definitions(reg.APPLICATIONS[-1]).values()
    assert definitions["kind"] == "drop" and definitions["penalties"] == {"dynamics": True, "variance": True}
    rows = {m["name"]: m for m in definitions["metrics"]}
    assert rows["valDropletDiameterError"]["title"] == "Diameter error"
    assert (rows["valDropletTrackError"]["unit"], rows["valDropletTrackError"]["direction"]) == ("cells", "lower")
    assert rows["valRmse"]["builtin"]
    assert all("definition" not in m for m in definitions["metrics"])  # no code in the record
    # A display file with only `keys` records nothing.
    (app / "metrics" / "drop.json").write_text(json.dumps({"keys": ["valX"]}))
    assert seed_kb.app_metric_definitions(reg.APPLICATIONS[-1]) == {}
    # End to end: the generated seed carries the record in the application's provenance.
    (app / "metrics" / "drop.json").write_text(json.dumps(display))
    env = dict(os.environ, AUTOSIM_APP_DIR=str(app), AUTOSIM_INTERNAL_SIM_LANG="python")
    out = subprocess.run([sys.executable, str(PY / "seed_kb.py")], env=env, capture_output=True, text=True,
                         check=True, timeout=300)
    (prov,) = json.loads(out.stdout)["applications"]
    assert prov["metricDefinitions"]["droplet_ds"] == definitions


def test_rmse_only_problem_still_switches_penalties(tmp_path, registry):
    display = {"metrics": [{"name": "valRmse", "builtin": True}],
               "penalties": {"variance": False}}
    profile = profile_of(make_app(tmp_path, display), registry)
    reading = metric_hooks.evaluate(profile, *split(movie()), ["c"])
    assert reading["values"] is None and reading["note"] is None
    resp = {"valRmse": 0.3, "valVariancePenalty": 0.2, "valDynamicsPenalty": 0.9, "message": ""}
    metric_hooks.apply_to_response(resp, {"objective": "rmse"}, profile, reading, {"val": split(movie())})
    assert resp["valVariancePenalty"] is None and resp["valDynamicsPenalty"] == 0.9
    assert resp["valForecastSkill"] is None and resp["valRmse"] == 0.3


def test_the_default_metric_falls_back_from_the_declared_one_to_the_objective_to_rmse(tmp_path):
    app = make_app(tmp_path)
    assert problem_metrics.default_metric(str(app), "drop", "droplet_ds") == {"metric": "valRmse", "source": "valRmse"}
    (app / "metrics" / "drop.py").write_text(METRICS + "\ndef objective(values):\n    return None, 'n/a'\n")
    assert problem_metrics.default_metric(str(app), "drop", "droplet_ds") == {"metric": "objectiveScore", "source": "objective"}
    for name in ("valDropletTrackError", "valRmse", "objectiveScore"):
        (app / "metrics" / "drop.json").write_text(json.dumps({**DISPLAY, "defaultMetric": name}))
        assert problem_metrics.default_metric(str(app), "drop", "droplet_ds") == {"metric": name, "source": "declared"}
    assert problem_metrics.default_metric("", "", "rotation") == {"metric": "valRmse", "source": "valRmse"}


def test_a_default_metric_may_name_a_goal_metric_and_nothing_else(tmp_path):
    app = make_app(tmp_path, display={**DISPLAY, "defaultMetric": "valGoalSpread"})
    with pytest.raises(ValueError, match=r"drop.json: defaultMetric 'valGoalSpread' is not a metric of dataset droplet_ds "
                                         r"\(its metrics: objectiveScore, valDropletDiameterError, valDropletTrackError, valRmse\)"):
        problem_metrics.default_metric(str(app), "drop", "droplet_ds")
    goal = app / "goals" / "droplet_ds" / "metrics"
    goal.mkdir(parents=True)
    (goal / "goal.json").write_text(json.dumps({"metrics": [{"name": "valGoalSpread", "function": "spread"}]}))
    assert problem_metrics.default_metric(str(app), "drop", "droplet_ds")["metric"] == "valGoalSpread"
    (app / "metrics" / "drop.json").write_text(json.dumps({**DISPLAY, "defaultMetric": 3}))
    with pytest.raises(ValueError, match="'defaultMetric' is one metric name"):
        problem_metrics.default_metric(str(app), "drop", "droplet_ds")
