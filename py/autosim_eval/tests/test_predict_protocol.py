"""The `predict` protocol: input and target arrays without a time axis, scored by the trusted parent.

Hermetic: builds a synthetic driven-oscillator application in a temp directory whose access code
draws examples from a known law with noise, so nothing external is read from disk. Candidates are
Python (Julia needs bubblewrap, which macOS lacks; the Julia path is exercised on Linux).
"""

from __future__ import annotations

import dataclasses
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

PY = Path(__file__).resolve().parents[2]  # py/
sys.path.insert(0, str(PY))

import dataset_registry as reg  # noqa: E402
import seed_kb  # noqa: E402
from autosim_eval.runner import run_eval  # noqa: E402

ID = "driven_oscillator_response"


@pytest.fixture(scope="module")
def predict_app(tmp_path_factory) -> Path:
    app = tmp_path_factory.mktemp("predict_app")
    (app / "access").mkdir()
    (app / "descriptions").mkdir()
    (app / "metrics").mkdir()
    (app / "__init__.py").write_text(
        'NAME = "predict-example"\n\n'
        'def problems(registry):\n'
        '    yield registry.ProblemSpec(\n'
        f'        problem_id={ID!r},\n'
        f'        well_dataset_name={ID!r},\n'
        '        protocol="predict",\n'
        '        entry_function="predict",\n'
        '        input_names=["x"],\n'
        '        output_names=["y"],\n'
        f'        access_file="access/{ID}.py",\n'
        '        physics_tags=["synthetic", "oscillator", "resonance", "regression"],\n'
        '        metric_kind="oscillator",\n'
        '        display_name="Example: driven damped oscillator response",\n'
        '    )\n'
    )
    (app / "access" / f"{ID}.py").write_text(
        'import os\nimport numpy as np\n'
        'N_EXAMPLES = {"train": 256, "val": 128, "test": 128}\n'
        '_SPLIT_OFFSET = {"train": 0, "val": 1, "test": 2}\n'
        'def _law(omega, zeta):\n'
        '    amplitude = 1.0 / np.sqrt((1.0 - omega**2) ** 2 + (2.0 * zeta * omega) ** 2)\n'
        '    phase = np.arctan2(2.0 * zeta * omega, 1.0 - omega**2)\n'
        '    return amplitude, phase\n'
        'def _split(name, seed):\n'
        '    rng = np.random.default_rng(1000 * seed + _SPLIT_OFFSET[name])\n'
        '    n = N_EXAMPLES[name]\n'
        '    omega = rng.uniform(0.1, 3.0, size=n)\n'
        '    zeta = np.exp(rng.uniform(np.log(0.05), np.log(1.0), size=n))\n'
        '    amplitude, phase = _law(omega, zeta)\n'
        '    amplitude = amplitude * (1.0 + 0.02 * rng.standard_normal(n))\n'
        '    phase = phase + 0.02 * rng.standard_normal(n)\n'
        '    return [{"inputs": {"x": np.array([omega[i], zeta[i]])}, "targets": {"y": np.array([amplitude[i], phase[i]])}} for i in range(n)]\n'
        'def load_samples():\n'
        '    seed = int(os.environ.get("AUTOSIM_INTERNAL_EVAL_SEED", "0"))\n'
        '    wanted = [s for s in os.environ.get("AUTOSIM_INTERNAL_EVAL_SPLITS", "train,val,test").split(",") if s]\n'
        '    return {name: _split(name, seed) for name in N_EXAMPLES if name in wanted or name == "val"}\n'
    )
    (app / "descriptions" / f"{ID}.md").write_text(
        "Steady-state response of a driven, damped linear oscillator.\n"
    )
    (app / "metrics" / "oscillator.json").write_text(json.dumps({
        "metrics": [
            {"name": "valRmse", "builtin": True, "direction": "lower", "unit": "mixed",
             "description": "Root mean square error over both outputs and all validation examples"},
            {"name": "valGainRelError", "direction": "lower", "unit": "fraction",
             "title": "gain relative error",
             "description": "Absolute relative error of the amplitude gain, mean over validation examples",
             "function": "gain_relative_error", "aggregate": "mean"},
            {"name": "valPhaseError", "direction": "lower", "unit": "rad",
             "title": "phase error",
             "description": "Absolute error of the phase lag, median over validation examples",
             "function": "phase_error", "aggregate": "median"},
        ]
    }))
    (app / "metrics" / "oscillator.py").write_text(
        'import math\n'
        'def gain_relative_error(pred, truth, sample, profile):\n'
        '    if truth[0] == 0:\n'
        '        return None\n'
        '    return abs(float(pred[0]) - float(truth[0])) / abs(float(truth[0]))\n'
        'def phase_error(pred, truth, sample, profile):\n'
        '    d = float(pred[1]) - float(truth[1])\n'
        '    return abs(math.atan2(math.sin(d), math.cos(d)))\n'
    )
    return app


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for k in ("AUTOSIM_INTERNAL_EVAL_SEED", "AUTOSIM_INTERNAL_EVAL_SPLITS", "AUTOSIM_INTERNAL_RP_HORIZON"):
        monkeypatch.delenv(k, raising=False)
    yield
    for k in ("AUTOSIM_INTERNAL_EVAL_SEED", "AUTOSIM_INTERNAL_EVAL_SPLITS", "AUTOSIM_INTERNAL_RP_HORIZON"):
        os.environ.pop(k, None)


@pytest.fixture()
def spec(monkeypatch, predict_app):
    registry: dict = {}
    reg.load_application(str(predict_app), registry)
    s = registry[ID]
    monkeypatch.setitem(reg.BUILTIN, ID, s)
    return s


def _request(spec, run_code: str, **over):
    req = {
        "simulationId": "t", "datasetId": ID, "runCode": run_code, "language": "python",
        "accessCode": seed_kb.predict_access(spec), "comparisonCode": "",
        "fieldNames": list(spec.output_names), "splits": ["train", "val"], "fit": True,
        "protocol": spec.protocol_record(),
    }
    req.update(over)
    return req


EXACT = """
import numpy as np
def predict(x):
    omega, zeta = x[:, 0], x[:, 1]
    amplitude = 1.0 / np.sqrt((1.0 - omega**2) ** 2 + (2.0 * zeta * omega) ** 2)
    phase = np.arctan2(2.0 * zeta * omega, 1.0 - omega**2)
    return np.stack([amplitude, phase], axis=1)
"""

WRONG_SHAPE = """
import numpy as np
def predict(x):
    return np.zeros((x.shape[0], 3))
"""

NON_FINITE = """
import numpy as np
def predict(x):
    y = np.ones((x.shape[0], 2))
    y[0, 0] = np.nan
    return y
"""

FITTED = """
import numpy as np
_coef = {}
def fit(train):
    x, y = train["inputs"]["x"], train["targets"]["y"]
    _coef["mean"] = y.mean(axis=0)
    return {"n": int(x.shape[0])}
def predict(x):
    return np.broadcast_to(_coef["mean"], (x.shape[0], 2)).copy()
"""


def test_registry_records_the_declared_protocol(spec):
    assert spec.protocol_record() == {"kind": "predict", "entry": "predict", "inputs": ["x"], "outputs": ["y"]}
    # Every built-in dataset keeps the rollout protocol and records none.
    assert all(s.protocol_record() is None for k, s in reg.BUILTIN.items() if k != ID)


def test_unknown_or_incomplete_protocol_is_refused():
    with pytest.raises(ValueError, match="unknown protocol"):
        reg.ProblemSpec(problem_id="p", well_dataset_name="p", protocol="graph").protocol_record()
    with pytest.raises(ValueError, match="input_names is empty"):
        reg.ProblemSpec(problem_id="p", well_dataset_name="p", protocol="predict",
                        output_names=["y"], access_file="a.py").protocol_record()
    with pytest.raises(ValueError, match="entry_function"):
        reg.ProblemSpec(problem_id="p", well_dataset_name="p", protocol="predict", entry_function="rollout",
                        input_names=["x"], output_names=["y"], access_file="a.py").protocol_record()


def test_application_with_a_missing_access_file_is_refused(tmp_path):
    (tmp_path / "__init__.py").write_text(
        "NAME = 'broken'\n"
        "def problems(registry):\n"
        "    yield registry.ProblemSpec(problem_id='broken_predict', well_dataset_name='b', protocol='predict',\n"
        "        input_names=['x'], output_names=['y'], access_file='missing.py')\n")
    with pytest.raises(ValueError, match="access_file"):
        reg.load_application(str(tmp_path), {})


def test_correct_program_is_scored_without_rollout_fields(spec):
    resp = run_eval(_request(spec, EXACT))
    assert resp["protocol"] == "predict"
    assert resp["ran"] and resp["shapeOk"] and resp["finite"]
    # The targets carry noise, so the exact law scores near the noise level, not zero.
    assert 0 < resp["valRmse"] < 0.2
    assert resp["objectiveScore"] == resp["valRmse"]
    assert resp["trainRmse"] is not None
    assert resp["valRmsePerChannel"].keys() == {"y"}
    assert resp["predictExamples"] == {"train": 256, "val": 128}
    # No rollout facet is computed; the rollout checks are recorded as not applicable.
    assert resp.get("tempVarRatioMin") is None and resp.get("valDynamicsPenalty") is None
    assert resp["rolloutHorizon"] == 0
    assert "amplitude band" in resp["notApplicable"] and "dynamics gate" in resp["notApplicable"]
    # Problem-defined metrics of the display file, per validation example.
    skill = resp["valForecastSkill"]
    assert set(skill) == {"valGainRelError", "valPhaseError"}
    assert 0 < skill["valGainRelError"] < 0.05 and 0 < skill["valPhaseError"] < 0.05


def test_wrong_shape_program_fails_the_shape_check(spec):
    resp = run_eval(_request(spec, WRONG_SHAPE))
    assert resp["ran"] and not resp["shapeOk"]
    assert resp["valRmse"] is None
    assert "expected [128, 2]" in resp["message"] or "expected [256, 2]" in resp["message"]


def test_non_finite_program_is_not_finite(spec):
    resp = run_eval(_request(spec, NON_FINITE))
    assert resp["ran"] and resp["shapeOk"] and not resp["finite"]
    assert resp["valRmse"] is None
    assert "non-finite" in resp["message"]


def test_missing_or_misnamed_entry_function(spec):
    resp = run_eval(_request(spec, "def rollout(initial_window, scalars, dt, n_steps):\n    return 0\n"))
    assert not resp["ran"] and "predict" in resp["message"]
    custom = dataclasses.replace(spec, entry_function="response")
    resp = run_eval(_request(custom, EXACT.replace("def predict", "def response")))
    assert resp["shapeOk"] and resp["finite"] and resp["valRmse"] < 0.2


def test_fit_receives_train_inputs_and_targets(spec):
    resp = run_eval(_request(spec, FITTED))
    assert resp["fitExecuted"] and resp["fitDefined"] and resp["fitStaged"]
    assert '"n": 256' in resp["findings"]
    assert resp["finite"] and resp["valRmse"] is not None
    # Without fitting, the train split is not staged and fit() does not run.
    resp = run_eval(_request(spec, FITTED, fit=False))
    assert not resp["fitExecuted"]


def test_train_mean_control_scores_without_a_candidate(spec):
    control = run_eval(_request(spec, "", control="train_mean", splits=["val"]))
    exact = run_eval(_request(spec, EXACT))
    assert control["finite"] and control["valRmse"] is not None
    assert control["valRmse"] > 3 * exact["valRmse"]


def test_missing_validation_split_is_an_error_never_aliased_to_train(spec):
    access = seed_kb.predict_access(spec) + (
        "\n_load = load_samples\n"
        "def load_samples():\n"
        "    d = _load()\n"
        "    d.pop('val', None)\n"
        "    return d\n")
    resp = run_eval(_request(spec, EXACT, accessCode=access))
    assert not resp["ran"] and "'val' split" in resp["message"]


def test_undeclared_example_names_are_refused(spec):
    access = seed_kb.predict_access(spec).replace('{"x": np.array', '{"z": np.array')
    resp = run_eval(_request(spec, EXACT, accessCode=access))
    assert not resp["ran"] and "declared" in resp["message"]


def test_several_inputs_and_outputs_use_dictionaries(spec):
    two = dataclasses.replace(spec, input_names=["omega", "zeta"], output_names=["gain", "phase"])
    access = seed_kb.predict_access(two) + (
        "\n_load = load_samples\n"
        "def load_samples():\n"
        "    out = {}\n"
        "    for k, ex in _load().items():\n"
        "        out[k] = [{'inputs': {'omega': e['inputs']['x'][0], 'zeta': e['inputs']['x'][1]},\n"
        "                   'targets': {'gain': e['targets']['y'][0], 'phase': e['targets']['y'][1]}}\n"
        "                  for e in ex]\n"
        "    return out\n")
    code = """
import numpy as np
def predict(inputs):
    w, z = inputs["omega"], inputs["zeta"]
    return {"gain": 1.0 / np.sqrt((1 - w**2) ** 2 + (2 * z * w) ** 2),
            "phase": np.arctan2(2 * z * w, 1 - w**2)}
"""
    resp = run_eval(_request(two, code, accessCode=access, protocol=two.protocol_record()))
    assert resp["shapeOk"] and resp["finite"], resp["message"]
    assert set(resp["valRmsePerChannel"]) == {"gain", "phase"}
    # Per-output metrics functions receive dictionaries when there are several outputs; the example's
    # functions index arrays, so they fail and report a note without failing the evaluation.
    assert "metric valGainRelError failed" in resp["message"]


def test_rollout_request_is_unchanged_by_the_protocol_dispatch():
    access = (PY / "autosim_eval" / "seed" / "synthetic_rotation_access.py").read_text()
    comparison = (PY / "autosim_eval" / "seed" / "rollout_rmse.py").read_text()
    code = (PY / "autosim_eval" / "seed" / "synthetic_rotation_access.py").parent
    rotation = "\n".join([
        "import numpy as np",
        "def rollout(initial_window, scalars, dt, n_steps):",
        "    w = np.asarray(initial_window)",
        "    theta = float(scalars[0]) * dt",
        "    c, s = np.cos(theta), np.sin(theta)",
        "    last = w[-1].copy()",
        "    out = []",
        "    for _ in range(int(n_steps)):",
        "        re, im = last[..., 0], last[..., 1]",
        "        last = np.stack([c * re - s * im, s * re + c * im], axis=-1)",
        "        out.append(last)",
        "    return np.stack(out)",
    ])
    base = {"simulationId": "r", "datasetId": "rotation", "runCode": rotation, "language": "python",
            "accessCode": access, "comparisonCode": comparison, "fieldNames": ["re", "im"],
            "splits": ["val"], "fit": False}
    legacy = run_eval(dict(base))
    explicit = run_eval(dict(base, protocol={"kind": "rollout"}))
    assert code.exists()
    assert "protocol" not in legacy
    assert legacy["valRmse"] == explicit["valRmse"]
    assert legacy["rolloutHorizon"] > 0


def test_normalized_rmse_is_rmse_over_training_std(spec):
    resp = run_eval(_request(spec, EXACT, splits=["val"]))
    # The training split is loaded by the parent for the scale even when only val is requested.
    assert "train" not in resp["predictExamples"]
    access = seed_kb.predict_access(spec)
    import json as _json  # noqa: PLC0415
    from autosim_eval import predict_eval  # noqa: PLC0415

    train = predict_eval.train_examples(access, spec.protocol_record(), 10_000)
    std = float(np.std(train["targets"]["y"]))
    assert resp["valNormalizedRmse"] == pytest.approx(resp["valRmsePerChannel"]["y"] / std)
    assert _json.dumps(resp)  # serializable


GOAL_PY = """
import numpy as np
def gain_abs(pred, truth, sample, profile):
    return abs(float(pred["gain"]) - float(truth["gain"]))
def both_names(pred, truth, sample, profile):
    return float(sorted(pred) == ["gain", "phase"])
"""

GOAL_JSON = {
    "schema": "autosim-metrics/1",
    "metrics": [
        {"name": "valGoalGainAbs", "direction": "lower", "function": "gain_abs"},
        {"name": "valGoalNames", "direction": "higher", "function": "both_names"},
    ],
}


def _two_outputs(spec):
    two = dataclasses.replace(spec, input_names=["omega", "zeta"], output_names=["gain", "phase"])
    access = seed_kb.predict_access(two) + (
        "\n_load = load_samples\n"
        "def load_samples():\n"
        "    out = {}\n"
        "    for k, ex in _load().items():\n"
        "        out[k] = [{'inputs': {'omega': e['inputs']['x'][0], 'zeta': e['inputs']['x'][1]},\n"
        "                   'targets': {'gain': e['targets']['y'][0], 'phase': e['targets']['y'][1]}}\n"
        "                  for e in ex]\n"
        "    return out\n")
    code = """
import numpy as np
def predict(inputs):
    w, z = inputs["omega"], inputs["zeta"]
    return {"gain": 1.0 / np.sqrt((1 - w**2) ** 2 + (2 * z * w) ** 2),
            "phase": np.arctan2(2 * z * w, 1 - w**2)}
"""
    return two, access, code


def test_goal_metrics_under_predict_receive_named_outputs(spec, tmp_path, monkeypatch):
    import json as _json  # noqa: PLC0415

    two, access, code = _two_outputs(spec)
    d = tmp_path / ID / "metrics"
    d.mkdir(parents=True)
    (d / "goal.json").write_text(_json.dumps(GOAL_JSON))
    (d / "goal.py").write_text(GOAL_PY)
    (tmp_path / ID / "goal.json").write_text(_json.dumps({"schema": "autosim-goal/1", "question": "q"}))
    monkeypatch.setenv("AUTOSIM_INTERNAL_PROBLEM_ROOT", str(tmp_path))
    resp = run_eval(_request(two, code, accessCode=access, protocol=two.protocol_record()))
    skill = resp["valForecastSkill"]
    assert "valGoalNames" in skill, resp["message"]
    assert skill["valGoalNames"] == 1.0
    assert 0 <= skill["valGoalGainAbs"] < 0.2
    # Without the problem root the goal metrics are absent.
    monkeypatch.delenv("AUTOSIM_INTERNAL_PROBLEM_ROOT")
    resp = run_eval(_request(two, code, accessCode=access, protocol=two.protocol_record()))
    assert "valGoalNames" not in (resp.get("valForecastSkill") or {})


def test_predict_setup_check_of_metrics(spec):
    from autosim_eval import metric_hooks as mh  # noqa: PLC0415
    from autosim_eval import predict_eval  # noqa: PLC0415

    hook = mh.hook_for(spec.metric_profile())
    train = predict_eval.train_examples(seed_kb.predict_access(spec), spec.protocol_record(), 16)
    assert train["n"] == 16
    report = predict_eval.check_metrics(hook.problem.computed(), hook.problem_functions, {}, train, ["y"])
    for name in ("valGainRelError", "valPhaseError"):
        r = report[name]
        assert r["ok"] and r["separatesTruth"], r
        assert r["readings"]["identity"] == 0.0
        assert r["readings"]["trainMean"] > 0.0


def test_split_level_skill_metrics_under_predict(spec, predict_app, tmp_path, monkeypatch):
    """A metric hook's `skill_metrics` runs once per validation split under predict (a correlation
    across examples), beside the per-example problem metrics."""
    import json as _json  # noqa: PLC0415
    import shutil  # noqa: PLC0415

    app = tmp_path / "app"
    shutil.copytree(predict_app, app)
    (app / "metrics" / "oscillator.py").write_text((predict_app / "metrics" / "oscillator.py").read_text() + '''

import numpy as np


def skill_metrics(profile, rolled, samples, field_names):
    pred = np.stack([r["preds"][0] for r in rolled])
    truth = np.stack([s["targets"]["y"][0] for s in samples])
    return {"valGainCorr": float(np.corrcoef(pred, truth)[0, 1]), "valCases": len(rolled)}, None


def objective(values):
    return 1.0 - values["valGainCorr"], None
''')
    display = _json.loads((predict_app / "metrics" / "oscillator.json").read_text())
    display["keys"] = ["valGainCorr"]
    (app / "metrics" / "oscillator.json").write_text(_json.dumps(display))
    s = dataclasses.replace(spec, app_dir=str(app))
    monkeypatch.setitem(reg.BUILTIN, ID, s)
    resp = run_eval(_request(s, EXACT, objective="application"))
    skill = resp["valForecastSkill"]
    assert 0.9 < skill["valGainCorr"] <= 1.0
    assert skill["valGainRelError"] > 0  # per-example metrics still computed
    assert resp["objectiveScore"] == pytest.approx(1.0 - skill["valGainCorr"])


def test_training_summary_for_setup_agents(spec):
    import json as _json  # noqa: PLC0415
    from autosim_eval import predict_eval  # noqa: PLC0415

    summary = predict_eval.summarize_train(seed_kb.predict_access(spec), spec.protocol_record(), max_examples=2)
    assert summary["examples"] == 256
    assert summary["inputs"]["x"]["shape"] == [2] and summary["targets"]["y"]["shape"] == [2]
    assert 0.05 <= summary["inputs"]["x"]["min"] and summary["inputs"]["x"]["max"] <= 3.0
    assert len(summary["first"]) == 2 and len(summary["first"][0]["targets"]["y"]["values"]) == 2
    assert _json.dumps(summary)


SCALED = """
import numpy as np
_p = {"a": 1.0}
def _law(x):
    w, z = x[:, 0], x[:, 1]
    return np.stack([1.0 / np.sqrt((1 - w**2) ** 2 + (2 * z * w) ** 2), np.arctan2(2 * z * w, 1 - w**2)], axis=1)
def fit(train):
    x, y = train["inputs"]["x"], train["targets"]["y"]
    g = _law(x)[:, 0]
    _p["a"] = float(np.dot(g, y[:, 0]) / np.dot(g, g))
    return f"a={_p['a']:.4f}"
def parameters():
    return {"a": _p["a"]}
def predict(x):
    y = _law(x)
    y[:, 0] *= _p["a"]
    return y
"""


def test_refit_mode_fits_once_per_declared_split(spec, predict_app, tmp_path, monkeypatch):
    """One program fitted on an earlier and a later period: two fresh fits, their parameters and
    validation scores, and the hook's comparison of the two."""
    import json as _json  # noqa: PLC0415
    import shutil  # noqa: PLC0415

    app = tmp_path / "app"
    shutil.copytree(predict_app, app)
    (app / "metrics" / "oscillator.py").write_text((predict_app / "metrics" / "oscillator.py").read_text() + '''


def refit_metrics(refits, profile):
    a1 = refits["train_p1"]["parameters"]["a"]
    a2 = refits["train_p2"]["parameters"]["a"]
    return {"valRefitGainScaleChange": a2 - a1, "notValid": 1.0}, "compared"
''')
    s = dataclasses.replace(spec, app_dir=str(app), refit_splits=["train_p1", "train_p2"])
    monkeypatch.setitem(reg.BUILTIN, ID, s)
    assert s.protocol_record()["refitSplits"] == ["train_p1", "train_p2"]
    # Period 2 has a 1.5 times larger gain (a regime change); the access code returns both periods.
    access = seed_kb.predict_access(s) + (
        "\n_load = load_samples\n"
        "def load_samples():\n"
        "    d = _load()\n"
        "    tr = d['train']\n"
        "    d['train_p1'] = tr[:128]\n"
        "    d['train_p2'] = [{'inputs': e['inputs'], 'targets': {'y': e['targets']['y'] * [1.5, 1.0]}} for e in tr[128:]]\n"
        "    return d\n")
    resp = run_eval(_request(s, SCALED, accessCode=access, refit=True, splits=["val"]))
    assert resp["protocol"] == "predict" and resp["shapeOk"] and resp["finite"], resp["message"]
    r1, r2 = resp["refits"]["train_p1"], resp["refits"]["train_p2"]
    assert r1["examples"] == 128 and r2["examples"] == 128 and r1["fitExecuted"] and r2["fitExecuted"]
    assert r1["parameters"]["a"] == pytest.approx(1.0, abs=0.02)
    assert r2["parameters"]["a"] == pytest.approx(1.5, abs=0.03)
    assert r1["targetsSha256"] != r2["targetsSha256"]
    assert r1["valRmse"] < r2["valRmse"]  # validation keeps the period-1 gain
    assert "valGainRelError" in r1["metrics"]
    assert resp["refitMetrics"] == {"valRefitGainScaleChange": pytest.approx(0.5, abs=0.04)}
    assert "must start with 'val'" in resp["message"]
    # A protocol without refit splits refuses the refit request.
    plain = run_eval(_request(spec, SCALED, refit=True))
    assert "declares no refitSplits" in plain["message"]


def test_refit_splits_are_validated():
    with pytest.raises(ValueError, match="refit_splits"):
        reg.ProblemSpec(problem_id="p", well_dataset_name="p", protocol="predict", input_names=["x"],
                        output_names=["y"], access_file="a.py", refit_splits=["val"]).protocol_record()


def test_split_level_goal_metric_under_predict(spec, tmp_path, monkeypatch):
    """A goal metric whose function is `skill_metrics` gets one call over the validation split with
    predict-shaped records; per-case goal metrics keep their per-example call."""
    import json as _json  # noqa: PLC0415

    d = tmp_path / ID / "metrics"
    d.mkdir(parents=True)
    (tmp_path / ID / "goal.json").write_text(_json.dumps({"schema": "autosim-goal/1", "question": "q"}))
    (d / "goal.json").write_text(_json.dumps({"schema": "autosim-metrics/1", "metrics": [
        {"name": "valGoalGainCorr", "direction": "higher", "function": "skill_metrics"},
        {"name": "valGoalCaseAbs", "direction": "lower", "function": "case_abs"},
    ]}))
    (d / "goal.py").write_text('''
import numpy as np
def skill_metrics(profile, rolled, samples, field_names):
    p = np.array([r["preds"][0] for r in rolled]); t = np.array([s["targets"]["y"][0] for s in samples])
    return {"valGoalGainCorr": float(np.corrcoef(p, t)[0, 1])}, None
def case_abs(pred, truth, sample, profile):
    return abs(float(pred[0]) - float(truth[0]))
''')
    monkeypatch.setenv("AUTOSIM_INTERNAL_PROBLEM_ROOT", str(tmp_path))
    resp = run_eval(_request(spec, EXACT))
    skill = resp["valForecastSkill"]
    assert 0.9 < skill["valGoalGainCorr"] <= 1.0, resp["message"]
    assert 0 <= skill["valGoalCaseAbs"] < 0.2


def test_primary_metric_is_the_objective_under_predict(spec, predict_app, tmp_path, monkeypatch):
    """A predict problem names its score: the display file's `primary` metric becomes objectiveScore
    (negated for a `higher` metric) without a run flag; RMSE stays reported."""
    import json as _json  # noqa: PLC0415
    import shutil  # noqa: PLC0415

    app = tmp_path / "app"
    shutil.copytree(predict_app, app)
    display = _json.loads((predict_app / "metrics" / "oscillator.json").read_text())
    for primary, sign in (("valPhaseError", 1.0), ("valGainScore", -1.0)):
        if primary == "valGainScore":
            display["metrics"].append({"name": "valGainScore", "direction": "higher",
                                       "function": "gain_score"})
            (app / "metrics" / "oscillator.py").write_text(
                (predict_app / "metrics" / "oscillator.py").read_text()
                + "\n\ndef gain_score(pred, truth, sample, profile):\n    return 1.0 - abs(float(pred[0]) - float(truth[0]))\n")
        display["primary"] = primary
        (app / "metrics" / "oscillator.json").write_text(_json.dumps(display))
        s = dataclasses.replace(spec, app_dir=str(app))
        monkeypatch.setitem(reg.BUILTIN, ID, s)
        resp = run_eval(_request(s, EXACT))
        assert resp["objectiveScore"] == pytest.approx(sign * resp["valForecastSkill"][primary]), resp["message"]
        assert resp["valRmse"] is not None and resp["objectiveScore"] != resp["valRmse"]


def test_a_worker_failure_of_the_primary_metric_is_reported_as_affecting_the_objective(spec, predict_app, tmp_path, monkeypatch):
    """The metric worker fails (here: exits without a result): the primary metric has no value, and the
    response says so in `metricWorkerFailure` with `primaryAffected`, apart from the objective."""
    import json as _json  # noqa: PLC0415
    import shutil  # noqa: PLC0415

    from autosim_eval import metric_sandbox  # noqa: PLC0415

    app = tmp_path / "app"
    shutil.copytree(predict_app, app)
    display = _json.loads((predict_app / "metrics" / "oscillator.json").read_text())
    display["primary"] = "valPhaseError"
    (app / "metrics" / "oscillator.json").write_text(_json.dumps(display))
    s = dataclasses.replace(spec, app_dir=str(app))
    monkeypatch.setitem(reg.BUILTIN, ID, s)
    monkeypatch.setenv(metric_sandbox.MODE_ENV, "unconfined")
    monkeypatch.setattr(metric_sandbox, "_argv", lambda scratch, mode, module: ["sh", "-c", "exit 3"])
    resp = run_eval(_request(s, EXACT))
    failure = resp["metricWorkerFailure"]
    assert failure["primaryAffected"] is True and "valPhaseError" in failure["metrics"], resp["message"]
    assert resp["valForecastSkill"]["valPhaseError"] is None


def test_refit_cross_period_scoring(spec, tmp_path, monkeypatch):
    """Each period's fit is also scored on the other period's held-out examples (refit_scoring); the
    child receives those inputs only, the parent scores them."""
    s = dataclasses.replace(spec, refit_splits=["train_p1", "train_p2"],
                            refit_scoring={"train_p1": ["val_p2"], "train_p2": ["val_p1"]})
    monkeypatch.setitem(reg.BUILTIN, ID, s)
    assert s.protocol_record()["refitScoring"] == {"train_p1": ["val_p2"], "train_p2": ["val_p1"]}
    access = seed_kb.predict_access(s) + (
        "\n_load = load_samples\n"
        "def load_samples():\n"
        "    d = _load()\n"
        "    tr, va = d['train'], d['val']\n"
        "    scale = lambda ex: [{'inputs': e['inputs'], 'targets': {'y': e['targets']['y'] * [1.5, 1.0]}} for e in ex]\n"
        "    d['train_p1'] = tr[:128]\n"
        "    d['train_p2'] = scale(tr[128:])\n"
        "    d['val_p1'] = va[:64]\n"
        "    d['val_p2'] = scale(va[64:])\n"
        "    return d\n")
    resp = run_eval(_request(s, SCALED, accessCode=access, refit=True, splits=["val"]))
    assert resp["shapeOk"], resp["message"]
    p1, p2 = resp["refits"]["train_p1"], resp["refits"]["train_p2"]
    h12, h21 = p1["heldOut"]["val_p2"], p2["heldOut"]["val_p1"]
    assert h12["examples"] == 64 and h21["examples"] == 64 and h12["finite"] and h21["finite"]
    # A fit scored on the other period misses its gain: both cross scores exceed the in-period val score.
    assert h12["rmse"] > p1["valRmse"] and h21["rmse"] > 0.1
    assert "valGainRelError" in h12["metrics"] and h12["normalizedRmse"] is not None


def test_refit_child_receives_held_out_inputs_only(tmp_path):
    from autosim_eval import predict_eval  # noqa: PLC0415

    split = {"n": 2, "inputs": {"x": np.zeros((2, 2))}, "targets": {"y": np.ones((2, 2))}, "examples": []}
    predict_eval._write_request(str(tmp_path), {"train": split, "val": split, "val_p2": split},
                              {"entry": "predict", "inputs": ["x"], "outputs": ["y"]}, True)
    z = np.load(tmp_path / "predict_request.npz")
    assert sorted(z.files) == ["train__in__x", "val__in__x", "val_p2__in__x"]
    t = np.load(tmp_path / "predict_train.npz")
    assert sorted(t.files) == ["in__x", "out__y"]


def test_refit_scoring_is_validated():
    base = dict(problem_id="p", well_dataset_name="p", protocol="predict", input_names=["x"],
                output_names=["y"], access_file="a.py", refit_splits=["p1"])
    with pytest.raises(ValueError, match="not one of refit_splits"):
        reg.ProblemSpec(**base, refit_scoring={"p2": ["v"]}).protocol_record()
    with pytest.raises(ValueError, match="refit_scoring"):
        reg.ProblemSpec(**base, refit_scoring={"p1": ["test"]}).protocol_record()


def test_predict_observation_tools(spec):
    """profile, binned and residual on training examples only; autosim.observation/v1 shape."""
    import json as _json  # noqa: PLC0415
    from autosim_eval.predict_observe import observe_predict  # noqa: PLC0415

    base = {"datasetId": ID, "accessCode": seed_kb.predict_access(spec), "protocol": spec.protocol_record(),
            "scope": "train"}
    prof = observe_predict({**base, "toolName": "profile"})
    assert prof["status"] == "complete" and prof["protocol"] == "autosim.observation/v1"
    m = prof["measurements"]
    assert m["examples"] == 256 and m["targets"]["y"]["shape"] == [2]
    assert m["correlation"]["inputComponents"] == ["x[0]", "x[1]"]
    # The gain (y[0]) falls with damping (x[1]): negative correlation.
    assert m["correlation"]["rows"][1]["y[0]"] < 0
    binned = observe_predict({**base, "toolName": "binned", "input": "x", "component": 0, "bins": 6})
    assert binned["status"] == "complete" and sum(b["count"] for b in binned["measurements"]["bins"]) == 256
    res = observe_predict({**base, "toolName": "residual", "runCode": EXACT, "language": "python",
                         "simulationId": "s", "input": "x", "component": 0, "bins": 4})
    assert res["status"] == "complete", res["summary"]
    assert 0 < res["measurements"]["trainRmse"] < 0.1
    assert all("residualRmse" in b for b in res["measurements"]["bins"] if b["count"])
    bad = observe_predict({**base, "toolName": "residual", "runCode": WRONG_SHAPE, "language": "python"})
    assert bad["status"] == "failed"
    held = observe_predict({**base, "toolName": "profile", "scope": "val"})
    assert held["status"] == "failed"
    assert _json.dumps(prof) and _json.dumps(res)


PROBABILISTIC = EXACT.replace("    return np.stack([amplitude, phase], axis=1)\n",
                              "    y = np.stack([amplitude, phase], axis=1)\n"
                              "    return {'y': y, 'y_sd': 0.02 * np.abs(y) + 0.02}\n")


def test_unscored_extra_outputs_reach_the_metrics_only(spec, predict_app, tmp_path, monkeypatch):
    """An extra output (a predictive standard deviation) is shape-checked, not scored by RMSE, and
    read by a problem metric (a Gaussian CRPS) and by the setup check."""
    import json as _json  # noqa: PLC0415
    import shutil  # noqa: PLC0415
    from autosim_eval import metric_hooks as mh  # noqa: PLC0415
    from autosim_eval import predict_eval  # noqa: PLC0415

    app = tmp_path / "app"
    shutil.copytree(predict_app, app)
    (app / "metrics" / "oscillator.py").write_text((predict_app / "metrics" / "oscillator.py").read_text() + '''

import numpy as np
from math import erf, exp, pi, sqrt


def crps(pred, truth, sample, profile):
    mu, sd, y = pred["y"], pred["y_sd"], truth["y"]
    out = []
    for m, s, t in zip(mu, sd, y):
        z = (t - m) / s
        cdf = 0.5 * (1 + erf(z / sqrt(2)))
        pdf = exp(-z * z / 2) / sqrt(2 * pi)
        out.append(s * (z * (2 * cdf - 1) + 2 * pdf - 1 / sqrt(pi)))
    return float(np.mean(out))
''')
    display = _json.loads((predict_app / "metrics" / "oscillator.json").read_text())
    display["metrics"] = [{"name": "valCrps", "direction": "lower", "function": "crps"}]
    (app / "metrics" / "oscillator.json").write_text(_json.dumps(display))
    s = dataclasses.replace(spec, app_dir=str(app), extra_outputs={"y_sd": "y"})
    monkeypatch.setitem(reg.BUILTIN, ID, s)
    assert s.protocol_record()["extraOutputs"] == {"y_sd": "y"}
    resp = run_eval(_request(s, PROBABILISTIC))
    assert resp["shapeOk"] and resp["finite"], resp["message"]
    exact = run_eval(_request(spec, EXACT))
    assert resp["valRmse"] == pytest.approx(exact["valRmse"])  # the extra output is not scored
    assert 0 < resp["valForecastSkill"]["valCrps"] < 0.05
    # Missing extra output: a shape failure.
    missing = run_eval(_request(s, EXACT))
    assert not missing["shapeOk"] and "must return a dictionary" in missing["message"]
    # The setup check gives the extra output the training standard deviation of its reference target.
    hook = mh.hook_for(s.metric_profile())
    train = predict_eval.train_examples(seed_kb.predict_access(s), s.protocol_record(), 16)
    report = predict_eval.check_metrics(hook.problem.computed(), hook.problem_functions, {}, train, ["y"],
                                      extra_outputs={"y_sd": "y"})
    assert report["valCrps"]["finite"] and report["valCrps"]["separatesTruth"]
    # The train-mean startup control predicts the extra output too (the training standard deviation
    # of its reference target), so the CRPS metric and a hook reading it score the control.
    control = run_eval(dict(_request(s, ""), control="train_mean"))
    assert control["valRmse"] is not None, control["message"]
    assert control["valForecastSkill"]["valCrps"] > resp["valForecastSkill"]["valCrps"]
    with pytest.raises(ValueError, match="extra output"):
        dataclasses.replace(spec, extra_outputs={"y_sd": "z"}).protocol_record()


def test_predict_result_archive_is_staged(spec, tmp_path):
    """When dumpRollout is set on a predict eval, predictions and targets are staged cleanly."""
    path = tmp_path / "rollout.npz"
    resp = run_eval(_request(spec, EXACT, dumpRollout=str(path)))
    assert resp["shapeOk"] and path.is_file()
    with np.load(path, allow_pickle=True) as art:
        assert int(art["predict_format"]) == 1 and int(art["n_examples"]) == 128 and int(art["n_samples"]) == 8
        assert art["all_pred__y"].shape == (128, 2) and art["case_input__x"].shape == (8, 2)
        assert art["all_input__x"].shape == (128, 2)


def test_predict_result_archive_skips_oversized_all_input(spec, tmp_path):
    """Large 2D inputs stay in case_input__* without bloating the staged npz with all_input__*."""
    from autosim_eval import predict_eval  # noqa: PLC0415

    path = tmp_path / "big.npz"
    proto = {"inputs": ["field"], "outputs": ["out"]}
    split = {
        "n": 64,
        "inputs": {"field": np.zeros((64, 128, 128), dtype=np.float32)},
        "targets": {"out": np.zeros((64, 128, 128), dtype=np.float32)},
    }
    predict_eval.stage_predict_artifact(str(path), {"simulationId": "s1", "datasetId": "d1"}, {"valRmse": 0.1},
                                        proto, split, {"out": np.zeros((64, 128, 128), dtype=np.float32)})
    with np.load(path, allow_pickle=True) as art:
        assert "case_input__field" in art.files and art["case_input__field"].shape == (8, 128, 128)
        assert "all_input__field" not in art.files
