"""Goal metrics: the domain metrics that measure a problem's scientific goal, computed by the
trusted eval parent beside RMSE.

A run with a scientific goal (the application's ``goals/<dataset id>``) keeps one problem directory per dataset under
the root named by ``AUTOSIM_INTERNAL_PROBLEM_ROOT`` (the run bundle's ``problem/`` directory)::

    <root>/<dataset id>/goal.json          the goal record (schema "autosim-goal/1")
    <root>/<dataset id>/metrics/goal.json  the metric definitions (schema "autosim-metrics/1")
    <root>/<dataset id>/metrics/goal.py    one function per metric, f(pred, truth, sample, profile)

The metric file uses the format of an application's problem-defined metrics
(``problem_metrics.py``): entries with ``name``, ``title``, ``description``, ``unit``,
``direction``, ``function``, ``aggregate``. Its ``penalties`` key is not read (the
penalty switches belong to the application's own display file). Its metrics are computed on the
validation rollouts; their values join ``valForecastSkill`` of the eval response, so the control
plane stores them as flat ``val*`` metrics of the simulation. A name that the comparison harness or
the application's metric hook already reports is not added (a note in the message says so). A
metric that raises or meets an unscorable case is None with a note; it never fails an evaluation.

Without ``AUTOSIM_INTERNAL_PROBLEM_ROOT``, or without a directory for the dataset, nothing here runs and the
response is unchanged. The variable is removed from the candidate child's environment and from the
agent environment, and the root is hidden from both (``sandbox.problem_roots``).

A metric over the whole validation split (a correlation across cases) names the function
``skill_metrics``: ``goal.py`` then defines ``skill_metrics(profile, rolled, samples, field_names) ->
(values, note)``, called once per split with the rollout records (as for an application's metric
hook), and the entry's value is ``values[<name>]``. Every other entry is a per-case function.

The check (``check``) runs each metric on training cases of the dataset, loaded through the
dataset's access code: the truth against itself, a persistence prediction, and a frozen prediction
(``problem_metrics.check``; for a split metric the same three predictions over the list of cases).
A goal metric passes when its values are finite, the truth scores at least as well as persistence,
the truth scores strictly better than persistence or the frozen prediction (the metric separates
the truth from a static field), and the slowest call is within the budget (per case; per split for
a split metric, the budget times the number of cases). Under the ``predict`` protocol the check is
``predict_eval.check_metrics`` on training examples (training mean and first example as controls).
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
from typing import Any

from . import problem_metrics as _pm

PROBLEM_ROOT_ENV = "AUTOSIM_INTERNAL_PROBLEM_ROOT"
GOAL_KIND = "goal"
GOAL_SCHEMA = "autosim-goal/1"
METRICS_SCHEMA = "autosim-metrics/1"
GOAL_FILE = "goal.json"
#: The function name of a goal metric computed once per split.
SPLIT_FUNCTION = "skill_metrics"


def problem_root() -> str | None:
    """The problem root of this run, or None when the run has no goal."""
    root = os.environ.get(PROBLEM_ROOT_ENV, "").strip()
    return root or None


def metric_files(directory: str) -> tuple[str, str]:
    """(definitions, module) of a problem directory."""
    base = os.path.join(directory, "metrics")
    return os.path.join(base, f"{GOAL_KIND}.json"), os.path.join(base, f"{GOAL_KIND}.py")


def problem_dir(dataset_id: Any, root: str | None = None) -> str | None:
    """The problem directory of a dataset when it holds a goal record and goal metrics, else None.
    The run writes ``goal.json`` last, so a directory still being prepared is not read."""
    root = root if root is not None else problem_root()
    if not root or not dataset_id:
        return None
    directory = os.path.join(root, str(dataset_id))
    js, py = metric_files(directory)
    goal = os.path.join(directory, GOAL_FILE)
    return directory if os.path.isfile(js) and os.path.isfile(py) and os.path.isfile(goal) else None


def read_definitions(directory: str) -> _pm.ProblemMetrics:
    """Parse the metric definitions of a problem directory. Raises ValueError on a malformed file."""
    js, _ = metric_files(directory)
    with open(js, encoding="utf-8") as fh:
        display = json.load(fh)
    if not isinstance(display, dict):
        raise ValueError(f"{js}: the metric file holds one JSON object")
    if "metrics" not in display:
        raise ValueError(f"{js}: the metric file lists no 'metrics'")
    # Penalties are not read from a goal file; parse the metrics alone.
    return _pm.parse({"metrics": display["metrics"]}, js)


def _import_module(directory: str):
    _, py = metric_files(directory)
    key = f"{os.path.realpath(py)}\0{os.path.getmtime(py)}"
    modname = "autosim_goal_metrics_" + hashlib.sha1(key.encode()).hexdigest()[:12]
    if modname in sys.modules:
        return sys.modules[modname]
    spec = importlib.util.spec_from_file_location(modname, py)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot import {py}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[modname] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(modname, None)
        raise
    return module


def bind_each(problem: _pm.ProblemMetrics, module: Any) -> tuple[dict[str, Any], dict[str, str]]:
    """The function of each computed metric, and an error for each metric whose function is missing."""
    functions: dict[str, Any] = {}
    errors: dict[str, str] = {}
    for m in problem.computed():
        fn = getattr(module, m.function, None)
        if callable(fn):
            functions[m.name] = fn
        else:
            errors[m.name] = f"function {m.function!r} is not defined in metrics/{GOAL_KIND}.py"
    return functions, errors


def split_metrics(problem: _pm.ProblemMetrics) -> list[_pm.MetricDefinition]:
    """The computed metrics whose value comes from ``skill_metrics`` (one call per split)."""
    return [m for m in problem.computed() if m.function == SPLIT_FUNCTION]


def case_problem(problem: _pm.ProblemMetrics, exclude: set[str] | frozenset[str] = frozenset()) -> _pm.ProblemMetrics:
    """The problem restricted to its per-case metrics (and without the names in ``exclude``)."""
    return _pm.ProblemMetrics(
        metrics=[m for m in problem.metrics
                 if m.name not in exclude and not (not m.builtin and m.function == SPLIT_FUNCTION)],
        penalties=problem.penalties)


def split_values(module: Any, metrics: list, profile: dict[str, Any], rolled: list, samples: list,
                 field_names: list[str]) -> tuple[dict[str, float | None], str | None]:
    """Values of the split metrics: one ``skill_metrics`` call over the split. A raising or malformed
    call gives None for each metric and a note; it never fails an evaluation."""
    if not metrics:
        return {}, None
    from . import metric_sandbox as _ms  # noqa: PLC0415

    if _ms.isolation():
        names = [m.name for m in metrics]
        raw, err = _ms.remote("split", _ms._module_path(module=module),
                              {"metrics": _ms._entries(metrics), "profile": profile, "rolled": rolled,
                               "samples": samples, "fieldNames": list(field_names)}, max(1, len(samples)))
        if err:
            return {n: None for n in names}, err
        got, more = _ms.values_of(raw, names)
        return got, "; ".join(x for x in [_ms.note_text(raw.get("note"))] + more if x) or None
    fn = getattr(module, SPLIT_FUNCTION, None)
    if not callable(fn):
        return {m.name: None for m in metrics}, f"goal metrics: metrics/{GOAL_KIND}.py defines no {SPLIT_FUNCTION}"
    try:
        out = fn(profile, rolled, samples, field_names)
        raw, note = out if isinstance(out, tuple) and len(out) == 2 else (out, None)
    except Exception as exc:  # noqa: BLE001 - a reported metric must never fail an eval
        return {m.name: None for m in metrics}, f"goal {SPLIT_FUNCTION} failed: {type(exc).__name__}: {exc}"
    raw = raw if isinstance(raw, dict) else {}
    return {m.name: _pm._number(raw.get(m.name)) for m in metrics}, (str(note) if note else None)


def profile_for(dataset_id: Any, directory: str, req: dict[str, Any] | None = None) -> dict[str, Any]:
    """The ``profile`` argument of a goal metric function."""
    n = (req or {}).get("nScoredFields")
    return {"kind": GOAL_KIND, "datasetId": str(dataset_id), "problemDir": directory,
            "nScoredFields": int(n) if n else None}


def reading(dataset_id: Any, rolled: list, samples: list, req: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """The goal metric values of one split's rollouts: ``{"values", "note"}``, or None when the run
    has no goal metrics for this dataset."""
    directory = problem_dir(dataset_id)
    if directory is None:
        return None
    try:
        problem = read_definitions(directory)
        module = _import_module(directory)
    except Exception as exc:  # noqa: BLE001 - a reported metric must never fail an eval
        return {"values": None, "note": f"goal metrics not loaded: {type(exc).__name__}: {exc}"}
    functions, missing = bind_each(problem, module)
    profile = profile_for(dataset_id, directory, req)
    splits = split_metrics(problem)
    bound = case_problem(problem, set(missing))
    values, note = _pm.evaluate(bound, functions, profile, rolled, samples)
    notes = [note] if note else []
    split_vals, split_note = split_values(module, [m for m in splits if m.name not in missing], profile,
                                          rolled, samples, [str(f) for f in (req or {}).get("fieldNames") or []])
    values.update(split_vals)
    if split_note:
        notes.append(split_note)
    for name in missing:
        values[name] = None
    notes += [f"goal metric {k}: {v}" for k, v in missing.items()]
    return {"values": values, "note": "; ".join(notes) or None}


def apply_to_response(resp: dict[str, Any], goal_reading: dict[str, Any] | None) -> None:
    """Merge a goal reading into an eval response, in place."""
    if goal_reading is None:
        return
    notes: list[str] = []
    values = goal_reading.get("values")
    if isinstance(values, dict):
        current = resp.get("valForecastSkill")
        skill: dict[str, Any] = dict(current) if isinstance(current, dict) else {}
        clash = sorted(k for k in values if k in skill or k in resp)
        for k, v in values.items():
            if k not in clash:
                skill[k] = v
        if skill:
            resp["valForecastSkill"] = skill
        if clash:
            notes.append(f"goal metrics reuse reported metric names and are not added: {', '.join(clash)}")
    if goal_reading.get("note"):
        notes.append(str(goal_reading["note"]))
    if notes:
        resp["message"] = "; ".join([m for m in [resp.get("message", "")] + notes if m])


def train_cases(access_code: str, max_cases: int) -> list[dict[str, Any]]:
    """Up to ``max_cases`` training samples of a dataset, loaded through its access code with only
    the training split requested (``AUTOSIM_INTERNAL_EVAL_SPLITS=train``). Raises on a failed load."""
    previous = os.environ.get("AUTOSIM_INTERNAL_EVAL_SPLITS")
    os.environ["AUTOSIM_INTERNAL_EVAL_SPLITS"] = "train"
    try:
        namespace: dict[str, Any] = {"__name__": "_goal_check_access", "_AUTOSIM_INTERNAL_OBSERVE_MAX_SAMPLES": max_cases}
        exec(compile(access_code, "<_goal_check_access>", "exec"), namespace)  # noqa: S102 - trusted KB access code
        load = namespace.get("load_samples")
        if not callable(load):
            raise ValueError("the access code of the dataset defines no load_samples(); load its application with --app <dir>, or give a seed with --seed")
        loaded = load()
    finally:
        if previous is None:
            os.environ.pop("AUTOSIM_INTERNAL_EVAL_SPLITS", None)
        else:
            os.environ["AUTOSIM_INTERNAL_EVAL_SPLITS"] = previous
    if not isinstance(loaded, dict) or not isinstance(loaded.get("train"), (list, tuple)) or not loaded["train"]:
        raise ValueError("access code returned no training samples")
    return list(loaded["train"])[:max(1, int(max_cases))]


def check(directory: str, samples: list, dataset_id: Any = "", budget_seconds: float = 1.0) -> dict[str, Any]:
    """The check of every goal metric of a problem directory.

    Returns ``{"ok", "cases", "metrics": {name: report}, "error"}``. ``error`` is set when the file
    or the module cannot be read (then no metric passes). Each report is the one of
    ``problem_metrics.check`` with ``separatesTruth`` added to ``ok``."""
    try:
        problem = read_definitions(directory)
        module = _import_module(directory)
    except Exception as exc:  # noqa: BLE001 - reported in the check
        return {"ok": False, "cases": len(samples), "metrics": {}, "error": f"{type(exc).__name__}: {exc}"}
    functions, missing = bind_each(problem, module)
    profile = profile_for(dataset_id, directory)
    bound = case_problem(problem, set(missing))
    report = _pm.check(bound, functions, profile, samples, budget_seconds)
    report.update(_check_split(module, [m for m in split_metrics(problem) if m.name not in missing],
                               profile, samples, budget_seconds))
    for name, r in report.items():
        r["ok"] = bool(r["ok"] and r.get("separatesTruth"))
    for name, why in missing.items():
        report[name] = {"readings": {}, "finite": False, "identityNotWorseThanPersistence": None,
                        "separatesTruth": None, "slowestCallSeconds": 0.0, "withinBudget": True,
                        "error": why, "ok": False}
    return {"ok": bool(report) and all(r["ok"] for r in report.values()), "cases": len(samples),
            "metrics": report, "error": None if report else "no computed metric"}


def _control_rolled(samples: list) -> dict[str, list[dict[str, Any]]]:
    """Rollout records of the three check predictions over the cases (identity, persistence,
    frozen), with the sample axis the evaluator's records carry."""
    import numpy as np  # noqa: PLC0415

    out: dict[str, list[dict[str, Any]]] = {"identity": [], "persistence": [], "frozen": []}
    for sample in samples:
        truth = np.asarray(sample["data_out"], dtype=np.float64)
        last = np.asarray(sample["data_in"], dtype=np.float64)[-1]
        preds = {"identity": truth.copy(), "persistence": np.broadcast_to(last, truth.shape).copy(),
                 "frozen": np.broadcast_to(truth[0], truth.shape).copy()}
        for label, p in preds.items():
            out[label].append({"shape_ok": True, "finite": True, "preds": p[:, None]})
    return out


def _check_split(module: Any, metrics: list, profile: dict[str, Any], samples: list,
                 budget_seconds: float, field_names: list[str] | None = None) -> dict[str, dict[str, Any]]:
    """The check of the split metrics: one ``skill_metrics`` call per control prediction."""
    import time  # noqa: PLC0415

    if not metrics:
        return {}
    from . import metric_sandbox as _ms  # noqa: PLC0415

    if _ms.isolation():
        raw, err = _ms.remote("check_split", _ms._module_path(module=module),
                              {"metrics": _ms._entries(metrics), "profile": profile, "samples": samples,
                               "budget": budget_seconds, "fieldNames": list(field_names or [])},
                              3 * max(1, len(samples)))
        if err:
            raw = {"report": {m.name: {"readings": {}, "error": err, "split": True} for m in metrics}}
        return _ms.check_report(raw, metrics, budget_seconds * max(1, len(samples)))
    controls = _control_rolled(samples)
    readings: dict[str, dict[str, float | None]] = {m.name: {} for m in metrics}
    slowest = 0.0
    error = None
    for label, rolled in controls.items():
        t0 = time.perf_counter()
        values, note = split_values(module, metrics, profile, rolled, samples, list(field_names or []))
        slowest = max(slowest, time.perf_counter() - t0)
        if note and ("failed" in note or "defines no" in note):
            error = note
            break
        for m in metrics:
            readings[m.name][label] = values.get(m.name)
    budget = budget_seconds * max(1, len(samples))
    report: dict[str, dict[str, Any]] = {}
    for m in metrics:
        r = readings[m.name]
        ident, pers, frozen = r.get("identity"), r.get("persistence"), r.get("frozen")
        finite = error is None and all(v is not None for v in (ident, pers, frozen))

        def _better(a: float, b: float) -> bool:
            margin = 1e-9 * max(abs(a), abs(b))
            return a < b - margin if m.direction == "lower" else a > b + margin

        ordered = (ident <= pers if m.direction == "lower" else ident >= pers) if finite else None
        better = [_better(ident, x) for x in (pers, frozen) if finite]
        report[m.name] = {
            "readings": r, "finite": finite, "identityNotWorseThanPersistence": ordered,
            "separatesTruth": any(better) if better else None, "slowestCallSeconds": slowest,
            "withinBudget": slowest <= budget, "error": error, "split": True,
            "definedCases": len(samples) if ident is not None else 0, "cases": len(samples),
            "ok": bool(finite and ordered and slowest <= budget),
        }
    return report


#: Training cases of the first load of the goal check, the cases a metric must be defined on, the
#: most cases the check loads, and the slowest allowed call per case in seconds.
CHECK_FIRST_CASES = 4
CHECK_MIN_DEFINED_CASES = 3
CHECK_MAX_CASES = 64
CHECK_BUDGET_SECONDS = 1.0


def _check_predict(directory: str, req: dict[str, Any]) -> dict[str, Any]:
    """The check of a ``predict`` problem's goal metrics on training examples."""
    from . import predict_eval  # noqa: PLC0415

    protocol = req["protocol"]
    try:
        problem = read_definitions(directory)
        module = _import_module(directory)
    except Exception as exc:  # noqa: BLE001 - reported in the check
        return {"ok": False, "cases": 0, "metrics": {}, "error": f"{type(exc).__name__}: {exc}"}
    try:
        train = predict_eval.train_examples(str(req.get("accessCode") or ""), protocol, int(req.get("maxCases", 4)))
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "cases": 0, "metrics": {}, "error": f"training examples not loaded: {type(exc).__name__}: {exc}"}
    functions, missing = bind_each(problem, module)
    case_metrics = [m for m in case_problem(problem, set(missing)).computed()]
    report = predict_eval.check_metrics(case_metrics, functions, profile_for(req.get("datasetId", ""), directory),
                                      train, list(protocol.get("outputs") or []), float(req.get("budgetSeconds", 1.0)),
                                      extra_outputs=dict(protocol.get("extraOutputs") or {}))
    for name, r in report.items():
        r["ok"] = bool(r.get("ok") and r.get("separatesTruth"))
    for m in split_metrics(problem):
        report[m.name] = {"readings": {}, "finite": False, "identityNotWorseThanPersistence": None,
                          "separatesTruth": None, "slowestCallSeconds": 0.0, "withinBudget": True,
                          "error": "a split metric is not checked under predict yet", "ok": False}
    for name, why in missing.items():
        report[name] = {"readings": {}, "finite": False, "identityNotWorseThanPersistence": None,
                        "separatesTruth": None, "slowestCallSeconds": 0.0, "withinBudget": True,
                        "error": why, "ok": False}
    return {"ok": bool(report) and all(r["ok"] for r in report.values()), "cases": int(train["n"]),
            "metrics": report, "error": None if report else "no enabled metric"}


def check_request(req: dict[str, Any]) -> dict[str, Any]:
    """``python -m autosim_eval goal-check``: the check of the user's goal metrics on training cases of the dataset.

    Request: ``problemDir``, ``accessCode``, ``datasetId``, ``maxCases`` (first load, default 4),
    ``minDefinedCases`` (default 3), ``maxCasesCap`` (default 64), ``budgetSeconds`` (default 1.0),
    and ``protocol`` (the dataset's problem protocol; ``predict`` selects the predict check).

    A metric can be defined on some cases only (for example on events with enough measurements).
    While a metric without an error is defined on fewer than ``CHECK_MIN_DEFINED_CASES``
    cases, the check loads four times as many training cases, up to ``CHECK_MAX_CASES`` or the size
    of the training split, and checks again. Each metric's report states ``definedCases`` (cases on which
    the truth gave a value) and ``cases`` (cases loaded); ``casesLoaded`` is the final count."""
    directory = str(req.get("problemDir") or "")
    if not directory or not os.path.isdir(directory):
        return {"ok": False, "cases": 0, "metrics": {}, "error": f"no problem directory {directory!r}"}
    if (req.get("protocol") or {}).get("kind") == "predict":
        return _check_predict(directory, req)
    access = str(req.get("accessCode") or "")
    budget, n, need, cap = CHECK_BUDGET_SECONDS, CHECK_FIRST_CASES, CHECK_MIN_DEFINED_CASES, CHECK_MAX_CASES
    try:
        samples = train_cases(access, n)
    except Exception as exc:  # noqa: BLE001 - reported in the check
        return {"ok": False, "cases": 0, "metrics": {}, "error": f"training cases not loaded: {type(exc).__name__}: {exc}"}
    report = check(directory, samples, req.get("datasetId", ""), budget)

    def short(r: dict[str, Any]) -> bool:
        return r.get("error") is None and int(r.get("definedCases") or 0) < need

    while any(short(r) for r in report["metrics"].values()) and len(samples) < cap:
        try:
            wider = train_cases(access, min(cap, len(samples) * 4))
        except Exception:  # noqa: BLE001 - the last report stands
            break
        if len(wider) <= len(samples):
            break  # the training split has no more cases
        samples = wider
        report = check(directory, samples, req.get("datasetId", ""), budget)
    report["casesLoaded"] = len(samples)
    report["minDefinedCases"] = need
    return report
