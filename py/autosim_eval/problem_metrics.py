"""Metrics defined per problem in the metric display file, and the problem's penalty switches.

A problem (an application dataset with ``metric_kind = "<kind>"``) may list its metrics in the
display file ``<app dir>/metrics/<kind>.json`` under ``metrics`` and switch the harness's penalty
facets under ``penalties``::

    {
      "metrics": [
        {"name": "valRmse", "builtin": true,
         "description": "...", "unit": "field units", "direction": "lower"},
        {"name": "valDropletDiameterError", "description": "...", "unit": "px",
         "direction": "lower", "function": "droplet_diameter_error", "aggregate": "mean"}
      ],
      "penalties": {"dynamics": true, "variance": true}
    }

Entries may also carry ``title`` (a short display name), ``aggregate`` and, in a
problem draft, ``definition`` (the function's source or prose, ignored here). Top-level ``schema``,
``primary`` and ``updated`` are ignored; ``defaultMetric`` (the metric a viewer shows by default) is
read by ``default_metric``. Each metric without ``builtin`` names a function of ``<app dir>/metrics/<kind>.py``,
``f(pred, truth, sample, profile) -> float``, called once per validation case with float64 arrays
``[steps, *spatial, field]``. The evaluator aggregates the per-case values (``mean`` by default) and
reports them beside the hook's ``skill_metrics`` values. ``builtin`` entries describe metrics the
comparison harness computes (for example ``valRmse``); they carry no function and are always
computed. ``penalties`` default to true, which keeps the harness's dynamics and variance penalty
facets in the response; false removes them (including the temporal amplitude ratios under
``dynamics``, set to None).

Nothing here changes the comparison harness, the split scores, the gate or admission. A metric that
raises or meets an unscorable case yields None and a note; it never fails an evaluation.
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable

_VAL_KEY = re.compile(r"^val[A-Z_]")
DIRECTIONS = ("lower", "higher")
AGGREGATES = ("mean", "median", "min", "max")
#: Entry keys of an earlier file format; a file that still has one is refused with its name.
REMOVED_ENTRY_KEYS = ("enabled", "proposedBy")
#: Response keys removed by each penalty switch.
PENALTY_KEYS: dict[str, tuple[str, ...]] = {
    "dynamics": (
        "valDynamicsPenalty",
        "terminalDynamicsPenalty",
        "tempVarRatioMin",
        "tempVarRatioMean",
        "tempVarRatioMinIcObs",
        "tempVarRatioMaxIcObs",
    ),
    "variance": ("valVariancePenalty", "terminalVariancePenalty"),
}


@dataclass(frozen=True)
class MetricDefinition:
    name: str
    title: str = ""
    description: str = ""
    unit: str = ""
    direction: str = "lower"
    function: str = ""
    aggregate: str = "mean"
    builtin: bool = False


@dataclass
class ProblemMetrics:
    metrics: list[MetricDefinition] = field(default_factory=list)
    penalties: dict[str, bool] = field(default_factory=lambda: {k: True for k in PENALTY_KEYS})

    def computed(self) -> list[MetricDefinition]:
        """Enabled metrics that the evaluator computes from a function (not builtin)."""
        return [m for m in self.metrics if not m.builtin]

    def names(self) -> list[str]:
        return [m.name for m in self.computed()]


def parse(display: dict[str, Any], source: str = "metric display file") -> ProblemMetrics:
    """Validate the ``metrics`` and ``penalties`` entries of a display file. Raises ValueError."""
    raw_metrics = display.get("metrics", [])
    if not isinstance(raw_metrics, list):
        raise ValueError(f"{source}: 'metrics' must be a list")
    metrics: list[MetricDefinition] = []
    seen: set[str] = set()
    for i, entry in enumerate(raw_metrics):
        where = f"{source}: metrics[{i}]"
        if not isinstance(entry, dict):
            raise ValueError(f"{where}: an entry is an object")
        name = entry.get("name")
        if not isinstance(name, str) or not _VAL_KEY.match(name):
            raise ValueError(f"{where}: 'name' must start with 'val' and a capital or '_' (got {name!r})")
        if name in seen:
            raise ValueError(f"{where}: duplicate metric name {name!r}")
        seen.add(name)
        direction = entry.get("direction", "lower")
        # `none`: a reported value with no better end (a builtin entry only, for example a count
        # the application stores); a computed metric needs a direction for the setup check.
        if direction == "none" and not entry.get("builtin", False):
            raise ValueError(f"{where}: 'direction' none is only for a builtin entry")
        if direction not in DIRECTIONS and direction != "none":
            raise ValueError(f"{where}: 'direction' must be one of {DIRECTIONS} (got {direction!r})")
        aggregate = entry.get("aggregate", "mean")
        if aggregate not in AGGREGATES:
            raise ValueError(f"{where}: 'aggregate' must be one of {AGGREGATES} (got {aggregate!r})")
        for key in REMOVED_ENTRY_KEYS:
            if key in entry:
                raise ValueError(f"{where}: the key {key!r} was removed (every listed metric is computed); "
                                 f"delete it from the entry of {name}")
        if "builtin" in entry and not isinstance(entry["builtin"], bool):
            raise ValueError(f"{where}: 'builtin' must be true or false")
        builtin = bool(entry.get("builtin", False))
        function = entry.get("function", "")
        if not isinstance(function, str):
            raise ValueError(f"{where}: 'function' must be a function name")
        if builtin and function:
            raise ValueError(f"{where}: a builtin metric names no function")
        if not builtin and not function.isidentifier():
            raise ValueError(f"{where}: 'function' must name a function of the metric module")
        metrics.append(MetricDefinition(
            name=name, title=str(entry.get("title", "")),
            description=str(entry.get("description", "")), unit=str(entry.get("unit", "")),
            direction=direction, function=function, aggregate=aggregate, builtin=builtin))
    raw_pen = display.get("penalties", {})
    if not isinstance(raw_pen, dict):
        raise ValueError(f"{source}: 'penalties' must be an object")
    unknown = sorted(set(raw_pen) - set(PENALTY_KEYS))
    if unknown:
        raise ValueError(f"{source}: unknown penalties {unknown}; known: {sorted(PENALTY_KEYS)}")
    penalties = {k: True for k in PENALTY_KEYS}
    for k, v in raw_pen.items():
        if not isinstance(v, bool):
            raise ValueError(f"{source}: penalties.{k} must be true or false")
        penalties[k] = v
    return ProblemMetrics(metrics=metrics, penalties=penalties)


def describe(problem: ProblemMetrics, kind: str) -> dict[str, Any]:
    """The reader's record of a problem's metric definitions (no code): what a run records so that
    a viewer knows each metric's unit and better direction."""
    return {
        "kind": kind,
        "metrics": [{"name": m.name, "title": m.title, "description": m.description, "unit": m.unit,
                     "direction": m.direction, "aggregate": m.aggregate,
                     "builtin": m.builtin, "function": m.function}
                    for m in problem.metrics],
        "penalties": dict(problem.penalties),
    }


def read_definitions(app_dir: str, kind: str) -> dict[str, Any] | None:
    """`describe` of the display file ``<app_dir>/metrics/<kind>.json``, or None when the file is
    absent or defines neither ``metrics`` nor ``penalties``. Raises ValueError on a malformed file."""
    import json  # noqa: PLC0415
    import os  # noqa: PLC0415

    path = os.path.join(app_dir, "metrics", f"{kind}.json")
    if not kind or not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fh:
        display = json.load(fh)
    if not isinstance(display, dict) or not ("metrics" in display or "penalties" in display):
        return None
    return describe(parse(display, path), kind)


def bind(problem: ProblemMetrics, module: Any, source: str) -> dict[str, Callable[..., Any]]:
    """The function of every computed metric. Raises ValueError for a missing function."""
    out: dict[str, Callable[..., Any]] = {}
    for m in problem.computed():
        fn = getattr(module, m.function, None)
        if not callable(fn):
            raise ValueError(f"{source}: metric {m.name!r} names function {m.function!r}, "
                             "which the metric module does not define")
        out[m.name] = fn
    return out


def _number(v: Any) -> float | None:
    if isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _aggregate(values: list[float], how: str) -> float:
    import numpy as np  # noqa: PLC0415

    if how == "median":
        return float(np.median(values))
    if how == "min":
        return float(min(values))
    if how == "max":
        return float(max(values))
    return float(np.mean(values))


def case_arrays(rec: dict[str, Any], sample: dict[str, Any]):
    """(pred, truth) of one rollout record as float64 ``[steps, *spatial, field]``, or None when the
    case cannot be scored (wrong shape, non-finite rollout, or a shape that differs from the truth)."""
    import numpy as np  # noqa: PLC0415

    from .metric_hooks import prediction  # noqa: PLC0415

    if not rec.get("shape_ok") or not rec.get("finite"):
        return None
    pred = prediction(rec)
    truth = np.asarray(sample["data_out"], dtype=np.float64)
    if pred.shape != truth.shape:
        return None
    return pred, truth


def evaluate(problem: ProblemMetrics, functions: dict[str, Callable[..., Any]], profile: dict[str, Any],
             rolled: list, samples: list) -> tuple[dict[str, float | None], str | None]:
    """Values of the computed metrics on one split, and a note (None when nothing to report).

    A metric is None when any case cannot be scored (the candidate failed on it, as for RMSE), when
    its function raises, or when it is undefined on every case. Cases where the function returns
    None or a non-finite number are left out of the aggregate and counted in the note."""
    from . import metric_sandbox as _ms  # noqa: PLC0415

    if problem.computed() and _ms.isolation():
        # Sandboxed worker (`metric_sandbox.py`): the same loop, in a process without network or
        # write access outside its scratch directory; numbers come back.
        computed = problem.computed()
        names = [m.name for m in computed]
        raw, err = _ms.remote("evaluate", _ms._module_path(functions),
                              {"metrics": _ms._entries(computed), "profile": profile, "rolled": rolled,
                               "samples": samples}, len(computed) * max(1, len(samples)))
        if err:
            return {n: None for n in names}, err
        got, more = _ms.values_of(raw, names)
        note = "; ".join(x for x in [_ms.note_text(raw.get("note"))] + more if x) or None
        return got, note
    values: dict[str, float | None] = {}
    notes: list[str] = []
    cases = [case_arrays(r, s) for r, s in zip(rolled, samples)]
    unscorable = sum(c is None for c in cases)
    for m in problem.computed():
        fn = functions[m.name]
        if unscorable or not cases:
            values[m.name] = None
            continue
        per_case: list[float] = []
        undefined = 0
        try:
            for (pred, truth), sample in zip(cases, samples):
                v = _number(fn(pred, truth, sample, profile))
                if v is None:
                    undefined += 1
                else:
                    per_case.append(v)
        except Exception as exc:  # noqa: BLE001 - a reported metric must never fail an eval
            values[m.name] = None
            notes.append(f"metric {m.name} failed: {type(exc).__name__}: {exc}")
            continue
        values[m.name] = _aggregate(per_case, m.aggregate) if per_case else None
        if undefined:
            notes.append(f"metric {m.name} undefined on {undefined} of {len(cases)} case(s)")
    if unscorable and problem.computed():
        notes.append(f"problem metrics: {unscorable} of {len(cases)} case(s) not scorable "
                     "(shape or non-finite rollout) -> values None")
    return values, ("; ".join(notes) or None)


def apply_penalties(resp: dict[str, Any], problem: ProblemMetrics | None) -> str | None:
    """Remove the switched-off penalty facets from an eval response, in place. Returns a note."""
    if problem is None:
        return None
    off = [k for k, on in problem.penalties.items() if not on]
    for k in off:
        for key in PENALTY_KEYS[k]:
            if key in resp:
                resp[key] = None
    return f"penalties off by problem configuration: {', '.join(off)}" if off else None


def check(problem: ProblemMetrics, functions: dict[str, Callable[..., Any]], profile: dict[str, Any],
          samples: list, budget_seconds: float = 1.0) -> dict[str, dict[str, Any]]:
    """Setup check of each computed metric on a few cases with known answers.

    For each metric: its value on the truth against itself (``identity``), on a persistence
    prediction that repeats the last input frame (``persistence``), and on a prediction that repeats
    the first target frame (``frozen``); whether all three are finite; whether the identity value is
    at least as good as persistence in the metric's direction; whether it is strictly better than
    persistence or the frozen prediction (``separatesTruth``, reported, not part of ``ok``); and the
    slowest call in seconds
    against ``budget_seconds``. Returns ``{name: report}``; a raising metric reports the error."""
    import numpy as np  # noqa: PLC0415

    from . import metric_sandbox as _ms  # noqa: PLC0415

    if problem.computed() and _ms.isolation():
        computed = problem.computed()
        raw, err = _ms.remote("check", _ms._module_path(functions),
                              {"metrics": _ms._entries(computed), "profile": profile, "samples": samples,
                               "budget": budget_seconds}, 3 * len(computed) * max(1, len(samples)))
        if err:
            raw = {"report": {m.name: {"readings": {}, "error": err} for m in computed}}
        return _ms.check_report(raw, computed, budget_seconds)
    report: dict[str, dict[str, Any]] = {}
    for m in problem.computed():
        fn = functions[m.name]
        readings: dict[str, float | None] = {}
        slowest = 0.0
        error = None
        defined = 0
        for label in ("identity", "persistence", "frozen"):
            per_case = []
            for sample in samples:
                truth = np.asarray(sample["data_out"], dtype=np.float64)
                if label == "identity":
                    pred = truth.copy()
                elif label == "persistence":
                    last = np.asarray(sample["data_in"], dtype=np.float64)[-1]
                    pred = np.broadcast_to(last, truth.shape).copy()
                else:
                    pred = np.broadcast_to(truth[0], truth.shape).copy()
                t0 = time.perf_counter()
                try:
                    v = _number(fn(pred, truth, sample, profile))
                except Exception as exc:  # noqa: BLE001
                    error = f"{type(exc).__name__}: {exc}"
                    break
                slowest = max(slowest, time.perf_counter() - t0)
                if v is not None:
                    per_case.append(v)
            if error:
                break
            if label == "identity":
                defined = len(per_case)
            readings[label] = _aggregate(per_case, m.aggregate) if per_case else None
        finite = error is None and all(readings.get(k) is not None for k in ("identity", "persistence", "frozen"))
        ident, pers = readings.get("identity"), readings.get("persistence")
        ordered = None
        if ident is not None and pers is not None:
            ordered = ident <= pers if m.direction == "lower" else ident >= pers
        # Whether the truth scores strictly better than persistence or the frozen prediction: a
        # metric that gives the truth and a static field the same value does not measure the
        # dynamics. Reported here; the goal metric check (`goal_metrics.check`) requires it.
        # A difference at rounding level (relative 1e-9 of the larger value) does not count.
        def _better(a: float, b: float) -> bool:
            margin = 1e-9 * max(abs(a), abs(b))
            return a < b - margin if m.direction == "lower" else a > b + margin
        better = [_better(ident, r) for r in (pers, readings.get("frozen"))
                  if ident is not None and r is not None]
        separates = any(better) if better else None
        report[m.name] = {
            "readings": readings, "finite": finite, "identityNotWorseThanPersistence": ordered,
            "separatesTruth": separates, "definedCases": defined, "cases": len(samples),
            "slowestCallSeconds": slowest, "withinBudget": slowest <= budget_seconds,
            "error": error,
            "ok": bool(finite and ordered and slowest <= budget_seconds),
        }
    return report


#: The fallback of `default_metric` and the key of the selection score in a version's metrics.
DEFAULT_METRIC_FALLBACK = "valRmse"
OBJECTIVE_KEY = "objectiveScore"


def _goal_metric_names(app_dir: str, dataset_id: str) -> set[str]:
    """Names of the goal metrics of a dataset in an application directory: the `metrics` list of
    ``goals/<id>.json`` or ``goals/<id>/goal.json`` and the entries of ``goals/<id>/metrics/goal.json``.
    Files that do not read are skipped (the run reports them when it prepares the goal)."""
    import json  # noqa: PLC0415
    import os  # noqa: PLC0415

    names: set[str] = set()
    goals = os.path.join(app_dir, "goals")
    for path, key in ((os.path.join(goals, f"{dataset_id}.json"), "goal"),
                      (os.path.join(goals, dataset_id, "goal.json"), "goal"),
                      (os.path.join(goals, dataset_id, "metrics", "goal.json"), "metrics")):
        try:
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        if key == "goal":
            names |= {n for n in data.get("metrics") or [] if isinstance(n, str)}
        else:
            names |= {m["name"] for m in data.get("metrics") or [] if isinstance(m, dict) and isinstance(m.get("name"), str)}
    return names


def _defines_objective(path: str) -> bool:
    """Whether the metric module defines a top-level ``objective`` function, read without importing
    it (False when the file is absent or does not parse; the check before the run reports that)."""
    import ast  # noqa: PLC0415

    try:
        with open(path, encoding="utf-8") as fh:
            tree = ast.parse(fh.read(), filename=path)
    except (OSError, SyntaxError, ValueError):
        return False
    return any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == "objective" for n in tree.body)


def default_metric(app_dir: str, kind: str, dataset_id: str) -> dict[str, str]:
    """The metric a viewer shows by default for a dataset, ``{"metric", "source"}``: the display
    file's ``defaultMetric`` (source ``declared``), else ``objectiveScore`` when the metric module
    defines ``objective(values)`` (source ``objective``), else ``valRmse`` (source ``valRmse``).
    No prompt and no selection reads it. Raises ValueError when ``defaultMetric`` is not a string or
    names no metric of the dataset (``valRmse``, ``objectiveScore``, a display key, a ``metrics``
    entry, or a goal metric)."""
    import json  # noqa: PLC0415
    import os  # noqa: PLC0415

    if not app_dir or not kind:
        return {"metric": DEFAULT_METRIC_FALLBACK, "source": "valRmse"}
    js = os.path.join(app_dir, "metrics", f"{kind}.json")
    display: Any = {}
    if os.path.exists(js):
        with open(js, encoding="utf-8") as fh:
            display = json.load(fh)
    declared = display.get("defaultMetric") if isinstance(display, dict) else None
    if declared is not None:
        if not isinstance(declared, str):
            raise ValueError(f"{js}: 'defaultMetric' is one metric name (got {declared!r})")
        names = {DEFAULT_METRIC_FALLBACK, OBJECTIVE_KEY}
        names |= {k for k in display.get("keys") or [] if isinstance(k, str)}
        names |= {m["name"] for m in display.get("metrics") or [] if isinstance(m, dict) and isinstance(m.get("name"), str)}
        names |= _goal_metric_names(app_dir, dataset_id)
        if declared not in names:
            raise ValueError(f"{js}: defaultMetric {declared!r} is not a metric of dataset {dataset_id} "
                             f"(its metrics: {', '.join(sorted(names))}); name one of them, or remove defaultMetric")
        return {"metric": declared, "source": "declared"}
    if _defines_objective(os.path.join(app_dir, "metrics", f"{kind}.py")):
        return {"metric": OBJECTIVE_KEY, "source": "objective"}
    return {"metric": DEFAULT_METRIC_FALLBACK, "source": "valRmse"}
