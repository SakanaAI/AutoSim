"""Dataset-declared metric hooks of application datasets, run in the trusted eval parent.

A dataset opts in with ``ProblemSpec.metric_kind = "<kind>"``. The application directory that
registers it (``AUTOSIM_APP_DIR``, see ``dataset_registry.load_application``) provides

``<app dir>/metrics/<kind>.py``
    A module imported only by the eval parent, with any of

    ``skill_metrics(profile, rolled, samples, field_names) -> (values, note)``
        Domain metrics of the VALIDATION rollouts, computed before the comparison harness scores
        the splits. ``values`` maps flat metric names to numbers (None where undefined); names the
        display file does not list are left out. Required when the display file lists ``keys``.
    ``objective(values) -> (score, note)``
        The selection score of the dataset (lower is better): when the hook defines it, it replaces
        the validation RMSE as the selection score of every candidate evaluation.
    ``apply_score(profile, rolled_by_split, response, objective) -> None``
        Replaces split scores of the eval response in place, after the harness (for example a score
        on observed nights only).
    ``case_curve(profile, pred, truth, sample) -> (curve, definition)``
        The per-step curve stored with a retained validation case (``rollout_artifact.py``).

``<app dir>/metrics/<kind>.json``
    The display file shared with the TypeScript prompt renderer (``src/analysis/forecastSkill.ts``):
    ``keys`` (reported metric names, display order, shown to the agent).

    ``metrics`` and ``penalties`` (optional): metrics defined per problem, one function of the
    module per metric, each with a description, unit and direction, and the switches of the
    harness's dynamics and variance penalties (``problem_metrics.py``). These metrics join ``keys``.

``profile`` is ``ProblemSpec.metric_profile()``: the kind, the dataset id, the application
directory, the dataset root, data and train-file paths, and the dataset's ``metric_options``.

Nothing here reads or changes the gate or admission. A hook that raises yields no values and a note
in the eval message; a reported metric never fails an evaluation.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import re
import sys
from dataclasses import dataclass, field
from typing import Any, Callable

from . import problem_metrics as _pm

#: The request objective of a candidate evaluation: the hook's ``objective`` function when the
#: dataset's hook defines one, else plain RMSE. Controls and held-out re-evaluations ask for ``rmse``.
APPLICATION_OBJECTIVE = "application"
SENTINEL = 1e6
_VAL_KEY = re.compile(r"^val[A-Z_]")


@dataclass
class MetricHook:
    kind: str
    module: Any
    keys: list[str]
    display: dict[str, Any]
    functions: dict[str, Callable[..., Any]] = field(default_factory=dict)
    #: Metrics defined per problem in the display file (None when the file has no ``metrics`` or
    #: ``penalties``), and the module function of each metric.
    problem: _pm.ProblemMetrics | None = None
    problem_functions: dict[str, Callable[..., Any]] = field(default_factory=dict)


_CACHE: dict[tuple, MetricHook] = {}


def prediction(rec: dict[str, Any]):
    """A rollout record's prediction as float64 ``[k, *spatial, field]``.

    The candidate child stores ``preds`` with the scorer's sample axis, ``[k, 1, *spatial, field]``;
    this drops that axis. ``k`` is the number of steps the candidate returned (fewer than the horizon
    when ``finite`` is False)."""
    import numpy as np  # noqa: PLC0415

    p = np.asarray(rec["preds"], dtype=np.float64)
    return p[:, 0] if p.ndim >= 2 and p.shape[1] == 1 else p


def request_profile(profile: dict[str, Any] | None, req: dict[str, Any]) -> dict[str, Any] | None:
    """The dataset's metric profile with the run's per-request facts: ``nScoredFields`` (the number of
    leading fields the run scores, or None for all of them)."""
    if not profile:
        return profile
    n = req.get("nScoredFields")
    return dict(profile, nScoredFields=int(n) if n else None)


def hook_files(app_dir: str, kind: str) -> tuple[str, str]:
    """(module path, display path) of the hook `kind` of an application directory."""
    base = os.path.join(app_dir, "metrics")
    return os.path.join(base, f"{kind}.py"), os.path.join(base, f"{kind}.json")


def load_hook(app_dir: str, kind: str) -> MetricHook:
    """Import the hook module and read its display file (cached per file modification time)."""
    if not app_dir:
        raise ValueError(f"metric hook {kind!r}: the dataset has no application directory")
    if not kind or os.sep in kind or kind.startswith("."):
        raise ValueError(f"metric hook {kind!r}: not a hook name")
    py, js = hook_files(app_dir, kind)
    key = (app_dir, kind, os.path.getmtime(py), os.path.getmtime(js) if os.path.exists(js) else None)
    if key in _CACHE:
        return _CACHE[key]
    display: dict[str, Any] = {}
    if os.path.exists(js):
        with open(js, encoding="utf-8") as fh:
            display = json.load(fh)
        if not isinstance(display, dict):
            raise ValueError(f"{js}: a display file holds one JSON object")
    keys = [str(k) for k in display.get("keys", [])]
    hook_keys = list(keys)
    problem = _pm.parse(display, js) if ("metrics" in display or "penalties" in display) else None
    if problem is not None:
        keys += [k for k in problem.names() if k not in keys]
    bad = [k for k in keys if not _VAL_KEY.match(k)]
    if bad:
        raise ValueError(f"{js}: metric names must start with 'val' and a capital or '_': {bad}")
    modname = "autosim_metric_hook_" + hashlib.sha1(f"{app_dir}\0{kind}".encode()).hexdigest()[:12]
    spec = importlib.util.spec_from_file_location(modname, py)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot import {py}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[modname] = module
    spec.loader.exec_module(module)
    functions = {name: getattr(module, name) for name in
                 ("skill_metrics", "objective", "apply_score", "case_curve")
                 if callable(getattr(module, name, None))}
    if hook_keys and "skill_metrics" not in functions:
        raise ValueError(f"{py} lists display keys but defines no skill_metrics(profile, rolled, samples, field_names)")
    problem_functions = _pm.bind(problem, module, py) if problem is not None else {}
    hook = MetricHook(kind=kind, module=module, keys=keys, display=display, functions=functions,
                      problem=problem, problem_functions=problem_functions)
    _CACHE[key] = hook
    return hook


def hook_for(profile: dict[str, Any] | None) -> MetricHook | None:
    """The hook of a metric profile, or None for a dataset without one. Raises on a broken hook."""
    if not profile:
        return None
    return load_hook(str(profile.get("appDir") or ""), str(profile.get("kind") or ""))


def _number(v: Any) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        try:
            v = float(v)  # numpy scalars
        except (TypeError, ValueError):
            return None
    return float(v) if math.isfinite(float(v)) else None


def _note(kind: str, what: str, exc: BaseException) -> str:
    return f"metric hook {kind!r} {what} failed: {type(exc).__name__}: {exc}"


def evaluate(profile: dict[str, Any] | None, rolled, samples, field_names) -> dict[str, Any]:
    """Run the dataset's ``skill_metrics`` and its problem-defined metrics on one split's rollouts.

    Returns ``{"values", "raw", "note", "hook"}``. ``values`` holds exactly the display keys (None
    where undefined); it is None when the hook failed, defines no ``skill_metrics``, or the dataset
    declares none. Problem-defined metrics (the display file's ``metrics``) are
    computed on their own and fill their keys in ``values`` even when ``skill_metrics`` fails or is
    absent."""
    out = _evaluate_skill(profile, rolled, samples, field_names)
    hook: MetricHook | None = out.get("hook")
    if hook is None or hook.problem is None or not hook.problem.computed():
        return out
    values, note = _pm.evaluate(hook.problem, hook.problem_functions, profile or {}, rolled, samples)
    if out["values"] is None:
        out["values"] = {k: None for k in hook.keys}
    out["values"].update(values)
    # The hook's `objective(values)` reads the raw map, so it sees the problem metrics too.
    out["raw"] = {**(out["raw"] or {}), **values}
    out["note"] = "; ".join(str(n) for n in (out["note"], note) if n) or None
    return out


def _evaluate_skill(profile: dict[str, Any] | None, rolled, samples, field_names) -> dict[str, Any]:
    """The ``skill_metrics`` part of `evaluate`."""
    out: dict[str, Any] = {"values": None, "raw": None, "note": None, "hook": None}
    if not profile:
        return out
    kind = str(profile.get("kind") or "")
    try:
        hook = hook_for(profile)
    except Exception as exc:  # noqa: BLE001 - a reported metric must never fail an eval
        out["note"] = _note(kind, "load", exc)
        return out
    out["hook"] = hook
    fn = hook.functions.get("skill_metrics") if hook else None
    if fn is None:
        return out
    try:
        raw, note = fn(profile, rolled, samples, field_names)
    except Exception as exc:  # noqa: BLE001
        out["note"] = _note(kind, "skill_metrics", exc)
        return out
    out["note"] = note
    if not isinstance(raw, dict):
        return out
    out["raw"] = raw
    out["values"] = {k: _number(raw.get(k)) for k in hook.keys}
    return out


def objective_score(reading: dict[str, Any], objective: str = APPLICATION_OBJECTIVE) -> tuple[float, str | None]:
    """The hook's objective from a reading: (score, note). The caller checks that the hook defines
    ``objective``. The scorer's sentinel 1e6 and a note when the objective fails or is undefined on
    this reading, so the candidate ranks last and the reason is visible in the eval message."""
    hook: MetricHook = reading["hook"]
    fn = hook.functions["objective"]
    try:
        score, note = fn(reading.get("raw") or {})
    except Exception as exc:  # noqa: BLE001
        return SENTINEL, _note(hook.kind, "objective", exc) + " -> objective_score sentinel 1e6"
    s = _number(score)
    if s is None:
        return SENTINEL, (note or f"{objective} objective undefined") + " -> objective_score sentinel 1e6"
    return s, note


def apply_to_response(resp: dict[str, Any], req: dict[str, Any], profile: dict[str, Any] | None,
                      reading: dict[str, Any] | None, rolled_by_split: dict) -> None:
    """Put the hook's results into an eval response, in place, after the comparison harness.

    Order: the validation reading (``valForecastSkill``), then
    ``apply_score`` (which may replace split scores and the reading), then the hook's objective when
    the request asks for the application objective and the hook defines ``objective``. Notes join
    the response message. A response for a dataset without a hook, or whose hook defines no
    ``objective``, keeps the validation RMSE as its selection score."""
    notes: list[str] = []
    if reading is not None:
        resp["valForecastSkill"] = reading.get("values")
        _drop_framework_names(resp, (reading.get("hook") or None), notes)
        if reading.get("note"):
            notes.append(str(reading["note"]))
    objective = str(req.get("objective", "rmse"))
    hook = (reading or {}).get("hook")
    if hook is None and profile:
        try:
            hook = hook_for(profile)
        except Exception as exc:  # noqa: BLE001
            notes.append(_note(str(profile.get("kind")), "load", exc))
    apply = hook.functions.get("apply_score") if hook else None
    if apply is not None:
        before = resp.get("valRmse")
        try:
            apply(profile, rolled_by_split, resp, objective)
        except Exception as exc:  # noqa: BLE001
            notes.append(_note(hook.kind, "apply_score", exc))
        _restate_val_rmse(resp, before, hook.kind)
    penalty_note = _pm.apply_penalties(resp, hook.problem if hook else None)
    if penalty_note:
        notes.append(penalty_note)
    if (objective == APPLICATION_OBJECTIVE and resp.get("valRmse") is not None
            and hook is not None and "objective" in hook.functions):
        score, note = objective_score(dict(reading or {}, hook=hook), objective)
        resp["objectiveScore"] = score
        if note:
            notes.append(note)
    if notes:
        resp["message"] = "; ".join([m for m in [resp.get("message", "")] + notes if m])


def _drop_framework_names(resp: dict[str, Any], hook: MetricHook | None, notes: list[str]) -> None:
    """Remove from ``valForecastSkill`` every problem-defined metric whose name is a key of the
    comparison harness's response (for example ``valRmse``): the control plane copies the map into
    the simulation's metrics, where such a value would replace the framework's own."""
    skill = resp.get("valForecastSkill")
    if hook is None or hook.problem is None or not isinstance(skill, dict):
        return
    clash = [k for k in hook.problem.names() if k in resp and k in skill]
    for k in clash:
        del skill[k]
    if clash:
        notes.append(f"problem metrics reuse framework metric names and are not reported: {', '.join(clash)}")


def _restate_val_rmse(resp: dict[str, Any], before: Any, kind: str) -> None:
    """When `apply_score` replaced `valRmse`, rewrite the harness's `val_rmse=<value>` statement in
    the eval message to the application score, so the agent reads one number, not two."""
    after = resp.get("valRmse")
    message = resp.get("message")
    if not isinstance(message, str) or after == before:
        return
    text = f"val_rmse={after:.6g} ({kind} score)" if isinstance(after, (int, float)) else f"val_rmse=n/a ({kind} score)"
    resp["message"] = re.sub(r"val_rmse=[^;\s]+", lambda _: text, message, count=1)


def case_curve(profile: dict[str, Any] | None, pred, truth, sample) -> tuple[Any, str] | None:
    """The hook's per-step curve of one retained case, or None (no hook, no ``case_curve``, or an
    error, which is logged and leaves the generic curve in place)."""
    if not profile:
        return None
    try:
        hook = hook_for(profile)
        fn = hook.functions.get("case_curve") if hook else None
        if fn is None:
            return None
        curve, definition = fn(profile, pred, truth, sample)
        return curve, str(definition)
    except Exception as exc:  # noqa: BLE001 - a viewer aid must never fail an eval
        sys.stderr.write(_note(str(profile.get("kind")), "case_curve", exc) + "\n")
        return None
