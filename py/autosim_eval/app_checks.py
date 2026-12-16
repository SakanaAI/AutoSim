"""Checks of an application's own code before a run starts.

``autosim run`` and ``autosim init`` call ``python -m autosim_eval app-check`` once, before the
first iteration and before a continuation (``--previous-kb``) copies or changes anything. A mistake
in the application's code then stops the start with the file, the function, the error and the fix.
During a search the same mistake would only leave notes in the evaluation messages (a metric hook
that raises yields no values, and an objective that fails ranks every candidate last).

Request (JSON on stdin)::

    {"datasets": [{"datasetId": "...", "accessCode": "...", "fieldNames": ["u", "v"]}]}

Report (JSON on stdout)::

    {"datasets": [{"datasetId": "...", "checked": ["metrics"],
                   "problems": [{"severity": "error" | "warning", "file": "...",
                                 "function": "objective" | null, "error": "...", "fix": "..."}]}]}

``nScoredFields`` (optional per dataset) is the run's number of scored leading fields. A dataset
the registry does not know (for example the hermetic ``rotation`` dataset) is reported with no
check. Each entry of ``CHECKS`` is a function ``check(context) -> list[problem] | None``; a check of
other application code is added to that mapping.

The metric check (``check_metrics``) covers ``<app dir>/metrics/<kind>.py`` and ``<kind>.json`` of a
dataset with ``ProblemSpec.metric_kind``:

1. both files read: the display file is JSON with valid ``metrics`` and ``penalties``, the module
   imports, every function the display file names exists, ``keys`` come with ``skill_metrics``;
2. each hook function and metric function accepts its documented arguments;
3. the functions run once on the first training cases with the persistence prediction (the last
   input frame repeated), the prediction a first candidate is compared with: the problem metrics
   (through ``problem_metrics.check``, in the metric worker when the metric sandbox is on),
   ``skill_metrics``, then ``objective(values)`` on the values a candidate evaluation passes it.

Errors are mistakes that make every evaluation lose the metric or the objective (a raise, a wrong
return value, a name the values never hold). Warnings are values that are undefined on these cases.

The view check (``check_views``) covers ``<app dir>/views/<dataset id>.py`` (docs/views.md): the module
imports, defines at least one ``view_<name>(data, out)`` function taking two arguments, and every view
runs once on the first training cases with the prediction equal to the truth, into a temporary
directory. A view that raises or exceeds its time limit is an error; training cases that do not load
are a warning (the views were then not run).
"""

from __future__ import annotations

import inspect
import json
import math
import os
import sys
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable

#: Training cases the checks run the functions on (the first ones of the training split).
CHECK_CASES = 4
DOCS = "docs/applications.md, section Custom metrics and penalties"

#: The documented signature of each optional hook function of `metrics/<kind>.py`.
HOOK_SIGNATURES = {
    "skill_metrics": "skill_metrics(profile, rolled, samples, field_names)",
    "objective": "objective(values)",
    "apply_score": "apply_score(profile, rolled_by_split, response, objective)",
    "case_curve": "case_curve(profile, pred, truth, sample)",
}
METRIC_SIGNATURE = "(pred, truth, sample, profile)"


@dataclass
class CheckContext:
    """What a check reads about one dataset."""

    dataset_id: str
    spec: Any
    access_code: str
    field_names: list[str]
    #: The leading fields the run scores (None: all), as the evaluation request carries it.
    n_scored_fields: int | None = None
    _cases: list | None = None
    _cases_error: str | None = None
    _loaded: bool = False

    def train_cases(self) -> tuple[list | None, str | None]:
        """The first ``CHECK_CASES`` training cases (loaded once per dataset), or None and the
        reason they did not load."""
        if not self._loaded:
            self._loaded = True
            try:
                from . import goal_metrics  # noqa: PLC0415

                self._cases = goal_metrics.train_cases(self.access_code, CHECK_CASES)
            except Exception as exc:  # noqa: BLE001 - reported as a warning by the caller
                self._cases_error = f"{type(exc).__name__}: {exc}"
        return self._cases, self._cases_error


@dataclass
class Problems:
    items: list[dict[str, Any]] = field(default_factory=list)

    def add(self, severity: str, file: str, function: str | None, error: str, fix: str) -> None:
        self.items.append({"severity": severity, "file": file, "function": function,
                           "error": error, "fix": fix})

    def error(self, file: str, function: str | None, error: str, fix: str) -> None:
        self.add("error", file, function, error, fix)

    def warning(self, file: str, function: str | None, error: str, fix: str) -> None:
        self.add("warning", file, function, error, fix)


def _exception_text(exc: BaseException, path: str) -> str:
    """`Type: message`, with the line of `path` where it was raised when the traceback reaches it."""
    text = f"{type(exc).__name__}: {exc}"
    if isinstance(exc, SyntaxError) and exc.lineno:
        return text
    lines = [f.lineno for f in traceback.extract_tb(exc.__traceback__)
             if os.path.abspath(f.filename) == os.path.abspath(path)]
    return f"{text} (line {lines[-1]})" if lines else text


def _accepts(fn: Callable[..., Any], n: int) -> bool | None:
    """Whether `fn` can be called with `n` positional arguments (None when Python cannot tell)."""
    try:
        inspect.signature(fn).bind(*range(n))
        return True
    except TypeError:
        return False
    except ValueError:
        return None


def _number(v: Any) -> float | None:
    if isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


class _RecordedValues(dict):
    """The values map handed to `objective(values)`, recording the names the function reads."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.read: list[str] = []

    def _note(self, key: Any) -> None:
        if isinstance(key, str) and key not in self.read:
            self.read.append(key)

    def __getitem__(self, key: Any) -> Any:
        self._note(key)
        return super().__getitem__(key)

    def get(self, key: Any, default: Any = None) -> Any:
        self._note(key)
        return super().get(key, default)

    def __contains__(self, key: Any) -> bool:
        self._note(key)
        return super().__contains__(key)


def _persistence_rollouts(samples: list) -> list[dict[str, Any]]:
    """Rollout records as the candidate child returns them (`preds` [k, 1, *spatial, field]) for the
    persistence prediction: the last input frame repeated over the target steps."""
    import numpy as np  # noqa: PLC0415

    out = []
    for s in samples:
        truth = np.asarray(s["data_out"], dtype=np.float64)
        last = np.asarray(s["data_in"], dtype=np.float64)[-1]
        pred = np.broadcast_to(last, truth.shape).copy()
        out.append({"preds": pred[:, None], "shape_ok": True, "finite": True})
    return out


def check_metrics(ctx: CheckContext) -> list[dict[str, Any]] | None:
    """The metric hook files of a dataset with `metric_kind` (see the module docstring); None for a
    dataset without one."""
    from . import metric_hooks as mh  # noqa: PLC0415

    kind = str(getattr(ctx.spec, "metric_kind", "") or "")
    if not kind:
        return None
    out = Problems()
    app_dir = str(getattr(ctx.spec, "app_dir", "") or "")
    if not app_dir:
        out.error("", None, f"dataset {ctx.dataset_id} names metric_kind {kind!r} but has no application directory",
                  "register the dataset from an application directory loaded with --app")
        return out.items
    py, js = mh.hook_files(app_dir, kind)
    if not os.path.isfile(py):
        out.error(py, None, f"the file does not exist (dataset {ctx.dataset_id} names metric_kind {kind!r})",
                  f"create {py} (a module docstring is enough when {os.path.basename(js)} only describes builtin "
                  "metrics), or remove metric_kind from the dataset's ProblemSpec")
        return out.items
    if os.path.isfile(js):
        try:
            with open(js, encoding="utf-8") as fh:
                json.load(fh)
        except json.JSONDecodeError as exc:
            out.error(js, None, f"not JSON: {exc}", f"correct the JSON at line {exc.lineno}, column {exc.colno}")
            return out.items
    try:
        profile = mh.request_profile(ctx.spec.metric_profile(), {"nScoredFields": ctx.n_scored_fields})
        hook = mh.load_hook(app_dir, kind)
    except ValueError as exc:
        message = str(exc)
        file = js if message.startswith(js) else py if message.startswith(py) else ""
        what = message[len(file) + 2:] if file and message.startswith(file + ": ") else message
        fix = (f"define the function in {os.path.basename(py)}, or correct the 'function' entry in {os.path.basename(js)}"
               if "does not define" in what else
               f"define skill_metrics{HOOK_SIGNATURES['skill_metrics'][len('skill_metrics'):]} in {os.path.basename(py)}, "
               f"or remove 'keys' from {os.path.basename(js)}" if "defines no skill_metrics" in what else
               f"correct {os.path.basename(file or js)} as described in {DOCS}")
        out.error(file, None, what, fix)
        return out.items
    except Exception as exc:  # noqa: BLE001 - the module raised while it was imported
        out.error(py, None, f"the module does not import: {_exception_text(exc, py)}",
                  f"correct {os.path.basename(py)} so that it imports with the evaluator's Python "
                  "(helper modules must be importable without relative imports)")
        return out.items

    # 2. Arguments of every function the evaluator calls.
    for name, signature in HOOK_SIGNATURES.items():
        fn = hook.functions.get(name)
        n = signature.count(",") + 1
        if fn is not None and _accepts(fn, n) is False:
            out.error(py, name, f"{name}{inspect.signature(fn)} does not accept the {n} argument(s) the evaluator passes",
                      f"define it as {signature}")
    for m in (hook.problem.computed() if hook.problem is not None else []):
        fn = hook.problem_functions.get(m.name)
        if fn is not None and _accepts(fn, 4) is False:
            out.error(py, m.function, f"{m.function}{inspect.signature(fn)} (metric {m.name}) does not accept the 4 "
                      "arguments the evaluator passes", f"define it as {m.function}{METRIC_SIGNATURE}")
    if out.items:
        return out.items

    # 3. One run on training cases with the baseline prediction (`persistence` for rollout, `trainMean` for predict).
    computed = hook.problem.computed() if hook.problem is not None else []
    skill = hook.functions.get("skill_metrics")
    objective = hook.functions.get("objective")
    if not (computed or skill or objective):
        return out.items
    is_predict = getattr(ctx.spec, "protocol", "rollout") == "predict"
    if is_predict:
        import seed_kb  # noqa: PLC0415
        from . import goal_metrics, predict_eval  # noqa: PLC0415

        proto = ctx.spec.protocol_record()
        access = ctx.access_code or seed_kb.predict_access(ctx.spec)
        try:
            train = predict_eval.train_examples(access, proto, CHECK_CASES)
        except Exception as exc:  # noqa: BLE001
            out.warning(py, None, f"the metric functions were not run: the training examples did not load ({type(exc).__name__}: {exc})",
                        "make the dataset's data readable; the run reports the data error when it reads the data")
            return out.items
        preds = predict_eval._train_mean_predictions({"train": train}, proto)["train"]
        rolled = predict_eval.predict_rolled(preds, train, proto)
        samples = list(train["examples"])
        field_names = predict_eval.returned_names(proto)
        where = f"the train_mean prediction of {len(samples)} training example(s)"
        values: dict[str, Any] = {}
        if skill is not None:
            try:
                result = skill(profile, rolled, samples, field_names)
            except Exception as exc:  # noqa: BLE001
                out.error(py, "skill_metrics", f"raised on {where}: {_exception_text(exc, py)}",
                          "skill_metrics must return (values, note) for any prediction without raising")
                result = None
            if result is not None:
                if not (isinstance(result, tuple) and len(result) == 2 and isinstance(result[0], dict)):
                    out.error(py, "skill_metrics", f"returned {type(result).__name__} {str(result)[:80]!r} on {where}",
                              "return a pair (values, note): a dict of metric names to numbers, and a string or None")
                else:
                    values.update(result[0])
                    missing = [k for k in hook.keys if k not in result[0] and k not in {m.name for m in computed}]
                    if missing:
                        out.warning(py, "skill_metrics", f"returned no value for {', '.join(missing)}, listed in "
                                    f"'keys' of {os.path.basename(js)}",
                                    f"return these names from skill_metrics, or remove them from 'keys' of {os.path.basename(js)}")
        if computed:
            report = predict_eval.check_metrics(
                computed, hook.problem_functions, profile, train, list(ctx.spec.output_names),
                goal_metrics.CHECK_BUDGET_SECONDS, extra_outputs=dict(getattr(ctx.spec, "extra_outputs", {}) or {}),
            )
            for m in computed:
                r = report.get(m.name) or {}
                if r.get("error"):
                    out.error(py, m.function, f"metric {m.name} raised on {len(samples)} training example(s): {r['error']}",
                              f"{m.function}{METRIC_SIGNATURE} must return a number or None without raising")
                    continue
                reading = (r.get("readings") or {}).get("trainMean")
                values[m.name] = reading
                if reading is None:
                    out.warning(py, m.function, f"metric {m.name} is undefined (None or not finite) on {where}",
                                f"check that {m.function} returns a finite number for a prediction that has the truth's shape")
        if objective is not None and not any(i["severity"] == "error" for i in out.items):
            _check_objective(objective, values, where, py, js, out)
        return out.items
    samples, load_error = ctx.train_cases()
    if samples is None:
        out.warning(py, None, f"the metric functions were not run: the training cases did not load ({load_error})",
                    "make the dataset's data readable; the run reports the data error when it reads the data")
        return out.items
    rolled = _persistence_rollouts(samples)
    where = f"the persistence prediction of {len(samples)} training case(s)"
    values: dict[str, Any] = {}
    if skill is not None:
        try:
            result = skill(profile, rolled, samples, ctx.field_names)
        except Exception as exc:  # noqa: BLE001
            out.error(py, "skill_metrics", f"raised on {where}: {_exception_text(exc, py)}",
                      "skill_metrics must return (values, note) for any rollout without raising")
            result = None
        if result is not None:
            if not (isinstance(result, tuple) and len(result) == 2 and isinstance(result[0], dict)):
                out.error(py, "skill_metrics", f"returned {type(result).__name__} {str(result)[:80]!r} on {where}",
                          "return a pair (values, note): a dict of metric names to numbers, and a string or None")
            else:
                values.update(result[0])
                missing = [k for k in hook.keys if k not in result[0] and k not in {m.name for m in computed}]
                if missing:
                    out.warning(py, "skill_metrics", f"returned no value for {', '.join(missing)}, listed in "
                                f"'keys' of {os.path.basename(js)}",
                                f"return these names from skill_metrics, or remove them from 'keys' of {os.path.basename(js)}")
    if computed:
        from . import goal_metrics, problem_metrics  # noqa: PLC0415

        report = problem_metrics.check(hook.problem, hook.problem_functions, profile, samples,
                                       goal_metrics.CHECK_BUDGET_SECONDS)
        for m in computed:
            r = report.get(m.name) or {}
            if r.get("error"):
                out.error(py, m.function, f"metric {m.name} raised on {len(samples)} training case(s): {r['error']}",
                          f"{m.function}{METRIC_SIGNATURE} must return a number or None for float64 arrays "
                          "[steps, *spatial, field] without raising")
                continue
            reading = (r.get("readings") or {}).get("persistence")
            values[m.name] = reading
            if reading is None:
                out.warning(py, m.function, f"metric {m.name} is undefined (None or not finite) on {where}",
                            f"check that {m.function} returns a finite number for a prediction that has the truth's shape")
    if objective is not None and not any(i["severity"] == "error" for i in out.items):
        _check_objective(objective, values, where, py, js, out)
    return out.items


def _check_objective(objective: Callable[..., Any], values: dict[str, Any], where: str, py: str, js: str,
                     out: Problems) -> None:
    """Run `objective(values)` once on the values of the persistence prediction."""
    recorded = _RecordedValues(values)
    names = ", ".join(sorted(values)) or "none"
    try:
        result = objective(recorded)
    except KeyError as exc:
        key = exc.args[0] if exc.args else None
        if isinstance(key, str) and key not in values:
            out.error(py, "objective", f"reads values[{key!r}], which no metric of the problem defines "
                      f"(values holds: {names})", _unknown_name_fix(key, py, js))
        else:
            out.error(py, "objective", f"raised on {where}: {_exception_text(exc, py)}",
                      "objective(values) must return (score, note) without raising; a missing value is None")
        return
    except Exception as exc:  # noqa: BLE001
        out.error(py, "objective", f"raised on {where}: {_exception_text(exc, py)}",
                  "objective(values) must return (score, note) without raising; a missing value is None")
        return
    if not (isinstance(result, tuple) and len(result) == 2):
        out.error(py, "objective", f"returned {type(result).__name__} {str(result)[:80]!r} on {where}",
                  "return a pair (score, note): a number (lower is better) or None, and a string or None")
        return
    unknown = [k for k in recorded.read if k not in values]
    score = _number(result[0])
    if score is None and unknown:
        out.error(py, "objective", f"returned no score on {where} and reads {', '.join(unknown)}, which no metric of "
                  f"the problem defines (values holds: {names})", _unknown_name_fix(unknown[0], py, js))
    elif score is None:
        out.warning(py, "objective", f"returned no score on {where} (note: {result[1]!r}); a candidate without "
                    "a score ranks last (objectiveScore 1e6)",
                    "check that objective(values) returns a number when the metric values it reads are defined")
    elif unknown:
        out.warning(py, "objective", f"reads {', '.join(unknown)}, which no metric of the problem defines "
                    f"(values holds: {names})", _unknown_name_fix(unknown[0], py, js))


def _unknown_name_fix(key: str, py: str, js: str) -> str:
    if key == "valRmse":
        return (f"values never holds valRmse: add an RMSE function to {os.path.basename(py)}, register it under "
                f"another name in {os.path.basename(js)} and read that name (docs/applications.md, section Selection objective)")
    return f"read one of the names values holds, or define a metric named {key} in {os.path.basename(js)}"


def check_views(ctx: CheckContext) -> list[dict[str, Any]] | None:
    """The view file of a dataset (see the module docstring); None for a dataset without one."""
    from autosim_render import views  # noqa: PLC0415

    if getattr(ctx.spec, "protocol", "rollout") == "predict":
        return None
    app_dir = str(getattr(ctx.spec, "app_dir", "") or "")
    path = views.module_path(app_dir, ctx.dataset_id) if app_dir else ""
    if not path or not os.path.isfile(path):
        return None
    out = Problems()
    guide = "docs/views.md"
    try:
        mod = views.load_views(app_dir, ctx.dataset_id)
    except ValueError as exc:
        message = str(exc)
        what = message[len(path) + 2:] if message.startswith(path + ": ") else message
        fix = ("define at least one function view_<name>(data, out)" if "defines no view" in what else
               "define the view as view_<name>(data, out)" if "must take two arguments" in what else
               f"correct {os.path.basename(path)} so that it imports with the evaluator's Python ({guide})")
        out.error(path, None, what, fix)
        return out.items
    cases, why = ctx.train_cases()
    if cases is None:
        out.warning(path, None, f"the views were not run before the run: the training cases did not load ({why})",
                    "check the dataset's access code; the views still run after each admitted version")
        return out.items
    for result in views.dry_run(mod, ctx.dataset_id, cases):
        if result["error"]:
            out.error(path, f"view_{result['name']}",
                      f"failed on {len(cases)} training case(s) with prediction = truth: {result['error']}",
                      f"correct the view so that it runs on any version ({guide}), or remove it from "
                      f"{os.path.basename(path)}")
    return out.items


#: The checks run for every dataset of the request, in order, by the name the report lists in
#: `checked`. A check returns None when it does not apply to the dataset (for example a dataset
#: without `metric_kind`), else its problems (an empty list when it found none).
CHECKS: dict[str, Callable[[CheckContext], list[dict[str, Any]] | None]] = {
    "metrics": check_metrics, "views": check_views,
}


def check_request(req: dict[str, Any]) -> dict[str, Any]:
    """The report of every check of every dataset of a request (see the module docstring)."""
    import dataset_registry  # noqa: PLC0415 - loads the applications of AUTOSIM_APP_DIR

    report = []
    for entry in req.get("datasets") or []:
        dataset_id = str(entry.get("datasetId") or "")
        spec = dataset_registry.BUILTIN.get(dataset_id)
        checked: list[str] = []
        problems: list[dict[str, Any]] = []
        if spec is not None:
            n_scored = entry.get("nScoredFields")
            ctx = CheckContext(dataset_id=dataset_id, spec=spec, access_code=str(entry.get("accessCode") or ""),
                               field_names=[str(n) for n in entry.get("fieldNames") or spec.field_names],
                               n_scored_fields=int(n_scored) if n_scored else None)
            for name, check in CHECKS.items():
                found = check(ctx)
                if found is not None:
                    checked.append(name)
                    problems.extend(found)
        report.append({"datasetId": dataset_id, "checked": checked, "problems": problems})
    return {"datasets": report}


def main() -> int:
    """`python -m autosim_eval app-check`: request on stdin, report on stdout. Exit 0 after a report
    (whatever it finds), 2 on an unreadable request or an application that does not load."""
    raw = sys.stdin.read()
    try:
        req = json.loads(raw) if raw.strip() else {}
        out = check_request(req)
    except Exception as exc:  # noqa: BLE001 - reported to the control plane
        sys.stderr.write(f"autosim-eval app-check: {type(exc).__name__}: {exc}\n")
        return 2
    json.dump(out, sys.stdout, default=str)
    sys.stdout.write("\n")
    return 0
