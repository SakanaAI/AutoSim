"""Trusted evaluator of the `predict` protocol: examples of input and target arrays, no time axis.

``runner.run_eval`` hands a request here when its ``protocol.kind`` is ``predict``. The steps mirror the
rollout path, with the rollout-specific parts left out:

1. The dataset's access code (trusted, parent side) returns ``{"train": [...], "val": [...],
   "test": [...]}``; every example is ``{"inputs": {name: array}, "targets": {name: array}}`` with the
   declared names. A missing or empty validation split is an error: it is never replaced by train.
2. The inputs of every requested split (and, when fitting is enabled, the train targets) go to the
   sandboxed child ``predict_runner.py``, which calls the candidate's entry function. Validation,
   test and OOD targets stay here.
3. The parent checks the declared output shapes and finiteness and computes the RMSE over the outputs
   on each split (the fields the control plane already reads: ``trainRmse``, ``valRmse``, ``testRmse``,
   ``objectiveScore``, ``valRmsePerChannel`` keyed by output name), plus the problem-defined metrics of
   the dataset's metric display file (``problem_metrics.py``) on the validation examples.

The checks of the rollout protocol (amplitude band, dynamics gate, variance and spectral penalties,
in-band persistence and homogenizer controls, gate and terminal horizons, code genuineness) do not
apply. Their facets stay null, and the response lists them in ``notApplicable``.

The framework control ``train_mean`` (request ``control``) predicts the training mean of every output
for every example; it needs no candidate and is the startup health check of a `predict` dataset.
"""

from __future__ import annotations

import json
import math
import os
import sys
from typing import Any

import numpy as np

from . import fit_parameters, scratch

#: Rollout checks recorded as not applicable on every `predict` evaluation (src/protocol/problemProtocol.ts
#: `PREDICT_NOT_APPLICABLE` holds the same list).
NOT_APPLICABLE = [
    "amplitude band",
    "dynamics gate",
    "variance penalty",
    "spectral penalty",
    "in-band rollout controls (persistence, homogenizer)",
    "gate horizon",
    "terminal horizon",
    "code genuineness gate",
]


class PredictDataError(ValueError):
    """The access code returned examples that do not match the declared protocol."""


def _protocol(req: dict[str, Any]) -> dict[str, Any]:
    p = req.get("protocol") or {}
    entry = str(p.get("entry") or "predict")
    inputs = [str(n) for n in p.get("inputs") or []]
    outputs = [str(n) for n in p.get("outputs") or []]
    if not inputs or not outputs:
        raise PredictDataError("the predict protocol of this request declares no input or output names")
    extras = {str(k): str(v) for k, v in (p.get("extraOutputs") or {}).items()}
    return {"entry": entry, "inputs": inputs, "outputs": outputs, "extraOutputs": extras}


def returned_names(proto: dict[str, Any]) -> list[str]:
    """The arrays the entry function returns: the scored outputs, then the unscored extra outputs."""
    return list(proto["outputs"]) + list(proto.get("extraOutputs") or {})


def _example_arrays(example: Any, key: str, names: list[str], where: str) -> dict[str, np.ndarray]:
    if not isinstance(example, dict) or not isinstance(example.get(key), dict):
        raise PredictDataError(f"{where}: an example must be a dict with an {key!r} dict of named arrays")
    got = example[key]
    missing = [n for n in names if n not in got]
    extra = sorted(set(got) - set(names))
    if missing or extra:
        raise PredictDataError(f"{where}: {key} names {sorted(got)} differ from the declared {names}")
    out = {}
    for n in names:
        try:
            out[n] = np.asarray(got[n], dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise PredictDataError(f"{where}: {key}[{n!r}] is not a numeric array: {exc}") from exc
    return out


def load_examples(data: Any, splits: list[str], proto: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Validate and stack the access code's examples per split.

    Returns ``{split: {"n", "inputs": {name: [n, ...]}, "targets": {name: [n, ...]}, "examples"}}``
    for every requested split the data holds. Raises PredictDataError on a missing validation split, an
    empty split, undeclared or missing names, or arrays whose shape varies inside a split."""
    if not isinstance(data, dict):
        raise PredictDataError("load_samples() must return a dict of splits")
    if not data.get("val"):
        raise PredictDataError(
            "the predict protocol needs an explicit, non-empty 'val' split (validation examples); the "
            "access code returned none, and train is never used in its place")
    out: dict[str, dict[str, Any]] = {}
    for split in splits:
        examples = data.get(split)
        if examples is None:
            continue
        examples = list(examples)
        if not examples:
            raise PredictDataError(f"split {split!r} is empty")
        stacked: dict[str, dict[str, np.ndarray]] = {}
        for key, names in (("inputs", proto["inputs"]), ("targets", proto["outputs"])):
            per = [_example_arrays(ex, key, names, f"{split}[{i}]") for i, ex in enumerate(examples)]
            stacked[key] = {}
            for n in names:
                shapes = {a[n].shape for a in per}
                if len(shapes) != 1:
                    raise PredictDataError(f"split {split!r}: {key}[{n!r}] has varying shapes {sorted(shapes)}")
                stacked[key][n] = np.stack([a[n] for a in per], axis=0)
        out[split] = {"n": len(examples), "examples": examples, **stacked}
    return out


def _write_request(scratch_dir: str, by_split: dict, proto: dict, fit_enabled: bool) -> None:
    from .predict_runner import REQUEST_JSON, REQUEST_NPZ, TRAIN_NPZ  # noqa: PLC0415

    arrays: dict[str, np.ndarray] = {}
    for split, d in by_split.items():
        for name, arr in d["inputs"].items():
            arrays[f"{split}__in__{name}"] = arr
    np.savez(os.path.join(scratch_dir, REQUEST_NPZ), **arrays)
    meta = {
        "splits": list(by_split), **proto,
        "outputShapes": {s: {n: list(a.shape[1:]) for n, a in d["targets"].items()} for s, d in by_split.items()},
    }
    with open(os.path.join(scratch_dir, REQUEST_JSON), "w") as f:
        json.dump(meta, f)
    train = by_split.get("train")
    if train and fit_enabled:
        fit_arr = {f"in__{n}": a for n, a in train["inputs"].items()}
        fit_arr.update({f"out__{n}": a for n, a in train["targets"].items()})
        np.savez(os.path.join(scratch_dir, TRAIN_NPZ), **fit_arr)


def _spawn_child(scratch_dir: str, language: str) -> tuple[int, str]:
    """Run ``predict_runner`` in the same sandbox as the rollout child."""
    from . import runner  # noqa: PLC0415

    return runner._spawn_simulation_child(scratch_dir, language, child_command="predict-run")


def _rmse(pred: dict[str, np.ndarray], truth: dict[str, np.ndarray]) -> tuple[float | None, dict[str, float | None]]:
    per: dict[str, float | None] = {}
    sq, count = 0.0, 0
    for name, t in truth.items():
        p = pred.get(name)
        if p is None or p.shape != t.shape:
            return None, {}
        d = (p - t).ravel()
        per[name] = float(math.sqrt(float(np.mean(d * d)))) if d.size else None
        sq += float(np.sum(d * d))
        count += d.size
    return (float(math.sqrt(sq / count)) if count else None), per


def per_example_metrics(metrics: list, functions: dict[str, Any], profile: dict[str, Any],
                        preds: dict[str, np.ndarray], split: dict[str, Any],
                        outputs: list[str]) -> tuple[dict[str, float | None], list[str]]:
    """Values of per-example metric functions on one split, aggregated per metric.

    Each function is called once per example as ``f(pred, truth, sample, profile)``: ``pred`` and
    ``truth`` are the example's output array when the problem declares one output, and dicts of
    arrays keyed by output name when it declares several; ``sample`` is the example dict of the access
    code. A None or non-finite return leaves the example out of the aggregate; a raising function
    gives None for that metric. ``metrics`` are ``problem_metrics.MetricDefinition`` entries."""
    from . import metric_sandbox as _ms  # noqa: PLC0415
    from . import problem_metrics as pm  # noqa: PLC0415

    if metrics and _ms.isolation():
        # Sandboxed worker (`metric_sandbox.py`): this same loop, numbers returned.
        names = [m.name for m in metrics]
        raw, err = _ms.remote("predict_examples", _ms._module_path({m.name: functions[m.name] for m in metrics}),
                              {"metrics": _ms._entries(metrics), "profile": profile, "preds": preds,
                               "split": split, "outputs": list(outputs)}, len(metrics) * max(1, int(split["n"])))
        if err:
            return {k: None for k in names}, [err]
        got, more = _ms.values_of(raw, names)
        raw_notes = raw.get("notes") if isinstance(raw.get("notes"), list) else []
        return got, [t for t in (_ms.note_text(x) for x in raw_notes[:20]) if t] + more
    values: dict[str, float | None] = {}
    notes: list[str] = []
    single = len(outputs) == 1
    n = split["n"]
    for m in metrics:
        fn = functions[m.name]
        per_case: list[float] = []
        undefined = 0
        try:
            for i in range(n):
                p = {k: preds[k][i] for k in outputs}
                # Unscored extra outputs have no targets: `truth` holds the scored outputs only.
                t = {k: split["targets"][k][i] for k in outputs if k in split["targets"]}
                args = (p[outputs[0]], t[outputs[0]]) if single else (p, t)
                v = pm._number(fn(*args, split["examples"][i], profile))
                if v is None:
                    undefined += 1
                else:
                    per_case.append(v)
        except Exception as exc:  # noqa: BLE001 - a reported metric never fails an eval
            values[m.name] = None
            notes.append(f"metric {m.name} failed: {type(exc).__name__}: {exc}")
            continue
        values[m.name] = pm._aggregate(per_case, m.aggregate) if per_case else None
        if undefined:
            notes.append(f"metric {m.name} undefined on {undefined} of {n} example(s)")
    return values, notes


def _problem_metrics(req: dict[str, Any], preds: dict[str, np.ndarray], split: dict[str, Any],
                     proto: dict[str, Any]) -> tuple[dict | None, str | None, Any]:
    """Problem-defined metrics (display file ``metrics``) on the validation examples, through
    `per_example_metrics`. Returns ``(values, note, hook)``."""
    try:
        from . import runner  # noqa: PLC0415
        from . import metric_hooks as mh  # noqa: PLC0415

        profile = (runner._scoring_profile_for(req.get("datasetId")) or {}).get("metricHook")
        if not profile:
            return None, None, None
        hook = mh.hook_for(profile)
    except Exception as exc:  # noqa: BLE001 - a reported metric never fails an eval
        return None, f"problem metrics not loaded: {type(exc).__name__}: {exc}", None
    if hook is None:
        return None, None, None
    notes: list[str] = []
    if "apply_score" in hook.functions:
        notes.append(f"metric hook {hook.kind!r}: apply_score follows the rollout protocol and is not "
                     "called under predict")
    computed = hook.problem.computed() if hook.problem is not None else []
    values, more = per_example_metrics(computed, hook.problem_functions, profile, preds, split, returned_names(proto))
    notes += more
    extra: dict[str, Any] = {}
    if "skill_metrics" in hook.functions:
        # Split-level metrics (a correlation across examples, a skill score against a reference):
        # `skill_metrics(profile, rolled, samples, output_names)` once per split, with the rollout
        # hook's arguments in predict form. rolled[i]["preds"] is example i's output (an array for one
        # output, a dict by name for several), samples[i] the access code's example dict.
        out = mh._evaluate_skill(profile, predict_rolled(preds, split, proto), list(split["examples"]),
                                 returned_names(proto))
        if out.get("note"):
            notes.append(str(out["note"]))
        # Per-example problem metric values win; `skill_metrics` fills the other display keys.
        for k, v in (out.get("values") or {}).items():
            if values.get(k) is None:
                values[k] = v
        extra = {"series": out.get("series"), "notebook": out.get("notebook"), "raw": out.get("raw") or {}}
    return values, ("; ".join(notes) or None), (hook, extra)


def _goal_metrics(req: dict[str, Any], preds: dict[str, np.ndarray], split: dict[str, Any],
                  proto: dict[str, Any]) -> dict[str, Any] | None:
    """Goal metrics of a run with a scientific goal (`goal_metrics.py`) on the validation examples,
    with the convention of `per_example_metrics`. None when the run has no goal metrics."""
    from . import goal_metrics as gm  # noqa: PLC0415
    from . import problem_metrics as pm  # noqa: PLC0415

    dataset_id = req.get("datasetId")
    directory = gm.problem_dir(dataset_id)
    if directory is None:
        return None
    try:
        problem = gm.read_definitions(directory)
        module = gm._import_module(directory)
    except Exception as exc:  # noqa: BLE001 - a reported metric never fails an eval
        return {"values": None, "note": f"goal metrics not loaded: {type(exc).__name__}: {exc}"}
    functions, missing = gm.bind_each(problem, module)
    profile = gm.profile_for(dataset_id, directory, req)
    # Split metrics (`function: "skill_metrics"`) take one call over the whole validation split; the
    # others are per example.
    split_level = gm.split_metrics(problem)
    split_names = {m.name for m in split_level}
    bound = [m for m in pm.ProblemMetrics(metrics=problem.metrics).computed()
             if m.name not in missing and m.name not in split_names]
    values, notes = per_example_metrics(bound, functions, profile, preds, split, returned_names(proto))
    if split_level:
        split_vals, note = gm.split_values(module, split_level, profile, predict_rolled(preds, split, proto),
                                           list(split["examples"]), returned_names(proto))
        values.update(split_vals)
        if note:
            notes.append(note)
    for name, why in missing.items():
        values[name] = None
        notes.append(f"goal metric {name}: {why}")
    return {"values": values, "note": "; ".join(notes) or None}


def predict_rolled(preds: dict[str, np.ndarray], split: dict[str, Any], proto: dict[str, Any]) -> list[dict]:
    """The ``rolled`` records of a split-level hook under predict: ``preds`` is example i's output, an
    array for one output and a dict by name for several."""
    names = returned_names(proto)
    single = len(names) == 1
    return [{"shape_ok": True, "finite": True,
             "preds": (preds[names[0]][i] if single else {k: preds[k][i] for k in names})}
            for i in range(split["n"])]


def check_metrics(metrics: list, functions: dict[str, Any], profile: dict[str, Any],
                  train: dict[str, Any], outputs: list[str], budget_seconds: float = 1.0,
                  extra_outputs: dict[str, str] | None = None) -> dict[str, dict]:
    """Setup check of per-example metrics on training examples of a `predict` problem.

    The `predict` counterpart of `problem_metrics.check`, with the same report keys. Three predictions:
    the targets themselves (``identity``), the training mean of each output for every example
    (``trainMean``, the role persistence has for a rollout), and the first example's targets for
    every example (``firstExample``, the role of the frozen prediction). ``identityNotWorseThanPersistence``
    compares the identity with the training mean; ``separatesTruth`` says whether the identity scores
    strictly better than either control. ``train`` is a split of `load_examples`."""
    import time  # noqa: PLC0415

    from . import problem_metrics as pm  # noqa: PLC0415

    n = train["n"]
    controls = {
        "identity": {k: train["targets"][k] for k in outputs},
        "trainMean": {k: np.broadcast_to(train["targets"][k].mean(axis=0), train["targets"][k].shape).copy()
                      for k in outputs},
        "firstExample": {k: np.broadcast_to(train["targets"][k][0], train["targets"][k].shape).copy()
                         for k in outputs},
    }
    # Unscored extra outputs (for example a predictive standard deviation) have no targets: every
    # control gives them the standard deviation of their reference target over the training examples.
    for extra, like in (extra_outputs or {}).items():
        ref = train["targets"][like]
        for preds in controls.values():
            preds[extra] = np.full(ref.shape, float(np.std(ref)))
    outputs = list(outputs) + [k for k in (extra_outputs or {}) if k not in outputs]
    report: dict[str, dict] = {}
    for m in metrics:
        readings: dict[str, float | None] = {}
        slowest = 0.0
        error = None
        for label, preds in controls.items():
            t0 = time.perf_counter()
            values, notes = per_example_metrics([m], functions, profile, preds, train, outputs)
            slowest = max(slowest, (time.perf_counter() - t0) / max(1, n))
            failed = [x for x in notes if x.startswith(f"metric {m.name} failed")]
            if failed:
                error = failed[0]
                break
            readings[label] = values.get(m.name)
        finite = error is None and all(readings.get(k) is not None for k in controls)
        ident, base = readings.get("identity"), readings.get("trainMean")

        def _better(a: float, b: float) -> bool:
            margin = 1e-9 * max(abs(a), abs(b))
            return a < b - margin if m.direction == "lower" else a > b + margin

        ordered = None
        if ident is not None and base is not None:
            ordered = ident <= base if m.direction == "lower" else ident >= base
        better = [_better(ident, r) for r in (base, readings.get("firstExample"))
                  if ident is not None and r is not None]
        report[m.name] = {
            "readings": readings, "finite": finite, "identityNotWorseThanPersistence": ordered,
            "separatesTruth": any(better) if better else None,
            "slowestCallSeconds": slowest, "withinBudget": slowest <= budget_seconds, "error": error,
            "ok": bool(finite and ordered and slowest <= budget_seconds),
        }
    return report


def train_examples(access_code: str, protocol: dict[str, Any], max_cases: int) -> dict[str, Any]:
    """Up to ``max_cases`` training examples of a `predict` problem, validated and stacked as one
    split of `load_examples` (for a setup check or a summary). Raises on a failed load."""
    proto = _protocol({"protocol": protocol})
    previous = os.environ.get("AUTOSIM_INTERNAL_EVAL_SPLITS")
    os.environ["AUTOSIM_INTERNAL_EVAL_SPLITS"] = "train,val"
    try:
        from . import runner  # noqa: PLC0415

        ns = runner._exec_module(access_code, "_predict_check_access")
        load = ns.get("load_samples")
        if not callable(load):
            raise PredictDataError("access code defines no load_samples()")
        data = load()
    finally:
        if previous is None:
            os.environ.pop("AUTOSIM_INTERNAL_EVAL_SPLITS", None)
        else:
            os.environ["AUTOSIM_INTERNAL_EVAL_SPLITS"] = previous
    if isinstance(data, dict) and isinstance(data.get("train"), (list, tuple)):
        data = dict(data, train=list(data["train"])[:max(1, int(max_cases))])
    return load_examples(data, ["train"], proto)["train"]


def summarize_train(access_code: str, protocol: dict[str, Any], max_examples: int = 3,
                    max_values: int = 64) -> dict[str, Any]:
    """A training-data summary of a `predict` problem for agents that set up a problem (the role the
    observation workbench has for a rollout dataset). Training examples only.

    Returns ``{"examples": n, "inputs": {name: stats}, "targets": {name: stats}, "first": [...]}``:
    per array name the per-example ``shape``, ``min``, ``max``, ``mean``, ``std`` over all training
    examples, and the first ``max_examples`` examples as nested lists, each array cut to
    ``max_values`` values (flattened, with ``truncated`` set when cut)."""
    train = train_examples(access_code, protocol, 10**9)

    def stats(a: np.ndarray) -> dict[str, Any]:
        finite = a[np.isfinite(a)]
        return {"shape": list(a.shape[1:]), "min": float(finite.min()) if finite.size else None,
                "max": float(finite.max()) if finite.size else None,
                "mean": float(finite.mean()) if finite.size else None,
                "std": float(finite.std()) if finite.size else None,
                "nonFinite": int(a.size - finite.size)}

    def cut(a: np.ndarray) -> dict[str, Any]:
        flat = np.asarray(a, dtype=np.float64).ravel()
        return {"values": [float(v) for v in flat[:max_values]], "truncated": bool(flat.size > max_values)}

    n = min(int(max_examples), train["n"])
    return {
        "examples": int(train["n"]),
        "inputs": {k: stats(v) for k, v in train["inputs"].items()},
        "targets": {k: stats(v) for k, v in train["targets"].items()},
        "first": [{"inputs": {k: cut(v[i]) for k, v in train["inputs"].items()},
                   "targets": {k: cut(v[i]) for k, v in train["targets"].items()}} for i in range(n)],
    }


def _normalized_rmse(per_channel: dict[str, float | None], scale: dict[str, float | None]) -> float | None:
    """Mean over outputs of (RMSE of the output / standard deviation of its training targets).
    None when any output lacks either value or a training standard deviation is zero."""
    parts = []
    for name, r in per_channel.items():
        s = scale.get(name)
        if r is None or s is None or not s > 0:
            return None
        parts.append(r / s)
    return float(np.mean(parts)) if parts else None


def _primary_objective(hook: Any, values: dict[str, Any]) -> tuple[float, str] | None:
    """(objective score, metric name) from the display file's ``primary``, or None when the file names
    none, the named metric is not one of the problem's metrics, or its value is undefined."""
    name = (getattr(hook, "display", None) or {}).get("primary")
    if not isinstance(name, str) or not name:
        return None
    problem = getattr(hook, "problem", None)
    metric = next((m for m in (problem.metrics if problem is not None else []) if m.name == name), None)
    value = values.get(name)
    if metric is None or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        return None
    return (float(value) if metric.direction == "lower" else -float(value)), name


def _base_response(**over: Any) -> dict[str, Any]:
    from . import runner  # noqa: PLC0415

    resp = runner._default_response(protocol="predict", notApplicable=list(NOT_APPLICABLE))
    resp.update(over)
    return resp


def _score(req: dict[str, Any], proto: dict, by_split: dict, preds_by_split: dict,
           finite_by_split: dict, st: dict, scale: dict[str, float | None] | None = None) -> dict[str, Any]:
    finite = all(bool(np.all(f)) for f in finite_by_split.values())
    rmse: dict[str, float | None] = {}
    per_channel: dict[str, dict] = {}
    for split, d in by_split.items():
        if not bool(np.all(finite_by_split[split])):
            rmse[split] = None
            continue
        rmse[split], per_channel[split] = _rmse(preds_by_split[split], d["targets"])
    notes = []
    for split, f in finite_by_split.items():
        bad = int(np.size(f) - np.count_nonzero(f))
        if bad:
            notes.append(f"{split}: {bad} of {np.size(f)} example(s) with non-finite outputs -> no RMSE")
    val = rmse.get("val")
    resp = _base_response(
        ran=True, shapeOk=True, finite=finite,
        trainRmse=rmse.get("train"), valRmse=val, testRmse=rmse.get("test"), oodRmse=rmse.get("ood"),
        objectiveScore=val,
        scoredFieldNames=list(proto["outputs"]),
        valRmsePerChannel=per_channel.get("val") or None,
        trainRmsePerChannel=per_channel.get("train") or None,
        testRmsePerChannel=per_channel.get("test") or None,
        oodRmsePerChannel=per_channel.get("ood") or None,
        valNScoredIc=by_split["val"]["n"] if "val" in by_split and finite else None,
        valNTotalIc=by_split["val"]["n"] if "val" in by_split else None,
        # Scale-free headline for outputs of different units: per-output RMSE over the standard
        # deviation of that output's training targets, averaged over outputs.
        valNormalizedRmse=_normalized_rmse(per_channel.get("val") or {}, scale or {}) if "val" in per_channel else None,
        trainNormalizedRmse=_normalized_rmse(per_channel.get("train") or {}, scale or {}) if "train" in per_channel else None,
        testNormalizedRmse=_normalized_rmse(per_channel.get("test") or {}, scale or {}) if "test" in per_channel else None,
        predictExamples={s: int(d["n"]) for s, d in by_split.items()},
        findings=st.get("findings", ""),
        findingsTruncated=bool(st.get("findings_truncated", False)),
    )
    if "val" in by_split and finite:
        values, note, found = _problem_metrics(req, preds_by_split["val"], by_split["val"], proto)
        hook, extra = found if found is not None else (None, {})
        if values is not None:
            resp["valForecastSkill"] = {k: v for k, v in values.items() if k not in resp}
        if note:
            notes.append(note)
        if str(req.get("objective", "rmse")) == "application" and values is not None and hook is not None and "objective" in hook.functions:
            from . import metric_hooks as mh  # noqa: PLC0415

            score, onote = mh.objective_score({"hook": hook, "raw": {**extra.get("raw", {}), **values}})
            resp["objectiveScore"] = score
            if onote:
                notes.append(onote)
        elif values is not None and hook is not None:
            # The problem's own score: the display file's `primary` names one of its metrics, and the
            # metric's `direction` orients it (the objective is lower-is-better, so a `higher` metric
            # is negated). RMSE over the outputs stays computed and reported.
            primary = _primary_objective(hook, values)
            if primary is not None:
                resp["objectiveScore"], name = primary
                notes.append(f"objective: the problem's primary metric {name}")
        # Goal metrics of a run with a scientific goal (no-op without AUTOSIM_INTERNAL_PROBLEM_ROOT).
        goal = _goal_metrics(req, preds_by_split["val"], by_split["val"], proto)
        if goal is not None:
            from . import goal_metrics as gm  # noqa: PLC0415

            gm.apply_to_response(resp, goal)
        # A failure of the metric worker itself is reported apart from metric notes; `primaryAffected`
        # when the objective is computed from a metric it left without a value.
        from . import metric_sandbox as _ms  # noqa: PLC0415
        problem = getattr(hook, "problem", None)
        if str(req.get("objective", "rmse")) == "application":
            objective_metrics = [m.name for m in problem.computed()] if problem is not None else []
        else:
            primary_name = (getattr(hook, "display", None) or {}).get("primary")
            objective_metrics = [primary_name] if isinstance(primary_name, str) and primary_name else []
        worker_failure = _ms.failure_record(objective_metrics)
        if worker_failure:
            resp["metricWorkerFailure"] = worker_failure
    head = f"predict: val_rmse={val:.6g}" if isinstance(val, float) else "predict: val_rmse=n/a"
    resp["message"] = "; ".join([m for m in [head, *notes, resp.get("message", "")] if m])
    return resp


def _train_mean_predictions(by_split: dict, proto: dict[str, Any] | None = None) -> dict[str, dict[str, np.ndarray]]:
    """The train-mean control: every output's training mean for every example, and every unscored
    extra output (``proto["extraOutputs"]``, for example a predictive standard deviation) the
    standard deviation of its reference target over the training examples, per element, so that a
    metric or a hook that reads the extra output also scores the control."""
    train = by_split["train"]
    means = {n: a.mean(axis=0) for n, a in train["targets"].items()}
    for extra, like in ((proto or {}).get("extraOutputs") or {}).items():
        if like in train["targets"]:
            means[extra] = np.std(train["targets"][like], axis=0)
    return {split: {n: np.broadcast_to(m, (d["n"], *m.shape)).copy() for n, m in means.items()}
            for split, d in by_split.items()}


def _run_candidate(req: dict[str, Any], proto: dict[str, Any], language: str, by_split: dict,
                   scale: dict[str, float | None], fit_enabled: bool,
                   held_out: list[str] | tuple[str, ...] = (), keep_preds: bool = False) -> dict[str, Any]:
    """Run the candidate in the sandboxed child on ``by_split`` and score it (one evaluation)."""
    payload = sum(a.nbytes for d in by_split.values() for part in ("inputs", "targets")
                  for a in d[part].values())
    scratch_dir = scratch.make_eval_scratch(required_bytes=3 * payload)
    try:
        try:
            _write_request(scratch_dir, by_split, proto, fit_enabled)
        except Exception as e:  # noqa: BLE001
            return _base_response(message=f"example serialization failed: {type(e).__name__}: {e}")
        code_file = "run_code.jl" if language == "julia" else "run_code.py"
        with open(os.path.join(scratch_dir, code_file), "w") as f:
            f.write(req["runCode"])
        rc, stderr_tail = _spawn_child(scratch_dir, language)
        status_path = os.path.join(scratch_dir, "status.json")
        if not os.path.exists(status_path):
            msg = "predict runner timed out" if rc == -9 else "predict runner crashed"
            return _base_response(ran=(rc != -9), message=f"{msg}: {stderr_tail}".strip())
        with open(status_path) as f:
            st = json.load(f)
        status = st.get("status")
        fit_state = {
            "fitRequested": fit_enabled,
            "fitDefined": bool(st.get("fit_defined", False)),
            "fitStaged": bool(st.get("fit_staged", False)),
            "fitExecuted": bool(st.get("fit_executed", False)),
            "fitReturn": str(st.get("fit_return", "") or ""),
            "fitMutatedState": (None if st.get("fit_mutated_state") is None
                                else bool(st.get("fit_mutated_state"))),
            "fitStateDigestBefore": st.get("fit_state_digest_before") or None,
            "fitStateDigestAfter": st.get("fit_state_digest_after") or None,
            **fit_parameters.from_status(st),
        }
        if status in ("compile_error", "no_entry"):
            return _base_response(message=st.get("message", status), **fit_state)
        if status in ("killed", "runtime_error"):
            return _base_response(ran=True, message=st.get("message", status), **fit_state)
        if status != "ok":
            return _base_response(ran=True, message=f"unexpected status: {status}", **fit_state)
        shape_ok = st.get("shape_ok") or {}
        problems = st.get("problems") or {}
        if not all(bool(shape_ok.get(s)) for s in by_split):
            detail = "; ".join(f"{s}: {p}" for s, p in problems.items()) or "output shape mismatch"
            return _base_response(ran=True, shapeOk=False, message=f"predict: {detail}", **fit_state)
        from .predict_runner import RESPONSE_NPZ  # noqa: PLC0415

        z = np.load(os.path.join(scratch_dir, RESPONSE_NPZ), allow_pickle=False)
        preds = {s: {n: z[f"{s}__out__{n}"] for n in returned_names(proto)} for s in by_split}
        finite = {s: z[f"{s}__finite"] for s in by_split}
        resp = _score(req, proto, by_split, preds, finite, st, scale)
        resp.update(fit_state)
        if held_out:
            resp["heldOut"] = _held_out_scores(req, proto, by_split, preds, finite, scale, held_out)
        if keep_preds:
            # In-process callers only (the `residual` observation tool); never serialized.
            resp["_preds"] = preds
        dump = req.get("dumpRollout")
        if dump and resp.get("shapeOk") and "val" in by_split:
            try:
                stage_predict_artifact(str(dump), req, resp, proto, by_split["val"], preds["val"])
            except Exception as exc:  # noqa: BLE001 - a viewer aid never fails an evaluation
                sys.stderr.write(f"[eval] predict result archive not staged: {type(exc).__name__}: {exc}\n")
        return resp
    finally:
        scratch.drop_eval_scratch(scratch_dir)


MAX_RETAINED_CASES = 8
MAX_RETAINED_EXAMPLES = 4096


def stage_predict_artifact(path: str, req: dict[str, Any], resp: dict[str, Any], proto: dict[str, Any],
                         split: dict[str, Any], preds: dict[str, np.ndarray]) -> None:
    """The result view of a `predict` evaluation, staged where the loop asks for the retained rollout
    (``dumpRollout``): predictions and targets of the validation examples (capped), and the inputs,
    targets and predictions of the first cases. Read by the media worker (`autosim_render/predict_media.py`).
    Provenance as for the rollout archive: the source hash is measured from ``runCode``."""
    import hashlib  # noqa: PLC0415

    n = min(int(split["n"]), MAX_RETAINED_EXAMPLES)
    k = min(n, MAX_RETAINED_CASES)
    arrays: dict[str, Any] = {
        "predict_format": np.int64(1),
        "simulation_id": np.array(str(req.get("simulationId", ""))),
        "code_md5": np.array(hashlib.md5(str(req.get("runCode", "")).encode("utf-8")).hexdigest()),  # noqa: S324
        "dataset_id": np.array(str(req.get("datasetId", ""))),
        "language": np.array(str(req.get("language", "python"))),
        "field_names": np.array(list(req.get("fieldNames") or proto["outputs"]), dtype=object),
        "input_names": np.array(list(proto["inputs"]), dtype=object),
        "output_names": np.array(list(proto["outputs"]), dtype=object),
        "n_samples": np.int64(k),
        "n_examples": np.int64(n),
        "val_rmse": np.float64(resp.get("valRmse") if resp.get("valRmse") is not None else np.nan),
    }
    for name in proto["outputs"]:
        arrays[f"all_target__{name}"] = np.asarray(split["targets"][name][:n], dtype=np.float32)
        arrays[f"all_pred__{name}"] = np.asarray(preds[name][:n], dtype=np.float32)
        arrays[f"case_target__{name}"] = np.asarray(split["targets"][name][:k], dtype=np.float32)
        arrays[f"case_pred__{name}"] = np.asarray(preds[name][:k], dtype=np.float32)
    for name in proto["inputs"]:
        arr = np.asarray(split["inputs"][name], dtype=np.float32)
        arrays[f"case_input__{name}"] = arr[:k]
        if arr[:n].nbytes <= 512 * 1024:
            arrays[f"all_input__{name}"] = arr[:n]
    tmp = path + ".tmp"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp + ".npz", path)


def _refit_splits(req: dict[str, Any]) -> list[str]:
    return [str(n) for n in (req.get("protocol") or {}).get("refitSplits") or []]


def _refit_scoring(req: dict[str, Any]) -> dict[str, list[str]]:
    """Held-out splits on which each refit is also scored (``refitScoring``: refit split -> splits)."""
    raw = (req.get("protocol") or {}).get("refitScoring") or {}
    return {str(k): [str(n) for n in v] for k, v in raw.items()} if isinstance(raw, dict) else {}


def _held_out_scores(req: dict[str, Any], proto: dict[str, Any], by_split: dict, preds: dict, finite: dict,
                     scale: dict[str, float | None], held_out: list[str] | tuple[str, ...]) -> dict[str, Any]:
    """Scores of one fit on further held-out splits (cross-period scoring of a refit): per split the
    example count, RMSE over the outputs, the normalized RMSE, the RMSE per output, and the problem and
    goal metrics (per example and split-level). Targets stay here; the child received inputs only."""
    out: dict[str, Any] = {}
    for name in held_out:
        d = by_split[name]
        ok = bool(np.all(finite[name]))
        rmse, per = _rmse(preds[name], d["targets"]) if ok else (None, {})
        metrics: dict[str, Any] = {}
        if ok:
            values, _note, _found = _problem_metrics(req, preds[name], d, proto)
            metrics.update({k: v for k, v in (values or {}).items()})
            goal = _goal_metrics(req, preds[name], d, proto)
            if goal is not None and isinstance(goal.get("values"), dict):
                metrics.update({k: v for k, v in goal["values"].items() if k not in metrics})
        out[name] = {"examples": int(d["n"]), "finite": ok, "rmse": rmse,
                     "normalizedRmse": _normalized_rmse(per, scale) if ok else None,
                     "rmsePerOutput": per or None, "metrics": metrics}
    return out


def _refits(req: dict[str, Any], proto: dict[str, Any], language: str, loaded: dict,
            scale: dict[str, float | None]) -> dict[str, Any]:
    """Refit mode (request ``refit: true``): fit the candidate once on each refit split the problem
    declares (``refitSplits``, for example an earlier and a later period), each in its own fresh child,
    and score each fit on the validation examples.

    One program, several fits: the response carries ``refits[<split>]`` with the fitted parameters
    (the candidate's ``parameters()``), its findings, train and validation RMSE, the normalized RMSE
    (scaled by the main training split, so the fits are comparable) and the problem and goal metrics;
    and ``refitMetrics``, the values of the metric hook's optional ``refit_metrics(refits, profile)``,
    which compares the fits (for example the change of a fitted coupling between periods)."""
    import hashlib  # noqa: PLC0415

    splits = _refit_splits(req)
    if not splits:
        return _base_response(message="predict refit: the protocol declares no refitSplits")
    if not bool(req.get("fit", True)):
        return _base_response(message="predict refit: fitting is off for this run")
    scoring = _refit_scoring(req)
    missing = [n for n in splits + [h for v in scoring.values() for h in v] if n not in loaded]
    if missing:
        return _base_response(message=f"predict refit: the access code returned no split {missing}")
    refits: dict[str, Any] = {}
    for split in splits:
        part = loaded[split]
        digest = hashlib.sha256()
        for name in sorted(part["targets"]):
            digest.update(name.encode() + b"\0" + np.ascontiguousarray(part["targets"][name]).tobytes())
        held = [h for h in scoring.get(split, []) if h != "val"]
        r = _run_candidate(dict(req), proto, language,
                           {"train": part, "val": loaded["val"], **{h: loaded[h] for h in held}}, scale, True,
                           held_out=held)
        refits[split] = {
            "examples": int(part["n"]), "targetsSha256": digest.hexdigest(),
            "ran": bool(r.get("ran")), "shapeOk": bool(r.get("shapeOk")), "finite": bool(r.get("finite")),
            "fitExecuted": bool(r.get("fitExecuted", False)),
            "trainRmse": r.get("trainRmse"), "valRmse": r.get("valRmse"),
            "valNormalizedRmse": r.get("valNormalizedRmse"),
            "metrics": dict(r.get("valForecastSkill") or {}),
            "parameters": r.get("fitParameters"), "parametersStatus": r.get("fitParametersStatus"),
            "findings": str(r.get("fitReturn", "") or ""), "message": str(r.get("message", "") or ""),
            "heldOut": r.get("heldOut") or {},
        }
    comparison, note = _refit_comparison(req, refits)
    ok = all(v["ran"] and v["shapeOk"] and v["finite"] and v["fitExecuted"] for v in refits.values())
    parts = [f"{k}: val_rmse={v['valRmse']:.6g}" if isinstance(v["valRmse"], float) else f"{k}: not scored"
             for k, v in refits.items()]
    return _base_response(ran=True, shapeOk=ok, finite=ok, refits=refits, refitMetrics=comparison,
                          message="; ".join(["predict refit", *parts, *([note] if note else [])]))


def _refit_comparison(req: dict[str, Any], refits: dict[str, Any]) -> tuple[dict[str, float | None], str | None]:
    """The metric hook's ``refit_metrics(refits, profile) -> (values, note)``, values named like
    validation metrics (``val`` and a capital letter or ``_``); ({}, None) without the function."""
    import re  # noqa: PLC0415

    try:
        from . import runner  # noqa: PLC0415
        from . import metric_hooks as mh  # noqa: PLC0415
        from . import problem_metrics as pm  # noqa: PLC0415

        profile = (runner._scoring_profile_for(req.get("datasetId")) or {}).get("metricHook")
        hook = mh.hook_for(profile) if profile else None
        fn = getattr(hook.module, "refit_metrics", None) if hook is not None else None
        if not callable(fn):
            return {}, None
        raw = fn(refits, profile)
    except Exception as exc:  # noqa: BLE001 - a comparison never fails the refit evaluation
        return {}, f"refit_metrics failed: {type(exc).__name__}: {exc}"
    values, note = (raw if isinstance(raw, tuple) else (raw, None))
    out: dict[str, float | None] = {}
    bad = []
    for k, v in (values or {}).items():
        if re.match(r"^val[A-Z_]", str(k)):
            out[str(k)] = pm._number(v)
        else:
            bad.append(str(k))
    notes = [n for n in [note, f"refit_metrics names must start with 'val': {bad}" if bad else None] if n]
    return out, ("; ".join(str(n) for n in notes) or None)


def run_predict_eval(req: dict[str, Any]) -> dict[str, Any]:
    """Evaluate one `predict` request; returns a camelCase EvalResponse dict."""
    try:
        proto = _protocol(req)
    except PredictDataError as exc:
        return _base_response(message=f"predict protocol: {exc}")
    language = str(req.get("language") or "python").lower()
    control = req.get("control")
    if control not in (None, "train_mean"):
        return _base_response(message=f"predict protocol: unknown control {control!r}")
    want = list(req.get("splits") or ["train", "val", "test"])
    if control == "train_mean" and "train" not in want:
        want = ["train", *want]
    if "val" not in want:
        want.append("val")  # selection and admission read the validation split on every evaluation
    if req.get("seed") is not None:
        os.environ["AUTOSIM_INTERNAL_EVAL_SEED"] = str(int(req["seed"]))
    # The parent also loads the training split when it is not requested: the scale of each output
    # (`valNormalizedRmse`) is the standard deviation of its training targets. The child receives
    # only the requested splits.
    load_splits = want if "train" in want else ["train", *want]
    if req.get("refit"):
        # Refit mode: the declared refit splits and their held-out scoring splits are loaded beside
        # train and val (see `_refits`).
        extra = _refit_splits(req) + [h for v in _refit_scoring(req).values() for h in v]
        load_splits = load_splits + [n for n in dict.fromkeys(extra) if n not in load_splits]
    os.environ["AUTOSIM_INTERNAL_EVAL_SPLITS"] = ",".join(load_splits)
    try:
        from . import runner  # noqa: PLC0415

        ns = runner._exec_module(req["accessCode"], "_access")
        load = ns.get("load_samples")
        if not callable(load):
            return _base_response(message="access code defines no load_samples()")
        loaded = load_examples(load(), load_splits, proto)
    except Exception as e:  # noqa: BLE001
        return _base_response(message=f"access code failed: {type(e).__name__}: {e}")
    scale = ({n: float(np.std(a)) for n, a in loaded["train"]["targets"].items()}
             if "train" in loaded else {})
    by_split = {s: loaded[s] for s in want if s in loaded}

    if control == "train_mean":
        if "train" not in by_split:
            return _base_response(message="train_mean control: the access code returned no train split")
        preds = _train_mean_predictions(by_split, proto)
        finite = {s: np.ones(d["n"], dtype=bool) for s, d in by_split.items()}
        return _score(req, proto, by_split, preds, finite, {}, scale)

    if language != "python":
        guard = runner._julia_eval_guard() if language == "julia" else (
            f"unsupported simulation language {language!r}: only python (and gated julia) are runnable.")
        if guard is not None:
            sys.stderr.write(f"[eval] {guard}\n")
            return _base_response(message=guard)

    fit_enabled = bool(req.get("fit", True))
    if req.get("refit"):
        return _refits(req, proto, language, loaded, scale)
    return _run_candidate(req, proto, language, by_split, scale, fit_enabled)
