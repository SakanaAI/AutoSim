"""Metric functions in a sandboxed worker process (``AUTOSIM_INTERNAL_METRIC_SANDBOX=on``).

Problem-defined and goal metric functions can be written by an agent at setup. By default they run
in the trusted evaluator parent, as an application's metric hook does. With
``AUTOSIM_INTERNAL_METRIC_SANDBOX=on`` and bubblewrap available, every call of them runs in a worker process
instead:

- the parent writes the predictions, targets and sample records of the split it scores into a fresh
  scratch directory (``payload.json`` and ``arrays.npz``) and starts ``python -m autosim_eval
  metric-worker <scratch>`` under bubblewrap: the file system read-only except the scratch
  directory, a private ``/tmp`` and ``/dev``, no network (``--unshare-net``), its own PID namespace,
  the dataset roots replaced by empty directories, a clean environment (no credentials), a CPU
  limit and a wall-clock timeout (60 s plus 3 s per metric call);
- the worker runs the same framework function the parent would (``problem_metrics.evaluate``,
  ``problem_metrics.check``, ``goal_metrics.split_values``, ``goal_metrics._check_split`` or
  ``predict_eval.per_example_metrics``) and writes ``result.json``;
- the parent reads back numbers only: values of the declared metric names (anything else is None
  with a note), notes cut to a length, a result file over 1 MB refused; it recomputes the pass flags
  of a setup check from the returned readings; then it deletes the scratch directory, so nothing
  the worker wrote survives the call. A crash, a timeout or an unreadable result gives None for
  every metric of the call and a note, as a raising metric does in the parent.

The worker sees validation targets (a metric needs them). It does not see the dataset roots, the
problem root's other files are readable, and an application directory stays readable so that a
metric module can import the application's hook. Without bubblewrap (macOS) the functions run in
the parent as before; the run records which path it used (``run.json`` ``metricSandbox``).
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from typing import Any

MODE_ENV = "AUTOSIM_INTERNAL_METRIC_SANDBOX"
#: Wall-clock and CPU limit of one worker: a start-up allowance plus a per-call allowance.
WORKER_BASE_SECONDS = 60
WORKER_SECONDS_PER_CALL = 3
WORKER_ENV = "AUTOSIM_INTERNAL_METRIC_WORKER"
MAX_RESULT_BYTES = 1_000_000
MAX_NOTE_CHARS = 2000

_BWRAP: bool | None = None


def _bwrap() -> bool:
    global _BWRAP
    if _BWRAP is None:
        from . import sandbox  # noqa: PLC0415

        _BWRAP = sandbox.bwrap_available()
    return _BWRAP


def isolation() -> str | None:
    """How metric functions run in this process: ``"bwrap"`` (sandboxed worker), ``"unconfined"``
    (worker process without kernel isolation; tests only, ``AUTOSIM_INTERNAL_METRIC_SANDBOX=unconfined``), or
    None (in this process: the option is off, bubblewrap is missing, or this is the worker)."""
    if os.environ.get(WORKER_ENV):
        return None
    mode = os.environ.get(MODE_ENV, "off").strip().lower()
    if mode == "unconfined":
        return "unconfined"
    if mode == "on" and _bwrap():
        return "bwrap"
    return None


# ── payload packing ──────────────────────────────────────────────────────────────────────────────

def _pack(obj: Any, arrays: dict[str, Any]) -> Any:
    import numpy as np  # noqa: PLC0415

    if isinstance(obj, np.ndarray):
        key = f"a{len(arrays)}"
        arrays[key] = obj
        return {"__nd__": key}
    if isinstance(obj, np.generic):
        key = f"a{len(arrays)}"
        arrays[key] = np.asarray(obj)
        return {"__np__": key}
    if isinstance(obj, dict):
        return {"__dict__": [[_pack(k, arrays), _pack(v, arrays)] for k, v in obj.items()]}
    if isinstance(obj, (list, tuple)):
        return {"__list__": [_pack(v, arrays) for v in obj], "tuple": isinstance(obj, tuple)}
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return {"__float__": repr(obj)}
    return {"__unsupported__": type(obj).__name__}


def _unpack(obj: Any, arrays: Any) -> Any:
    if isinstance(obj, dict):
        if "__nd__" in obj:
            return arrays[obj["__nd__"]]
        if "__np__" in obj:
            return arrays[obj["__np__"]][()]
        if "__dict__" in obj:
            return {_unpack(k, arrays): _unpack(v, arrays) for k, v in obj["__dict__"]}
        if "__list__" in obj:
            items = [_unpack(v, arrays) for v in obj["__list__"]]
            return tuple(items) if obj.get("tuple") else items
        if "__float__" in obj:
            return float(obj["__float__"])
        if "__unsupported__" in obj:
            return None
    return obj


def _entries(metrics: list) -> list[dict[str, Any]]:
    """Metric definitions (``problem_metrics.MetricDefinition``) as display-file entries."""
    return [{"name": m.name, "title": m.title, "description": m.description, "unit": m.unit,
             "direction": m.direction, "function": m.function, "aggregate": m.aggregate,
             "builtin": m.builtin} for m in metrics]


def _module_path(functions: dict[str, Any] | None = None, module: Any = None) -> str | None:
    if module is not None:
        return getattr(module, "__file__", None)
    for fn in (functions or {}).values():
        mod = sys.modules.get(getattr(fn, "__module__", "") or "")
        path = getattr(mod, "__file__", None)
        if path:
            return path
    return None


# ── parent side ──────────────────────────────────────────────────────────────────────────────────

def _blocked_roots() -> list[str]:
    from . import sandbox  # noqa: PLC0415

    roots = sandbox.blocked_roots()
    try:
        import dataset_registry  # noqa: PLC0415

        for app in dataset_registry.APPLICATIONS:
            roots += [r for r in app.data_roots() if os.path.isdir(r)]
    except Exception:  # noqa: BLE001 - registry optional
        pass
    py_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return sandbox.without_runtime(roots, [py_dir, os.path.dirname(os.path.dirname(os.path.abspath(sys.executable)))])


def _worker_env(scratch: str) -> dict[str, str]:
    py_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": scratch, "TMPDIR": scratch,
           "PYTHONPATH": py_dir, "PYTHONDONTWRITEBYTECODE": "1", WORKER_ENV: "1",
           "LANG": os.environ.get("LANG", "C.UTF-8")}
    for k in ("AUTOSIM_APP_DIR", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        if os.environ.get(k):
            env[k] = os.environ[k]
    return env


def _argv(scratch: str, mode: str, module_path: str) -> list[str]:
    inner = [sys.executable or "python3", "-m", "autosim_eval", "metric-worker", scratch]
    if mode != "bwrap":
        return inner
    # `/tmp` is private (node-local split caches of other runs hold decoded targets); the metric
    # module's directory and the application's helper directory beside it (`<app>/lib`, where
    # `problem-new` copies metric helpers) are bound read-only after it, in case they live under
    # `/tmp`.
    module_dir = os.path.dirname(os.path.abspath(module_path))
    argv = ["bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp",
            "--ro-bind", module_dir, module_dir]
    lib_dir = os.path.join(os.path.dirname(module_dir), "lib")
    if os.path.isdir(lib_dir):
        argv += ["--ro-bind", lib_dir, lib_dir]
    argv += ["--bind", scratch, scratch, "--unshare-net",
             "--unshare-pid", "--die-with-parent", "--new-session", "--chdir", scratch]
    for root in _blocked_roots():
        argv += ["--tmpfs", root]
    return argv + inner


# Worker failures of this process (one evaluation request per evaluator process): the error and the
# metrics it left without a value. A failure of the worker itself (it could not start, enter its
# scratch directory, finish in time or return a readable result) is a framework failure; a metric
# that is undefined for a program, or that raises, is not one and is not recorded here.
_FAILURES: list[dict[str, Any]] = []


def _failed(error: str, args: dict[str, Any]) -> tuple[None, str]:
    names = [str(m.get("name")) for m in (args.get("metrics") or []) if isinstance(m, dict) and m.get("name")]
    _FAILURES.append({"error": error, "metrics": names})
    return None, error


def take_failures() -> list[dict[str, Any]]:
    """The worker failures recorded since the last call, removed."""
    out = list(_FAILURES)
    _FAILURES.clear()
    return out


def failure_record(primary: list[str]) -> dict[str, Any] | None:
    """The response's ``metricWorkerFailure``: the first worker error, every metric left without a
    value, and whether a metric the objective is computed from (``primary``) is among them."""
    failures = take_failures()
    if not failures:
        return None
    metrics = sorted({n for f in failures for n in f["metrics"]})
    return {"error": failures[0]["error"][:1000], "metrics": metrics, "failures": len(failures),
            "primaryAffected": any(n in metrics for n in primary)}


def _blocked_parent(path: str) -> str | None:
    """The blocked root (dataset, application data or `AUTOSIM_INTERNAL_SANDBOX_BLOCK` path) that contains
    ``path``, or None. Inside one, the worker's own scratch directory is hidden by the empty tmpfs that
    replaces that root."""
    real = os.path.realpath(path)
    for root in _blocked_roots():
        r = os.path.realpath(root)
        if real == r or real.startswith(r.rstrip(os.sep) + os.sep):
            return r
    return None


def remote(op: str, module_path: str | None, args: dict[str, Any], calls: int) -> tuple[Any, str | None]:
    """Run ``op`` in a sandboxed worker and return ``(raw result, error)``. ``calls`` sizes the time
    limits (one second per metric call, plus start-up). Every error is recorded (`take_failures`)."""
    import numpy as np  # noqa: PLC0415

    mode = isolation() or "unconfined"
    if not module_path:
        return _failed("metric worker: the metric module has no file", args)
    root = os.environ.get("AUTOSIM_EVAL_SCRATCH_DIR") or None
    scratch = tempfile.mkdtemp(prefix="autosim-metric-", dir=root if root and os.path.isdir(root) else None)
    if mode == "bwrap":
        blocked = _blocked_parent(scratch)
        if blocked:
            shutil.rmtree(scratch, ignore_errors=True)
            return _failed(f"metric worker: its scratch directory {scratch} is inside the blocked path {blocked} "
                           "(a dataset or application data root, or AUTOSIM_INTERNAL_SANDBOX_BLOCK), which the sandbox "
                           "replaces by an empty directory; set AUTOSIM_EVAL_SCRATCH_DIR outside the blocked paths", args)
    wall = WORKER_BASE_SECONDS + WORKER_SECONDS_PER_CALL * max(1, calls)
    try:
        arrays: dict[str, Any] = {}
        payload = {"op": op, "module": os.path.abspath(module_path), "cpuSeconds": wall,
                   "args": _pack(args, arrays)}
        with open(os.path.join(scratch, "payload.json"), "w", encoding="utf-8") as fh:
            json.dump(payload, fh)
        np.savez(os.path.join(scratch, "arrays.npz"), **arrays)
        try:
            proc = subprocess.run(_argv(scratch, mode, module_path), env=_worker_env(scratch), cwd=scratch,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=wall)
        except subprocess.TimeoutExpired:
            return _failed(f"metric worker timed out after {wall} s", args)
        path = os.path.join(scratch, "result.json")
        if not os.path.isfile(path):
            tail = (proc.stderr or b"").decode("utf-8", "replace")[-400:]
            return _failed(f"metric worker exited {proc.returncode} without a result: {tail}", args)
        if os.path.getsize(path) > MAX_RESULT_BYTES:
            return _failed(f"metric worker result over {MAX_RESULT_BYTES} bytes; refused", args)
        try:
            with open(path, encoding="utf-8") as fh:
                return json.load(fh), None
        except Exception as exc:  # noqa: BLE001
            return _failed(f"metric worker result unreadable: {type(exc).__name__}", args)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def number(v: Any) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    f = float(v)
    return f if math.isfinite(f) else None


def note_text(v: Any) -> str | None:
    if v is None:
        return None
    s = v if isinstance(v, str) else json.dumps(v)[:MAX_NOTE_CHARS]
    return s[:MAX_NOTE_CHARS] or None


def values_of(raw: Any, names: list[str]) -> tuple[dict[str, float | None], list[str]]:
    """Validated values of the declared names from a worker result; notes for anything dropped."""
    notes: list[str] = []
    got = raw.get("values") if isinstance(raw, dict) else None
    if not isinstance(got, dict):
        return {n: None for n in names}, ["metric worker returned no values"]
    out: dict[str, float | None] = {}
    for n in names:
        v = got.get(n)
        out[n] = number(v)
        if v is not None and out[n] is None:
            notes.append(f"metric {n}: the worker returned a non-number; None")
    extra = sorted(set(got) - set(names))
    if extra:
        notes.append(f"metric worker returned undeclared names, dropped: {', '.join(map(str, extra[:5]))}")
    return out, notes


def check_report(raw: Any, metrics: list, budget: float) -> dict[str, dict[str, Any]]:
    """A setup-check report from a worker result, its flags recomputed from the readings."""
    rep = raw.get("report") if isinstance(raw, dict) else None
    rep = rep if isinstance(rep, dict) else {}
    out: dict[str, dict[str, Any]] = {}
    for m in metrics:
        r = rep.get(m.name) if isinstance(rep.get(m.name), dict) else {}
        readings_raw = r.get("readings") if isinstance(r.get("readings"), dict) else {}
        readings = {k: number(readings_raw.get(k)) for k in readings_raw if isinstance(k, str)}
        labels = list(readings)
        ident = readings.get("identity")
        base_label = "persistence" if "persistence" in readings else "trainMean"
        other_label = "frozen" if "frozen" in readings else "firstExample"
        base, other = readings.get(base_label), readings.get(other_label)
        finite = all(readings.get(k) is not None for k in labels) and len(labels) >= 3
        slowest = number(r.get("slowestCallSeconds")) or 0.0
        limit = number(r.get("budgetSeconds")) or budget

        def better(a: float, b: float) -> bool:
            margin = 1e-9 * max(abs(a), abs(b))
            return a < b - margin if m.direction == "lower" else a > b + margin

        ordered = None if ident is None or base is None else (ident <= base if m.direction == "lower" else ident >= base)
        sep = [better(ident, x) for x in (base, other) if ident is not None and x is not None]
        error = note_text(r.get("error"))
        report = {"readings": readings, "finite": bool(finite and error is None),
                  "identityNotWorseThanPersistence": ordered, "separatesTruth": any(sep) if sep else None,
                  "slowestCallSeconds": slowest, "withinBudget": slowest <= limit, "error": error,
                  "ok": bool(finite and error is None and ordered and slowest <= limit)}
        if r.get("split"):
            report["split"] = True
        for key in ("definedCases", "cases"):
            n = r.get(key)
            if isinstance(n, int) and not isinstance(n, bool) and 0 <= n <= 1_000_000:
                report[key] = n
        out[m.name] = report
    return out


# ── worker side ──────────────────────────────────────────────────────────────────────────────────

def _limit_cpu(seconds: int) -> None:
    try:
        import resource  # noqa: PLC0415

        resource.setrlimit(resource.RLIMIT_CPU, (seconds, seconds + 5))
    except Exception:  # noqa: BLE001
        pass


def preflight() -> dict[str, Any]:
    """Start one worker the way an evaluation does (same sandbox, scratch directory and limits) and
    check that it answers. ``{"ok": true, "isolation": ...}``, or ``{"ok": false, "error": ...}`` with
    the worker's error text (for example a scratch directory it cannot enter). Nothing to check when
    the metric functions run in the evaluator parent."""
    mode = isolation()
    if not mode:
        return {"ok": True, "isolation": "in-parent"}
    root = os.environ.get("AUTOSIM_EVAL_SCRATCH_DIR") or None
    holder = tempfile.mkdtemp(prefix="autosim-metric-preflight-", dir=root if root and os.path.isdir(root) else None)
    try:
        module = os.path.join(holder, "preflight_metrics.py")
        with open(module, "w", encoding="utf-8") as fh:
            fh.write("# start-up check of the metric worker\n")
        raw, err = remote("ping", module, {}, 1)
        take_failures()
        if err:
            return {"ok": False, "isolation": mode, "error": err}
        if not isinstance(raw, dict) or raw.get("values") != {}:
            return {"ok": False, "isolation": mode, "error": "metric worker answered the start-up check with no result"}
        return {"ok": True, "isolation": mode}
    finally:
        shutil.rmtree(holder, ignore_errors=True)


def worker_main(scratch: str) -> int:
    """``python -m autosim_eval metric-worker <scratch>``: run one operation on the payload."""
    import importlib.util  # noqa: PLC0415

    import numpy as np  # noqa: PLC0415

    from . import goal_metrics, predict_eval  # noqa: PLC0415
    from . import problem_metrics as pm  # noqa: PLC0415

    with open(os.path.join(scratch, "payload.json"), encoding="utf-8") as fh:
        payload = json.load(fh)
    _limit_cpu(int(payload.get("cpuSeconds", 120)))
    arrays = np.load(os.path.join(scratch, "arrays.npz"), allow_pickle=False)
    args = _unpack(payload["args"], arrays)
    spec = importlib.util.spec_from_file_location("autosim_metric_worker_module", payload["module"])
    module = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    sys.modules["autosim_metric_worker_module"] = module
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    if payload["op"] == "ping":  # the start-up check (`preflight`): the worker runs and answers
        with open(os.path.join(scratch, "result.json"), "w", encoding="utf-8") as fh:
            json.dump({"values": {}}, fh)
        return 0
    problem = pm.parse({"metrics": args.pop("metrics")}, "metric worker")
    functions, missing = goal_metrics.bind_each(problem, module)
    op = payload["op"]
    out: dict[str, Any]
    if op == "evaluate":
        values, note = pm.evaluate(problem, functions, args["profile"], args["rolled"], args["samples"])
        out = {"values": values, "note": note}
    elif op == "check":
        report = pm.check(problem, functions, args["profile"], args["samples"], args["budget"])
        for r in report.values():
            r["budgetSeconds"] = args["budget"]
        out = {"report": report}
    elif op == "split":
        values, note = goal_metrics.split_values(module, problem.computed(), args["profile"], args["rolled"],
                                                 args["samples"], args["fieldNames"])
        out = {"values": values, "note": note}
    elif op == "check_split":
        report = goal_metrics._check_split(module, problem.computed(), args["profile"], args["samples"],
                                           args["budget"], args["fieldNames"])
        for r in report.values():
            r["budgetSeconds"] = args["budget"] * max(1, len(args["samples"]))
        out = {"report": report}
    elif op == "predict_examples":
        values, notes = predict_eval.per_example_metrics(problem.computed(), functions, args["profile"],
                                                       args["preds"], args["split"], args["outputs"])
        out = {"values": values, "notes": notes}
    else:
        out = {"error": f"unknown operation {op!r}"}
    if missing:
        out["missing"] = missing
    with open(os.path.join(scratch, "result.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, default=lambda o: None)
    return 0
