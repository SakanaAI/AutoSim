"""Views defined by an application: plots, animations and data series of admitted versions.

An application directory may hold ``views/<dataset id>.py`` beside ``metrics/``. Every top-level
function of that module whose name starts with ``view_`` is one view, run in definition order:

``view_<name>(data, out) -> str | None``
    ``data`` is a `ViewData` (the version, the dataset's field and scalar names, the version's
    recorded metrics, and the retained validation cases of its scored rollout). ``out`` is a fresh
    directory (a ``pathlib.Path``) that belongs to this view; the view writes its files there (PNG,
    JPEG, GIF, SVG, MP4, WebM, JSON, CSV or text). The return value is an optional caption. The
    first line of the function's docstring is the view's title.

AutoSim runs the views of a dataset after each admitted version, in the data plane, reading the
version's staged rollout (``rollouts/<version>@<attempt>.npz``, ``autosim_eval/rollout_artifact.py``).
Before a run, the check of the application code (``autosim_eval/app_checks.py``, ``check_views``)
imports the file and runs every view once on training cases with the prediction equal to the truth
(`dry_run`), to find a broken view before the search starts. No prompt and no agent sees the output;
a view never changes a score.

``python -m autosim_render views`` reads one JSON request on stdin and writes one JSON response:

request  ``{"appDir", "datasetId", "outDir", "versions": [{"id", "label", "rollout", "metrics"}]}``
    Runs every view of every listed version into ``<outDir>/<version id>/<view name>/``.
    Response ``{"ok", "error", "views": [...], "versions": [{"id", "error", "views": [{"name",
    "title", "caption", "files": [{"path", "kind", "bytes"}], "seconds", "error"}]}]}``. File paths
    are relative to ``outDir``. ``ok`` is False only when the module cannot be used at all.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import inspect
import os
import shutil
import signal
import sys
import tempfile
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

#: Time limit of one view call, and of one data plane call over all views and versions.
VIEW_SECONDS = 120
CALL_SECONDS = 600
#: Output limit of one view; a view that writes more has its files removed and an error recorded.
MAX_VIEW_BYTES = 50 * 1024 * 1024
PREFIX = "view_"
KINDS = {
    ".png": "image", ".jpg": "image", ".jpeg": "image", ".gif": "image", ".svg": "image", ".webp": "image",
    ".mp4": "video", ".webm": "video",
    ".json": "data", ".csv": "data", ".txt": "data",
}


@dataclass
class ViewCase:
    """One retained validation case of a version: the arrays the scorer compared."""

    #: Target frames, float64 ``[steps, *spatial, field]``.
    truth: np.ndarray
    #: Predicted frames, float64 ``[k, *spatial, field]``; ``k < steps`` when the rollout stopped
    #: being finite.
    pred: np.ndarray
    #: The initial window the program received, float64 ``[n_input, *spatial, field]`` (None when
    #: the artifact does not hold it).
    input: np.ndarray | None
    #: The case's scalars (``scalar_names`` order) and time step.
    scalars: np.ndarray
    dt: float
    #: Number of finite predicted steps.
    finite_steps: int
    #: Position of the case in the validation split.
    index: int


@dataclass
class ViewData:
    """What a view receives for one version."""

    dataset: str
    #: The stored version id (directory names) and its name for readers.
    version: str
    label: str
    fields: list[str]
    scalar_names: list[str]
    #: The version's recorded metrics (validation RMSE, problem metrics, ...).
    metrics: dict[str, Any]
    cases: list[ViewCase]
    #: The dataset's display name, or its id.
    display_name: str = ""
    #: True for the check before the run: the prediction is the truth of training cases.
    dry_run: bool = False
    #: Facts of the staged rollout: frame precision, steps delivered and requested, validation RMSE.
    rollout: dict[str, Any] = field(default_factory=dict)


class ViewTimeout(Exception):
    """A view call exceeded its time limit."""


@dataclass
class _Module:
    path: str
    views: list[tuple[str, Callable[..., Any], str]]


def module_path(app_dir: str, dataset_id: str) -> str:
    """``<app dir>/views/<dataset id>.py``."""
    return os.path.join(app_dir, "views", f"{dataset_id}.py")


def _title(fn: Callable[..., Any], name: str) -> str:
    doc = inspect.getdoc(fn) or ""
    first = doc.strip().splitlines()[0].strip() if doc.strip() else ""
    return first or name.replace("_", " ")


def load_views(app_dir: str, dataset_id: str) -> _Module:
    """Import the view module of a dataset and list its views. Raises ValueError with the reason."""
    if not dataset_id or os.sep in dataset_id or dataset_id.startswith("."):
        raise ValueError(f"views: {dataset_id!r} is not a dataset id")
    path = module_path(app_dir, dataset_id)
    if not os.path.exists(path):
        raise ValueError(f"{path}: no such file")
    name = "autosim_views_" + hashlib.sha1(path.encode()).hexdigest()[:12]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"{path}: cannot be imported")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    # The module may import helpers that sit beside it (for example views/_common.py).
    sys.path.insert(0, os.path.dirname(path))
    try:
        spec.loader.exec_module(module)
    except Exception as exc:  # noqa: BLE001 - reported with its traceback
        raise ValueError(f"{path}: import failed: {_cause(exc)}") from exc
    finally:
        with contextlib.suppress(ValueError):
            sys.path.remove(os.path.dirname(path))
    views: list[tuple[str, Callable[..., Any], str]] = []
    for attr, fn in vars(module).items():
        if not attr.startswith(PREFIX) or not inspect.isfunction(fn) or fn.__module__ != name:
            continue
        view = attr[len(PREFIX):]
        if not view:
            raise ValueError(f"{path}: {attr} has no view name after '{PREFIX}'")
        try:
            inspect.signature(fn).bind(None, None)
        except TypeError as exc:
            raise ValueError(f"{path}: {attr} must take two arguments (data, out): {exc}") from exc
        views.append((view, fn, _title(fn, view)))
    if not views:
        raise ValueError(f"{path}: defines no view (a function named {PREFIX}<name>(data, out))")
    return _Module(path=path, views=views)


def _cause(exc: BaseException) -> str:
    """The exception and the last frames of its traceback, short enough for a log line."""
    frames = traceback.extract_tb(exc.__traceback__)[-2:]
    where = "; ".join(f"{os.path.basename(f.filename)}:{f.lineno} in {f.name}" for f in frames)
    text = f"{type(exc).__name__}: {exc}"
    return f"{text} ({where})" if where else text


@contextlib.contextmanager
def _time_limit(seconds: float):
    """Raise ViewTimeout in this thread after ``seconds`` (POSIX interval timer)."""
    if seconds <= 0 or not hasattr(signal, "setitimer"):
        yield
        return

    def _raise(_signum, _frame):
        raise ViewTimeout(f"timed out after {seconds:g} s")

    previous = signal.signal(signal.SIGALRM, _raise)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def _files(root: str, view_dir: str) -> list[dict[str, Any]]:
    out = []
    for base, _dirs, names in os.walk(view_dir):
        for n in sorted(names):
            p = os.path.join(base, n)
            out.append({"path": os.path.relpath(p, root).replace(os.sep, "/"),
                        "kind": KINDS.get(os.path.splitext(n)[1].lower(), "other"),
                        "bytes": os.path.getsize(p)})
    return sorted(out, key=lambda f: f["path"])


def _close_figures() -> None:
    """Close matplotlib figures a view left open (memory over many versions)."""
    plt = sys.modules.get("matplotlib.pyplot")
    if plt is not None:
        with contextlib.suppress(Exception):
            plt.close("all")


def run_view(fn: Callable[..., Any], name: str, title: str, data: ViewData, root: str, view_dir: str,
             seconds: float = VIEW_SECONDS) -> dict[str, Any]:
    """Run one view into a fresh ``view_dir`` and describe the result (never raises)."""
    shutil.rmtree(view_dir, ignore_errors=True)
    os.makedirs(view_dir, exist_ok=True)
    rec: dict[str, Any] = {"name": name, "title": title, "caption": None, "files": [], "seconds": 0.0, "error": None}
    t0 = time.monotonic()
    try:
        with _time_limit(seconds):
            caption = fn(data, Path(view_dir))
        if caption is not None:
            rec["caption"] = str(caption)
    except ViewTimeout as exc:
        rec["error"] = str(exc)
    except Exception as exc:  # noqa: BLE001 - a view never stops the run
        rec["error"] = _cause(exc)
    finally:
        _close_figures()
    rec["seconds"] = round(time.monotonic() - t0, 3)
    files = _files(root, view_dir)
    total = sum(f["bytes"] for f in files)
    if total > MAX_VIEW_BYTES:
        shutil.rmtree(view_dir, ignore_errors=True)
        files = []
        rec["error"] = (f"wrote {total / 1e6:.1f} MB, over the limit of {MAX_VIEW_BYTES / 1e6:.0f} MB; "
                        "its files were removed")
    rec["files"] = files
    return rec


def _spec_facts(dataset_id: str) -> dict[str, Any]:
    """Scalar names and display name from the registry (empty when the dataset is not registered)."""
    try:
        import dataset_registry  # noqa: PLC0415 - the application directories of the environment

        spec = dataset_registry.BUILTIN.get(dataset_id)
    except Exception:  # noqa: BLE001 - facts only
        spec = None
    if spec is None:
        return {}
    return {"scalar_names": list(getattr(spec, "scalar_names", None) or []),
            "display_name": getattr(spec, "display_name", "") or dataset_id,
            "fields": list(getattr(spec, "field_names", None) or [])}


def read_rollout(path: str) -> tuple[list[ViewCase], dict[str, Any]]:
    """The retained cases and the facts of a staged rollout artifact."""
    with np.load(path, allow_pickle=True) as z:
        n = int(z["n_samples"]) if "n_samples" in z else 0
        dts = np.asarray(z["dt"], dtype=np.float64).reshape(-1) if "dt" in z else np.zeros(n)
        finite = np.asarray(z["finite_steps"]).reshape(-1) if "finite_steps" in z else np.zeros(n, dtype=int)
        index = (np.asarray(z["sample_index"]).reshape(-1) if "sample_index" in z
                 else np.arange(n))
        cases = []
        for i in range(n):
            pred = np.asarray(z[f"pred_{i}"], dtype=np.float64)
            cases.append(ViewCase(
                truth=np.asarray(z[f"truth_{i}"], dtype=np.float64),
                pred=pred,
                input=np.asarray(z[f"data_in_{i}"], dtype=np.float64) if f"data_in_{i}" in z else None,
                scalars=np.asarray(z[f"scalars_{i}"], dtype=np.float64) if f"scalars_{i}" in z else np.zeros(0),
                dt=float(dts[i]) if i < dts.size else 0.0,
                finite_steps=int(finite[i]) if i < finite.size else int(pred.shape[0]),
                index=int(index[i]) if i < index.size else i,
            ))
        facts = {
            "frameDtype": str(z["frame_dtype"]) if "frame_dtype" in z else "float16",
            "deliveredSteps": int(z["delivered_steps"]) if "delivered_steps" in z else None,
            "requestedSteps": int(z["requested_steps"]) if "requested_steps" in z else None,
            "valRmse": float(z["val_rmse"]) if "val_rmse" in z and np.isfinite(float(z["val_rmse"])) else None,
            "fields": [str(f) for f in z["field_names"]] if "field_names" in z else [],
        }
    return cases, facts


def run(req: dict[str, Any]) -> dict[str, Any]:
    """Run the views of the listed versions (the ``run`` request)."""
    app_dir, dataset_id = str(req.get("appDir") or ""), str(req.get("datasetId") or "")
    out_dir = str(req.get("outDir") or "")
    try:
        if not out_dir:
            raise ValueError("views: the request names no outDir")
        mod = load_views(app_dir, dataset_id)
    except Exception as exc:  # noqa: BLE001 - reported to the control plane
        return {"ok": False, "error": str(exc), "views": [], "versions": []}
    facts = _spec_facts(dataset_id)
    deadline = time.monotonic() + float(req.get("callSeconds") or CALL_SECONDS)
    per_view = float(req.get("viewSeconds") or VIEW_SECONDS)
    versions = []
    for v in req.get("versions") or []:
        vid = str(v.get("id") or "")
        rec: dict[str, Any] = {"id": vid, "error": None, "views": []}
        versions.append(rec)
        if not vid or os.sep in vid or vid.startswith("."):
            rec["error"] = f"{vid!r} is not a version id"
            continue
        try:
            cases, rollout = read_rollout(str(v.get("rollout") or ""))
        except Exception as exc:  # noqa: BLE001
            rec["error"] = f"cannot read the staged rollout {v.get('rollout')!r}: {_cause(exc)}"
            continue
        data = ViewData(
            dataset=dataset_id, version=vid, label=str(v.get("label") or vid),
            fields=rollout.pop("fields") or facts.get("fields", []),
            scalar_names=facts.get("scalar_names", []),
            metrics=dict(v.get("metrics") or {}), cases=cases,
            display_name=facts.get("display_name", dataset_id), rollout=rollout,
        )
        for name, fn, title in mod.views:
            left = deadline - time.monotonic()
            if left <= 1:
                rec["views"].append({"name": name, "title": title, "caption": None, "files": [], "seconds": 0.0,
                                     "error": "not run: the call's time limit was reached"})
                continue
            rec["views"].append(run_view(fn, name, title, data, out_dir, os.path.join(out_dir, vid, name),
                                         min(per_view, left)))
    return {"ok": True, "error": None, "views": [{"name": n, "title": t} for n, _f, t in mod.views],
            "versions": versions}


def dry_run(mod: _Module, dataset_id: str, samples: list, seconds: float = VIEW_SECONDS) -> list[dict[str, Any]]:
    """Run every view of a loaded module once on training samples (``{"data_in", "data_out",
    "scalars", "dt"}``) with the prediction equal to the truth, into a temporary directory that is
    removed afterwards. Returns one result per view (``run_view``)."""
    facts = _spec_facts(dataset_id)
    cases = []
    for i, s in enumerate(samples):
        truth = np.asarray(s["data_out"], dtype=np.float64)
        cases.append(ViewCase(truth=truth, pred=truth.copy(),
                              input=np.asarray(s["data_in"], dtype=np.float64) if s.get("data_in") is not None else None,
                              scalars=np.asarray(s.get("scalars", []), dtype=np.float64).reshape(-1),
                              dt=float(s.get("dt", 0.0) or 0.0), finite_steps=int(truth.shape[0]), index=i))
    steps = int(cases[0].truth.shape[0]) if cases else None
    data = ViewData(dataset=dataset_id, version="dry-run", label="dry run",
                    fields=facts.get("fields", []), scalar_names=facts.get("scalar_names", []),
                    metrics={}, cases=cases, display_name=facts.get("display_name", dataset_id), dry_run=True,
                    rollout={"frameDtype": "float64", "deliveredSteps": steps, "requestedSteps": steps, "valRmse": 0.0})
    with tempfile.TemporaryDirectory(prefix="autosim-views-check-") as tmp:
        return [run_view(fn, name, title, data, tmp, os.path.join(tmp, name), seconds) for name, fn, title in mod.views]


def main(req: dict[str, Any]) -> dict[str, Any]:
    return run(req)
