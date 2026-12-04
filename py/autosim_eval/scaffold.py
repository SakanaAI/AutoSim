"""Scaffold a rollout problem from a data file and a short draft (``autosim problem new``).

The user gives the trajectories (an npz of named arrays with the trajectory axis first, or a
directory of such npz files) and a draft (schema ``autosim-problem/1``): the names of the field,
scalar and static arrays, units and a description, the time step, the window sizes and a split rule.
The framework cuts the windows, makes the splits, writes a loadable application directory
(``docs/applications.md``, "Your own problem in five steps") and runs the setup checks. The draft
names no code; the access file is generated. The rollout keys of the draft, the windows and the split
rules are in ``scaffold_rollout.py``; this module holds the data loading, the shared draft keys (goal,
metric draft, evaluator-only arrays), the refusals, the warning on generic field names and the written
files common to every problem.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA = "autosim-problem/1"
_ID = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
DRAFT_KEYS = {"schema", "id", "name", "description", "displayName", "allowDuplicates", "goal", "metrics", "aux",
              "split", "fields", "fieldsArray", "scalars", "staticFields", "dt", "windows", "penalties",
              "defaultMetric"}
METRIC_DRAFT_KEYS = {"file", "helpers", "functions"}
METRIC_ENTRY_KEYS = {"name", "function", "direction", "unit", "description", "title", "aggregate"}
#: Keys of an earlier draft format, refused with the reason so the owner can delete them.
REMOVED_DRAFT_KEYS = {"protocol": "every problem is a rollout problem"}
REMOVED_METRIC_ENTRY_KEYS = {"enabled": "every listed metric is computed"}
BUILTIN_NAMES = {"valRmse", "trainRmse", "testRmse"}
_METRIC_NAME = re.compile(r"^val[A-Z_][A-Za-z0-9_]*$")
GOAL_KEYS = {"question", "hypothesis", "criteria"}
KEY_HINT = re.compile(r"(group|event|station|site|well|subject|patient|year|date|time|day|month|origin|epoch)",
                      re.IGNORECASE)
#: Placeholder words that say nothing about the quantity a field holds (``generic_field_names``).
GENERIC_STEMS = ("field", "channel", "chan", "ch", "var", "variable", "feature", "feat", "column", "col",
                 "data", "array", "arr", "value", "val", "signal", "sig", "component", "comp", "series",
                 "quantity", "dim", "state", "input", "output", "obs", "target")
_GENERIC_NAME = re.compile(r"^(?:.|_?\d+|(?:[a-z]|(?:" + "|".join(GENERIC_STEMS) + r")s?)[_\- ]?\d*)$",
                           re.IGNORECASE)


class ScaffoldError(ValueError):
    """The draft or the data cannot make a problem; the message says why."""


def generic_field_names(names: list[str]) -> list[str]:
    """The names of ``names`` that do not say which quantity a field holds: one character (``u``,
    ``y``, ``T``), a number (``0``, ``_1``), or a placeholder word of ``GENERIC_STEMS`` (or its plural)
    or a single letter, alone or followed by a number (``field``, ``field_0``, ``channels1``, ``var2``,
    ``f0``, ``x1``). Case is ignored. The viewer, the plots and the agent prompts show field names as
    written."""
    return [n for n in names if _GENERIC_NAME.match(str(n))]


def field_name_warnings(names: list[str]) -> list[dict[str, str]]:
    """The warning of the scaffold report on generic field names (empty when every name is specific).
    Advisory: the command writes the same files either way."""
    generic = generic_field_names(names)
    if not generic:
        return []
    return [{
        "message": f"generic field names {', '.join(generic)} (one character, a number, or a placeholder such as "
                   "field_0, channel_1, var2, x1): the viewer, the plots and the agent prompts show these names "
                   "as written, and they do not say what each field holds",
        "fix": "name each field after the quantity it holds (for example sea_surface_temperature), from the "
               "problem description or the data file's metadata, in \"fields\" of the draft and in the .npz "
               "array of the same name, then rerun autosim problem new",
    }]


def _sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ── data ─────────────────────────────────────────────────────────────────────────────────────────

def load_data(path: str | Path) -> dict[str, np.ndarray]:
    """Named arrays with the trajectory axis first, from an npz or a directory of npz (concatenated in
    file name order)."""
    p = Path(path)
    if p.is_dir():
        files = sorted(p.glob("*.npz"))
        if not files:
            raise ScaffoldError(f"{p}: no .npz files")
        parts = [dict(np.load(f, allow_pickle=False)) for f in files]
        keys = set(parts[0])
        for f, part in zip(files, parts):
            if set(part) != keys:
                raise ScaffoldError(f"{f}: arrays {sorted(part)} differ from {sorted(keys)} of {files[0].name}")
        return {k: np.concatenate([part[k] for part in parts], axis=0) for k in sorted(keys)}
    if p.suffix == ".npz":
        return dict(np.load(p, allow_pickle=False))
    raise ScaffoldError(f"{p}: data must be an .npz file or a directory of .npz files")


# ── draft ────────────────────────────────────────────────────────────────────────────────────────

def _parse_metrics(raw: Any, base_dir: str) -> dict[str, Any]:
    """The metric draft: functions of a Python file the problem owner provides beside the draft."""
    if raw is None:
        return {}
    if not isinstance(raw, dict) or set(raw) - METRIC_DRAFT_KEYS:
        raise ScaffoldError(f"metrics takes only {sorted(METRIC_DRAFT_KEYS)}")
    path = Path(base_dir, str(raw.get("file") or ""))
    if not raw.get("file") or path.suffix != ".py" or not path.is_file():
        raise ScaffoldError(f"metrics.file {raw.get('file')!r} must be a .py file beside the draft")
    import ast  # noqa: PLC0415

    try:
        tree = ast.parse(path.read_text(), filename=str(path))
    except SyntaxError as exc:
        raise ScaffoldError(f"metrics.file {path.name}: {exc}") from exc
    defined = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    entries, seen = [], set()
    for e in raw.get("functions") or []:
        removed = sorted(set(e) & set(REMOVED_METRIC_ENTRY_KEYS)) if isinstance(e, dict) else []
        if removed:
            raise ScaffoldError(f"metrics.functions: the key {removed[0]!r} was removed "
                                f"({REMOVED_METRIC_ENTRY_KEYS[removed[0]]}); delete it from the draft")
        if not isinstance(e, dict) or set(e) - METRIC_ENTRY_KEYS:
            raise ScaffoldError(f"metrics.functions entries take only {sorted(METRIC_ENTRY_KEYS)}")
        name, fn = str(e.get("name", "")), str(e.get("function", ""))
        if not _METRIC_NAME.match(name) or name in BUILTIN_NAMES or name in seen:
            raise ScaffoldError(f"metric name {name!r} must start with `val` and an upper-case letter or `_`, "
                                "be unique and not a builtin name")
        if fn not in defined:
            raise ScaffoldError(f"metric {name}: function {fn!r} is not a top-level function of {path.name}")
        if e.get("direction", "lower") not in ("lower", "higher") or e.get("aggregate", "mean") not in (
                "mean", "median", "min", "max"):
            raise ScaffoldError(f"metric {name}: direction is lower or higher, aggregate mean, median, min or max")
        seen.add(name)
        entries.append({"name": name, "function": fn,
                        "direction": e.get("direction", "lower"), "unit": str(e.get("unit", "")),
                        "description": str(e.get("description", "")), "aggregate": e.get("aggregate", "mean"),
                        **({"title": str(e["title"])} if e.get("title") else {})})
    if not entries:
        raise ScaffoldError("metrics.functions must list at least one metric")
    helpers = []
    for h in raw.get("helpers") or []:
        hp = Path(base_dir, str(h))
        if not hp.is_file():
            raise ScaffoldError(f"metrics.helpers: {h!r} is not a file beside the draft")
        helpers.append(str(hp.resolve()))
    if len({Path(h).name for h in helpers}) != len(helpers):
        raise ScaffoldError("metrics.helpers: two helper files have the same name")
    return {"file": str(path.resolve()), "sha256": _sha256(path), "helpers": helpers, "functions": entries}


def _parse_common(draft: dict[str, Any], base_dir: str) -> dict[str, Any]:
    pid = str(draft.get("id") or "")
    if not _ID.match(pid):
        raise ScaffoldError(f"id {pid!r} must be an identifier (letters, digits, underscore)")
    out: dict[str, Any] = {"schema": SCHEMA, "id": pid, "name": str(draft.get("name") or pid),
                           "description": str(draft.get("description") or ""),
                           "displayName": str(draft.get("displayName") or draft.get("name") or pid),
                           "allowDuplicates": bool(draft.get("allowDuplicates", False))}
    goal = draft.get("goal")
    if goal is not None:
        if not isinstance(goal, dict) or set(goal) - GOAL_KEYS:
            raise ScaffoldError(f"goal takes only {sorted(GOAL_KEYS)}")
        criteria = goal.get("criteria") or []
        if not str(goal.get("question", "")).strip() or not str(goal.get("hypothesis", "")).strip() \
                or not isinstance(criteria, list) or not criteria:
            raise ScaffoldError("goal needs question, hypothesis and a non-empty list of criteria")
        out["goal"] = {"question": str(goal["question"]), "hypothesis": str(goal["hypothesis"]),
                       "criteria": [str(c) for c in criteria]}
    out["metrics"] = _parse_metrics(draft.get("metrics"), base_dir)
    default = draft.get("defaultMetric")
    if default is not None:
        # The metric a viewer shows by default; no prompt reads it (problem_metrics.default_metric).
        names = ["valRmse", "objectiveScore"] + [f["name"] for f in out["metrics"].get("functions", [])]
        if default not in names:
            raise ScaffoldError(f"defaultMetric {default!r} must be one of {names}")
        out["defaultMetric"] = default
    aux = draft.get("aux") or {}
    if not isinstance(aux, dict) or any(not _ID.match(str(k)) or not isinstance(v or {}, dict)
                                        or set(v or {}) - {"description"} for k, v in aux.items()):
        raise ScaffoldError("aux maps array names to {description}")
    out["aux"] = {str(k): {"description": str((v or {}).get("description", ""))} for k, v in aux.items()}
    return out


def parse_draft(draft: Any, base_dir: str = ".") -> dict[str, Any]:
    """Validate a draft (strict) and fill the defaults. Raises ScaffoldError. Paths of the metric
    draft are relative to ``base_dir`` (the draft's directory)."""
    if not isinstance(draft, dict):
        raise ScaffoldError("the draft must be one JSON object")
    removed = sorted(set(draft) & set(REMOVED_DRAFT_KEYS))
    if removed:
        raise ScaffoldError(f"the draft key {removed[0]!r} was removed ({REMOVED_DRAFT_KEYS[removed[0]]}); "
                            "delete it from the draft")
    unknown = sorted(set(draft) - DRAFT_KEYS)
    if unknown:
        raise ScaffoldError(f"unknown draft keys {unknown} (allowed: {sorted(DRAFT_KEYS)})")
    if draft.get("schema", SCHEMA) != SCHEMA:
        raise ScaffoldError(f"schema must be {SCHEMA!r}")
    common = _parse_common(draft, base_dir)
    from .scaffold_rollout import parse_rollout  # noqa: PLC0415

    return parse_rollout(draft, common)


# ── plan and write ───────────────────────────────────────────────────────────────────────────────

def _aux_arrays(data: dict[str, np.ndarray], draft: dict[str, Any], n: int, what: str,
                used: set[str]) -> dict[str, np.ndarray]:
    """The draft's evaluator-only arrays, one entry per trajectory."""
    out = {}
    for name in draft["aux"]:
        if name in used:
            raise ScaffoldError(f"aux array {name!r} is also a field, scalar, static field or dt array of the problem")
        if name not in data:
            raise ScaffoldError(f"aux array {name!r} is not in the data")
        a = np.asarray(data[name])
        if a.ndim == 0 or a.shape[0] != n or a.dtype == object:
            raise ScaffoldError(f"aux array {name!r} must be a numeric or string array with one entry per {what} ({n})")
        out[name] = a
    return out


def _rollout_names(draft: dict[str, Any]) -> list[str]:
    names = [draft["fieldsArray"]] if draft["fieldsArray"] else list(draft["fields"])
    names += list(draft["scalars"]) + list(draft["staticFields"])
    if "array" in draft["dt"]:
        names.append(draft["dt"]["array"])
    return names


def plan(data_path: str, draft_raw: Any, out_dir: str, data_root: bool = False, base_dir: str = ".") -> dict[str, Any]:
    """Validate everything and compute the splits; writes nothing and runs no code of the draft."""
    draft = parse_draft(draft_raw, base_dir)
    source = Path(data_path)
    if data_root and (source.is_dir() or source.suffix != ".npz"):
        raise ScaffoldError("--data-root references one .npz file in place; give an .npz file")
    data = load_data(data_path)
    from .scaffold_rollout import plan_rollout  # noqa: PLC0415

    p = plan_rollout(data, draft)
    p["_aux"] = _aux_arrays(data, draft, p["trajectories"], "trajectory", set(_rollout_names(draft)))
    stored = "trajectories.npz"
    out = Path(out_dir)
    if out.exists():
        raise ScaffoldError(f"{out} exists; the scaffold never overwrites a directory")
    pid = draft["id"]
    import dataset_registry as reg  # noqa: PLC0415  (built-in datasets and AUTOSIM_APP_DIR applications)

    if pid in reg.BUILTIN:
        raise ScaffoldError(f"dataset id {pid!r} is already registered; choose another id")
    files = [f"{out}/__init__.py", f"{out}/access/{pid}.py", f"{out}/descriptions/{pid}.md",
             f"{out}/metrics/{pid}.json", f"{out}/metrics/{pid}.py", f"{out}/problem.json",
             f"{out}/data/{pid}/split_manifest.json"]
    if not data_root:
        files += [f"{out}/data/{pid}/{stored}", f"{out}/.gitignore"]
    if draft.get("goal"):
        files.append(f"{out}/goals/{pid}.json")
    files += [f"{out}/lib/{Path(h).name}" for h in draft["metrics"].get("helpers", [])]
    p.update(draft=draft, files=files, dataRoot=str(source.resolve().parent) if data_root else None,
             warnings=field_name_warnings(list(draft["fields"])), _data=data, _stored=stored)
    return p


def _metric_files(draft: dict[str, Any], out: Path) -> None:
    pid, md = draft["id"], draft["metrics"]
    builtin = [{"name": "valRmse", "builtin": True, "direction": "lower", "unit": "field units",
                "description": "Root mean square error over the scored fields and steps of the validation windows"}]
    display: dict[str, Any] = {"schema": "autosim-metrics/1", "metrics": builtin + list(md.get("functions", [])),
                               "penalties": dict(draft["penalties"])}
    if draft.get("defaultMetric"):
        display["defaultMetric"] = draft["defaultMetric"]
    (out / "metrics" / f"{pid}.json").write_text(json.dumps(display, indent=1))
    if md:
        # Problem-owner code: copied unchanged, checked below, and run by the evaluator in the metric
        # worker (`metric_sandbox.py`) when the sandbox is on.
        shutil.copyfile(md["file"], out / "metrics" / f"{pid}.py")
        if md.get("helpers"):
            (out / "lib").mkdir(exist_ok=True)
            for h in md["helpers"]:
                shutil.copyfile(h, out / "lib" / Path(h).name)
    else:
        (out / "metrics" / f"{pid}.py").write_text(
            f'"""Problem metrics of `{pid}`: one function per metric of `{pid}.json`,\n'
            "f(pred, truth, sample, profile), called once per validation case (docs/applications.md).\"\"\"\n")


def write(p: dict[str, Any], data_path: str, out_dir: str) -> None:
    draft = p["draft"]
    pid, out = draft["id"], Path(out_dir)
    for sub in ("access", "descriptions", "metrics", f"data/{pid}"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    data_dir = out / "data" / pid
    if p["dataRoot"]:
        source = Path(data_path).resolve()
        record_path, digest = str(source), _sha256(source)
        data_root_expr = repr(str(source.parent))
    else:
        target = data_dir / p["_stored"]
        np.savez(target, **{n: p["_data"][n] for n in _rollout_names(draft)}, **p["_aux"])
        # The copied data stay out of the application repository; the split manifest, which the
        # access code reads, stays in it.
        (out / ".gitignore").write_text("# Data copied by `autosim problem new`; the split manifest stays in the repository.\n"
                                        f"data/*/{p['_stored']}\n")
        record_path, digest = p["_stored"], _sha256(target)
        data_root_expr = "os.path.join(_HERE, 'data')"
    manifest: dict[str, Any] = {
        "schema": SCHEMA, "datasetId": pid,
        "data": {"path": record_path, "sha256": digest, "source": str(Path(data_path).resolve()),
                 "inPlace": bool(p["dataRoot"]), "examples": p["examples"], "shapes": p["shapes"]},
        "rule": draft["split"], "aux": list(p["_aux"]), "leakage": p["leakage"],
    }
    from .scaffold_rollout import write_rollout  # noqa: PLC0415

    manifest.update(write_rollout(p, draft, out, data_root_expr))
    manifest["splitSha256"] = {k: hashlib.sha256(np.asarray(v, dtype=np.int64).tobytes()).hexdigest()
                               for k, v in p["_windows"].items()}
    (data_dir / "split_manifest.json").write_text(json.dumps(manifest, indent=1))
    _metric_files(draft, out)
    if draft.get("goal"):
        (out / "goals").mkdir(exist_ok=True)
        (out / "goals" / f"{pid}.json").write_text(json.dumps(
            {"schema": "autosim-goal/1", "datasetId": pid, **draft["goal"], "metrics": []},
            indent=1))
    (out / "problem.json").write_text(json.dumps({**draft, "data": manifest["data"]}, indent=1))


EVAL_KEYS = ("AUTOSIM_APP_DIR", "AUTOSIM_INTERNAL_EVAL_SPLITS", "AUTOSIM_INTERNAL_EVAL_SEED", "AUTOSIM_INTERNAL_RP_HORIZON", "AUTOSIM_INTERNAL_STATIC_FIELDS",
             "AUTOSIM_INTERNAL_METRIC_SANDBOX")


def check(out_dir: str) -> dict[str, Any]:
    """Setup checks of a written directory: the registry loads it, its access code loads the data with
    the recorded hash, the persistence control scores, and the problem metrics pass their check. Metric functions run in the metric worker when bubblewrap is
    available (``AUTOSIM_INTERNAL_METRIC_SANDBOX=on``, the run default), else in this process."""
    import dataset_registry as reg  # noqa: PLC0415

    from . import metric_hooks as mh  # noqa: PLC0415
    from . import metric_sandbox  # noqa: PLC0415
    from . import problem_metrics  # noqa: PLC0415
    from .scaffold_rollout import check_rollout  # noqa: PLC0415

    out = Path(out_dir).resolve()
    registry: dict = {}
    app = reg.load_application(str(out), registry)
    pid = app.datasets[0]
    spec = registry[pid]
    # The evaluator sets AUTOSIM_INTERNAL_EVAL_SPLITS (and reads the other keys) for the access code; in this
    # process they are restored afterwards, as is AUTOSIM_APP_DIR.
    saved = {k: os.environ.get(k) for k in EVAL_KEYS}
    previous = saved["AUTOSIM_APP_DIR"]
    os.environ["AUTOSIM_APP_DIR"] = str(out) + (os.pathsep + previous if previous else "")
    os.environ["AUTOSIM_INTERNAL_METRIC_SANDBOX"] = "on"
    try:
        hook = mh.load_hook(str(out), spec.metric_kind)
        computed = hook.problem.computed() if hook.problem is not None else []
        profile = {"kind": spec.metric_kind, "appDir": str(out)}
        report: dict = {}
        r = check_rollout(out, spec)
        control = r["control"]
        loaded = r["loaded"]
        if computed:
            report = problem_metrics.check(hook.problem, hook.problem_functions, profile, r["train"][:8])
        isolation = metric_sandbox.isolation() or "in-process"
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return {"datasetId": pid, "control": control,
            "controlValRmse": control.get("valRmse"), "controlMessage": control.get("message"),
            "examplesLoaded": loaded, "metricsCheck": report, "metricIsolation": isolation if computed else None,
            "ok": control.get("valRmse") is not None and all(r.get("ok") for r in report.values())}


def run(data_path: str, draft_path: str, out_dir: str, data_root: bool = False,
        check_only: bool = False) -> dict[str, Any]:
    """The command: plan, then (unless ``check_only``) write and check. Returns a JSON report."""
    with open(draft_path) as fh:
        draft = json.load(fh)
    p = plan(data_path, draft, out_dir, data_root, base_dir=str(Path(draft_path).resolve().parent))
    report = {k: v for k, v in p.items() if not k.startswith("_")}
    if check_only:
        return {"status": "planned", **report}
    try:
        write(p, data_path, out_dir)
        result = check(out_dir)
    except Exception:
        # A failed write or check leaves no half-written directory behind.
        shutil.rmtree(out_dir, ignore_errors=True)
        raise
    pid = p["draft"]["id"]
    app = Path(out_dir).resolve()
    # `autosim run --app` generates the seed of the directory into the run directory; the agent is
    # the one AutoSim was started from, or the one `--agent` or the application's agent.yaml names.
    # Two iterations for a first run: the second one has a selection call that reads the first result.
    nxt = f"autosim run --app {app} --datasets {pid} --iterations 2 --kb <run dir>/kb.sqlite"
    return {"status": "written" if result["ok"] else "written-with-failed-checks", **report, "check": result,
            "next": nxt}
