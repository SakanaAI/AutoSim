"""Scaffold a `predict` or `rollout` problem from a data file and a short draft (``autosim problem new``).

The user gives the data (an npz of named arrays with the example or trajectory axis first, a
directory of such npz files, or a CSV table for `predict`) and a draft (schema ``autosim-problem/1``):
the names of the arrays, units and a description, and a split rule. The framework makes the splits,
writes a loadable application directory (``docs/applications.md``, "Your own problem in five steps")
and runs the setup checks. The draft names no code; the access file is generated. The rollout keys
of the draft, the windows and their split rules are in ``scaffold_rollout.py``; this module holds the
data loading, the `predict` scaffold, the shared draft keys, the refusals, the warning on generic field
names and the written files common to every problem.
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
RULES = ("random", "group", "block", "column")
_ID = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
COMMON_KEYS = {"schema", "id", "name", "protocol", "description", "displayName", "allowDuplicates", "goal",
               "metrics", "aux", "split", "defaultMetric"}
PREDICT_KEYS = {"entry", "inputs", "targets", "extraOutputs", "subsets", "refitSplits", "refitScoring"}
ROLLOUT_ONLY = {"fields", "fieldsArray", "scalars", "staticFields", "dt", "windows", "penalties"}
DRAFT_KEYS = COMMON_KEYS | PREDICT_KEYS | ROLLOUT_ONLY
METRIC_DRAFT_KEYS = {"file", "helpers", "primary", "functions"}
METRIC_ENTRY_KEYS = {"name", "function", "direction", "unit", "description", "title", "aggregate"}
#: Keys of an earlier draft format, refused with the reason so the owner can delete them.
REMOVED_DRAFT_KEYS: dict[str, str] = {}
REMOVED_METRIC_ENTRY_KEYS = {"enabled": "every listed metric is computed"}
BUILTIN_NAMES = {"valRmse", "valNormalizedRmse", "trainRmse", "testRmse"}
_METRIC_NAME = re.compile(r"^val[A-Z_][A-Za-z0-9_]*$")
VAR_KEYS = {"unit", "description", "columns"}
SPLIT_KEYS = {"rule", "seed", "fractions", "key", "gap", "labels"}
SUBSET_KEYS = {"from", "key", "min", "max"}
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

def load_data(path: str | Path, draft: dict[str, Any] | None = None) -> dict[str, np.ndarray]:
    """Named arrays with the example or trajectory axis first, from an npz, a directory of npz
    (concatenated in file name order), or a CSV table (one array per draft name, from its ``columns``)."""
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
    if p.suffix == ".csv" and draft is not None:
        import csv  # noqa: PLC0415

        with open(p, newline="") as fh:
            rows = list(csv.reader(fh))
        if len(rows) < 2:
            raise ScaffoldError(f"{p}: a CSV needs a header row and at least one data row")
        header, body = rows[0], rows[1:]
        cols: dict[str, np.ndarray] = {}
        for j, name in enumerate(header):
            raw = [r[j] if j < len(r) else "" for r in body]
            try:
                cols[name] = np.array([float(v) for v in raw])
            except ValueError:
                cols[name] = np.array(raw)
        out = dict(cols)
        for role in ("inputs", "targets"):
            for name, spec in (draft.get(role) or {}).items():
                columns = spec.get("columns") or ([name] if name in cols else [])
                missing = [c for c in columns if c not in cols]
                if not columns or missing:
                    raise ScaffoldError(f"{role} {name!r}: CSV columns {missing or [name]} not found (header: {header})")
                out[name] = np.stack([cols[c] for c in columns], axis=1)
        return out
    raise ScaffoldError(f"{p}: data must be an .npz file, a directory of .npz files, or a .csv table")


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
    primary = raw.get("primary")
    if primary is not None and primary not in seen | {"valRmse", "valNormalizedRmse"}:
        raise ScaffoldError(f"metrics.primary {primary!r} is not a listed or builtin metric")
    return {"file": str(path.resolve()), "sha256": _sha256(path), "helpers": helpers, "functions": entries,
            **({"primary": str(primary)} if primary else {})}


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
        extra = ["valNormalizedRmse"] if draft.get("protocol") == "predict" else []
        names = ["valRmse", "objectiveScore", *extra] + [f["name"] for f in out["metrics"].get("functions", [])]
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
    protocol = draft.get("protocol", "rollout")
    if protocol not in ("predict", "rollout"):
        raise ScaffoldError(f"protocol {protocol!r} is not `predict` or `rollout`")
    common = _parse_common(draft, base_dir)
    if protocol == "rollout":
        wrong = sorted(set(draft) & PREDICT_KEYS)
        if wrong:
            raise ScaffoldError(f"draft keys {wrong} belong to the `predict` protocol")
        from .scaffold_rollout import parse_rollout  # noqa: PLC0415

        return parse_rollout(draft, common)
    wrong = sorted(set(draft) & ROLLOUT_ONLY)
    if wrong:
        raise ScaffoldError(f"draft keys {wrong} belong to the `rollout` protocol")
    out: dict[str, Any] = dict(common, protocol="predict", entry=str(draft.get("entry") or "predict"))
    for role in ("inputs", "targets"):
        spec = draft.get(role)
        if not isinstance(spec, dict) or not spec:
            raise ScaffoldError(f"{role} must name at least one array")
        clean = {}
        for name, v in spec.items():
            if not _ID.match(str(name)):
                raise ScaffoldError(f"{role} name {name!r} must be an identifier")
            v = v or {}
            if not isinstance(v, dict) or set(v) - VAR_KEYS:
                raise ScaffoldError(f"{role}[{name!r}] takes only {sorted(VAR_KEYS)}")
            clean[str(name)] = {"unit": str(v.get("unit", "")), "description": str(v.get("description", "")),
                                **({"columns": [str(c) for c in v["columns"]]} if v.get("columns") else {})}
        out[role] = clean
    if set(out["inputs"]) & set(out["targets"]):
        raise ScaffoldError("an array cannot be both an input and a target")
    extras = draft.get("extraOutputs") or {}
    if not isinstance(extras, dict) or any(not _ID.match(str(k)) or v not in out["targets"] for k, v in extras.items()):
        raise ScaffoldError("extraOutputs maps new identifiers to target names")
    out["extraOutputs"] = {str(k): str(v) for k, v in extras.items()}
    split = draft.get("split") or {}
    if not isinstance(split, dict) or set(split) - SPLIT_KEYS:
        raise ScaffoldError(f"split takes only {sorted(SPLIT_KEYS)}")
    rule = split.get("rule", "random")
    if rule not in RULES:
        raise ScaffoldError(f"split rule {rule!r} is not one of {RULES}")
    fractions = split.get("fractions") or {"val": 0.2, "test": 0.2}
    fv, ft = float(fractions.get("val", 0)), float(fractions.get("test", 0))
    if rule != "column" and (not 0 < fv < 1 or not 0 <= ft < 1 or fv + ft >= 1):
        raise ScaffoldError(f"fractions val={fv}, test={ft}: need 0 < val, 0 <= test, val + test < 1")
    if rule in ("group", "block", "column") and not split.get("key"):
        raise ScaffoldError(f"split rule {rule!r} needs `key`, the name of an array of the data")
    # A `column` split takes the labels of the data as they are: it records no seed and no fractions.
    out["split"] = {"rule": rule,
                    **({"seed": int(split.get("seed", 0)), "fractions": {"val": fv, "test": ft}} if rule != "column" else {}),
                    **({"key": str(split["key"])} if split.get("key") else {}),
                    "gap": int(split.get("gap", 0)),
                    "labels": {str(k): v for k, v in (split.get("labels") or
                                                      {"train": "train", "val": "val", "test": "test"}).items()}}
    subsets = draft.get("subsets") or {}
    clean_sub = {}
    for name, sub in subsets.items():
        if not _ID.match(str(name)) or name in ("train", "val", "test", "ood", "param", "on"):
            raise ScaffoldError(f"subset name {name!r} must be an identifier other than train, val, test, ood, param, on")
        if not isinstance(sub, dict) or set(sub) - SUBSET_KEYS or sub.get("from") not in ("train", "val") or not sub.get("key"):
            raise ScaffoldError(f"subset {name!r} takes from (train or val), key, min, max")
        clean_sub[str(name)] = {"from": sub["from"], "key": str(sub["key"]),
                                **({"min": float(sub["min"])} if sub.get("min") is not None else {}),
                                **({"max": float(sub["max"])} if sub.get("max") is not None else {})}
    out["subsets"] = clean_sub
    refit = [str(n) for n in draft.get("refitSplits") or []]
    if any(clean_sub.get(n, {}).get("from") != "train" for n in refit):
        raise ScaffoldError("refitSplits must name subsets taken from train")
    scoring = {str(k): [str(n) for n in v] for k, v in (draft.get("refitScoring") or {}).items()}
    for k, held in scoring.items():
        if k not in refit or any(n != "val" and clean_sub.get(n, {}).get("from") != "val" for n in held):
            raise ScaffoldError("refitScoring maps refit splits to subsets taken from val")
    out["refitSplits"], out["refitScoring"] = refit, scoring
    return out


# ── splits (predict) ──────────────────────────────────────────────────────────────────────────────

def _float_arrays(data: dict[str, np.ndarray], draft: dict[str, Any]) -> tuple[dict[str, np.ndarray], int]:
    names = list(draft["inputs"]) + list(draft["targets"])
    missing = [n for n in names if n not in data]
    if missing:
        raise ScaffoldError(f"arrays {missing} are not in the data (it has {sorted(data)})")
    arrays = {}
    for n in names:
        try:
            a = np.asarray(data[n], dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ScaffoldError(f"array {n!r} is not numeric: {exc}") from exc
        if a.ndim == 0:
            raise ScaffoldError(f"array {n!r} has no example axis")
        if a.ndim == 1:
            a = a[:, None]
        arrays[n] = a
    counts = {n: a.shape[0] for n, a in arrays.items()}
    if len(set(counts.values())) != 1:
        raise ScaffoldError(f"arrays have different example counts {counts}")
    bad = {n: int(np.size(a) - np.count_nonzero(np.isfinite(a))) for n, a in arrays.items() if n in draft["targets"]}
    bad = {n: c for n, c in bad.items() if c}
    if bad:
        raise ScaffoldError(f"targets with non-finite values: {bad}")
    return arrays, next(iter(counts.values()))


def _key(data: dict[str, np.ndarray], name: str, n: int) -> np.ndarray:
    if name not in data:
        raise ScaffoldError(f"key array {name!r} is not in the data")
    k = np.asarray(data[name]).reshape(-1)
    if k.shape[0] != n:
        raise ScaffoldError(f"key array {name!r} has {k.shape[0]} entries for {n} examples")
    return k


def make_splits(data: dict[str, np.ndarray], draft: dict[str, Any], n: int) -> dict[str, np.ndarray]:
    sp = draft["split"]
    rule = sp["rule"]
    fv, ft = sp.get("fractions", {}).get("val", 0.0), sp.get("fractions", {}).get("test", 0.0)
    rng = np.random.default_rng(sp.get("seed", 0))
    if rule == "random":
        order = rng.permutation(n)
        nt, nv = int(round(ft * n)), int(round(fv * n))
        test, val, train = order[:nt], order[nt:nt + nv], order[nt + nv:]
    elif rule == "group":
        key = _key(data, sp["key"], n)
        groups = np.unique(key)
        rng.shuffle(groups)
        test_g, val_g, acc = [], [], 0
        sizes = {g: int(np.sum(key == g)) for g in groups}
        for g in groups:
            if acc < ft * n:
                test_g.append(g)
            elif acc < (ft + fv) * n:
                val_g.append(g)
            else:
                break
            acc += sizes[g]
        test = np.flatnonzero(np.isin(key, test_g))
        val = np.flatnonzero(np.isin(key, val_g))
        train = np.flatnonzero(~np.isin(key, test_g + val_g))
    elif rule == "block":
        key = _key(data, sp["key"], n)
        order = np.argsort(key, kind="stable")
        ntr = int(round((1 - fv - ft) * n))
        nv = int(round(fv * n))
        g = sp["gap"]
        train = order[:ntr]
        val = order[ntr + g:ntr + g + nv]
        test = order[ntr + g + nv + g:]
    else:  # column
        key = _key(data, sp["key"], n)
        labels = sp["labels"]
        train = np.flatnonzero(key == labels.get("train"))
        val = np.flatnonzero(key == labels.get("val"))
        test = np.flatnonzero(key == labels.get("test")) if "test" in labels else np.array([], dtype=int)
    splits = {"train": np.sort(train), "val": np.sort(val), "test": np.sort(test)}
    for name in ("train", "val"):
        if splits[name].size < 2:
            raise ScaffoldError(f"split {name!r} has {splits[name].size} example(s); at least 2 are needed")
    if rule != "column" and ft > 0 and splits["test"].size < 2:
        raise ScaffoldError(f"split 'test' has {splits['test'].size} example(s); at least 2 are needed")
    return splits


def make_subsets(data: dict[str, np.ndarray], draft: dict[str, Any], n: int,
                 splits: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    out = {}
    for name, sub in draft["subsets"].items():
        key = _key(data, sub["key"], n)
        base = splits[sub["from"]]
        try:
            kv = np.asarray(key[base], dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ScaffoldError(f"subset {name!r}: key {sub['key']!r} is not numeric") from exc
        sel = np.ones(base.size, dtype=bool)
        if "min" in sub:
            sel &= kv >= sub["min"]
        if "max" in sub:
            sel &= kv <= sub["max"]
        if sel.sum() < 2:
            raise ScaffoldError(f"subset {name!r} has {int(sel.sum())} example(s); at least 2 are needed")
        out[name] = base[sel]
    return out


def leakage(arrays: dict[str, np.ndarray], data: dict[str, np.ndarray], draft: dict[str, Any],
            splits: dict[str, np.ndarray]) -> dict[str, Any]:
    """Examples whose inputs and targets are identical across two splits, and key arrays that a
    `random` split ignores (a group or time structure that can leak between splits)."""
    names = list(draft["inputs"]) + list(draft["targets"])

    def digests(idx: np.ndarray) -> list[str]:
        return [hashlib.sha256(b"".join(np.ascontiguousarray(arrays[n][i]).tobytes() for n in names)).hexdigest()
                for i in idx]

    d = {s: set(digests(i)) for s, i in splits.items()}
    dup = {f"{a}-{b}": len(d[a] & d[b]) for a, b in (("train", "val"), ("train", "test"), ("val", "test"))}
    warnings = []
    if draft["split"]["rule"] == "random":
        used = set(names)
        candidates = [k for k, v in data.items() if k not in used and KEY_HINT.search(k)
                      and np.asarray(v).ndim == 1 and np.unique(np.asarray(v)).size < np.asarray(v).size]
        if draft["split"].get("key"):
            candidates = sorted(set(candidates) | {draft["split"]["key"]})
        if candidates:
            warnings.append(f"random split with possible group or time keys {candidates}: examples of one group "
                            "or period can fall into several splits; consider rule `group` or `block`")
    return {"duplicates": dup, "warnings": warnings}


# ── plan and write ───────────────────────────────────────────────────────────────────────────────

ACCESS_TEMPLATE = '''# Access file of `{pid}`, generated by `autosim problem new` ({schema}). Trusted evaluator code: it
# reads the examples and the split manifest of the framework and checks the examples file's sha256.
# Regenerate it with the command instead of editing it. The seed generator prepends DATASET_ID,
# DATA_ROOT, INPUT_NAMES and OUTPUT_NAMES.
import hashlib
import json
import os

import numpy as np


def _manifest_path():
    for d in os.environ.get("AUTOSIM_APP_DIR", "").split(":"):
        p = os.path.join(d, "data", DATASET_ID, "split_manifest.json")  # noqa: F821
        if d and os.path.isfile(p):
            return p
    raise RuntimeError(f"split manifest of {{DATASET_ID}} not found under AUTOSIM_APP_DIR")  # noqa: F821


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_samples():
    manifest_path = _manifest_path()
    with open(manifest_path) as fh:
        m = json.load(fh)
    path = m["data"]["path"]
    if not os.path.isabs(path):
        path = os.path.join(os.path.dirname(manifest_path), path)
    if not os.path.isfile(path):
        raise RuntimeError(f"examples file {{path}} of {{DATASET_ID}} is missing")  # noqa: F821
    if _sha256(path) != m["data"]["sha256"]:
        raise RuntimeError(f"examples file {{path}} changed since `autosim problem new` wrote the split manifest "
                           f"(sha256 recorded {{m['data']['sha256'][:12]}}...); rerun the command")
    z = np.load(path, allow_pickle=False)
    arrays = {{n: np.asarray(z[n], dtype=np.float64) for n in INPUT_NAMES + OUTPUT_NAMES}}  # noqa: F821
    arrays = {{n: (a[:, None] if a.ndim == 1 else a) for n, a in arrays.items()}}
    # Evaluator-only arrays of the draft's `aux`: in each example's `aux` dict for the problem metrics,
    # never sent to the candidate.
    aux = {{n: z[n] for n in m.get("aux", [])}}
    wanted = [s for s in os.environ.get("AUTOSIM_INTERNAL_EVAL_SPLITS", "train,val,test").split(",") if s]

    def examples(idx):
        return [{{"inputs": {{n: arrays[n][i] for n in INPUT_NAMES}},  # noqa: F821
                  "targets": {{n: arrays[n][i] for n in OUTPUT_NAMES}},  # noqa: F821
                  **({{"aux": {{n: a[i] for n, a in aux.items()}}}} if aux else {{}})}} for i in idx]

    out = {{}}
    for name, idx in m["splits"].items():
        if name in wanted or name == "val":
            out[name] = examples(idx)
    for name, sub in m.get("subsets", {{}}).items():
        if name in wanted:
            out[name] = examples(sub["indices"])
    return out
'''

INIT_TEMPLATE = '''"""Application directory of `{pid}`, generated by `autosim problem new` ({schema}).

`problem.json` holds the resolved draft; `data/{pid}/split_manifest.json` the splits made by the
framework. Add metric functions to `metrics/{pid}.py` and list them in `metrics/{pid}.json`.
"""

import os

NAME = {name!r}
_HERE = os.path.dirname(os.path.abspath(__file__))


def problems(registry):
    yield registry.ProblemSpec(
        problem_id={pid!r},
        well_dataset_name={pid!r},
        protocol="predict",
        entry_function={entry!r},
        input_names={inputs!r},
        output_names={outputs!r},
        access_file="access/{pid}.py",
        # Hidden from candidate programs and agents, as every application data root.
        data_root={data_root},
        metric_kind={pid!r},
        physics_tags=["user-problem", "regression"],
        display_name={display!r},{extra}
    )
'''


def _aux_arrays(data: dict[str, np.ndarray], draft: dict[str, Any], n: int, what: str,
                used: set[str]) -> dict[str, np.ndarray]:
    """The draft's evaluator-only arrays, one entry per example (predict) or trajectory (rollout)."""
    out = {}
    for name in draft["aux"]:
        if name in used:
            raise ScaffoldError(
                f"aux array {name!r} is also an input, target, field, scalar, static field or dt array of the problem"
            )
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
    if draft["protocol"] == "rollout" and source.suffix == ".csv":
        raise ScaffoldError("a rollout problem needs trajectory arrays: give an .npz file or a directory of .npz files")
    if data_root and (source.is_dir() or source.suffix != ".npz"):
        raise ScaffoldError("--data-root references one .npz file in place; give an .npz file")
    data = load_data(data_path, draft)
    if draft["protocol"] == "rollout":
        from .scaffold_rollout import plan_rollout  # noqa: PLC0415

        p = plan_rollout(data, draft)
        p["_aux"] = _aux_arrays(data, draft, p["trajectories"], "trajectory", set(_rollout_names(draft)))
        stored = "trajectories.npz"
        names_for_warn = list(draft["fields"])
    else:
        arrays, n = _float_arrays(data, draft)
        splits = make_splits(data, draft, n)
        subsets = make_subsets(data, draft, n, splits)
        leak = leakage(arrays, data, draft, splits)
        if leak["duplicates"]["train-test"] and not draft["allowDuplicates"]:
            raise ScaffoldError(f"{leak['duplicates']['train-test']} example(s) are identical in train and test "
                                "(inputs and targets); remove them or set allowDuplicates in the draft")
        p = {"examples": n, "shapes": {k: list(a.shape[1:]) for k, a in arrays.items()},
             "splits": {k: int(v.size) for k, v in splits.items()},
             "subsets": {k: int(v.size) for k, v in subsets.items()}, "leakage": leak,
             "_arrays": arrays, "_splits": splits, "_subsets": subsets}
        p["_aux"] = _aux_arrays(data, draft, n, "example", set(draft["inputs"]) | set(draft["targets"]))
        stored = "examples.npz"
        names_for_warn = list(draft["inputs"]) + list(draft["targets"])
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
    warnings = list(p.get("leakage", {}).get("warnings", [])) + field_name_warnings(names_for_warn)
    p.update(draft=draft, files=files, dataRoot=str(source.resolve().parent) if data_root else None,
             warnings=warnings, _data=data, _stored=stored)
    return p


def _metric_files(draft: dict[str, Any], out: Path) -> None:
    pid, md = draft["id"], draft["metrics"]
    if draft["protocol"] == "rollout":
        builtin = [{"name": "valRmse", "builtin": True, "direction": "lower", "unit": "field units",
                    "description": "Root mean square error over the scored fields and steps of the validation windows"}]
    else:
        builtin = [
            {"name": "valRmse", "builtin": True, "direction": "lower", "unit": "target units",
             "description": "RMSE over all outputs of the validation examples"},
            {"name": "valNormalizedRmse", "builtin": True, "direction": "lower", "unit": "1",
             "description": "Mean over outputs of the output's RMSE over the standard deviation of its training targets"},
        ]
    display: dict[str, Any] = {"schema": "autosim-metrics/1", "metrics": builtin + list(md.get("functions", []))}
    if md.get("primary"):
        display["primary"] = md["primary"]
    if draft["protocol"] == "rollout":
        display["penalties"] = dict(draft["penalties"])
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
    rollout = draft["protocol"] == "rollout"
    if p["dataRoot"]:
        source = Path(data_path).resolve()
        record_path, digest = str(source), _sha256(source)
        data_root_expr = repr(str(source.parent))
    else:
        target = data_dir / p["_stored"]
        if rollout:
            np.savez(target, **{n: p["_data"][n] for n in _rollout_names(draft)}, **p["_aux"])
        else:
            np.savez(target, **p["_arrays"], **p["_aux"])
        # The copied data stay out of the application repository; the split manifest, which the
        # access code reads, stays in it.
        (out / ".gitignore").write_text("# Data copied by `autosim problem new`; the split manifest stays in the repository.\n"
                                        f"data/*/{p['_stored']}\n")
        record_path, digest = p["_stored"], _sha256(target)
        data_root_expr = "os.path.join(_HERE, 'data')"
    manifest: dict[str, Any] = {
        "schema": SCHEMA, "datasetId": pid, "protocol": draft["protocol"],
        "data": {"path": record_path, "sha256": digest, "source": str(Path(data_path).resolve()),
                 "inPlace": bool(p["dataRoot"]), "examples": p["examples"], "shapes": p["shapes"]},
        "rule": draft["split"], "aux": list(p["_aux"]), "leakage": p["leakage"],
    }
    if rollout:
        from .scaffold_rollout import write_rollout  # noqa: PLC0415

        manifest.update(write_rollout(p, draft, out, data_root_expr))
        manifest["splitSha256"] = {k: hashlib.sha256(np.asarray(v, dtype=np.int64).tobytes()).hexdigest()
                                   for k, v in p["_windows"].items()}
    else:
        manifest["splits"] = {k: [int(i) for i in v] for k, v in p["_splits"].items()}
        manifest["splitSha256"] = {k: hashlib.sha256(np.asarray(v, dtype=np.int64).tobytes()).hexdigest()
                                   for k, v in p["_splits"].items()}
        manifest["subsets"] = {k: {**draft["subsets"][k], "indices": [int(i) for i in v]}
                               for k, v in p["_subsets"].items()}
        _write_predict(p, draft, out, data_root_expr)
    (data_dir / "split_manifest.json").write_text(json.dumps(manifest, indent=1))
    _metric_files(draft, out)
    if draft.get("goal"):
        (out / "goals").mkdir(exist_ok=True)
        (out / "goals" / f"{pid}.json").write_text(json.dumps(
            {"schema": "autosim-goal/1", "datasetId": pid, **draft["goal"], "metrics": []},
            indent=1))
    (out / "problem.json").write_text(json.dumps({**draft, "data": manifest["data"]}, indent=1))


def _write_predict(p: dict[str, Any], draft: dict[str, Any], out: Path, data_root_expr: str) -> None:
    pid = draft["id"]
    (out / "access" / f"{pid}.py").write_text(ACCESS_TEMPLATE.format(pid=pid, schema=SCHEMA))
    extra = ""
    if draft["extraOutputs"]:
        extra += f"\n        extra_outputs={draft['extraOutputs']!r},"
    if draft["refitSplits"]:
        extra += f"\n        refit_splits={draft['refitSplits']!r},"
    if draft["refitScoring"]:
        extra += f"\n        refit_scoring={draft['refitScoring']!r},"
    (out / "__init__.py").write_text(INIT_TEMPLATE.format(
        pid=pid, schema=SCHEMA, name=draft["name"], entry=draft["entry"], inputs=list(draft["inputs"]),
        outputs=list(draft["targets"]), data_root=data_root_expr, display=draft["displayName"], extra=extra))
    lines = [draft["description"].strip() or f"The problem `{pid}`.", "", "Each example has:", ""]
    for role, label in (("inputs", "input"), ("targets", "target")):
        for name, v in draft[role].items():
            unit = f", unit {v['unit']}" if v["unit"] else ""
            desc = f": {v['description']}" if v["description"] else ""
            lines.append(f"- {label} `{name}`, per-example shape {p['shapes'][name]}{unit}{desc}")
    for name, like in draft["extraOutputs"].items():
        lines.append(f"- unscored output `{name}` returned by the program, the shape of `{like}`")
    lines += ["", f"{p['splits']['train']} training examples. The examples are independent; there is no time axis "
              "in the program's contract."]
    (out / "descriptions" / f"{pid}.md").write_text("\n".join(lines) + "\n")


EVAL_KEYS = ("AUTOSIM_APP_DIR", "AUTOSIM_INTERNAL_EVAL_SPLITS", "AUTOSIM_INTERNAL_EVAL_SEED", "AUTOSIM_INTERNAL_RP_HORIZON", "AUTOSIM_INTERNAL_STATIC_FIELDS",
             "AUTOSIM_INTERNAL_METRIC_SANDBOX")


def check(out_dir: str) -> dict[str, Any]:
    """Setup checks of a written directory: the registry loads it, its access code loads the data with
    the recorded hash, the control scores (training mean for `predict`, persistence for `rollout`), and
    the problem metrics pass their check. Metric functions run in the metric worker when bubblewrap is
    available (``AUTOSIM_INTERNAL_METRIC_SANDBOX=on``, the run default), else in this process."""
    import dataset_registry as reg  # noqa: PLC0415
    import seed_kb  # noqa: PLC0415

    from . import metric_hooks as mh  # noqa: PLC0415
    from . import metric_sandbox  # noqa: PLC0415
    from . import predict_eval  # noqa: PLC0415
    from . import problem_metrics  # noqa: PLC0415
    from .scaffold_rollout import check_rollout  # noqa: PLC0415

    out = Path(out_dir).resolve()
    registry: dict = {}
    app = reg.load_application(str(out), registry)
    pid = app.datasets[0]
    spec = registry[pid]
    protocol = spec.protocol_record()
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
        if protocol is None:
            r = check_rollout(out, spec)
            control = r["control"]
            loaded = r["loaded"]
            if computed:
                report = problem_metrics.check(hook.problem, hook.problem_functions, profile, r["train"][:8])
        else:
            access = seed_kb.predict_access(spec)
            req = {"simulationId": "__control__", "datasetId": pid, "runCode": "", "accessCode": access,
                   "comparisonCode": "", "fieldNames": list(spec.output_names), "splits": ["train", "val"],
                   "fit": False, "protocol": protocol, "control": "train_mean"}
            resp = predict_eval.run_predict_eval(req)
            control = {"name": "trainMean", "valRmse": resp.get("valRmse"), "trainRmse": resp.get("trainRmse"),
                       "message": resp.get("message")}
            loaded = resp.get("predictExamples")
            if computed:
                train = predict_eval.train_examples(access, protocol, 64)
                report = predict_eval.check_metrics(computed, hook.problem_functions, profile, train,
                                                  list(spec.output_names), extra_outputs=dict(spec.extra_outputs))
        isolation = metric_sandbox.isolation() or "in-process"
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return {"datasetId": pid, "protocol": protocol or {"kind": "rollout"}, "control": control,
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
