"""The rollout form of ``autosim problem new``: a rollout problem from trajectory arrays.

The data holds trajectories with the trajectory axis first: the fields as one array
``[n_traj, time, *space, field]`` (``fieldsArray``) or one array ``[n_traj, time, *space]`` per field,
optional scalars ``[n_traj]`` and static fields ``[n_traj, *space]``, and ``dt`` as a number or an
array ``[n_traj]``. The framework cuts windows of ``windows.input`` input frames and
``windows.horizon`` target frames (the first window of each trajectory or block, or every window at
``windows.stride``) and assigns them to splits under a declared rule:

  * ``trajectory``: whole trajectories, a seeded permutation, by ``fractions``;
  * ``group``: whole groups of trajectories by a key array ``[n_traj]``;
  * ``block``: each trajectory's time axis cut into contiguous train, validation and test blocks by
    ``fractions``, with ``gap`` frames dropped at each boundary (for one long record);
  * ``column``: a key array ``[n_traj]`` of split labels (``train``, ``val``, ``test``, ``ood``).

The trajectories are stored once (``data/<id>/trajectories.npz``); the split manifest lists the
windows of each split as ``[trajectory, start]`` predict, and the generated access file cuts them at load
time. Shared parts (data loading, goal, metric draft, refusals) are in ``scaffold.py``.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from .scaffold import KEY_HINT, SCHEMA, ScaffoldError, _ID, _sha256

ROLLOUT_KEYS = {"fields", "fieldsArray", "scalars", "staticFields", "dt", "windows", "split", "penalties"}
ROLLOUT_RULES = ("trajectory", "group", "block", "column")
WINDOW_KEYS = {"input", "horizon", "stride", "perTrajectory", "oodHorizon", "limit"}
SPLIT_KEYS = {"rule", "seed", "fractions", "key", "gap", "labels"}
NAMED_KEYS = {"unit", "description"}


def _named(draft: dict, key: str, required: bool) -> dict[str, dict[str, str]]:
    spec = draft.get(key) or {}
    if required and not spec:
        raise ScaffoldError(f"{key} must name at least one array")
    if not isinstance(spec, dict):
        raise ScaffoldError(f"{key} maps names to {{unit, description}}")
    out = {}
    for name, v in spec.items():
        v = v or {}
        if not _ID.match(str(name)) or not isinstance(v, dict) or set(v) - NAMED_KEYS:
            raise ScaffoldError(f"{key}[{name!r}]: an identifier with only {sorted(NAMED_KEYS)}")
        out[str(name)] = {"unit": str(v.get("unit", "")), "description": str(v.get("description", ""))}
    return out


def parse_rollout(draft: dict[str, Any], common: dict[str, Any]) -> dict[str, Any]:
    """The rollout keys of a draft (``common`` holds the shared keys parsed by ``scaffold.py``)."""
    out = dict(common, protocol="rollout")
    out["fields"] = _named(draft, "fields", True)
    out["fieldsArray"] = str(draft["fieldsArray"]) if draft.get("fieldsArray") else ""
    out["scalars"] = _named(draft, "scalars", False)
    out["staticFields"] = _named(draft, "staticFields", False)
    names = list(out["fields"]) + list(out["scalars"]) + list(out["staticFields"])
    if len(set(names)) != len(names):
        raise ScaffoldError("a name is used twice among fields, scalars and staticFields")
    dt = draft.get("dt")
    if isinstance(dt, (int, float)) and not isinstance(dt, bool) and dt > 0:
        out["dt"] = {"value": float(dt)}
    elif isinstance(dt, dict) and set(dt) == {"array"}:
        out["dt"] = {"array": str(dt["array"])}
    else:
        raise ScaffoldError("dt must be a positive number or {\"array\": <name of an array [n_traj]>}")
    w = draft.get("windows") or {}
    if not isinstance(w, dict) or set(w) - WINDOW_KEYS:
        raise ScaffoldError(f"windows takes only {sorted(WINDOW_KEYS)}")
    n_in, horizon = int(w.get("input", 0)), int(w.get("horizon", 0))
    if n_in < 1 or horizon < 1:
        raise ScaffoldError("windows.input and windows.horizon must be positive frame counts")
    per = w.get("perTrajectory", "all")
    if per not in ("first", "all"):
        raise ScaffoldError("windows.perTrajectory is `first` or `all`")
    limit = {str(k): int(v) for k, v in (w.get("limit") or {}).items()}
    if set(limit) - {"train", "val", "test", "ood"} or any(v < 2 for v in limit.values()):
        raise ScaffoldError("windows.limit maps train, val, test or ood to a count of at least 2")
    out["windows"] = {"input": n_in, "horizon": horizon, "stride": int(w.get("stride") or horizon),
                      "perTrajectory": per, "oodHorizon": int(w.get("oodHorizon") or horizon), "limit": limit}
    if out["windows"]["stride"] < 1:
        raise ScaffoldError("windows.stride must be positive")
    split = draft.get("split") or {}
    if not isinstance(split, dict) or set(split) - SPLIT_KEYS:
        raise ScaffoldError(f"split takes only {sorted(SPLIT_KEYS)}")
    rule = split.get("rule", "trajectory")
    if rule == "random":
        raise ScaffoldError("split rule `random` would put overlapping windows of one trajectory into several "
                            "splits; use `trajectory` (whole trajectories) or `block` (time blocks)")
    if rule not in ROLLOUT_RULES:
        raise ScaffoldError(f"split rule {rule!r} is not one of {ROLLOUT_RULES}")
    fractions = split.get("fractions") or {"val": 0.2, "test": 0.2}
    fv, ft = float(fractions.get("val", 0)), float(fractions.get("test", 0))
    if rule != "column" and (not 0 < fv < 1 or not 0 <= ft < 1 or fv + ft >= 1):
        raise ScaffoldError(f"fractions val={fv}, test={ft}: need 0 < val, 0 <= test, val + test < 1")
    if rule in ("group", "column") and not split.get("key"):
        raise ScaffoldError(f"split rule {rule!r} needs `key`, the name of an array [n_traj]")
    labels = {str(k): v for k, v in (split.get("labels") or
                                     {"train": "train", "val": "val", "test": "test", "ood": "ood"}).items()}
    # A `column` split takes the labels of the data as they are: it records no seed and no fractions.
    out["split"] = {"rule": rule,
                    **({"seed": int(split.get("seed", 0)), "fractions": {"val": fv, "test": ft}} if rule != "column" else {}),
                    **({"key": str(split["key"])} if split.get("key") else {}),
                    "gap": int(split.get("gap", 0)), "labels": labels}
    pen = draft.get("penalties") or {}
    if not isinstance(pen, dict) or set(pen) - {"dynamics", "variance"}:
        raise ScaffoldError("penalties takes dynamics and variance (true or false)")
    out["penalties"] = {"dynamics": bool(pen.get("dynamics", True)), "variance": bool(pen.get("variance", True))}
    return out


# ── data, splits, windows ────────────────────────────────────────────────────────────────────────

def _arrays(data: dict[str, np.ndarray], d: dict[str, Any]) -> dict[str, np.ndarray]:
    """fields [n, T, *space, F] float32, scalars [n, k] and dt [n] float64, static [n, *space, S]."""
    def get(name: str) -> np.ndarray:
        if name not in data:
            raise ScaffoldError(f"array {name!r} is not in the data (it has {sorted(data)})")
        try:
            return np.asarray(data[name], dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ScaffoldError(f"array {name!r} is not numeric: {exc}") from exc

    names = list(d["fields"])
    if d["fieldsArray"]:
        f = get(d["fieldsArray"])
        if f.ndim < 3 or f.shape[-1] != len(names):
            raise ScaffoldError(f"fieldsArray {d['fieldsArray']!r} has shape {f.shape}; expected "
                                f"[n_traj, time, *space, {len(names)}] for the fields {names}")
    else:
        parts = [get(n) for n in names]
        shapes = {n: p.shape for n, p in zip(names, parts)}
        if len(set(shapes.values())) != 1 or parts[0].ndim < 2:
            raise ScaffoldError(f"field arrays need one shape [n_traj, time, *space]; got {shapes}")
        f = np.stack(parts, axis=-1)
    n = f.shape[0]
    bad = int(np.size(f) - np.count_nonzero(np.isfinite(f)))
    if bad:
        raise ScaffoldError(f"fields contain {bad} non-finite value(s)")
    out = {"fields": f.astype(np.float32)}
    sc = [get(s).reshape(-1) for s in d["scalars"]]
    if any(s.shape[0] != n for s in sc):
        raise ScaffoldError(f"scalars must be arrays [n_traj] = [{n}]")
    out["scalars"] = np.stack(sc, axis=1) if sc else np.zeros((n, 0))
    if "array" in d["dt"]:
        dt = get(d["dt"]["array"]).reshape(-1)
        if dt.shape[0] != n or not np.all(dt > 0):
            raise ScaffoldError(f"dt array must be [n_traj] = [{n}] of positive values")
    else:
        dt = np.full(n, d["dt"]["value"])
    out["dt"] = dt
    if d["staticFields"]:
        st = [get(s) for s in d["staticFields"]]
        if any(s.shape != (n, *f.shape[2:-1]) for s in st):
            raise ScaffoldError(f"static fields must be arrays [n_traj, *space] = {[n, *f.shape[2:-1]]}")
        out["static"] = np.stack(st, axis=-1).astype(np.float32)
    return out


def _labels(data: dict[str, np.ndarray], d: dict[str, Any], n: int) -> np.ndarray:
    """Split label per trajectory (trajectory, group, column rules)."""
    sp = d["split"]
    rule = sp["rule"]
    fv, ft = sp.get("fractions", {}).get("val", 0.0), sp.get("fractions", {}).get("test", 0.0)
    rng = np.random.default_rng(sp.get("seed", 0))
    lab = np.array(["train"] * n, dtype=object)
    if rule == "trajectory":
        order = rng.permutation(n)
        nt, nv = int(round(ft * n)), int(round(fv * n))
        lab[order[:nt]] = "test"
        lab[order[nt:nt + nv]] = "val"
    elif rule == "group":
        key = _key(data, sp["key"], n)
        groups = np.unique(key)
        rng.shuffle(groups)
        acc = 0
        for g in groups:
            sel = key == g
            if acc < ft * n:
                lab[sel] = "test"
            elif acc < (ft + fv) * n:
                lab[sel] = "val"
            acc += int(sel.sum())
    else:
        key = _key(data, sp["key"], n)
        lab[:] = None
        for split, value in sp["labels"].items():
            lab[key == value] = split
        lab[np.equal(lab, None)] = "unused"
    return lab


def _key(data: dict[str, np.ndarray], name: str, n: int) -> np.ndarray:
    if name not in data:
        raise ScaffoldError(f"key array {name!r} is not in the data")
    k = np.asarray(data[name]).reshape(-1)
    if k.shape[0] != n:
        raise ScaffoldError(f"key array {name!r} has {k.shape[0]} entries for {n} trajectories")
    return k


def _starts(lo: int, hi: int, length: int, d: dict[str, Any]) -> list[int]:
    """Window starts inside frames [lo, hi)."""
    if hi - lo < length:
        return []
    if d["windows"]["perTrajectory"] == "first":
        return [lo]
    return list(range(lo, hi - length + 1, d["windows"]["stride"]))


def make_windows(data: dict[str, np.ndarray], d: dict[str, Any], arrays: dict[str, np.ndarray]
                 ) -> tuple[dict[str, list[list[int]]], dict[str, int], list]:
    """Windows ``[trajectory, start]`` per split, horizons per split, labels per trajectory."""
    w = d["windows"]
    n, t = arrays["fields"].shape[:2]
    horizons = {"train": w["horizon"], "val": w["horizon"], "test": w["horizon"], "ood": w["oodHorizon"]}
    windows: dict[str, list[list[int]]] = {"train": [], "val": [], "test": [], "ood": []}
    lab: np.ndarray | None = None
    if d["split"]["rule"] == "block":
        fv, ft, gap = d["split"]["fractions"]["val"], d["split"]["fractions"]["test"], d["split"]["gap"]
        ntr = int(round((1 - fv - ft) * t))
        nv = int(round(fv * t))
        if ft == 0:
            blocks = {"train": (0, ntr), "val": (ntr + gap, t)}
        else:
            blocks = {"train": (0, ntr), "val": (ntr + gap, min(t, ntr + gap + nv)), "test": (ntr + gap + nv + gap, t)}
        for i in range(n):
            for split, (lo, hi) in blocks.items():
                windows[split] += [[i, s] for s in _starts(lo, hi, w["input"] + horizons[split], d)]
        labels = [{k: list(v) for k, v in blocks.items()}]
    else:
        lab = _labels(data, d, n)
        for i in range(n):
            split = lab[i]
            if split in windows:
                windows[split] += [[i, s] for s in _starts(0, t, w["input"] + horizons[split], d)]
        labels = [str(x) for x in lab]
    rng = np.random.default_rng(d["split"].get("seed", 0) + 1)
    for split, cap in w["limit"].items():
        if split in windows and len(windows[split]) > cap:
            keep = np.sort(rng.choice(len(windows[split]), size=cap, replace=False))
            windows[split] = [windows[split][k] for k in keep]
    for split in ("train", "val"):
        if len(windows[split]) < 2:
            raise ScaffoldError(f"split {split!r} has {len(windows[split])} window(s); at least 2 are needed "
                                f"(trajectories of {t} frames, windows of {w['input']} + {horizons[split]} frames)")
    if d["split"]["rule"] != "column":
        if d["split"]["fractions"]["test"] == 0:
            windows.pop("test", None)
        elif len(windows["test"]) < 2:
            raise ScaffoldError(
                f"split 'test' has {len(windows['test'])} window(s); at least 2 are needed "
                "(or set split.fractions.test to 0 for a validation-only split)"
            )
    else:
        assert lab is not None
        if np.any(lab == "test"):
            if len(windows["test"]) == 0:
                raise ScaffoldError(
                    f"split 'test' has 0 window(s) although trajectories were labeled 'test' "
                    f"(trajectories of {t} frames, windows of {w['input']} + {horizons['test']} frames)"
                )
        else:
            windows.pop("test", None)
        if np.any(lab == "ood") and len(windows["ood"]) == 0:
            raise ScaffoldError(
                f"split 'ood' has 0 window(s) although trajectories were labeled 'ood' "
                f"(trajectories of {t} frames, windows of {w['input']} + {horizons['ood']} frames)"
            )
    if not windows["ood"]:
        windows.pop("ood")
    return windows, horizons, labels


def leakage(arrays: dict[str, np.ndarray], data: dict[str, np.ndarray], d: dict[str, Any],
            windows: dict[str, list[list[int]]], horizons: dict[str, int]) -> dict[str, Any]:
    """Identical windows across splits, frames of one trajectory used by two splits, and warnings."""
    f, n_in = arrays["fields"], d["windows"]["input"]

    def digest(split: str, i: int, s: int) -> str:
        frames = np.ascontiguousarray(f[i, s:s + n_in + horizons[split]])
        return hashlib.sha256(frames.tobytes() + arrays["scalars"][i].tobytes()).hexdigest()

    dig = {k: {digest(k, i, s) for i, s in v} for k, v in windows.items()}
    order = [k for k in ("train", "val", "test", "ood") if k in dig]
    predict = [(a, b) for j, a in enumerate(order) for b in order[j + 1:]]
    dup = {f"{a}-{b}": len(dig[a] & dig[b]) for a, b in predict}
    used: dict[str, dict[int, set]] = {}
    for k, v in windows.items():
        for i, s in v:
            used.setdefault(k, {}).setdefault(i, set()).update(range(s, s + n_in + horizons[k]))
    shared = {}
    for a, b in predict:
        shared[f"{a}-{b}"] = int(sum(
            len(used.get(a, {}).get(i, set()) & used.get(b, {}).get(i, set()))
            for i in used.get(a, {})
        ))
    warnings = []
    rule = d["split"]["rule"]
    if rule == "block" and d["split"]["gap"] == 0:
        warnings.append("block split without a gap: the first validation and test windows start right after "
                        "the last frames of the previous block")
    if rule == "trajectory":
        n = f.shape[0]
        used_names = set(d["fields"]) | set(d["scalars"]) | set(d["staticFields"])
        cands = [k for k, v in data.items() if k not in used_names and KEY_HINT.search(k)
                 and np.asarray(v).ndim == 1 and np.asarray(v).shape[0] == n and np.unique(np.asarray(v)).size < n]
        if cands:
            warnings.append(f"trajectory split with possible group keys {sorted(cands)}: trajectories of one group "
                            "can fall into several splits; consider rule `group`")
    return {"duplicates": dup, "sharedFrames": shared, "warnings": warnings}


def plan_rollout(data: dict[str, np.ndarray], d: dict[str, Any]) -> dict[str, Any]:
    arrays = _arrays(data, d)
    windows, horizons, labels = make_windows(data, d, arrays)
    leak = leakage(arrays, data, d, windows, horizons)
    dup_pairs = {k: v for k, v in leak["duplicates"].items() if v > 0}
    if dup_pairs and not d["allowDuplicates"]:
        detail = ", ".join(f"{k}: {v}" for k, v in dup_pairs.items())
        raise ScaffoldError(
            f"identical windows across splits ({detail}); "
            "remove duplicate trajectories or windows, or set allowDuplicates: true in the draft"
        )
    if any(leak["sharedFrames"].values()):
        raise ScaffoldError(f"windows of different splits share frames of one trajectory: {leak['sharedFrames']}")
    f = arrays["fields"]
    shapes = {"fields": list(f.shape), "window_in": [d["windows"]["input"], *f.shape[2:]],
              "scalars": list(arrays["scalars"].shape[1:])}
    if "static" in arrays:
        shapes["static"] = list(arrays["static"].shape[1:])
    return {"examples": int(sum(len(v) for v in windows.values())), "trajectories": int(f.shape[0]),
            "shapes": shapes, "splits": {k: len(v) for k, v in windows.items()}, "subsets": {},
            "leakage": leak, "_arrays": arrays, "_windows": windows, "_horizons": horizons, "_labels": labels}


# ── written files ────────────────────────────────────────────────────────────────────────────────

ACCESS_TEMPLATE = '''# Access file of `{pid}`, generated by `autosim problem new` ({schema}, rollout form). Trusted evaluator
# code: it reads the trajectories and the split manifest written by the framework, checks the
# trajectories file's sha256, and cuts the windows of each split. Regenerate it with the command
# instead of editing it. The seed generator prepends DATASET_ID, DATA_ROOT, FIELD_NAMES,
# STATIC_FIELD_NAMES, N_STEPS_INPUT, HORIZON and OOD_HORIZON.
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
        raise RuntimeError(f"trajectories file {{path}} of {{DATASET_ID}} is missing")  # noqa: F821
    if _sha256(path) != m["data"]["sha256"]:
        raise RuntimeError(f"trajectories file {{path}} changed since `autosim problem new` wrote the split "
                           f"manifest (sha256 recorded {{m['data']['sha256'][:12]}}...); rerun the command")
    want = [s for s in os.environ.get("AUTOSIM_INTERNAL_EVAL_SPLITS", "train,val,test,ood").split(",") if s]
    requested = int(os.environ.get("AUTOSIM_INTERNAL_RP_HORIZON") or 0)
    expose_static = os.environ.get("AUTOSIM_INTERNAL_STATIC_FIELDS", "").strip().lower() in ("1", "true", "yes", "on")
    n_in = int(m["windowInput"])
    out = {{}}
    lay = m["layout"]
    with np.load(path, allow_pickle=False) as z:
        if lay["fieldsArray"]:
            fields = z[lay["fieldsArray"]]
        else:
            fields = np.stack([z[n] for n in lay["fields"]], axis=-1)
        n = fields.shape[0]
        scalars = (np.stack([np.asarray(z[s], dtype=np.float64).reshape(-1) for s in lay["scalars"]], axis=1)
                   if lay["scalars"] else np.zeros((n, 0)))
        dts = (np.asarray(z[lay["dt"]["array"]], dtype=np.float64).reshape(-1) if "array" in lay["dt"]
               else np.full(n, float(lay["dt"]["value"])))
        static = np.stack([z[s] for s in lay["static"]], axis=-1) if lay["static"] else None
        aux = {{a: z[a] for a in m.get("aux", [])}}
        for split, wins in m["windows"].items():
            if split not in want:
                continue
            stored = int(m["horizons"][split])
            horizon = stored if split == "ood" or not requested else requested
            if horizon > stored:
                raise ValueError(f"{{DATASET_ID}}: horizon {{horizon}} exceeds the {{stored}} frames stored "  # noqa: F821
                                 f"for split {{split}}")
            samples = []
            for i, s in wins:
                rec = {{"data_in": np.asarray(fields[i, s:s + n_in], dtype=np.float32),
                       "data_out": np.asarray(fields[i, s + n_in:s + n_in + horizon], dtype=np.float32),
                       "scalars": np.asarray(scalars[i], dtype=np.float64).ravel(),
                       "dt": float(dts[i]), "meta": {{"trajectory": int(i), "start": int(s)}}}}
                if expose_static and static is not None:
                    rec["static_fields"] = np.asarray(static[i], dtype=np.float32)
                if aux:
                    rec["aux"] = {{k: v[i] for k, v in aux.items()}}
                samples.append(rec)
            if samples:
                out[split] = samples
    return out
'''

INIT_TEMPLATE = '''"""Application directory of `{pid}`, generated by `autosim problem new` ({schema}, rollout form).

`problem.json` holds the resolved draft; `data/{pid}/split_manifest.json` the windows of each split
made by the framework. Add metric functions to `metrics/{pid}.py` and list them in `metrics/{pid}.json`.
"""

import os

NAME = {name!r}
_HERE = os.path.dirname(os.path.abspath(__file__))


def problems(registry):
    yield registry.ProblemSpec(
        problem_id={pid!r},
        access_file="access/{pid}.py",
        # Hidden from candidate programs and agents, as every application data root.
        data_root={data_root},
        field_names={fields!r},
        static_field_names={static!r},
        scalar_names={scalars!r},
        n_steps_input={n_in!r},
        rollout_horizon={horizon!r},
        max_horizon={horizon!r},
        n_train={n_train!r},
        n_val={n_val!r},
        n_test={n_test!r},
        n_ood={n_ood!r},
        ood_horizon={ood!r},
        metric_kind={pid!r},
        physics_tags=["user-problem", "trajectories"],
        display_name={display!r},
    )
'''


def write_rollout(p: dict[str, Any], d: dict[str, Any], out: Path, data_root_expr: str) -> dict[str, Any]:
    """Write the rollout-specific files; returns the manifest's rollout part."""
    pid = d["id"]
    splits = p["splits"]
    (out / "access" / f"{pid}.py").write_text(ACCESS_TEMPLATE.format(pid=pid, schema=SCHEMA))
    (out / "__init__.py").write_text(INIT_TEMPLATE.format(
        pid=pid, schema=SCHEMA, name=d["name"], data_root=data_root_expr, fields=list(d["fields"]),
        static=list(d["staticFields"]), scalars=list(d["scalars"]), n_in=d["windows"]["input"],
        horizon=d["windows"]["horizon"], n_train=splits.get("train", 0), n_val=splits.get("val", 0),
        n_test=splits.get("test", 0), n_ood=splits.get("ood", 0),
        ood=d["windows"]["oodHorizon"] if "ood" in splits else 0, display=d["displayName"]))
    f = p["_arrays"]["fields"]
    spatial = list(f.shape[2:-1])
    domain = f"on a grid {spatial}" if spatial else "as time series (no spatial grid)"
    lines = [d["description"].strip() or f"The problem `{pid}`.", "",
             f"{p['trajectories']} trajectories of {f.shape[1]} frames {domain}; "
             f"each window has {d['windows']['input']} input frame(s) and {d['windows']['horizon']} target frames.", ""]
    for name, v in d["fields"].items():
        lines.append(f"- field `{name}`" + (f", unit {v['unit']}" if v["unit"] else "")
                     + (f": {v['description']}" if v["description"] else ""))
    for name, v in d["scalars"].items():
        lines.append(f"- scalar `{name}` (constant per trajectory)" + (f", unit {v['unit']}" if v["unit"] else "")
                     + (f": {v['description']}" if v["description"] else ""))
    for name, v in d["staticFields"].items():
        lines.append(f"- static field `{name}`" + (f", unit {v['unit']}" if v["unit"] else "")
                     + (f": {v['description']}" if v["description"] else ""))
    dt = d["dt"].get("value")
    lines += ["", f"Time step {dt}." if dt is not None else "The time step varies by trajectory (`dt`).",
              f"{splits['train']} training windows."]
    (out / "descriptions" / f"{pid}.md").write_text("\n".join(lines) + "\n")
    return {"layout": {"fieldsArray": d["fieldsArray"], "fields": list(d["fields"]), "scalars": list(d["scalars"]),
                       "static": list(d["staticFields"]), "dt": dict(d["dt"])},
            "windowInput": d["windows"]["input"], "windows": dict(p["_windows"]),
            "horizons": {k: v for k, v in p["_horizons"].items() if k in p["_windows"]},
            "trajectoryLabels": p["_labels"]}


ROLLOUT_BUILTINS = [
    {"name": "valRmse", "builtin": True, "direction": "lower", "unit": "field units",
     "description": "Root mean square error over the scored fields and steps of the validation windows"},
]

PERSISTENCE = '''import numpy as np


def rollout(initial_window, scalars, dt, n_steps, static_fields=None):
    last = np.asarray(initial_window)[-1]
    return np.repeat(last[None], n_steps, axis=0)
'''


def check_rollout(out: Path, spec) -> dict[str, Any]:
    """Load the windows through the seed's access code and score the persistence control."""
    import seed_kb  # noqa: PLC0415

    from . import runner  # noqa: PLC0415

    access = seed_kb.rollout_access(spec)
    ns: dict[str, Any] = {}
    os.environ["AUTOSIM_INTERNAL_EVAL_SPLITS"] = "train,val,test,ood"
    exec(compile(access, f"<access {spec.problem_id}>", "exec"), ns)  # noqa: S102 - generated trusted code
    loaded = ns["load_samples"]()
    counts = {k: len(v) for k, v in loaded.items()}
    comparison = (Path(seed_kb.SEED) / "rollout_rmse.py").read_text()
    req = {"simulationId": "__persistence__", "datasetId": spec.problem_id, "accessCode": access,
           "comparisonCode": comparison, "runCode": PERSISTENCE, "language": "python",
           "fieldNames": list(spec.field_names), "splits": ["val", "train"], "fit": False, "seed": 0}
    resp = runner.run_eval(req)
    return {"accessCode": access, "loaded": counts, "train": loaded.get("train", []),
            "control": {"name": "persistence", "valRmse": resp.get("valRmse"), "trainRmse": resp.get("trainRmse"),
                        "valHomogenizedBaselineRmse": resp.get("valHomogenizedBaselineRmse"),
                        "tempVarRatioMin": resp.get("tempVarRatioMin"), "message": resp.get("message")}}
