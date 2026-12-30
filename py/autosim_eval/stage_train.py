"""Stage agent-facing training data (`train` split only) into a read-only workspace."""
from __future__ import annotations

import json
import os
import shutil
import sqlite3
import sys
from pathlib import Path
from typing import Any

import numpy as np


_LOAD_TRAIN_PY = '''"""Load the staged training split samples and metadata for local analysis."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

_DIR = Path(__file__).resolve().parent


def load_metadata(path: str | Path | None = None) -> dict:
    p = Path(path) if path is not None else _DIR / "metadata.json"
    return json.loads(p.read_text(encoding="utf-8"))


def load_train_samples(path: str | Path | None = None) -> list[dict]:
    """Return a list of dicts matching `fit(train_samples)` schema:
    `{data_in, data_out, scalars, dt[, static_fields]}`."""
    p = Path(path) if path is not None else _DIR / "train_samples.npz"
    samples: list[dict] = []
    with np.load(p, allow_pickle=False) as z:
        n = int(z["n"])
        for i in range(n):
            rec = {
                "data_in": np.asarray(z[f"in_{i}"], dtype=np.float32),
                "data_out": np.asarray(z[f"out_{i}"], dtype=np.float32),
                "scalars": np.asarray(z[f"sc_{i}"], dtype=np.float64),
                "dt": float(z[f"dt_{i}"]),
            }
            sk = f"static_{i}"
            if sk in z.files:
                rec["static_fields"] = np.asarray(z[sk], dtype=np.float32)
            samples.append(rec)
    return samples


if __name__ == "__main__":
    meta = load_metadata()
    print(json.dumps(meta, indent=2))
'''


_LOAD_PREDICT_TRAIN_PY = '''"""Load staged `predict` training split arrays and metadata for local analysis."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

_DIR = Path(__file__).resolve().parent


def load_metadata(path: str | Path | None = None) -> dict:
    p = Path(path) if path is not None else _DIR / "metadata.json"
    return json.loads(p.read_text(encoding="utf-8"))


def load_train_samples(path: str | Path | None = None) -> dict[str, dict[str, np.ndarray]]:
    """Return the exact `fit(train)` dict: `{"inputs": {name: [n, ...]}, "targets": {name: [n, ...]}}`."""
    meta = load_metadata((Path(path).parent / "metadata.json") if path is not None else None)
    p = Path(path) if path is not None else _DIR / "train_samples.npz"
    with np.load(p, allow_pickle=False) as z:
        return {
            "inputs": {n: np.asarray(z[f"in__{n}"], dtype=np.float64) for n in meta["input_names"]},
            "targets": {n: np.asarray(z[f"out__{n}"], dtype=np.float64) for n in meta["output_names"]},
        }


if __name__ == "__main__":
    meta = load_metadata()
    print(json.dumps(meta, indent=2))
'''


_EVAL_PREDICT_TRAIN_PY = '''"""Run a candidate `predict` Python script locally on the staged training split."""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from load_train import load_metadata, load_train_samples


def evaluate_script(script_path: str, max_samples: int | None = None) -> dict:
    t0 = time.monotonic()
    meta = load_metadata()
    full_train = load_train_samples()
    in_names = list(meta["input_names"])
    out_names = list(meta["output_names"])
    extra_outputs = dict(meta.get("extra_outputs") or {})
    output_shapes = dict(meta.get("output_shapes") or {})
    entry_name = str(meta.get("entry") or "predict")

    spec = importlib.util.spec_from_file_location("_candidate_predict_train_eval", script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import candidate script: {script_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(Path(script_path).resolve().parent))
    try:
        spec.loader.exec_module(mod)
    finally:
        if sys.path and sys.path[0] == str(Path(script_path).resolve().parent):
            sys.path.pop(0)

    fit_executed = False
    fit_return = ""
    fit_fn = getattr(mod, "fit", None)
    if callable(fit_fn):
        res = fit_fn(load_train_samples())
        fit_executed = True
        fit_return = "" if res is None else (res if isinstance(res, str) else json.dumps(res, default=str))[:400]

    entry_fn = getattr(mod, entry_name, None)
    if not callable(entry_fn):
        raise RuntimeError(f"{script_path} does not define callable {entry_name}(...)")

    total_n = int(meta["n_samples"])
    n = min(total_n, int(max_samples)) if max_samples is not None and max_samples > 0 else total_n
    eval_inputs = {k: v[:n] for k, v in full_train["inputs"].items()}
    eval_targets = {k: v[:n] for k, v in full_train["targets"].items()}

    single = len(in_names) == 1 and len(out_names) == 1
    arg = eval_inputs[in_names[0]].copy() if single else {k: v.copy() for k, v in eval_inputs.items()}
    raw_out = entry_fn(arg)
    if single and not extra_outputs:
        out = {out_names[0]: raw_out}
    elif isinstance(raw_out, dict):
        out = raw_out
    else:
        out = {"__not_a_dict__": raw_out}

    expected = {k: tuple(int(s) for s in output_shapes[k]) for k in out_names}
    for k, like in extra_outputs.items():
        expected[k] = expected[like]
    all_names = list(out_names) + list(extra_outputs)

    shape_ok = True
    finite = True
    problem = ""
    arrays = {}
    if "__not_a_dict__" in out:
        shape_ok = False
        problem = f"{entry_name}() must return a dict keyed by {all_names}"
    else:
        missing = [k for k in all_names if k not in out]
        if missing:
            shape_ok = False
            problem = f"outputs missing from result: {missing}"
        else:
            for k in all_names:
                try:
                    arr = np.asarray(out[k], dtype=np.float64)
                except (TypeError, ValueError) as exc:
                    shape_ok = False
                    problem = f"output {k!r} is not numeric: {exc}"
                    break
                want = (n, *expected[k])
                if arr.shape != want:
                    shape_ok = False
                    problem = f"output {k!r} has shape {list(arr.shape)}, expected {list(want)}"
                    break
                if not np.isfinite(arr).all():
                    finite = False
                arrays[k] = arr

    train_rmse = None
    per_chan = None
    norm_rmse = None
    if shape_ok and finite and n > 0:
        per_chan = {}
        sq, count = 0.0, 0
        norm_parts = []
        for k in out_names:
            d = (arrays[k] - eval_targets[k]).ravel()
            r = float(math.sqrt(float(np.mean(d * d)))) if d.size else None
            per_chan[k] = r
            sq += float(np.sum(d * d))
            count += d.size
            s = float(np.std(full_train["targets"][k]))
            if r is not None and s > 0:
                norm_parts.append(r / s)
        train_rmse = float(math.sqrt(sq / count)) if count else None
        if len(norm_parts) == len(out_names) and norm_parts:
            norm_rmse = float(np.mean(norm_parts))

    return {
        "protocol": "predict",
        "entry": entry_name,
        "shape_ok": shape_ok and n > 0,
        "finite": finite,
        "n_samples": n,
        "scored_field_names": out_names,
        "train_rmse": train_rmse,
        "train_rmse_per_channel": per_chan,
        "train_normalized_rmse": norm_rmse,
        "fit_executed": fit_executed,
        "fit_return": fit_return,
        **({"problem": problem} if problem else {}),
        "elapsed_s": round(time.monotonic() - t0, 3),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate a candidate predict script on ./train_data")
    parser.add_argument("script", help="Path to candidate Python script")
    parser.add_argument("--samples", type=int, default=None, help="Limit number of training examples")
    args = parser.parse_args(argv)
    report = evaluate_script(args.script, max_samples=args.samples)
    print(json.dumps(report, indent=2))
    return 0 if (report["shape_ok"] and report["finite"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
'''


_EVAL_TRAIN_PY = '''"""Run a candidate Python script locally on the staged training split."""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

from _rollout_adapter import call_rollout
from _rollout_rmse import score_splits
from load_train import load_metadata, load_train_samples


def evaluate_script(script_path: str, max_samples: int | None = None, horizon: int | None = None) -> dict:
    t0 = time.monotonic()
    meta = load_metadata()
    samples = load_train_samples()
    if max_samples is not None and max_samples > 0:
        samples = samples[:max_samples]

    spec = importlib.util.spec_from_file_location("_candidate_train_eval", script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import candidate script: {script_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(Path(script_path).resolve().parent))
    try:
        spec.loader.exec_module(mod)
    finally:
        if sys.path and sys.path[0] == str(Path(script_path).resolve().parent):
            sys.path.pop(0)

    fit_executed = False
    fit_return = ""
    fit_fn = getattr(mod, "fit", None)
    if callable(fit_fn):
        res = fit_fn(load_train_samples())
        fit_executed = True
        fit_return = "" if res is None else str(res)[:400]

    rollout_fn = getattr(mod, "rollout", None)
    if not callable(rollout_fn):
        raise RuntimeError(f"{script_path} does not define callable rollout(...)")

    rolled = []
    shape_ok = True
    finite = True
    for rec in samples:
        truth = rec["data_out"]
        h = min(horizon, len(truth)) if horizon and horizon > 0 else len(truth)
        rec["data_out"] = truth[:h]
        # Match simulation_runner._drive: float64 working window, transport precision
        # before checking finiteness, then a singleton batch axis for scoring.
        pred, _ = call_rollout(
            rollout_fn, rec["data_in"].astype(np.float64), rec["scalars"],
            rec["dt"], h, rec.get("static_fields"),
        )
        if not isinstance(pred, np.ndarray) or pred.shape != rec["data_out"].shape:
            shape_ok = False
            continue
        pred = pred.astype(truth.dtype, copy=False)
        if not np.isfinite(pred).all():
            finite = False
            continue
        rolled.append({"preds": pred[:, None, ...], "shape_ok": True, "finite": True})

    metrics = {}
    if shape_ok and finite and rolled:
        metrics = score_splits(
            {"train": (rolled, samples)}, field_names=meta["field_names"],
            n_scored_fields=meta["n_scored_fields"], scoring_profile=meta["scoring_profile"],
            train_only=True,
        )
    per_step = metrics.get("train_per_step_rmse", [])

    return {
        "shape_ok": shape_ok and len(samples) > 0,
        "finite": finite,
        "n_samples": len(samples),
        "horizon": len(per_step),
        "n_scored_fields": meta["n_scored_fields"],
        "scored_field_names": meta["scored_field_names"],
        "scoring": "Built-in rollout RMSE on train only. Custom comparisons and metric hooks are not run.",
        "train_rmse": metrics.get("train_rmse"),
        "train_rmse_per_channel": metrics.get("train_rmse_per_channel"),
        "per_step_rmse": per_step,
        "energy_fraction": metrics.get("train_energy_fraction"),
        "dynamics_penalty": metrics.get("train_dynamics_penalty"),
        "terminal_state_correlation": metrics.get("train_terminal_state_correlation"),
        "fit_executed": fit_executed,
        "fit_return": fit_return,
        "elapsed_s": round(time.monotonic() - t0, 3),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate a candidate rollout script on ./train_data")
    parser.add_argument("script", help="Path to candidate Python script defining rollout(...)")
    parser.add_argument("--samples", type=int, default=None, help="Limit number of training samples")
    parser.add_argument("--horizon", type=int, default=None, help="Override rollout horizon")
    args = parser.parse_args(argv)
    report = evaluate_script(args.script, max_samples=args.samples, horizon=args.horizon)
    print(json.dumps(report, indent=2))
    return 0 if (report["shape_ok"] and report["finite"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _resolve_from_kb(kb_path: str, dataset_id: str) -> tuple[str, list[str], list[str], dict[str, Any] | None]:
    uri = f"file:{os.path.abspath(kb_path)}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(datasets)")}
        sel = "accessCode, fieldNames, staticFieldNames, protocol" if "protocol" in cols else "accessCode, fieldNames, staticFieldNames"
        row = conn.execute(f"SELECT {sel} FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
    finally:
        conn.close()
    if row is None:
        raise ValueError(f"dataset {dataset_id!r} not found in KB {kb_path}")
    access_code = str(row[0] or "")
    field_names = json.loads(row[1] or "[]")
    static_field_names = json.loads(row[2] or "[]")
    protocol_raw = row[3] if len(row) > 3 else None
    protocol = json.loads(protocol_raw) if isinstance(protocol_raw, str) and protocol_raw.strip() else None
    if not access_code.strip():
        raise ValueError(f"dataset {dataset_id!r} in KB {kb_path} has empty accessCode")
    return access_code, list(field_names), list(static_field_names), protocol


def _resolve_spec(dataset_id: str, app_dir: str | None, *, allow_missing: bool = False) -> Any | None:
    py_dir = str(Path(__file__).resolve().parents[1])
    if py_dir not in sys.path:
        sys.path.insert(0, py_dir)
    import dataset_registry  # noqa: PLC0415

    if app_dir:
        reg: dict[str, Any] = {}
        for part in str(app_dir).split(os.pathsep):
            if part.strip():
                dataset_registry.load_application(os.path.abspath(part.strip()), registry=reg)
        if dataset_id in reg:
            return reg[dataset_id]
        if not allow_missing:
            raise ValueError(f"dataset {dataset_id!r} not found in application {app_dir}")
    if dataset_id in dataset_registry.BUILTIN:
        return dataset_registry.BUILTIN[dataset_id]
    return None


def _access_from_spec(spec: Any, app_dir: str | None) -> str:
    if getattr(spec, "access_code", ""):
        return str(spec.access_code)
    py_dir = str(Path(__file__).resolve().parents[1])
    if py_dir not in sys.path:
        sys.path.insert(0, py_dir)
    import seed_kb  # noqa: PLC0415

    if callable(getattr(spec, "protocol_record", None)) and spec.protocol_record() is not None:
        return seed_kb.predict_access(spec)
    if getattr(spec, "access_file", ""):
        if getattr(spec, "app_dir", ""):
            return seed_kb.rollout_access(spec)
        if app_dir:
            p = Path(app_dir) / "access" / spec.access_file
            if p.exists():
                return p.read_text(encoding="utf-8")
    return seed_kb.well_access(spec)


def _channel_stats(samples: list[dict[str, Any]], field_names: list[str]) -> dict[str, dict[str, float]]:
    if not samples:
        return {}
    n_ch = int(samples[0]["data_out"].shape[-1])
    names = field_names if len(field_names) == n_ch else [f"c{i}" for i in range(n_ch)]
    out_stack = np.concatenate([np.asarray(s["data_out"], dtype=np.float64).reshape(-1, n_ch) for s in samples], axis=0)
    in_stack = np.concatenate([np.asarray(s["data_in"], dtype=np.float64).reshape(-1, n_ch) for s in samples], axis=0)
    stats: dict[str, dict[str, float]] = {}
    for idx, name in enumerate(names):
        col_out = out_stack[:, idx]
        col_in = in_stack[:, idx]
        stats[name] = {
            "in_min": float(np.nanmin(col_in)),
            "in_max": float(np.nanmax(col_in)),
            "in_mean": float(np.nanmean(col_in)),
            "in_std": float(np.nanstd(col_in)),
            "out_min": float(np.nanmin(col_out)),
            "out_max": float(np.nanmax(col_out)),
            "out_mean": float(np.nanmean(col_out)),
            "out_std": float(np.nanstd(col_out)),
        }
    return stats


def _predict_array_stats(stacked: dict[str, np.ndarray]) -> dict[str, dict[str, Any]]:
    stats: dict[str, dict[str, Any]] = {}
    for name, arr in stacked.items():
        finite = arr[np.isfinite(arr)]
        stats[name] = {
            "shape": list(arr.shape[1:]),
            "min": float(finite.min()) if finite.size else None,
            "max": float(finite.max()) if finite.size else None,
            "mean": float(finite.mean()) if finite.size else None,
            "std": float(finite.std()) if finite.size else None,
        }
    return stats


def _stage_predict(
    *,
    dataset_id: str,
    dest: Path,
    train_samples: list[dict[str, Any]],
    protocol: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    from .predict_eval import load_examples  # noqa: PLC0415

    entry = str(protocol.get("entry") or "predict")
    input_names = [str(n) for n in (protocol.get("inputs") or [])]
    output_names = [str(n) for n in (protocol.get("outputs") or [])]
    extra_outputs = {str(k): str(v) for k, v in (protocol.get("extraOutputs") or {}).items()}
    if not input_names or not output_names:
        raise ValueError(f"predict dataset {dataset_id!r} declares empty inputs or outputs")
    # Reuse predict_eval's strict validator by supplying train both as train and non-empty val placeholder.
    loaded = load_examples(
        {"train": train_samples, "val": train_samples[:1]},
        ["train"],
        {"entry": entry, "inputs": input_names, "outputs": output_names, "extraOutputs": extra_outputs},
    )["train"]
    stacked_in = loaded["inputs"]
    stacked_out = loaded["targets"]

    arrays: dict[str, np.ndarray] = {}
    for name, arr in stacked_in.items():
        arrays[f"in__{name}"] = np.asarray(arr, dtype=np.float64)
    for name, arr in stacked_out.items():
        arrays[f"out__{name}"] = np.asarray(arr, dtype=np.float64)
    np.savez(dest / "train_samples.npz", **arrays)

    metadata = {
        "dataset_id": dataset_id,
        "protocol": "predict",
        "entry": entry,
        "split": "train",
        "n_samples": int(loaded["n"]),
        "input_names": input_names,
        "output_names": output_names,
        "extra_outputs": extra_outputs,
        "field_names": output_names,
        "n_scored_fields": None,
        "scored_field_names": output_names,
        "static_field_names": [],
        "scalar_names": [],
        "input_shapes": {n: list(a.shape[1:]) for n, a in stacked_in.items()},
        "output_shapes": {n: list(a.shape[1:]) for n, a in stacked_out.items()},
        "input_stats": _predict_array_stats(stacked_in),
        "target_stats": _predict_array_stats(stacked_out),
        "seed": int(seed),
    }
    (dest / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    (dest / "load_train.py").write_text(_LOAD_PREDICT_TRAIN_PY, encoding="utf-8")
    (dest / "eval_train.py").write_text(_EVAL_PREDICT_TRAIN_PY, encoding="utf-8")
    return metadata


def _stage_rollout(
    *,
    dataset_id: str,
    dest: Path,
    train_samples: list[dict[str, Any]],
    field_names: list[str],
    static_field_names: list[str],
    scalar_names: list[str],
    spec: Any | None,
    seed: int,
) -> dict[str, Any]:
    arrays: dict[str, np.ndarray] = {"n": np.array(len(train_samples), dtype=np.int64)}
    dt_values: list[float] = []
    for i, rec in enumerate(train_samples):
        arrays[f"in_{i}"] = np.asarray(rec["data_in"], dtype=np.float32)
        arrays[f"out_{i}"] = np.asarray(rec["data_out"], dtype=np.float32)
        arrays[f"sc_{i}"] = np.asarray(rec.get("scalars", []), dtype=np.float64).ravel()
        dt = float(rec.get("dt", 1.0))
        arrays[f"dt_{i}"] = np.array(dt, dtype=np.float64)
        dt_values.append(dt)
        if "static_fields" in rec:
            arrays[f"static_{i}"] = np.asarray(rec["static_fields"], dtype=np.float32)

    np.savez(dest / "train_samples.npz", **arrays)

    from .seed.rollout_rmse import _resolve_scored_channels, _scored_field_names

    raw_n_scored = getattr(spec, "n_scored_fields", None)
    n_scored = raw_n_scored if (isinstance(raw_n_scored, int) and 0 < raw_n_scored < len(field_names)) else None
    n_eff, _ = _resolve_scored_channels({"train": ([], train_samples)}, field_names, n_scored)
    profile = spec.scoring_profile() if spec is not None else {}

    sample0 = train_samples[0]
    metadata = {
        "dataset_id": dataset_id,
        "protocol": "rollout",
        "split": "train",
        "n_samples": len(train_samples),
        "field_names": field_names,
        "n_scored_fields": n_scored,
        "scored_field_names": _scored_field_names(field_names, n_eff),
        "scoring_profile": {k: profile[k] for k in ("excludeStaticZeroCells", "pressureMode") if k in profile},
        "static_field_names": static_field_names,
        "scalar_names": scalar_names,
        "input_shape": list(np.asarray(sample0["data_in"]).shape),
        "output_shape": list(np.asarray(sample0["data_out"]).shape),
        "n_steps_input": int(np.asarray(sample0["data_in"]).shape[0]),
        "rollout_horizon": int(np.asarray(sample0["data_out"]).shape[0]),
        "dt_values": dt_values,
        "channel_stats": _channel_stats(train_samples, field_names),
        "seed": int(seed),
    }
    (dest / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    (dest / "load_train.py").write_text(_LOAD_TRAIN_PY, encoding="utf-8")
    # Keep the helper runnable without an AutoSim installation. Only stage the built-in
    # code, never a KB comparison, application metric hook or held-out data.
    source = Path(__file__).resolve().parent
    shutil.copyfile(source / "seed" / "rollout_rmse.py", dest / "_rollout_rmse.py")
    shutil.copyfile(source / "rollout_adapter.py", dest / "_rollout_adapter.py")
    (dest / "eval_train.py").write_text(_EVAL_TRAIN_PY, encoding="utf-8")
    return metadata


def stage_train_workspace(
    *,
    dataset_id: str,
    out_dir: str | Path,
    kb_path: str | None = None,
    app_dir: str | None = None,
    seed: int = 0,
    horizon: int | None = None,
) -> dict[str, Any]:
    """Load ONLY the training split for `dataset_id` and stage workspace files under `out_dir`."""
    spec = _resolve_spec(dataset_id, app_dir, allow_missing=bool(kb_path))
    if kb_path:
        access_code, field_names, static_field_names, protocol = _resolve_from_kb(kb_path, dataset_id)
    elif spec is not None:
        access_code = _access_from_spec(spec, app_dir)
        field_names = list(spec.field_names)
        static_field_names = list(spec.static_field_names)
        protocol = spec.protocol_record() if callable(getattr(spec, "protocol_record", None)) else None
    else:
        raise ValueError(f"cannot resolve dataset {dataset_id!r}: pass --kb or --app-dir")

    scalar_names = list(getattr(spec, "scalar_names", []) or [])
    is_predict = isinstance(protocol, dict) and protocol.get("kind") == "predict"

    env_keys = (
        "AUTOSIM_INTERNAL_EVAL_SPLITS",
        "AUTOSIM_INTERNAL_EVAL_SEED",
        "AUTOSIM_INTERNAL_STATIC_FIELDS",
        "AUTOSIM_INTERNAL_RP_HORIZON",
    )
    saved_env = {k: os.environ.get(k) for k in env_keys}
    try:
        os.environ["AUTOSIM_INTERNAL_EVAL_SPLITS"] = "train"
        os.environ["AUTOSIM_INTERNAL_EVAL_SEED"] = str(int(seed))
        if not is_predict and static_field_names:
            os.environ["AUTOSIM_INTERNAL_STATIC_FIELDS"] = "1"
        else:
            os.environ.pop("AUTOSIM_INTERNAL_STATIC_FIELDS", None)
        if not is_predict and horizon is not None and horizon > 0:
            os.environ["AUTOSIM_INTERNAL_RP_HORIZON"] = str(int(horizon))
        else:
            os.environ.pop("AUTOSIM_INTERNAL_RP_HORIZON", None)

        ns: dict[str, Any] = {}
        exec(compile(access_code, f"<{dataset_id}_access>", "exec"), ns)
        splits = ns["load_samples"]()
    finally:
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    train_samples = list(splits.get("train") or [])
    if not train_samples:
        raise ValueError(f"dataset {dataset_id!r} returned zero training samples")

    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    if is_predict:
        assert protocol is not None
        return _stage_predict(
            dataset_id=dataset_id,
            dest=dest,
            train_samples=train_samples,
            protocol=protocol,
            seed=seed,
        )
    return _stage_rollout(
        dataset_id=dataset_id,
        dest=dest,
        train_samples=train_samples,
        field_names=field_names,
        static_field_names=static_field_names,
        scalar_names=scalar_names,
        spec=spec,
        seed=seed,
    )


def main(argv: list[str] | None = None) -> int:
    import argparse  # noqa: PLC0415

    parser = argparse.ArgumentParser(description="Stage training split workspace")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--kb", default=None)
    parser.add_argument("--app-dir", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--horizon", type=int, default=None)
    args = parser.parse_args(argv)
    meta = stage_train_workspace(
        dataset_id=args.dataset,
        out_dir=args.out_dir,
        kb_path=args.kb,
        app_dir=args.app_dir,
        seed=args.seed,
        horizon=args.horizon,
    )
    sys.stdout.write(json.dumps(meta) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
