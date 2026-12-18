"""Stage agent-facing training data (`train` split only) into a read-only workspace."""
from __future__ import annotations

import json
import os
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
import inspect
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from load_train import load_metadata, load_train_samples


def _accepts_static(fn) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    params = list(sig.parameters.values())
    if any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params):
        return True
    pos = [
        p for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    return len(pos) >= 5 or "static_fields" in sig.parameters


def _pearson(a: np.ndarray, b: np.ndarray) -> float | None:
    af = a.astype(np.float64).ravel() - float(np.mean(a))
    bf = b.astype(np.float64).ravel() - float(np.mean(b))
    da = math.sqrt(float(np.dot(af, af)))
    db = math.sqrt(float(np.dot(bf, bf)))
    if da <= 1e-12 or db <= 1e-12:
        return None
    return float(np.dot(af, bf) / (da * db))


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

    pass_static = _accepts_static(rollout_fn)
    sq_errs = []
    sq_per_step = []
    sq_per_chan = []
    ef_ratios = []
    dyn_pens = []
    term_corrs = []
    shape_ok = True
    finite = True

    field_names = meta.get("field_names") or []
    raw_n_scored = meta.get("n_scored_fields")
    n_scored = raw_n_scored if isinstance(raw_n_scored, int) and 0 < raw_n_scored < int(truth_h_shape_ch := (samples[0]["data_out"].shape[-1] if samples else 0)) else None
    scored_names = list(meta.get("scored_field_names") or (field_names[:n_scored] if n_scored is not None else field_names))

    for rec in samples:
        truth = rec["data_out"]
        h = int(horizon) if horizon and horizon > 0 else int(truth.shape[0])
        h = min(h, int(truth.shape[0]))
        truth_h = truth[:h]
        kwargs = {}
        if pass_static and "static_fields" in rec:
            kwargs["static_fields"] = rec["static_fields"]
        pred = np.asarray(
            rollout_fn(rec["data_in"], rec["scalars"], rec["dt"], h, **kwargs),
            dtype=np.float64,
        )
        if pred.shape != truth_h.shape:
            shape_ok = False
            continue
        if not np.isfinite(pred).all():
            finite = False
            continue
        t64 = truth_h.astype(np.float64)
        pred_s = pred[..., :n_scored] if n_scored is not None else pred
        t64_s = t64[..., :n_scored] if n_scored is not None else t64
        diff = pred_s - t64_s
        sq_errs.append(float(np.mean(diff * diff)))
        spatial_axes = tuple(range(1, diff.ndim))
        sq_per_step.append(np.mean(diff * diff, axis=spatial_axes))
        chan_axes = tuple(range(diff.ndim - 1))
        sq_per_chan.append(np.mean(diff * diff, axis=chan_axes))

        fl_axes = tuple(range(1, diff.ndim - 1))
        if fl_axes:
            t_fl = t64_s - t64_s.mean(axis=fl_axes, keepdims=True)
            p_fl = pred_s - pred_s.mean(axis=fl_axes, keepdims=True)
            et = float(np.mean(t_fl * t_fl))
            ep = float(np.mean(p_fl * p_fl))
            if et > 1e-12:
                ef_ratios.append(ep / et)
        if h >= 2:
            dp_num = float(np.mean(np.abs(np.diff(pred_s, axis=0))))
            dt_num = float(np.mean(np.abs(np.diff(t64_s, axis=0))))
            if dt_num > 1e-12:
                dyn_pens.append(abs(1.0 - dp_num / dt_num))
        tc = _pearson(pred_s[-1], t64_s[-1])
        if tc is not None:
            term_corrs.append(tc)

    train_rmse = math.sqrt(float(np.mean(sq_errs))) if (shape_ok and finite and sq_errs) else None
    per_step = [math.sqrt(float(x)) for x in np.mean(sq_per_step, axis=0)] if (shape_ok and finite and sq_per_step) else []
    per_chan = None
    if shape_ok and finite and sq_per_chan:
        chan_mse = np.mean(sq_per_chan, axis=0)
        names = scored_names if len(scored_names) == len(chan_mse) else [f"c{i}" for i in range(len(chan_mse))]
        per_chan = {name: math.sqrt(float(v)) for name, v in zip(names, chan_mse)}

    return {
        "shape_ok": shape_ok and len(samples) > 0,
        "finite": finite,
        "n_samples": len(samples),
        "horizon": len(per_step),
        "n_scored_fields": n_scored,
        "scored_field_names": scored_names,
        "train_rmse": train_rmse,
        "train_rmse_per_channel": per_chan,
        "per_step_rmse": per_step,
        "energy_fraction": float(np.mean(ef_ratios)) if ef_ratios else None,
        "dynamics_penalty": float(np.mean(dyn_pens)) if dyn_pens else None,
        "terminal_state_correlation": float(np.mean(term_corrs)) if term_corrs else None,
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

    raw_n_scored = getattr(spec, "n_scored_fields", None) if spec is not None else None
    n_scored = raw_n_scored if (isinstance(raw_n_scored, int) and 0 < raw_n_scored < len(field_names)) else None
    scored_field_names = list(field_names[:n_scored]) if n_scored is not None else list(field_names)

    sample0 = train_samples[0]
    metadata = {
        "dataset_id": dataset_id,
        "protocol": "rollout",
        "split": "train",
        "n_samples": len(train_samples),
        "field_names": field_names,
        "n_scored_fields": n_scored,
        "scored_field_names": scored_field_names,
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
