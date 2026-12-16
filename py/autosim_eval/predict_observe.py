"""Observation tools of a `predict` problem (examples of input and target arrays, no time axis).

The `predict` counterpart of ``observation.py``: trusted, training split only, ``autosim.observation/v1``
JSON with bounded measurements and no image. ``autosim_eval observe`` dispatches here when the request
carries a ``predict`` protocol record.

Tools:

  * ``profile``: per input and target name the per-example shape and the min, max, mean and standard
    deviation over the training examples; a correlation table between the scalar components of the
    inputs and of the targets (flattened, bounded); the first examples, truncated.
  * ``binned``: the training targets binned by one input component (quantile bins): per bin the count,
    the input range and the mean and standard deviation of each target component.
  * ``residual``: a stored program fitted (its ``fit(train)``) and run on the training examples in the
    sandboxed child, then its residuals binned like ``binned``: per bin the RMSE of each target component.
    The program never sees validation or test data; the parent holds the targets as for any evaluation.
"""

from __future__ import annotations

from typing import Any

import numpy as np

PROTOCOL = "autosim.observation/v1"
TOOL_VERSION = "predict-observation/1"
TOOLS = ("profile", "binned", "residual")
MAX_COMPONENTS = 24      # scalar components of the inputs (and of the targets) in the correlation table
MAX_BINS = 16
MAX_EXAMPLES_SHOWN = 3
MAX_VALUES_SHOWN = 64


def _failed(dataset_id: str, tool: str, reason: str) -> dict[str, Any]:
    return {"protocol": PROTOCOL, "status": "failed", "datasetId": dataset_id, "toolName": tool,
            "toolVersion": TOOL_VERSION, "scope": "train", "parameters": {}, "measurements": {},
            "summary": reason, "applicability": {"status": "invalid", "reason": reason},
            "artifactRefs": [], "provenance": {"protocol": "predict"}}


def _complete(dataset_id: str, tool: str, parameters: dict, measurements: dict, summary: str,
              n: int) -> dict[str, Any]:
    return {"protocol": PROTOCOL, "status": "complete", "datasetId": dataset_id, "toolName": tool,
            "toolVersion": TOOL_VERSION, "scope": "train", "parameters": parameters,
            "measurements": measurements, "summary": summary,
            "applicability": {"status": "valid", "reason": f"{n} training examples of a predict problem"},
            "artifactRefs": [], "provenance": {"protocol": "predict", "split": "train", "examples": n}}


def _num(v: float) -> float | None:
    return float(v) if np.isfinite(v) else None


def _components(arrays: dict[str, np.ndarray], limit: int) -> list[tuple[str, np.ndarray]]:
    """(label, values over examples) for the scalar components of named arrays [n, ...], at most
    ``limit`` (the first components of each name, names in order)."""
    out: list[tuple[str, np.ndarray]] = []
    for name, a in arrays.items():
        flat = a.reshape(a.shape[0], -1)
        for j in range(flat.shape[1]):
            if len(out) >= limit:
                return out
            out.append((name if flat.shape[1] == 1 else f"{name}[{j}]", flat[:, j]))
    return out


def _corr(a: np.ndarray, b: np.ndarray) -> float | None:
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3 or np.std(a[ok]) == 0 or np.std(b[ok]) == 0:
        return None
    return _num(float(np.corrcoef(a[ok], b[ok])[0, 1]))


def _profile(train: dict[str, Any], access_code: str, protocol: dict) -> dict[str, Any]:
    from .predict_eval import summarize_train  # noqa: PLC0415

    summary = summarize_train(access_code, protocol, MAX_EXAMPLES_SHOWN, MAX_VALUES_SHOWN)
    ins = _components(train["inputs"], MAX_COMPONENTS)
    outs = _components(train["targets"], MAX_COMPONENTS)
    table = [{"input": li, **{lo: _corr(vi, vo) for lo, vo in outs}} for li, vi in ins]
    return {**summary, "correlation": {"rows": table, "inputComponents": [l for l, _ in ins],
                                       "targetComponents": [l for l, _ in outs],
                                       "truncated": len(ins) >= MAX_COMPONENTS or len(outs) >= MAX_COMPONENTS}}


def _bins(values: np.ndarray, bins: int) -> np.ndarray:
    edges = np.unique(np.quantile(values[np.isfinite(values)], np.linspace(0, 1, bins + 1)))
    return edges if edges.size >= 2 else np.array([values.min(), values.max() + 1e-12])


def _binned(train: dict[str, Any], input_name: str, component: int, bins: int,
            residual: dict[str, np.ndarray] | None = None) -> dict[str, Any]:
    if input_name not in train["inputs"]:
        raise ValueError(f"unknown input {input_name!r} (inputs: {sorted(train['inputs'])})")
    flat = train["inputs"][input_name].reshape(train["n"], -1)
    if not 0 <= component < flat.shape[1]:
        raise ValueError(f"input {input_name!r} has {flat.shape[1]} component(s); component {component} is out of range")
    x = flat[:, component]
    edges = _bins(x, bins)
    which = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, edges.size - 2)
    targets = _components(train["targets"], MAX_COMPONENTS)
    resid = _components(residual, MAX_COMPONENTS) if residual is not None else None
    rows = []
    for b in range(edges.size - 1):
        sel = which == b
        row: dict[str, Any] = {"bin": b, "count": int(sel.sum()), "inputMin": _num(float(edges[b])),
                               "inputMax": _num(float(edges[b + 1]))}
        if sel.any():
            if resid is None:
                row["targets"] = {l: {"mean": _num(float(np.mean(v[sel]))), "std": _num(float(np.std(v[sel])))}
                                  for l, v in targets}
            else:
                row["residualRmse"] = {l: _num(float(np.sqrt(np.mean(v[sel] ** 2)))) for l, v in resid}
                row["residualMean"] = {l: _num(float(np.mean(v[sel]))) for l, v in resid}
        rows.append(row)
    return {"input": input_name, "component": component, "bins": rows, "examples": int(train["n"])}


def _residuals(request: dict[str, Any], protocol: dict, train: dict[str, Any]) -> dict[str, np.ndarray]:
    """A program's training-set residuals (targets minus predictions), its ``fit`` run first, in the
    sandboxed child. Raises with the evaluator's message when the program does not run."""
    from . import predict_eval  # noqa: PLC0415

    proto = predict_eval._protocol({"protocol": protocol})
    req = {"protocol": protocol, "language": request.get("language") or "python",
           "runCode": request.get("runCode") or "", "datasetId": request.get("datasetId"), "fit": True}
    language = str(req["language"]).lower()
    if language != "python":
        from . import runner  # noqa: PLC0415

        guard = runner._julia_eval_guard() if language == "julia" else f"unsupported language {language!r}"
        if guard is not None:
            raise ValueError(guard)
    resp = predict_eval._run_candidate(req, proto, language, {"train": train}, {}, True, keep_preds=True)
    preds = resp.pop("_preds", None)
    if not resp.get("shapeOk") or preds is None:
        raise ValueError(f"the program did not produce training predictions: {resp.get('message')}")
    return {n: train["targets"][n] - preds["train"][n] for n in proto["outputs"]}


def observe_predict(request: dict[str, Any]) -> dict[str, Any]:
    """Run one `predict` observation tool; returns ``autosim.observation/v1`` JSON."""
    from .predict_eval import train_examples  # noqa: PLC0415

    dataset_id = str(request.get("datasetId") or "")
    tool = str(request.get("toolName") or "profile")
    if tool not in TOOLS:
        return _failed(dataset_id, tool, f"tool {tool!r} is not available for a predict problem "
                                         f"(available: {', '.join(TOOLS)})")
    if request.get("scope", "train") != "train":
        return _failed(dataset_id, tool, "observations are restricted to the train split")
    protocol = request.get("protocol") or {}
    access_code = str(request.get("accessCode") or "")
    try:
        train = train_examples(access_code, protocol, 10**9)
    except Exception as exc:  # noqa: BLE001 - a failed load is a bounded protocol state
        return _failed(dataset_id, tool, f"training examples not loaded ({type(exc).__name__}: {exc})")
    n = int(train["n"])
    try:
        if tool == "profile":
            m = _profile(train, access_code, protocol)
            names = ", ".join(f"{k} {v['shape']}" for k, v in m["inputs"].items())
            outs = ", ".join(f"{k} {v['shape']}" for k, v in m["targets"].items())
            return _complete(dataset_id, tool, {}, m,
                             f"{n} training examples; inputs {names}; targets {outs}.", n)
        component = int(request.get("component") or 0)
        bins = max(2, min(int(request.get("bins") or 8), MAX_BINS))
        input_name = str(request.get("input") or next(iter(train["inputs"])))
        params = {"input": input_name, "component": component, "bins": bins}
        if tool == "binned":
            m = _binned(train, input_name, component, bins)
            return _complete(dataset_id, tool, params, m,
                             f"training targets in {len(m['bins'])} bins of {input_name}[{component}]", n)
        resid = _residuals(request, protocol, train)
        m = _binned(train, input_name, component, bins, residual=resid)
        m["trainRmse"] = _num(float(np.sqrt(np.mean(np.concatenate([r.ravel() for r in resid.values()]) ** 2))))
        params["simulationId"] = request.get("simulationId")
        return _complete(dataset_id, tool, params, m,
                         f"training residuals of {request.get('simulationId') or 'the program'} in "
                         f"{len(m['bins'])} bins of {input_name}[{component}]", n)
    except Exception as exc:  # noqa: BLE001
        return _failed(dataset_id, tool, f"{type(exc).__name__}: {exc}")
