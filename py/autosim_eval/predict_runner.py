"""Untrusted child of a `predict` evaluation: runs the candidate's entry function on input arrays.

Invoked as ``python -m autosim_eval predict-run <scratch>`` by ``predict_eval.py``, inside the same
bubblewrap namespace as the rollout child (``simulation_runner.py``). The scratch directory holds:

  * ``predict_request.npz`` and ``predict_request.json``: the INPUT arrays of every split, stacked
    ``[n, *shape]`` per input name, and the declared entry function, input and output names and the
    expected per-example shape of each output. No targets.
  * ``predict_train.npz`` (only when fitting is enabled): the train split's inputs AND targets, for the
    candidate's optional ``fit(train)``.
  * ``run_code.py`` or ``run_code.jl``: the candidate.

Candidate contract (documented in docs/applications.md):

  * One input and one output: ``predict(x) -> y`` with ``x`` ``[n, *input_shape]`` and ``y``
    ``[n, *output_shape]``. Several: ``predict(inputs) -> outputs``, dictionaries keyed by name.
    ``predict`` is the default name; the problem may declare another.
  * Optional ``fit(train)`` with ``train = {"inputs": {name: [n, ...]}, "targets": {name: [n, ...]}}``,
    called once before the entry function, as under the rollout protocol.
  * Optional ``parameters()``, called after scoring.

The child checks the output shapes and finiteness and writes ``predict_response.npz`` and
``status.json``; the trusted parent scores against the targets it kept.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

from . import fit_parameters, fit_witness
from .simulation_runner import _clip_findings, _exec, _install_caps, _write_status

REQUEST_NPZ = "predict_request.npz"
REQUEST_JSON = "predict_request.json"
TRAIN_NPZ = "predict_train.npz"
RESPONSE_NPZ = "predict_response.npz"

# Julia side of the marshalling: build Julia dictionaries of Float64 arrays from numpy arrays, and read
# a candidate's output back (an array, or an AbstractDict / NamedTuple of arrays keyed by name).
_JULIA_HELPERS = r"""
module __AutosimPredict
asarray(x) = Array{Float64}(x)
newdict() = Dict{String,Any}()
isnamed(x) = x isa AbstractDict || x isa NamedTuple
keylist(x) = String[string(k) for k in keys(x)]
getval(x::NamedTuple, k) = x[Symbol(k)]
getval(x::AbstractDict, k) = haskey(x, k) ? x[k] : x[Symbol(k)]
end
"""


def _load_request(scratch: str) -> tuple[dict, dict[str, dict[str, np.ndarray]]]:
    with open(os.path.join(scratch, REQUEST_JSON)) as f:
        meta = json.load(f)
    z = np.load(os.path.join(scratch, REQUEST_NPZ), allow_pickle=False)
    inputs = {split: {name: z[f"{split}__in__{name}"] for name in meta["inputs"]}
              for split in meta["splits"]}
    return meta, inputs


def _load_train(scratch: str, meta: dict) -> dict[str, dict[str, np.ndarray]]:
    z = np.load(os.path.join(scratch, TRAIN_NPZ), allow_pickle=False)
    return {"inputs": {n: z[f"in__{n}"] for n in meta["inputs"]},
            "targets": {n: z[f"out__{n}"] for n in meta["outputs"]}}


class _Python:
    """A Python candidate: plain dictionaries of numpy arrays."""

    def __init__(self, scratch: str):
        self.ns = _exec(open(os.path.join(scratch, "run_code.py")).read(), "_simulation")

    def function(self, name: str):
        fn = self.ns.get(name)
        return fn if callable(fn) else None

    def call_entry(self, fn, meta: dict, arrays: dict[str, np.ndarray]):
        single = len(meta["inputs"]) == 1 and len(meta["outputs"]) == 1
        arg = arrays[meta["inputs"][0]].copy() if single else {k: v.copy() for k, v in arrays.items()}
        out = fn(arg)
        if single and not meta.get("extraOutputs"):
            return {meta["outputs"][0]: out}
        return out if isinstance(out, dict) else {"__not_a_dict__": out}

    def call_fit(self, fn, train):
        return fn(train)


class _Julia:
    """A Julia candidate through juliacall: arguments become Julia `Dict{String,Any}` of `Array{Float64}`
    (indices as in numpy, 1-based), results are read back by name."""

    def __init__(self, scratch: str):
        from juliacall import Main as jl  # noqa: PLC0415 - julia-only

        self.jl = jl
        jl.seval(_JULIA_HELPERS)
        self.h = jl.seval("__AutosimPredict")
        jl.include(os.path.join(scratch, "run_code.jl"))
        self.ns = {name: getattr(jl, name, None) for name in ("fit", "parameters")}

    def function(self, name: str):
        try:
            fn = getattr(self.jl, name)
        except AttributeError:
            return None
        return fn if fn is not None and bool(self.jl.isa(fn, self.jl.Function)) else None

    def _dict(self, arrays: dict[str, np.ndarray]):
        d = self.h.newdict()
        for k, v in arrays.items():
            self.jl.setindex_b(d, self.h.asarray(np.ascontiguousarray(v, dtype=np.float64)), k)
        return d

    def _read(self, value) -> np.ndarray:
        return np.ascontiguousarray(np.asarray(self.h.asarray(value), dtype=np.float64))

    def call_entry(self, fn, meta: dict, arrays: dict[str, np.ndarray]):
        single = len(meta["inputs"]) == 1 and len(meta["outputs"]) == 1
        if single:
            x = self.h.asarray(np.ascontiguousarray(arrays[meta["inputs"][0]], dtype=np.float64))
            if not meta.get("extraOutputs"):
                return {meta["outputs"][0]: self._read(fn(x))}
            out = fn(x)
        else:
            out = fn(self._dict(arrays))
        if not bool(self.h.isnamed(out)):
            return {"__not_a_dict__": out}
        return {str(k): self._read(self.h.getval(out, k)) for k in self.h.keylist(out)}

    def call_fit(self, fn, train):
        d = self.h.newdict()
        self.jl.setindex_b(d, self._dict(train["inputs"]), "inputs")
        self.jl.setindex_b(d, self._dict(train["targets"]), "targets")
        ret = fn(d)
        return None if ret is None else (str(ret) if not isinstance(ret, (str, dict, list)) else ret)


def _check_outputs(out: dict, meta: dict, split: str, n: int) -> tuple[bool, np.ndarray, dict, str]:
    """(shape_ok, finite per example, arrays by output name, problem) for one split."""
    expected = {name: tuple(int(s) for s in meta["outputShapes"][split][name]) for name in meta["outputs"]}
    # Unscored extra outputs take the per-example shape of their reference target.
    extras = meta.get("extraOutputs") or {}
    expected.update({name: expected[like] for name, like in extras.items()})
    names = list(meta["outputs"]) + list(extras)
    if "__not_a_dict__" in out:
        return False, np.zeros(n, dtype=bool), {}, (
            f"the entry function must return a dictionary keyed by the output names {names} when the "
            "problem has several inputs or outputs, or extra outputs")
    missing = [k for k in names if k not in out]
    if missing:
        return False, np.zeros(n, dtype=bool), {}, f"outputs missing from the result: {missing}"
    arrays: dict[str, np.ndarray] = {}
    for name in names:
        try:
            arr = np.asarray(out[name], dtype=np.float64)
        except (TypeError, ValueError) as exc:
            return False, np.zeros(n, dtype=bool), {}, f"output {name!r} is not numeric: {exc}"
        want = (n, *expected[name])
        if arr.shape != want:
            return False, np.zeros(n, dtype=bool), {}, (
                f"output {name!r} on split {split!r} has shape {list(arr.shape)}, expected {list(want)}")
        arrays[name] = arr
    finite = np.ones(n, dtype=bool)
    for arr in arrays.values():
        finite &= np.isfinite(arr.reshape(n, -1)).all(axis=1) if n else finite
    return True, finite, arrays, ""


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    scratch = argv[0] if argv else "."
    from . import simulation_runner as _sr  # noqa: PLC0415

    _sr._SCRATCH = scratch  # the cap handler writes its status here
    from .sandbox import blocked_roots, install_inproc_guard  # noqa: PLC0415

    _install_caps()
    try:
        meta, inputs = _load_request(scratch)
    except Exception as e:  # noqa: BLE001
        _write_status(scratch, status="runtime_error", message=f"request load failed: {type(e).__name__}: {e}")
        return 0
    if os.environ.get("AUTOSIM_INTERNAL_SANDBOX_MODE") != "bwrap":
        install_inproc_guard(blocked_roots())

    lang = os.environ.get("AUTOSIM_INTERNAL_SIM_LANG", "python").lower()
    try:
        cand = _Julia(scratch) if lang == "julia" else _Python(scratch)
    except Exception as e:  # noqa: BLE001
        _write_status(scratch, status="compile_error",
                      message=f"candidate compile failed ({lang}): {type(e).__name__}: {e}")
        return 0
    entry_name = str(meta["entry"])
    entry = cand.function(entry_name)
    if entry is None:
        _write_status(scratch, status="no_entry",
                      message=f"the candidate defines no callable {entry_name}() (the entry function "
                              "this problem declares)")
        return 0

    findings, findings_truncated, fit_return = "", False, ""
    fit = cand.function("fit")
    fit_defined = fit is not None
    fit_staged = os.path.exists(os.path.join(scratch, TRAIN_NPZ))
    fit_executed = False
    fit_mutated_state = None
    before_digest = after_digest = None
    if fit_defined and fit_staged:
        try:
            before = fit_witness.snapshot(lang, cand.ns)
            ret = cand.call_fit(fit, _load_train(scratch, meta))
            fit_executed = True
            after = fit_witness.snapshot(lang, cand.ns)
            fit_mutated_state = fit_witness.verdict(before, after)
            before_digest, after_digest = before[0], after[0]
            if ret is not None:
                raw = ret if isinstance(ret, str) else json.dumps(ret, default=str)
                findings, findings_truncated = _clip_findings(raw)
                fit_return = findings
        except Exception as e:  # noqa: BLE001
            _write_status(scratch, status="runtime_error", message=f"fit() error: {type(e).__name__}: {e}",
                          fit_defined=True, fit_staged=True, fit_executed=False)
            return 0

    arrays_out: dict[str, np.ndarray] = {}
    shape_ok: dict[str, bool] = {}
    problems: dict[str, str] = {}
    try:
        for split, arrays in inputs.items():
            n = int(next(iter(arrays.values())).shape[0]) if arrays else 0
            out = cand.call_entry(entry, meta, arrays)
            ok, finite, outs, problem = _check_outputs(out if isinstance(out, dict) else {"__not_a_dict__": out},
                                                       meta, split, n)
            shape_ok[split] = ok
            if problem:
                problems[split] = problem
            arrays_out[f"{split}__finite"] = finite
            for name, arr in outs.items():
                arrays_out[f"{split}__out__{name}"] = arr
    except Exception as e:  # noqa: BLE001
        _write_status(scratch, status="runtime_error",
                      message=f"runtime error in {entry_name}(): {type(e).__name__}: {e}",
                      fit_defined=fit_defined, fit_staged=fit_staged, fit_executed=fit_executed)
        return 0
    np.savez(os.path.join(scratch, RESPONSE_NPZ), **arrays_out)
    final = dict(
        status="ok", shape_ok=shape_ok, problems=problems, findings=findings,
        findings_truncated=findings_truncated, fit_defined=fit_defined, fit_staged=fit_staged,
        fit_executed=fit_executed, fit_contract_violation="", fit_return=fit_return,
        fit_mutated_state=fit_mutated_state, fit_state_digest_before=before_digest,
        fit_state_digest_after=after_digest,
    )
    _write_status(scratch, **final)
    parameters = cand.function("parameters")
    if parameters is not None:
        _sr._FINAL_STATUS = final
        caller = parameters if lang == "python" else fit_parameters.julia_caller(cand.jl, parameters)
        final = {**final, **fit_parameters.capture(caller, None, after_fit=fit_executed)}
        _write_status(scratch, **final)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
