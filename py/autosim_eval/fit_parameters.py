"""Fitted values reported by a candidate's optional ``parameters()`` function, as bounded JSON.

A dataset rubric can require ``parameters()``: called after ``fit``, it returns a named collection of
the fitted scalars and small matrices (for Julia, a ``Dict`` of ``name => (value = ..., description =
"...")``). Until this module existed the framework never called it, so the only record of a fitted
value was the free-text return string of ``fit``. This module

* calls ``parameters()`` in the sandboxed child AFTER every scored rollout has been computed, so the
  call cannot change a score, a gate input or an admission;
* converts the result to JSON with fixed bounds (depth, keys, array elements, string length, total
  bytes), never by evaluating the value's own display methods;
* records whether module state at the call still equals the state right after ``fit``
  (``stateMatchesFit``, tri-state like ``fit_witness.verdict``), so a reader knows whether the values
  describe the fit behind the scored rollout;
* computes the FIT IDENTITY in the trusted parent: seed, window count, fit horizon, per-window
  scalars (for calendar datasets the year and month of each window's last input frame) and a SHA256
  over the exact training arrays the child received.

LOG-ONLY. Nothing here can change an admission, a gate or a score. A failure is recorded as an error
string on the eval record and never fails the evaluation.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any

import numpy as np

#: Total bytes of the serialized JSON. A larger result keeps every small entry, shortens large arrays
#: and names what it shortened or left out (`bound`).
MAX_BYTES = 65536
#: Nesting depth of containers.
MAX_DEPTH = 6
#: Entries of one mapping.
MAX_KEYS = 512
#: Elements of one array or sequence written as values; a larger numeric array is summarized.
MAX_ELEMENTS = 4096
#: Characters of one string.
MAX_STRING = 2000
#: Windows listed by scalar value in a fit identity.
MAX_IDENTITY_WINDOWS = 1024


class PreSerialized(str):
    """JSON text produced by the Julia serializer below."""


def _finite_or_text(x: float) -> float | str:
    if math.isnan(x):
        return "NaN"
    if math.isinf(x):
        return "Inf" if x > 0 else "-Inf"
    return x


def _summary(arr: np.ndarray) -> dict[str, Any]:
    out: dict[str, Any] = {"shape": [int(s) for s in arr.shape],
                           "omitted": f"{arr.size} elements exceed the {MAX_ELEMENTS}-element limit"}
    if arr.dtype.kind in "iuf" and arr.size:
        flat = np.asarray(arr, dtype=np.float64).ravel()
        fin = flat[np.isfinite(flat)]
        if fin.size:
            out.update(min=float(fin.min()), max=float(fin.max()), mean=float(fin.mean()))
    return out


def to_jsonable(x: Any, depth: int = 0) -> Any:
    """Convert a Python ``parameters()`` result to JSON-compatible values under the bounds above.

    Arrays of one or two dimensions become nested lists (a matrix is a list of rows); arrays of more
    dimensions become ``{"shape", "order": "row-major", "values"}``. Non-finite floats become the
    strings ``"NaN"``, ``"Inf"`` and ``"-Inf"``. Unknown objects become their type name only.
    """
    if depth > MAX_DEPTH:
        return "[depth limit]"
    if x is None or isinstance(x, bool):
        return x
    if isinstance(x, (int, np.integer)) and not isinstance(x, np.bool_):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, (float, np.floating)):
        return _finite_or_text(float(x))
    if isinstance(x, (complex, np.complexfloating)):
        return {"re": _finite_or_text(float(x.real)), "im": _finite_or_text(float(x.imag))}
    if isinstance(x, str):
        return x if len(x) <= MAX_STRING else x[:MAX_STRING] + "...[truncated]"
    if isinstance(x, np.ndarray):
        if x.size > MAX_ELEMENTS:
            return _summary(x)
        if x.ndim == 0:
            return to_jsonable(x.item(), depth + 1)
        if x.ndim <= 2:
            return [to_jsonable(v, depth + 1) for v in x]
        return {"shape": [int(s) for s in x.shape], "order": "row-major",
                "values": [to_jsonable(v, depth + 1) for v in x.ravel()]}
    if isinstance(x, dict):
        keys = list(x)
        out = {str(k): to_jsonable(x[k], depth + 1) for k in keys[:MAX_KEYS]}
        if len(keys) > MAX_KEYS:
            out["[omitted]"] = f"{len(keys) - MAX_KEYS} further entries"
        return out
    fields = getattr(type(x), "_fields", None)
    if isinstance(x, tuple) and isinstance(fields, tuple):  # a namedtuple: keep its field names
        return {str(k): to_jsonable(v, depth + 1) for k, v in zip(fields, x)}
    if isinstance(x, (list, tuple)):
        if len(x) > MAX_ELEMENTS:
            try:
                return _summary(np.asarray(x))
            except Exception:  # noqa: BLE001
                return {"length": len(x), "omitted": f"exceeds the {MAX_ELEMENTS}-element limit"}
        return [to_jsonable(v, depth + 1) for v in x]
    return {"type": type(x).__name__}


#: Serialized size up to which an entry of an oversized record is kept whole in the first pass, so
#: every scalar and short vector survives however large the other entries are.
SMALL_ENTRY_BYTES = 512
#: Size a large entry is reduced to when it does not fit whole.
SUMMARY_BYTES = 1024
#: Leading values a summary of a large array keeps.
SUMMARY_HEAD = 8


def _size(x: Any) -> int:
    return len(json.dumps(x, allow_nan=False, separators=(",", ":")).encode("utf-8"))


def _array_summary(item: list) -> dict[str, Any]:
    """A large JSON array as its shape, finite min, max and mean, and its leading values."""
    out: dict[str, Any] = {"[summary]": "array shortened to fit the parameter record", "bytes": _size(item)}
    try:
        arr = np.asarray(item, dtype=np.float64)
    except (TypeError, ValueError):
        arr = None
    if arr is not None and arr.ndim >= 1 and arr.size:
        flat = arr.ravel()
        fin = flat[np.isfinite(flat)]
        out["shape"] = [int(n) for n in arr.shape]
        if fin.size:
            out.update(min=float(fin.min()), max=float(fin.max()), mean=float(fin.mean()))
        out["head"] = [_finite_or_text(float(v)) for v in flat[:SUMMARY_HEAD]]
    else:
        out["length"] = len(item)
    return out


def _shrink(item: Any, limit: int) -> Any:
    """`item` reduced toward `limit` serialized bytes: a mapping keeps its small entries (a value's
    unit and description) and shrinks its large ones; an array becomes its summary; a long string
    is cut. A value already within the limit is returned unchanged."""
    if _size(item) <= limit:
        return item
    if isinstance(item, dict):
        return {k: (v if _size(v) <= SMALL_ENTRY_BYTES else _shrink(v, max(256, limit // 2)))
                for k, v in item.items()}
    if isinstance(item, list):
        return _array_summary(item)
    if isinstance(item, str):
        return item[: max(64, limit - 32)] + "...[truncated]"
    return item


def bound(value: Any, max_bytes: int = MAX_BYTES) -> tuple[Any, int, bool]:
    """Return ``(value, bytes, truncated)`` with the serialized form at most ``max_bytes``.

    An oversized mapping keeps, in its own key order: every small entry (up to
    ``SMALL_ENTRY_BYTES`` serialized, for example a scalar with its unit), then each large entry
    whole while the budget allows, else shortened (arrays as shape, range, mean and leading values;
    see ``_shrink``). Entries that fit in no form are left out. The key ``"[bounded]"`` names the
    shortened and the omitted entries. Any other oversized value is replaced by a note. The byte
    count is of the full, unshortened serialization.
    """
    size = _size(value)
    if size <= max_bytes:
        return value, size, False
    if not isinstance(value, dict):
        return {"[omitted]": f"serialized result is {size} bytes; limit {max_bytes}"}, size, True
    budget = max_bytes - 4096   # room for the marker
    parts = {k: _size({k: v}) for k, v in value.items()}
    chosen: dict[str, Any] = {}
    shortened: list[str] = []
    omitted: list[str] = []
    used = 2
    for key, item in value.items():         # pass 1: every small entry
        if parts[key] <= SMALL_ENTRY_BYTES:
            if used + parts[key] <= budget:
                chosen[key] = item
                used += parts[key]
            else:
                omitted.append(key)
    for key, item in value.items():         # pass 2: large entries, whole or shortened
        if parts[key] <= SMALL_ENTRY_BYTES:
            continue
        if used + parts[key] <= budget:
            chosen[key] = item
            used += parts[key]
            continue
        small = _shrink(item, SUMMARY_BYTES)
        cost = _size({key: small})
        if used + cost <= budget:
            chosen[key] = small
            used += cost
            shortened.append(key)
        else:
            omitted.append(key)
    kept = {k: chosen[k] for k in value if k in chosen}
    kept["[bounded]"] = {"shortened": shortened[:100], "omitted": omitted[:100],
                         "shortenedCount": len(shortened), "omittedCount": len(omitted),
                         "reason": f"serialized result is {size} bytes; limit {max_bytes}"}
    return kept, size, True


#: Julia serializer, in its own module so its names cannot collide with the candidate's. It never
#: calls `show`/`repr` on candidate types; unknown values are written as their type name.
JULIA_SERIALIZER = r"""
module __AutosimParameters
const MAXDEPTH = 6
const MAXKEYS = 512
const MAXELEMENTS = 4096
const MAXSTRING = 2000

function jstring(io::IO, s::AbstractString)
    print(io, '"')
    n = 0
    for c in s
        n += 1
        if n > MAXSTRING
            print(io, "...[truncated]")
            break
        end
        if !isvalid(c)
            print(io, "\\ufffd")
        elseif c == '"'
            print(io, "\\\"")
        elseif c == '\\'
            print(io, "\\\\")
        elseif c == '\n'
            print(io, "\\n")
        elseif c == '\r'
            print(io, "\\r")
        elseif c == '\t'
            print(io, "\\t")
        elseif UInt32(c) < 0x20
            print(io, "\\u", string(UInt32(c), base = 16, pad = 4))
        else
            print(io, c)
        end
    end
    print(io, '"')
end

function jnumber(io::IO, x::Real)
    if x isa Bool
        print(io, x ? "true" : "false")
    elseif x isa Integer
        if typemin(Int64) <= x <= typemax(Int64)
            print(io, Int64(x))
        else
            jstring(io, string(x))
        end
    else
        f = Float64(x)
        if isnan(f)
            print(io, "\"NaN\"")
        elseif isinf(f)
            print(io, f > 0 ? "\"Inf\"" : "\"-Inf\"")
        else
            print(io, repr(f))
        end
    end
end

function jsummary(io::IO, A::AbstractArray)
    print(io, "{\"shape\":[", join(string.(size(A)), ","), "],\"omitted\":")
    jstring(io, string(length(A), " elements exceed the ", MAXELEMENTS, "-element limit"))
    if eltype(A) <: Real && !(eltype(A) <: Bool) && length(A) > 0
        vals = Float64[Float64(v) for v in A if isfinite(v)]
        if !isempty(vals)
            print(io, ",\"min\":"); jnumber(io, minimum(vals))
            print(io, ",\"max\":"); jnumber(io, maximum(vals))
            print(io, ",\"mean\":"); jnumber(io, sum(vals) / length(vals))
        end
    end
    print(io, "}")
end

function jseq(io::IO, xs, depth::Int)
    print(io, "[")
    first = true
    for x in xs
        first || print(io, ",")
        first = false
        jvalue(io, x, depth + 1)
    end
    print(io, "]")
end

function jvalue(io::IO, x, depth::Int)
    if depth > MAXDEPTH
        jstring(io, "[depth limit]")
    elseif x === nothing || x === missing
        print(io, "null")
    elseif x isa Real
        jnumber(io, x)
    elseif x isa Complex
        print(io, "{\"re\":"); jnumber(io, real(x)); print(io, ",\"im\":"); jnumber(io, imag(x)); print(io, "}")
    elseif x isa AbstractString || x isa Symbol || x isa AbstractChar
        jstring(io, string(x))
    elseif x isa AbstractArray
        if length(x) > MAXELEMENTS
            jsummary(io, x)
        elseif ndims(x) <= 1
            jseq(io, x, depth)
        elseif ndims(x) == 2
            jseq(io, (view(x, i, :) for i in axes(x, 1)), depth)
        else
            print(io, "{\"shape\":[", join(string.(size(x)), ","), "],\"order\":\"column-major\",\"values\":")
            jseq(io, vec(x), depth)
            print(io, "}")
        end
    elseif x isa NamedTuple
        print(io, "{")
        first = true
        for (k, v) in pairs(x)
            first || print(io, ",")
            first = false
            jstring(io, string(k)); print(io, ":"); jvalue(io, v, depth + 1)
        end
        print(io, "}")
    elseif x isa AbstractDict
        ks = sort!(collect(keys(x)), by = string)
        print(io, "{")
        for (i, k) in enumerate(ks)
            i > MAXKEYS && break
            i > 1 && print(io, ",")
            jstring(io, string(k)); print(io, ":"); jvalue(io, x[k], depth + 1)
        end
        if length(ks) > MAXKEYS
            print(io, ",\"[omitted]\":"); jstring(io, string(length(ks) - MAXKEYS, " further entries"))
        end
        print(io, "}")
    elseif x isa Tuple
        jseq(io, x, depth)
    elseif x isa Pair
        jseq(io, (x.first, x.second), depth)
    else
        print(io, "{\"type\":"); jstring(io, string(typeof(x))); print(io, "}")
    end
end

function call_to_json(f)
    value = Base.invokelatest(f)
    io = IOBuffer()
    jvalue(io, value, 0)
    return String(take!(io))
end
end
"""

_JULIA_READY = False


def julia_caller(jl: Any, jl_parameters: Any):
    """Return a Python callable that runs the Julia ``parameters()`` and returns its JSON text."""
    global _JULIA_READY
    if not _JULIA_READY:
        jl.seval(JULIA_SERIALIZER)
        _JULIA_READY = True
    to_json = jl.seval("__AutosimParameters.call_to_json")

    def parameters():
        return PreSerialized(str(to_json(jl_parameters)))

    return parameters


def capture(parameters: Any, state_matches_fit: bool | None, after_fit: bool) -> dict[str, Any]:
    """Call ``parameters()`` once and return the status fields the child writes.

    Keys: ``parameters_defined``, ``parameters_called``, ``parameters_after_fit``,
    ``parameters_state_matches_fit``, ``parameters`` (bounded JSON value or None),
    ``parameters_bytes``, ``parameters_truncated``, ``parameters_error``.
    """
    out: dict[str, Any] = {
        "parameters_defined": callable(parameters), "parameters_called": False,
        "parameters_after_fit": bool(after_fit), "parameters_state_matches_fit": state_matches_fit,
        "parameters": None, "parameters_bytes": 0, "parameters_truncated": False,
        "parameters_error": None,
    }
    if not callable(parameters):
        return out
    try:
        raw = parameters()
        out["parameters_called"] = True
        value = json.loads(raw) if isinstance(raw, PreSerialized) else to_jsonable(raw)
        value, size, truncated = bound(value)
        out.update(parameters=value, parameters_bytes=size, parameters_truncated=truncated)
    except Exception as e:  # noqa: BLE001 - reporting only; never fails the evaluation
        out["parameters_error"] = f"{type(e).__name__}: {str(e)[:600]}"
    return out


def from_status(st: dict[str, Any]) -> dict[str, Any]:
    """Parent side: re-validate the child's (untrusted) parameter fields for the eval response."""
    value = st.get("parameters")
    truncated = bool(st.get("parameters_truncated", False))
    size = int(st.get("parameters_bytes") or 0)
    error = st.get("parameters_error")
    if value is not None:
        try:
            value, checked, cut = bound(value)
            truncated = truncated or cut
            size = max(size, checked)
        except Exception as e:  # noqa: BLE001
            value, error = None, f"parameter record rejected: {type(e).__name__}"
    matches = st.get("parameters_state_matches_fit")
    return {
        "fitParameters": value,
        "fitParametersStatus": {
            "defined": bool(st.get("parameters_defined", False)),
            "called": bool(st.get("parameters_called", False)),
            "afterFit": bool(st.get("parameters_after_fit", False)),
            "stateMatchesFit": None if matches is None else bool(matches),
            "bytes": size, "truncated": truncated,
            "error": None if error is None else str(error)[:800],
        },
    }


def fit_identity(train: list[dict[str, Any]] | None, *, seed: int, seed_source: str,
                 fit_horizon: int, scalar_names: list[str], dtype: Any) -> dict[str, Any] | None:
    """The identity of the training windows a ``fit`` call receives, computed parent-side.

    ``trainSha256`` hashes, per window in order, the input and target arrays at the transport dtype
    the child receives, then the float64 scalars and ``dt``. Equal hashes mean the same supervision.
    """
    if not train:
        return None
    digest = hashlib.sha256()
    windows: list[list[float]] = []
    for s in train:
        for key in ("data_in", "data_out"):
            arr = np.ascontiguousarray(np.asarray(s[key], dtype=dtype))
            digest.update(f"{key}:{arr.shape}:".encode())
            digest.update(arr.tobytes())
        sc = np.asarray(s["scalars"], dtype=np.float64).ravel()
        digest.update(sc.tobytes())
        digest.update(np.float64(float(s["dt"])).tobytes())
        if len(windows) < MAX_IDENTITY_WINDOWS:
            windows.append([float(v) for v in sc])
    out_steps = int(np.asarray(train[0]["data_out"]).shape[0])
    return {
        "seed": int(seed), "seedSource": seed_source, "nWindows": len(train),
        "fitHorizon": int(fit_horizon) if fit_horizon else out_steps,
        "scalarNames": list(scalar_names), "windowScalars": windows,
        "windowScalarsTruncated": len(train) > MAX_IDENTITY_WINDOWS,
        "trainSha256": digest.hexdigest(),
    }
