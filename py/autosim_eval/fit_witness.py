"""Did the `fit(train)` hook actually change anything the rollout can see?

WHY THIS EXISTS. The record carries the fit LIFECYCLE (`fitDefined`, `fitStaged`, `fitExecuted`,
`fitContractViolation`), and every one of those answers *did the hook run*. None answers *did it do
anything*, so `fitExecuted: true` reads, to a human and to every downstream tool, as "this candidate
was fitted". A candidate's `fit` can compute a diagnostic and return a string without being able to
move `rollout`. That is CONTRACT-CONFORMANT — the framework's own fit contract
says the hook is optional and that its inertness carries no information, and a candidate whose
`rollout` already encodes the dynamics has nothing left to calibrate — but it is INVISIBLE without this witness, and a
downstream tool that re-executes a candidate has to know the difference: without it, it can render a
differently-calibrated program under a run's label.

THE AXIOM THAT MAKES A STATIC-STATE WITNESS SOUND. If `fit` returns non-`None` the value is
stringified into `findings` **and nothing else** — the harness never threads it into `rollout`
(`simulation_runner.py`). Both functions run in the same child process. **Module-level mutable state
is therefore the only channel by which `fit` can change what `rollout` computes.** So: hash that
state before and after the call, and an unchanged hash is a proof of inertness, not a heuristic.

THE ASYMMETRY THAT SHAPES EVERY DECISION HERE. A false "mutated" costs nothing — it says only "this
fit cannot be ruled out", which is the status quo. A false "not mutated" would license re-executing a
candidate unfitted and reporting the result under the run's label: a finite, plausible, wrong number.
So every path that cannot digest a value returns **unknown** rather than guessing, and `verdict()`
answers `None` unless BOTH snapshots were complete. The digest is over values, never over
identities, and it NEVER calls candidate code: Python uses `vars()`/`__dict__` and Julia uses
`getfield`, neither of which dispatches to a user-defined accessor.

LOG-ONLY. Nothing here can change an admission, a gate or a score.
"""

from __future__ import annotations

import hashlib
import types
from typing import Any, Mapping

#: Recursion depth before a value is declared un-digestible. Deep enough for the containers
#: candidates actually hold (a dict of arrays of tuples), shallow enough to be cheap.
MAX_DEPTH = 6
#: Elements of a container digested individually before it is declared un-digestible. A candidate
#: holding a 10k-element list of objects gets `unknown`, which is the safe answer.
MAX_ITEMS = 256
#: Bytes of one array hashed. Larger => `unknown`; sampling would be cheaper and UNSOUND, which is
#: the one thing this module may not be.
MAX_ARRAY_BYTES = 1 << 26  # 64 MiB

#: Names that are the harness's own, never candidate state.
_SKIP_NAMES = frozenset({"__builtins__", "__name__", "__doc__", "__package__", "__loader__",
                         "__spec__", "__file__", "__cached__"})

_SCALARS = (bool, int, float, complex, str, bytes, bytearray, type(None))


class _Incomplete(Exception):
    """Raised internally when a value cannot be digested by VALUE. Never escapes this module."""


def _feed(h: "hashlib._Hash", obj: Any, depth: int, seen: set[int]) -> None:
    """Feed a value-stable digest of `obj` into `h`, or raise `_Incomplete`."""
    if depth > MAX_DEPTH:
        raise _Incomplete
    if isinstance(obj, _SCALARS):
        h.update(f"s:{type(obj).__name__}:{obj!r}".encode("utf-8", "replace"))
        return
    if isinstance(obj, types.ModuleType):
        # An imported module is not this candidate's state. A fit that reaches into another module's
        # globals is outside this witness — documented in the module docstring, not silently assumed
        # away — but it is also not a shape any observed candidate uses.
        h.update(b"module:" + getattr(obj, "__name__", "?").encode("utf-8", "replace"))
        return
    if id(obj) in seen:                      # a cycle contributes its identity once and stops
        h.update(b"cycle")
        return

    nbytes = getattr(obj, "nbytes", None)    # numpy arrays and anything else buffer-shaped
    tobytes = getattr(obj, "tobytes", None)
    if isinstance(nbytes, int) and callable(tobytes):
        if nbytes > MAX_ARRAY_BYTES:
            raise _Incomplete
        h.update(f"arr:{getattr(obj, 'dtype', '?')}:{getattr(obj, 'shape', '?')}:".encode())
        h.update(tobytes())
        return

    seen = seen | {id(obj)}
    if isinstance(obj, (list, tuple)):
        if len(obj) > MAX_ITEMS:
            raise _Incomplete
        h.update(f"seq:{len(obj)}:".encode())
        for item in obj:
            _feed(h, item, depth + 1, seen)
        return
    if isinstance(obj, (set, frozenset)):
        if len(obj) > MAX_ITEMS:
            raise _Incomplete
        # Order-independent: a set's iteration order is not part of its value.
        parts = sorted(_digest_of(item, depth + 1, seen) for item in obj)
        h.update(("set:" + ",".join(parts)).encode())
        return
    if isinstance(obj, dict):
        if len(obj) > MAX_ITEMS:
            raise _Incomplete
        parts = sorted(_digest_of(k, depth + 1, seen) + "=" + _digest_of(v, depth + 1, seen)
                       for k, v in obj.items())
        h.update(("map:" + ",".join(parts)).encode())
        return
    if isinstance(obj, types.FunctionType):
        # A plain function is inert, but its DEFAULTS, attributes and closure cells are live state a
        # fit can write (`rollout.__defaults__`, a cached coefficient stashed on the function).
        h.update(b"fn:")
        _feed(h, obj.__defaults__, depth + 1, seen)
        _feed(h, obj.__kwdefaults__, depth + 1, seen)
        _feed(h, dict(getattr(obj, "__dict__", {}) or {}), depth + 1, seen)
        for cell in (obj.__closure__ or ()):
            try:
                _feed(h, cell.cell_contents, depth + 1, seen)
            except ValueError:               # an empty cell holds nothing to change
                h.update(b"empty-cell")
        return
    if isinstance(obj, type):
        # CLASS-level attributes are a real channel: `class _C: coeff = 1.0` written in fit, read in
        # rollout. Dunders are the class machinery, not the candidate's state.
        h.update(f"cls:{obj.__name__}:".encode())
        items = {k: v for k, v in vars(obj).items() if not k.startswith("__")}
        _feed(h, items, depth + 1, seen)
        return
    inst = getattr(obj, "__dict__", None)    # a plain instance: digest its attributes by value
    if isinstance(inst, dict):
        h.update(f"obj:{type(obj).__name__}:".encode())
        _feed(h, dict(inst), depth + 1, seen)
        return
    raise _Incomplete                        # anything else is UNKNOWN, never assumed inert


def _digest_of(obj: Any, depth: int, seen: set[int]) -> str:
    h = hashlib.sha256()
    _feed(h, obj, depth, seen)
    return h.hexdigest()[:16]


def snapshot_python(ns: Mapping[str, Any]) -> tuple[str, bool]:
    """Digest a Python candidate's module-level bindings. Returns `(digest, complete)`."""
    parts: list[str] = []
    complete = True
    for name in sorted(ns):
        if name in _SKIP_NAMES:
            continue
        try:
            parts.append(f"{name}={_digest_of(ns[name], 0, set())}")
        except _Incomplete:
            complete = False
        except Exception:  # noqa: BLE001 - a witness must never fail the eval it witnesses
            complete = False
    return hashlib.sha256(";".join(parts).encode()).hexdigest()[:16], complete


#: Reflection over Julia's `Main`, kept in its own module so its own names cannot appear in the
#: snapshot it takes. `getfield` is used throughout — never `getproperty` — so no user-defined
#: accessor is dispatched, and `hash` is used only where Julia hashes by VALUE. Arrays are hashed
#: through SHA over their bytes on purpose: `Base.hash(::AbstractArray)` samples a subset of elements
#: for long arrays, which would silently miss a single mutated coefficient.
_JULIA_WITNESS = r"""
module __AutosimFitWitness
import SHA
const MAXDEPTH = 6
const MAXITEMS = 256
const MAXBYTES = 1 << 26

function digest(v, depth::Int)
    depth > MAXDEPTH && return nothing
    v isa Module && return "module"
    v isa Type && return string(v)
    (v isa Symbol || v isa AbstractString) && return string(hash(v))
    isbits(v) && return string(hash(v))
    if v isa Base.RefValue
        inner = digest(v[], depth + 1)
        return inner === nothing ? nothing : string("ref(", inner, ")")
    end
    if v isa AbstractArray
        if isbitstype(eltype(v))
            sizeof(v) > MAXBYTES && return nothing
            flat = collect(vec(v))
            raw = collect(reinterpret(UInt8, flat))
            return string("arr", size(v), SHA.bytes2hex(SHA.sha256(raw)))
        end
        length(v) > MAXITEMS && return nothing
        parts = String[]
        for x in v
            d = digest(x, depth + 1)
            d === nothing && return nothing
            push!(parts, d)
        end
        return string("arr(", join(parts, ","), ")")
    end
    if v isa AbstractDict
        length(v) > MAXITEMS && return nothing
        parts = String[]
        for (k, val) in v
            dk = digest(k, depth + 1); dk === nothing && return nothing
            dv = digest(val, depth + 1); dv === nothing && return nothing
            push!(parts, string(dk, "=>", dv))
        end
        sort!(parts)
        return string("dict(", join(parts, ","), ")")
    end
    if v isa AbstractSet
        length(v) > MAXITEMS && return nothing
        parts = String[]
        for x in v
            d = digest(x, depth + 1); d === nothing && return nothing
            push!(parts, d)
        end
        sort!(parts)
        return string("set(", join(parts, ","), ")")
    end
    if nfields(v) > 0
        parts = String[]
        for i in 1:nfields(v)
            isdefined(v, i) || (push!(parts, "#undef"); continue)
            d = digest(getfield(v, i), depth + 1)
            d === nothing && return nothing
            push!(parts, d)
        end
        return string("struct(", join(parts, ","), ")")
    end
    v isa Function && return "fn"
    return nothing
end

function snapshot()
    parts = String[]
    complete = true
    for n in names(Main, all=true)
        s = string(n)
        startswith(s, "#") && continue
        isdefined(Main, n) || continue
        v = getfield(Main, n)
        v isa Module && continue
        (v isa Function && nfields(v) == 0) && continue
        d = digest(v, 0)
        if d === nothing
            complete = false
        else
            push!(parts, string(s, "=", d))
        end
    end
    sort!(parts)
    return string(complete ? "1" : "0", "|", join(parts, ";"))
end
end
"""

_JULIA_READY = False


def snapshot_julia() -> tuple[str, bool]:
    """Digest a Julia candidate's `Main` bindings. Returns `(digest, complete)`."""
    global _JULIA_READY
    from juliacall import Main as jl  # noqa: PLC0415 - julia-only; embeds Julia in-process

    if not _JULIA_READY:
        jl.seval(_JULIA_WITNESS)
        _JULIA_READY = True
    raw = str(jl.seval("__AutosimFitWitness.snapshot()"))
    flag, _, body = raw.partition("|")
    return hashlib.sha256(body.encode()).hexdigest()[:16], flag == "1"


def snapshot(lang: str, ns: Mapping[str, Any]) -> tuple[str | None, bool]:
    """Take a state snapshot for `lang`. Never raises: a failure is `(None, False)` = unknown."""
    try:
        if lang == "julia":
            return snapshot_julia()
        return snapshot_python(ns)
    except Exception:  # noqa: BLE001 - the witness must never be what fails an eval
        return None, False


def verdict(before: tuple[str | None, bool], after: tuple[str | None, bool]) -> bool | None:
    """`True` = fit changed module state; `False` = it provably did not; `None` = not established.

    `False` is the load-bearing answer and the only one that licenses re-executing a candidate
    without its fit, so it is returned ONLY when both snapshots digested every binding by value.
    """
    (d0, c0), (d1, c1) = before, after
    if not (c0 and c1) or d0 is None or d1 is None:
        return None
    return d0 != d1
