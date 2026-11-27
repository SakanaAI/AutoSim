"""Untrusted simulation runner — the sandboxed child (TODO P0#1).

Invoked as ``python -m autosim_eval simulation-run <scratch>`` by ``runner.py``,
normally inside a bubblewrap mount namespace (see ``sandbox.py``). It is given, in
the scratch dir, ONLY:

  * ``request.npz``  — input windows + scalars + dt + horizon + expected per-step
                       shape, for each split. NO ground-truth targets.
  * ``run_code.py``  — the simulation's ``rollout`` source (+ optional ``fit``).
    OR ``capability_bundle.json`` — a verified, content-addressed bundle whose
       source is materialized beneath this scratch directory.

The agent OWNS the time loop: it defines ``rollout(initial_window, scalars, dt,
n_steps) -> trajectory`` and may call any solver (pyClaw, dedalus, a spectral
propagator, a neural surrogate, …). This child runs that rollout once per sample,
validates the returned trajectory shape + finiteness, and writes ``response.npz``
(predictions + per-sample shape/finite flags) and ``status.json``. The trusted
parent scores the predictions against the targets it kept. The simulation never
sees the targets, never sees a dataset path, and (under bwrap) cannot reach the
dataset files at all.

Because the agent owns the loop, the framework no longer bounds work per step, so
this child sets LARGE CPU + wall caps that exist only to stop runaways (infinite
loops); a legitimate slow solver should never hit them. When a cap fires, the
child writes a ``killed`` status NAMING the cap and its value, so a too-tight cap
is greppable in the experiment logs rather than a silent timeout.
"""

from __future__ import annotations

import json
import os
import signal
import sys

import numpy as np

# Safe at module scope (numpy-only, no filesystem or sandbox interaction), unlike the
# `sandbox`/`rollout_adapter` imports which are deferred into the functions that need them.
from .decode import DECODE_DTYPE
# Safe at module scope for the same reason: hashlib + types only, and its Julia half is imported
# inside the call. Never imports the candidate's own modules.
from . import fit_witness
# Same rule: json/hashlib/numpy only at module scope; the Julia serializer is loaded on first use.
from . import fit_parameters
# Same rule: copy/numpy only at module scope; its Julia half is loaded on first use.

# LARGE runaway-catchers (not performance bounds). Env-overridable so a value seen
# to bite legitimate runs in the logs can be raised without code changes.
CPU_CAP_S = int(os.environ.get("AUTOSIM_EVAL_CPU_SECONDS", "3600"))
WALL_CAP_S = int(os.environ.get("AUTOSIM_EVAL_WALL_SECONDS", "3600"))

# `fit()`'s return value is the ONLY audit trail for a fitted constant: a rubric's fit-verification
# step reads it, because the file's defaults can differ from the fitted values. A short hard clip
# makes that evidence CONTENT-DEPENDENT (a candidate that leads with prose loses its parameters, with
# no sign in the string), and absence then reads like "the default was used". The cap is a
# runaway-catcher, not an edit.
# Sized so no honest `fit()` ever meets it; when it does, MIDDLE-elide (fitted constants cluster at the
# head AND the tail) and say so IN the string, so even a consumer that reads nothing but `findings`
# cannot mistake dropped for absent.
FINDINGS_MAX = 65536

_SCRATCH = "."
# The completed status of a scored evaluation, set once every rollout is written and before the
# optional `parameters()` call. A cap that fires during that call keeps this status (the scores stand)
# and records the cap as the parameter error.
_FINAL_STATUS: dict | None = None
CAPABILITY_BUNDLE_FILE = "capability_bundle.json"
USED_CAPABILITIES_FILE = "used_capabilities.json"


def _clip_findings(raw: str) -> tuple[str, bool]:
    """(findings, truncated). Under the cap: byte-identical passthrough."""
    if len(raw) <= FINDINGS_MAX:
        return raw, False
    marker = f"\n…[FINDINGS TRUNCATED: {len(raw)} chars; middle elided, head+tail kept]…\n"
    keep = max(1, (FINDINGS_MAX - len(marker)) // 2)
    return raw[:keep] + marker + raw[-keep:], True


def _write_status(scratch: str, **kw) -> None:
    with open(os.path.join(scratch, "status.json"), "w") as f:
        json.dump(kw, f)


def _killed(signum, _frame):  # noqa: ANN001 - signal handler
    which = "CPU time" if signum == signal.SIGXCPU else "wall-clock"
    cap = CPU_CAP_S if signum == signal.SIGXCPU else WALL_CAP_S
    if _FINAL_STATUS is not None:
        _write_status(_SCRATCH, **{**_FINAL_STATUS, "parameters_called": False,
                                   "parameters_error": f"parameters() stopped: {which} cap {cap}s exceeded"})
        os._exit(0)
    _write_status(_SCRATCH, status="killed",
                  message=f"killed: {which} cap {cap}s exceeded "
                          f"(raise AUTOSIM_EVAL_{'CPU' if signum == signal.SIGXCPU else 'WALL'}_SECONDS)")
    os._exit(0)


def _install_caps() -> None:
    """LARGE CPU + wall caps that name themselves when they fire (see _killed)."""
    try:
        import resource  # noqa: PLC0415

        # Soft RLIMIT_CPU -> catchable SIGXCPU; the +5 hard limit is the backstop.
        # No RLIMIT_AS: it breaks CUDA (huge reserved address space); memory is left
        # to the OS / cgroup, which a job scheduler typically sets per job.
        resource.setrlimit(resource.RLIMIT_CPU, (CPU_CAP_S, CPU_CAP_S + 5))
    except Exception:  # noqa: BLE001
        pass
    signal.signal(signal.SIGXCPU, _killed)
    signal.signal(signal.SIGALRM, _killed)
    signal.alarm(WALL_CAP_S)


def _load_request(scratch: str):
    """Return {split_name: inputs_list} for every split named in splits.json."""
    z = np.load(os.path.join(scratch, "request.npz"), allow_pickle=False)
    with open(os.path.join(scratch, "splits.json")) as f:
        names = json.load(f)["splits"]

    def inputs(prefix: str):
        # Read each member ONCE. `NpzFile[key]` reads and returns a new full array on every access,
        # and `[i]` is a view that keeps that whole array alive, so indexing `z[key][i]` per sample
        # held n copies of the split (n^2 memory: 978 nightly windows took 8.4 GB, 3,022 took more
        # than 24 GB). One array per member, every sample a view into it.
        a_in, a_sc, a_dt = z[f"{prefix}_in"], z[f"{prefix}_sc"], z[f"{prefix}_dt"]
        a_r, a_es = z[f"{prefix}_R"], z[f"{prefix}_es"]
        a_static = z[f"{prefix}_static"] if f"{prefix}_static" in z.files else None
        return [
            {
                "data_in": a_in[i],
                "scalars": a_sc[i],
                "dt": float(a_dt[i]),
                "horizon": int(a_r[i]),
                "expected_step": tuple(int(x) for x in a_es[i]),
                **({"static_fields": a_static[i]} if a_static is not None else {}),
            }
            for i in range(int(a_in.shape[0]))
        ]

    return {name: inputs(name) for name in names}


def _train_with_targets(scratch: str):
    """Full TRAIN samples WITH targets for the simulation's optional fit()."""
    z = np.load(os.path.join(scratch, "train_fit.npz"), allow_pickle=False)
    n = int(z["n"])
    return [
        {"data_in": z[f"in_{i}"], "data_out": z[f"out_{i}"],
         "scalars": z[f"sc_{i}"], "dt": float(z[f"dt_{i}"]),
         **({"static_fields": z[f"static_{i}"]} if f"static_{i}" in z.files else {})}
        for i in range(n)
    ]


def _exec(source: str, name: str) -> dict:
    ns: dict = {"__name__": name}
    exec(compile(source, f"<{name}>", "exec"), ns)  # noqa: S102 - the boundary
    return ns


# True when `parameters` is a function the candidate defined in Main, not one a package exported.
_JULIA_OWN_PARAMETERS = "parameters isa Function && parentmodule(parameters) === Main"


def _load_julia(scratch: str) -> dict:
    """Load the agent's Julia ``run_code.jl`` via juliacall (an embedded Julia in THIS
    CPython process) and return a ``{"rollout": callable, "fit": callable|None}`` namespace whose
    callables marshal numpy<->julia — so the rest of ``main`` (`_drive`, the fit hook, the response
    writer) stays language-agnostic. The import is INSIDE this function (never at module scope), so a
    Python eval never imports juliacall and the mac test suite is unaffected.

    juliacall reads ``JULIA_DEPOT_PATH`` from the environment (the parent/bwrap sets it to the
    precompiled depot) and activates its juliapkg project. This child runs
    ONLY under bwrap (the refuse-gate enforces it), so the embedded Julia runtime is process-isolated.
    Any juliacall/Julia error propagates to ``main`` and becomes a compile/runtime gate failure."""
    from juliacall import Main as jl  # noqa: PLC0415 - julia-only; embeds Julia in-process

    jl.include(os.path.join(scratch, "run_code.jl"))  # defines rollout / (optional) fit in Main
    jl_rollout = getattr(jl, "rollout", None)
    if jl_rollout is None:
        return {}

    def rollout(window, scalars, dt, n_steps, static_fields=None):
        # Julia decides applicability from concrete marshalled argument types before invocation,
        # then falls back once to the legacy four-argument contract. Candidate exceptions are never
        # caught/retried.
        if static_fields is not None and bool(jl.applicable(
            jl_rollout, window, scalars, float(dt), int(n_steps), static_fields,
        )):
            rollout._autosim_static_delivery = "passed"
            traj = jl_rollout(window, scalars, float(dt), int(n_steps), static_fields)
        else:
            if static_fields is not None:
                rollout._autosim_static_delivery = "legacy_omitted"
            traj = jl_rollout(window, scalars, float(dt), int(n_steps))
        return np.ascontiguousarray(np.asarray(traj, dtype=np.float64))

    ns: dict = {"rollout": rollout}
    jl_fit = getattr(jl, "fit", None)
    if jl_fit is not None:
        ns["fit"] = lambda train: jl.fit(train)  # train = list[dict] of numpy arrays; juliacall marshals
    jl_parameters = getattr(jl, "parameters", None)
    # A package loaded with `using` can export a function of this name into Main (BlackBoxOptim
    # exports `parameters`); only a function the candidate defined in Main is its hook.
    if jl_parameters is not None and bool(jl.seval(_JULIA_OWN_PARAMETERS)):
        # Serialized to JSON inside Julia (fit_parameters.JULIA_SERIALIZER); called only after scoring.
        ns["parameters"] = fit_parameters.julia_caller(jl, jl_parameters)
    return ns


def _install_used_capabilities(scratch: str, lang: str) -> list[str]:
    """Materialize the candidate's IMPORTED capabilities and put their roots on the import path.

    The importable (`uses`) mode: the candidate keeps its own ``rollout`` and merely imports shared
    utility code, so nothing here loads an entry point or calls ``configure()``. Every bundle is
    re-verified inside this untrusted child exactly as the whole-bundle path does. Runs BEFORE the
    candidate is loaded, so ``run_code.py``'s own top-level imports resolve.

    Python: the roots are prepended to ``sys.path``. Julia: they are prepended to ``LOAD_PATH`` (and
    exported via ``JULIA_LOAD_PATH`` with a trailing empty entry, which Julia expands to the default
    load path, so a used capability laid out as a package is reachable by ``using``).
    """
    path = os.path.join(scratch, USED_CAPABILITIES_FILE)
    if not os.path.exists(path):
        return []
    from .capability_bundle import (  # noqa: PLC0415 - capability candidates only
        CapabilityBundleError,
        materialize_used_capabilities,
    )

    try:
        with open(path) as stream:
            raw = json.load(stream)
    except (OSError, json.JSONDecodeError) as exc:
        raise CapabilityBundleError(f"used capabilities invalid: {exc}") from exc
    roots = [
        os.fspath(root) for root in materialize_used_capabilities(
            raw, os.path.join(scratch, "materialized_uses"), language=lang,
        )
    ]
    if not roots:
        return []
    if lang == "julia":
        os.environ["JULIA_LOAD_PATH"] = os.pathsep.join([*roots, ""])
        from juliacall import Main as jl  # noqa: PLC0415 - julia candidates only

        for root in reversed(roots):
            jl.seval(f'root = raw"{root}"; root in LOAD_PATH || pushfirst!(LOAD_PATH, root)')
    else:
        sys.path[:0] = roots
    return roots


def _load_capability(scratch: str, lang: str) -> tuple[dict, dict[str, str]]:
    """Load a packed capability through the language-specific untrusted loader."""
    from .capability_bundle import (  # noqa: PLC0415 - capability candidates only
        CapabilityBundleError,
        load_python_capability,
        materialize_capability_bundle,
        verify_capability_bundle,
    )

    path = os.path.join(scratch, CAPABILITY_BUNDLE_FILE)
    try:
        with open(path) as stream:
            bundle = verify_capability_bundle(json.load(stream))
    except (OSError, json.JSONDecodeError, CapabilityBundleError) as exc:
        raise CapabilityBundleError(f"capability bundle invalid: {exc}") from exc
    runtime_lang = str(bundle["manifest"]["runtime"]["language"]).lower()
    if runtime_lang != lang:
        raise CapabilityBundleError(
            f"capability runtime language {runtime_lang!r} != request language {lang!r}"
        )
    destination = os.path.join(scratch, "materialized_capability")
    if lang == "python":
        loaded = load_python_capability(bundle, destination)
    elif lang == "julia":
        root = materialize_capability_bundle(bundle, destination)
        from juliacall import Main as jl  # noqa: PLC0415 - julia capability only

        jl.include(os.path.join(
            os.fspath(root), bundle["manifest"]["runtime"]["entrypoint"],
        ))
        configure_name = bundle["manifest"]["runtime"].get("configure")
        if configure_name is not None:
            configure = getattr(jl, configure_name, None)
            if not callable(configure):
                raise CapabilityBundleError(
                    f"capability defines no callable {configure_name}()"
                )
            configure(bundle["instance"])
        rollout_name = bundle["manifest"]["runtime"].get("rollout", "rollout")
        jl_rollout = getattr(jl, rollout_name, None)
        if not callable(jl_rollout):
            raise CapabilityBundleError(f"capability defines no callable {rollout_name}()")

        def rollout(window, scalars, dt, n_steps, static_fields=None):
            if static_fields is not None and bool(jl.applicable(
                jl_rollout, window, scalars, float(dt), int(n_steps), static_fields,
            )):
                rollout._autosim_static_delivery = "passed"
                trajectory = jl_rollout(window, scalars, float(dt), int(n_steps), static_fields)
            else:
                if static_fields is not None:
                    rollout._autosim_static_delivery = "legacy_omitted"
                trajectory = jl_rollout(window, scalars, float(dt), int(n_steps))
            return np.ascontiguousarray(np.asarray(trajectory, dtype=np.float64))

        loaded = {"rollout": rollout}
        fit_name = bundle["manifest"]["runtime"].get("fit")
        if fit_name is not None:
            jl_fit = getattr(jl, fit_name, None)
            if not callable(jl_fit):
                raise CapabilityBundleError(f"capability defines no callable {fit_name}()")
            loaded["fit"] = lambda train: jl_fit(train)
    else:
        raise CapabilityBundleError(f"unsupported capability runtime language {lang!r}")
    return loaded, {
        "capability_hash": str(bundle["capabilityHash"]),
        "instance_hash": str(bundle["instanceHash"]),
    }


def _drive(rollout, inputs):
    """Call the agent's rollout once per sample; validate shape + finiteness.

    ``rollout(initial_window, scalars, dt, n_steps)`` must return an array shaped
    ``[n_steps, *expected_step]``. We reshape to the ``[k, 1, *expected_step]``
    the parent's scorer expects, keeping the finite leading prefix (so a blow-up
    still contributes its stable steps + is flagged), mirroring the old per-step
    driver. A rollout exception propagates (gate: ``ran`` only).
    """
    from .rollout_adapter import call_rollout

    out = []
    deliveries = []
    for s in inputs:
        window = np.asarray(s["data_in"], dtype=np.float64).copy()
        scalars = np.asarray(s["scalars"], dtype=np.float64)
        dt = float(s["dt"])
        R = int(s["horizon"])
        step = tuple(int(x) for x in s["expected_step"])
        expected_full = (R,) + step
        traj, delivery = call_rollout(
            rollout, window, scalars, dt, R, s.get("static_fields"),
        )
        deliveries.append(delivery)
        if not isinstance(traj, np.ndarray) or traj.shape != expected_full:
            out.append({"shape_ok": False, "finite": False,
                        "preds": np.empty((0, 1) + step, dtype=DECODE_DTYPE)})
            continue
        # Narrow to the transport dtype BEFORE the finiteness scan, not after. The candidate rolled
        # in float64 (the working window above is float64 and stays so); this is the single point
        # where the trajectory takes the width it is shipped and scored at. Doing it here keeps the
        # `finite` flag and `k` describing exactly the array the parent receives — narrowing after
        # the scan could ship an `inf` under a `finite: True` flag for a trajectory that overflows
        # float32 range (>3.4e38), which is a gate input and must not be able to disagree with its
        # payload. Such a trajectory is a blow-up under any physical reading anyway: the MC gate's
        # stability limit is 1e3.
        traj = traj.astype(DECODE_DTYPE, copy=False)
        finite_per = np.isfinite(traj).all(axis=tuple(range(1, traj.ndim)))
        k = int(np.argmin(finite_per)) if not finite_per.all() else R
        preds = traj[:k][:, None, ...]  # [k, 1, *step]
        out.append({"shape_ok": True, "finite": bool(k == R), "preds": preds})
    delivery = (
        "passed" if "passed" in deliveries
        else "legacy_omitted" if "legacy_omitted" in deliveries
        else "absent"
    )
    return out, delivery


def main(argv: list[str] | None = None) -> int:
    global _SCRATCH, _FINAL_STATUS
    argv = list(sys.argv[1:] if argv is None else argv)
    scratch = argv[0] if argv else "."
    _SCRATCH = scratch

    from .sandbox import install_inproc_guard, blocked_roots
    _install_caps()

    try:
        inputs_by_split = _load_request(scratch)
    except Exception as e:  # noqa: BLE001
        _write_status(scratch, status="runtime_error",
                      message=f"request load failed: {type(e).__name__}: {e}")
        return 0

    # In-process audit-hook backstop only when NOT under bwrap (kernel already
    # isolates the bwrap case; the hook would just add per-event overhead).
    if os.environ.get("AUTOSIM_INTERNAL_SANDBOX_MODE") != "bwrap":
        install_inproc_guard(blocked_roots())

    # Simulation code (untrusted). Compile/load failure is the framework gate: ran=False.
    # The language selects the loader — python `exec` of run_code.py, or juliacall of
    # run_code.jl (an embedded Julia runtime; guarded by the parent's mandatory-bwrap refuse-gate).
    lang = os.environ.get("AUTOSIM_INTERNAL_SIM_LANG", "python").lower()
    capability_provenance: dict[str, str] = {}
    used_provenance: dict[str, str] = {}
    try:
        # Imported capabilities land on the import path first, so both an inline `run_code` and a
        # whole-bundle candidate can import them at module scope.
        used_roots = _install_used_capabilities(scratch, lang)
        if used_roots:
            used_provenance["used_capability_hashes"] = ",".join(
                os.path.basename(root) for root in used_roots
            )
        if os.path.exists(os.path.join(scratch, CAPABILITY_BUNDLE_FILE)):
            nm, capability_provenance = _load_capability(scratch, lang)
        elif lang == "julia":
            nm = _load_julia(scratch)
        else:
            nm = _exec(open(os.path.join(scratch, "run_code.py")).read(), "_simulation")
    except Exception as e:  # noqa: BLE001
        _write_status(scratch, status="compile_error",
                      message=f"simulation compile failed ({lang}): {type(e).__name__}: {e}")
        return 0
    rollout = nm.get("rollout")
    if not callable(rollout):
        _write_status(scratch, status="no_rollout",
                      message="simulation defines no callable rollout")
        return 0

    # Optional fit() hook: the simulation may calibrate from the TRAIN split WITH
    # targets before rollout — train targets are fair game (val/test/ood targets
    # are never sent here). train_fit.npz is present only when fitting is enabled.
    findings = ""
    findings_truncated = False
    fit = nm.get("fit")
    fit_defined = callable(fit)
    fit_staged = os.path.exists(os.path.join(scratch, "train_fit.npz"))
    fit_executed = False
    fit_contract_violation = ""
    # THE FIT-EFFECT WITNESS (see fit_witness.py). `fit_executed` says the callable was invoked; these
    # say whether invoking it changed anything `rollout` can read. `None` means the question was not
    # settled, never "no" — the safe direction, because a false "inert" would license re-executing
    # this candidate unfitted and reporting the result under the run's label.
    fit_return = ""
    fit_mutated_state = None
    fit_state_before = None
    fit_state_after = None
    fit_after_snapshot = None
    if fit_defined and fit_staged:
        try:
            before = fit_witness.snapshot(lang, nm)
            ret = fit(_train_with_targets(scratch))
            after = fit_witness.snapshot(lang, nm)
            fit_executed = True
            fit_mutated_state = fit_witness.verdict(before, after)
            fit_state_before, fit_state_after = before[0], after[0]
            fit_after_snapshot = after
            if ret is not None:
                raw = ret if isinstance(ret, str) else json.dumps(ret, default=str)
                findings, findings_truncated = _clip_findings(raw)
                # The SAME bytes as `findings`, carried under its own name. `findings` is a discovery
                # channel that lands in the KB; this is the candidate's own account of what it
                # fitted, and it belongs on the eval record beside the lifecycle booleans, where
                # until now nothing said what the hook reported.
                fit_return = findings
        except Exception as e:  # noqa: BLE001
            _write_status(scratch, status="runtime_error",
                          message=f"fit() error: {type(e).__name__}: {e}",
                          fit_defined=True, fit_staged=True, fit_executed=False)
            return 0
    elif fit_defined:
        # CONTRACT VIOLATION, not a no-op. The candidate author wrote a calibration hook and the
        # parent never staged its supervision, so what runs below is the candidate's UNFITTED
        # FALLBACK — a different program from the one that was written, scored and (possibly)
        # admitted under the author's name. A silent branch here would hide a `definesFit` blind spot:
        # the gate would fail on the FILE, never on the callable, and nothing would say so.
        #
        # Same doctrine as `_horizon_mismatch` and py/test_fit_invariant.py — refuse to substitute a
        # plausible wrong number silently. It stops SHORT of aborting the attempt, deliberately: the
        # unfitted rollout is still an honest measurement of *something*, and killing it would
        # discard evidence rather than label it. What was missing was the label, so emit the label —
        # on stderr (which the parent tails) and in `status.json` (which reaches the trace).
        fit_contract_violation = (
            "candidate defines a callable fit() but no train_fit.npz was staged, so fit() did NOT "
            "run. The parent did not request the `train` split for this evaluation (its fit detector "
            "did not recognise this candidate's fit definition). Everything below "
            "measures the candidate's UNFITTED FALLBACK, not the program its author wrote."
        )
        sys.stderr.write(f"[autosim-eval] FIT CONTRACT VIOLATION: {fit_contract_violation}\n")

    # Run the agent-owned rollout for every split. A rollout exception => ran=True
    # with the framework gate failing.
    try:
        rolled_by_split = {}
        static_deliveries = []
        for name, inputs in inputs_by_split.items():
            rolled_by_split[name], delivery = _drive(rollout, inputs)
            static_deliveries.append(delivery)
    except Exception as e:  # noqa: BLE001
        _write_status(scratch, status="runtime_error",
                      message=f"runtime error: {type(e).__name__}: {e}",
                      fit_defined=fit_defined, fit_staged=fit_staged,
                      fit_executed=fit_executed,
                      fit_contract_violation=fit_contract_violation)
        return 0

    arrays: dict[str, np.ndarray] = {}
    counts: dict[str, int] = {}
    for name, rolled in rolled_by_split.items():
        counts[name] = len(rolled)
        arrays[f"{name}_shape"] = np.array([r["shape_ok"] for r in rolled], dtype=bool)
        arrays[f"{name}_finite"] = np.array([r["finite"] for r in rolled], dtype=bool)
        for i, r in enumerate(rolled):
            # Already narrowed in `_roll_split` (where the finiteness flags were computed on the
            # narrowed array); this is the belt-and-braces for any other producer of `preds`.
            # Transporting at DECODE_DTYPE is what makes the eval sandbox (request + train_fit +
            # response) halve rather than shrink by a third.
            arrays[f"{name}_{i}_p"] = np.asarray(r["preds"], dtype=DECODE_DTYPE)
    np.savez(os.path.join(scratch, "response.npz"), **arrays)
    static_context_delivery = (
        "passed" if "passed" in static_deliveries
        else "legacy_omitted" if "legacy_omitted" in static_deliveries
        else "absent"
    )
    final = dict(
        status="ok", counts=counts, findings=findings,
        findings_truncated=findings_truncated,
        static_context_delivery=static_context_delivery,
        # The fit lifecycle as the CHILD saw it. `fit_staged` is the exact file test the hook is
        # gated on, so `defined && !staged` is the contract violation above and nothing else.
        fit_defined=fit_defined, fit_staged=fit_staged, fit_executed=fit_executed,
        fit_contract_violation=fit_contract_violation,
        # The fit EFFECT, beside the lifecycle. `fit_mutated_state` is tri-state on purpose:
        # true / false / null-for-unknown (fit_witness.py explains why null is never folded to false).
        fit_return=fit_return, fit_mutated_state=fit_mutated_state,
        fit_state_digest_before=fit_state_before, fit_state_digest_after=fit_state_after,
        **capability_provenance,
        **used_provenance,
    )
    # The scores are final here: write them first, so nothing below can change or lose them.
    _write_status(scratch, **final)
    parameters = nm.get("parameters")
    if callable(parameters):
        _FINAL_STATUS = final
        # Does module state still equal the state right after `fit`? Only then do the reported
        # values describe the fit behind the scored rollout. Tri-state, as fit_witness.verdict.
        matches = None
        if fit_after_snapshot is not None:
            changed = fit_witness.verdict(fit_after_snapshot, fit_witness.snapshot(lang, nm))
            matches = None if changed is None else not changed
        final = {**final, **fit_parameters.capture(parameters, matches, after_fit=fit_executed)}
        _write_status(scratch, **final)
    return 0
