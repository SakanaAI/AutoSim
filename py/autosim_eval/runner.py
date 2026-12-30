"""Generic data-plane runner.

Executes KB-supplied code behind the JSON eval contract. It is the isolation
boundary: the dataset *access code* and the seed *comparison harness*
are framework-seeded (trusted) and run here, in the parent; the agent-authored
model *run code* runs in a separate, sandboxed CHILD process that receives only
the input windows — never the targets, never a dataset path (see
``simulation_runner.py`` + ``sandbox.py``).

The framework owns the gate: ``ran``/``shapeOk``/``finite`` and all RMSEs are
computed in the parent from arrays the parent controls (the targets), so a model
that cannot read the data cannot fake the score.

Field-name casing is normalised at this boundary (snake-case internally,
camelCase on the wire to match the TS Zod schemas).
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import signal
import subprocess
import sys
from typing import Any

import numpy as np

from . import fit_parameters, sandbox, scratch
from .decode import DECODE_DTYPE
from .well_overlap import frame_overlap


# P3d — eval-split DECODE CACHE. The drawn evaluation split is re-decoded from the HDF5 on EVERY
# evaluation (the ~2.4x active-matter eval overhead the analysis attributes to "re-decoding the
# 24-window draw per evaluation"). But the draw is DETERMINISTIC in (accessCode, seed, splits,
# rolloutHorizon, staticFields): the same inputs decode the same arrays. Each eval is a fresh
# subprocess (`python -m autosim_eval run`), so the cache MUST be on disk, shared across a run's
# iterations. The TS loop points `AUTOSIM_INTERNAL_EVAL_SPLIT_CACHE` at a per-run directory; unset ⇒ no caching,
# byte-identical to before. Spatial-scale and fit-horizon are POST-load transforms, applied after the
# cache, so they are NOT part of the key — the cached arrays are the raw decode.

def _split_cache_key(req: dict[str, Any]) -> str:
    """Content hash of every input that determines the decoded split arrays. Anything that changes
    the arrays MUST be here; anything applied after `load()` (fitHorizon) must NOT be."""
    parts = [
        str(req.get("accessCode") or ""),
        str(req.get("seed")),
        ",".join(req.get("splits") or ["train", "val", "test", "ood"]),
        str(req.get("rolloutHorizon")),
        "1" if req.get("exposeStaticFields", False) else "0",
    ]
    return hashlib.sha256("\x00".join(parts).encode("utf-8")).hexdigest()


def _cached_load(req: dict[str, Any], load) -> tuple[dict, str | None]:
    """Return ``(data, status)`` where status is "hit"/"miss"/None (caching off). On a hit the HDF5
    decode is skipped entirely; on a miss the decode runs once and is written atomically for the rest
    of the run. A corrupt cache file is treated as a miss (never fatal) and overwritten."""
    cache_dir = os.environ.get("AUTOSIM_INTERNAL_EVAL_SPLIT_CACHE")
    if not cache_dir:
        return load(), None
    path = os.path.join(cache_dir, f"{_split_cache_key(req)}.pkl")
    if os.path.exists(path):
        try:
            with open(path, "rb") as fh:
                return pickle.load(fh), "hit"   # noqa: S301 - trusted PARENT-written local cache
        except Exception as exc:  # noqa: BLE001 - a bad cache file must never fail an eval
            sys.stderr.write(f"[cache] ignoring unreadable split cache {path}: {exc}\n")
    data = load()
    # The cache is BOUNDED (scratch.py): the loop varies `splits` and `rolloutHorizon` between the
    # selection, gate and control evals, so a run accumulates several entries holding the same
    # windows and the directory grew to tens of GB on a shared root disk. Declining or evicting only
    # ever costs a re-decode — the decode is deterministic in the key, so the arrays are identical.
    if not scratch.admit_cache_write(cache_dir, scratch.estimate_payload_bytes(data)):
        return data, "miss"
    try:
        os.makedirs(cache_dir, exist_ok=True)
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "wb") as fh:
            pickle.dump(data, fh, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, path)   # atomic: a concurrent reader never sees a half-written file
    except Exception as exc:  # noqa: BLE001 - caching is best-effort; the eval proceeds either way
        sys.stderr.write(f"[cache] could not write split cache {path}: {exc}\n")
        # A partial write is the ENOSPC case: leaving the stub behind wastes the space we just
        # failed to find, and it would be read as a valid entry's neighbour by the size accounting.
        try:
            os.remove(f"{path}.{os.getpid()}.tmp")
        except OSError:
            pass
    return data, "miss"

# Dataset-declared scoring policy, from the registry (py-side, keyed by dataset id). Optional: if
# dataset_registry is not importable, the resolver returns None everywhere.
try:
    from dataset_registry import scoring_profile_for as _scoring_profile_for
except Exception:  # pragma: no cover - registry optional
    # An application directory that fails to load must stop the evaluation: without the registry
    # its datasets would silently lose their metric hooks and sandbox roots.
    if os.environ.get("AUTOSIM_APP_DIR", "").strip():
        raise

    def _scoring_profile_for(_dataset_id):  # type: ignore[misc]
        return None


def _scalar_names_for(dataset_id: Any) -> list[str]:
    """Registry scalar names of a dataset, or [] when the registry is unavailable."""
    try:
        from dataset_registry import BUILTIN  # noqa: PLC0415 - registry optional
        spec = BUILTIN.get(str(dataset_id))
        names = list(spec.scalar_names) if spec is not None else []
        if spec is not None and getattr(spec, "calendar_scalars", False):
            names = [n for n in names if n not in ("init_year", "init_month")] + ["init_year", "init_month"]
        return names
    except Exception:  # noqa: BLE001
        return []


#: Seconds the parent waits for the untrusted child beyond the child's own wall cap.
CHILD_TIMEOUT_MARGIN_S = 60


def _child_timeout_s() -> int:
    """Wall-clock budget of the untrusted child in seconds: its wall cap (`AUTOSIM_EVAL_WALL_SECONDS`,
    default 3600, read as `simulation_runner.WALL_CAP_S` reads it) plus `CHILD_TIMEOUT_MARGIN_S`, so the
    child stops itself first. The control plane's time-out of the whole evaluation is longer again."""
    return int(os.environ.get("AUTOSIM_EVAL_WALL_SECONDS", "3600")) + CHILD_TIMEOUT_MARGIN_S


def _default_response(**over: Any) -> dict[str, Any]:
    resp = {
        "ran": False, "shapeOk": False, "finite": False,
        "trainRmse": None, "valRmse": None, "testRmse": None, "oodRmse": None,
        "trainPerStepRmse": None, "valPerStepRmse": None, "testPerStepRmse": None, "oodPerStepRmse": None,
        "testFrmseLowPerStep": None, "testFrmseMidPerStep": None, "testFrmseHighPerStep": None,
        "testFrmseLow": None, "testFrmseMid": None, "testFrmseHigh": None,
        "oodFrmseLowPerStep": None, "oodFrmseMidPerStep": None, "oodFrmseHighPerStep": None,
        "oodFrmseLow": None, "oodFrmseMid": None, "oodFrmseHigh": None,
        "rolloutHorizon": 0,
        "errorTrace": {"summary": "", "localization": {}, "spectral": {},
                       "perField": {}, "worstStep0Rmse": None},
        "message": "",
    }
    resp.update(over)
    return resp


def _julia_eval_guard() -> str | None:
    """HARD GATE: a Julia rollout runs via juliacall IN the CPython process, so the only
    off-bubblewrap isolation we have — ``sandbox.py``'s audit hook, which inspects CPython events —
    CANNOT see a Julia runtime. A Julia eval is therefore safe ONLY under bwrap (process-level mount
    namespace). Off bwrap it must REFUSE, never run unguarded (mac dev + any bwrap-less node). This is
    a refusal, not a warning: an unguarded Julia child could read the hidden targets.

    Returns an error string to REFUSE, or ``None`` when the eval may proceed under bwrap. The refusal
    names ``--simulation-lang python`` (the run default), the flag that runs Python candidates on this
    host (a julia row must never silently run as python)."""
    if not sandbox.bwrap_available():
        return ("Julia eval REFUSED: juliacall runs in-process and the only off-bwrap guard is the "
                "CPython audit hook, blind to a Julia runtime — so a Julia eval requires bubblewrap "
                "(mandatory), and this host has none usable. Refusing rather than run unguarded. "
                "Pass --simulation-lang python (the default simulation language) to run Python "
                "candidates on this host.")
    return None  # bwrap present + the juliacall child (simulation_runner._load_julia) is wired → proceed


def _validate_static_context(
    by_split: dict[str, list[dict[str, Any]]],
    static_field_names: list[str],
    expose: bool,
) -> None:
    """Fail closed on missing, misranked, mismatched, or non-finite static context."""
    if not expose or not static_field_names:
        # A generic/custom access snippet may return static_fields unconditionally.
        # The recorded control must still remove them before child serialization.
        for samples in by_split.values():
            for sample in samples:
                sample.pop("static_fields", None)
        return
    import numpy as np

    for split, samples in by_split.items():
        for index, sample in enumerate(samples):
            if "static_fields" not in sample:
                raise ValueError(
                    f"{split}[{index}] missing static_fields for declared "
                    f"{static_field_names!r}"
                )
            dynamic = np.asarray(sample["data_in"])
            # No dtype coercion: this only reads shape and finiteness, and forcing float64 here
            # allocated a full-size widened copy of every static field just to throw it away.
            static = np.asarray(sample["static_fields"])
            expected = (*dynamic.shape[1:-1], len(static_field_names))
            if static.shape != expected:
                raise ValueError(
                    f"{split}[{index}] static_fields shape {static.shape!r} "
                    f"!= expected {expected!r}"
                )
            if not np.isfinite(static).all():
                raise ValueError(f"{split}[{index}] static_fields contain non-finite values")


def _apply_fit_horizon(train: list[dict[str, Any]], fit_h: int) -> str | None:
    """#20 fit/roll split — supervise `fit()` at `fit_h` while the SCORED splits roll long.

    `AUTOSIM_INTERNAL_RP_HORIZON` conflates two different depths: how far a candidate is ROLLED, and how deep the
    supervision it is FITTED on goes (the access code builds every split, train included, at the
    requested horizon). A candidate that sizes itself from `train[0]["data_out"].shape[0]` — a per-lead
    table, `out[k] = f_k(window)` with no state feed-forward — therefore silently REDEFINES ITSELF when
    the horizon changes. Probing such a node at T=256 fits a K=256 model and reports its genuineness
    under a run whose admitted artifact was K=16: a different object entirely.

    Fix, parent-side only: truncate the TRAIN split's targets to `fit_h`. `_write_request` ships
    `train_fit.npz` (targets, for `fit()`) and `train_R` (the child's per-sample rollout length) from
    exactly these arrays, so one truncation sets BOTH the supervision depth and the train roll depth,
    while val/test/ood keep the full requested horizon. **No access code changes** — which is what keeps
    every existing caller byte-identical and makes it impossible to starve `fit()` by accident (dropping
    the train split would run the candidate's UNFITTED fallback; this never does that).

    Returns an error message when the train split is SHALLOWER than the requested fit depth — that
    would silently fit on less supervision than asked for. Never truncates upward. None = applied OK.
    """
    for i, s in enumerate(train):
        out = np.asarray(s["data_out"])
        depth = int(out.shape[0])
        if depth < fit_h:
            return (f"fitHorizon {fit_h} exceeds the train split's available depth {depth} "
                    f"(sample {i}): the access code cannot supply that much supervision. Refusing to "
                    f"fit on a shallower window than requested.")
        if depth > fit_h:
            s["data_out"] = out[:fit_h]
    return None


def _horizon_mismatch(req: dict[str, Any], resp: dict[str, Any]) -> str | None:
    """Requested-vs-achieved rollout horizon: the anti-silent-fallback guard.

    When the caller asks for `rolloutHorizon=T`, the access code MUST deliver T-step targets.
    Two ways it silently may not: (a) the access code ignores the AUTOSIM_INTERNAL_RP_HORIZON override
    (an access code that bakes the horizon as a literal), or (b) the trajectory has too few
    frames to reach T (an access code may cap the window per trajectory). Either way the response
    carries metrics scored at some OTHER horizon while the caller labels them `@T` — e.g.
    persisting `testTerminalRmse` (really rmse@16) alongside `terminalHorizon: 256`.

    Refuse to return such a response. Same doctrine as py/test_fit_invariant.py: a driver that
    cannot honor the contract fails LOUDLY rather than substituting a plausible wrong number.

    Returns the message when the horizons disagree, else None (no override requested => no-op).
    """
    want = int(req.get("rolloutHorizon") or 0)
    if want <= 0:
        return None
    got = int(resp.get("rolloutHorizon") or 0)
    if got == want:
        return None
    dataset = req.get("datasetId") or "?"
    return (
        f"rollout horizon mismatch on {dataset!r}: requested {want}, access code delivered {got}. "
        f"The access code either ignores the AUTOSIM_INTERNAL_RP_HORIZON override or the trajectory has too "
        f"few frames to reach {want}. Refusing to return metrics scored at the wrong horizon."
    )


def _require_rollout_horizon(r: dict[str, Any]) -> int:
    """rollout_horizon is the achieved rollout depth `score_splits` reads from the truth targets'
    shape (rollout_rmse.py) — it is >=1 on EVERY scoring path. A SCORABLE result (shape_ok + a real
    val_rmse) that lacks it can only come from a comparisonCode/shim that dropped the field; the old
    silent `.get(..., 0)` then masqueraded as a 0-horizon admit and left `admissionHorizon` unset on an
    ADMITTED sim (never drop silently). Fail LOUD instead: raise so
    the eval is rejected with a named cause (contained by the parent-side eval try/except), not silently
    zeroed.

    Guarded on `val_rmse is not None`, NOT `shape_ok` alone: `_horizon_mismatch` ALREADY handles the
    missing-horizon case loudly (it wipes val_rmse and stamps a "horizon mismatch / delivered 0"
    message while leaving shape_ok True), so raising on shape_ok alone would clobber that graceful
    guard. A wiped/rejected result (val_rmse None) legitimately carries no horizon; only a result that
    still claims a score must carry one. Non-scoring `_default_response` paths (shape_ok False) also
    pass through untouched."""
    h = r.get("rollout_horizon")
    if bool(r.get("shape_ok", False)) and r.get("val_rmse") is not None and (h is None or int(h) <= 0):
        raise ValueError(
            f"score_splits returned a scorable result (shape_ok, val_rmse={r.get('val_rmse')!r}) but "
            f"rollout_horizon={h!r} (expected >=1) — the comparisonCode/shim dropped the field. Refusing "
            "the silent 0 that would leave admissionHorizon unset on an admitted sim; emit rollout_horizon."
        )
    return int(h or 0)


def _to_response(r: dict[str, Any]) -> dict[str, Any]:
    """Map the comparison harness's snake_case dict to the camelCase wire schema."""
    et = r.get("error_trace") or {}
    return {
        "ran": bool(r.get("ran", True)),
        "shapeOk": bool(r.get("shape_ok", False)),
        "finite": bool(r.get("finite", False)),
        "trainRmse": r.get("train_rmse"),
        "valRmse": r.get("val_rmse"),
        "testRmse": r.get("test_rmse"),
        "oodRmse": r.get("ood_rmse"),
        # Per-step RMSE profiles (rollout quality across horizons); None when absent.
        "trainPerStepRmse": r.get("train_per_step_rmse") or None,
        "valPerStepRmse": r.get("per_step_rmse") or None,
        "testPerStepRmse": r.get("test_per_step_rmse") or None,
        "oodPerStepRmse": r.get("ood_per_step_rmse") or None,
        # Banded fRMSE (the_well convention, LOG-ONLY): per-step low/mid/high profiles + the
        # horizon-averaged triple, on the HELD-OUT test/ood only (never val — see rollout_rmse). None
        # when absent, so a run without a held-out pass stays clean.
        "testFrmseLowPerStep": r.get("test_frmse_low_per_step") or None,
        "testFrmseMidPerStep": r.get("test_frmse_mid_per_step") or None,
        "testFrmseHighPerStep": r.get("test_frmse_high_per_step") or None,
        "testFrmseLow": r.get("test_frmse_low"),
        "testFrmseMid": r.get("test_frmse_mid"),
        "testFrmseHigh": r.get("test_frmse_high"),
        "oodFrmseLowPerStep": r.get("ood_frmse_low_per_step") or None,
        "oodFrmseMidPerStep": r.get("ood_frmse_mid_per_step") or None,
        "oodFrmseHighPerStep": r.get("ood_frmse_high_per_step") or None,
        "oodFrmseLow": r.get("ood_frmse_low"),
        "oodFrmseMid": r.get("ood_frmse_mid"),
        "oodFrmseHigh": r.get("ood_frmse_high"),
        "rolloutHorizon": int(r.get("rollout_horizon", 0)),
        "objectiveScore": r.get("objective_score", r.get("val_rmse")),
        "valVariancePenalty": r.get("val_variance_penalty"),
        "valSpectralPenalty": r.get("val_spectral_penalty"),
        # The pre-2026-07 unnormalized/unclipped spectral value, kept so traces written either side of
        # the bounded-facet change stay comparable. Never a selection or gate input.
        "valSpectralPenaltyUnbounded": r.get("val_spectral_penalty_unbounded"),
        "valDynamicsPenalty": r.get("val_dynamics_penalty"),
        "trainTerminalRmse": r.get("train_terminal_rmse"),
        "trainVariancePenalty": r.get("train_variance_penalty"),
        "trainSpectralPenalty": r.get("train_spectral_penalty"),
        "trainDynamicsPenalty": r.get("train_dynamics_penalty"),
        "trainEnergyFraction": r.get("train_energy_fraction"),
        "trainTerminalStateCorrelation": r.get("train_terminal_state_correlation"),
        # REPORTED-ONLY amplitude + target-difficulty facets (never folded into a scalar objective).
        # energyFraction = pred/true FLUCTUATION energy over the scored window (1 = matches truth,
        # < 1 = under-energized); min is the worst channel. targetHomogenization = the TRUTH's
        # terminal/initial spatial std (<< 1 = the target flattens, so late-window RMSE is scored
        # against a near-trivial field); homogenizedBaselineRmse = the RMSE of predicting each truth
        # frame's spatial mean, on the same steps, so valRmse can be read against a no-structure control.
        "valEnergyFraction": r.get("val_energy_fraction"),
        "valEnergyFractionMin": r.get("val_energy_fraction_min"),
        "valEnergyFractionPerField": r.get("val_energy_fraction_per_field") or None,
        # NAME-KEYED per-channel readouts (default, every run). `scoredFieldNames` is the naming
        # source — the scored-channel prefix the slice keeps — and each map is that split's RMSE
        # decomposed over exactly those channels. Reported-only: no gate, selection, or objective
        # reads them. A pooled scalar cannot show that one channel is catastrophic while another
        # beats its oracle; these can. Null when the channel names are unknown or unaligned.
        "scoredFieldNames": r.get("scored_field_names") or None,
        "valRmsePerChannel": r.get("val_rmse_per_channel") or None,
        "trainRmsePerChannel": r.get("train_rmse_per_channel") or None,
        "testRmsePerChannel": r.get("test_rmse_per_channel") or None,
        "oodRmsePerChannel": r.get("ood_rmse_per_channel") or None,
        "valEnergyFractionPerChannel": r.get("val_energy_fraction_per_channel") or None,
        "valTargetHomogenization": r.get("val_target_homogenization"),
        "valHomogenizedBaselineRmse": r.get("val_homogenized_baseline_rmse"),
        # Temporal-amplitude facet (tempVarRatio): predicted/true temporal amplitude over the
        # full rollout; min over fields is the frozen-sim gate signal (< 0.5 = near-frozen).
        "tempVarRatioMean": r.get("temp_var_ratio_mean"),
        "tempVarRatioMin": r.get("temp_var_ratio_min"),
        # Domain-informed facets — LOG-ONLY (never selected on). mean_field_control is
        # a pre-registered NEGATIVE control; ek/grad are translation-flattered diagnostics; joint_w1
        # is the alignment-breaking member. A null here can mean "not finite" OR (grad only)
        # "dependency absent" — the latter is announced LOUD in `message`, never silently.
        "valMeanFieldControl": r.get("val_mean_field_control"),
        "valEkDist": r.get("val_ek_dist"),
        "valGradPdfW1": r.get("val_grad_pdf_w1"),
        "valJointW1": r.get("val_joint_w1"),
        # Per-step arrays are the PRIMARY diagnostic; scalars above are for rank.
        "valEkDistPerStep": r.get("val_ek_dist_per_step") or None,
        "valGradPdfW1PerStep": r.get("val_grad_pdf_w1_per_step") or None,
        "valJointW1PerStep": r.get("val_joint_w1_per_step") or None,
        # Always-on per-IC OBSERVATION facets (log-only), computed on every scored
        # selection eval.
        "tempVarRatioMinIcObs": r.get("temp_var_ratio_min_ic_obs"),
        "tempVarRatioMaxIcObs": r.get("temp_var_ratio_max_ic_obs"),
        "phaseTrackMinIcObs": r.get("phase_track_min_ic_obs"),
        "spectralMaxIcObs": r.get("spectral_max_ic_obs"),
        # Object leak (in-mask pred speed; static-mask cheat detector). Log-only.
        "valObjectLeakFrac": r.get("val_object_leak_frac"),
        "valDivergenceResidual": r.get("val_divergence_residual"),  # |∇·u| incompressibility residual
        # Pressure diagnostics of a channel named p or pressure. Pointwise scoring uses the gauge-aligned pattern;
        # the discarded raw gauge offset and native-grid gradient error remain separately auditable.
        "valPressureGaugeOffsetRms": r.get("val_pressure_gauge_offset_rms"),
        "valPressureCenteredRmse": r.get("val_pressure_centered_rmse"),
        "valPressureGradientRelativeError": r.get("val_pressure_gradient_relative_error"),
        # Dataset-declared static zero-region exclusion: the excluded FRACTION, the predicted RMS
        # inside the excluded region (the leak the shrunken denominator no longer charges for), and
        # the source label. All null unless the dataset declares the policy AND it applied.
        "valZeroRegionFrac": r.get("val_zero_region_frac"),
        "valZeroRegionLeakRms": r.get("val_zero_region_leak_rms"),
        "valZeroRegionSource": r.get("val_zero_region_source"),
        # Collapse facets (B3/B4): terminal state correlation and structural amplification, per
        # scored channel with the aggregate and the worst channel. The two raw structural ratios are
        # carried so a reader sees "pred 0.913 vs truth 19.19", not only the 0.048 quotient.
        "terminalStateCorrelation": r.get("terminal_state_correlation"),
        "terminalStateCorrelationMin": r.get("terminal_state_correlation_min"),
        "terminalStateCorrelationPerField": r.get("terminal_state_correlation_per_field"),
        # …and the horizon-RESOLVED correlation (one entry per rollout step; a step no initial
        # condition could measure is null). Predict with `valPerStepRmse`: amplitude-blind where the
        # RMSE curve is amplitude-sensitive, so together they say whether error growth is a loss of
        # tracking or a loss of amplitude. None when the selection split did not score.
        "valPerStepStateCorrelation": r.get("val_per_step_state_correlation") or None,
        "valStructuralAmplification": r.get("val_structural_amplification"),
        "valStructuralAmplificationMin": r.get("val_structural_amplification_min"),
        "valStructuralAmplificationPerField": r.get("val_structural_amplification_per_field"),
        "valStructuralRatioPredPerField": r.get("val_structural_ratio_pred_per_field"),
        "valStructuralRatioTruthPerField": r.get("val_structural_ratio_truth_per_field"),
        "valStructuralRatioPred": r.get("val_structural_ratio_pred"),
        "valStructuralRatioTruth": r.get("val_structural_ratio_truth"),
        # Dataset-declared constraint identities (B5/B6): per-identity relative residual of the
        # PREDICTION, the same residual on the TRUTH (the floor a reader needs to interpret it), and
        # the worst pred/floor ratio.
        "valConstraintResiduals": r.get("val_constraint_residuals"),
        "valConstraintResidualsTruth": r.get("val_constraint_residuals_truth"),
        "valConstraintResidualMaxRatio": r.get("val_constraint_residual_max_ratio"),
        # Scored-IC denominator — facet means are over finite ICs only.
        "valNScoredIc": r.get("val_n_scored_ic"),
        "valNTotalIc": r.get("val_n_total_ic"),

        # rmse@T terminal metric: terminal-frame RMSE + terminal-window realism facets.
        "terminalRmse": r.get("terminal_rmse"),
        "testTerminalRmse": r.get("test_terminal_rmse"),
        "oodTerminalRmse": r.get("ood_terminal_rmse"),
        "terminalVariancePenalty": r.get("terminal_variance_penalty"),
        "terminalSpectralPenalty": r.get("terminal_spectral_penalty"),
        "terminalDynamicsPenalty": r.get("terminal_dynamics_penalty"),
        "terminalDivergedFrac": r.get("terminal_diverged_frac"),
        "terminalSigmaClim": r.get("terminal_sigma_clim"),
        "errorTrace": {
            "summary": et.get("summary", ""),
            "localization": et.get("localization", {}),
            "spectral": et.get("spectral", {}),
            "perField": et.get("perField", {}),
            "conservation": et.get("conservation", {}),
            "stability": et.get("stability"),
            "worstStep0Rmse": et.get("worstStep0Rmse", et.get("worst_step0_rmse")),
        },
        "message": r.get("message", ""),
    }


def _exec_module(source: str, name: str) -> dict[str, Any]:
    ns: dict[str, Any] = {"__name__": name}
    exec(compile(source, f"<{name}>", "exec"), ns)  # noqa: S102 - trusted seed code
    return ns


def _write_request(scratch: str, by_split: dict[str, list], fit_enabled: bool = True) -> None:
    """Serialise INPUTS ONLY (no targets) for each split, for the sandboxed child.

    The split NAMES are the array prefixes (train/val/test/ood); the child reads
    the name list from splits.json. Targets stay in the parent for scoring (the
    model never sees them), so val/test/ood remain un-leakable.

    Field arrays are transported at ``DECODE_DTYPE`` (float32) — the dtype they were decoded at.
    This npz plus ``train_fit.npz`` and the child's ``response.npz`` are the eval sandbox, the
    second of the two large node-local families the float32 era halves. `_sc`/`_dt` stay float64:
    they are a handful of control parameters per sample, so they cost nothing to keep exact.
    """
    arrays: dict[str, np.ndarray] = {}
    for name, samples in by_split.items():
        arrays[f"{name}_in"] = np.stack(
            [np.asarray(s["data_in"], dtype=DECODE_DTYPE) for s in samples], axis=0)
        arrays[f"{name}_sc"] = np.stack(
            [np.asarray(s["scalars"], dtype=np.float64).ravel() for s in samples], axis=0)
        arrays[f"{name}_dt"] = np.array([float(s["dt"]) for s in samples], dtype=np.float64)
        out_shapes = [np.asarray(s["data_out"]).shape for s in samples]
        arrays[f"{name}_R"] = np.array([sh[0] for sh in out_shapes], dtype=np.int64)
        arrays[f"{name}_es"] = np.stack(
            [np.array(sh[1:], dtype=np.int64) for sh in out_shapes], axis=0)
        if samples and all("static_fields" in sample for sample in samples):
            arrays[f"{name}_static"] = np.stack(
                [np.asarray(sample["static_fields"], dtype=DECODE_DTYPE) for sample in samples],
                axis=0,
            )
    np.savez(os.path.join(scratch, "request.npz"), **arrays)
    with open(os.path.join(scratch, "splits.json"), "w") as f:
        json.dump({"splits": list(by_split)}, f)

    # The TRAIN split is fittable: ship it WITH targets so the model's optional
    # fit() can learn from it (PySR / calibration). val/test/ood targets are NEVER
    # written here — they stay in the parent for scoring, so they can't leak.
    # When fitting is disabled, we don't write it at all, so the child
    # has nothing to fit on and skips fit() (see model_runner).
    train = by_split.get("train")
    if train and fit_enabled:
        fit_arr: dict[str, np.ndarray] = {"n": np.array(len(train))}
        for i, s in enumerate(train):
            fit_arr[f"in_{i}"] = np.asarray(s["data_in"], dtype=DECODE_DTYPE)
            fit_arr[f"out_{i}"] = np.asarray(s["data_out"], dtype=DECODE_DTYPE)
            fit_arr[f"sc_{i}"] = np.asarray(s["scalars"], dtype=np.float64).ravel()
            fit_arr[f"dt_{i}"] = np.array(float(s["dt"]))
            if "static_fields" in s:
                fit_arr[f"static_{i}"] = np.asarray(s["static_fields"], dtype=DECODE_DTYPE)
        np.savez(os.path.join(scratch, "train_fit.npz"), **fit_arr)


def _read_rolled(z, name: str, n: int) -> list[dict[str, Any]]:
    shape_ok = z[f"{name}_shape"]
    finite = z[f"{name}_finite"]
    return [
        {"shape_ok": bool(shape_ok[i]), "finite": bool(finite[i]),
         "preds": z[f"{name}_{i}_p"]}
        for i in range(n)
    ]


_THREAD_ENV_KEYS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def _default_cpu_threads() -> int:
    """Usable CPU count for candidate subprocesses, respecting Linux affinity masks."""
    try:
        if hasattr(os, "sched_getaffinity"):
            n = len(os.sched_getaffinity(0))
            if n > 0:
                return n
    except OSError:
        pass
    return max(1, os.cpu_count() or 1)


def _apply_default_thread_caps(env: dict[str, str]) -> None:
    """Cap default BLAS/OpenMP thread pools to process CPU affinity unless caller set them."""
    threads = str(_default_cpu_threads())
    for key in _THREAD_ENV_KEYS:
        env.setdefault(key, threads)


def _spawn_simulation_child(scratch: str, sim_lang: str = "python",
                            child_command: str = "simulation-run") -> tuple[int, str]:
    """Run the sandboxed model child; return (returncode, stderr_tail). ``sim_lang`` selects
    the child's simulation language — julia runs juliacall in-process and is bwrap-only (enforced by
    the parent refuse-gate before we get here). ``child_command`` is the `autosim_eval` subcommand of the
    child: `simulation-run` (rollout protocol) or `predict-run` (predict protocol, `predict_runner.py`)."""
    python = sys.executable or "python3"
    py_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # py/
    # Application roots (directory, repository, data roots) are added only when an application is
    # loaded, and never a root that holds the evaluator or the interpreter the child needs.
    app_roots = sandbox.without_runtime(
        sandbox.application_roots() + sandbox.problem_roots(),
        [py_dir, os.path.dirname(os.path.dirname(os.path.abspath(python)))])
    block = sandbox.blocked_roots(extra=app_roots)
    env = dict(os.environ)
    _apply_default_thread_caps(env)
    env["AUTOSIM_INTERNAL_SIM_LANG"] = sim_lang  # fallback path reads this; the bwrap path gets it via --setenv
    # The child never loads an application: the parent resolved its roots into `block` above.
    env.pop("AUTOSIM_APP_DIR", None)
    env.pop("AUTOSIM_INTERNAL_PROBLEM_ROOT", None)

    if sandbox.bwrap_available():
        inner = "/tmp"
        env["AUTOSIM_INTERNAL_SANDBOX_MODE"] = "bwrap"
        argv = sandbox.build_bwrap_argv(
            python, py_dir, scratch, inner,
            ["-m", "autosim_eval", child_command, inner], block, sim_lang,
        )
    else:
        sys.stderr.write("[autosim-eval] WARNING: bwrap unavailable; using weaker "
                         "in-process guard (model code is not kernel-isolated)\n")
        inner = scratch
        env["AUTOSIM_INTERNAL_SANDBOX_MODE"] = "fallback"
        env["PYTHONPATH"] = py_dir + (os.pathsep + env["PYTHONPATH"]
                                      if env.get("PYTHONPATH") else "")
        # The fallback child recomputes its block list from the environment.
        if app_roots:
            env["AUTOSIM_INTERNAL_SANDBOX_BLOCK"] = os.pathsep.join(block)
        argv = [python, "-m", "autosim_eval", child_command, inner]

    proc = subprocess.Popen(
        argv, cwd=py_dir, env=env,
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        start_new_session=True,  # own process group for a clean tree-kill (P0#2)
    )
    try:
        _, stderr = proc.communicate(timeout=_child_timeout_s())
        return proc.returncode, (stderr or b"").decode(errors="replace")[-500:]
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)  # kill the whole tree
        except ProcessLookupError:
            pass
        proc.wait(timeout=10)
        return -9, "evaluation timed out"


def _static_read_sources(req: dict[str, Any]) -> list[str]:
    """The candidate source a parent-side STATIC read must cover.

    Legacy inline candidate: `runCode`, the whole program. Capability candidate: `runCode` mirrors the
    ENTRYPOINT only, so a bundle that puts its time integration in a helper module would be read as if
    that module did not exist. Read every hash-verified declared source file instead. An unverifiable
    bundle falls back to the mirror rather than failing the eval — the child re-verifies and refuses it
    there, and refusing twice would only turn a loud rejection into a silent one.
    """
    run_code = str(req.get("runCode") or "")
    bundle = req.get("capabilityBundle")
    if bundle is None:
        return [run_code]
    from .capability_bundle import capability_source_texts  # noqa: PLC0415

    try:
        return capability_source_texts(bundle) or [run_code]
    except Exception as exc:  # noqa: BLE001 - a static facet must never break the eval
        sys.stderr.write(f"[eval] capability static read fell back to runCode: {exc}\n")
        return [run_code]


#: Process environment variables an evaluation sets for the trusted access code (seed, horizon,
#: requested splits, static-field exposure). `run_eval` restores them when it returns, so an
#: in-process caller (a test, `goal-check`, a setup tool) does not hand them to the next evaluation
#: or to any later code that reads them. A subprocess evaluation is unaffected either way. Like
#: every `AUTOSIM_INTERNAL_*` name, they are set by AutoSim and are not user settings.
EVAL_ENV_KEYS = ("AUTOSIM_INTERNAL_EVAL_SEED", "AUTOSIM_INTERNAL_RP_HORIZON", "AUTOSIM_INTERNAL_EVAL_SPLITS", "AUTOSIM_INTERNAL_STATIC_FIELDS")


def _mh_objective_metrics(metric_profile: dict[str, Any] | None, req: dict[str, Any]) -> list[str]:
    """The problem metrics the objective is computed from: under the `application` objective, every
    problem-defined metric of the dataset's hook (its `objective` may read any of them); else none."""
    if not metric_profile or str(req.get("objective", "rmse")) != "application":
        return []
    try:
        from . import metric_hooks as _mh  # noqa: PLC0415

        hook = _mh.hook_for(metric_profile)
    except Exception:  # noqa: BLE001 - a hook that does not load computed nothing in the worker
        return []
    problem = getattr(hook, "problem", None)
    return [m.name for m in problem.computed()] if problem is not None else []


def run_eval(req: dict[str, Any]) -> dict[str, Any]:
    """Run one evaluation request and return a camelCase EvalResponse dict. The process environment
    variables of ``EVAL_ENV_KEYS`` are restored to their values before the call."""
    saved = {key: os.environ.get(key) for key in EVAL_ENV_KEYS}
    from . import metric_sandbox as _ms  # noqa: PLC0415

    _ms.take_failures()  # worker failures of an earlier request in this process are not this one's
    try:
        return _run_eval(req)
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _run_eval(req: dict[str, Any]) -> dict[str, Any]:
    # A problem declared under the `predict` protocol (input and target arrays, no time axis) has its
    # own evaluator; every other request, including one without a protocol, is a rollout request.
    if (req.get("protocol") or {}).get("kind") == "predict":
        from .predict_eval import run_predict_eval  # noqa: PLC0415

        return run_predict_eval(req)
    field_names = req.get("fieldNames") or None

    # A non-Python simulation language dispatches a different child. Julia is gated —
    # refuse loudly off bwrap (the audit-hook guard is CPython-only) rather than run unguarded. Placed
    # FIRST so a julia request is rejected before any dataset access, and so it can never fall through
    # to the python child. Unknown languages are refused too (never silently run as python).
    language = str(req.get("language") or "python").lower()
    if language != "python":
        guard = _julia_eval_guard() if language == "julia" else (
            f"unsupported simulation language {language!r}: only python (and gated julia) are runnable.")
        if guard is not None:
            sys.stderr.write(f"[eval] {guard}\n")
            return _default_response(message=guard)

    # The STATIC code-genuineness read (pure AST — no rollout). Computed here in the
    # framework, NOT the seed-baked comparisonCode, so it reaches any run the moment the code lands.
    # Its `persistence` verdict is checked against the rollout before it is attached to the main
    # response below; the COMPLEMENTARY runtime signal is valDynamicsPenalty.
    from .code_genuineness import classify_rollout_sources  # noqa: PLC0415

    code_genuineness = classify_rollout_sources(_static_read_sources(req), language)

    # Splits to evaluate, in role order (train=feedback, val=select, test/ood=report).
    want = req.get("splits") or ["train", "val", "test", "ood"]

    # 1. Access code -> samples (trusted dataset loader; reads the raw data).
    # Multi-seed re-validation: a seed override changes which samples
    # the access code draws, so an admitted simulation can be re-checked on fresh data.
    if req.get("seed") is not None:
        os.environ["AUTOSIM_INTERNAL_EVAL_SEED"] = str(int(req["seed"]))
    # rmse@T terminal horizon: a rollout-horizon override rolls the split to T
    # (the access reads AUTOSIM_INTERNAL_RP_HORIZON at load). Absent => the seed-baked horizon.
    #
    # Restored by `run_eval` when the evaluation returns (`EVAL_ENV_KEYS`): before that, an
    # in-process caller handed a stale horizon, seed or split list to whatever ran next.
    if req.get("rolloutHorizon"):
        os.environ["AUTOSIM_INTERNAL_RP_HORIZON"] = str(int(req["rolloutHorizon"]))
    # Conditional split DECODE (eval cost): advertise the requested splits to the access code so it
    # only BUILDS/decodes those (decode is the ~30s/window cost; filtering after decode saved nothing).
    # The access reads AUTOSIM_INTERNAL_EVAL_SPLITS like it reads AUTOSIM_INTERNAL_EVAL_SEED; absent => build all (back-compat).
    os.environ["AUTOSIM_INTERNAL_EVAL_SPLITS"] = ",".join(want)
    previous_static_fields = os.environ.get("AUTOSIM_INTERNAL_STATIC_FIELDS")
    if req.get("exposeStaticFields", False):
        os.environ["AUTOSIM_INTERNAL_STATIC_FIELDS"] = "1"
    else:
        os.environ.pop("AUTOSIM_INTERNAL_STATIC_FIELDS", None)
    try:
        ns = _exec_module(req["accessCode"], "_access")
        load = ns.get("load_samples")
        if not callable(load):
            return _default_response(message="access code defines no load_samples()")
        # Only the held-out pass needs the raw window coordinates. Keep them out of samples.
        audit_draw = "test" in want and "val" not in want and callable(ns.get("_load_well_draw"))
        if audit_draw:
            load = ns["_load_well_draw"]
        # P3d: decode from the per-run split cache when AUTOSIM_INTERNAL_EVAL_SPLIT_CACHE is set (deterministic in
        # the key inputs); else decode fresh. The status is logged so a run's hit-rate is auditable.
        data, _cache_status = _cached_load(req, load)
        draw = data.pop("_well_draw", None) if audit_draw else None
        if _cache_status:
            sys.stderr.write(f"[cache] split decode {_cache_status} for {req.get('datasetId')}\n")
        if "val" not in data and "train" in data:
            data = {"val": data["train"], **data}  # degenerate single-split datasets
        by_split = {s: data[s] for s in want if data.get(s)}
        if "test" in want and "val" not in want and "test" not in by_split:
            return _default_response(message="dataset has no test split")
        if not by_split:
            return _default_response(message="access code returned no requested splits")
        _validate_static_context(
            by_split,
            [str(name) for name in req.get("staticFieldNames", [])],
            bool(req.get("exposeStaticFields", False)),
        )
    except Exception as e:  # noqa: BLE001
        return _default_response(message=f"access code failed: {type(e).__name__}: {e}")
    finally:
        if previous_static_fields is None:
            os.environ.pop("AUTOSIM_INTERNAL_STATIC_FIELDS", None)
        else:
            os.environ["AUTOSIM_INTERNAL_STATIC_FIELDS"] = previous_static_fields

    # 1b. fit/roll split: supervise fit() at `fitHorizon` while the scored splits roll to
    # `rolloutHorizon`. Omitted (or 0) => fit depth == roll depth == today's behavior, byte-identical.
    fit_h = int(req.get("fitHorizon") or 0)
    if fit_h > 0:
        want_h = int(req.get("rolloutHorizon") or 0)
        if want_h and fit_h > want_h:
            msg = (f"fitHorizon {fit_h} exceeds rolloutHorizon {want_h}: a candidate cannot be fitted "
                   f"on deeper supervision than it is rolled. Refusing.")
            sys.stderr.write(f"[eval] {msg}\n")
            return _default_response(message=msg)
        if "train" in by_split:
            err = _apply_fit_horizon(by_split["train"], fit_h)
            if err is not None:
                sys.stderr.write(f"[eval] {err}\n")
                return _default_response(message=err)
        # No train split => nothing to fit; the request is a no-op rather than a silent mis-fit.

    # 2. Comparison harness -> score_splits (trusted; owns the targets + the gate).
    try:
        nc = _exec_module(req["comparisonCode"], "_comparison")
        score_splits = nc.get("score_splits")
        if not callable(score_splits):
            return _default_response(ran=True, message="comparison defines no score_splits()")
    except Exception as e:  # noqa: BLE001
        return _default_response(message=f"comparison code failed: {type(e).__name__}: {e}")

    # 3. Run the untrusted model in the sandboxed child (inputs only, no targets).
    # Registered scratch (scratch.py): removed by the `finally` below on a normal or raised exit, by
    # a signal handler when the eval is killed (the control plane SIGTERMs a timed-out eval's process
    # group), and — for the SIGKILL that nobody can catch — by the job script's trap, which is why
    # AUTOSIM_EVAL_SCRATCH_DIR is one advertised root rather than a bare mkdtemp. The free-space floor
    # is checked here and RAISES: this eval failing with a message that names the filesystem is far
    # better than tens of GB landing on an almost-full disk shared with other users' jobs.
    #
    # The size estimate is deliberately generous: the decoded splits are the inputs AND targets that
    # `request.npz` + `train_fit.npz` are built from, and `response.npz` adds a rollout of the same
    # order again, so twice the decoded bytes is a fair upper bound on the directory's peak.
    # The identity of the windows `fit()` receives (seed, count, per-window scalars, SHA256 of the
    # exact training arrays), computed here in the trusted parent. Reporting only.
    fit_identity = None
    if bool(req.get("fit", True)) and by_split.get("train"):
        try:
            seed_env = os.environ.get("AUTOSIM_INTERNAL_EVAL_SEED")
            fit_identity = fit_parameters.fit_identity(
                by_split["train"], seed=int(seed_env or 0),
                seed_source="request" if req.get("seed") is not None
                else "AUTOSIM_INTERNAL_EVAL_SEED" if seed_env else "access-code default (0)",
                fit_horizon=fit_h, scalar_names=_scalar_names_for(req.get("datasetId")),
                dtype=DECODE_DTYPE)
        except Exception as e:  # noqa: BLE001 - reporting only
            sys.stderr.write(f"[eval] fit identity not computed: {type(e).__name__}: {e}\n")

    scratch_dir = scratch.make_eval_scratch(
        required_bytes=2 * scratch.estimate_payload_bytes(by_split))
    try:
        try:
            _write_request(scratch_dir, by_split, fit_enabled=bool(req.get("fit", True)))
        except Exception as e:  # noqa: BLE001
            return _default_response(message=f"sample serialization failed: "
                                             f"{type(e).__name__}: {e}")
        # Only the simulation's own code goes to the child now: the agent owns the
        # rollout loop, so the child no longer needs the comparison harness (it stays
        # parent-side for scoring) — one less piece of trusted code in the sandbox.
        # julia source goes to run_code.jl (juliacall `include`s it); python to run_code.py.
        code_file = "run_code.jl" if language == "julia" else "run_code.py"
        with open(os.path.join(scratch_dir, code_file), "w") as f:
            f.write(req["runCode"])
        # A portable capability is an alternate untrusted candidate artifact. Stage the exact
        # already-validated bundle beside the legacy source; simulation_runner gives it precedence
        # and verifies every descriptor/hash again before materialization. Legacy requests do not
        # create this file and follow the byte-identical run_code path.
        capability_bundle = req.get("capabilityBundle")
        if capability_bundle is not None:
            with open(os.path.join(scratch_dir, "capability_bundle.json"), "w") as f:
                json.dump(capability_bundle, f, separators=(",", ":"))
        # Imported (`uses`) capabilities: the child materializes each read-only and puts its ROOT on
        # the import path — no entry point is imported and `configure()` is not called. Orthogonal to
        # the bundle above: an ordinary inline `runCode` may import these. Absent/empty stages nothing,
        # so a non-uses request follows the byte-identical legacy path.
        used_capabilities = req.get("usedCapabilities") or []
        if used_capabilities:
            with open(os.path.join(scratch_dir, "used_capabilities.json"), "w") as f:
                json.dump(used_capabilities, f, separators=(",", ":"))

        rc, stderr_tail = _spawn_simulation_child(scratch_dir, language)
        # The child is gone, so its INPUTS are dead weight — but `response.npz` is read for the rest
        # of this function, so the scratch as a whole cannot go yet. Releasing the inputs here roughly
        # halves the eval's tail footprint (request + train_fit are the majority on a fit-enabled
        # eval) and shrinks whatever an uncatchable kill in this window could orphan.
        scratch.drop_paths([os.path.join(scratch_dir, "request.npz"),
                            os.path.join(scratch_dir, "train_fit.npz")])

        status_path = os.path.join(scratch_dir, "status.json")
        if not os.path.exists(status_path):
            msg = "simulation runner timed out" if rc == -9 else "simulation runner crashed"
            return _default_response(ran=(rc != -9),
                                     message=f"{msg}: {stderr_tail}".strip())
        with open(status_path) as f:
            st = json.load(f)
        status = st.get("status")

        # The fit lifecycle, so a run where fit never executed is not bit-indistinguishable from one
        # where it did. `fitRequested` is the run FLAG (parent-side truth); the other three are what
        # the child actually observed. Before this existed the only witness was the incidental
        # non-null `trainRmse`, which is why a language-blind detector could starve every Julia fit
        # for 98 runs without leaving a trace. Computed BEFORE the status branches so a candidate
        # that violated the fit contract and then failed its rollout still says so.
        fit_state: dict[str, Any] = {
            "fitRequested": bool(req.get("fit", True)),
            "fitDefined": bool(st.get("fit_defined", False)),
            "fitStaged": bool(st.get("fit_staged", False)),
            "fitExecuted": bool(st.get("fit_executed", False)),
            # THE FIT EFFECT, beside the lifecycle (see py/autosim_eval/fit_witness.py). `fitExecuted`
            # only ever said the callable was invoked; `fitMutatedState` says whether invoking it
            # changed any module-level state — the only channel by which `fit` can reach `rollout`,
            # since its return value is stringified into findings and discarded. Tri-state: true /
            # false / null when the question was not settled. NEVER fold null to false: a false
            # "inert" would license re-executing the candidate without its fit and reporting a
            # differently-calibrated program under this run's label.
            "fitReturn": str(st.get("fit_return", "") or ""),
            "fitMutatedState": (None if st.get("fit_mutated_state") is None
                                else bool(st.get("fit_mutated_state"))),
            "fitStateDigestBefore": st.get("fit_state_digest_before") or None,
            "fitStateDigestAfter": st.get("fit_state_digest_after") or None,
            # The candidate's `parameters()` result, called by the child after every scored rollout,
            # re-bounded here because the child is untrusted; and the identity of the fitted windows.
            **fit_parameters.from_status(st),
            "fitIdentity": fit_identity,
        }
        violation = str(st.get("fit_contract_violation", "") or "")
        if violation:
            # Loud, and attached to the record — never a silent no-op. Same doctrine as
            # `_horizon_mismatch`, minus the refusal: the unfitted numbers are honest about a
            # DIFFERENT program, so they are labelled rather than discarded.
            sys.stderr.write(f"[eval] fit contract violation on "
                             f"{req.get('datasetId') or '?'!r}: {violation}\n")
            fit_state["fitContractViolation"] = violation

        if status == "compile_error":
            return _default_response(message=st.get("message", "simulation compile failed"), **fit_state)
        if status == "no_rollout":
            return _default_response(message=st.get("message", "simulation defines no rollout"), **fit_state)
        if status == "killed":  # a LARGE resource cap fired; message names the cap.
            return _default_response(ran=True, message=st.get("message", "killed by resource cap"), **fit_state)
        if status == "runtime_error":
            return _default_response(ran=True, message=st.get("message", "runtime error"), **fit_state)
        if status != "ok":
            return _default_response(ran=True, message=f"unexpected status: {status}", **fit_state)

        # 4. Score each split's predictions against the held-out targets (the
        #    gate is framework-side; the model never saw the targets).
        z = np.load(os.path.join(scratch_dir, "response.npz"), allow_pickle=False)
        counts = st.get("counts", {})
        rolled_by_split = {
            name: (_read_rolled(z, name, int(counts.get(name, len(samples)))), samples)
            for name, samples in by_split.items()
        }
        # Dataset-declared metric hook of an application dataset (`metric_hooks.py`), on the
        # VALIDATION rollouts only and before score_splits: the scorer gauge-centres, slices and
        # may clamp its working rollouts. Reported to the agent; read
        # by selection through the hook's `objective` when it defines one. Absent on other datasets.
        metric_profile = (_scoring_profile_for(req.get("datasetId")) or {}).get("metricHook")
        metric_reading: dict[str, Any] | None = None
        if metric_profile:
            from . import metric_hooks as _mh  # noqa: PLC0415
            metric_profile = _mh.request_profile(metric_profile, req)
        if metric_profile and "val" in rolled_by_split:
            from . import metric_hooks as _mh  # noqa: PLC0415
            metric_reading = _mh.evaluate(metric_profile, *rolled_by_split["val"], field_names)
        # Goal metrics of a run with a scientific goal (`goal_metrics.py`), on the validation
        # rollouts, before score_splits for the same reason. None without `AUTOSIM_INTERNAL_PROBLEM_ROOT`.
        from . import goal_metrics as _gm  # noqa: PLC0415
        goal_reading = (_gm.reading(req.get("datasetId"), *rolled_by_split["val"], req)
                        if "val" in rolled_by_split else None)

        # The dataset-declared scoring policy (static zero-region exclusion, derivable-channel
        # identities) goes to the seed's comparison harness with the request's options.
        result = score_splits(rolled_by_split, field_names,
                              feedback=bool(req.get("feedback", True)),
                              objective=str(req.get("objective", "rmse")),
                              n_scored_fields=req.get("nScoredFields"),
                              scoring_profile=_scoring_profile_for(req.get("datasetId")))
        resp = _to_response(result)
        if metric_profile or str(req.get("objective", "rmse")) == "application":
            from . import metric_hooks as _mh  # noqa: PLC0415
            _mh.apply_to_response(resp, req, metric_profile, metric_reading, rolled_by_split)
        _gm.apply_to_response(resp, goal_reading)
        # A failure of the metric worker itself (`metric_sandbox.py`) is reported apart from metric
        # notes: the control plane stops or rejects on it instead of ranking a sentinel.
        from . import metric_sandbox as _ms  # noqa: PLC0415
        worker_failure = _ms.failure_record(_mh_objective_metrics(metric_profile, req))
        if worker_failure:
            resp["metricWorkerFailure"] = worker_failure
        # The static read, with a `persistence` verdict kept only when the selection split's rollout
        # copies the observed frames (`code_genuineness.confirm_persistence`); the first scored split
        # stands in when the request has no validation split.
        from .code_genuineness import confirm_persistence  # noqa: PLC0415

        label_split = "val" if "val" in rolled_by_split else next(iter(rolled_by_split), None)
        if label_split is not None:
            code_genuineness = confirm_persistence(code_genuineness, *rolled_by_split[label_split])
        resp["codeGenuineness"] = code_genuineness  # genuine/persistence/unknown-julia/julia-decoupled
        resp["findings"] = st.get("findings", "")
        resp["staticContextDelivery"] = st.get("static_context_delivery", "absent")
        # Distinguishes "fit() reported nothing" from "fit() reported and we dropped it".
        resp["findingsTruncated"] = bool(st.get("findings_truncated", False))
        resp.update(fit_state)
        mismatch = _horizon_mismatch(req, resp)
        if mismatch is not None:
            sys.stderr.write(f"[eval] {mismatch}\n")
            return _default_response(ran=True, message=mismatch)
        # Never drop silently: PAST `_horizon_mismatch` (which catches requested-vs-delivered and
        # already handled SHIM_WITHOUT-style drops with a wiped, loud response), a still-SCORABLE result
        # that reports no positive rollout_horizon can only be a comparisonCode that dropped the field —
        # it would admit a sim with `admissionHorizon` unset (the seed-baked case `_horizon_mismatch`
        # can't see: no requested horizon to compare). Fail loud (contained by the parent eval try/except).
        _require_rollout_horizon(result)
        if draw is not None and not req.get("feedback", True):
            resp["testFrameOverlap"] = frame_overlap(draw, fit_h if "train" in by_split else 0)

        # STAGE the scored SELECTION-split rollout for replay-rendering, when the request
        # names a staging path (set by the loop ONLY on the selection eval). Stage unconditionally —
        # admission is TS-side, post-eval; the loop promotes-or-unlinks. Selection split = val>test>first,
        # matching score_splits. Non-fatal: a viewer aid must never fail an eval.
        dump_path = req.get("dumpRollout")
        if dump_path and resp.get("shapeOk"):
            sel = ("val" if "val" in rolled_by_split
                   else "test" if "test" in rolled_by_split
                   else next(iter(rolled_by_split), None))
            if sel:
                try:
                    from .rollout_artifact import stage_rollout_artifact  # noqa: PLC0415
                    sel_rolled, sel_samples = rolled_by_split[sel]
                    stage_rollout_artifact(dump_path, sel_rolled, sel_samples, req, resp, field_names,
                                           scoring_profile=_scoring_profile_for(req.get("datasetId")))
                except Exception as e:  # noqa: BLE001
                    sys.stderr.write(f"[eval] rollout artifact staging failed (non-fatal): "
                                     f"{type(e).__name__}: {e}\n")
        dump_train_path = req.get("dumpTrainRollout")
        if dump_train_path and resp.get("shapeOk") and "train" in rolled_by_split:
            try:
                from .rollout_artifact import stage_rollout_artifact  # noqa: PLC0415
                tr_rolled, tr_samples = rolled_by_split["train"]
                stage_rollout_artifact(
                    dump_train_path, tr_rolled, tr_samples, req, resp, field_names,
                    scoring_profile=_scoring_profile_for(req.get("datasetId")),
                )
            except Exception as e:  # noqa: BLE001
                sys.stderr.write(f"[eval] train rollout artifact staging failed (non-fatal): "
                                 f"{type(e).__name__}: {e}\n")
        return resp
    finally:
        # Deregisters as well as deletes, so the signal/atexit hooks do not carry a dead path.
        scratch.drop_eval_scratch(scratch_dir)
