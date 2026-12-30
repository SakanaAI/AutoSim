"""Eval-time rollout artifact: dump the SCORED trajectory so a render REPLAYS it instead
of re-simulating (which can re-fit on different data).

STAGE-THEN-PROMOTE: this writes a STAGING file unconditionally (admission is not knowable inside the
eval — `evaluateMc` runs TS-side, after `evaluate()` returns). The TS loop promotes the staged file
into the bundle iff admitted, else unlinks it. Parent-side only: `truth_i` is ground truth and must
never enter the agent workdir / eval sandbox (it doesn't — this runs in the trusted parent scorer,
after the child returned preds).

Invariants (load-bearing):
- **Lossy frames, fp32 decisions.** Frames are cast down (a VIEWER input — nothing may recompute a
  metric from them); the outlier `error_vmax` is computed in fp32 BEFORE the cast and recorded,
  because fp16's max finite is 65504 and a diverged `|error|` saturates to inf exactly where the
  outlier rule looks.
- **The frame dtype is fp16 by default and fp32 for a SOLVING candidate**, recorded in-band as
  `frame_dtype`. fp16 has ~3 decimal digits of mantissa, which puts a hard quantization floor at
  roughly 1e-5 of the field magnitude (measured at ~5e-6 on acoustic fields). A candidate
  whose true error is BELOW that floor cannot be corroborated visually at all: 99.3-99.6% of its
  cells come back bit-identical to truth, the error panel is pure quantization speckle, and an RMSE
  recomputed from the stored frames reads ~20x the scorer's own number. Storing fp32 for candidates at or below the solved bar costs 2x on the few frames
  anyone will look at closely and leaves every other candidate's bundle exactly as it was; an
  unconditional 2x on every candidate is not free.
- **Lengths are recorded, never inferred.** `finite_steps`/`blowup_step` per sample and
  `delivered_steps`/`requested_steps` are written down (the child already truncated to the finite
  prefix), not reconstructed from a lossy fp16 array.
- **`sample_ids` is pinned** so a replay draws the SAME samples that were scored (the renderer
  re-seeds otherwise).
- **Provenance is in-band + MEASURED** (`code_md5` from the actual runCode, not copied from the
  request meta): `simulation_id`, `code_md5`, `dataset_id`, `scorer` numbers carried, not re-derived.
"""

from __future__ import annotations

import hashlib
import os

import numpy as np

from . import metric_hooks as _metric_hooks

# How many samples to serialize for viz (the first N of the scored split, reproducible;
# `sample_ids` is recorded either way so the choice is legible).
VIZ_SAMPLES = 3
# Selection by input scalars: a list of leading-scalar prefixes, for example `[[2006, 9], [2006, 184]]`
# (calendar year and day of year of the initialization). Each prefix stages the first selection
# sample whose leading scalars equal it, in the listed order, so a display case keeps its identity
# when the split or its draw changes. A prefix without a match is skipped; the staged source indices
# are recorded as `sample_index`. The prefixes come from the dataset (`ProblemSpec.retained_cases`,
# the scoring profile's `retainedCases`); without them the first VIZ_SAMPLES samples are staged.


def _scalar_prefixes(scoring_profile: dict | None):
    """The retained-case prefixes of the dataset, or None."""
    prefixes = (scoring_profile or {}).get("retainedCases")
    if not prefixes:
        return None
    if not isinstance(prefixes, list) or not all(isinstance(p, list) and p for p in prefixes):
        raise ValueError("retainedCases must be a JSON list of non-empty lists of numbers")
    return prefixes


def _scalar_picks(sel_samples: list, n_samples: int, scoring_profile: dict | None = None):
    """Indices of the selection samples named by the retained-case prefixes, or None without any."""
    prefixes = _scalar_prefixes(scoring_profile)
    if prefixes is None:
        return None
    picked: list[int] = []
    for prefix in prefixes:
        want = np.asarray(prefix, dtype=np.float64).reshape(-1)
        for j, s in enumerate(sel_samples):
            have = np.asarray(s.get("scalars", []), dtype=np.float64).reshape(-1)
            if j not in picked and have.size >= want.size and np.array_equal(have[:want.size], want):
                picked.append(j)
                break
    return picked[:max(0, int(n_samples))]
_NULL = np.int64(-1)  # sentinel for a nullable int64 field (blowup_step, fit_horizon)


def _frame_dtype(req: dict, resp: dict):
    """Which precision to store `truth_i`/`pred_i` at.

    fp32 when this candidate SOLVED — i.e. its scorer-carried ``valRmse`` is at or below the
    threshold the loop passed down in ``dumpRolloutFp32Rmse``. That is deliberately the SAME number
    as the run's ``solvedRmse``, so "quotable enough to store precisely" and "solved" are one
    definition rather than two that can drift apart.

    The comparison is against the SCORER's carried value, never anything recomputed here. A missing
    or non-finite ``valRmse`` means nothing scored, which is not a solve — fp16, as before.
    """
    threshold = req.get("dumpRolloutFp32Rmse")
    if threshold is None:
        return np.float16
    val = resp.get("valRmse")
    try:
        if val is None or not np.isfinite(float(val)):
            return np.float16
        return np.float32 if float(val) <= float(threshold) else np.float16
    except (TypeError, ValueError):
        return np.float16


def _preds_2d(rec) -> np.ndarray:
    """The child stores preds as ``[k, 1, *field]`` (the scorer's shape); squeeze the singleton to
    ``[k, *field]`` for the viewer."""
    p = np.asarray(rec["preds"], dtype=np.float64)
    if p.ndim >= 2 and p.shape[1] == 1:
        p = p[:, 0]
    return p


def _prepare_pressure_for_view(
    pred: np.ndarray, truth: np.ndarray, field_names, mode: str,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Mask solids and remove any arbitrary pressure gauge before the fp16 cast."""
    names = [str(name).strip().lower() for name in (field_names or [])]
    pressure = [index for index, name in enumerate(names) if name in {"p", "pressure"}]
    if not pressure or pred.shape != truth.shape:
        return pred, truth, []
    mask_index = names.index("mask") if "mask" in names else None
    if mode == "absolute" and mask_index is None:
        return pred, truth, []
    pred_out, truth_out = pred.copy(), truth.copy()
    for field in pressure:
        if field >= truth.shape[-1]:
            continue
        for step in range(truth.shape[0]):
            fluid = np.ones(truth.shape[1:-1], dtype=bool)
            if mask_index is not None and mask_index < truth.shape[-1]:
                fluid = truth[step, ..., mask_index] <= 0.5
            pp, pt = pred[step, ..., field], truth[step, ..., field]
            if mode == "gauge":
                if not fluid.any():
                    continue
                pp = pp - float(np.mean(pp[fluid]))
                pt = pt - float(np.mean(pt[fluid]))
            pred_out[step, ..., field] = np.where(fluid, pp, 0.0)
            truth_out[step, ..., field] = np.where(fluid, pt, 0.0)
    aligned = [str(field_names[index]) for index in pressure] if mode == "gauge" else []
    return pred_out, truth_out, aligned


def _scored_curve_scope(t: np.ndarray, n_scored, exclude_zero: bool):
    """(channel count, live-cell mask or None) for the carried per-sample curve, following the
    scorer: the first `n_scored` channels, and, when the dataset excludes its static zero region,
    only the cells whose truth is not zero at every step in those channels. (None, None) when the
    run scores every channel of every cell, which keeps the all-field curve unchanged."""
    n_ch = int(t.shape[-1]) if t.ndim else 0
    n = int(n_scored) if n_scored else n_ch
    n = max(1, min(n, n_ch)) if n_ch else n_ch
    live = None
    if exclude_zero and t.ndim >= 3 and t.size:
        live = np.any(t[..., :n] != 0.0, axis=(0, -1))
        if live.all() or not live.any():
            live = None
    if n == n_ch and live is None:
        return None, None
    return n, live


def stage_rollout_artifact(path: str, sel_rolled: list, sel_samples: list, req: dict, resp: dict,
                           field_names=None, n_samples: int = VIZ_SAMPLES,
                           scoring_profile: dict | None = None) -> None:
    """Serialize the SELECTION eval's scored rollout + provenance to ``path`` (an npz). Called only
    when the request carries a staging path, only for the selection eval. Zero simulation compute —
    the arrays are already in the parent's memory. Raises on I/O error; the caller treats staging as
    non-fatal (a viewer aid must never fail an eval)."""
    by_scalars = _scalar_picks(sel_samples, n_samples, scoring_profile)
    picked = (by_scalars if by_scalars is not None
              else list(range(len(sel_rolled)))[:max(0, int(n_samples))])
    n = len(picked)
    frame_dtype = _frame_dtype(req, resp)
    arrays: dict[str, np.ndarray] = {}
    finite_steps, blowup, evmax_i, evmax_c_i, dts = [], [], [], [], []
    gauge_aligned_fields: list[str] = []
    # The runner reports the applied mode (null for a legacy gauge-only seed). Standalone
    # staging without a runner response can use the declared mode directly.
    pressure_mode = resp.get("pressureMode", (scoring_profile or {}).get("pressureMode")) or "gauge"
    for i in range(n):
        rec, s = sel_rolled[picked[i]], sel_samples[picked[i]]
        p = _preds_2d(rec)                 # [k, *field] fp64
        k = int(p.shape[0])
        t = np.asarray(s["data_out"], dtype=np.float64)[:k]  # matching truth frames
        p, t, aligned = _prepare_pressure_for_view(p, t, field_names, pressure_mode)
        gauge_aligned_fields = list(dict.fromkeys(gauge_aligned_fields + aligned))
        finite_steps.append(k)
        # Reroll provenance: the EXACT inputs the selection child fed `rollout()`, so an
        # eval-side re-execution can reproduce this scored rollout instead of re-drawing from a
        # SEPARATE loader (the driver-vs-loop bug: `animate.py`/`trajectory.py` re-derive a different
        # dt/scalars/window/scale and a marginally-stable solver then blows up — 0.043→1.68). Recorded
        # here because these already live in the parent's post-spatial-scale `sel_samples`.
        #  - data_in is a reroll INPUT, so it is fp32 (NOT fp16 like the viewer frames — a folded
        #    marginally-stable solver is CFL-sensitive to input precision; a lossy IC changes the roll).
        #  - dt / scalars are the per-sample values baked at `runner.py:_write_request` (dt at :289).
        # Defensive `.get`: a real access-code sample always carries these, but staging is a viewer aid
        # that must NEVER fail an eval — a malformed sample records an empty window rather than raising.
        if s.get("data_in") is not None:
            arrays[f"data_in_{i}"] = np.asarray(s["data_in"], dtype=np.float32)
        arrays[f"scalars_{i}"] = np.asarray(s.get("scalars", []), dtype=np.float64)
        dts.append(float(s.get("dt", 0.0)))
        blowup.append(np.int64(k) if not rec.get("finite", True) else _NULL)  # -1 == null
        err = np.abs(p - t)
        evmax_i.append(float(np.percentile(err, 99.5)) if err.size else 0.0)  # fp32 decision, pre-cast
        # PER-CHANNEL colour decisions, same rule, same pre-cast precision. The all-channel
        # `error_vmax` above is only meaningful when the channels share a magnitude: the single
        # layout draws ONE channel against it, so on multi-channel data it renders the small
        # channel black. Measured on an 11-channel dataset: the largest per-channel
        # error scale is 1411-1770x channel 0's, so every concentration |error| panel drew at ~1e-3 of
        # scale and read as "no error" — versus a ratio of exactly 1 on a 3-channel control,
        # which is why those panels were fine. The all-fields grid already normalizes per channel.
        evmax_c_i.append([float(np.percentile(err[..., c], 99.5)) for c in range(err.shape[-1])]
                         if err.size else [])
        # Per-SAMPLE per-step RMSE (fp32, all-field), so each replay panel's bold curve is a CARRIED
        # scorer-quality quantity — NOT recomputed from the fp16 frames (the "no metric from fp16"
        # rule, per-sample). The split-level `val_per_step_rmse` (below) is the val-average; a
        # per-sample panel needs this per-sample array or it mislabels the split curve as the sample's.
        # For an application dataset (`scopedCaseCurves` in its scoring profile), when the run scores
        # a channel prefix (`nScoredFields`) or the dataset excludes a static zero region, the curve
        # covers the same channels and cells as the scorer, and `per_step_scope` records which
        # channels it covers. Built-in datasets keep the all-field curve, so their retained artifacts
        # stay comparable with earlier runs.
        n_sc, live = (_scored_curve_scope(t, req.get("nScoredFields"),
                                          bool((scoring_profile or {}).get("excludeStaticZeroCells")))
                      if (scoring_profile or {}).get("scopedCaseCurves") else (None, None))
        hook_curve = _metric_hooks.case_curve(
            _metric_hooks.request_profile((scoring_profile or {}).get("metricHook"), req), p, t, s)
        if hook_curve is not None:
            # The application's own per-step curve (for example an error on observed nights only),
            # from the same float64 arrays the scorer used; NaN marks a step without a value.
            curve, definition = hook_curve
            arrays[f"val_per_step_rmse_{i}"] = np.asarray(curve, dtype=np.float64).reshape(-1).astype(np.float32)
            arrays["per_step_rmse_definition"] = np.array(definition)
        elif n_sc is None or not err.size:
            arrays[f"val_per_step_rmse_{i}"] = (
                np.sqrt(np.mean(err.reshape(k, -1) ** 2, axis=1)).astype(np.float32) if err.size
                else np.empty(0, dtype=np.float32))
        else:
            e = err[..., :n_sc]
            e = e[:, live, :] if live is not None else e.reshape(k, -1, n_sc)
            arrays[f"val_per_step_rmse_{i}"] = np.sqrt(np.mean(e.reshape(k, -1) ** 2, axis=1)).astype(np.float32)
            arrays["per_step_scope"] = np.int64(n_sc)
        with np.errstate(over="ignore"):  # a diverged frame saturating to inf in fp16 is BY DESIGN
            arrays[f"truth_{i}"] = t.astype(frame_dtype)
            arrays[f"pred_{i}"] = p.astype(frame_dtype)

    arrays["n_samples"] = np.int64(n)
    if by_scalars is not None:
        arrays["sample_index"] = np.asarray(picked, dtype=np.int64)
    # Schema version — a consumer gates on this to tell a REROLL-PROVENANCE-bearing bundle (v2:
    # data_in_i/scalars_i/dt/spatial_scale present, faithful reroll possible) from a pre-cf1236b one
    # (no version key ⇒ v1: replay-only; a live reroll there must show "params unverifiable"). Bump on
    # any schema-breaking change so the visualizer never guesses from key-presence.
    # v3 additionally guarantees gauge-aligned pressure VIEW frames before the fp16 cast. Raw fp32
    # data_in remains untouched for faithful reroll.
    # v4 adds `error_vmax_c` (per-channel colour scales, fp32 pre-cast), so a single-channel layout
    # can normalize its |error| panel per channel instead of against the all-channel max.
    # v5 makes the FRAME DTYPE variable (fp16 default, fp32 on a solving candidate) and records it as
    # `frame_dtype`. Bumped even though every reader already loads frames via `astype(float64)` and so
    # needs no decode change: a consumer must be able to tell "this artifact says fp16" from "this
    # artifact is old enough not to say", because those support different claims about the visual
    # evidence. On a v4-or-earlier artifact, absence of `frame_dtype` means float16.
    # v6 permits absolute pressure frames and records the convention for offline replay.
    arrays["artifact_version"] = np.int64(6)
    arrays["pressure_mode"] = np.array(pressure_mode)
    # The precision the VIEWER frames were actually stored at. Load-bearing for interpretation, not
    # for decoding: below roughly 1e-5 of the field magnitude an fp16 error panel is quantization
    # noise rather than model error, so a reader needs this before treating a rendered panel as
    # corroboration of a small RMSE.
    arrays["frame_dtype"] = np.array(np.dtype(frame_dtype).name)
    arrays["pressure_gauge_aligned_fields"] = np.array(gauge_aligned_fields, dtype=object)
    # The first-N of the scored split — pinned so a replay draws exactly these (not a re-seed).
    arrays["sample_ids"] = np.arange(n, dtype=np.int64)
    arrays["seed"] = np.int64(int(os.environ.get("AUTOSIM_INTERNAL_EVAL_SEED", "0") or 0))
    arrays["finite_steps"] = np.array(finite_steps, dtype=np.int64)
    arrays["blowup_step"] = np.array(blowup, dtype=np.int64)          # -1 == no blow-up (finite)
    arrays["error_vmax_i"] = np.array(evmax_i, dtype=np.float32)
    arrays["error_vmax"] = np.float32(max(evmax_i) if evmax_i else 0.0)
    # `[F]` — per channel, the max over samples of that channel's own pre-cast outlier decision. A
    # single-channel layout must scale by THIS, not by the all-channel max. Empty when no sample
    # produced frames; a consumer that finds it absent is reading a pre-v4 artifact.
    _evc = [row for row in evmax_c_i if row]
    arrays["error_vmax_c"] = (np.max(np.array(_evc, dtype=np.float32), axis=0) if _evc
                              else np.empty(0, dtype=np.float32))

    delivered = int(np.asarray(sel_samples[0]["data_out"]).shape[0]) if sel_samples else 0
    arrays["delivered_steps"] = np.int64(delivered)
    arrays["requested_steps"] = np.int64(int(req.get("rolloutHorizon") or delivered))
    fh = req.get("fitHorizon")
    arrays["fit_horizon"] = np.int64(int(fh)) if fh else _NULL
    # Reroll provenance (run-level): per-sample dt + the spatial scale the grid was rolled at.
    # A faithful reroll sources `rollout(data_in_i, scalars_i, dt[i], requested_steps)` from these so it
    # is byte-identical to the selection child; `spatial_scale` records the grid the data_in already
    # reflects (post `_apply_spatial_scale`), so the reroll must NOT re-scale it and a deeper reroll
    # loads matching-scale truth. Absent/1.0 = full resolution.
    arrays["dt"] = np.array(dts, dtype=np.float64)
    arrays["spatial_scale"] = np.float64(float(req.get("spatialScale") or 1.0))

    # In-band provenance — measured here, never trusted from the request meta.
    code = str(req.get("runCode", ""))
    arrays["simulation_id"] = np.array(str(req.get("simulationId", "")))
    arrays["code_md5"] = np.array(hashlib.md5(code.encode("utf-8")).hexdigest())  # noqa: S324 - provenance, not security
    arrays["dataset_id"] = np.array(str(req.get("datasetId", "")))
    arrays["language"] = np.array(str(req.get("language", "python")))
    fn = field_names or []
    arrays["field_names"] = np.array(list(fn), dtype=object) if fn else np.array([], dtype=object)
    arrays["n_channels"] = np.int64(int(np.asarray(sel_samples[0]["data_out"]).shape[-1]) if sel_samples else 0)
    # The scorer's number, CARRIED (never re-derived from the fp16 frames — that would be a fourth
    # re-derivation of "the score").
    vr = resp.get("valRmse")
    arrays["val_rmse"] = np.float64(vr if vr is not None else np.nan)
    # The scorer's PER-STEP RMSE (fp64), so the replay panel draws the curve from the SCORER's
    # numbers — not an fp16 recompute (visualizer's ask; keeps the "no metric from fp16" invariant
    # exact even for the visual curve). Empty when the scorer didn't emit a profile.
    psr = resp.get("valPerStepRmse")
    arrays["val_per_step_rmse"] = (np.asarray(psr, dtype=np.float64) if psr
                                   else np.empty(0, dtype=np.float64))
    cc = str(req.get("comparisonCode", ""))
    arrays["scorer_md5"] = np.array(hashlib.md5(cc.encode("utf-8")).hexdigest() if cc else "")  # noqa: S324

    # Atomic publish: savez_compressed(tmp) writes `tmp.npz`; rename it onto the caller's path so a
    # concurrent reader never sees a partial file (matters under the parallel executor).
    tmp = path + ".tmp"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp + ".npz", path)
