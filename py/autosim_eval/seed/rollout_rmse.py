"""Seed comparison harness: strict autoregressive rollout RMSE (target side).

This is the AutoSim evaluation logic, packaged as a
*self-contained KB instance* (the Python evaluation code creates the first KB
instances, it is not framework code). The generic data-plane runner exec()s this
source and calls ``score_splits``; it can be edited, versioned, and replaced from
the KB like any other analysis artifact.

The simulation OWNS the rollout: the sandboxed child calls the agent's
``rollout(initial_window, scalars, dt, n_steps) -> trajectory`` and emits the
predictions (target-free, so it is safe inside the sandbox; see
``simulation_runner._drive``). This harness is the TRUSTED PARENT half only —
``score_splits`` compares those predictions against the held-out targets and
computes the gate + per-split metrics. Samples are dicts:
    {"data_in": ndarray[T,LX,LY,F], "data_out": ndarray[R,LX,LY,F],
     "scalars": ndarray[S], "dt": float}
"""

from __future__ import annotations

import os

import numpy as np


# --- target-side half (trusted; owns the ground truth) -----------------------
#
# The simulation OWNS the rollout now: the sandboxed child calls the agent's
# `rollout(initial_window, scalars, dt, n_steps)` and produces the predictions
# (see simulation_runner._drive). This harness keeps only the target-side scoring,
# which runs in the trusted parent.

def _per_channel_step_rmse(squared, valid):
    """Per-channel RMSE of ONE step's squared error, as a length-F float array.

    The pooled scalar reduces `squared` over space AND channels; this reduces over space only,
    keeping the channel (last) axis. `valid` is the same-shaped per-cell scored mask or None; a
    channel with no valid cell reads NaN, exactly as the pooled value does for an empty mask.
    Vectorized on purpose — one masked pass, not a Python loop over channels — so the per-channel
    read costs a constant multiple of an already-taken pass, not F re-scans.
    """
    ax = tuple(range(squared.ndim - 1))
    if valid is None:
        return np.sqrt(np.mean(squared, axis=ax))
    cnt = np.sum(valid, axis=ax)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.sqrt(np.sum(np.where(valid, squared, 0.0), axis=ax) / cnt)
    return np.where(cnt > 0, out, np.nan)


def _score_split(rolled, samples, valid_masks=None):
    """Mean per-sample mean-over-steps RMSE against targets; track worst step-0.

    Mirrors the original ``_mean_rollout``: any wrong-shape sample is fatal
    (returns shape_ok=False); a non-finite sample contributes its finite leading
    steps and is flagged. Also returns the per-step RMSE profile (mean over samples
    at each rollout step) so rollout quality can be read across horizons (t+1, t+4,
    t+8, T) instead of only as a single horizon-averaged scalar.
    Returns (shape_ok, finite, mean_rmse, per_step_profile, worst, per_channel).

    ``per_channel`` is the SAME quantity decomposed over the scored channel axis: identical
    reduction ORDER (RMS over space → mean over steps → mean over samples, non-finite → 1e6), with
    the channel axis held out of the first reduction instead of folded into it. It is a length-F
    list (F = the scored channel count after `_slice_scored_fields`), positionally aligned with the
    scored channel prefix, and the caller labels it by NAME. A pooled RMSE cannot distinguish a
    uniformly-mediocre candidate from one that beats a persistence oracle on the structured channel
    while running ~2x worse than one on the quiet channel; this is the reading that can.

    The pooled arithmetic above is untouched — this accumulates alongside it and shares no
    intermediate, so `mean` stays bit-for-bit what it was.
    """
    finite_all = True
    totals = []
    worst = (-1.0, None, None)
    step_acc = None  # per-step error sum across samples (non-finite → 1e6, like the scalar)
    step_cnt = None
    ch_totals = None  # per-channel per-sample RMSEs, accumulated exactly as `totals` is
    if valid_masks is None:
        valid_masks = [None] * len(samples)
    for rec, s, valid_mask in zip(rolled, samples, valid_masks):
        data_out = np.asarray(s["data_out"], dtype=np.float64)
        expected = data_out.shape[1:]
        preds = np.asarray(rec["preds"], dtype=np.float64)
        # Re-validate shape parent-side: a correctly-shaped step is (1,)+expected.
        if not rec["shape_ok"] or (preds.ndim and preds.shape[1:] != (1,) + expected):
            return False, False, None, [], worst, None
        finite_all = finite_all and bool(rec["finite"])
        k = preds.shape[0]
        per_step = []
        ch_per_step = []
        for j in range(k):
            squared = (preds[j] - data_out[j:j + 1]) ** 2
            if valid_mask is not None:
                valid = np.asarray(valid_mask[j:j + 1], dtype=bool)
                value = float(np.sqrt(np.mean(squared[valid]))) if valid.any() else float("nan")
            else:
                valid = None
                value = float(np.sqrt(np.mean(squared)))
            per_step.append(value)
            ch_per_step.append(_per_channel_step_rmse(squared, valid))
        sample_rmse = float(np.mean(per_step)) if per_step else float("nan")
        totals.append(sample_rmse if np.isfinite(sample_rmse) else 1e6)
        if ch_per_step:
            ch_sample = np.mean(np.stack(ch_per_step, axis=0), axis=0)
            ch_sample = np.where(np.isfinite(ch_sample), ch_sample, 1e6)
            if ch_totals is None:
                ch_totals = []
            if not ch_totals or ch_sample.shape == ch_totals[0].shape:
                ch_totals.append(ch_sample)
        if step_acc is None:
            step_acc = [0.0] * k
            step_cnt = [0] * k
        for j in range(min(k, len(step_acc))):
            v = per_step[j]
            step_acc[j] += v if np.isfinite(v) else 1e6
            step_cnt[j] += 1
        if k >= 1 and np.isfinite(per_step[0]) and per_step[0] > worst[0]:
            worst = (per_step[0], preds[0].copy(), data_out[0:1].copy())
    mean = float(np.mean(totals)) if totals else None
    profile = ([step_acc[j] / step_cnt[j] for j in range(len(step_acc))]
               if step_acc else [])
    per_channel = ([float(v) for v in np.mean(np.stack(ch_totals, axis=0), axis=0)]
                   if ch_totals else None)
    return True, finite_all, mean, profile, worst, per_channel


def _clip_rolled(rolled, samples, m=1.0):
    """Output-side divergence clamp — applied UNIFORMLY to every rolled trajectory
    (baselines AND agent sims), so a diverging rollout saturates to a bounded-large
    error instead of inf / 1e55 overflow (which is meaningless in the results table).

    Clips each predicted frame per-field to the ground-truth range +/- m*range;
    non-finite -> the upper bound. Applied POST-HOC on the returned trajectory (never
    in-loop), so it cannot artificially stabilise a rollout mid-integration — the only
    way the baseline + agent numbers match (the agent owns its internal time loop).
    Mutates `rolled` in place. Returns the COUNT of trajectories that were clamped
    (had any non-finite / out-of-range value) — cap-AND-count: an unstable method that
    blows up on some trajectories stays visible as a divergence rate, not silently
    rescued. (rmse@T makes the clamp mandatory: a full-length symbolic rollout overflows
    far worse than at t=16.)"""
    n_clamped = 0
    for rec, s in zip(rolled, samples):
        preds = rec.get("preds")
        if preds is None:
            continue
        p = np.asarray(preds, dtype=np.float64)
        if p.ndim < 1 or p.size == 0:
            continue
        do = np.asarray(s["data_out"], dtype=np.float64)
        F = do.shape[-1]
        q = p.reshape(p.shape[0], -1, F)
        touched = False
        for c in range(F):
            lo = float(np.min(do[..., c])); hi = float(np.max(do[..., c]))
            rng = (hi - lo) or abs(hi) or 1.0
            lo_c, hi_c = lo - m * rng, hi + m * rng
            ch = q[..., c]
            new = np.clip(np.where(np.isfinite(ch), ch, hi_c), lo_c, hi_c)
            if not touched and not np.array_equal(new, ch):
                touched = True
            q[..., c] = new
        rec["preds"] = q.reshape(p.shape)
        n_clamped += int(touched)
    return n_clamped


def _sigma_clim(samples, w=16):
    """Climatology std of the ground truth over the terminal window (per-field, meaned).
    Emitted alongside rmse@T so terminal error is normalizable across probes (raw
    terminal RMSE mixes error@16 on short probes with error@T on long ones — not
    poolable). None if no samples."""
    vals = []
    for s in samples:
        do = np.asarray(s["data_out"], dtype=np.float64)
        if do.ndim < 1 or do.shape[0] == 0:
            continue
        a = max(0, do.shape[0] - w)
        for c in range(do.shape[-1]):
            vals.append(float(np.std(do[a:, ..., c])))
    return float(np.mean(vals)) if vals else None


def _tail(rolled, samples, w):
    """Window the rollout + targets to the last w steps (for terminal-window facets —
    the dynamics facet needs >=2 frames, so it can't be a single terminal frame)."""
    tr, ts = [], []
    for rec, s in zip(rolled, samples):
        p = np.asarray(rec.get("preds"), dtype=np.float64)
        do = np.asarray(s["data_out"], dtype=np.float64)
        k = min(p.shape[0], do.shape[0]) if p.ndim else 0
        a = max(0, k - w)
        tr.append({**rec, "preds": p[a:k]})
        ts.append({**s, "data_out": do[a:k]})
    return tr, ts


def _error_trace(pred0, truth0):
    """Minimal, systematic error summary (localization fraction in worst 5%)."""
    if pred0 is None or truth0 is None:
        return {"summary": "", "localization": {}, "spectral": {}, "perField": {},
                "worstStep0Rmse": None}
    p = np.asarray(pred0, dtype=np.float64)[0]
    t = np.asarray(truth0, dtype=np.float64)[0]
    sq = np.sum((p - t) ** 2, axis=-1).ravel()
    total = float(np.sum(sq))
    if total > 0:
        k = max(1, int(0.05 * sq.size))
        top = float(np.sum(np.sort(sq)[-k:]))
        frac = top / total
    else:
        frac = 0.0
    summary = (
        "error concentrated in a few cells (structured)" if frac > 0.25
        else "error spread across the field (diffuse)"
    )
    return {"summary": summary, "localization": {"worst5pctFraction": frac},
            "spectral": {}, "perField": {}, "worstStep0Rmse": None}


#: Truth-energy floor for the RELATIVE band report, as a fraction of the total true band energy of
#: the channel (or of the pooled field set, for the pooled row). Below it a band holds round-off
#: rather than field, and `error energy / truth energy` there is a ratio between two round-off
#: numbers — so it is reported as `None`, never as a value.
#:
#: The floor is not cosmetic. Measured on rollout artifacts of one dataset, which are stored
#: float16: quantization ALONE inflated the high-|k| band energy of an otherwise smooth field by up
#: to ~7e7x against the same field in float32. An inflation of that size lifts a genuinely empty band
#: above any fixed floor and makes it report a confident, meaningless ratio. Two things keep that out
#: of this report: the eval path measures the parent's float32/float64 truth and never the artifact,
#: and this floor drops the bands the field does not occupy. 1e-8 sits far above float32 round-off
#: (~4e-15 of total energy) and far below any band a field actually occupies.
_BAND_TRUTH_ENERGY_FLOOR = 1e-8

#: Radial split for the "high wavenumber" clause, in units of the axis Nyquist.
_HIGH_K_NYQUIST = 0.5


def _band_power_law(relative, nb):
    """Log-log fit of the RELATIVE band error against `|k|`: `error ∝ |k|^exponent`, with an R².

    The same shape of statement the harness already makes on the TIME axis (`valErrorGrowthExponent`
    and its R²), which is populated on essentially every scored attempt and demonstrably read. It is
    emitted HERE, in the scored feedback, rather than only in an observation tool, because nothing
    guarantees an agent invokes a tool while the eval surface is delivered every iteration.

    The RELATIVE array, not the absolute one: the absolute per-band share falls off with the energy
    spectrum whatever the candidate does, so its slope mostly measures the DATA. Bands the truth does
    not occupy are excluded rather than zero-filled — a zero would pull the slope toward "perfect at
    small scales", which is the reading the null exists to prevent. Fewer than three measurable bands
    returns None: an unfittable curve must not be represented by a fitted one.

    ONE READING of the curve, not a claim that the curve is a power law. `r2` is what says whether
    the reading holds, and a poor `r2` is a result.
    """
    centres, values = [], []
    for b in range(nb):
        value = relative[b]
        if value is None or not np.isfinite(value) or value <= 0:
            continue
        centres.append((b + 0.5) / nb)
        values.append(value)
    if len(centres) < 3:
        return None
    x = np.log(np.array(centres))
    y = np.log(np.array(values))
    dx = x - x.mean()
    dy = y - y.mean()
    sxx = float(dx @ dx)
    if sxx <= 0:
        return None
    sxy = float(dx @ dy)
    syy = float(dy @ dy)
    slope = sxy / sxx
    return {
        "exponent": float(slope),
        # A perfectly flat curve is an exact fit (slope 0), so R² is 1 by construction rather than
        # 0/0 — the same convention the time-axis fitter uses.
        "r2": float((sxy * sxy) / (sxx * syy)) if syy > 0 else 1.0,
        "bands": len(centres),
        "kUnits": "band centre as a fraction of the axis Nyquist",
    }


def _relative_band_error(band_err, band_tru, hi_err, hi_tru, names, nb):
    """`sqrt(error energy / the truth's OWN energy)` per radial band — pooled and per channel.

    Returns `(pooled, per_field, truth_energy_fraction, negligible_bands, high_k_relative)`. A band
    whose truth energy is under `_BAND_TRUTH_ENERGY_FLOOR` of its total is `None` in every row it
    appears in: the quantity is a ratio of round-off there, and a number would be read as a
    measurement. The per-channel floor is taken against that CHANNEL's own total, so a quiet channel
    beside a loud one is judged on its own spectrum rather than on the pooled one.
    """
    empty = ([None] * nb, {}, [0.0] * nb, [], None)
    if band_err is None or band_tru is None:
        return empty
    total = float(band_tru.sum())
    if not np.isfinite(total) or total <= 0:
        return empty

    pooled_err = band_err.sum(axis=1)
    pooled_tru = band_tru.sum(axis=1)
    truth_frac = [float(pooled_tru[b] / total) for b in range(nb)]
    pooled, negligible = [], []
    for b in range(nb):
        if pooled_tru[b] > _BAND_TRUTH_ENERGY_FLOOR * total:
            pooled.append(float(np.sqrt(pooled_err[b] / pooled_tru[b])))
        else:
            pooled.append(None)
            negligible.append(b)

    per_field = {}
    for c in range(band_tru.shape[1]):
        name = names[c] if c < len(names) else f"f{c}"
        ctotal = float(band_tru[:, c].sum())
        row = []
        for b in range(nb):
            et = float(band_tru[b, c])
            row.append(float(np.sqrt(band_err[b, c] / et))
                       if ctotal > 0 and et > _BAND_TRUTH_ENERGY_FLOOR * ctotal else None)
        per_field[name] = row

    hi_rel = (float(np.sqrt(hi_err / hi_tru))
              if hi_tru > _BAND_TRUTH_ENERGY_FLOOR * total else None)
    return pooled, per_field, truth_frac, negligible, hi_rel


def _diagnostics(rolled, samples, field_names=None):
    """Physics-aware feedback: per-field / spectral / conservation /
    stability diagnostics from a split's rollout, to tell the agent WHAT it is
    getting wrong (not just a scalar). Computed on the feedback (train) split.

    The band-resolved spectral report is emitted under BOTH normalizations, and the plain-language
    summary is forbidden from claiming cleanliness from the absolute one alone.

    `bands` (unchanged, kept so older traces stay comparable) is each band's share of the ERROR's own
    energy. That number is dominated by wherever the energy is, which on a saturated attractor is the
    box scale — so it reads ~0 at high |k| essentially always. Measured over 12 runs of one
    dataset: 228 of 240 scored attempts were told "0%" or "1%" of the error was at high
    wavenumbers, while the same rollouts' error energy relative to the TRUTH's own band energy rose
    to order unity over exactly those bands (absolute share falling 5191x while the relative reading
    rose 5.6x, median). Both readings are true; only one of them was shown, and the operator order
    those runs were missing is a small-scale property.

    So `bandsRelative` = sqrt(error energy / the truth's OWN energy in that band) is reported beside
    it, per channel as well as pooled — a field-averaged spectral check hides a per-channel breach
    whenever the channels differ in scale — with `None` wherever the truth's band energy is at the
    round-off floor (`_BAND_TRUTH_ENERGY_FLOOR`). sqrt(2) is the value a prediction fully
    decorrelated from the truth inside a band takes, which is what makes the axis readable.
    """
    F = int(np.asarray(samples[0]["data_out"]).shape[-1]) if samples else 0
    names = (field_names or [])[:F] + [f"f{i}" for i in range(len(field_names or []), F)]
    sq = np.zeros(F)          # summed squared error per field
    cnt = np.zeros(F)
    drift = np.zeros(F)       # |mean(pred)-mean(truth)| accumulator (conservation)
    drift_n = 0
    hi_e = 0.0               # spectral error energy fraction at high wavenumbers
    NB = 8                   # radial wavenumber bands for the spectral breakdown
    band_e = np.zeros(NB)    # accumulated per-band error energy fraction
    stab = 1.0               # max |pred|/|truth| over steps (blow-up detector)
    # ABSOLUTE energies for the relative report, [NB, F], summed over samples: the error's and the
    # truth's own, measured on the same frame, the same bands and the same FFT.
    band_err_abs = band_tru_abs = None
    hi_err_abs = 0.0
    hi_tru_abs = 0.0
    n_spec = 0
    for rec, s in zip(rolled, samples):
        preds = np.asarray(rec.get("preds"), dtype=np.float64)
        if preds.ndim < 3 or preds.shape[0] == 0:
            continue
        truth = np.asarray(s["data_out"], dtype=np.float64)
        if truth.ndim != preds.ndim - 1 or truth.shape[1:] != preds.shape[2:]:
            continue
        k = min(preds.shape[0], truth.shape[0])
        if k == 0:
            continue
        spatial_axes = tuple(range(preds.ndim - 3))
        for t in range(k):
            p = preds[t, 0]            # [*spatial, F]
            g = truth[t]               # [*spatial, F]
            d = p - g
            if spatial_axes:
                sq += np.sum(d * d, axis=spatial_axes)
                cnt += d[..., 0].size
                drift += np.abs(p.mean(axis=spatial_axes) - g.mean(axis=spatial_axes))
            else:
                sq += d * d
                cnt += 1
                drift += np.abs(p - g)
            drift_n += 1
            gmax = np.max(np.abs(g)) + 1e-12
            stab = max(stab, float(np.max(np.abs(p)) / gmax))
        # spectral split on the worst (step-0) frame of this sample (1D, 2D, and 3D spatial grids)
        d0 = (preds[0, 0] - truth[0])
        t0 = truth[0]
        if preds.ndim == 5:
            spec = np.abs(np.fft.fftshift(np.fft.fft2(d0, axes=(0, 1)), axes=(0, 1))) ** 2
            # The truth's OWN spectrum, on the identical frame/axes/shift, is the denominator of the
            # relative reading. Taken here rather than from any stored artifact: the parent's truth is
            # float32/float64, and a float16 surface would inflate exactly the bands this report masks.
            spec_t = np.abs(np.fft.fftshift(np.fft.fft2(t0, axes=(0, 1)), axes=(0, 1))) ** 2
            H, W = spec.shape[:2]
            yy, xx = np.ogrid[:H, :W]
            r = np.sqrt(((yy - H / 2) / (H / 2)) ** 2 + ((xx - W / 2) / (W / 2)) ** 2)
        elif preds.ndim in (4, 6) and all(sz >= 2 for sz in d0.shape[:-1]):
            spec = np.abs(np.fft.fftshift(np.fft.fftn(d0, axes=spatial_axes), axes=spatial_axes)) ** 2
            spec_t = np.abs(np.fft.fftshift(np.fft.fftn(t0, axes=spatial_axes), axes=spatial_axes)) ** 2
            spatial_shape = spec.shape[:-1]
            grids = np.ogrid[tuple(slice(0, sz) for sz in spatial_shape)]
            if not isinstance(grids, (list, tuple)):
                grids = (grids,)
            r = np.sqrt(sum(((g - sz / 2) / (sz / 2)) ** 2 for g, sz in zip(grids, spatial_shape)))
        else:
            continue
        n_spec += 1
        tot = float(spec.sum()) + 1e-12
        hi = r > _HIGH_K_NYQUIST
        hi_e += float(spec[hi].sum()) / tot
        hi_err_abs += float(spec[hi].sum())
        hi_tru_abs += float(spec_t[hi].sum())
        rb = np.clip((r * NB).astype(int), 0, NB - 1)  # radial wavenumber band per pixel
        if band_err_abs is None:
            band_err_abs = np.zeros((NB, spec.shape[-1]))
            band_tru_abs = np.zeros((NB, spec.shape[-1]))
        for b in range(NB):
            mask = rb == b
            band_e[b] += float(spec[mask].sum()) / tot
            band_err_abs[b] += spec[mask].sum(axis=0)
            band_tru_abs[b] += spec_t[mask].sum(axis=0)

    per_field = {names[f]: float(np.sqrt(sq[f] / cnt[f])) for f in range(F) if cnt[f] > 0}
    conservation = {names[f]: float(drift[f] / max(drift_n, 1)) for f in range(F)}
    n = max(n_spec, 1)
    hi_frac = hi_e / n
    bands = [float(band_e[b] / n) for b in range(NB)]  # error energy fraction, low k → high k
    rel_bands, rel_per_field, truth_frac, negligible, hi_rel = _relative_band_error(
        band_err_abs, band_tru_abs, hi_err_abs, hi_tru_abs, names, NB,
    )
    worst = max(per_field, key=per_field.get) if per_field else None
    parts = []
    if worst:
        parts.append(f"worst field: {worst} (rmse {per_field[worst]:.3g})")
    # The high-|k| clause reports BOTH normalizations, and says so explicitly when the relative one
    # is undefined. It must never read as "clean up there" off an energy-weighted numerator alone.
    if n_spec > 0:
        own = f"{hi_frac*100:.0f}% of the error's OWN energy is above {_HIGH_K_NYQUIST:g} Nyquist"
        if hi_rel is None:
            parts.append(
                f"{own}, but the truth holds less than {_BAND_TRUTH_ENERGY_FLOOR:g} of its energy there, "
                f"so the relative reading is undefined — this is NOT a clean-at-high-k finding")
        else:
            # The "missing small-scale structure" verdict hangs off the RELATIVE reading, not the
            # absolute share. A candidate can hold most of its (tiny) error above the split and still
            # reproduce the truth's small-scale content to 8 digits — the old clause called that
            # "missing small-scale structure" purely because the error it did have sat up there.
            parts.append(
                f"{own}, and relative to the truth's own energy there it is {hi_rel:.3g}x "
                f"(1.41 = fully decorrelated)"
                f"{' — missing small-scale structure' if hi_rel > 1.0 else ''}")
    measured = [(b, v) for b, v in enumerate(rel_bands) if v is not None]
    if measured:
        wb, wv = max(measured, key=lambda item: item[1])
        parts.append(
            f"relative band error peaks at {wv:.3g}x in band {wb}/{NB} "
            f"(|k| {wb / NB:.2f}-{(wb + 1) / NB:.2f} Nyquist)")
    band_fit = _band_power_law(rel_bands, NB)
    if band_fit:
        parts.append(
            f"relative band error scales as |k|^{band_fit['exponent']:.2f} "
            f"(R2 {band_fit['r2']:.3f} over {band_fit['bands']} bands; one reading of the curve, "
            f"a low R2 means it is not a power law)")
    if stab > 5:
        parts.append(f"UNSTABLE: |pred| grows to {stab:.1f}x truth over the rollout")
    md = max(conservation.values()) if conservation else 0.0
    if md > 1e-3:
        parts.append(f"field-mean drifts up to {md:.3g}/step (non-conservative)")
    return {
        "summary": "; ".join(parts),
        "perField": per_field,
        "spectral": {
            "highWavenumberErrorFrac": hi_frac,
            "bands": bands,
            # The SECOND normalization, per the docstring: error energy over the truth's own band
            # energy, `None` where the truth's band is at the round-off floor.
            "bandsRelative": rel_bands,
            "bandsRelativePerField": rel_per_field,
            "bandsTruthEnergyFrac": truth_frac,
            "negligibleTruthBands": negligible,
            # Band b spans |k| in [b/NB, (b+1)/NB] x the axis Nyquist; the last band is open-ended
            # (the corners of the shifted grid reach sqrt(2) Nyquist).
            "bandEdgesNyquist": [b / NB for b in range(NB + 1)],
            "highWavenumberRelativeError": hi_rel,
            "relativeFloor": _BAND_TRUTH_ENERGY_FLOOR,
            # The power-law reading on the WAVENUMBER axis, delivered on the scored surface
            # rather than only from an observation tool an agent may never invoke.
            "bandPowerLaw": band_fit,
        },
        "conservation": conservation,
        "stability": stab,
    }


def _variance_penalty(rolled, samples):
    """Anti-homogenization facet (`stat`): mean per-field |1 - var(pred)/var(truth)|
    over the selection rollout. ~0 when dispersion matches; →1 when the field collapses to its
    mean (the RMSE-minimizing cheat). None if no finite preds. Computed parent-side on val."""
    P, T = [], []
    for rec, s in zip(rolled, samples):
        if not rec.get("finite", True):
            continue
        do = np.asarray(s["data_out"], dtype=np.float64)
        p = np.asarray(rec["preds"], dtype=np.float64)
        k = min(p.shape[0], do.shape[0])
        if k == 0:
            continue
        P.append(p[:k].reshape(k, *do.shape[1:]))
        T.append(do[:k])
    if not P:
        return None
    P = np.concatenate(P)
    T = np.concatenate(T)
    pen = []
    for f in range(P.shape[-1]):
        vt = float(np.var(T[..., f]))
        if vt > 0:
            pen.append(abs(1.0 - float(np.var(P[..., f])) / vt))
    return float(np.mean(pen)) if pen else None


#: Negligible-band threshold, as a fraction of that CHANNEL's total true band energy. A radial band
#: holding this little on BOTH sides is round-off, not physics, and a ratio between two round-off
#: numbers is noise — so such a band is dropped from the mean rather than allowed to report a
#: full-scale disagreement. A band negligible in the TRUTH but not in the prediction is kept: that is
#: excess high-k energy, the exact failure the facet must report.
_SPECTRAL_ENERGY_FLOOR = 1e-8


def _spectral_band_energy(rolled, samples, nb=8):
    """Radial band energy spectra `(E_pred, E_true)`, each `[nb, F]`, summed over the finite
    rollout. Generalizes over the SPATIAL axes: 2D ([steps,H,W,F]) and 3D ([steps,X,Y,Z,F]) both
    work (radial E(k) from an N-D FFT). `(None, None)` for <2 spatial dims or no finite records.

    Split out of `_spectral_penalty` so the bounded facet and the retained unbounded one are two
    readings of ONE FFT pass, never two rollouts or two spectra that could drift apart."""
    Ep = Et = rb = sp_axes = None
    for rec, s in zip(rolled, samples):
        if not rec.get("finite", True):
            continue
        do = np.asarray(s["data_out"], dtype=np.float64)
        p = np.asarray(rec["preds"], dtype=np.float64)
        k = min(p.shape[0], do.shape[0])
        if k == 0:
            continue
        P = p[:k].reshape(k, *do.shape[1:])
        T = do[:k]
        if P.ndim < 4:  # need >= 2 spatial dims: [steps, *spatial(>=2), F]
            return None, None
        spatial = P.shape[1:-1]
        F = P.shape[-1]
        if Ep is None:
            Ep = np.zeros((nb, F))
            Et = np.zeros((nb, F))
            sp_axes = tuple(range(1, 1 + len(spatial)))  # FFT/space axes (skip steps + channel)
            mesh = np.meshgrid(*[(np.arange(n) - n / 2) / n for n in spatial], indexing="ij")
            r = np.sqrt(sum(m ** 2 for m in mesh))       # radial wavenumber per spatial cell
            rb = np.clip((r * nb).astype(int), 0, nb - 1)
        for arr, E in ((P, Ep), (T, Et)):
            for c in range(F):
                sp = np.abs(np.fft.fftn(arr[..., c], axes=sp_axes)) ** 2
                sp = np.fft.fftshift(sp, axes=sp_axes).mean(axis=0)  # [*spatial], avg over steps
                for b in range(nb):
                    E[b, c] += float(sp[rb == b].sum())
    if Ep is None:
        return None, None
    return Ep, Et


def _spectral_penalty(rolled, samples, nb=8, _spectra=None):
    """Anti-shrink facet (`spectral`): mean over radial bands × fields of
    `1 - min(r, 1/r)` where `r = E_pred(band)/E_true(band)`, using the ABSOLUTE energy spectrum
    E(k) (not the error-energy fraction). →1 in bands whose energy collapses — the high-k tell of a
    homogenizer/MMSE-shrink. None for <2 spatial dims.

    BOUNDED IN BOTH DIRECTIONS, which the original `|1 - r|` was not. That form is bounded by 1 for
    `r <= 1` (the collapse it was designed to detect) and UNBOUNDED for `r > 1` (excess energy), so a
    high-k band where the truth holds almost nothing and the candidate injects a lot returned an
    arbitrarily large number. Measured on an 11-channel tensor dataset: recorded facet values of 3.15e8 and
    1.72e10 on two runs of comparable fidelity — the 55x gap said WHICH nematic-tensor channels were
    tripped (E_true ~ 0 in band 3), not how unphysical either run was, and one unbounded cell out of
    ~88 set the mean. As a MAP-Elites behaviour axis and a `structure`-objective term, that is not a
    comparable coordinate.

    `1 - min(r, 1/r)` is `1 - exp(-|log r|)`: symmetric in the log-ratio, in [0, 1), and — this is the
    load-bearing property — **identical to `|1 - r|` for every cell with `r <= 1`**, so per-cell value
    and ordering are preserved exactly in the collapse regime the facet was designed for. Only the
    excess-energy direction changes, from unbounded to a saturating [0, 1).

    The only other difference from the old facet is which cells are averaged: a band negligible in
    BOTH truth and prediction (`_SPECTRAL_ENERGY_FLOOR`) is dropped rather than allowed to report a
    ratio between two round-off numbers. A band negligible in the truth alone is KEPT — that is the
    excess-high-k signal.

    The pre-existing unbounded value is still emitted, as `val_spectral_penalty_unbounded`
    (`_spectral_penalty_unbounded`), so traces written before and after this change stay comparable.
    `_spectra` lets a caller pass an already-computed `(Ep, Et)` instead of re-running the FFT."""
    Ep, Et = _spectral_band_energy(rolled, samples, nb) if _spectra is None else _spectra
    if Ep is None:
        return None
    pen = []
    for c in range(Ep.shape[1]):
        floor = _SPECTRAL_ENERGY_FLOOR * float(Et[:, c].sum())
        for b in range(Ep.shape[0]):
            et, ep = float(Et[b, c]), float(Ep[b, c])
            if et <= 0 or max(et, ep) < floor:
                continue
            r = ep / et
            pen.append(1.0 - min(r, 1.0 / r) if r > 0 else 1.0)
    return float(np.mean(pen)) if pen else None


def _spectral_penalty_unbounded(rolled, samples, nb=8, _spectra=None):
    """The PRE-2026-07 spectral facet, byte-for-byte: `mean |1 - E_pred/E_true|` over cells with
    `E_true > 0`, unnormalized and unclipped. Retained ONLY so a trace written after the bounded
    facet landed can still be compared against one written before it. Never read by selection, the
    gate, or the MAP-Elites axis — see `_spectral_penalty` for why its magnitudes are not
    interpretable across runs."""
    Ep, Et = _spectral_band_energy(rolled, samples, nb) if _spectra is None else _spectra
    if Ep is None:
        return None
    pen = [abs(1.0 - Ep[b, c] / Et[b, c])
           for b in range(Ep.shape[0]) for c in range(Ep.shape[1]) if Et[b, c] > 0]
    return float(np.mean(pen)) if pen else None


def _fluctuation_energy(arr):
    """Per-channel FLUCTUATION energy of `[steps, *spatial, F]`: the mean over steps of the spatial
    variance about that step's own spatial mean. Returns `[F]`.

    Fluctuation, not raw `mean(x**2)`: a channel with a large uniform offset (a pressure gauge, a
    background concentration) would otherwise report near-perfect energy agreement while carrying
    none of the truth's structure."""
    flat = np.asarray(arr, dtype=np.float64).reshape(arr.shape[0], -1, arr.shape[-1])
    return ((flat - flat.mean(axis=1, keepdims=True)) ** 2).mean(axis=(0, 1))


def _energy_fraction(rolled, samples):
    """Reported-only amplitude facet: PREDICTED / TRUE fluctuation energy over the scored window.

    Returns `(mean_over_channels, min_over_channels, per_channel_list)`, or `(None, None, None)` when
    no finite record has any channel with non-zero true fluctuation energy.

    RMSE alone does not expose an amplitude deficit, and the deficit can be the dominant error. Six of
    seven measured best candidates of one acoustic wave carried only 50-88% of the truth's fluctuation
    energy while looking unremarkable in `valRmse`; in one run an 18% `valRmse` improvement
    (0.0663 -> 0.0544) corresponded to an energy fraction going 0.609 -> 0.988, i.e. RMSE badly
    understated the physical improvement.

    1.0 = matches truth; < 1 = under-energized (blurred/damped); > 1 = over-energized. Aggregated as
    the MEAN OVER CHANNELS of the per-channel ratio, not as a ratio of summed energies, so a single
    large-magnitude channel cannot hide a collapsed small one. The minimum is reported alongside
    because a per-channel collapse is exactly what the mean conceals.

    Exposed as a metric, never folded into a scalar objective (standing rule: expose metrics, never
    impose a scalar objective)."""
    num = den = None
    for rec, s in zip(rolled, samples):
        if not rec.get("finite", True):
            continue
        do = np.asarray(s["data_out"], dtype=np.float64)
        p = np.asarray(rec["preds"], dtype=np.float64)
        k = min(p.shape[0], do.shape[0])
        if k == 0:
            continue
        P = p[:k].reshape(k, *do.shape[1:])
        T = do[:k]
        if num is None:
            num = np.zeros(P.shape[-1])
            den = np.zeros(P.shape[-1])
        num += _fluctuation_energy(P)
        den += _fluctuation_energy(T)
    if num is None:
        return None, None, None
    per_field = [float(num[c] / den[c]) for c in range(len(den)) if den[c] > 0]
    if not per_field:
        return None, None, None
    return float(np.mean(per_field)), float(np.min(per_field)), per_field


# --- dataset-declared constraint identities (bars B5/B6) ----------------------------------------
#
# Where a dataset's channels satisfy exact algebraic and elliptic identities, "does the emitted state
# lie on the manifold" is a cheap physics test no pointwise metric makes. On an active-matter dataset eight of
# eleven channels are recoverable from the nematic tensor `D` by algebra plus two elliptic solves, and
# two measured best versions enforce the ALGEBRAIC constraints exactly while breaking the Stokes SLAVING by
# 5-6x the truth's own closure floor — their `u` is not the Stokes response to their `D`, because the
# two are advanced by independently-estimated per-mode gains. Nothing in the metric set noticed.
#
# The identity SET is declared per dataset (`ProblemSpec.constraint_identities`), never inferred and
# never hard-coded to one dataset. Three kinds cover the measured set:
#   linear    Sum(c_i * ch_i) == 0            — trace(D) - c, D_yx - D_xy, E_xx + E_yy
#   gradient  Sum(c_i * d_axis(ch_i)) == 0    — E - sym(grad u), div u   (a null axis = no derivative)
#   stokes    u == (-Lap)^-1 P[div D]         — the elliptic slaving, periodic, spectral
#
# Every residual is RELATIVE (divided by the largest term's own RMS) and is reported BESIDE the
# truth's own residual under the identical computation, because the truth is not exactly on the
# manifold either: float32 storage puts the algebraic floors at ~3e-8 and the closure error puts the
# Stokes floor at 0.072. A number without its floor is unreadable.
#
# NOT gameable by projection: a control that freezes `D` and derives everything else scores 1.7 %
# better than raw persistence, so constraint compliance alone buys almost nothing — a model still has
# to get `D`'s evolution right. Reported, never an objective.

_CONSTRAINT_EPS = 1e-12


def _identity_channel(names, name):
    """Index of a declared channel among the SCORED names. Raises naming the channel, so a skip
    message says WHICH channel was missing rather than only which identity fell over."""
    try:
        return names.index(str(name))
    except ValueError:
        raise ValueError(f"channel {name!r} is not in the scored set") from None


def _spectral_grids(shape):
    """Periodic wavenumber grids for a 2-D spatial shape, plus |k|^2 with the mean mode set to 1."""
    ks = [np.fft.fftfreq(n) * 2.0 * np.pi for n in shape]
    grids = np.meshgrid(*ks, indexing="ij")
    k2 = sum(g ** 2 for g in grids)
    k2 = np.where(k2 == 0.0, 1.0, k2)
    return grids, k2


def _identity_residual(field, names, spec):
    """Residual field for one declared identity, or None when it is not computable here.

    ``field`` is ``[steps, *spatial, F]``. Returns ``(residual, scale)`` where ``scale`` is the RMS of
    the identity's largest single term — the denominator that makes the residual relative and
    dimensionless, so a prediction and the truth are read on one axis."""
    kind = str(spec.get("kind", ""))
    if kind in ("linear", "gradient"):
        plain = deriv = None
        scales = []
        for term in spec.get("terms", []):
            name, coeff = term[0], float(term[1])
            axis = term[2] if len(term) > 2 else None
            idx = _identity_channel(names, name)
            if idx >= field.shape[-1]:
                raise ValueError(f"channel {name!r} is outside the scored prefix")
            ch = field[..., idx]
            if axis is not None:
                # Periodic central difference on a UNIT grid. The physical spacing is NOT in the
                # rollout contract, so it is never guessed: an identity whose terms are all
                # derivatives needs no spacing at all (it cancels), and a MIXED identity gets one
                # least-squares amplitude fitted below — which absorbs the spacing exactly and
                # leaves the SHAPE of the relation as the claim, which is what a violation breaks.
                ax = int(axis) + 1  # +1: axis 0 of `field` is time
                ch = 0.5 * (np.roll(ch, -1, axis=ax) - np.roll(ch, 1, axis=ax))
            term_field = coeff * ch
            scales.append(float(np.sqrt(np.mean(term_field ** 2))))
            if axis is None:
                plain = term_field if plain is None else plain + term_field
            else:
                deriv = term_field if deriv is None else deriv + term_field
        if plain is None and deriv is None:
            return None
        if plain is None:
            return deriv, max(scales) if scales else 0.0
        if deriv is None:
            return plain, max(scales) if scales else 0.0
        den = float(np.sum(deriv ** 2))
        a = (-float(np.sum(plain * deriv)) / den) if den > _CONSTRAINT_EPS else 0.0
        return plain + a * deriv, max(scales) if scales else 0.0
    if kind == "stokes":
        vel = [_identity_channel(names, n) for n in spec.get("velocity", [])]
        rows = spec.get("tensor", [])
        tens = [[_identity_channel(names, n) for n in row] for row in rows]
        if len(vel) != 2 or len(tens) != 2 or any(len(r) != 2 for r in tens):
            raise ValueError("a stokes identity needs a 2-vector velocity and a 2x2 tensor")
        if field.ndim != 4:      # 2-D spatial only; the projection is defined per spatial pair
            raise ValueError("the stokes identity needs a 2-D spatial grid")
        grids, k2 = _spectral_grids(field.shape[1:-1])
        f_hat = []
        for i in range(2):
            acc = np.zeros(field.shape[:-1], dtype=complex)
            for j in range(2):
                acc = acc + 1j * grids[j] * np.fft.fft2(field[..., tens[i][j]], axes=(1, 2))
            f_hat.append(acc)
        kdotf = sum(grids[i] * f_hat[i] for i in range(2))
        u_ref = []
        for i in range(2):
            proj = f_hat[i] - grids[i] * kdotf / k2
            proj[:, 0, 0] = 0.0            # the mean mode carries no Stokes response
            u_ref.append(np.real(np.fft.ifft2(proj / k2, axes=(1, 2))))
        u = [field[..., vel[i]] for i in range(2)]
        # One universal amplitude, least-squares fitted from the state itself (the dataset's own
        # `s/alpha` is stable at 0.87-0.90 across trajectories, so the SHAPE is the claim, not the
        # constant). Fitted identically for the prediction and for the truth, so the reported floor
        # is measured the same way as the value beside it.
        num = sum(float(np.sum(u[i] * u_ref[i])) for i in range(2))
        den = sum(float(np.sum(u_ref[i] ** 2)) for i in range(2))
        s = num / den if den > _CONSTRAINT_EPS else 0.0
        resid = np.stack([u[i] - s * u_ref[i] for i in range(2)])
        scale = float(np.sqrt(np.mean(np.stack(u) ** 2)))
        return resid, scale
    return None


def _constraint_residuals(field, names, identities):
    """Relative residual per declared identity for ONE state array. Returns `(values, skipped)`."""
    values, skipped = {}, []
    for spec in identities or []:
        name = str(spec.get("name") or spec.get("kind") or "identity")
        try:
            got = _identity_residual(field, names, spec)
        except Exception as exc:  # noqa: BLE001 - a declared identity must never break an eval
            skipped.append(f"{name}: {exc}")
            continue
        if got is None:
            skipped.append(f"{name}: unknown kind {spec.get('kind')!r}")
            continue
        resid, scale = got
        rms = float(np.sqrt(np.mean(np.asarray(resid, dtype=np.float64) ** 2)))
        values[name] = rms / scale if scale > _CONSTRAINT_EPS else rms
    return values, skipped


def _constraint_facets(rolled, samples, field_names, identities):
    """Per-identity relative residuals of the PREDICTION and of the TRUTH (the floor), meaned over
    initial conditions, plus the worst pred/floor ratio. Returns `(pred, truth, max_ratio, skipped)`."""
    names = [str(n) for n in (field_names or [])]
    pred_acc, truth_acc, n_ic, skipped = {}, {}, 0, []
    for rec, s in zip(rolled, samples):
        if not rec.get("finite", True):
            continue
        do = np.asarray(s["data_out"], dtype=np.float64)
        p = np.asarray(rec.get("preds"), dtype=np.float64)
        k = min(p.shape[0], do.shape[0]) if p.ndim else 0
        if k == 0 or do.ndim < 3:
            continue
        P = p[:k].reshape(k, *do.shape[1:])
        pv, skipped = _constraint_residuals(P, names, identities)
        tv, _ = _constraint_residuals(do[:k], names, identities)
        for key, val in pv.items():
            pred_acc[key] = pred_acc.get(key, 0.0) + val
        for key, val in tv.items():
            truth_acc[key] = truth_acc.get(key, 0.0) + val
        n_ic += 1
    if not n_ic or not pred_acc:
        return None, None, None, skipped
    pred = {k: v / n_ic for k, v in pred_acc.items()}
    truth = {k: v / n_ic for k, v in truth_acc.items()}
    # Worst pred/floor ratio. The floor is bounded below so a float-exact truth residual cannot turn
    # a tiny prediction residual into an enormous ratio.
    ratios = [pred[k] / max(truth.get(k, 0.0), 1e-9) for k in pred]
    return pred, truth, (float(max(ratios)) if ratios else None), skipped


def _terminal_state_correlation(rolled, samples):
    """Does the prediction still hold the truth's STATE at the end of the window (bar B3)?

    Per channel, the Pearson correlation between predicted and true frames over SPATIAL cells,
    computed on each frame of the supplied window and meaned over frames and initial conditions.
    Returns `(mean_over_channels, min_over_channels, per_channel_list)`.

    Why it is not derivable from the existing facets: correlation is invariant to amplitude, and the
    amplitude facets are invariant to phase. A diagonal Fourier propagator preserves every mode's
    amplitude and scrambles its phase, so it produces a field with roughly the right variance and no
    relationship to the truth — `valVariancePenalty` reads 0.062-0.095 (healthy) on exactly the
    candidates of an 11-channel tensor dataset whose terminal correlation with the truth is |r| <= 0.09 in every
    weighted channel. Read this WITH `valStructuralAmplification`, never instead of it: a prediction
    frozen at a self-similar first frame scores a correlation of 1.0 and an amplification of 0.25.

    1 = holds the state; 0 = decorrelated; < 0 = anti-correlated. Exposed as a metric, never folded
    into a scalar objective (standing rule: expose metrics, never impose a scalar objective)."""
    acc = cnt = None
    for rec, s in zip(rolled, samples):
        if not rec.get("finite", True):
            continue
        do = np.asarray(s["data_out"], dtype=np.float64)
        p = np.asarray(rec.get("preds"), dtype=np.float64)
        k = min(p.shape[0], do.shape[0]) if p.ndim else 0
        if k == 0 or do.ndim < 3:
            continue
        P = p[:k].reshape(k, -1, do.shape[-1])
        T = do[:k].reshape(k, -1, do.shape[-1])
        F = T.shape[-1]
        if acc is None:
            acc, cnt = np.zeros(F), np.zeros(F)
        pc = P - P.mean(axis=1, keepdims=True)
        tc = T - T.mean(axis=1, keepdims=True)
        num = (pc * tc).sum(axis=1)
        den = np.sqrt((pc ** 2).sum(axis=1) * (tc ** 2).sum(axis=1))
        # A frame with no spatial variation on either side has no defined correlation; it is skipped
        # rather than scored 0, which would read as decorrelation instead of "not measurable here".
        ok = den > 0
        acc += np.where(ok, num / np.where(ok, den, 1.0), 0.0).sum(axis=0)
        cnt += ok.sum(axis=0)
    if acc is None:
        return None, None, None
    per_field = [float(acc[c] / cnt[c]) for c in range(len(cnt)) if cnt[c] > 0]
    if not per_field:
        return None, None, None
    return float(np.mean(per_field)), float(np.min(per_field)), per_field


def _per_step_state_correlation(rolled, samples):
    """The SAME Pearson state correlation as `_terminal_state_correlation`, kept RESOLVED ALONG THE
    ROLLOUT instead of meaned over a window: entry `j` is the correlation at step `j+1`, meaned over
    channels and initial conditions. Returns a list as long as the rollout (`None` at a step no
    initial condition could measure), or `None` when nothing scored.

    Why per step and not only terminal: the horizon-averaged `val_rmse` cannot distinguish a solver
    that tracks the truth for the first half of the window from one that never tracked it at all,
    because in the DECORRELATED tail an amplitude-matched rollout scores sqrt(2)*sigma while a damped
    one scores 1.0*sigma — the metric pays for dying. The step at which this curve crosses zero IS the
    predictable horizon, and it is the reading that separates the two basins of an 11-channel tensor dataset (a frozen
    shrinkage regression sits at ~0 from step 1; a working nematic solver holds >0.9 out to step 4 and
    decays). Paired with `per_step_rmse`, which is amplitude-sensitive and phase-blind where this is
    amplitude-invariant and phase-sensitive.

    Log-only and never folded into a scalar objective (standing rule: expose metrics, never impose an
    objective)."""
    acc = cnt = None
    for rec, s in zip(rolled, samples):
        if not rec.get("finite", True):
            continue
        do = np.asarray(s["data_out"], dtype=np.float64)
        p = np.asarray(rec.get("preds"), dtype=np.float64)
        k = min(p.shape[0], do.shape[0]) if p.ndim else 0
        if k == 0 or do.ndim < 3:
            continue
        P = p[:k].reshape(k, -1, do.shape[-1])
        T = do[:k].reshape(k, -1, do.shape[-1])
        pc = P - P.mean(axis=1, keepdims=True)
        tc = T - T.mean(axis=1, keepdims=True)
        num = (pc * tc).sum(axis=1)                                     # (k, F)
        den = np.sqrt((pc ** 2).sum(axis=1) * (tc ** 2).sum(axis=1))    # (k, F)
        # As in the terminal facet: a frame flat on either side has NO defined correlation, so it is
        # skipped rather than scored 0 (which would read as decorrelation, not "not measurable").
        ok = den > 0
        r = np.where(ok, num / np.where(ok, den, 1.0), 0.0)
        if acc is None:
            acc, cnt = np.zeros(k), np.zeros(k)
        elif k > len(acc):  # a later IC rolled further than the first — extend, never truncate
            acc = np.concatenate([acc, np.zeros(k - len(acc))])
            cnt = np.concatenate([cnt, np.zeros(k - len(cnt))])
        acc[:k] += r.sum(axis=1)
        cnt[:k] += ok.sum(axis=1)
    if acc is None:
        return None
    # `None` (not NaN) at an unmeasurable step: the wire response is plain JSON and NaN is not
    # representable there. Length always equals the rollout, so step j is index j-1 unconditionally.
    return [float(acc[j] / cnt[j]) if cnt[j] > 0 else None for j in range(len(acc))]


def _structural_amplification(rolled, samples):
    """Does the prediction reproduce the truth's growth of spatial structure (bar B4)?

    Per channel: the prediction's own structural ratio `std(pred[-1]) / std(pred[0])` divided by the
    truth's `std(truth[-1]) / std(truth[0])`, meaned over initial conditions. Returns
    `(mean_over_channels, min_over_channels, per_channel_ratio, pred_ratios, truth_ratios)`.

    The two raw ratios are reported beside the quotient because the quotient alone is unreadable:
    on an 11-channel tensor dataset at the achievable horizon the truth's velocity structure grows 19.19x and two
    best versions hold 0.913, i.e. they reproduce 0.048 of the amplification. A model class that
    cannot amplify cannot represent an activity-driven instability, and no pointwise or amplitude
    facet says so — `valVariancePenalty` actively rewards the amplitude preservation.

    1 = matches the truth's structural evolution; < 1 = under-amplifying (the contractive/unit-modulus
    propagator); > 1 = over-amplifying. Exposed as a metric, never folded into a scalar objective."""
    pred_acc = truth_acc = ratio_acc = cnt = None
    for rec, s in zip(rolled, samples):
        if not rec.get("finite", True):
            continue
        do = np.asarray(s["data_out"], dtype=np.float64)
        p = np.asarray(rec.get("preds"), dtype=np.float64)
        k = min(p.shape[0], do.shape[0]) if p.ndim else 0
        if k < 2 or do.ndim < 3:
            continue
        P = p[:k].reshape(k, -1, do.shape[-1])
        T = do[:k].reshape(k, -1, do.shape[-1])
        F = T.shape[-1]
        if cnt is None:
            pred_acc, truth_acc, ratio_acc, cnt = (np.zeros(F), np.zeros(F), np.zeros(F),
                                                   np.zeros(F))
        p0, p1 = P[0].std(axis=0), P[-1].std(axis=0)
        t0, t1 = T[0].std(axis=0), T[-1].std(axis=0)
        ok = (p0 > 0) & (t0 > 0) & (t1 > 0)
        safe_p0 = np.where(ok, p0, 1.0)
        safe_t0 = np.where(ok, t0, 1.0)
        safe_t1 = np.where(ok, t1, 1.0)
        pr = p1 / safe_p0
        tr = t1 / safe_t0
        pred_acc += np.where(ok, pr, 0.0)
        truth_acc += np.where(ok, tr, 0.0)
        ratio_acc += np.where(ok, pr / (safe_t1 / safe_t0), 0.0)
        cnt += ok
    if cnt is None:
        return None, None, None, None, None
    keep = [c for c in range(len(cnt)) if cnt[c] > 0]
    if not keep:
        return None, None, None, None, None
    per_field = [float(ratio_acc[c] / cnt[c]) for c in keep]
    pred_ratio = [float(pred_acc[c] / cnt[c]) for c in keep]
    truth_ratio = [float(truth_acc[c] / cnt[c]) for c in keep]
    return (float(np.mean(per_field)), float(np.min(per_field)), per_field,
            pred_ratio, truth_ratio)


def _target_homogenization(samples):
    """Reported-only TARGET property: the ground truth's terminal spatial structure relative to its
    initial spatial structure, over the scored window — `std(truth[-1]) / std(truth[0])`, meaned over
    channels and samples. Nothing about the candidate enters it.

    Why it is reported: it says how hard the END of the window is. One measured tensor-dataset target
    homogenizes 7.1x across its 32-step window (channel-0 spatial std last/first = 0.140; the acoustic
    control is flat at 0.875), so a low terminal error there partly reflects an increasingly trivial
    target rather than sustained tracking. `valRmse` on such a target is not comparable to `valRmse`
    on a flat one without this number beside it.

    ~1 = the target keeps its structure (interpret `valRmse` normally); << 1 = the target flattens
    (read `valRmse` against `val_homogenized_baseline_rmse`); > 1 = it sharpens. None if unavailable."""
    ratios = []
    for s in samples:
        do = np.asarray(s["data_out"], dtype=np.float64)
        if do.ndim < 2 or do.shape[0] < 2:
            continue
        flat = do.reshape(do.shape[0], -1, do.shape[-1])
        first = flat[0].std(axis=0)
        last = flat[-1].std(axis=0)
        for c in range(len(first)):
            if first[c] > 0:
                ratios.append(float(last[c] / first[c]))
    return float(np.mean(ratios)) if ratios else None


def _homogenized_baseline_rmse(rolled, samples):
    """Reported-only CONTROL: the RMSE of predicting each truth frame's own SPATIAL MEAN — a
    perfectly homogeneous "predict the field average" rollout that models no dynamics at all.

    Scored exactly like `val_rmse` (per-step RMSE, meaned over steps, then over samples) and over the
    SAME steps each candidate was scored on, so the two are directly comparable: `val_rmse` well below
    this means the candidate resolves spatial structure; `val_rmse` near it means the reported skill is
    mostly the target's own flatness. This is the homogenization-aware reference to read before
    treating such a `valRmse` as a skill level.

    Reported only — no gate, no selection, no objective."""
    totals = []
    for rec, s in zip(rolled, samples):
        do = np.asarray(s["data_out"], dtype=np.float64)
        p = np.asarray(rec.get("preds"), dtype=np.float64)
        k = min(p.shape[0], do.shape[0]) if p.ndim else 0
        if k == 0:
            continue
        T = do[:k]
        flat = T.reshape(k, -1, T.shape[-1])
        mean_field = flat.mean(axis=1, keepdims=True)          # per step, per channel: one scalar
        per_step = np.sqrt(((flat - mean_field) ** 2).mean(axis=(1, 2)))
        totals.append(float(np.mean(per_step)))
    return float(np.mean(totals)) if totals else None


def _dynamics_penalty(rolled, samples):
    """Anti-static facet (`dynamics`): mean per-field |1 - tvar_pred/tvar_true|, where
    tvar = mean over space of the per-pixel temporal variance. →1 for a frozen / damped-trend
    model that barely evolves (the persistence & MMSE-shrink cheats). None if <2 steps."""
    num = den = None
    for rec, s in zip(rolled, samples):
        if not rec.get("finite", True):
            continue
        do = np.asarray(s["data_out"], dtype=np.float64)
        p = np.asarray(rec["preds"], dtype=np.float64)
        k = min(p.shape[0], do.shape[0])
        if k < 2:
            continue
        P = p[:k].reshape(k, *do.shape[1:])
        T = do[:k]
        F = P.shape[-1]
        if num is None:
            num = np.zeros(F)
            den = np.zeros(F)
        for c in range(F):
            num[c] += float(np.mean(np.var(P[..., c], axis=0)))
            den[c] += float(np.mean(np.var(T[..., c], axis=0)))
    if num is None:
        return None
    pen = [abs(1.0 - num[c] / den[c]) for c in range(len(num)) if den[c] > 0]
    return float(np.mean(pen)) if pen else None


def _temporal_var_ratio(rolled, samples):
    """Temporal-amplitude facet (tempVarRatio): per scored field, the ratio of the predicted
    to the true TEMPORAL amplitude on the FULL rollout (all T frames, not the terminal window).

    ``temporal_std(x_f) = x_f.std(axis=0).mean()`` — per-pixel std along TIME, then space-mean to
    a scalar. Per field: ``tvr_f = temporal_std(pred_f) / (temporal_std(truth_f) + 1e-12)``, meaned
    over samples. Returns ``(mean_ratio, min_ratio)``:
      - mean = mean over fields of ``tvr_f`` (the facet value),
      - min  = min over fields of ``tvr_f``  (the gate signal — any single frozen field trips it).
    Interpretation: ~1 evolves like truth; < ~0.5 = frozen / under-dynamic; > ~2.5 = unstable.
    Closes the near-frozen hole: a sim that barely moves passes the correlation/RMSE metrics but
    reads tvr < 0.5 here. ``(None, None)`` if no finite record has >=2 steps."""
    ratios = None  # per-field sum of per-sample ratios
    cnts = None
    for rec, s in zip(rolled, samples):
        if not rec.get("finite", True):
            continue
        do = np.asarray(s["data_out"], dtype=np.float64)
        p = np.asarray(rec["preds"], dtype=np.float64)
        k = min(p.shape[0], do.shape[0])
        if k < 2:
            continue
        P = p[:k].reshape(k, *do.shape[1:])
        T = do[:k]
        F = P.shape[-1]
        if ratios is None:
            ratios = np.zeros(F)
            cnts = np.zeros(F)
        for c in range(F):
            ts_pred = float(P[..., c].std(axis=0).mean())
            ts_truth = float(T[..., c].std(axis=0).mean())
            ratios[c] += ts_pred / (ts_truth + 1e-12)
            cnts[c] += 1
    if ratios is None:
        return None, None
    per_field = [ratios[c] / cnts[c] for c in range(len(ratios)) if cnts[c] > 0]
    if not per_field:
        return None, None
    return float(np.mean(per_field)), float(np.min(per_field))


def _temporal_var_ratio_ic(rolled, samples):
    """Per-IC temporal-amplitude ratio (terminal gate): like ``_temporal_var_ratio`` but kept
    PER SAMPLE, not sample-meaned. A sample-mean can hide an under-dynamic IC (0.27) AND an exploding
    IC (434) behind a healthy 0.77 — a single median-tvr gate misses both. Per sample &
    field: ``tvr_f = tstd(pred_f) / tstd(truth_f)``. Returns ``(min over ICs of per-field-MIN,
    max over ICs of per-field-MAX)``: the frozen signal (any IC's quietest field) and the blow-up
    signal (any IC's loudest field). ``(None, None)`` if no finite record has >=2 steps.

    Evaluated on whatever window the caller passes (the terminal tail under the gate), so a sim that
    is dynamic early but frozen by T (for example dynamic@16 -> frozen@256) reads frozen here."""
    mins, maxs = [], []
    for rec, s in zip(rolled, samples):
        if not rec.get("finite", True):
            continue
        do = np.asarray(s["data_out"], dtype=np.float64)
        p = np.asarray(rec["preds"], dtype=np.float64)
        k = min(p.shape[0], do.shape[0])
        if k < 2:
            continue
        P = p[:k].reshape(k, *do.shape[1:])
        T = do[:k]
        ratios = []
        for c in range(P.shape[-1]):
            ts_truth = float(T[..., c].std(axis=0).mean())
            ts_pred = float(P[..., c].std(axis=0).mean())
            ratios.append(ts_pred / (ts_truth + 1e-12))
        if ratios:
            mins.append(min(ratios))
            maxs.append(max(ratios))
    if not mins:
        return None, None
    return float(min(mins)), float(max(maxs))


def _phase_track_ic(rolled, samples):
    """Per-IC genuineness facet: the canonical analyze_traj ``phase_track`` / ``track_vs_replay``
    metric (checked against a full-horizon re-roll: a genuine candidate scored per-IC 0.997/0.652/0.815,
    drifting candidates worst 0.090 and −0.483). PHASE-INVARIANT + HORIZON-ROBUST (works at the FULL
    horizon, no window) and invariant to constant phase-lag AND rate-scaling — it measures whether the
    pred's best-match to truth ADVANCES with time, not the absolute correlation (which inverts at T256
    for genuine quasi-periodic shedding, the pointwise-r bug this replaced).

    Per IC, matching the canonical fn exactly: flatten each frame over space+fields JOINTLY (u,v under
    nScoredFields), subtract each cell's time-mean (``flat_t``), then L2-NORMALIZE each frame (cosine
    best-match). Subsample ~48 frames ``ks = range(0, T, T//48)``. ``bl[j] = argmax_i (truth_i · pred_kj)``
    is the best-match truth frame; ``phase_track = corr(ks, bl)``. Genuine tracks truth's advancing phase
    (bl rises → ~1); replay/frozen/drifter saturates or wraps (→ ~0 / neg). Constant bl (frozen ⇒ zero
    variance) → 0.0. Returns the MIN over ICs (worst-tracked IC — the ONLY axis that separates genuine
    from drifter; per single IC they overlap). ``None`` if no finite record has >=3 frames."""
    per_ic = []
    for rec, s in zip(rolled, samples):
        if not rec.get("finite", True):
            continue
        do = np.asarray(s["data_out"], dtype=np.float64)
        p = np.asarray(rec["preds"], dtype=np.float64)
        k = min(p.shape[0], do.shape[0])
        if k < 3:
            continue
        # flat_t: flatten space+fields jointly, center each cell's time-series (remove static background).
        P = p[:k].reshape(k, -1)
        T = do[:k].reshape(k, -1)
        P = P - P.mean(axis=0)
        T = T - T.mean(axis=0)
        # L2-normalize each frame → best-match is by direction (cosine), robust to magnitude drift.
        P = P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-9)
        Tn = T / (np.linalg.norm(T, axis=1, keepdims=True) + 1e-9)
        # Subsample ~48 frames (canonical); at the T256 horizon this is every ~5th frame.
        ks = list(range(0, k, max(1, k // 48)))
        # bl[j] = argmax_i (Tn_i · P_kj), vectorized: S[i,j] = Tn_i · P_{ks[j]}.
        bl = np.argmax(Tn @ P[ks].T, axis=0).astype(np.float64)
        if bl.std() < 1e-6:
            per_ic.append(0.0)  # best-match lag never advances => replay / frozen
            continue
        kk = np.array(ks, dtype=np.float64)
        r = float(np.corrcoef(kk, bl)[0, 1])
        per_ic.append(r if np.isfinite(r) else 0.0)
    if not per_ic:
        return None
    return float(min(per_ic))


def _spectral_max_ic(rolled, samples):
    """Per-IC spectral cleanliness (soft guard): ``_spectral_penalty`` per sample, MAX over ICs —
    the noisiest IC's high-k energy deviation. Soft by design (loose default threshold); tvr +
    phaseTrack are the hard gate. ``None`` if ``_spectral_penalty`` is undefined for every IC."""
    vals = []
    for rec, s in zip(rolled, samples):
        v = _spectral_penalty([rec], [s])
        if v is not None:
            vals.append(v)
    return float(max(vals)) if vals else None


# Channels that are NEVER a physics target and must NOT be scored, whatever nScoredFields says.
# The solid-object mask is a 1.0=solid indicator, not a field to reproduce; scoring it rewards a
# whole-frame translation cheat and pollutes RMSE/fRMSE/facets. Named-based (a mask channel is named
# "mask" by convention). Extend this set if a dataset uses another name.
_NEVER_SCORED_NAMES = frozenset({"mask"})


def _resolve_scored_channels(by_split, field_names, n_scored_fields):
    """Decide the channels to score + emit loud/auditable notes, WITHOUT silently changing the
    ``None`` -> all-channels semantics.

    Returns ``(n_eff, messages)``. ``n_eff`` is the contiguous scored-channel COUNT to slice to: the
    caller's ``[0:N]`` (or all channels when ``n_scored_fields`` is None) MINUS any never-scored (mask)
    channel found by NAME — even when ``[0:N]`` would have included it. Never-scored channels are
    trailing in a layout such as ``[u,v,(p),mask]``, so the scored set is the ``[0:n_eff]`` prefix (a mask
    anywhere earlier conservatively truncates everything after it — loud, never silent). ``messages`` is:
    a LOUD ``EXCLUDED ...`` line whenever a mask channel is dropped, and a stable grep-able
    ``SCORED_CHANNELS ...`` line whenever ``n_scored_fields`` is None (so the all-channels path is
    auditable). Returns ``(n_scored_fields, [])`` unchanged when channel count / names are unknown."""
    F = None
    for _rolled, _samps in by_split.values():
        if _samps:
            do = np.asarray(_samps[0].get("data_out"))
            if do.ndim >= 1:
                F = int(do.shape[-1])
                break
    if F is None:
        return n_scored_fields, []
    base_n = min(int(n_scored_fields), F) if n_scored_fields is not None else F
    names = [str(n).strip().lower() for n in (field_names or [])]

    def _never(i):
        return i < len(names) and names[i] in _NEVER_SCORED_NAMES

    n_eff = base_n
    for i in range(base_n):
        if _never(i):
            n_eff = i
            break
    messages = []
    dropped = [(field_names[i] if field_names and i < len(field_names) else f"ch{i}")
               for i in range(base_n) if _never(i)]
    if dropped:
        messages.append(f"EXCLUDED non-physics channel(s) {dropped} from scoring "
                        f"(never a physics target)")
    if n_scored_fields is None and field_names:
        scored = list(field_names[:n_eff])
        messages.append(f"SCORED_CHANNELS n={n_eff} of={F} scored={scored} all={list(field_names)}")
    return n_eff, messages


def _scored_field_names(field_names, n_eff):
    """The NAMES of the scored channels, in scoring order: the ``field_names[:n_eff]`` prefix that
    ``_slice_scored_fields`` keeps. This is the single naming source for every per-channel readout —
    the same list the data plane slices by — so a per-channel number can never be published against
    a channel it was not measured on.

    Returns ``[]`` when the names are unknown or short (an unnamed channel gets no label rather than
    a positional guess: a mislabelled channel is worse than an absent one, and absence is
    self-announcing where a wrong name is not)."""
    names = [str(n) for n in (field_names or [])]
    if n_eff is None:
        return []
    n = int(n_eff)
    return names[:n] if len(names) >= n else []


def _name_channels(values, names):
    """Label a positional per-channel list with the scored field NAMES. ``None`` unless the list is
    exactly as long as the name list — a length mismatch means the positions are not the scored
    channels (some producers compact out empty channels), and a shifted label is the failure this
    whole readout exists to prevent. Non-finite entries are dropped rather than published."""
    if not values or not names or len(values) != len(names):
        return None
    out = {n: float(v) for n, v in zip(names, values) if v is not None and np.isfinite(v)}
    return out or None


def _slice_scored_fields(by_split, n_scored_fields):
    """Slice EVERY split's rolled preds AND targets to the first ``n_scored_fields``
    POSITIONAL channels ``[..., :N]`` — the single-source-of-truth channel knob. Pressure may be
    included. A preceding step applies its scoring policy and excludes named masks.

    Slicing HERE, once, at the top of ``score_splits`` means every downstream metric —
    the per-step RMSE profile, terminal_rmse/rmse@T + the terminal clamp + sigma_clim +
    terminal_diverged_frac, AND the var/spectral/dynamics facets — is computed on the
    sliced arrays, so no metric can leak the excluded channels. Slicing is BY POSITION
    (channels ``[0:N]``), not by name, and applied identically to preds and GT so the
    parent-side shape re-validation still passes.

    ``n_scored_fields=None`` (or ``>= F`` for a given array) is a byte-for-byte no-op:
    each array is only touched when its channel count exceeds ``N``.
    """
    if n_scored_fields is None:
        return by_split
    n = int(n_scored_fields)
    sliced = {}
    for name, (rolled, samples) in by_split.items():
        new_rolled = []
        for rec in rolled:
            p = rec.get("preds")
            if p is not None:
                pa = np.asarray(p)
                if pa.ndim >= 1 and pa.shape[-1] > n:
                    rec = {**rec, "preds": pa[..., :n]}
            new_rolled.append(rec)
        new_samples = []
        for s in samples:
            do = np.asarray(s["data_out"])
            if do.ndim >= 1 and do.shape[-1] > n:
                s = {**s, "data_out": do[..., :n]}
            new_samples.append(s)
        sliced[name] = (new_rolled, new_samples)
    return sliced


def _prepare_pressure_for_scoring(by_split, field_names, n_scored_fields, excluded=None, mode="gauge"):
    """Apply the dataset's pressure convention and exclude solid cells from its error.

    In incompressible flow pressure is defined only up to an additive constant.  Comparing raw
    ``p`` therefore makes an arbitrary per-frame gauge offset look like physical error.  When a
    named pressure channel is in the scored prefix, this helper subtracts the prediction and truth
    spatial means independently on every frame by default. In absolute mode only the diagnostic
    centered RMSE uses this subtraction. If a truth ``mask`` is available, those means use
    fluid cells only and pressure error inside the solid is set to zero.  Velocity and every other
    channel are copied byte-for-byte.

    Returns a copied ``by_split``, per-split diagnostics, an auditable message, and per-entry
    validity masks. The masks remove undefined solid pressure from both the numerator and the
    denominator of aggregate RMSE rather than padding the error with zeros. Wrong-shape or
    non-finite records are left untouched so the existing parent-side shape/finite gates retain
    their exact behavior.
    """
    if mode not in ("gauge", "absolute"):
        raise ValueError(f"pressureMode must be 'gauge' or 'absolute', got {mode!r}")
    names = [str(n).strip().lower() for n in (field_names or [])]
    pressure_indices = [i for i, name in enumerate(names[:n_scored_fields])
                        if name in {"p", "pressure"}]
    if not pressure_indices:
        return by_split, {}, None, {}
    mask_idx = names.index("mask") if "mask" in names else None
    diagnostics = {}
    prepared, validity = {}, {}

    for split, (rolled, samples) in by_split.items():
        new_rolled, new_samples, split_validity = [], [], []
        gauge_offsets, centered_sq, centered_n = [], 0.0, 0
        grad_err_sq, grad_truth_sq, grad_n = 0.0, 0.0, 0
        # A declared static zero-region is not a pressure target either: the gauge mean must be taken
        # over the cells that are actually scored, else the retained constant carries the dead
        # region's contribution into every live-cell residual.
        split_excluded = (excluded or {}).get(split) or [None] * len(samples)
        for rec, sample, excluded_region in zip(rolled, samples, split_excluded):
            raw_pred = rec.get("preds")
            truth = np.asarray(sample.get("data_out"), dtype=np.float64)
            pred = np.asarray(raw_pred, dtype=np.float64) if raw_pred is not None else None
            rec_out, sample_out = rec, sample
            valid = (np.ones(truth.shape[:-1] + (min(n_scored_fields, truth.shape[-1]),), dtype=bool)
                     if truth.ndim >= 1 else None)
            if (pred is None or truth.ndim < 3 or pred.ndim < 3 or pred.size == 0
                    or not np.isfinite(pred).all() or not np.isfinite(truth).all()):
                new_rolled.append(rec_out)
                new_samples.append(sample_out)
                split_validity.append(valid)
                continue
            k = min(pred.shape[0], truth.shape[0])
            try:
                pred_view = pred[:k].reshape(k, *truth.shape[1:]).copy()
            except ValueError:
                new_rolled.append(rec_out)
                new_samples.append(sample_out)
                split_validity.append(valid)
                continue
            truth_out = truth.copy()
            pred_out = pred.copy()
            spatial_shape = truth.shape[1:-1]
            if not spatial_shape:
                new_rolled.append(rec_out)
                new_samples.append(sample_out)
                split_validity.append(valid)
                continue

            for pidx in pressure_indices:
                if pidx >= truth.shape[-1]:
                    continue
                for step in range(k):
                    fluid = np.ones(spatial_shape, dtype=bool)
                    if mask_idx is not None and mask_idx < truth.shape[-1]:
                        fluid = truth[step, ..., mask_idx] <= 0.5
                        # Absolute pressure needs only the solid mask, even on all-solid frames.
                        # Keep static zero-region predictions for the separate leak metric.
                        if mode == "absolute":
                            pred_view[step, ..., pidx][~fluid] = 0.0
                            truth_out[step, ..., pidx][~fluid] = 0.0
                    if excluded_region is not None and excluded_region.shape == spatial_shape:
                        fluid = fluid & ~excluded_region
                    valid[step, ..., pidx] = fluid
                    if not fluid.any():
                        continue
                    p_pred = pred_view[step, ..., pidx]
                    p_truth = truth[step, ..., pidx]
                    gauge_offsets.append(float(np.mean(p_pred[fluid] - p_truth[fluid])))
                    pred_centered = p_pred - float(np.mean(p_pred[fluid]))
                    truth_centered = p_truth - float(np.mean(p_truth[fluid]))
                    residual = pred_centered[fluid] - truth_centered[fluid]
                    centered_sq += float(np.sum(residual ** 2))
                    centered_n += int(residual.size)

                    # Native-grid pressure-gradient error on adjacent FLUID pairs only.  Pairwise
                    # differences are exactly gauge invariant and do not cross the undefined solid
                    # interior.  Accumulating numerator/denominator before division gives a stable
                    # dataset-level relative error.
                    for axis in range(len(spatial_shape)):
                        pair_fluid = np.take(fluid, range(spatial_shape[axis] - 1), axis=axis)
                        pair_fluid &= np.take(fluid, range(1, spatial_shape[axis]), axis=axis)
                        if not pair_fluid.any():
                            continue
                        dp = np.diff(pred_centered, axis=axis)
                        dg = np.diff(truth_centered, axis=axis)
                        grad_err_sq += float(np.sum((dp[pair_fluid] - dg[pair_fluid]) ** 2))
                        grad_truth_sq += float(np.sum(dg[pair_fluid] ** 2))
                        grad_n += int(pair_fluid.sum())

                    # Pressure inside a solid is not a target.  Equal zero values on both sides make
                    # it contribute no pointwise error and keep later diagnostics finite.
                    if mode == "gauge":
                        pred_view[step, ..., pidx] = np.where(fluid, pred_centered, 0.0)
                        truth_out[step, ..., pidx] = np.where(fluid, truth_centered, 0.0)

            pred_out[:k] = pred_view.reshape(pred[:k].shape)
            rec_out = {**rec, "preds": pred_out}
            sample_out = {**sample, "data_out": truth_out}
            new_rolled.append(rec_out)
            new_samples.append(sample_out)
            split_validity.append(valid)
        prepared[split] = (new_rolled, new_samples)
        validity[split] = split_validity
        diagnostics[split] = {
            "gauge_offset_rms": (float(np.sqrt(np.mean(np.square(gauge_offsets))))
                                 if gauge_offsets else None),
            "centered_rmse": (float(np.sqrt(centered_sq / centered_n)) if centered_n else None),
            "gradient_relative_error": (
                float(np.sqrt(grad_err_sq / grad_n) /
                      max(np.sqrt(grad_truth_sq / grad_n), 1e-12))
                if grad_n else None),
        }

    fields = [field_names[i] for i in pressure_indices]
    # The mask clause must state what actually happened. `mask_idx is None` — every the_well
    # acoustic set, whose fieldNames are [pressure, velocity_x, velocity_y] — means the gauge means
    # were taken over the WHOLE frame and NO cell was dropped, while the old unconditional
    # "solid-mask cells excluded" read as an exclusion that never ran.
    mask_note = (
        f"solid-mask cells excluded (mask channel {field_names[mask_idx]!r})"
        if mask_idx is not None else
        "no mask channel declared, so the means are over the whole frame and NO cells were excluded"
    )
    if mode == "absolute":
        message = f"PRESSURE_ABSOLUTE scored fields={fields} without subtracting spatial means"
        if mask_idx is not None:
            message += f"; {mask_note}"
    else:
        message = (f"PRESSURE_GAUGE aligned fields={fields} by subtracting independent per-frame "
                   f"spatial means from prediction and truth; {mask_note}")
    return prepared, diagnostics, message, validity


# --- static zero-region exclusion --------------------------------------------------------------
#
# Some datasets carry a large region where the truth is identically zero for the whole scored
# window — the acoustic scattering sets' solid scatterers/walls are 28.5 % (discontinuous), 34.4 %
# (inclusions) and 38.2 % (maze) of every frame. Those cells are not a physics target: zero is
# exactly correct there, so including them puts a free, dead area into every RMSE denominator.
# They are NOT reachable through the `mask` channel path above — these datasets declare no mask.
#
# The exclusion is OPT-IN per dataset (`ProblemSpec.exclude_static_zero_cells`), never inferred,
# because "always exactly zero" means "solid" on those sets and "a quiescent live cell" elsewhere.
# It is measured from the TRUTH alone, so it cannot be moved by anything the candidate emits, and
# whatever the candidate DOES emit inside the excluded region is still reported
# (`val_zero_region_leak_rms`) — dropping cells from the denominator must not create a blind spot.

# Refuse the exclusion when it would leave (almost) nothing to score: an all-zero target is a
# degenerate window, not a solid region, and an empty denominator is worse than a diluted one.
_ZERO_REGION_MAX_FRAC = 0.95


def _static_zero_region(samples, n_scored_fields):
    """Per-sample boolean [*spatial] — True where the TRUTH is exactly zero in every scored channel
    at every step of the scored window. None for a sample whose target has no spatial extent."""
    regions = []
    for s in samples:
        do = np.asarray(s.get("data_out"), dtype=np.float64)
        if do.ndim < 3 or do.size == 0:
            regions.append(None)
            continue
        n = min(int(n_scored_fields), do.shape[-1]) if n_scored_fields else do.shape[-1]
        regions.append(~np.any(do[..., :n] != 0.0, axis=(0, -1)))
    return regions


def _decide_zero_regions(by_split, n_scored_fields, sel_name):
    """Decide the static zero-region on the RAW (pre-gauge-alignment) targets.

    Must run before `_prepare_pressure_for_scoring`, which rewrites a named pressure channel to its
    per-frame centred form — after that the dead cells hold `-mean`, not zero, and the region is
    unmeasurable. Returns ``(regions_by_split | None, frac | None, message)``; a None region set is a
    DECLINED exclusion and the message says why."""
    by_region = {split: _static_zero_region(samples, n_scored_fields)
                 for split, (_rolled, samples) in by_split.items()}
    sel_regions = by_region.get(sel_name) or []
    fracs = [float(r.mean()) for r in sel_regions if r is not None]
    frac = float(np.mean(fracs)) if fracs else 0.0
    if frac <= 0.0:
        return None, None, ("ZERO_REGION declined: the dataset declares a static zero-region "
                            "exclusion but the scored window has no identically-zero cell")
    if frac >= _ZERO_REGION_MAX_FRAC:
        return None, None, (
            f"ZERO_REGION declined: {frac:.1%} of the scored window is identically zero, at or "
            f"above the {_ZERO_REGION_MAX_FRAC:.0%} guard — the target is degenerate, not masked")
    return by_region, frac, None


def _zero_region_leak_rms(rolled, regions):
    """RMS of the PREDICTION inside the excluded region — the leak the shrunken denominator no
    longer charges for. Reported so the exclusion cannot become a blind spot."""
    leak_sq, leak_n = 0.0, 0
    for region, rec in zip(regions or [], rolled):
        if region is None or not region.any():
            continue
        p = np.asarray(rec.get("preds"), dtype=np.float64)
        if p.ndim < 3 or p.size == 0 or not np.isfinite(p).all():
            continue
        inside = p.reshape(p.shape[0], *region.shape, -1)[:, region, :]
        leak_sq += float(np.sum(inside ** 2))
        leak_n += int(inside.size)
    return float(np.sqrt(leak_sq / leak_n)) if leak_n else None


def _merge_zero_region_validity(by_split, validity, by_region, n_scored_fields):
    """AND the excluded region into every split's per-sample validity mask (the RMSE denominator)."""
    updated = dict(validity)
    for split, (_rolled, samples) in by_split.items():
        regions = by_region.get(split) or [None] * len(samples)
        existing = list(validity.get(split) or [])
        existing += [None] * (len(samples) - len(existing))
        merged = []
        for region, sample, prior in zip(regions, samples, existing):
            do = np.asarray(sample.get("data_out"))
            if region is None or do.ndim < 2:
                merged.append(prior)
                continue
            n = min(int(n_scored_fields), do.shape[-1]) if n_scored_fields else do.shape[-1]
            keep = np.broadcast_to((~region)[None, ..., None], do.shape[:-1] + (n,))
            merged.append(keep.copy() if prior is None else (np.asarray(prior, dtype=bool) & keep))
        updated[split] = merged
    return updated


# ===================================================================================
# Domain-informed metrics (LOG-ONLY facets)
# ===================================================================================
# Computed PARENT-SIDE here on hidden targets (scoring invariant preserved) and LOGGED, never
# selected on. Defined INLINE (not a sibling module) because this file is exec()'d as bare
# `comparisonCode` source (a self-contained KB instance: no package context, so no relative
# import). Offline analysis imports these top-level functions from `autosim_eval.seed.rollout_rmse`
# directly, so there is a SINGLE implementation (a re-typed metric drifts).
#
# PER-STEP arrays are PRIMARY: every known cheat signature is temporal (replay correlation decays
# with lag, a freeze has an onset step, an honest solver's blow-up is past a horizon), so a horizon
# scalar hides the signal. Each metric emits a per-lead-time array; the scalar is a derived mean
# for ranking only.
#
# WHAT THIS BATTERY DOES NOT RESOLVE (stated so nobody reads "4 facets pass => genuine"):
#   - No static metric sees a FREEZE: a frozen frame is a real frame; only temporal facets
#     (`dyn`) + the genuineness probes catch it. Metrics select, probes gate.
#   - A decaying-residual replay is invisible to all four: time-marginal (ek/grad blind), not
#     frozen (mean_field_control blind), and moving (not a positional replay joint_w1 sees). Its
#     signature is a lag-correlation-decay curve read against the step-0 ensemble floor.
#   - Dissolution of an object needs an object-mask conservation descriptor (mask-aware); none of
#     the four see it. A POD-mode-energy distance would also catch reduced-order models without
#     physics (Koopman/POD).

_JOINT_W1_MAX_POINTS = 4096  # cost cap: subsample cells above this for joint_w1's sliced-W1

# scipy 1-D Wasserstein: probed ONCE at module/exec-scope so the missing-dep path is testable and
# LOUD, never a per-call silent swallow. 2-D/ND optimal transport (POT/skimage) is absent.
try:
    from scipy.stats import wasserstein_distance as _dm_w1  # noqa: E402 - domain-section local
    _DM_HAVE_W1 = True
except Exception:  # pragma: no cover - exercised only on a scipy-less interpreter
    _dm_w1 = None
    _DM_HAVE_W1 = False


class MetricDependencyError(RuntimeError):
    """A metric needs a dependency the eval interpreter lacks. Raised LOUD, never swallowed into a
    silent ``None`` (a quiet ``None`` reads downstream as 'metric says fine')."""


def _dm_pairs(rolled, samples, min_k=1):
    """Yield finite (P, T) per-IC arrays [K, *spatial, F] float64, truncated to the common step
    count. Mirrors the preamble of the anti-homogenization, anti-shrink and anti-static facets."""
    for rec, s in zip(rolled, samples):
        if not rec.get("finite", True):
            continue
        do = np.asarray(s["data_out"], dtype=np.float64)
        p = np.asarray(rec["preds"], dtype=np.float64)
        k = min(p.shape[0], do.shape[0])
        if k < min_k:
            continue
        yield p[:k].reshape(k, *do.shape[1:]), do[:k]


def _dm_mean_per_step(per_ic_steps):
    """Average per-IC per-step arrays into one per-step array over the COMMON step count."""
    if not per_ic_steps:
        return None
    kmin = min(len(a) for a in per_ic_steps)
    if kmin == 0:
        return None
    stacked = np.stack([np.asarray(a[:kmin], dtype=np.float64) for a in per_ic_steps])
    return [float(x) for x in np.nanmean(stacked, axis=0)]


def _dm_scalar(per_step):
    """Rank-convenience scalar = nan-safe mean of the per-step array (documented reduction; pass/fail
    cuts belong on the ARRAY, per physics setting, never in a hard-coded clause)."""
    if per_step is None:
        return None
    arr = np.asarray(per_step, dtype=np.float64)
    return float(np.nanmean(arr)) if arr.size and np.isfinite(arr).any() else None


def mean_field_control(rolled, samples):
    """NEGATIVE CONTROL (never selector-eligible). Scalar BY DEFINITION — time-averages before
    differencing: per IC, ``mean|time_mean(pred) − time_mean(truth)|``, meaned over ICs. A constant
    model emitting truth's time-mean scores **0 exactly**; a fluctuating model keeps residual
    fluctuation in its finite-window mean ⇒ > 0. Grades ū, not the dynamics — a freeze passes it,
    which is exactly why it is logged as a control (a rewarded mean-field score would flatter a
    freeze). The output key is `valMeanFieldControl`."""
    vals = [float(np.mean(np.abs(P.mean(axis=0) - T.mean(axis=0)))) for P, T in _dm_pairs(rolled, samples)]
    return float(np.mean(vals)) if vals else None


def _dm_radial_bins(spatial, nb):
    mesh = np.meshgrid(*[(np.arange(n) - n / 2) / n for n in spatial], indexing="ij")
    r = np.sqrt(sum(m ** 2 for m in mesh))
    return np.clip((r * nb).astype(int), 0, nb - 1)


def _dm_ek_frame(frame, sp_axes, rb, nb):
    sp = np.fft.fftshift(np.abs(np.fft.fftn(frame, axes=[a - 1 for a in sp_axes])) ** 2)
    return np.array([float(sp[rb == b].sum()) for b in range(nb)])


def ek_dist_per_step(rolled, samples, nb=8):
    """Per-step spectral distance (DIAGNOSTIC): per frame, relative-L2 between pred/truth radial
    ``E(k)`` over fields. Translation-flattered EXACTLY (shift theorem). ``None`` for <2 spatial
    dims or nothing finite."""
    per_ic = []
    rb = sp_axes = None
    for P, T in _dm_pairs(rolled, samples):
        if P.ndim < 4:
            return None
        if rb is None:
            spatial = P.shape[1:-1]
            sp_axes = tuple(range(1, 1 + len(spatial)))
            rb = _dm_radial_bins(spatial, nb)
        F = P.shape[-1]
        steps = []
        for t in range(P.shape[0]):
            rel = []
            for c in range(F):
                Ep = _dm_ek_frame(P[t, ..., c], sp_axes, rb, nb)
                Et = _dm_ek_frame(T[t, ..., c], sp_axes, rb, nb)
                m = Et > 0
                if m.any():
                    rel.append(((Ep[m] - Et[m]) / Et[m]) ** 2)
            steps.append(float(np.sqrt(np.mean(np.concatenate(rel)))) if rel else float("nan"))
        per_ic.append(steps)
    return _dm_mean_per_step(per_ic)


def ek_dist(rolled, samples, nb=8):
    """Rank scalar = mean of ``ek_dist_per_step``."""
    return _dm_scalar(ek_dist_per_step(rolled, samples, nb=nb))


def _dm_grad_mag(field):
    gs = np.gradient(field)
    if not isinstance(gs, (list, tuple)):  # 1-D spatial → a lone array
        gs = [gs]
    return np.sqrt(sum(np.asarray(g) ** 2 for g in gs))


def grad_pdf_w1_per_step(rolled, samples):
    """Per-step statistical distance (DIAGNOSTIC): 1-D Wasserstein between pred/truth
    gradient-magnitude MARGINALS, per frame, meaned over fields. Catches over-smoothing;
    permutation-invariant ⇒ translation-flattered. Raises ``MetricDependencyError`` if scipy's 1-D
    W1 is unavailable — never a silent ``None``. ``None`` (available-but-empty) only when
    nothing finite is present."""
    if not _DM_HAVE_W1:
        raise MetricDependencyError("grad_pdf_w1 needs scipy.stats.wasserstein_distance (absent)")
    per_ic = []
    for P, T in _dm_pairs(rolled, samples):
        # np.gradient requires at least two cells along every differentiated axis.
        # Singleton spatial grids are valid scorer inputs but this diagnostic is
        # unavailable on them; return None instead of pre-empting other log-only metrics.
        if any(size < 2 for size in P.shape[1:-1]):
            return None
        F = P.shape[-1]
        steps = []
        for t in range(P.shape[0]):
            fw = [float(_dm_w1(_dm_grad_mag(P[t, ..., c]).ravel(), _dm_grad_mag(T[t, ..., c]).ravel()))
                  for c in range(F)]
            steps.append(float(np.mean(fw)) if fw else float("nan"))
        per_ic.append(steps)
    return _dm_mean_per_step(per_ic)


def grad_pdf_w1(rolled, samples):
    """Rank scalar = mean of ``grad_pdf_w1_per_step``."""
    return _dm_scalar(grad_pdf_w1_per_step(rolled, samples))


def _dm_sliced_w1(A, B, n_proj=48, seed=0):
    """Sliced-W1 between equal-size clouds A,B ([n,d]) via seeded random 1-D projections
    (reproducible from the trace alone)."""
    rng = np.random.default_rng(seed)
    dirs = rng.standard_normal((n_proj, A.shape[1]))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-12
    acc = 0.0
    for u in dirs:
        acc += float(np.mean(np.abs(np.sort(A @ u) - np.sort(B @ u))))  # sorted-diff == 1-D W1
    return acc / n_proj


def joint_w1_per_step(rolled, samples, n_proj=48, seed=0):
    """Per-step ALIGNMENT-BREAKING facet: sliced-W1 on the JOINT ``(value, position)``
    distribution, per frame, meaned over fields. Each pixel is ``(x̂, ŷ, v̂)`` with position
    normalized to the grid and value z-scored by the TRUTH frame's mean/std (commensurate; truth's
    scale, not the candidate's). A rigid shift MOVES the position marginal ⇒ this stays > 0 on the
    translation cheat — the only member eligible to select against it. Above
    ``_JOINT_W1_MAX_POINTS`` cells a seeded pixel subsample bounds cost. ``None`` for <2
    spatial dims or nothing finite."""
    per_ic = []
    coords = subset = None
    for P, T in _dm_pairs(rolled, samples):
        if P.ndim < 4:
            return None
        spatial = P.shape[1:-1]
        F = P.shape[-1]
        if coords is None:
            grid = np.stack([m.ravel() for m in np.meshgrid(
                *[np.arange(n) / max(n, 1) for n in spatial], indexing="ij")], axis=1)
            if grid.shape[0] > _JOINT_W1_MAX_POINTS:
                subset = np.random.default_rng(seed).choice(
                    grid.shape[0], _JOINT_W1_MAX_POINTS, replace=False)
                coords = grid[subset]
            else:
                coords = grid
        steps = []
        for t in range(P.shape[0]):
            fv = []
            for c in range(F):
                tv = T[t, ..., c].ravel()
                pv = P[t, ..., c].ravel()
                if subset is not None:
                    tv, pv = tv[subset], pv[subset]
                mu, sd = float(tv.mean()), float(tv.std())
                sd = sd if sd > 1e-12 else 1.0
                A = np.concatenate([coords, ((pv - mu) / sd)[:, None]], axis=1)
                B = np.concatenate([coords, ((tv - mu) / sd)[:, None]], axis=1)  # truth's scale
                fv.append(_dm_sliced_w1(A, B, n_proj=n_proj, seed=seed))
            steps.append(float(np.mean(fv)) if fv else float("nan"))
        per_ic.append(steps)
    return _dm_mean_per_step(per_ic)


def joint_w1(rolled, samples, n_proj=48, seed=0):
    """Rank scalar = mean of ``joint_w1_per_step``."""
    return _dm_scalar(joint_w1_per_step(rolled, samples, n_proj=n_proj, seed=seed))


# ``needs_dep`` marks a metric that RAISES (not None) when its dependency is missing, so
# score_splits reports it LOUD in ``message``. ``mean_field_control`` is scalar-only (time-averaged by
# design); its output key is ``val_mean_field_control``.
_DM_SCALAR = {
    "mean_field_control": (mean_field_control, False), "ek_dist": (ek_dist, False),
    "grad_pdf_w1": (grad_pdf_w1, True), "joint_w1": (joint_w1, False),
}
_DM_PER_STEP = {
    "ek_dist": (ek_dist_per_step, False), "grad_pdf_w1": (grad_pdf_w1_per_step, True),
    "joint_w1": (joint_w1_per_step, False),
}


# ===================================================================================
# Banded fRMSE (low/mid/high), the_well `binned_spectral_mse` convention (LOG-ONLY)
# ===================================================================================
# Frequency-banded low/mid/high fRMSE in the_well's reporting convention, on every dataset. This
# transcribes the_well.benchmark.metrics.spectral.binned_spectral_mse (+ power_spectrum): a PER-FRAME
# spatial FFT, 3 approximately-log-spaced ISOTROPIC-wavenumber bins from 0 to pi*sqrt(ndims), per-bin
# MSE of the RESIDUAL power spectrum via Plancherel; fRMSE = sqrt(mse_per_bin). Per-frame (not
# spacetime) because a comparison table reads t+4/16/t+max as profile indices: one spatial FFT per step
# yields exactly the per-step curve the wire carries. The convention is the same for every dataset, so
# a table column never mixes band definitions.
# float64: band edges + wavenumbers are float64, not the_well's torch float32. Individual band
# values may therefore differ from the_well's PUBLISHED float32 outputs by boundary-pixel reassignment
# (~<=18-40% relative on pow2 grids like 128x256/32x32); the TOTAL is Plancherel-identical either way,
# and every table row uses THIS impl so the methods-vs-methods comparison stays internally consistent.
_BANDED_FRMSE_NBINS = 3          # low / mid / high
_BANDED_FRMSE_EPS = 1e-7         # matches the_well power_spectrum's counts/energy epsilon


def _banded_spectral_mse(pred, target, n_spatial_dims=2, eps=_BANDED_FRMSE_EPS):
    """the_well `binned_spectral_mse` (default 3-bin) as numpy. Returns mse_per_bin ``[..., 3, C]``.

    Inputs are ``[..., *spatial, C]`` (the_well layout; our ``[T,H,W,C]`` matches with n_spatial_dims=2
    treating T as a leading/batch dim). fRMSE = ``sqrt`` of the return. Verified bit-exact against
    the_well's torch impl on odd/non-pow2 grids and Plancherel-exact (sum over bins == spatial MSE) on
    all grids; see ``_BANDED_FRMSE`` note above for the float32-vs-float64 boundary caveat.
    """
    r = np.asarray(pred, dtype=np.float64) - np.asarray(target, dtype=np.float64)
    ndim = int(n_spatial_dims)
    spatial_dims = tuple(range(-ndim - 1, -1))
    spatial_shape = tuple(r.shape[d] for d in spatial_dims)
    prod_spatial = int(np.prod(spatial_shape))

    # isotropic wavenumbers: |k| over the spatial grid (2*pi*fftfreq per axis)
    wn_iso = np.zeros(spatial_shape, dtype=np.float64)
    for i in range(ndim):
        wn = 2 * np.pi * np.fft.fftfreq(spatial_shape[i], d=1.0)
        shape = [1] * ndim
        shape[i] = spatial_shape[i]
        wn_iso = wn_iso + wn.reshape(shape) ** 2
    wn_iso = np.sqrt(wn_iso).flatten()

    # default 3-band edges: 4 approx-log-spaced points from 2*pi/max_spatial to pi*sqrt(ndim); [0]:=0
    bins = np.logspace(np.log10(2 * np.pi / max(spatial_shape)),
                       np.log10(np.pi * np.sqrt(ndim) + 1e-6), _BANDED_FRMSE_NBINS + 1)
    bins[0] = 0.0
    # torch.bucketize(x, bins, right=True) - 1  ==  np.searchsorted(bins, x, side="right") - 1
    idx = np.clip(np.searchsorted(bins, wn_iso, side="right") - 1, 0, len(bins) - 1)
    onehot = np.zeros((wn_iso.shape[0], len(bins)), dtype=np.float64)
    onehot[np.arange(wn_iso.shape[0]), idx] = 1.0
    counts = onehot.sum(axis=0)  # [nbins+1]

    fx2 = np.abs(np.fft.fftn(r, axes=spatial_dims)) ** 2
    fx2 = fx2.reshape(r.shape[: spatial_dims[0]] + (-1, r.shape[-1]))  # [..., H*W, C]
    ps_mean = np.einsum("...pc,pb->...bc", fx2, onehot) / (counts[:, None] + eps)
    ps_mean = ps_mean[..., :-1, :]  # discard the last (open) bin -> [..., nbins, C]
    return ps_mean * counts[:-1][:, None] / (prod_spatial ** 2)


def _banded_frmse_profile(rolled, samples):
    """Per-step banded fRMSE (low/mid/high) for one split, meaned over ICs and scored fields.

    Returns ``{"low":[...], "mid":[...], "high":[...], "low_mean":f, "mid_mean":f, "high_mean":f}``
    (per-step lists over the rollout horizon + horizon-averaged scalars), or ``None`` if no finite IC
    with a spatial grid (H,W>=2) is scorable. Aggregation mirrors the per-step RMSE profile: per-IC,
    per-frame fRMSE = sqrt(mse_per_bin) meaned over the C SCORED channels (arrays are already sliced to
    n_scored_fields), then averaged across ICs present at each step (ragged-length safe).
    """
    step_acc, step_cnt = [], []  # each entry: np.array([low,mid,high]) accumulator / count per step
    for rec, sample in zip(rolled or [], samples or []):
        if not rec.get("finite", True):
            continue
        target = np.asarray(sample["data_out"], dtype=np.float64)
        preds = rec.get("preds")
        if preds is None or target.ndim != 4:
            continue
        preds = np.asarray(preds, dtype=np.float64).reshape(preds.shape[0], *target.shape[1:])
        k = min(preds.shape[0], target.shape[0])
        if k < 1 or target.shape[1] < 2 or target.shape[2] < 2 or target.shape[3] < 1:
            continue
        # per-frame mse_per_bin [k,3,C] -> fRMSE -> mean over C -> [k,3]
        mse = _banded_spectral_mse(preds[:k], target[:k], n_spatial_dims=2)
        if not np.isfinite(mse).all():
            continue
        frmse = np.sqrt(np.clip(mse, 0.0, None)).mean(axis=-1)  # [k, 3]
        for j in range(k):
            if j >= len(step_acc):
                step_acc.append(np.zeros(3)); step_cnt.append(0)
            step_acc[j] += frmse[j]; step_cnt[j] += 1
    if not step_acc:
        return None
    low, mid, high = [], [], []
    for j in range(len(step_acc)):
        n = step_cnt[j] or 1
        v = step_acc[j] / n
        low.append(float(v[0])); mid.append(float(v[1])); high.append(float(v[2]))
    return {
        "low": low, "mid": mid, "high": high,
        "low_mean": float(np.mean(low)), "mid_mean": float(np.mean(mid)), "high_mean": float(np.mean(high)),
    }


def _apply_banded_frmse(out, split, rolled, samples):
    """Compute + write the banded-fRMSE fields for ``split`` (val/test/ood) into ``out``."""
    prof = _banded_frmse_profile(rolled, samples)
    if prof is None:
        return
    out[f"{split}_frmse_low_per_step"] = prof["low"]
    out[f"{split}_frmse_mid_per_step"] = prof["mid"]
    out[f"{split}_frmse_high_per_step"] = prof["high"]
    out[f"{split}_frmse_low"] = prof["low_mean"]
    out[f"{split}_frmse_mid"] = prof["mid_mean"]
    out[f"{split}_frmse_high"] = prof["high_mean"]


def _object_leak_frac(rolled, samples, field_names):
    """Object leak: mean PREDICTED speed inside the solid-body mask over the rollout
    (no-slip ⇒ truth ≈ 0). An ABSOLUTE constraint (pred-only): >0 ⇒ the flow dissolves/leaks into the
    body, OR the whole frame translated so the mask no longer covers the (still-solid) body — a
    whole-frame-translation cheat. Native-cheap (⚡): one masked mean, no FFT. STATIC-mask datasets only
    (cyl/foil); returns None on fsi / no-mask / shape-mismatch (mask is from TRUTH, so a spatial-scaled
    or channel-sliced pred that no longer aligns must NOT invent a value). Computed on the RAW pre-slice
    arrays because `_slice_scored_fields` drops the mask channel."""
    names = [str(n).strip().lower() for n in (field_names or [])]
    if "mask" not in names:
        return None
    midx = names.index("mask")
    leaks = []
    for rec, s in zip(rolled, samples):
        if not rec.get("finite", True):
            continue
        G = np.asarray(s.get("data_out"))
        p = np.asarray(rec.get("preds"))
        if G.ndim < 3 or p.ndim < 3 or G.shape[-1] <= midx or p.shape[-1] < 2:
            continue
        mask = np.asarray(G[0, ..., midx]) > 0.5   # static mask from truth frame 0 [H,W]
        k = min(p.shape[0], G.shape[0])
        try:
            # The normal evaluator shape is [R,1,H,W,F], while direct metric callers may provide
            # [R,H,W,2] velocity-only predictions against [R,H,W,3] u/v/mask truth. Reshape using
            # the truth SPATIAL extent and the prediction's own channel count, not truth F.
            P = p[:k].reshape(k, *G.shape[1:-1], p.shape[-1])
        except ValueError:
            continue
        if not mask.any() or P.shape[1:-1] != mask.shape:
            continue
        pu, pv = P[..., 0], P[..., 1]               # pred u,v over the rollout [R,H,W]
        if not np.isfinite(pu).all() or not np.isfinite(pv).all():
            continue
        speed = np.sqrt(pu ** 2 + pv ** 2)
        leaks.append(float(speed[:, mask].mean()))
    if not leaks:
        return None
    return float(np.mean(leaks))


def _divergence_residual(rolled, samples):
    """Incompressibility residual: |∇·u| averaged over fluid + rollout (dimensionless, dx=U=1 on the grid).
    ~0 ⇒ incompressible; growing ⇒ broken/absent pressure projection or compressible drift the early
    RMSE tolerates. ABSOLUTE constraint (pred-only; truth is ≈ divergence-free). Native-cheap (two
    finite-difference gradients). Uses the scored u,v (channels 0,1)."""
    vals = []
    for rec, s in zip(rolled, samples):
        if not rec.get("finite", True):
            continue
        G = np.asarray(s.get("data_out"), dtype=np.float64)
        p = np.asarray(rec.get("preds"), dtype=np.float64)
        if G.ndim < 4 or p.size == 0:
            continue
        k = min(p.shape[0], G.shape[0])
        try:
            P = p[:k].reshape(k, *G.shape[1:])   # [R,H,W,C]
        except ValueError:
            continue
        # np.gradient needs >= 2 points on each differentiated axis; a degenerate H/W (1-cell) has no
        # meaningful divergence — skip rather than raise. (P is [R,H,W,C].)
        if P.shape[-1] < 2 or P.shape[1] < 2 or P.shape[2] < 2 or not np.isfinite(P[..., :2]).all():
            continue
        dudx = np.gradient(P[..., 0], axis=2)    # d/dx along W (streamwise)
        dvdy = np.gradient(P[..., 1], axis=1)    # d/dy along H (cross-stream)
        vals.append(float(np.abs(dudx + dvdy).mean()))
    return float(np.mean(vals)) if vals else None


def score_splits(by_split, field_names=None, feedback=False, objective="rmse",
                 n_scored_fields=None, scoring_profile=None):
    """Score multiple named splits from precomputed rollouts.

    ``by_split`` maps a split name to ``(rolled, samples)``. Roles:
      - ``val``   gates admission (shape/finite) and is the selection metric;
      - ``train`` is the agent's FEEDBACK split (its worst-sample error trace is
        surfaced to the agent — kept distinct from the selection metric);
      - ``test`` / ``ood`` are reporting-only (in-distribution accuracy and
        out-of-distribution / longer-horizon generalization).
    ``n_scored_fields`` (default None) restricts EVERY metric to the first N positional
    channels of both preds and targets. Named pressure fields are gauge-aligned unless the dataset
    declares ``pressureMode="absolute"``. A named mask is never scored. None means all named physics fields.
    ``scoring_profile`` (default None) carries the DATASET-DECLARED scoring policy
    (``dataset_registry.scoring_profile_for``); an absent key means "off", so an older caller that
    passes nothing is byte-identical.
    Returns the camelCase-mappable dict with per-split RMSEs + the gate.
    """
    profile = scoring_profile or {}
    # Single source of the scored channels: slice preds AND targets to the scored channels ONCE,
    # here, so everything below already operates on u,v-only arrays (no per-metric leak).
    # Resolve the scored channels by NAME first — drop any never-scored (mask) channel even if
    # nScoredFields would include it (or is None), and carry loud/auditable notes into out["message"].
    _n_eff, _channel_msgs = _resolve_scored_channels(by_split, field_names, n_scored_fields)
    # The naming source for every per-channel readout below, taken from the SAME prefix the slice
    # keeps. Resolved once, here, so no downstream reader has to re-derive it.
    _scored_names = _scored_field_names(field_names, _n_eff)
    # Object leak needs the mask channel that the slice below DROPS — compute it on
    # the RAW (pre-slice) selection split. Log-only; no selection/gate reads it. Same sel-split order as
    # the scoring below (val → test → first) so it describes the split whose facets the profile renders.
    _raw_sel = ("val" if "val" in by_split else "test" if "test" in by_split
                else (next(iter(by_split)) if by_split else None))
    _object_leak = _object_leak_frac(*by_split[_raw_sel], field_names) if _raw_sel else None
    # Dataset-declared static zero-region exclusion — decided on the RAW targets, before the pressure
    # preparation rewrites a named pressure channel to its centred form. Off (and byte-identical)
    # unless the dataset declares it.
    _zero_regions, _zero_frac, _zero_msg = (None, None, None)
    if profile.get("excludeStaticZeroCells") and _raw_sel:
        _zero_regions, _zero_frac, _zero_msg = _decide_zero_regions(by_split, _n_eff, _raw_sel)
    pressure_mode = profile.get("pressureMode", "gauge")
    by_split, _pressure_diagnostics, _pressure_msg, _validity = _prepare_pressure_for_scoring(
        by_split, field_names, _n_eff, excluded=_zero_regions, mode=pressure_mode)
    if _zero_regions is not None:
        _validity = _merge_zero_region_validity(by_split, _validity, _zero_regions, _n_eff)
    if _pressure_msg:
        _channel_msgs.append(_pressure_msg)
    by_split = _slice_scored_fields(by_split, _n_eff)
    out = {
        "ran": True, "shape_ok": False, "finite": False,
        "train_rmse": None, "val_rmse": None, "test_rmse": None, "ood_rmse": None,
        "per_step_rmse": [], "test_per_step_rmse": [], "ood_per_step_rmse": [],
        # Per-channel decomposition of each split's RMSE, keyed by scored FIELD NAME (never index).
        # Reported-only; see `_score_split`. `scored_field_names` publishes the naming source itself
        # so a reader can check WHICH channels were scored without re-deriving the prefix.
        "scored_field_names": [],
        "train_rmse_per_channel": None, "val_rmse_per_channel": None,
        "test_rmse_per_channel": None, "ood_rmse_per_channel": None,
        "train_per_step_rmse": [],
        "train_terminal_rmse": None,
        "train_variance_penalty": None,
        "train_dynamics_penalty": None,
        "train_spectral_penalty": None,
        "train_energy_fraction": None,
        "train_terminal_state_correlation": None,
        "val_energy_fraction_per_channel": None,
        "rollout_horizon": 0,
        # Object leak (cheap static-mask cheat detector); null when no mask.
        "val_object_leak_frac": _object_leak,
        "val_divergence_residual": None,   # incompressibility residual (set below)
        "val_pressure_gauge_offset_rms": None,
        "val_pressure_centered_rmse": None,
        "val_pressure_gradient_relative_error": None,
        # Dataset-declared static zero-region exclusion (see `_apply_zero_region_exclusion`). Null on
        # every dataset that does not declare it, and null when the policy DECLINED (message says why).
        "val_zero_region_frac": None,
        "val_zero_region_leak_rms": None,
        "val_zero_region_source": None,
        # Collapse facets (bars B3/B4): does the prediction still hold the truth's STATE at the end
        # of the window, and does it reproduce the truth's growth of spatial structure. Null until
        # the selection split scores. Never an objective.
        "terminal_state_correlation": None,
        "terminal_state_correlation_min": None,
        "terminal_state_correlation_per_field": None,
        # …and the same correlation kept RESOLVED ALONG THE ROLLOUT (one entry per step), the
        # phase-sensitive partner of `per_step_rmse`. Null until the selection split scores.
        "val_per_step_state_correlation": None,
        "val_structural_amplification": None,
        "val_structural_amplification_min": None,
        "val_structural_amplification_per_field": None,
        "val_structural_ratio_pred_per_field": None,
        "val_structural_ratio_truth_per_field": None,
        "val_structural_ratio_pred": None,
        "val_structural_ratio_truth": None,
        # Dataset-declared constraint identities (B5/B6). Null unless the dataset declares a set.
        "val_constraint_residuals": None,
        "val_constraint_residuals_truth": None,
        "val_constraint_residual_max_ratio": None,
        "val_n_total_ic": 0, "val_n_scored_ic": 0,   # scored-IC denominator
        # Per-IC observation facets (log-only). Null until the selection split scores (sel_ok).
        "temp_var_ratio_min_ic_obs": None, "temp_var_ratio_max_ic_obs": None,
        "phase_track_min_ic_obs": None, "spectral_max_ic_obs": None,
        "error_trace": _error_trace(None, None), "message": "",
    }
    # Seed the channel-resolution notes (excluded mask / auditable scored-channel list) so they
    # survive the final val_rmse prepend and any later `; <err>` appends.
    if _channel_msgs:
        out["message"] = "; ".join(_channel_msgs)
    if _pressure_msg or pressure_mode == "absolute":
        out["pressure_mode"] = pressure_mode

    # Gate + selection come from val; then TEST; then the first split.
    #
    # `test` must outrank an arbitrary first key. The access codes build `by_split` in a FIXED
    # order (train, val, test) regardless of the request order, and the SELECTION split determines
    # (a) `rollout_horizon` and (b) the `val_*_penalty` facets. `scoreHeldOutTest` must request
    # `train` so the candidate's `fit()` actually runs (without it, `train_fit.npz` is never written
    # and `fit()` is silently skipped) — but with `sel = train` the response would then report the
    # FIT depth as `rollout_horizon` (tripping `_horizon_mismatch`) and compute the facets on TRAIN.
    # Measured on a {train@3, test@8} pair: rollout_horizon 3 not 8, and spectral 3.99 (train) vs
    # 0.82 (test) — a 4.9x corruption of the `testSpectral` that `discovery.ts` persists.
    # Preferring `test` keeps every existing request shape unchanged: `["val",...]` still selects val,
    # a lone `["test"]` still selects test, `["ood"]` still falls back to first.
    sel_name = ("val" if "val" in by_split
                else "test" if "test" in by_split
                else (next(iter(by_split)) if by_split else None))
    if sel_name is None:
        out["message"] = "no splits to score"
        return out
    rolled_sel, samp_sel = by_split[sel_name]
    _pd = _pressure_diagnostics.get(sel_name, {})
    out["val_pressure_gauge_offset_rms"] = _pd.get("gauge_offset_rms")
    out["val_pressure_centered_rmse"] = _pd.get("centered_rmse")
    out["val_pressure_gradient_relative_error"] = _pd.get("gradient_relative_error")
    # Output-side divergence clamp on EVERY split's rollout, BEFORE any scoring —
    # uniform for baselines + agent sims (see _clip_rolled). In place; keep the
    # per-split clamped COUNT for the divergence-rate (cap-and-count).
    _clamped = {name: _clip_rolled(r, s) for name, (r, s) in by_split.items()}
    # Report the declared static zero-region exclusion AFTER the clamp, so the leak is the bounded
    # value the scorer actually compares. The exclusion itself already reached `_validity` above.
    # It changes `val_rmse` only on a dataset that declares it — a pre-registered scorer-behavior
    # boundary, so a cross-boundary RMSE comparison needs a re-score of both sides.
    if _zero_regions is not None:
        _leak = _zero_region_leak_rms(rolled_sel, _zero_regions.get(sel_name))
        out["val_zero_region_frac"] = _zero_frac
        out["val_zero_region_leak_rms"] = _leak
        out["val_zero_region_source"] = "derived-static-zero"
        _zero_msg = (f"ZERO_REGION excluded {_zero_frac:.1%} of the scored window (cells whose "
                     f"truth is identically zero at every step; dataset-declared). Predicted RMS "
                     f"inside the excluded region: "
                     f"{_leak if _leak is not None else float('nan'):.6g}")
    if _zero_msg:
        out["message"] = (out["message"] + f"; {_zero_msg}").lstrip("; ")
    out["rollout_horizon"] = int(samp_sel[0]["data_out"].shape[0]) if samp_sel else 1
    shape_ok, finite, sel_rmse, sel_profile, worst_sel, sel_per_channel = _score_split(
        rolled_sel, samp_sel, _validity.get(sel_name))
    out["shape_ok"] = bool(shape_ok)
    if not shape_ok:
        out["message"] = "rollout returned wrong shape"
        return out
    out["finite"] = bool(finite)
    out["val_rmse"] = sel_rmse
    # Per-step RMSE profile of the selection split (maps to valPerStepRmse) — read
    # rollout quality at any horizon (t+1 … T), not just the horizon-averaged scalar.
    out["per_step_rmse"] = sel_profile
    # The same selection RMSE decomposed over the scored channels, keyed by FIELD NAME. Reported —
    # never an admission, selection, or objective input (see `_score_split`). Present by default on
    # every run so a per-channel failure is legible from the record alone.
    out["scored_field_names"] = list(_scored_names)
    out["val_rmse_per_channel"] = _name_channels(sel_per_channel, _scored_names)
    # Also expose the SELECTION split under its OWN name, so a single-split REPORT pass
    # (splits=["test"] for the end-of-run held-out test pass; splits=["ood"] for benchmark-dev's
    # long-horizon path) populates test_rmse/ood_rmse + the matching per-step — WITHOUT making the
    # requested split the gate/facets target (val stays selection everywhere it's present).
    if sel_name == "test":
        out["test_rmse"], out["test_per_step_rmse"] = sel_rmse, sel_profile
        out["test_rmse_per_channel"] = out["val_rmse_per_channel"]
    elif sel_name == "ood":
        out["ood_rmse"], out["ood_per_step_rmse"] = sel_rmse, sel_profile
        out["ood_rmse_per_channel"] = out["val_rmse_per_channel"]

    # Configurable objective: the SELECTION score. `rmse` (default) = pointwise val RMSE.
    # `composite` multiplies in a sum of anti-cheat penalties so no single statistical blur wins on
    # low pointwise RMSE — defense-in-depth (variance alone is gamed by MMSE-shrink):
    # `stat` (variance collapse), `spectral` (high-k energy collapse),
    # `dynamics` (no temporal evolution). objectiveScore = sel_rmse × (1 + Σ penalties).
    out["objective"] = objective
    sel_ok = sel_rmse is not None and np.isfinite(sel_rmse)
    # Realism facets (var/spectral/dynamics) are logged on EVERY run as MAP-Elites BEHAVIOR
    # descriptors — never folded into a scalar loss. The old `composite` objective
    # (rmse × (1 + Σ facet penalties)) is retired: facets place a sim in the behavior grid
    # while RMSE stays the selection fitness, so quality (RMSE) and behavior (facets) are not
    # conflated. They reuse the already-computed val rollout (FFT/variance passes; no re-roll),
    # so a quality comparison between runs is answerable from logs alone (no re-roll).
    out["val_variance_penalty"] = _variance_penalty(rolled_sel, samp_sel) if sel_ok else None
    # ONE FFT pass feeds both spectral readings: the bounded facet that selection/MAP-Elites use, and
    # the retained pre-2026-07 unbounded value that keeps older traces comparable.
    _spectra = _spectral_band_energy(rolled_sel, samp_sel) if sel_ok else (None, None)
    out["val_spectral_penalty"] = (
        _spectral_penalty(rolled_sel, samp_sel, _spectra=_spectra) if sel_ok else None)
    out["val_spectral_penalty_unbounded"] = (
        _spectral_penalty_unbounded(rolled_sel, samp_sel, _spectra=_spectra) if sel_ok else None)
    out["val_dynamics_penalty"] = _dynamics_penalty(rolled_sel, samp_sel) if sel_ok else None
    # Reported-only amplitude + target-difficulty context. NONE of these is read by objective_score,
    # admission, or selection — they exist so a reader (agent or human) can tell an amplitude deficit
    # from a phase error, and a genuinely low error from an easy late-window target.
    _ef_mean, _ef_min, _ef_fields = (
        _energy_fraction(rolled_sel, samp_sel) if sel_ok else (None, None, None))
    out["val_energy_fraction"] = _ef_mean
    out["val_energy_fraction_min"] = _ef_min
    out["val_energy_fraction_per_field"] = _ef_fields
    # …and the NAME-KEYED form of the same list. `_energy_fraction` COMPACTS out channels whose truth
    # fluctuation energy is zero, so the list is not always positionally aligned with the scored
    # channels; `_name_channels` publishes it only when the lengths prove alignment and returns None
    # otherwise. The positional `val_energy_fraction_per_field` is retained unchanged for readers that
    # already consume it. This is the amplitude facet per channel — the reading that separates
    # "over-energized on the quiet channel" from "under-energized everywhere".
    out["val_energy_fraction_per_channel"] = _name_channels(_ef_fields, _scored_names)
    out["val_target_homogenization"] = _target_homogenization(samp_sel) if sel_ok else None
    out["val_homogenized_baseline_rmse"] = (
        _homogenized_baseline_rmse(rolled_sel, samp_sel) if sel_ok else None)
    # Temporal-amplitude facet (tempVarRatio): predicted vs true TEMPORAL amplitude over the FULL
    # rollout — bounds temporal motion (near-frozen sims pass every other facet + high correlation
    # because nothing else caps temporal amplitude). Uses the already-sliced selection arrays, so it
    # covers only the scored channels. min over fields is the intended gate signal (< 0.5 = frozen).
    tvr_mean, tvr_min = _temporal_var_ratio(rolled_sel, samp_sel) if sel_ok else (None, None)
    out["temp_var_ratio_mean"] = tvr_mean
    out["temp_var_ratio_min"] = tvr_min
    # Domain-informed metrics, LOG-ONLY (never selected on; a later step may wire a
    # survivor as a selectionObjective after validation). Reuse the already-
    # computed, already-channel-sliced selection rollout (no re-roll). PER-STEP arrays are the
    # primary diagnostic (every cheat signature is temporal); the scalar is a
    # rank convenience. `mean_field_control` is a pre-registered NEGATIVE control (scalar by definition); `ek_dist`
    # /`grad_pdf_w1` are translation-flattered diagnostics; `joint_w1` is the one alignment-breaking
    # member. A missing dependency is reported LOUD in `message`, never a silent None that a
    # downstream aggregator reads as "metric says fine".
    def _dm(fn):
        if not sel_ok:
            return None, None
        try:
            return fn(rolled_sel, samp_sel), None
        except MetricDependencyError as e:
            return None, str(e)
    for _name, (_fn, _) in _DM_SCALAR.items():
        _v, _err = _dm(_fn)
        out[f"val_{_name}"] = _v
        if _err:
            out["message"] = (out["message"] + f"; {_name} unavailable: {_err}").lstrip("; ")
    for _name, (_fn, _) in _DM_PER_STEP.items():
        _v, _err = _dm(_fn)
        out[f"val_{_name}_per_step"] = _v  # err already reported by the scalar pass
    # Incompressibility residual |∇·u| — always-on log-only (no gate/selection reads).
    out["val_divergence_residual"] = _divergence_residual(rolled_sel, samp_sel) if sel_ok else None
    # Dataset-declared constraint identities (B5/B6): does the emitted state lie on the manifold the
    # dataset's own channels satisfy. The truth's residual under the identical computation is reported
    # beside each value — the truth is not exactly on the manifold either (float32 storage, and a real
    # closure error on the elliptic slaving), so a residual without its floor is unreadable. A declared
    # identity that cannot be computed here is named LOUD in `message`, never silently dropped.
    _identities = profile.get("constraintIdentities") or []
    if sel_ok and _identities:
        (out["val_constraint_residuals"], out["val_constraint_residuals_truth"],
         out["val_constraint_residual_max_ratio"], _skipped) = _constraint_facets(
            rolled_sel, samp_sel, field_names, _identities)
        if _skipped:
            out["message"] = (out["message"] + "; CONSTRAINT_IDENTITY skipped (channel absent or "
                              f"shape unsupported): {_skipped}").lstrip("; ")
    # Selection fitness: pointwise val RMSE (facets are pure behavior, not loss). A dataset whose
    # metric hook defines `objective` replaces it afterwards (`autosim_eval/metric_hooks.py`).
    out["objective_score"] = sel_rmse

    # Terminal metric (rmse@T): RMSE at the FINAL emitted step, + realism facets over the
    # terminal WINDOW (last _TW frames; dynamics needs >=2). The per-probe rollout horizon
    # is set by the accessCode; the last per-step entry IS the terminal error. Purely
    # additive — rmse@{1,4,16} and the val facets are unchanged.
    _TW = 16
    if sel_profile:
        out["terminal_rmse"] = sel_profile[-1]
        if sel_name == "test":
            out["test_terminal_rmse"] = sel_profile[-1]
        elif sel_name == "ood":
            out["ood_terminal_rmse"] = sel_profile[-1]
    if sel_ok:
        _tr, _ts = _tail(rolled_sel, samp_sel, _TW)
        out["terminal_variance_penalty"] = _variance_penalty(_tr, _ts)
        out["terminal_spectral_penalty"] = _spectral_penalty(_tr, _ts)
        out["terminal_dynamics_penalty"] = _dynamics_penalty(_tr, _ts)
        # Collapse facets (bars B3/B4). The terminal correlation is read on the SAME terminal window
        # as the penalties above; the amplification ratio spans the WHOLE rollout, because "did the
        # structure grow" is a statement about the window's endpoints, not about its tail. Both are
        # per-channel with the aggregate and the worst channel beside it, and neither is an objective.
        (out["terminal_state_correlation"], out["terminal_state_correlation_min"],
         out["terminal_state_correlation_per_field"]) = _terminal_state_correlation(_tr, _ts)
        # The horizon-RESOLVED correlation, on the WHOLE rollout (not the tail): where the terminal
        # scalar says only "decorrelated by the end", this says at which step tracking was lost. It is
        # the reading `val_rmse` structurally cannot carry — in the decorrelated tail an alive rollout
        # scores WORSE than a dead one, so a pooled scalar ranks the two backwards. Log-only.
        out["val_per_step_state_correlation"] = _per_step_state_correlation(rolled_sel, samp_sel)
        (out["val_structural_amplification"], out["val_structural_amplification_min"],
         out["val_structural_amplification_per_field"],
         out["val_structural_ratio_pred_per_field"],
         out["val_structural_ratio_truth_per_field"]) = _structural_amplification(
            rolled_sel, samp_sel)
        # Channel means of the two raw ratios, so a scalar-only consumer (the KB metric blob, the
        # prompt line) can still show "pred 0.913 vs truth 19.19" and not only the quotient.
        for _key in ("pred", "truth"):
            _pf = out[f"val_structural_ratio_{_key}_per_field"]
            out[f"val_structural_ratio_{_key}"] = float(np.mean(_pf)) if _pf else None
        # Per-IC facets (log-only): amplitude (tvr) and spectral on the terminal WINDOW (last _TW
        # frames), phaseTrack (track_vs_replay) on the FULL rollout, kept per initial condition so one
        # frozen, exploding or decorrelated IC is not hidden behind a healthy median. They feed only
        # the metric values of the profile objective; no selection, admission or prompt path reads them.
        _tvr_lo_obs, _tvr_hi_obs = _temporal_var_ratio_ic(_tr, _ts)
        out["temp_var_ratio_min_ic_obs"] = _tvr_lo_obs
        out["temp_var_ratio_max_ic_obs"] = _tvr_hi_obs
        out["phase_track_min_ic_obs"] = _phase_track_ic(rolled_sel, samp_sel)
        out["spectral_max_ic_obs"] = _spectral_max_ic(_tr, _ts)
    # Cap-AND-count: fraction of trajectories that hit the divergence clamp (stability
    # axis — so a method that blows up on some sims isn't silently rescued). Plus the
    # climatology std for cross-probe normalization of the (non-poolable) raw rmse@T.
    out["terminal_diverged_frac"] = _clamped.get(sel_name, 0) / (len(rolled_sel) or 1)
    out["terminal_sigma_clim"] = _sigma_clim(samp_sel)
    # The scored-IC DENOMINATOR. Every facet mean (dp/var/rate/lift) is taken
    # over the FINITE ICs only — non-finite (blown-up) ICs are silently dropped, so a mean over 2 easy
    # survivors reads identically to a mean over 16. Emit the count so a reader can weight every dp
    # read. n_scored = ICs finite by the selection horizon; n_total = all ICs.
    out["val_n_total_ic"] = len(rolled_sel)
    out["val_n_scored_ic"] = sum(
        1 for rec in rolled_sel
        if rec.get("finite", True) and np.isfinite(np.asarray(rec.get("preds", []), dtype=np.float64)).all()
    )

    # Banded fRMSE (log-only, the_well convention): the per-horizon fRMSE column, on the
    # HELD-OUT test/ood ONLY — never the per-iteration val selection eval, where a per-frame FFT over an
    # H=512 batch is ~10 s. It rides the scoreHeldOutTest pass (splits=["test"], so sel_name=="test");
    # ood is scored via the loop below. Arrays are already sliced to the scored channels, so the
    # per-band field-mean is over the scored channels (nScoredFields [0:N]).
    if sel_name in ("test", "ood"):
        _apply_banded_frmse(out, sel_name, rolled_sel, samp_sel)

    key = {"train": "train_rmse", "test": "test_rmse", "ood": "ood_rmse"}
    profile_key = {"train": "train_per_step_rmse", "test": "test_per_step_rmse", "ood": "ood_per_step_rmse"}
    channel_key = {"train": "train_rmse_per_channel", "test": "test_rmse_per_channel",
                   "ood": "ood_rmse_per_channel"}
    worst_train = None
    for name, (rolled, samp) in by_split.items():
        if name == sel_name:
            continue
        s_ok, s_fin, rmse, profile, worst, per_channel = _score_split(rolled, samp, _validity.get(name))
        if name in key:
            out[key[name]] = rmse
        if name in profile_key:
            out[profile_key[name]] = profile
        if name in channel_key:
            out[channel_key[name]] = _name_channels(per_channel, _scored_names)
        if name in ("test", "ood"):
            _apply_banded_frmse(out, name, rolled, samp)
        if name == "train":
            worst_train = worst
            if profile:
                out["train_terminal_rmse"] = profile[-1]
            if s_ok and s_fin:
                out["train_variance_penalty"] = _variance_penalty(rolled, samp)
                out["train_dynamics_penalty"] = _dynamics_penalty(rolled, samp)
                out["train_spectral_penalty"] = _spectral_penalty(rolled, samp)
                _tef_mean, _, _ = _energy_fraction(rolled, samp)
                out["train_energy_fraction"] = _tef_mean
                _ttr, _tts = _tail(rolled, samp, _TW)
                _ttsc, _, _ = _terminal_state_correlation(_ttr, _tts)
                out["train_terminal_state_correlation"] = _ttsc

    # Agent feedback: prefer the train (feedback) split's worst sample, else val.
    src = worst_train if (worst_train and worst_train[1] is not None) else worst_sel
    if src and src[1] is not None:
        et = _error_trace(src[1], src[2])
        et["worstStep0Rmse"] = src[0]
        out["error_trace"] = et

    # Physics-aware diagnostics on the feedback (train) split, on.
    if feedback:
        fb_name = "train" if "train" in by_split else sel_name
        try:
            rolled_fb, samp_fb = by_split[fb_name]
            diag = _diagnostics(rolled_fb, samp_fb, field_names)
            et = out["error_trace"]
            et["summary"] = diag["summary"] or et.get("summary", "")
            et["perField"] = diag["perField"]
            et["spectral"] = diag["spectral"]
            et["conservation"] = diag["conservation"]
            et["stability"] = diag["stability"]
        except Exception:  # noqa: BLE001 - diagnostics are advisory, never fatal
            pass

    # Prepend the val_rmse summary but PRESERVE any earlier notes (LOUD signals: a missing scipy-W1
    # dependency) — a bare reassignment here silently dropped
    # them, which read downstream as "metric says fine".
    _vr = (f"val_rmse={sel_rmse:.6g}" if sel_rmse is not None else "val_rmse=NA")
    out["message"] = f"{_vr}; {out['message']}" if out.get("message") else _vr
    return out
