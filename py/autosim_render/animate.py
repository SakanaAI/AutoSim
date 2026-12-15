"""Render rollout-comparison animations: real vs model, error over time.

Fixed framework logic: load a real
trajectory, roll the model's ``rollout`` forward, and render an mp4 with
ground-truth / prediction / |error| fields plus a VRMSE-over-time line. Costly,
so it is generated on demand and cached on disk by the caller.

Defaults: a longer horizon and MULTIPLE trajectories per simulation (different
seeds → genuinely different rollouts, since one trajectory is often dull).

Request: {datasetId, accessCode?, runCode, outPath, nSteps?, nSamples?, fps?, field?, seed?,
          layout? ("single"|"grid"), agent?, language? ("python"|"julia")}
Response: {ok, paths[], path, count, format, steps, meanRmse, message}
Title: "<agent> · <dataset> · t=<step>" (moving step counter), every layout.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np


def configure_writer():
    """THE shared animation-writer resolver — every mp4 driver must go through this.

    Prefer mp4 via the **imageio-ffmpeg** binary; fall back to GIF (pillow). Resolving the binary
    explicitly matters: matplotlib's `FFMpegWriter` otherwise does a bare `ffmpeg` PATH lookup, and
    on a host where `~/.local/bin` is only on PATH for interactive shells (`.profile`), every
    non-interactive render fails. Returns
    `(writer_name, ext)` for `anim.save(path, writer=writer_name, fps=...)`.

    Enforced by `py/autosim_render/tests/test_ffmpeg_resolver.py`: any module that saves an animation
    must import this rather than hardcode a writer.
    """
    import matplotlib
    matplotlib.use("Agg")
    try:
        import imageio_ffmpeg
        matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
        from matplotlib.animation import writers
        if writers.is_available("ffmpeg"):
            return "ffmpeg", "mp4"
    except Exception:  # noqa: BLE001
        pass
    return "pillow", "gif"


def _apply_theme() -> dict[str, Any]:
    """Set the figure theme: a white page with dark-gray text and hairline axes. Signed fields use
    RdBu_r, non-negative fields use Blues, and the |error| panel uses Greys (zero error is white)."""
    import matplotlib.pyplot as plt
    from cycler import cycler
    ink, muted, rule = "#1c2026", "#7a7a7a", "#c2c2c2"
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "axes.edgecolor": rule, "axes.labelcolor": ink, "axes.titlecolor": ink,
        "text.color": ink, "xtick.color": muted, "ytick.color": muted,
        "xtick.labelcolor": muted, "ytick.labelcolor": muted,
        "grid.color": "#e9e9e9", "legend.frameon": False,
        "axes.titleweight": "normal", "figure.titleweight": "normal",
        "font.family": "sans-serif",
        "font.sans-serif": ["Lexend", "Helvetica Neue", "Helvetica", "Arial", "Liberation Sans",
                            "DejaVu Sans"],
        # Per-field RMSE lines: blue end of RdBu, then muted slate, sage, gold and gray.
        "axes.prop_cycle": cycler(color=["#2166ac", "#7e97b5", "#8da079", "#d3b46b", "#b7b7b7",
                                         "#4393c3"]),
    })
    return {"field": "RdBu_r", "seq": "Blues", "err": "Greys", "line": "#c72828",
            "field_lw": 1.3, "field_alpha": 0.95, "ink": ink, "muted": muted, "rule": rule}


# fit(train) settings: how many trajectories to calibrate on, at what horizon, and a seed base OFFSET
# from the render seeds so fitting and rendering do not draw the same trajectories.
_FIT_SAMPLES = 4
_FIT_HORIZON = 16
_FIT_SEED_BASE = 100_000


def load_simulation_namespace(run_code: str, language: str | None = None):
    """Load a candidate's ``rollout`` (+ optional ``fit``) for rendering, in EITHER language.

    Returns ``(ns, error_message)``: exactly one is non-None. ``ns`` is the same
    ``{"rollout": callable, "fit": callable|None}`` shape both call sites already expect, so
    ``_maybe_fit`` and ``_rollout_frames`` stay language-agnostic.

    PYTHON is byte-for-byte the previous inline behaviour: ``exec(compile(...))`` into a fresh
    namespace named ``_simulation``, with the same failure message. It is the default and the
    fallback for any unrecognised language, so no python render can change.

    JULIA reuses the EVAL child's own loader (``autosim_eval.simulation_runner._load_julia``) rather
    than a second juliacall wrapper. That function already owns the parts that are easy to get
    subtly wrong — the ``jl.applicable`` probe for the optional fifth static-fields argument, the
    single fallback to the legacy four-argument contract, and the numpy round-trip
    (``np.ascontiguousarray(..., dtype=np.float64)``). A private copy here would drift from the
    contract the eval scores against, and a render that rolls a candidate DIFFERENTLY from the eval
    is the render-honesty defect this module exists to avoid. It wants ``run_code.jl`` on disk, so
    the source is written to a scratch directory that is removed again immediately.

    A julia simulation without a staged rollout npz can therefore be re-rolled; a python ``exec`` of
    julia source would end in a SyntaxError.

    Note the sandbox posture, which this does not change: the render path is a TRUSTED framework
    path and runs candidate code with no bwrap and no audit hook — that was already true of every
    python render. It is NOT the eval, whose ``_julia_eval_guard`` refuses an unsandboxed julia run;
    that guard exists because juliacall is invisible to the CPython audit hook that the eval falls
    back on, and the render has no audit hook to be blind in the first place.
    """
    ns: dict[str, Any] = {"__name__": "_simulation"}
    if (language or "python").lower() == "julia":
        import shutil  # noqa: PLC0415 - julia renders only
        import tempfile  # noqa: PLC0415 - julia renders only

        scratch = tempfile.mkdtemp(prefix="autosim_render_jl_")
        try:
            with open(os.path.join(scratch, "run_code.jl"), "w", encoding="utf8") as fh:
                fh.write(run_code)
            from autosim_eval.simulation_runner import _load_julia  # noqa: PLC0415 - julia renders only

            ns = _load_julia(scratch)
        except Exception as e:  # noqa: BLE001 - a load failure is a render result, not a crash
            return None, f"julia simulation load failed: {type(e).__name__}: {e}"
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
        if not callable(ns.get("rollout")):
            return None, "simulation defines no callable rollout"
        return ns, None

    try:
        exec(compile(run_code, "<simulation>", "exec"), ns)  # noqa: S102
    except Exception as e:  # noqa: BLE001
        return None, f"simulation compile failed: {type(e).__name__}: {e}"
    if not callable(ns.get("rollout")):
        return None, "simulation defines no callable rollout"
    return ns, None


def _maybe_fit(ns, dataset_id, n_steps, field_names=None):
    """Mirror the eval/simulation-run contract: if the simulation defines fit(), call it on the TRAIN
    split (with targets) BEFORE any rollout — otherwise a fit()-dependent sim renders its UNFITTED
    fallback, not the fitted sim the eval actually scored (fit-only sims that share an unfitted
    fallback even render bit-identical mp4s). Best-effort: a fit failure / no train data degrades to
    unfitted, never aborts the render. Runs ONCE per sim (fit mutates module state), like the eval.

    Returns ``(fit_status, warning)`` where ``fit_status`` is one of
    ``"fitted" | "no_fit_defined" | "fit_skipped_no_data" | "fit_failed"`` and ``warning`` is a human
    string for the two degraded states, else ``None``.

    Why a status and not just the warning: a healthy fit AND a sim with no fit() both produce NO
    warning, so ``fitWarning`` alone cannot tell "rendered fitted" from "rendered unfitted because there
    was nothing to fit" — a consumer had to AST-parse ``runCode`` to disambiguate. ``fit_status``
    resolves it at the source."""
    fit = ns.get("fit")
    if not callable(fit):
        return "no_fit_defined", None
    from .trajectory import load_trajectory
    horizon = min(n_steps, _FIT_HORIZON)
    train = []
    for s in range(_FIT_SAMPLES):
        try:
            train.append(load_trajectory(dataset_id, n_out=horizon, seed=_FIT_SEED_BASE + s,
                                        field_names=field_names))
        except Exception:  # noqa: BLE001
            continue
    if not train:
        return "fit_skipped_no_data", "fit() skipped: no train trajectories loaded (rendering unfitted)"
    try:
        fit(train)
        return "fitted", None
    except Exception as e:  # noqa: BLE001
        return "fit_failed", f"fit() failed ({type(e).__name__}: {e}); rendering unfitted"


def fit_provenance_fields() -> dict[str, Any]:
    """Constant fit-policy fields attached to every render response, so a ``RENDER_PROVENANCE`` sidecar
    can attest what the render's fit() *used* — which is NOT the scorer's ``train_fit.npz``:
    the render draws its own trajectories via ``load_trajectory`` at ``_FIT_SEED_BASE + s``, truncated to
    ``_FIT_HORIZON``. Paired with ``fitStatus`` in every render response."""
    return {"fitSplit": "val_drawn", "fitSeedBase": _FIT_SEED_BASE, "fitHorizon": _FIT_HORIZON}


# A frame whose error exceeds this multiple of the MEDIAN frame's error is an outlier: it is
# unreadable at any colour scale, and letting it set vmax makes every other frame black.
ERR_OUTLIER_K = 20.0
#: per-frame SPATIAL percentile. A handful of hot pixels must not set a frame's brightness.
ERR_SPATIAL_PCT = 99.5
# max(rmse)/last(rmse) beyond which a linear axis cannot resolve the terminal value. Measured:
# ten honest renders span [1.03, 2.37]; 70704 sits at 1.2e5. Any cut in between works.
LOG_AXIS_MAX_OVER_LAST = 10.0


def robust_error_vmax(errf, k: float = ERR_OUTLIER_K, precomputed: float | None = None) -> float:
    """Colour vmax for the |error| panel: the largest frame that is not an OUTLIER.

    A global `max(errf)` lets ONE catastrophic frame compress every other frame to black. Measured on
    one candidate: `first == max`, `argmax == 0` (RMSE 7108.33), terminal error 0.058 — so
    every frame after the first drew at ~1e-5 of the scale. The |error| panel was pure black and the
    animation read as near-perfect late-time tracking, while `testTerminalRmse` (0.0828) was WORSE
    than climatology (0.0799).

    Rule (TWO axes, TWO statistics): per frame take the `ERR_SPATIAL_PCT` SPATIAL
    percentile, then drop frames whose value exceeds `k` x the MEDIAN of those, then take the max of
    what remains.

    Neither statistic alone suffices, and each axis needs the one matching its unit:
      * a POOLED pixel percentile misses the frame-outlier case — one bad frame of 64 is 1.6% of the
        pixels, above any sane tail (70704: `argmax == 0`, every later frame drew at ~1e-5 of scale);
      * a per-frame MAX misses the pixel-outlier case — two hot pixels present in EVERY frame each set
        their own frame's max, so no frame is ever an outlier (one measured candidate:
        vmax 500 vs a typical late error of 0.96, i.e. the late panel drew at 1.9e-3 of scale, black,
        while its RMSE curve rose monotonically 0.05→0.5 — honest by every temporal test).

    On an honest rollout (monotone growth) no frame is an outlier, so this is `max` of the per-frame
    percentiles and nothing meaningful changes. The clipped frames' magnitude is still reported by the
    RMSE panel.
    """
    # A replayed artifact carries the vmax the SCORER computed on fp32 frames, before the fp16
    # cast. Re-deriving it from fp16 is unsound — fp16's max finite is 65504, and a diverged rollout
    # (70704's |error| exceeds it) saturates to `inf` in exactly the frames this outlier rule is judging.
    # The viewer must READ the decision, never recompute it from lossy data. Same hazard as computing a
    # colour scale from a re-roll: a threshold chosen on data nobody scored.
    if precomputed is not None:
        return float(precomputed)

    e = np.asarray(errf, dtype=float)
    if e.size == 0:
        return 1e-12
    # A colour scale must be computed on FINITE values only. A staged fp16 frame saturates a large
    # error/field to `inf` (fp16 max finite = 65504; a julia cyl solver's unclipped pressure ~1e5 casts
    # to inf — 81402/s003 had 14936 inf pixels), and a bare `np.percentile` returns `inf` the moment the
    # rank lands in that tail → `vmax=inf` → imshow normalises every real value to ~0 and the TRUTH panel
    # goes blank. So `inf`→`nan` before the percentile/median and use nan-aware stats; the non-finite
    # pixels themselves still DRAW (clipped to the over-colour), which is the honest "this blew up" look —
    # they just don't get to SET the scale. Same rule as the frame-outlier rejection below, one axis up.
    absf = np.abs(e)
    absf = np.where(np.isfinite(absf), absf, np.nan)
    # TWO axes, TWO statistics, composed. Per-frame we take a high SPATIAL percentile, not the max:
    # One measured candidate has a monotone RMSE curve (honest by every temporal test) and
    # a black |error| panel, because two hot PIXELS set every frame's max, so no frame is ever an
    # outlier. Then across frames we reject outliers, which is what catches 70704's frame 0.
    # A single pooled pixel percentile does NOT work: one bad frame of 64 is 1.6% of the pixels,
    # above any sane tail. Each axis needs the statistic that matches its unit.
    if e.ndim > 1:
        flat = absf.reshape(e.shape[0], -1)
        allnan = np.all(np.isnan(flat), axis=1)             # an all-inf frame has no finite percentile
        per_frame = np.full(flat.shape[0], np.nan)
        if not np.all(allnan):
            per_frame[~allnan] = np.nanpercentile(flat[~allnan], ERR_SPATIAL_PCT, axis=1)
    else:
        per_frame = absf
    per_frame = per_frame[np.isfinite(per_frame)]           # drop all-inf frames from the scale decision
    if per_frame.size == 0:                                 # nothing finite anywhere → nominal floor
        return 1e-12
    med = float(np.median(per_frame))
    if med <= 0:                                   # degenerate (mostly-zero error): fall back to max
        return max(float(np.max(per_frame)), 1e-12)
    keep = per_frame[per_frame <= k * med]
    return max(float(np.max(keep)) if keep.size else float(np.max(per_frame)), 1e-12)


#: Frames held in memory while a run's samples share one colour scale. Above this we fall back to
#: per-sample scales rather than risk the render OOMing — and we SAY SO (a silent fallback here would be
#: the same class of bug the shared scale exists to remove).
FRAME_BUDGET_BYTES = 1024 * 1_000_000


def shared_error_vmax(errfs) -> float:
    """One colour scale for a run's samples: the MAX of the per-sample robust vmaxes.

    NOT `robust_error_vmax(concat(errfs))`. `robust_error_vmax` rejects frames above `ERR_OUTLIER_K` x
    the MEDIAN frame max; concatenating three samples lets two calm ones drag that median down, so a
    genuinely blown sample gets rejected as an outlier of the pooled set and its scale is lost. Taking
    the max of per-sample values keeps each sample's own outlier judgement intact.

    Why shared at all: sample panels of one run are read side by side. Per-file scales meant identical
    residuals rendered in different shades (measured spread 3.76x). Comparability is a WITHIN-RUN
    property — a scale shared ACROSS runs can never work, because different runs have different truths
    and one diverging run would compress every honest one to invisibility.
    """
    vs = [robust_error_vmax(e) for e in errfs]
    return max(vs) if vs else 1e-12


def fits_in_frame_budget(sample_nbytes: int, n_samples: int, budget: int | None = None) -> bool:
    """Can we hold every sample's frames at once?

    We must HOLD them: computing `emax` from a first roll and then re-rolling to draw would colour a
    trajectory nobody saw. The eval child seeds no RNG (no `np.random.seed`, no `PYTHONHASHSEED`) and
    there is no BLAS thread pinning, so a second roll is not guaranteed to reproduce the first.

    `budget=None` reads `FRAME_BUDGET_BYTES` **at call time**. A default argument would bind it at import
    and silently ignore every later change — the module global, and any test that sets it, would have no
    effect while the function looked configurable. (That is exactly how the first version of this shipped;
    the fallback branch was unreachable and its test failed for a reason that was not the test's.)
    """
    if budget is None:
        budget = FRAME_BUDGET_BYTES
    return sample_nbytes * max(n_samples, 1) <= budget


def divergence_note(meta: dict) -> str:
    """A caption clause for a rollout that stopped early, or `""`.

    `_rollout_frames` breaks on the first non-finite frame and returns the finite prefix. Without this,
    a rollout that diverged at step 6 of 300 rendered 6 frames and reported "6 steps" — indistinguishable
    from a request for 6. Eval is guarded (`_horizon_mismatch` refuses to score a short roll); a render is
    not, and a render has no scorer to contradict it. A length must be RECORDED, never inferred from the
    frame count.

    A dataset shorter than the request is NOT a divergence — `requested` is already capped by the
    trajectory's own length, so conflating them would caption a short dataset as a diverged rollout.
    """
    d = meta.get("diverged_at")
    if d is None:
        return ""
    return f"DIVERGED at step {d} of {meta['requested']} (rendered the finite prefix)"


def rmse_axis(rmse) -> tuple:
    """`(scale, lo, hi)` for the rollout-RMSE panel: `"linear"` or `"log"`.

    Same defect on the other panel: `set_ylim(0, max(rmse)*1.1)` puts a terminal RMSE of 0.06 at 1e-5
    of an axis whose top is 7108. Switch to log exactly when the linear axis cannot resolve the
    TERMINAL value — i.e. on `max/last`, the statistic that actually separates the corpus. Keying on
    `max/min` instead would put every honest rollout on a log axis, because error starts near zero.
    """
    xs = [float(x) for x in rmse if np.isfinite(x)]
    if not xs:
        return "linear", 0.0, 1e-12
    hi, last = max(xs), xs[-1]
    pos = [x for x in xs if x > 0]
    if pos and last > 0 and hi / last > LOG_AXIS_MAX_OVER_LAST:
        return "log", min(pos) * 0.5, hi * 2.0          # never log(0): floor on the positive min
    return "linear", 0.0, hi * 1.1 + 1e-12


_SLICE_AXIS_NAMES = ("x", "y", "z")


def _plane_index(volume_shape):
    """`(axis, index)` of the drawn plane of a volume: the mid-plane of the last spatial axis."""
    return 2, int(volume_shape[2]) // 2


def slice_caption(volume_shape):
    """The panel caption for the drawn plane, e.g. `" \u00b7 y=64 mid-plane slice (x-z plane)"`.

    A 3D render draws ONE plane of a volume, and the same simulation can look converged on one cut and
    wrong on another. A picture that does not name its plane cannot be checked by a reader."""
    axis, idx = _plane_index(volume_shape)
    n = int(volume_shape[axis])
    kept = [nm for i, nm in enumerate(_SLICE_AXIS_NAMES) if i != axis]
    mid = " mid-plane" if idx == n // 2 else ""
    return f" \u00b7 {_SLICE_AXIS_NAMES[axis]}={idx}{mid} slice ({kept[0]}-{kept[1]} plane)"


def _prerolled_slice_note(traj):
    """Slice caption for a path whose frames were rolled elsewhere (`prerolled=` / `frames=`), where
    `_render_grid` has no freshly loaded trajectory to derive it from. Empty for 2D data."""
    try:
        vol = np.asarray(traj["data_out"])[0][..., 0]
    except Exception:  # noqa: BLE001 - a caption must never break a render
        return ""
    return slice_caption(vol.shape) if vol.ndim == 3 else ""


def _replay_slice_note(art, i):
    """Slice caption for a REPLAY, read from the artifact's own truth frames. Empty for 2D data."""
    try:
        truth, _pred = _replay_sample_arrays(art, i)
        vol = np.asarray(truth)[0][..., 0]
    except Exception:  # noqa: BLE001 - a caption must never break a render
        return ""
    return slice_caption(vol.shape) if vol.ndim == 3 else ""


def _field_plane(frame, field):
    """Reduce one channel of a rollout frame to a 2D [H,W] image for imshow. Selects `field` on the
    LAST axis, then: 1D spatial (X) -> one strip [X, 1]; 2D spatial -> as is; 3D spatial (X,Y,Z) -> one
    PLANE of the volume (the mid-plane of the last spatial axis); any other rank -> a LOUD ValueError.

    The old positional `frame[:, :, field]` silently mis-indexed a 3D field's Z axis and let imshow read
    F=4 as RGBA — a plausible, wrong picture. This asserts the geometry instead: the day a 3D dataset
    is activated, a render fails clearly rather than mislabeling a z-slice.
    (RMSE is computed over the full frame by the callers, so only the DRAWN plane is reduced here.)"""
    f = np.asarray(frame)[..., field]
    if f.ndim == 1:
        return f[:, None]
    if f.ndim == 2:
        return f
    if f.ndim == 3:
        axis, idx = _plane_index(f.shape)
        return np.take(f, idx, axis=axis)   # captioned by the renderer via `slice_caption`
    raise ValueError(f"render: field {field} has spatial rank {f.ndim} (expected 1D, 2D or 3D); "
                     f"shape {f.shape} cannot be drawn as an image")


def field_is_3d(sample_frame, field=0) -> bool:
    """True if a single field of this frame is a 3D volume (so the render shows a mid-plane slice).
    Used to caption the reduction. Never raises — an unhandled rank is caught loudly at draw time."""
    try:
        return np.asarray(sample_frame)[..., field].ndim == 3
    except Exception:  # noqa: BLE001
        return False


def _roll_multifield(fn, traj, n_steps, fields):
    """Roll `fn` ONCE and slice per requested field. Returns (fields, per, rmse) where per[f] holds
    {gt, pred, err, rmse} lists per step and `rmse` is the all-field per-step RMSE; None on a bad roll.
    Out-of-range fields are dropped; truncates at the first non-finite step (a blow-up).

    The ONE roll/slice implementation of the renderers, so there is a single place to be wrong about
    shapes or fields."""
    window = np.asarray(traj["data_in"], dtype=np.float64).copy()
    scalars = np.asarray(traj["scalars"], dtype=np.float64)
    dt = float(traj["dt"])
    data_out = np.asarray(traj["data_out"], dtype=np.float64)
    horizon = min(n_steps, data_out.shape[0])
    try:
        full = fn(window, scalars, dt, horizon)
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(full, np.ndarray) or full.shape != (horizon,) + data_out.shape[1:]:
        return None
    full = full.astype(np.float64, copy=False)
    avail = data_out.shape[-1]
    fields = [f for f in fields if 0 <= f < avail] or [0]
    per: dict[int, dict[str, list]] = {f: {"gt": [], "pred": [], "err": [], "rmse": []} for f in fields}
    rmse: list[float] = []
    for k in range(horizon):
        out, truth = full[k], data_out[k]
        if not np.all(np.isfinite(out)):
            break
        for f in fields:
            gp = _field_plane(truth, f)
            pp = _field_plane(out, f)
            e = np.abs(pp - gp)
            per[f]["gt"].append(gp)
            per[f]["pred"].append(pp)
            per[f]["err"].append(e)
            per[f]["rmse"].append(float(np.sqrt(np.mean(e ** 2))))
        rmse.append(float(np.sqrt(np.mean((out - truth) ** 2))))
    return fields, per, rmse


def _panel_scales(fields, per) -> tuple:
    """Per-field colour scales `(vlim, emax)`, both keyed by field, using the SAME robust rule as the
    single-field path. `emax[f]` = `robust_error_vmax` of |error|; `vlim[f]` =
    `shared_error_vmax([|gt|, |pred|])` so truth and sim stay comparable and a diverged pred can't grey
    out gt. Per-field, never cross-field: channels differ in magnitude and one scale washes the small
    one out."""
    vlim: dict = {}
    emax: dict = {}
    for f in fields:
        gt, pred = np.abs(np.stack(per[f]["gt"])), np.abs(np.stack(per[f]["pred"]))
        vlim[f] = max(shared_error_vmax([gt, pred]), 1e-12)
        emax[f] = max(robust_error_vmax(np.stack(per[f]["err"])), 1e-12)
    return vlim, emax


# A truth field with no value below this is treated as NON-NEGATIVE (physically ≥0, e.g. energy,
# density, pressure). Drawing it on a diverging map centred at 0 wastes ~half the colours on the
# never-occupied [-vlim, 0) half — measured 48.67–49.72% dead on euler `energy`.
SIGN_TOL = 1e-9
#: Lower spatial percentile for sequential field panels.  This deliberately
#: ignores a sparse solid-object footprint (foil/cylinder velocity is often
#: near zero there) while preserving zero for zero-heavy quantities such as a
#: mask.  The upper bound keeps the existing, more conservative 99.5th-percentile
#: rule because high-amplitude wake structures must remain visible.
FIELD_SPATIAL_LOW_PCT = 2.0


def _robust_field_vmin(field, k: float = ERR_OUTLIER_K) -> float:
    """Robust lower colour bound for one trajectory of a sequential field.

    Per frame, take a low spatial percentile so a small solid body cannot pin a
    positive freestream field to zero.  Across frames, reject a one-frame low
    outlier using the same multiplicative policy as ``robust_error_vmax``.  A
    zero-heavy field still returns exactly zero.
    """
    values = np.asarray(field, dtype=float)
    if values.size == 0:
        return 0.0
    finite = np.where(np.isfinite(values), values, np.nan)
    if values.ndim > 1:
        flat = finite.reshape(values.shape[0], -1)
        allnan = np.all(np.isnan(flat), axis=1)
        per_frame = np.full(flat.shape[0], np.nan)
        if not np.all(allnan):
            per_frame[~allnan] = np.nanpercentile(
                flat[~allnan], FIELD_SPATIAL_LOW_PCT, axis=1)
    else:
        per_frame = finite
    per_frame = per_frame[np.isfinite(per_frame)]
    if per_frame.size == 0:
        return 0.0
    med = float(np.median(per_frame))
    if med > 0:
        keep = per_frame[per_frame >= med / k]
    elif med < 0:
        keep = per_frame[per_frame >= k * med]
    else:
        keep = per_frame
    return float(np.min(keep)) if keep.size else float(np.min(per_frame))


def _field_cmap_scale(gt_frames, pred_frames, theme):
    """Per-field `(cmap, vmin, vmax)` for the truth+sim panels (drawn on ONE shared scale so they stay
    comparable).  The truth defines that shared scale: a prediction outside the reference range clips,
    rather than washing structure out of the measured data.  Its magnitude remains visible in the
    adjacent |error| panel.  Chosen from the TRUTH's sign:
      * signed truth  -> DIVERGING (`theme["field"]`, RdBu_r) symmetric about 0 — sign-preserving;
      * non-negative  -> SEQUENTIAL (`theme["seq"]`) over the truth's robust occupied range.  This
        keeps positive freestream variations visible even when a sparse solid body is near zero, while
        a zero-heavy field such as a mask still keeps zero as its floor.
    `gt_frames`/`pred_frames` are lists of 2D planes. Robust upper limit (drops a blow-up frame)."""
    gt = np.stack(gt_frames)
    gmin = float(np.min(gt))
    if gmin < -SIGN_TOL:
        vlim = max(shared_error_vmax([np.abs(gt)]), 1e-12)
        return theme["field"], -vlim, vlim
    hi = max(shared_error_vmax([gt]), 1e-12)
    lo = _robust_field_vmin(gt)
    if hi <= lo:
        pad = max(abs(hi) * 1e-6, 1e-12)
        lo -= pad
        hi += pad
    return theme.get("seq", "viridis"), lo, hi


# Grid render cap. A deep multichannel roll (shear 194 frames x 4 channels = 12 animated
# panels) can balloon the mp4 encode; when it does we cut the frame stride, NEVER a channel — a dropped
# channel is exactly the euler-shows-energy bug this layout exists to kill.
GRID_STRIDE = 1


def _render_grid(dataset_id, fn, n_steps, fields, fps, seed, theme, writer, fmt, out_path, sim_label,
                 agent=None, field_names=None, field_labels=None, stride=None,
                 prerolled=None, mean_rmse_override=None, rmse_note="", slice_note="", title_note="",
                 step_labels=None, agg_label=None, show_rmse=True):
    """Animate ALL channels: rows = fields, cols = [truth | simulation | |error|], plus a spanning
    RMSE-over-time panel — a BOLD all-field aggregate over FAINT per-field curves (the single-channel
    RMSE-curve fix). Per-channel field + error scales via `_panel_scales`.

    The multichannel counterpart of the single-field 2x2 `_render_single`. Same orientation as `_render_single` (no transpose), so a
    grid frame and a single frame of the same run agree. `stride` renders every Nth frame as a perf cap;
    channels are never dropped.

    `prerolled=(fields, per, rmse)` supplies frames from a REPLAY artifact — then no rollout
    runs and `mean_rmse_override` (the scorer's carried `val_rmse`) becomes the reported number, because
    a replay that recomputes its own metric from fp16 frames would be a new instrument."""
    stride = GRID_STRIDE if stride is None else max(1, int(stride))
    res: dict[str, Any] = {"ok": False, "path": "", "steps": 0, "meanRmse": None, "message": "", "layout": "grid"}
    if prerolled is not None:
        fields, per, rmse = prerolled
        requested = len(rmse)
    else:
        try:
            from .trajectory import load_trajectory
            traj = load_trajectory(dataset_id, n_out=n_steps, seed=seed, field_names=field_names)
        except Exception as e:  # noqa: BLE001
            res["message"] = f"trajectory load failed: {type(e).__name__}: {e}"
            return res
        rolled = _roll_multifield(fn, traj, n_steps, fields)
        if rolled is None:
            res["message"] = "rollout failed or produced a bad output shape"
            return res
        fields, per, rmse = rolled
        requested = min(int(n_steps), int(np.asarray(traj["data_out"]).shape[0]))
        if not slice_note and field_is_3d(np.asarray(traj["data_out"])[0]):
            slice_note = slice_caption(np.asarray(traj["data_out"])[0][..., 0].shape)
    n = len(rmse)
    if n < 2:
        res["message"] = f"too few valid steps ({n})"
        return res
    meta = {"requested": requested, "delivered": n, "diverged_at": n if n < requested else None}

    if not out_path.endswith(f".{fmt}"):
        out_path = os.path.splitext(out_path)[0] + f".{fmt}"
    _, emax = _panel_scales(fields, per)  # field scale is per-field via _field_cmap_scale (B-4); emax = |error|
    # Dataset-declared zero region (for example land): drawn in a neutral colour, named in the note,
    # and left out of the thin per-field RMSE curves, as the scorer leaves it out of the RMSE.
    region_label, region = zero_region(dataset_id, fields, per)
    if region is not None:
        _rmse_outside(per, fields, region)
        title_note = f"{title_note} · grey = {region_label}"
    if step_labels is not None:
        title_note = f"{title_note} · initialized {step_labels[0]}"

    def label(f):
        if field_labels and f < len(field_labels):
            return field_labels[f]
        if field_names and f < len(field_names):
            return field_names[f]
        return f"field {f}"

    who = agent or sim_label or "rollout"
    t_axis = list(range(1, n + 1))
    steps_idx = list(range(0, n, stride))
    if steps_idx[-1] != n - 1:
        steps_idx.append(n - 1)  # ALWAYS render the terminal frame (where freeze/drift is clearest)

    nf = len(fields)
    fig, update = _landscape_figure(fields, per, rmse, n, emax, theme, label, dataset_id, slice_note,
                                    title_note, sim_label=sim_label, region=region,
                                    step_labels=step_labels, agg_label=agg_label, show_rmse=show_rmse)
    return _save_grid(fig, update, steps_idx, fps, writer, out_path, LANDSCAPE_DPI, stride, res, meta,
                      mean_rmse_override, rmse, nf)


def _save_grid(fig, update, steps_idx, fps, writer, out_path, dpi, stride, res, meta, mean_rmse_override,
               rmse, nf):
    """Encode a grid figure and fill the result dict."""
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    n = len(rmse)
    ani = FuncAnimation(fig, update, frames=steps_idx, interval=1000 // max(fps, 1), blit=False)
    try:
        ani.save(out_path, writer=writer, fps=fps, dpi=dpi)
    except Exception as e:  # noqa: BLE001
        plt.close(fig)
        res["message"] = f"render failed ({writer}): {type(e).__name__}: {e}"
        return res
    plt.close(fig)
    note = divergence_note(meta)
    # A REPLAY carries the scorer's val_rmse as the reported number (recomputing from fp16 would be a
    # new instrument); a live roll reports the mean of the per-step curve it just drew.
    mean_rmse = float(mean_rmse_override) if mean_rmse_override is not None else float(np.mean(rmse))
    res.update(ok=True, path=out_path, steps=n, meanRmse=mean_rmse,
               diverged_at=meta.get("diverged_at"), layout="grid",
               message=f"grid {nf}ch x {len(steps_idx)}/{n} frames [dpi {dpi}, stride {stride}]"
                       + (f" — {note}" if note else ""))
    return res


# Grid layout. The figure is 12.8 in wide at 100 dpi, so clips are 1280 px wide with
# an even pixel height. Each channel is a block of three panels: data, simulation, |error|.
LANDSCAPE_DPI = 100
LANDSCAPE_W = 12.8
LANDSCAPE_BOX = 1.6  # width/height of the viewer's video area the layout is sized for


def _landscape_geometry(nf, plane_h, plane_w, show_rmse=True):
    """Pick the panel arrangement that gives the largest panels when the clip is fitted into a
    LANDSCAPE_BOX-shaped viewer area.

    Arrangements, as (rows, cols, position(channel, kind)):
      * "columns": one column per channel, rows data / simulation / |error|;
      * "rows": one row per channel, columns data / simulation / |error|.
    Wide fields and many channels come out as "columns" (shear_ds about 1.7:1, five square euler
    channels about 1.25:1); two square channels come out as "rows" (about 1.2:1), because a single
    row of six panels would be 2.8:1 and show every panel smaller.
    Returns a dict with the arrangement, panel size and figure height, all in inches."""
    # Text is sized for a clip shown at about 0.7x (1280 px drawn at ~900 px): 12 pt labels, 9.5 pt ticks.
    if show_rmse:
        left, right, top, gx, gy, strip_gap, strip_h, bottom = 0.55, 0.15, 0.62, 0.1, 0.42, 0.36, 0.8, 0.48
    else:
        left, right, top, gx, gy, strip_gap, strip_h, bottom = 0.55, 0.15, 0.62, 0.1, 0.42, 0.0, 0.0, 0.35
    options = {
        "columns": (3, nf, lambda f, k: (k, f)),
        "rows": (nf, 3, lambda f, k: (f, k)),
    }
    best = None
    for name, (rows, cols, pos) in options.items():
        cw = (LANDSCAPE_W - left - right - (cols - 1) * gx) / cols
        ih = cw * plane_h / max(plane_w, 1)
        height = top + rows * (ih + gy) + strip_gap + strip_h + bottom
        height = float(np.ceil(height * LANDSCAPE_DPI / 2) * 2 / LANDSCAPE_DPI)  # even pixel height
        shown = cw * min(1.0 / LANDSCAPE_W, 1.0 / (LANDSCAPE_BOX * height))  # panel width once fitted
        if best is None or shown > best["shown"] * 1.0001:
            best = dict(name=name, rows=rows, cols=cols, pos=pos, cw=cw, ih=ih, height=height, shown=shown,
                        left=left, top=top, gx=gx, gy=gy, strip_h=strip_h, bottom=bottom)
    return best


# |error| colour limit floor, as a fraction of the field's ground-truth range. A field the simulation
# reproduces almost exactly would otherwise be scaled to its own tiny maximum and drawn as dense dark
# speckle, which reads as a large error.
ERROR_FLOOR_FRACTION = 0.02


def simulation_caption(sim_label, step, step_labels=None):
    """Frame readout "V22 · t = 5" from a version id like "shear_ds-v22" (or "shear_ds-s022" of a run
    made before the `v` form); "Simulation · t = 5" for any other label. The dataset id is left out:
    the viewer names the dataset, and some dataset ids are internal codenames. With calendar
    `step_labels` (index 0 is the last input frame) the readout is "V22 · 2012-08 · lead 5"."""
    from autosim_eval.version_ids import parse_version_id  # noqa: PLC0415 - keeps the module import light
    parsed = parse_version_id(sim_label)
    who = f"V{parsed.number}" if parsed else "Simulation"
    if step_labels is not None and 0 <= step < len(step_labels):
        return f"{who} · {step_labels[step]} · lead {step}"
    return f"{who} · t = {step}"


def _landscape_figure(fields, per, rmse, n, emax, theme, label, dataset_id, slice_note="", title_note="",
                      sim_label=None, region=None, step_labels=None, agg_label=None, show_rmse=True):
    """Build the landscape figure and its frame-update function for `_render_grid`.

    Data and simulation share one colour scale per channel, taken from the data (`_field_cmap_scale`),
    with one thin colorbar under the simulation panel. |error| has its own colorbar. A narrow strip at
    the bottom shows RMSE over time: all fields in bold, each field thin. A muted readout at the top right
    names the version and step ("V22 · t = 5"). |error| limits have a floor of
    ERROR_FLOOR_FRACTION of the field's data range."""
    import matplotlib.pyplot as plt

    plane_h, plane_w = np.asarray(per[fields[0]]["gt"][0]).shape[:2]
    g = _landscape_geometry(len(fields), plane_h, plane_w, show_rmse=show_rmse)
    W, H = LANDSCAPE_W, g["height"]
    fig = plt.figure(figsize=(W, H))
    muted, ink_sim = theme.get("muted", "#7a7a7a"), theme["line"]
    kinds = ("Data", "Simulation", "|error|")
    emax = dict(emax)
    for f in fields:
        gt = np.stack(per[f]["gt"])
        finite = gt[np.isfinite(gt)]
        span = float(finite.max() - finite.min()) if finite.size else 0.0
        emax[f] = max(float(emax[f]), ERROR_FLOOR_FRACTION * span, 1e-12)
    mask = _object_mask(dataset_id, plane_h, plane_w)

    def rect(r, c):  # axes rectangle in figure fractions, row 0 at the top
        x = g["left"] + c * (g["cw"] + g["gx"])
        y_top = g["top"] + r * (g["ih"] + g["gy"])
        return [x / W, 1 - (y_top + g["ih"]) / H, g["cw"] / W, g["ih"] / H]

    def colorbar(ax, im, vmin, vmax):
        x0, y0, w0, _ = ax.get_position().bounds
        cax = fig.add_axes([x0 + 0.15 * w0, y0 - 0.13 / H, 0.7 * w0, 0.07 / H])
        cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[vmin, (vmin + vmax) / 2, vmax])
        cb.ax.tick_params(labelsize=9.5, length=2, colors=muted, pad=1.5)
        cb.ax.xaxis.set_major_formatter(plt.FormatStrFormatter("%.2g"))
        cb.outline.set_linewidth(0.4)
        cb.outline.set_edgecolor(theme.get("rule", "#c2c2c2"))

    images = []
    for fi, f in enumerate(fields):
        fcmap, fvmin, fvmax = _field_cmap_scale(per[f]["gt"], per[f]["pred"], theme)
        for k, key in enumerate(("gt", "pred", "err")):
            r, c = g["pos"](fi, k)
            ax = fig.add_axes(rect(r, c))
            cmap, vmin, vmax = (theme["err"], 0.0, emax[f]) if key == "err" else (fcmap, fvmin, fvmax)
            im = ax.imshow(per[f][key][0], cmap=cmap, origin="lower", vmin=vmin, vmax=vmax, animated=True,
                           aspect="equal")
            images.append((im, f, key))
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if mask is not None and key != "err":
                ax.contour(mask.astype(float), levels=[0.5], colors=[ink_sim], linewidths=0.8)
            if region is not None:
                _zero_region_overlay(ax, region)
            # Labels: the kind on the outer edge of the kind axis, the channel on the other.
            kind_color = ink_sim if k == 1 else theme.get("ink", "#1c2026")
            if g["name"] == "columns":
                if r == 0:
                    ax.set_title(label(f), fontsize=12)
                if c == 0:
                    ax.set_ylabel(kinds[k], fontsize=12, color=kind_color)
            else:
                if r == 0:
                    ax.set_title(kinds[k], fontsize=12, color=kind_color)
                if c == 0:
                    ax.set_ylabel(label(f), fontsize=12)
            if key != "gt":
                colorbar(ax, im, vmin, vmax)

    agg_line = None
    field_lines = []
    if show_rmse:
        strip_y = g["bottom"] / H
        strip_x = g["left"] + 0.5  # room for the RMSE tick labels and axis label left of the strip
        rax = fig.add_axes([strip_x / W, strip_y, (W - strip_x - 0.2) / W, g["strip_h"] / H])
        _scale, _lo, _hi = rmse_axis(rmse)
        field_vals = [float(v) for f in fields for v in per[f]["rmse"][:n] if np.isfinite(v)]
        if field_vals:
            if _scale == "log":
                pos = [v for v in field_vals if v > 0]
                if pos:
                    _lo, _hi = min(_lo, min(pos) * 0.5), max(_hi, max(pos) * 2.0)
            else:
                _hi = max(_hi, max(field_vals) * 1.1)
        if _scale == "log":
            rax.set_yscale("log")
        (agg_line,) = rax.plot([], [], color=ink_sim, lw=1.8, label=agg_label or "all fields")
        for f in fields:
            (ln,) = rax.plot([], [], lw=theme.get("field_lw", 0.9), alpha=theme.get("field_alpha", 0.5),
                             label=label(f))
            field_lines.append((f, ln))
        rax.set_xlim(1, n); rax.set_ylim(_lo, _hi)
        rax.set_ylabel("RMSE", fontsize=9.5)
        rax.set_xlabel("lead (steps after " + step_labels[0] + ")" if step_labels else "step", fontsize=9.5,
                       labelpad=1)
        rax.tick_params(labelsize=9.5, length=2)
        for side in ("top", "right"):
            rax.spines[side].set_visible(False)
        rax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), fontsize=9.5, ncol=len(fields) + 1, frameon=False,
                   borderaxespad=0.1, handlelength=1.5)

    note = (slice_note + title_note).strip(" ·")
    if note:
        fig.text(g["left"] / W, 1 - 0.17 / H, note, ha="left", va="center", fontsize=10, color=muted)
    # The readout has its own line above the column titles, so it never meets the last title.
    readout = fig.text(1 - 0.15 / W, 1 - 0.17 / H, simulation_caption(sim_label, 1, step_labels), ha="right",
                       va="center", fontsize=10, color=muted)
    t_axis = list(range(1, n + 1))

    def update(k):
        arts: list = [readout]
        for im, f, key in images:
            im.set_array(per[f][key][k])
            arts.append(im)
        readout.set_text(simulation_caption(sim_label, k + 1, step_labels))
        if agg_line is not None:
            agg_line.set_data(t_axis[: k + 1], rmse[: k + 1])
            arts.append(agg_line)
            for f, ln in field_lines:
                ln.set_data(t_axis[: k + 1], per[f]["rmse"][: k + 1])
                arts.append(ln)
        return arts

    return fig, update


def _rollout_frames(rollout, traj, n_steps, field):
    window = np.asarray(traj["data_in"], dtype=np.float64).copy()
    scalars = np.asarray(traj["scalars"], dtype=np.float64)
    dt = float(traj["dt"])
    data_out = np.asarray(traj["data_out"], dtype=np.float64)
    horizon = min(n_steps, data_out.shape[0])

    gt, pred, err_field, rmse = [], [], [], []
    try:
        full = rollout(window, scalars, dt, horizon)
    except Exception:  # noqa: BLE001
        return gt, pred, err_field, rmse
    if not isinstance(full, np.ndarray) or full.shape != (horizon,) + data_out.shape[1:]:
        return gt, pred, err_field, rmse
    full = full.astype(np.float64, copy=False)
    for step in range(horizon):
        out = full[step]
        truth = data_out[step]
        if not np.all(np.isfinite(out)):
            break
        g = _field_plane(truth, field)
        p = _field_plane(out, field)
        gt.append(g)
        pred.append(p)
        err_field.append(np.abs(p - g))
        rmse.append(float(np.sqrt(np.mean((out - truth) ** 2))))
    return gt, pred, err_field, rmse


def format_title(agent, dataset_id, sim_label, step):
    """The informative render title: "<agent> · <dataset> · t=<step>". `agent` falls back to the
    simulation label, then a generic "rollout", so a render always names who + what + when."""
    who = agent or sim_label or "rollout"
    return f"{who} · {dataset_id} · t={step}"


def _object_mask(dataset_id, h, w):
    """Best-effort solid-object mask [h, w] for the contour overlay, or None: the application of the
    dataset may define `render_object_mask(dataset_id, h, w)`. Never raises — a missing/unknown mask
    just means no overlay."""
    try:
        from .trajectory import application_hook
        hook = application_hook(dataset_id, "render_object_mask")
        return hook(dataset_id, h, w) if hook is not None else None
    except Exception:  # noqa: BLE001
        return None


# Neutral colour for a dataset-declared zero region (for example land): a mid grey that is neither
# end of RdBu_r, Blues or Greys, so it never reads as a field value.
ZERO_REGION_COLOR = "#b4b4b4"


def _registry_spec(dataset_id):
    """The dataset's registry entry, or None. Never raises: a render does not need the registry."""
    try:
        import sys as _sys
        _py = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        if _py not in _sys.path:
            _sys.path.insert(0, _py)
        from dataset_registry import BUILTIN
        return BUILTIN.get(str(dataset_id))
    except Exception:  # noqa: BLE001
        return None


def zero_region(dataset_id, fields, per):
    """(label, bool[h, w]) for a dataset that declares `render_zero_region_label`, else (None, None).

    The region is the cells whose TRUTH is exactly zero in every drawn channel at every frame of the
    clip, the same rule the scorer applies when `exclude_static_zero_cells` removes them from the
    RMSE. It is measured from the truth alone, so nothing the simulation emits can move it."""
    spec = _registry_spec(dataset_id)
    label = getattr(spec, "render_zero_region_label", "") if spec is not None else ""
    if not label or not fields:
        return None, None
    gt = np.stack([np.stack(per[f]["gt"]) for f in fields])      # [F, T, h, w]
    region = ~np.any(gt != 0.0, axis=(0, 1))
    if not region.any() or region.all():
        return None, None
    return label, region


def _zero_region_overlay(ax, region):
    """Draw `region` in ZERO_REGION_COLOR above the animated field. Static: frame updates do not
    touch it, and it leaves the field's colour scale unchanged."""
    from matplotlib.colors import ListedColormap
    ax.imshow(np.ma.masked_where(~region, np.ones(region.shape)), cmap=ListedColormap([ZERO_REGION_COLOR]),
              origin="lower", aspect="equal", vmin=0, vmax=1, interpolation="nearest", zorder=3)


def _rmse_outside(per, fields, region):
    """Per-field RMSE per frame over the cells outside `region`, in place of the all-cell value."""
    keep = ~region
    for f in fields:
        per[f]["rmse"] = [float(np.sqrt(np.mean(np.asarray(e)[keep] ** 2))) for e in per[f]["err"]]


def calendar_step_labels(dataset_id, scalars, n):
    """Date labels for the last input frame (index 0) and output steps 1..n, or None.

    For a dataset that declares `calendar_scalars`, a sample carries two calendar scalars for its
    last input frame. Monthly calendar (default): year and month, labels "YYYY-MM", one month per
    step. Day-based calendar (`calendar_step_days = N > 0`): year and day of year, labels
    "YYYY-MM-DD", N days per step. The calendar pair is the last two scalars, except for a dataset
    with forcing scalars, where the forcing block follows it and the pair ends at
    `len(scalar_names)`."""
    spec = _registry_spec(dataset_id)
    if spec is None or not getattr(spec, "calendar_scalars", False):
        return None
    sc = np.asarray(scalars, dtype=np.float64).ravel()
    end = len(spec.scalar_names) if getattr(spec, "forcing_scalar_names", None) else sc.size
    if end < 2 or sc.size < end or not np.all(np.isfinite(sc[end - 2:end])):
        return None
    year, second = int(round(sc[end - 2])), int(round(sc[end - 1]))
    step_days = int(getattr(spec, "calendar_step_days", 0))
    if step_days > 0:
        import datetime
        if not (1 <= year <= 9000 and 1 <= second <= 366):
            return None
        d0 = datetime.date(year, 1, 1) + datetime.timedelta(days=second - 1)
        return [(d0 + datetime.timedelta(days=k * step_days)).isoformat() for k in range(n + 1)]
    month = second
    if not 1 <= month <= 12:
        return None
    m0 = 12 * year + month - 1
    return [f"{(m0 + k) // 12:04d}-{(m0 + k) % 12 + 1:02d}" for k in range(n + 1)]


def profile_spec(dataset_id):
    """The dataset's `render_profile` dict, or None when the dataset does not declare one."""
    spec = _registry_spec(dataset_id)
    prof = getattr(spec, "render_profile", None) if spec is not None else None
    return prof if isinstance(prof, dict) and prof else None


def profile_line(plane_2d):
    """The profile of a tiled field plane [ny, nx]: the mean over the repeated first axis. The truth
    rows are identical. A forecast whose rows differ is drawn as its row mean."""
    a = np.asarray(plane_2d, dtype=np.float64)
    return a.mean(axis=0) if a.ndim == 2 else a.ravel()


def profile_crossing(x, z, level):
    """Position of the most seaward downward crossing of `level`, or NaN when there is none.

    A crossing is an index j with z[j] >= level and z[j+1] < level. The largest such j is taken and
    the position is interpolated linearly between x[j] and x[j+1]."""
    x = np.asarray(x, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    idx = np.where((z[:-1] >= level) & (z[1:] < level))[0]
    if idx.size == 0:
        return float("nan")
    j = int(idx[-1])
    return float(x[j] + (z[j] - level) * (x[j + 1] - x[j]) / (z[j] - z[j + 1]))


def profile_caption(sim_label, step, step_labels, rmse, prof):
    """Frame title of a profile clip: simulation, date of the frame, lead and frame RMSE."""
    cap = simulation_caption(sim_label, step, step_labels)
    lead_unit = str(prof.get("lead_unit", ""))
    if lead_unit and step_labels is not None:
        cap = cap.replace(" · lead ", f" · lead {lead_unit} ")
    unit = str(prof.get("unit", ""))
    return f"{cap} · RMSE {rmse:.2f}" + (f" {unit}" if unit else "")


def _render_profile(dataset_id, prof, frames, fps, theme, writer, fmt, out_path, sim_label, meta=None,
                    title_note="", initial=None, step_labels=None, mean_rmse=None):
    """Render one trajectory of a tiled one-dimensional field as a profile clip.

    Top panel: observed and forecast profile lines against the profile coordinate on fixed axes, the
    initial profile (last input frame) as a thin line, the optional reference level, and a marker
    at each profile's most seaward crossing of that level. Bottom left: forecast minus observed
    along the coordinate. Bottom right: frame RMSE against lead. `frames` is the same
    `(gt, pred, errf, rmse)` tuple the image layouts draw, so the RMSE covers every cell."""
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    res: dict[str, Any] = {"ok": False, "path": "", "steps": 0, "meanRmse": None, "message": ""}
    gt, pred, _errf, rmse = frames
    if not out_path.endswith(f".{fmt}"):
        out_path = os.path.splitext(out_path)[0] + f".{fmt}"
    steps = len(gt)
    obs = [profile_line(g) for g in gt]
    fc = [profile_line(p) for p in pred]
    x = float(prof.get("x0", 0.0)) + float(prof.get("dx", 1.0)) * np.arange(obs[0].size)
    init = profile_line(initial) if initial is not None else None
    if init is not None and init.size != x.size:
        init = None
    level = prof.get("level")
    level = float(level) if level is not None else None
    unit = str(prof.get("unit", ""))
    lead_unit = str(prof.get("lead_unit", "")) or "step"
    ink = theme.get("ink") or plt.rcParams["text.color"]
    muted = theme.get("muted") or plt.rcParams["xtick.color"]
    c_fc = theme["line"]

    fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
    gs = fig.add_gridspec(2, 2, height_ratios=[2.3, 1.0], left=0.07, right=0.98, top=0.92, bottom=0.09,
                          hspace=0.36, wspace=0.2)
    ax = fig.add_subplot(gs[0, :])
    dax = fig.add_subplot(gs[1, 0])
    rax = fig.add_subplot(gs[1, 1])

    if level is not None:
        ax.axhline(level, color=muted, lw=0.8, ls="--", label=str(prof.get("level_label", "reference level")))
    if init is not None:
        ax.plot(x, init, color=muted, lw=0.9, label="initial profile (last input)")
    (l_obs,) = ax.plot(x, obs[0], color=ink, lw=1.8, label="observed")
    (l_fc,) = ax.plot(x, fc[0], color=c_fc, lw=1.8, label="forecast")
    m_obs = m_fc = None
    if level is not None:
        (m_obs,) = ax.plot([], [], ls="none", marker="o", ms=9, mfc="none", mec=ink, mew=1.6,
                           label="observed shoreline")
        (m_fc,) = ax.plot([], [], ls="none", marker="x", ms=9, mec=c_fc, mew=2.0,
                          label="forecast shoreline")
    ax.set_xlim(float(x[0]), float(x[-1]))
    ylim = prof.get("ylim")
    if ylim:
        ax.set_ylim(float(ylim[0]), float(ylim[1]))
    else:
        lo = min(float(np.min(obs)), float(np.min(fc)))
        hi = max(float(np.max(obs)), float(np.max(fc)))
        pad = 0.05 * (hi - lo) + 1e-12
        ax.set_ylim(lo - pad, hi + pad)
    ax.set_xlabel(str(prof.get("xlabel", "x")))
    ax.set_ylabel(str(prof.get("ylabel", "value")))
    ax.grid(True, lw=0.5)
    ax.legend(loc="upper right", fontsize=9, ncol=2)
    readout = ax.text(0.012, 0.04, "", transform=ax.transAxes, ha="left", va="bottom", fontsize=10)

    diff = [f - o for f, o in zip(fc, obs)]
    dmax = max(float(np.max(np.abs(diff))), 1e-12) * 1.05
    dax.axhline(0.0, color=muted, lw=0.8)
    (l_diff,) = dax.plot(x, diff[0], color=c_fc, lw=1.4)
    dax.set_xlim(float(x[0]), float(x[-1]))
    dax.set_ylim(-dmax, dmax)
    dax.set_xlabel(str(prof.get("xlabel", "x")))
    dax.set_ylabel("forecast minus observed" + (f" ({unit})" if unit else ""))
    dax.grid(True, lw=0.5)

    t_axis = list(range(1, steps + 1))
    (l_rmse,) = rax.plot([], [], color=c_fc, marker="o", ms=3)
    rax.set_xlim(1, max(steps, 2))
    _scale, _lo, _hi = rmse_axis(rmse)
    if _scale == "log":
        rax.set_yscale("log")
    rax.set_ylim(_lo, _hi)
    rax.set_xlabel(f"lead ({lead_unit}s)")
    rax.set_ylabel("RMSE" + (f" ({unit})" if unit else "") + (" (log)" if _scale == "log" else ""))
    rax.grid(True, lw=0.5)

    title = fig.suptitle("", fontsize=13)

    def _fmt(v):
        return "none" if not np.isfinite(v) else f"{v:.1f}" + (f" {unit}" if unit else "")

    def update(k):
        l_obs.set_ydata(obs[k])
        l_fc.set_ydata(fc[k])
        l_diff.set_ydata(diff[k])
        l_rmse.set_data(t_axis[: k + 1], rmse[: k + 1])
        title.set_text(profile_caption(sim_label, k + 1, step_labels, rmse[k], prof) + title_note)
        if level is not None:
            xo, xf = profile_crossing(x, obs[k], level), profile_crossing(x, fc[k], level)
            m_obs.set_data([xo] if np.isfinite(xo) else [], [level] if np.isfinite(xo) else [])
            m_fc.set_data([xf] if np.isfinite(xf) else [], [level] if np.isfinite(xf) else [])
            readout.set_text(f"shoreline position: observed {_fmt(xo)}, forecast {_fmt(xf)}")
        return [l_obs, l_fc, l_diff, l_rmse, title]

    update(0)
    ani = FuncAnimation(fig, update, frames=range(steps), interval=1000 // max(fps, 1), blit=False)
    try:
        ani.save(out_path, writer=writer, fps=fps, dpi=100)
    except Exception as e:  # noqa: BLE001
        plt.close(fig)
        res["message"] = f"render failed ({writer}): {type(e).__name__}: {e}"
        return res
    plt.close(fig)
    note = divergence_note(meta or {})
    res.update(ok=True, path=out_path, steps=steps,
               meanRmse=float(mean_rmse) if mean_rmse is not None else float(np.mean(rmse)),
               diverged_at=(meta or {}).get("diverged_at"),
               message=f"{steps} steps [profile]" + (f" — {note}" if note else ""))
    return res


def _roll_single(dataset_id, fn, n_steps, field, seed, field_names=None):
    """Roll ONE sample. Returns `(frames, message, meta)`; `frames` is None on failure.

    `meta` = `{"requested": int, "delivered": int, "diverged_at": int|None}`. `requested` is the horizon
    actually asked of the rollout (capped by the trajectory's length); `delivered` is how many finite
    frames came back. A short `delivered` can ONLY mean the rollout went non-finite, because
    `_rollout_frames` caps its own horizon at `len(data_out)` first — so `diverged_at == delivered`.

    Split out of `_render_single` (#emax): a run's samples must share one colour scale, which cannot be
    known until every sample has been rolled. The frames are therefore HELD, never recomputed — a second
    roll may not reproduce the first (the child seeds no RNG; no BLAS pinning), and colouring roll B by
    roll A's scale would describe a trajectory nobody saw.
    """
    empty = {"requested": 0, "delivered": 0, "diverged_at": None}
    try:
        from .trajectory import load_trajectory
        traj = load_trajectory(dataset_id, n_out=n_steps, seed=seed, field_names=field_names)
    except Exception as e:  # noqa: BLE001
        return None, f"trajectory load failed: {type(e).__name__}: {e}", empty
    try:
        gt, pred, errf, rmse = _rollout_frames(fn, traj, n_steps, field)
    except Exception as e:  # noqa: BLE001
        return None, f"rollout failed: {type(e).__name__}: {e}", empty
    requested = min(int(n_steps), int(np.asarray(traj["data_out"]).shape[0]))
    delivered = len(gt)
    meta = {"requested": requested, "delivered": delivered,
            "diverged_at": delivered if delivered < requested else None,
            "slice_note": _prerolled_slice_note(traj)}
    if profile_spec(dataset_id) is not None:
        meta["profile_initial"] = _field_plane(np.asarray(traj["data_in"], dtype=np.float64)[-1], field)
        meta["profile_scalars"] = traj.get("scalars", [])
    if delivered < 2:
        return None, f"too few valid steps ({delivered}){'; ' + divergence_note(meta) if meta['diverged_at'] else ''}", meta
    return (gt, pred, errf, rmse), "", meta


# --- Replay: render the SCORER's actual rollout, not a re-simulation ---------------
# The artifact (py/autosim_eval/rollout_artifact.py) stages the scored selection-split rollout: truth_i/
# pred_i as fp16 VIEWER frames (never a metric source), finite_steps/blowup_step, error_vmax (fp32,
# computed BEFORE the fp16 cast — fp16 saturates a diverged |error| to inf exactly where the outlier
# rule looks), and val_rmse CARRIED from the scorer. A replay render MUST NOT call _maybe_fit — that
# call is the fit-on-different-data bug this whole mechanism exists to kill; the artifact already holds
# the fitted, scored trajectory.

def _replay_open(path):
    """Load a rollout artifact. Returns the NpzFile (lazy) or raises on a bad/missing file."""
    return np.load(path, allow_pickle=True)


def _replay_meta(art) -> dict:
    """Provenance + carried scorer numbers from the artifact — the fields a replay render attests."""
    def _s(key):
        return str(art[key]) if key in art else ""
    def _i(key):
        return int(art[key]) if key in art else None
    vr = float(art["val_rmse"]) if "val_rmse" in art else None
    return {
        "replay": True, "source": "scored_rollout",
        "simulation_id": _s("simulation_id"), "code_md5": _s("code_md5"),
        "dataset_id": _s("dataset_id"),
        "val_rmse": (None if vr is None or not np.isfinite(vr) else vr),
        "error_vmax": float(art["error_vmax"]) if "error_vmax" in art else None,
        # Per-channel colour scales (artifact v4+), fp32 pre-cast. `None` on an older artifact.
        # A single panel draws ONE channel and must scale by that channel's own value; the
        # all-channel `error_vmax` above renders a small channel black whenever the channels differ
        # in magnitude (measured: a 1411-1770x spread across 11 channels).
        "error_vmax_c": ([float(v) for v in art["error_vmax_c"]]
                         if "error_vmax_c" in art and len(art["error_vmax_c"]) else None),
        "n_samples": int(art["n_samples"]) if "n_samples" in art else 0,
        "requested_steps": _i("requested_steps"), "delivered_steps": _i("delivered_steps"),
        # The precision the VIEWER frames were stored at (artifact v5+). Absent on an older artifact,
        # where it is float16 by construction — reported as such rather than as unknown, because the
        # older writer had no other option. This is INTERPRETIVE, not a decode input: the frames load
        # to float64 either way. It matters because fp16 quantizes at roughly 1e-5 of the field
        # magnitude, so an error panel drawn from fp16 frames cannot corroborate an RMSE below that —
        # it shows quantization speckle, and a reader who does not know the dtype will read that
        # speckle as model error.
        "frame_dtype": (str(art["frame_dtype"]) if "frame_dtype" in art else "float16"),
    }


def _replay_sample_arrays(art, i):
    """(truth, pred) fp64 for sample i, clipped to its recorded finite prefix. The child already
    truncated at the first non-finite frame, so `finite_steps[i]` is authoritative — never infer the
    length from the (lossy fp16) array."""
    truth = np.asarray(art[f"truth_{i}"], dtype=np.float64)
    pred = np.asarray(art[f"pred_{i}"], dtype=np.float64)
    k = int(art["finite_steps"][i]) if "finite_steps" in art else truth.shape[0]
    k = max(0, min(k, truth.shape[0], pred.shape[0]))
    return truth[:k], pred[:k]


def _replay_per_step(art, i):
    """Carried per-sample per-step ALL-FIELD RMSE (fp32), or None if absent/empty. Its
    length is that sample's finite prefix. Lets the grid's bold curve be a carried scorer quantity
    instead of an fp16 recompute — matching the panel's per-sample, all-field granularity exactly."""
    key = f"val_per_step_rmse_{i}"
    if key not in art:
        return None
    a = np.asarray(art[key], dtype=np.float64)
    return a if a.size else None


def _replay_blowup(art, i):
    """The recorded blow-up step for sample i, or None (artifact stores -1 == finite)."""
    if "blowup_step" not in art:
        return None
    b = int(art["blowup_step"][i])
    return None if b < 0 else b


def _replay_frames(art, i, field):
    """Single-field frames for sample i, mirroring `_rollout_frames`'s (gt, pred, errf, rmse) shape but
    READ from the artifact — no rollout, no fit. `rmse` is per-step from the fp16 frames for the VISUAL
    curve only; the panel's reported number is the carried `val_rmse` (see `_replay_meta`)."""
    truth, pred = _replay_sample_arrays(art, i)
    gt = [_field_plane(truth[s], field) for s in range(len(truth))]
    pr = [_field_plane(pred[s], field) for s in range(len(pred))]
    errf = [np.abs(pr[s] - gt[s]) for s in range(len(gt))]
    rmse = [float(np.sqrt(np.mean((pred[s] - truth[s]) ** 2))) for s in range(len(truth))]
    return gt, pr, errf, rmse


def _replay_profile_meta(art, i, field, layout):
    """Initial frame and scalars of sample i for a profile clip. Empty for every other layout."""
    if layout != "profile":
        return {}
    m: dict = {"profile_scalars": art[f"scalars_{i}"] if f"scalars_{i}" in art else []}
    if f"data_in_{i}" in art:
        m["profile_initial"] = _field_plane(np.asarray(art[f"data_in_{i}"], dtype=np.float64)[-1], field)
    return m


def _replay_multifield(art, i, fields):
    """Per-field replay for the grid, mirroring `_roll_multifield`'s (fields, per, rmse) from the
    artifact. Out-of-range fields dropped; frames are the recorded finite prefix."""
    truth, pred = _replay_sample_arrays(art, i)
    avail = truth.shape[-1] if truth.ndim >= 1 else 0
    fields = [f for f in fields if 0 <= f < avail] or [0]
    per: dict = {f: {"gt": [], "pred": [], "err": [], "rmse": []} for f in fields}
    rmse: list = []
    for s in range(len(truth)):
        for f in fields:
            gp = _field_plane(truth[s], f)
            pp = _field_plane(pred[s], f)
            e = np.abs(pp - gp)
            per[f]["gt"].append(gp)
            per[f]["pred"].append(pp)
            per[f]["err"].append(e)
            per[f]["rmse"].append(float(np.sqrt(np.mean(e ** 2))))
        rmse.append(float(np.sqrt(np.mean((pred[s] - truth[s]) ** 2))))
    return fields, per, rmse


def _render_single(dataset_id, fn, n_steps, field, fps, seed, theme, writer, fmt, out_path, sim_label,
                   layout="single", agent=None, field_names=None, frames=None, emax=None,
                   scale_note="per-sample colour scale", meta=None, rmse_note="", title_note="",
                   slice_note="", show_rmse=True):
    """Render one trajectory (one seed) to out_path. Returns a per-sample result.

    `frames` / `emax` are supplied by `animate()` when the run shares one colour scale. When they are
    None this rolls its own and scales itself — the pre-#emax behaviour, kept for the budget fallback.
    """
    res: dict[str, Any] = {"ok": False, "path": "", "steps": 0, "meanRmse": None, "message": ""}
    if frames is None:
        frames, msg, meta = _roll_single(dataset_id, fn, n_steps, field, seed, field_names=field_names)
        if frames is None:
            res["message"] = msg
            return res
    if not slice_note and isinstance(meta, dict):
        slice_note = meta.get("slice_note", "")
    gt, pred, errf, rmse = frames

    prof = profile_spec(dataset_id) if layout == "profile" else None
    if prof is not None:
        m = meta if isinstance(meta, dict) else {}
        return _render_profile(dataset_id, prof, frames, fps, theme, writer, fmt, out_path, sim_label,
                               meta=m, title_note=title_note, initial=m.get("profile_initial"),
                               step_labels=calendar_step_labels(dataset_id, m.get("profile_scalars", []),
                                                                len(gt)))

    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    if not out_path.endswith(f".{fmt}"):
        out_path = os.path.splitext(out_path)[0] + f".{fmt}"
    steps = len(gt)
    fcmap, fvmin, fvmax = _field_cmap_scale(gt, pred, theme)  # B-4: sequential for non-negative fields
    if emax is None:
        emax = robust_error_vmax(errf)
    t_axis = list(range(1, steps + 1))

    # Moving informative title: "<agent> · <dataset> · t=<step>" (agent falls back to the sim label).
    who = agent or sim_label or "rollout"
    title_for = lambda k: format_title(agent, dataset_id, sim_label, k + 1)  # noqa: E731

    # Optional solid-object contour overlay (best-effort; cylinder-family grid geometry only).
    mask = _object_mask(dataset_id, gt[0].shape[0], gt[0].shape[1])

    def _overlay(ax):
        if mask is not None:
            ax.contour(mask.astype(float), levels=[0.5], colors=[theme["line"]], linewidths=0.8)

    # 2×2: truth|sim over |error|+RMSE-line.
    fig, axs = plt.subplots(2, 2, figsize=(11, 9))
    im_gt = axs[0, 0].imshow(gt[0], cmap=fcmap, origin="lower", vmin=fvmin, vmax=fvmax, animated=True, aspect="equal")
    im_pr = axs[0, 1].imshow(pred[0], cmap=fcmap, origin="lower", vmin=fvmin, vmax=fvmax, animated=True, aspect="equal")
    im_er = axs[1, 0].imshow(errf[0], cmap=theme["err"], origin="lower", vmin=0, vmax=emax, animated=True, aspect="equal")
    axs[0, 0].set_title("ground truth")
    axs[0, 1].set_title(f"simulation ({who})")
    axs[1, 0].set_title("|error|")
    _overlay(axs[0, 0]); _overlay(axs[0, 1])
    rax = axs[1, 1]
    line = None
    if show_rmse:
        (line,) = rax.plot([], [], color=theme["line"], marker="o", ms=3)
        rax.set_xlim(1, steps)
        _scale, _lo, _hi = rmse_axis(rmse)
        if _scale == "log":
            rax.set_yscale("log")
        rax.set_ylim(_lo, _hi)
        # SAY which scale is drawn. A log axis that looks linear is a lie the reader cannot see.
        rax.set_title("rollout RMSE over time" + (" (log)" if _scale == "log" else "")
                      + (f" · {rmse_note}" if rmse_note else ""))
        rax.set_xlabel("step")
        rax.set_ylabel("RMSE")
    else:
        rax.axis("off")

    title = fig.suptitle(title_for(0) + slice_note + title_note)

    def update(k):
        im_gt.set_array(gt[k])
        im_pr.set_array(pred[k])
        im_er.set_array(errf[k])
        title.set_text(title_for(k) + slice_note + title_note)
        arts = [im_gt, im_pr, im_er, title]
        if line is not None:
            line.set_data(t_axis[: k + 1], rmse[: k + 1])
            arts.append(line)
        return arts

    # blit=False so the figure-level suptitle (the moving t=<step>) redraws each frame.
    ani = FuncAnimation(fig, update, frames=range(steps), interval=1000 // max(fps, 1), blit=False)
    plt.tight_layout()
    try:
        ani.save(out_path, writer=writer, fps=fps)
    except Exception as e:  # noqa: BLE001
        plt.close()
        res["message"] = f"render failed ({writer}): {type(e).__name__}: {e}"
        return res
    plt.close()
    note = divergence_note(meta or {})
    res.update(ok=True, path=out_path, steps=steps, meanRmse=float(np.mean(rmse)),
               diverged_at=(meta or {}).get("diverged_at"),
               message=f"{steps} steps [{scale_note}]" + (f" — {note}" if note else ""))
    return res


def _replay_single_error_scale(meta, field, n_ch):
    """`(emax, scale_note)` for a single replay panel, which draws ONE channel.

    The panel must be normalized by THAT channel's error scale. Using the artifact's all-channel
    `error_vmax` renders a low-magnitude channel black on multi-channel data, which reads as "small
    error" and is the opposite of the truth: on an 11-channel dataset (concentration
    ~1e-3) the shared vmax was 1411-1770x the concentration error scale, so all six single-layout
    |error| panels were solid black while the run was in fact mismatched. The all-fields grid already
    normalizes per channel (`_panel_scales`), which is why only this layout was affected.

    Preference order:
      1. `error_vmax_c[field]` — the scorer's own per-channel decision, computed in fp32 BEFORE the
         fp16 cast (artifact v4+). Sound by the same argument as `error_vmax`.
      2. Multi-channel artifact without it (pre-v4): `None`, which makes `_render_single` derive the
         scale from THIS channel's frames. That is an fp16 recompute — unsound for a diverged
         rollout, where fp16 saturates |error| to inf exactly where the outlier rule looks — so it is
         DISCLOSED in the panel's scale note rather than passed off as the scorer's number. Still
         strictly better than a guaranteed-black panel.
      3. Single-channel artifact: `error_vmax` IS that channel's scale; unchanged, pre-cast, sound.
    """
    per_channel = meta.get("error_vmax_c")
    if per_channel is not None and 0 <= field < len(per_channel):
        return per_channel[field], "replay (scored rollout, per-channel scale)"
    if n_ch > 1:
        return None, "replay (per-channel scale re-derived from fp16 frames)"
    return meta["error_vmax"], "replay (scored rollout)"


def _animate_replay(path, out, base, fmt, writer, theme, layout, field, fps, agent, sim_label, dataset_id,
                    title_note="", max_samples=None, show_rmse=True):
    """Render a replay artifact: the SCORER's rollout drawn as data. No sim, no _maybe_fit.
    Reported `meanRmse` is the carried `val_rmse`; the RMSE panel curve is fp16-derived (visual only).
    Emits `renderSource=replay` / `source=scored_rollout` + `blowup` so downstream can tell a replay
    render from a re-roll."""
    try:
        art = _replay_open(path)
    except Exception as e:  # noqa: BLE001
        out["message"] = f"replay artifact load failed: {type(e).__name__}: {e}"
        return out
    meta = _replay_meta(art)
    out.update(renderSource="replay", replay=True, source="scored_rollout",
               replayValRmse=meta["val_rmse"], simulationCodeMd5=meta["code_md5"],
               # Carried to the RENDER_PROVENANCE sidecar: a panel rendered from fp16 frames cannot
               # corroborate an error below the fp16 quantization floor, and the sidecar is where a
               # reader checks what the render is entitled to claim.
               frameDtype=meta["frame_dtype"])
    n = meta["n_samples"]
    limit = min(n, int(max_samples)) if max_samples is not None and int(max_samples) > 0 else n
    fn_names = list(art["field_names"]) if ("field_names" in art and len(art["field_names"])) else None
    n_ch = int(art["n_channels"]) if "n_channels" in art else 1
    fields = list(range(n_ch)) if layout == "grid" else [field]
    paths, msgs, steps_max, blowups = [], [], 0, []
    for i in range(limit):
        sample_path = f"{base}.{i}.{fmt}"
        blow = _replay_blowup(art, i)
        blowups.append(blow)
        if layout == "grid":
            pre = _replay_multifield(art, i, fields)
            if len(pre[2]) < 2:
                msgs.append(f"s{i}:too few finite steps"); continue
            # Prefer the CARRIED per-sample all-field curve (opt-b) for the bold aggregate — zero fp16 on
            # the metric shape. Faint per-field curves stay fp16 (no carried per-field equivalent).
            carried = _replay_per_step(art, i)
            agg_label = None
            if carried is not None and len(carried) == len(pre[2]):
                pre = (pre[0], pre[1], list(carried))
                note = "bold = all-field (carried scorer) · thin = per-field (fp16 visual)"
                # The carried curve covers only the scored channel prefix when the artifact says so.
                if "per_step_scope" in art and int(art["per_step_scope"]) < n_ch:
                    k_sc = int(art["per_step_scope"])
                    names = [str(x) for x in (fn_names or [])][:k_sc] or [f"field {c}" for c in range(k_sc)]
                    agg_label = "scored: " + ", ".join(names)
                    note = "bold = scored fields (carried scorer) · thin = per-field (fp16 visual)"
            else:
                note = "curve: all-field (fp16 visual) · score: carried valRmse"
            scalars_i = art[f"scalars_{i}"] if f"scalars_{i}" in art else []
            r = _render_grid(dataset_id, None, 0, fields, fps, i, theme, writer, fmt, sample_path,
                             sim_label, agent=agent, field_names=fn_names,
                             prerolled=pre, mean_rmse_override=meta["val_rmse"], rmse_note=note,
                             title_note=title_note,
                             slice_note=_replay_slice_note(art, i),
                             step_labels=calendar_step_labels(dataset_id, scalars_i, len(pre[2])),
                             agg_label=agg_label, show_rmse=show_rmse)
        else:
            frames = _replay_frames(art, i, field)
            if len(frames[0]) < 2:
                msgs.append(f"s{i}:too few finite steps"); continue
            k = len(frames[0])
            emax, scale_note = _replay_single_error_scale(meta, field, n_ch)
            r = _render_single(dataset_id, None, 0, field, fps, i, theme, writer, fmt, sample_path,
                               sim_label, field_names=fn_names,
                               layout="profile" if layout == "profile" else "single", agent=agent,
                               frames=frames, emax=emax,
                               scale_note=scale_note,
                               rmse_note="curve: visual (fp16) · score: carried valRmse",
                               title_note=title_note,
                               slice_note=_replay_slice_note(art, i),
                               meta={"requested": k, "delivered": k, "diverged_at": blow,
                                     **_replay_profile_meta(art, i, field, layout)},
                               show_rmse=show_rmse)
        bl = f"; blowup@{blow}" if blow is not None else ""
        msgs.append(f"s{i}:{r['message']}{bl}")
        if r["ok"]:
            paths.append(r["path"])
            steps_max = max(steps_max, r["steps"])
    if not paths:
        out["message"] = "; ".join(msgs) or "no replay samples rendered"
        return out
    seen = [b for b in blowups if b is not None]
    bl = f" — {len(seen)}/{n} diverged" if seen else ""
    out.update(ok=True, paths=paths, path=paths[0], count=len(paths), format=fmt, steps=steps_max,
               layout=layout, meanRmse=meta["val_rmse"], blowups=blowups,
               message=f"REPLAY {len(paths)}/{n} scored-rollout trajectories ({steps_max} steps) via "
                       f"{writer} [carried valRmse]{bl}")
    return out


def animate(req: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"ok": False, "paths": [], "path": "", "count": 0, "format": "",
                           "steps": 0, "meanRmse": None, "message": ""}
    dataset_id = req.get("datasetId")
    run_code = req.get("runCode")
    out_path = req.get("outPath")
    n_steps = int(req.get("nSteps", 256))
    n_samples = max(1, int(req.get("nSamples", 3)))
    fps = int(req.get("fps", 8))
    field = int(req.get("field", 0))
    base_seed = int(req.get("seed", 0))
    sim_label = req.get("simulationId", "rollout")
    req_layout = req.get("layout")
    agent = req.get("agent")
    # The candidate's own language. Absent / anything but "julia" takes the python
    # exec path, so every existing bundle and every existing caller renders exactly as before.
    language = req.get("language")
    # The RUN's channel layout (KB/seed fieldNames). None => the dataset rule default.
    field_names = req.get("fieldNames") or None
    # A PURE REPLAY is self-describing — the artifact carries dataset_id + field_names + val_rmse, so
    # it needs NO KB record. When retention staged a rollout whose KB row was later overwritten by simId
    # reuse, the caller (the CLI) has no record and passes an empty datasetId/fieldNames.
    # Backfill them from the npz HERE, before layout/n_channels/mask resolve, so the render still runs.
    _rp13 = req.get("replayArtifact")
    if _rp13 and os.path.exists(_rp13) and (not dataset_id or not field_names):
        try:
            _art13 = _replay_open(_rp13)
            if not dataset_id and "dataset_id" in _art13:
                dataset_id = str(_art13["dataset_id"]) or dataset_id
            if not field_names and "field_names" in _art13:
                _fn13 = [str(x) for x in list(_art13["field_names"])]
                field_names = _fn13 or None
        except Exception:  # noqa: BLE001 - best effort; the datasetId/outPath guard below still applies
            pass
    # The dataset's access code loads the trajectory of a re-roll when the application defines no
    # `load_trajectory` (autosim_render/trajectory.py).
    from .trajectory import use_access_code
    use_access_code(dataset_id, req.get("accessCode"))
    n_channels = len(field_names) if field_names else 1
    # Layout resolution: an explicit single request wins; otherwise GRID whenever the run has >1
    # channel, so a multi-channel dataset shows ALL channels without the caller asking (a single panel
    # would show the first channel of five as the dataset).
    if req_layout == "single":
        layout = req_layout
    elif req_layout == "grid" or n_channels > 1:
        layout = "grid"
    else:
        layout = "single"
    # A dataset that declares `render_profile` (a tiled one-dimensional field) draws its one-channel
    # clip as profile lines. An explicit grid request keeps the image panels.
    if layout == "single" and n_channels == 1 and profile_spec(dataset_id) is not None:
        layout = "profile"
    out["layout"] = layout  # recorded on every return path so a sidecar can attest which look it is

    # An existing rollout artifact means we REPLAY the scorer's own trajectory instead of
    # re-simulating (which re-fits on different data — the render-honesty defect family). Existence is a
    # BUNDLE fact (works on a pulled bundle where no loop ran); an explicit path wins. The replay path
    # runs NO sim and NO _maybe_fit, so it branches BEFORE compile/fit.
    replay_path = req.get("replayArtifact")
    is_replay = bool(replay_path) and os.path.exists(replay_path)
    out["renderSource"] = "replay" if is_replay else "reroll"
    # The run's spatial subsampling (--spatial-scale): a REPLAY draws the DOWNSAMPLED grid that was
    # scored, so a coarse panel is CORRECT — recorded + captioned so it isn't read as low-res.
    spatial_scale = req.get("spatialScale")
    out["spatialScale"] = spatial_scale
    try:
        _sc = float(spatial_scale) if spatial_scale is not None else 1.0
    except (TypeError, ValueError):
        _sc = 1.0
    # A REPLAY draws the scorer's own staged rollout (provenance-verified). A RE-ROLL executes the
    # program again on trajectories the loader draws (`trajectory.py`) and fits it on them, so it is
    # not guaranteed to reproduce the scored behavior; the caption says so.
    out["provenanceVerified"] = is_replay
    if not is_replay:
        title_note = " · ⚠ RE-ROLL — the program executed again, not the scored rollout"
        if _sc != 1.0:
            title_note += f" · spatial-scale {_sc:g}"
    elif _sc != 1.0:
        title_note = f" · spatial-scale {_sc:g}"
    else:
        title_note = ""
    if not (dataset_id and out_path):
        out["message"] = "request needs datasetId, outPath"
        return out
    if not is_replay and not run_code:
        out["message"] = "request needs runCode (or a replayArtifact)"
        return out

    theme = _apply_theme()
    writer, fmt = configure_writer()
    base = os.path.splitext(out_path)[0]
    os.makedirs(os.path.dirname(base) or ".", exist_ok=True)

    max_samples = req.get("maxSamples")
    show_rmse = not bool(req.get("hideRmseCurve", False))

    if is_replay:
        return _animate_replay(replay_path, out, base, fmt, writer, theme, layout, field, fps,
                               agent, sim_label, dataset_id, title_note=title_note,
                               max_samples=max_samples, show_rmse=show_rmse)

    ns, load_error = load_simulation_namespace(run_code, language)
    if load_error is not None:
        out["message"] = load_error
        return out
    fn = ns["rollout"]

    # Calibrate the sim (fit(train)) ONCE before rolling any sample, mirroring eval — so a
    # fit-dependent sim renders its FITTED behavior. Best-effort; a skip/failure just renders unfitted.
    fit_status, fit_msg = _maybe_fit(ns, dataset_id, n_steps, field_names=field_names)
    # Attest fit status on `out` NOW, so every return path (incl. the no-samples failure below) carries
    # an unambiguous fitStatus + fit provenance — not only the successful one.
    out["fitStatus"] = fit_status
    out.update(fit_provenance_fields())
    if fit_msg:
        out["fitWarning"] = fit_msg

    theme = _apply_theme()
    writer, fmt = configure_writer()
    base = os.path.splitext(out_path)[0]
    os.makedirs(os.path.dirname(base) or ".", exist_ok=True)

    paths, rmses, msgs, steps_max = [], [], [], 0
    if fit_msg:
        msgs.append(fit_msg)

    if layout == "grid":
        # Multichannel animated grid: one mp4 per sample, ALL channels. Each sample self-scales per
        # field (per-channel scaling is the B-2 requirement; the single-field cross-sample shared scale
        # would N-multiply held frames and doesn't generalise to per-field, so it's deliberately not
        # used here). Channels are never dropped for perf — dpi/stride are the only levers (GRID_*).
        fields = list(range(n_channels)) if field_names else [field]
        for i in range(n_samples):
            sample_path = f"{base}.{i}.{fmt}"
            r = _render_grid(dataset_id, fn, n_steps, fields, fps, base_seed + i, theme, writer, fmt,
                             sample_path, sim_label, agent=agent, field_names=field_names,
                             title_note=title_note)
            msgs.append(f"s{i}:{r['message']}")
            if r["ok"]:
                paths.append(r["path"])
                if r["meanRmse"] is not None:
                    rmses.append(r["meanRmse"])
                steps_max = max(steps_max, r["steps"])
        if not paths:
            out["message"] = "; ".join(msgs) or "no samples rendered"
            return out
        rendered = (f"rendered {len(paths)}/{n_samples} grid trajectories ({steps_max} steps, "
                    f"{len(fields)}ch) via {writer}")
        out.update(ok=True, paths=paths, path=paths[0], count=len(paths), format=fmt, steps=steps_max,
                   meanRmse=float(np.mean(rmses)) if rmses else None,
                   message=f"{fit_msg}; {rendered}" if fit_msg else rendered)
        return out

    # ONE colour scale per run (#emax). Roll every sample first, then draw them all against
    # `max(robust_error_vmax(errf_i))`. Per-file scales meant identical residuals rendered in different
    # shades across a run's panels (measured spread 3.76x). The frames are HELD, never re-rolled: a second
    # roll may not reproduce the first (the child seeds no RNG; no BLAS pinning), so a scale computed on
    # roll A and applied to roll B would describe a trajectory nobody saw.
    #
    # Above `FRAME_BUDGET_BYTES` we fall back to per-sample scales — and SAY SO, in the panel title
    # and in the message. A silent fallback would be the same class of bug the shared scale removes.
    rolled: list[Any] = [None] * n_samples
    metas: list[dict] = [{} for _ in range(n_samples)]
    held_bytes = 0
    shared = True
    for i in range(n_samples):
        frames, msg, meta_i = _roll_single(dataset_id, fn, n_steps, field, base_seed + i, field_names=field_names)
        metas[i] = meta_i
        if frames is None:
            msgs.append(f"s{i}:{msg}")
            continue
        nb = sum(int(np.asarray(a).nbytes) for a in frames[:3])
        if i == 0 and not fits_in_frame_budget(nb, n_samples):
            shared = False
            msgs.append(f"frame budget {FRAME_BUDGET_BYTES // 10**6} MB exceeded "
                        f"({nb * n_samples // 10**6} MB for {n_samples} samples) — per-sample colour scale")
        rolled[i] = frames
        held_bytes += nb
        if not shared:
            break  # don't hold what we won't share

    scale_note = f"shared colour scale (n={sum(r is not None for r in rolled)})" if shared else "per-sample colour scale"
    emax = shared_error_vmax([r[2] for r in rolled if r is not None]) if shared else None

    for i in range(n_samples):
        # one file per trajectory: <base>.<i>.<ext>, so the dashboard can show them all
        sample_path = f"{base}.{i}.{fmt}"
        r = _render_single(dataset_id, fn, n_steps, field, fps, base_seed + i, theme, writer, fmt, sample_path, sim_label,
                           field_names=field_names,
                           layout=layout, agent=agent,
                           frames=rolled[i] if shared else None,
                           emax=emax, scale_note=scale_note, meta=metas[i], title_note=title_note,
                           slice_note=metas[i].get("slice_note", ""))
        if rolled[i] is None and shared:
            continue  # its failure was already reported by the roll pass
        msgs.append(f"s{i}:{r['message']}")
        if r["ok"]:
            paths.append(r["path"])
            if r["meanRmse"] is not None:
                rmses.append(r["meanRmse"])
            steps_max = max(steps_max, r["steps"])

    if not paths:
        out["message"] = "; ".join(msgs) or "no samples rendered"
        return out
    # `msgs` is read ONLY on the failure path above, so a skipped/failed fit() would vanish from every
    # animation that actually rendered — the warning survived exactly when nobody needed it and was lost
    # exactly when a human was about to trust the picture. A diagnostic that only prints on failure is
    # not a diagnostic; it is an error message. Carry it as a FIELD too, so a consumer can branch on it.
    rendered = f"rendered {len(paths)}/{n_samples} trajectories ({steps_max} steps) via {writer}"
    out.update(ok=True, paths=paths, path=paths[0], count=len(paths), format=fmt, steps=steps_max,
               meanRmse=float(np.mean(rmses)) if rmses else None,
               message=f"{fit_msg}; {rendered}" if fit_msg else rendered)
    # fitStatus / fitWarning / fit provenance were already set on `out` right after _maybe_fit, so they
    # survive both this success path and the no-samples failure return above.
    return out


def render_data_video(req: dict[str, Any]) -> dict[str, Any]:
    """Render a train-only animation of original dataset dynamics (input + target frames).

    Executes the dataset access code with ``AUTOSIM_INTERNAL_EVAL_SPLITS="train"`` so held-out
    splits are never loaded. Static mask channels are omitted from panels while keeping the
    solid-object contour overlay when available.
    """
    out: dict[str, Any] = {"ok": False, "path": "", "format": "", "steps": 0, "message": ""}
    dataset_id = req.get("datasetId")
    access_code = req.get("accessCode")
    out_path = req.get("outPath")
    fps = max(1, int(req.get("fps", 4)))
    field_names = list(req.get("fieldNames") or [])
    if not (dataset_id and access_code and out_path):
        out["message"] = "request needs datasetId, accessCode, outPath"
        return out

    prev_splits = os.environ.get("AUTOSIM_INTERNAL_EVAL_SPLITS")
    os.environ["AUTOSIM_INTERNAL_EVAL_SPLITS"] = "train"
    try:
        ns: dict[str, Any] = {"__name__": "_access"}
        exec(compile(access_code, "<access>", "exec"), ns)  # noqa: S102
        load = ns.get("load_samples")
        if not callable(load):
            out["message"] = "access code defines no load_samples()"
            return out
        loaded = load()
    except Exception as e:  # noqa: BLE001
        out["message"] = f"train load failed: {type(e).__name__}: {e}"
        return out
    finally:
        if prev_splits is None:
            os.environ.pop("AUTOSIM_INTERNAL_EVAL_SPLITS", None)
        else:
            os.environ["AUTOSIM_INTERNAL_EVAL_SPLITS"] = prev_splits

    train = list((loaded or {}).get("train") or [])
    if not train:
        out["message"] = "training split returned no samples"
        return out

    sample = train[0]
    seq = np.concatenate((np.asarray(sample["data_in"], dtype=np.float64),
                          np.asarray(sample["data_out"], dtype=np.float64)), axis=0)
    n_in = int(np.asarray(sample["data_in"]).shape[0])
    total_steps = int(seq.shape[0])
    if total_steps < 2:
        out["message"] = f"too few frames ({total_steps})"
        return out

    n_ch = int(seq.shape[-1])
    if len(field_names) != n_ch:
        field_names = [f"field {c}" for c in range(n_ch)]
    drawn = [c for c, name in enumerate(field_names) if name.lower() != "mask"] or [0]
    drawn = drawn[:4]

    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    theme = _apply_theme()
    writer, fmt = configure_writer()
    base = os.path.splitext(out_path)[0]
    target_path = out_path if out_path.endswith(f".{fmt}") else f"{base}.{fmt}"
    os.makedirs(os.path.dirname(target_path) or ".", exist_ok=True)

    planes = {c: [_field_plane(seq[t], c) for t in range(total_steps)] for c in drawn}
    plane_h, plane_w = planes[drawn[0]][0].shape[:2]
    mask = _object_mask(dataset_id, plane_h, plane_w)

    cols = len(drawn)
    fig, axs = plt.subplots(1, cols, figsize=(max(4.5, 4.2 * cols), 4.2), squeeze=False)
    images = []
    for idx, c in enumerate(drawn):
        ax = axs[0, idx]
        fcmap, fvmin, fvmax = _field_cmap_scale(planes[c], planes[c], theme)
        im = ax.imshow(planes[c][0], cmap=fcmap, origin="lower", vmin=fvmin, vmax=fvmax,
                       animated=True, aspect="equal")
        ax.set_title(field_names[c], fontsize=11)
        ax.set_xticks([]); ax.set_yticks([])
        if mask is not None:
            ax.contour(mask.astype(float), levels=[0.5], colors=[theme["line"]], linewidths=0.8)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        images.append((im, c))

    def step_caption(k: int) -> str:
        phase = "input" if k < n_in else "target"
        rel = k - n_in + 1
        return f"original train data ({dataset_id}) · t={rel} ({phase}, frame {k + 1}/{total_steps})"

    title = fig.suptitle(step_caption(0), fontsize=11)

    def update(k: int):
        arts = [title]
        for im, c in images:
            im.set_array(planes[c][k])
            arts.append(im)
        title.set_text(step_caption(k))
        return arts

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    ani = FuncAnimation(fig, update, frames=range(total_steps), interval=1000 // max(fps, 1), blit=False)
    try:
        ani.save(target_path, writer=writer, fps=fps, dpi=100)
    except Exception as e:  # noqa: BLE001
        plt.close(fig)
        out["message"] = f"data-video render failed ({writer}): {type(e).__name__}: {e}"
        return out
    plt.close(fig)
    out.update(ok=True, path=target_path, format=fmt, steps=total_steps,
               message=f"train data video {len(drawn)}ch x {total_steps} frames via {writer}")
    return out
