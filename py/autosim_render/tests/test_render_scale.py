"""The |error| colour scale and the RMSE axis must survive a catastrophic early frame.

THE BUG (measured on a wake candidate). `animate.py` set
    emax = max(errf)                 # ONE global vmax for the whole rollout
    rax.set_ylim(0, max(rmse) * 1.1) # RMSE axis from the rollout maximum
That carrier is catastrophically wrong at its FIRST predicted frame (`first == max`, `argmax == 0`;
RMSE 7108.33 / 285.65 / 1806.01 on its three samples) and then settles. Frame 0 therefore set both
scales, and every later frame drew at ~1e-5 of the axis: the |error| panel was pure black and the
RMSE curve lay on the axis. The animation read as near-perfect late-time tracking while
`testTerminalRmse` (0.0828) was WORSE than climatology (0.0799). Ten honest renders span
`max_over_last` in [1.03, 2.37]; 70704 sits at 1.2e5.

A render has no scorer to contradict it. The image is the only witness, and the image was wrong.

These tests pin the two pure scale functions. They are RED against the old `max(...)` rule:
`test_early_blowup_does_not_blind_the_late_panel` and `test_log_axis_when_dynamic_range_is_huge`
both fail if `robust_error_vmax` returns the global max or `rmse_axis` always returns linear.
The honest-rollout tests pin the other direction: a monotone-growth render must NOT change.
"""
import numpy as np
import pytest

from autosim_render.animate import robust_error_vmax, rmse_axis


def _early_blowup(n=64, h=8, w=8):
    """Frame 0 is catastrophically wrong; the rest is small. 70704's shape."""
    errf = np.full((n, h, w), 0.05)
    errf[0] = 7000.0
    return errf


def _monotone(n=64, h=8, w=8):
    """An honest render: error grows with time (68520, 70690)."""
    return np.stack([np.full((h, w), 0.001 * (k + 1)) for k in range(n)])


def _pixel_outlier(n=64, h=32, w=32):
    """A few HOT PIXELS in every frame, over a smoothly growing field.

    Found by widening a render scan:
    a maze candidate has a monotone RMSE curve (0.05 -> 0.5, argmax late) — an
    HONEST rollout — yet its |error| panel is black but for two bright pixels. `robust_error_vmax`
    rejects outlier FRAMES using each frame's MAX, so a single hot pixel sets that frame's max and
    NO frame is ever an outlier. The scale is set by a spatial spike, not a temporal one.
    """
    rng = np.random.default_rng(0)
    e = np.abs(rng.normal(scale=0.05, size=(n, h, w))) * np.linspace(1, 10, n)[:, None, None]
    e[:, h // 2, w // 2] = 500.0
    e[:, h // 4, 3 * w // 4] = 300.0
    return e


# ── |error| colour vmax ────────────────────────────────────────────────────────────────

def test_early_blowup_does_not_blind_the_late_panel():
    errf = _early_blowup()
    vmax = robust_error_vmax(errf)
    late = float(errf[-1].max())
    # RED under `max(errf)`: 7000 makes 0.05 draw at 7e-6 of the scale — pure black.
    assert vmax < 0.5 * float(errf.max()), "one catastrophic frame must not set the whole scale"
    assert vmax >= late, "the late panel's own error must be representable, not clipped away"
    assert late / vmax > 0.01, f"late error draws at {late/vmax:.2e} of the scale — still invisible"


def test_uniform_field_scale_is_exactly_the_max():
    """EDGE CASE ONLY — a spatially UNIFORM field. Do not read this as the honest-data contract.

    ⚠️ This assertion CANNOT FAIL, and for a while it was the only thing guarding "honest rollouts are
    not rescaled". `_monotone` builds each frame with `np.full`, so every pixel is equal and the 99.5th
    spatial percentile IS the max, identically. A coincident pass: the fixture was chosen (unwittingly)
    so that the property under test holds for a reason unrelated to the code. Found when
    a spatially-varying fixture failed against the same expectation.
    """
    errf = _monotone()
    vmax = robust_error_vmax(errf)
    assert vmax == pytest.approx(float(errf.max()), rel=0.02)


def test_honest_rollout_saturates_only_the_faintest_tail():
    """The REAL honest-data contract, on a spatially VARYING field.

    `robust_error_vmax` is **not** a no-op on honest data: `ERR_SPATIAL_PCT = 99.5` clips the top 0.5% of
    pixels in every frame, honest or not. On a realistic heavy-tailed error field it lands ~23% below the
    global max. That is intended — a handful of pixels must not set the brightness — but the contract has
    to be stated as BOUNDED SATURATION, not as "keeps the max".

    RED if the percentile is set aggressively low (e.g. 50): vmax collapses under p99 and the panel
    saturates over a visible fraction of its area.
    """
    rng = np.random.default_rng(0)
    errf = np.abs(rng.normal(scale=0.05, size=(64, 32, 32))) * np.linspace(1, 10, 64)[:, None, None]
    vmax = robust_error_vmax(errf)

    saturated = float(np.mean(errf > vmax))
    assert saturated <= 0.01, f"{saturated:.3%} of pixels clip; a robust scale must not blow the panel out"
    assert vmax >= float(np.percentile(errf, 99.0)), "vmax must sit at or above the 99th pixel percentile"
    assert vmax <= float(errf.max()), "a robust scale never exceeds the data"


def test_pixel_outlier_does_not_blind_the_panel():
    """RED under a per-frame MAX: two hot pixels put the typical late error at ~2e-3 of the scale.

    The rule must be a per-frame SPATIAL percentile, then across-frame outlier rejection. A *pooled*
    pixel percentile does NOT work (one bad frame of 64 is 1.6% of pixels, above any tail) — the two
    axes need different statistics, composed.
    """
    errf = _pixel_outlier()
    vmax = robust_error_vmax(errf)
    typical_late = float(np.percentile(np.abs(errf[-1]), 95))
    assert vmax < 10.0, f"two hot pixels must not set a vmax of {vmax:.3g}"
    assert typical_late / vmax > 0.05, (
        f"typical late error draws at {typical_late/vmax:.2e} of the scale - panel unreadable")


def test_frame_outlier_still_handled_after_the_spatial_fix():
    """Negative control: the spatial percentile must not break the case d0aae38 was written for."""
    errf = _early_blowup()
    vmax = robust_error_vmax(errf)
    assert vmax < 0.5 * float(errf.max())
    assert float(errf[-1].max()) / vmax > 0.01


def test_vmax_is_positive_on_all_zero_error():
    assert robust_error_vmax(np.zeros((4, 3, 3))) > 0, "a perfect rollout must not divide by zero"


# ── RMSE axis ──────────────────────────────────────────────────────────────────────────

def test_log_axis_when_dynamic_range_is_huge():
    rmse = [7108.33] + [0.06] * 63          # 70704, sample .0
    scale, lo, hi = rmse_axis(rmse)
    assert scale == "log", "a 1e5 dynamic range is unreadable on a linear axis"
    assert lo > 0, "a log axis cannot start at zero"
    assert lo <= min(rmse) and hi >= max(rmse), "the axis must contain the data"


def test_linear_axis_for_an_honest_rollout():
    rmse = [0.001 * (k + 1) for k in range(64)]   # 68520-like: monotone, range ~64x
    scale, lo, hi = rmse_axis(rmse)
    assert scale == "linear", "an honest rollout must keep the linear axis readers expect"
    assert lo == 0 and hi > max(rmse)


def test_log_axis_tolerates_a_zero_first_step():
    rmse = [0.0, 5000.0] + [0.05] * 30
    scale, lo, hi = rmse_axis(rmse)
    assert scale == "log" and lo > 0, "a zero step must not produce log(0)"


def test_axis_never_hides_the_terminal_value():
    """The whole point: the LAST value must be resolvable, whichever scale is chosen."""
    for rmse in ([7108.33] + [0.06] * 63, [0.001 * (k + 1) for k in range(64)]):
        scale, lo, hi = rmse_axis(rmse)
        last = rmse[-1]
        span = (np.log10(hi) - np.log10(lo)) if scale == "log" else (hi - lo)
        pos = ((np.log10(last) - np.log10(lo)) if scale == "log" else (last - lo)) / span
        assert pos > 0.02, f"{scale}: terminal value draws at {pos:.2e} of the axis"
