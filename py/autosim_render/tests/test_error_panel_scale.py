"""The per-field colour scales of the error panels (`autosim_render.animate._panel_scales`).

Two scales live here and they are not interchangeable:
  * `emax[f]` — the |error| panel. Non-negative. Exactly `robust_error_vmax`'s subject: one diverged
    frame must not black out every other frame.
  * `vlim[f]` — truth and sim, drawn symmetric about 0 on ONE scale so they are comparable to each
    other. `shared_error_vmax([|gt|, |pred|])` is precisely that: max of per-array robust vmaxes, each
    array keeping its own outlier judgement. A diverged `pred` must not wash out `gt`.

Per-field, never cross-field: fields differ in magnitude (u vs p), and one scale across them washes the
small one to zero.

Hermetic: pure arrays + Agg. No data, no rollout, no network.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PY = Path(__file__).resolve().parents[2]  # py/
sys.path.insert(0, str(PY))

from autosim_render.animate import robust_error_vmax, shared_error_vmax  # noqa: E402
from autosim_render.animate import _panel_scales  # noqa: E402

STEPS, H, W = 12, 8, 8


def _calm(scale: float, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [np.abs(rng.normal(scale=scale, size=(H, W))) for _ in range(STEPS)]


def _signed(scale: float, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [rng.normal(scale=scale, size=(H, W)) for _ in range(STEPS)]


def _with_catastrophe(frames: list[np.ndarray], at: int = 3, mult: float = 5_000.0) -> list[np.ndarray]:
    out = [f.copy() for f in frames]
    out[at] = out[at] * mult
    return out


def _monotone(seed: int) -> list[np.ndarray]:
    """An HONEST rollout: error grows smoothly. No frame is an outlier, so the robust rule must be a
    no-op here — this is the negative control that keeps the fix from being a blanket clamp."""
    rng = np.random.default_rng(seed)
    return [np.abs(rng.normal(scale=1.0, size=(H, W))) * (1.0 + 0.3 * k) for k in range(STEPS)]


def _per(err: dict[int, list[np.ndarray]], gt=None, pred=None) -> dict[int, dict[str, list]]:
    per: dict[int, dict[str, list]] = {}
    for f, e in err.items():
        per[f] = {
            "gt": (gt or {}).get(f, _signed(1.0, 100 + f)),
            "pred": (pred or {}).get(f, _signed(1.0, 200 + f)),
            "err": e,
            "rmse": [float(np.sqrt(np.mean(x ** 2))) for x in e],
        }
    return per


# --- emax: the panel the agent actually reads -----------------------------------------------------

def test_emax_rejects_a_catastrophic_frame():
    """RED against the shipped global-max line. One frame 5000x the rest must NOT set the scale."""
    err = _with_catastrophe(_calm(1.0, 1))
    _, emax = _panel_scales([0], _per({0: err}))
    global_max = float(np.max(err))
    assert emax[0] < global_max / 10.0, (
        "one catastrophic frame set the colour scale; every other frame draws near-black"
    )
    assert emax[0] == pytest.approx(robust_error_vmax(np.stack(err)))


def test_emax_stays_near_the_global_max_on_an_honest_rollout():
    """The negative control: a fix that simply CLAMPED everything would pass the test above. On smooth
    growth no frame is an outlier, so the scale must remain the same order as the global max.

    Not `approx(max)`: the rule takes a per-frame SPATIAL percentile (`ERR_SPATIAL_PCT=99.5`), not a
    per-frame max, so it sits a little under the largest single pixel — measured 0.93x here, against
    0.0005x for the catastrophic series. (The first version of this test asserted `rel=0.02` against
    the max and FAILED. The premise was wrong, not the code — the same way `test_shared_scale.py`'s
    one-spike fixture was.)"""
    err = _monotone(1)
    _, emax = _panel_scales([0], _per({0: err}))
    assert emax[0] > 0.5 * float(np.max(err)), "an honest rollout must not be clamped"
    assert emax[0] <= float(np.max(err))


def test_rejecting_a_frame_is_exactly_deleting_it():
    """The sharpest statement of the rule, and rule-free: injecting one catastrophic frame into an
    honest series must not move the colour scale AT ALL — the scale equals what you get by removing
    that frame outright. Pins the semantics without reimplementing the percentile/median rule in the
    test (reimplementing a shipped window in its own test is how `window_mean` went wrong)."""
    honest = _monotone(1)
    catastrophic = _with_catastrophe(honest, at=3)
    deleted = honest[:3] + honest[4:]

    _, emax_cat = _panel_scales([0], _per({0: catastrophic}))
    _, emax_del = _panel_scales([0], _per({0: deleted}))
    _, emax_hon = _panel_scales([0], _per({0: honest}))

    assert emax_cat[0] == pytest.approx(emax_del[0]), "a rejected frame must behave as if absent"
    assert emax_cat[0] == pytest.approx(emax_hon[0]), "the catastrophe must not move the scale"
    assert float(np.max(catastrophic)) > 100 * emax_cat[0], "fixture is degenerate — nothing rejected"


def test_emax_is_per_field_not_shared_across_fields():
    """u and p differ in magnitude; one scale across fields washes the small one out. Guard-the-guard:
    assert the fixture's fields really do differ, else this could pass on a shared implementation."""
    err = {0: _calm(1.0, 1), 1: _calm(50.0, 2)}
    _, emax = _panel_scales([0, 1], _per(err))
    assert emax[1] / emax[0] > 10.0, "fields were forced onto one scale"
    assert emax[0] == pytest.approx(robust_error_vmax(np.stack(err[0])))
    assert emax[1] == pytest.approx(robust_error_vmax(np.stack(err[1])))


def test_emax_is_positive_on_an_all_zero_error():
    """vmax=0 makes imshow divide by zero. A perfect simulation must still render."""
    _, emax = _panel_scales([0], _per({0: [np.zeros((H, W)) for _ in range(STEPS)]}))
    assert emax[0] > 0


# --- vlim: truth and sim must stay comparable to each other ---------------------------------------

def test_vlim_survives_a_diverged_prediction():
    """RED against the shipped global-max line. A blown `pred` frame must not compress `gt` to grey:
    the two are drawn on ONE scale precisely so they can be compared."""
    gt = _signed(1.0, 11)
    pred = _with_catastrophe(_signed(1.0, 12))
    vlim, _ = _panel_scales([0], _per({0: _calm(1.0, 13)}, gt={0: gt}, pred={0: pred}))
    naive = max(float(np.max(np.abs(gt))), float(np.max(np.abs(pred))))
    assert vlim[0] < naive / 10.0, "a single diverged sim frame set the truth panel's scale"
    assert vlim[0] == pytest.approx(
        shared_error_vmax([np.abs(np.stack(gt)), np.abs(np.stack(pred))])
    )


def test_vlim_is_shared_between_truth_and_sim():
    """The property the shared scale exists for: a sim that matches truth must render identically to
    it. Two scales here would make an exact match look like a difference."""
    a = _signed(1.0, 21)
    vlim, _ = _panel_scales([0], _per({0: _calm(1.0, 22)}, gt={0: a}, pred={0: [x.copy() for x in a]}))
    assert vlim[0] == pytest.approx(robust_error_vmax(np.abs(np.stack(a))))
