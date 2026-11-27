"""One colour scale per run: a run's sample panels must be comparable to each other.

**The bug.** `emax` was computed inside `_render_single`, once per sample. A run's three panels therefore
used three different colour scales, so *identical residuals rendered in different shades* — measured
spread 3.76x across three ICs of one dataset. A reader comparing panels is comparing two instruments.

**Why the obvious fix is wrong.** The natural implementation rolls every sample to learn `emax`, then
rolls again to draw. **The second roll need not reproduce the first**: `simulation_runner.py` seeds nothing
in the child (no `np.random.seed`, no `PYTHONHASHSEED`), several admitted candidates use RNG, and there is
no BLAS thread pinning. Colouring roll B by roll A's scale describes a trajectory nobody saw — a subtler
version of the bug being fixed. So the frames are HELD, never recomputed.

**Why `max(per-sample robust vmax)` and not `robust_error_vmax(concat)`.** `robust_error_vmax` rejects
frames whose max exceeds `ERR_OUTLIER_K` x the MEDIAN frame max. The failure is NOT the one-catastrophic-
frame case — measured, that frame is rejected either way. It is the **sustained** divergence: a sample
whose every frame is elevated keeps its own scale under a per-sample median and is rejected wholesale
under a pooled median dragged down by the calm samples. Measured with the current rule (spatial percentile +
frame reject): per-sample **310.34** vs pooled **3.30**, a **94x** understatement. The exact numbers move
with the vmax rule; the INEQUALITY is the invariant, which is why the tests assert a ratio, not a value.

(The first version of this file asserted the loss on a one-spike fixture and FAILED — correctly. The
premise was wrong, not the code. Recorded because the distinction is the whole reason for the design.)

**Why never across runs.** Different runs have different truths; a scale wide enough for a diverging run
compresses an honest one to invisibility. **Comparability is a within-run property.**

Hermetic: pure arrays. No data, no matplotlib, no rollout.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PY = Path(__file__).resolve().parents[2]  # py/
sys.path.insert(0, str(PY))

from autosim_render.animate import (  # noqa: E402
    ERR_OUTLIER_K,
    FRAME_BUDGET_BYTES,
    fits_in_frame_budget,
    robust_error_vmax,
    shared_error_vmax,
)

STEPS, H, W = 12, 8, 8


def _calm(scale: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.abs(rng.normal(scale=scale, size=(STEPS, H, W)))


def _spiked(seed: int) -> np.ndarray:
    """ONE catastrophic frame, the rest ordinary. `robust_error_vmax` rejects it pooled OR per-sample —
    this is the case that does NOT distinguish the two implementations."""
    e = _calm(1.0, seed)
    e[3] *= 5_000.0
    return e


def _diverged(seed: int) -> np.ndarray:
    """SUSTAINED elevation — every frame large. This is the case that separates the implementations:
    per-sample its own median is high so the scale survives; pooled, the calm samples' median rejects it."""
    return _calm(1.0, seed) * 100.0


# --- the fixture visualizer asked for: two calm, one blown -----------------------------------------

def test_shared_scale_is_the_max_of_the_per_sample_robust_values():
    calm_a, calm_b, blown = _calm(1.0, 1), _calm(2.4, 2), _diverged(3)
    got = shared_error_vmax([calm_a, calm_b, blown])
    expected = max(robust_error_vmax(calm_a), robust_error_vmax(calm_b), robust_error_vmax(blown))
    assert got == pytest.approx(expected)


def test_pooling_LOSES_a_sustained_divergence():
    """THE REASON for max-of-robust rather than robust-of-concat. Asserts a RATIO, not a value: the
    numbers move whenever `robust_error_vmax`'s rule changes (310.34 vs 3.30,
    94x), but the inequality is what the design depends on."""
    calm_a, calm_b, blown = _calm(1.0, 1), _calm(1.0, 2), _diverged(3)
    pooled = robust_error_vmax(np.concatenate([calm_a, calm_b, blown], axis=0))
    correct = shared_error_vmax([calm_a, calm_b, blown])
    assert correct > 10 * pooled, (
        "the calm samples dragged the pooled median down, so EVERY frame of the diverged sample was "
        "rejected as an outlier of the POOLED set — its scale must survive"
    )


def test_pooling_and_per_sample_AGREE_on_a_single_spike():
    """The negative control. A one-frame catastrophe is rejected either way — so a test built on that
    fixture cannot tell the two implementations apart, and would pass on the wrong one."""
    calm_a, calm_b, spike = _calm(1.0, 1), _calm(1.0, 2), _spiked(3)
    pooled = robust_error_vmax(np.concatenate([calm_a, calm_b, spike], axis=0))
    correct = shared_error_vmax([calm_a, calm_b, spike])
    assert correct == pytest.approx(pooled, rel=0.05)


def test_a_run_of_calm_samples_is_unchanged_by_sharing():
    """No regression for the ordinary case: the shared scale is simply the largest honest sample's."""
    a, b, c = _calm(1.0, 1), _calm(1.2, 2), _calm(0.8, 3)
    assert shared_error_vmax([a, b, c]) == pytest.approx(max(map(robust_error_vmax, [a, b, c])))


def test_identical_samples_share_one_scale():
    """The property the fix exists for: identical residuals must render identically."""
    a = _calm(1.0, 7)
    assert shared_error_vmax([a, a.copy(), a.copy()]) == pytest.approx(robust_error_vmax(a))


def test_per_sample_scales_actually_differ_without_sharing():
    """Guard the guard: if per-sample vmaxes happened to coincide, nothing above could fail."""
    vs = [robust_error_vmax(_calm(s, i)) for i, s in enumerate([1.0, 2.4, 0.6])]
    assert max(vs) / min(vs) > 2.0, "fixture is degenerate — the samples must have different scales"


def test_empty_is_positive_not_zero():
    """vmax=0 makes `imshow` divide by zero. Same guard as `robust_error_vmax` on an all-zero error."""
    assert shared_error_vmax([]) > 0


# --- the memory budget, and why the frames are held ------------------------------------------------

def test_budget_admits_a_small_run():
    assert fits_in_frame_budget(10 * 10**6, 3, budget=100 * 10**6)


def test_budget_refuses_a_run_that_would_not_fit():
    assert not fits_in_frame_budget(40 * 10**6, 3, budget=100 * 10**6)


def test_budget_counts_every_sample_not_just_one():
    """`sample_nbytes` alone fits; three of them do not. A budget that forgets `n_samples` is no budget."""
    assert fits_in_frame_budget(40 * 10**6, 1, budget=100 * 10**6)
    assert not fits_in_frame_budget(40 * 10**6, 3, budget=100 * 10**6)


def test_default_budget_is_a_real_number():
    assert FRAME_BUDGET_BYTES > 0 and ERR_OUTLIER_K > 1


# --- the WIRING, not just the helpers -------------------------------------------------------------
# The helper tests above all passed while `animate()` still handed `emax=None` to every sample — a mutant
# that reverts the wiring is invisible to them. A rule proved in a pure function and never plumbed in is
# a rule that does not run. Drive `animate()` with the rollout stubbed out and assert what the draw call
# actually received.

def _stub_animate(monkeypatch, tmp_path, errfs, n_samples=3, budget=None):
    """Run `animate()` with `_roll_single` stubbed to yield fixed frames and `_render_single` stubbed to
    record the `emax` / `scale_note` it was handed. No matplotlib, no data, no rollout."""
    import autosim_render.animate as A

    seen: list[dict] = []

    def fake_roll(dataset_id, fn, n_steps, field, seed, field_names=None):
        i = seed - 7  # base_seed is 7 below
        e = errfs[i]
        gt = np.zeros_like(e)
        meta = {"requested": e.shape[0], "delivered": e.shape[0], "diverged_at": None}
        return (gt, gt.copy(), e, np.ones(e.shape[0])), "", meta

    def fake_render(dataset_id, fn, n_steps, field, fps, seed, theme, writer, fmt, out_path, sim_label,
                    layout="single", agent=None, field_names=None, frames=None, emax=None,
                    scale_note="per-sample colour scale", meta=None, **_kw):
        seen.append({"emax": emax, "note": scale_note, "held": frames is not None})
        return {"ok": True, "path": out_path, "steps": 5, "meanRmse": 1.0, "message": "ok"}

    monkeypatch.setattr(A, "_roll_single", fake_roll)
    monkeypatch.setattr(A, "_render_single", fake_render)
    monkeypatch.setattr(A, "_maybe_fit", lambda *a, **k: ("fitted", None))
    monkeypatch.setattr(A, "_apply_theme", lambda: {"field": "v", "err": "m", "line": "w"})
    monkeypatch.setattr(A, "configure_writer", lambda: ("pillow", "gif"))
    if budget is not None:
        monkeypatch.setattr(A, "FRAME_BUDGET_BYTES", budget)
    monkeypatch.setattr(A, "_compile", getattr(A, "_compile", None) or (lambda *a, **k: None), raising=False)

    A.animate({"datasetId": "d", "runCode": "def rollout(w,s,dt,n):\n    return w",
               "outPath": str(tmp_path / "o.gif"), "nSteps": 5, "nSamples": n_samples, "seed": 7})
    return seen


def test_animate_hands_every_sample_the_SAME_emax(monkeypatch, tmp_path):
    errfs = [_calm(1.0, 1), _calm(2.4, 2), _diverged(3)]
    seen = _stub_animate(monkeypatch, tmp_path, errfs)
    assert len(seen) == 3
    emaxes = {s["emax"] for s in seen}
    assert len(emaxes) == 1, f"samples were drawn on different scales: {emaxes}"
    assert seen[0]["emax"] == pytest.approx(shared_error_vmax(errfs))
    assert all(s["held"] for s in seen), "frames must be HELD and passed, never re-rolled"
    assert all("shared colour scale" in s["note"] for s in seen)


def test_animate_falls_back_LOUDLY_when_the_budget_is_exceeded(monkeypatch, tmp_path):
    """A silent fallback would be the same class of bug the shared scale removes."""
    errfs = [_calm(1.0, 1), _calm(1.0, 2), _calm(1.0, 3)]
    seen = _stub_animate(monkeypatch, tmp_path, errfs, budget=1)   # 1 byte: nothing fits
    assert seen, "samples must still render"
    assert all(s["emax"] is None for s in seen), "fallback must let each sample scale itself"
    assert all("per-sample colour scale" in s["note"] for s in seen), "the fallback must SAY SO"


def test_budget_is_read_at_call_time_not_bound_at_import(monkeypatch):
    """A `budget=FRAME_BUDGET_BYTES` default argument binds at import: the module global becomes
    decorative and the fallback branch unreachable. This is how the first implementation shipped."""
    import autosim_render.animate as A
    assert A.fits_in_frame_budget(10, 1)              # default budget: fits
    monkeypatch.setattr(A, "FRAME_BUDGET_BYTES", 1)
    assert not A.fits_in_frame_budget(10, 1), "FRAME_BUDGET_BYTES must be read at CALL time"


def test_robust_error_vmax_accepts_a_precomputed_decision():
    """fp16 frames, fp32 decisions. A replayed artifact carries the vmax the scorer computed
    before the cast; re-deriving it from fp16 could differ (fp16 max finite = 65504; a diverged |error|
    saturates to inf in exactly the frames the outlier rule judges) and nothing downstream would know."""
    e = _calm(1.0, 1)
    assert robust_error_vmax(e, precomputed=123.5) == pytest.approx(123.5)
    assert robust_error_vmax(e) != pytest.approx(123.5)   # and it still computes when not given one
