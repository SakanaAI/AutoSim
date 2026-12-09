"""Domain-metric tests.

Each assertion targets a specific bug CLASS the metric exists to resist, and the negative
controls are chosen so a naive mis-implementation goes red:

- MVPE must difference AFTER time-averaging: a mean-field emitter scores 0 EXACTLY. Writing
  ``mean(|pred - truth|)`` instead breaks this (the emitter differs frame-by-frame) → the
  ``test_mvpe_meanfield_emitter_is_zero`` test kills that mutation. This is the whole reason MVPE
  is a NEGATIVE CONTROL and never a selection objective.
- ``joint_w1`` must include the POSITION coordinates: a rigid shift must score > 0 while the
  translation-flattered ``ek_dist`` scores ~0 on the same shift. Dropping the coords (value-only,
  the obvious sliced-W1 hand-roll) makes ``joint_w1`` translation-invariant too → the
  ``test_joint_w1_sees_translation_ek_does_not`` contrast kills that mutation.
"""

import numpy as np
import pytest

# The domain metrics live INLINE in the scorer (rollout_rmse.py is exec()'d as bare comparisonCode,
# so it cannot import a sibling module). Offline analysis imports them the same way.
from autosim_eval.seed import rollout_rmse as dm


def _roll(preds, truth, finite=True):
    """One-IC (rolled, samples) pair with the scorer's shapes: [K, H, W, F]."""
    return ([{"preds": np.asarray(preds, float), "finite": finite}],
            [{"data_out": np.asarray(truth, float)}])


def _truth(K=6, H=16, W=16, F=2, seed=1):
    rng = np.random.default_rng(seed)
    # smooth-ish evolving field so gradients / spectra are non-degenerate
    base = rng.standard_normal((H, W, F))
    frames = [base + 0.3 * t * rng.standard_normal((H, W, F)) for t in range(K)]
    return np.stack(frames)


# ------------------------------------------------ mean-field control (`mean_field_control`/valMeanFieldControl)
# These tests pin the mean-field negative-control property.

def test_mvpe_meanfield_emitter_is_zero():
    """The defining property: a model emitting truth's TIME-MEAN every step scores MVPE = 0
    exactly (it integrates out time). Kills ``mean(|pred-truth|)`` — for the emitter that is the
    time-variance of truth, strictly > 0."""
    T = _truth()
    emitter = np.broadcast_to(T.mean(axis=0), T.shape).copy()  # constant = truth's mean field
    rolled, samples = _roll(emitter, T)
    assert dm.mean_field_control(rolled, samples) == pytest.approx(0.0, abs=1e-12)
    # sanity: truth is genuinely time-varying, so a mean(|p-t|) impl would NOT be ~0 here
    assert float(np.mean(np.abs(emitter - T))) > 1e-3


def test_mvpe_positive_for_biased_mean():
    """A model with a different mean field scores MVPE > 0."""
    T = _truth()
    biased = T + 0.5
    rolled, samples = _roll(biased, T)
    assert dm.mean_field_control(rolled, samples) == pytest.approx(0.5, abs=1e-9)


# --------------------------------------------------------------- ek_dist vs joint_w1 (F4 contrast)

def test_ek_dist_translation_flattered_joint_w1_is_not():
    """The load-bearing F4 contrast on ONE shifted field: the spectral distance is ~0 under a
    rigid roll (shift theorem), the joint (value,position) sliced-W1 is clearly > 0. If either
    half fails, the battery has no alignment-breaking member (or ek_dist isn't really spectral)."""
    T = _truth(seed=3)
    shifted = np.roll(T, shift=4, axis=1)  # rigid translation = the 57486 window cheat
    rolled, samples = _roll(shifted, T)
    ek = dm.ek_dist(rolled, samples)
    jw = dm.joint_w1(rolled, samples)
    assert ek is not None and jw is not None
    assert ek < 1e-6, f"ek_dist should be translation-invariant, got {ek}"
    assert jw > 1e-2, f"joint_w1 must SEE the translation, got {jw}"


def test_identity_scores_zero():
    """Perfect prediction: every metric ~0 (joint_w1/ek_dist exactly, mvpe exactly)."""
    T = _truth(seed=5)
    rolled, samples = _roll(T.copy(), T)
    assert dm.mean_field_control(rolled, samples) == pytest.approx(0.0, abs=1e-12)
    assert dm.ek_dist(rolled, samples) == pytest.approx(0.0, abs=1e-9)
    assert dm.joint_w1(rolled, samples) == pytest.approx(0.0, abs=1e-9)
    assert dm.grad_pdf_w1(rolled, samples) == pytest.approx(0.0, abs=1e-9)


def test_ek_and_grad_see_oversmoothing():
    """Over-smoothing strips high-k energy and collapses the gradient marginal — caught by both
    the spectral distance and the gradient-PDF W1 (over-smoothing lies in no
    invariance group, so unlike translation it IS detected)."""
    from scipy.ndimage import gaussian_filter
    T = _truth(seed=7)
    blurred = np.stack([np.stack([gaussian_filter(T[t, ..., c], 2.0)
                                  for c in range(T.shape[-1])], axis=-1)
                        for t in range(T.shape[0])])
    rolled, samples = _roll(blurred, T)
    assert dm.ek_dist(rolled, samples) > 1e-3
    assert dm.grad_pdf_w1(rolled, samples) > 1e-3


# --------------------------------------------------------------------------- guards & deps

def test_none_when_nothing_finite():
    T = _truth()
    rolled, samples = _roll(T.copy(), T, finite=False)
    assert dm.mean_field_control(rolled, samples) is None
    assert dm.ek_dist(rolled, samples) is None
    assert dm.joint_w1(rolled, samples) is None
    assert dm.grad_pdf_w1(rolled, samples) is None


def test_channel_count_respected():
    """The function medians over whatever F the (already-sliced) array carries — a 1-field input
    and a 2-field input give a scalar computed over exactly those fields (F8 is upstream, but the
    metric must not hardcode a channel count)."""
    T = _truth(F=1, seed=9)
    rolled, samples = _roll(T + 0.2, T)
    assert dm.mean_field_control(rolled, samples) == pytest.approx(0.2, abs=1e-9)


def test_grad_pdf_w1_loud_when_dep_absent(monkeypatch):
    """A missing dependency RAISES, never returns a silent None. Kills the
    ``try/except: pass`` degradation route."""
    monkeypatch.setattr(dm, "_DM_HAVE_W1", False)
    T = _truth()
    with pytest.raises(dm.MetricDependencyError):
        dm.grad_pdf_w1(*_roll(T.copy(), T))


def test_joint_w1_deterministic():
    """Reproducible from trace alone (seeded projections): two calls agree bit-for-bit."""
    T = _truth(seed=11)
    a = dm.joint_w1(*_roll(np.roll(T, 3, axis=2), T))
    b = dm.joint_w1(*_roll(np.roll(T, 3, axis=2), T))
    assert a == b


# --------------------------------------------------------------------------- per-step primacy (Q2)

def test_per_step_length_and_scalar_is_mean():
    """Per-step arrays match the horizon length, and the scalar is their nan-mean (the
    array is primary, the scalar a derived convenience)."""
    T = _truth(K=6, seed=13)
    rolled, samples = _roll(np.roll(T, 2, axis=1), T)
    for per_step_fn, scalar_fn in [(dm.ek_dist_per_step, dm.ek_dist),
                                   (dm.joint_w1_per_step, dm.joint_w1),
                                   (dm.grad_pdf_w1_per_step, dm.grad_pdf_w1)]:
        ps = per_step_fn(rolled, samples)
        assert ps is not None and len(ps) == 6
        assert scalar_fn(rolled, samples) == pytest.approx(float(np.nanmean(ps)), rel=1e-9)


def test_joint_w1_per_step_sees_onset():
    """The whole point of per-step: a rollout that tracks truth for the first half and
    then rigidly shifts must show joint_w1 RISING at the onset step — a horizon scalar would hide it."""
    T = _truth(K=8, seed=17)
    pred = T.copy()
    pred[4:] = np.roll(T[4:], 5, axis=1)  # shift kicks in at step 4
    ps = dm.joint_w1_per_step(*_roll(pred, T))
    assert ps is not None and len(ps) == 8
    early = float(np.mean(ps[:4]))
    late = float(np.mean(ps[4:]))
    assert early < 1e-6, f"pre-onset should be ~0, got {early}"
    assert late > 10 * (early + 1e-9), f"post-onset must jump, early={early} late={late}"
