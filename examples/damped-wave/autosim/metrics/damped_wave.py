"""Problem metrics of the damped-wave dataset: one function per metric of `damped_wave.json`,
f(pred, truth, sample, profile), called by the evaluator once per validation window with the
prediction and the target as float64 arrays `[steps, *spatial, field]` (docs/applications.md). The
evaluator takes the mean over the windows; a None is left out of the mean.
"""

from __future__ import annotations

import math

import numpy as np


def _pattern_corr(p: np.ndarray, t: np.ndarray) -> float | None:
    """Centred pattern correlation of two fields, None when either is constant."""
    p = p.ravel() - p.mean()
    t = t.ravel() - t.mean()
    den = math.sqrt(float(p @ p) * float(t @ t))
    return float(p @ t) / den if den > 0 else None


def corr_mean(pred, truth, sample, profile):
    """Pattern correlation of the displacement, mean over the steps of the window."""
    corr = [_pattern_corr(pred[k, ..., 0], truth[k, ..., 0]) for k in range(truth.shape[0])]
    defined = [c for c in corr if c is not None]
    return float(np.mean(defined)) if defined else None


def corr_last(pred, truth, sample, profile):
    """Pattern correlation of the displacement at the last step of the window."""
    return _pattern_corr(pred[-1, ..., 0], truth[-1, ..., 0])


def amp_ratio(pred, truth, sample, profile):
    """Amplitude ratio of the displacement over the window, prediction over truth."""
    truth_sq = float(np.sum(truth[..., 0] ** 2))
    return math.sqrt(float(np.sum(pred[..., 0] ** 2)) / truth_sq) if truth_sq > 0 else None
