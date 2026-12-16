"""Custom per-example metrics for the driven-oscillator `predict` example."""

import numpy as np


def gain_rel_error(pred, truth, sample, profile):
    p = float(np.asarray(pred, dtype=float)[0])
    t = float(np.asarray(truth, dtype=float)[0])
    return abs(p - t) / max(abs(t), 1e-6)


def phase_mae(pred, truth, sample, profile):
    p = float(np.asarray(pred, dtype=float)[1])
    t = float(np.asarray(truth, dtype=float)[1])
    return abs(p - t)
