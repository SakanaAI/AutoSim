"""Hermetic non-CFD fixture for the generic simulator-capability ABI."""

from __future__ import annotations

import numpy as np

_QUARTER_TURNS = 1


def configure(instance):
    global _QUARTER_TURNS
    _QUARTER_TURNS = int(instance["parameters"]["quarter_turns_per_step"])


def rollout(initial_window, scalars, dt, n_steps):
    del scalars, dt
    state = np.asarray(initial_window, dtype=np.float64)[-1].copy()
    trajectory = []
    for _ in range(int(n_steps)):
        state = np.rot90(state, k=_QUARTER_TURNS, axes=(0, 1)).copy()
        trajectory.append(state)
    return np.stack(trajectory, axis=0)
