"""A render that stops early must SAY it stopped early.

`_rollout_frames` breaks out of its loop on the first non-finite frame:

    if not np.all(np.isfinite(out)):
        break

and returns whatever it had. Nothing distinguishes "the simulation diverged at step 208" from "208 steps
were requested". A diverging rollout rendered 208 of 300 frames and reported `"rendered (208 steps)"` —
the render silently truncated a divergence and captioned the truncation as the request.

Eval is guarded — `_horizon_mismatch`
refuses to score a short roll — and **rendering is not**. A render has no scorer to contradict it, so a
length must be a RECORDED property, never inferred from the frame count.

Hermetic: stub rollouts, no data, no matplotlib.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PY))

import autosim_render.animate as A  # noqa: E402

H, W, F = 4, 4, 2
STEPS = 10


def _traj(steps=STEPS):
    rng = np.random.default_rng(0)
    return {"data_in": rng.normal(size=(2, H, W, F)),
            "data_out": rng.normal(size=(steps, H, W, F)),
            "scalars": np.zeros(1), "dt": 1.0}


def _finite_rollout(w, s, dt, n):
    return np.zeros((n, H, W, F))


def _diverging_rollout(w, s, dt, n):
    out = np.zeros((n, H, W, F))
    out[6:] = np.inf          # blows up at step 6
    return out


def _roll(fn, steps=STEPS):
    monkey = A.load_trajectory if hasattr(A, "load_trajectory") else None
    return A._roll_single.__wrapped__ if False else None


def test_healthy_rollout_reports_no_divergence(monkeypatch):
    monkeypatch.setattr("autosim_render.trajectory.load_trajectory", lambda *a, **k: _traj())
    frames, msg, meta = A._roll_single("d", _finite_rollout, STEPS, 0, seed=0)
    assert frames is not None
    assert meta["diverged_at"] is None
    assert meta["delivered"] == meta["requested"] == STEPS


def test_diverging_rollout_reports_WHERE_it_stopped(monkeypatch):
    """THE REPRO. Pre-fix this rendered 6 frames and called them '6 steps'."""
    monkeypatch.setattr("autosim_render.trajectory.load_trajectory", lambda *a, **k: _traj())
    frames, msg, meta = A._roll_single("d", _diverging_rollout, STEPS, 0, seed=0)
    assert frames is not None, "the finite prefix must still render"
    assert meta["diverged_at"] == 6, "must name the first non-finite step"
    assert meta["delivered"] == 6 and meta["requested"] == STEPS


def test_the_message_names_the_divergence_not_just_the_count(monkeypatch):
    """`'6 steps'` is indistinguishable from a request for 6. The message must say DIVERGED."""
    monkeypatch.setattr("autosim_render.trajectory.load_trajectory", lambda *a, **k: _traj())
    _, _, meta = A._roll_single("d", _diverging_rollout, STEPS, 0, seed=0)
    note = A.divergence_note(meta)
    assert "diverged" in note.lower()
    assert "6" in note and str(STEPS) in note


def test_healthy_rollout_has_an_empty_note(monkeypatch):
    monkeypatch.setattr("autosim_render.trajectory.load_trajectory", lambda *a, **k: _traj())
    _, _, meta = A._roll_single("d", _finite_rollout, STEPS, 0, seed=0)
    assert A.divergence_note(meta) == ""


def test_a_short_dataset_is_not_a_divergence(monkeypatch):
    """`requested` is capped by the trajectory's own length. Asking for 10 of a 4-frame dataset delivers
    4 and is NOT a divergence — conflating them would caption a short dataset as a diverged rollout."""
    monkeypatch.setattr("autosim_render.trajectory.load_trajectory", lambda *a, **k: _traj(steps=4))
    _, _, meta = A._roll_single("d", _finite_rollout, STEPS, 0, seed=0)
    assert meta["requested"] == 4 and meta["delivered"] == 4
    assert meta["diverged_at"] is None
    assert A.divergence_note(meta) == ""
