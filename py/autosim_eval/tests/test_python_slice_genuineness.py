"""Python code genuineness for solvers that name no operator and step through a temporary.

A python reader that requires only a loop statement that reassigns a NAME from itself
(`u = u + …`, `u += …`) and a call whose name is in the operator vocabulary (`laplace`, `np.roll`,
`solve_ivp`, …) misses solvers written the common numpy way:

  - a finite-difference or finite-volume step written with slices (`p[1:] - p[:-1]`) names no
    operator, so acoustic flux solvers read `persistence`;
  - a step through a temporary (`pnext = …; p = pnext`, `moved = shift(state); state = moved`,
    `A, B = _rk4_step(A, B)`) has no statement that reassigns a name from itself.

A `persistence` label removes the version from the reported-version
choice, so a solver at validation RMSE 2.4e-7 was skipped for a worse version. The sources below are
excerpts of measured candidates (acoustic, Gray-Scott and plume_ds runs) that read `persistence`
before the fix, followed by carriers that must keep reading `persistence`.
"""

from __future__ import annotations

import pytest

from autosim_eval.code_genuineness import GENUINE, PERSISTENCE, classify_rollout_sources

# ── solvers that read `persistence` before the fix ────────────────────────────────────────────────

# Staggered pressure-velocity flux update on a variable-coefficient medium: slice differences only.
ACOUSTIC_STAGGERED_FLUX = """
import numpy as np

def rollout(initial_window, scalars, dt, n_steps, static_fields):
    q = np.asarray(initial_window, dtype=np.float64)
    nx, ny = q.shape[1:3]
    out = np.empty((int(n_steps), nx, ny, 3), dtype=np.float32)
    rho = np.maximum(np.asarray(static_fields[..., 0], dtype=np.float64), 1e-6)
    c = np.maximum(np.asarray(static_fields[..., 1], dtype=np.float64), 1e-6)
    K = rho * c * c
    dx = 2.0 / max(nx - 1, 1)
    dy = 2.0 / max(ny - 1, 1)
    p = q[-1, ..., 0].copy()
    vx0, vy0 = q[-1, ..., 1], q[-1, ..., 2]
    vx = np.empty((nx + 1, ny), dtype=np.float64)
    vy = np.empty((nx, ny + 1), dtype=np.float64)
    vx[1:nx] = 0.5 * (vx0[:-1] + vx0[1:])
    vy[:, 1:ny] = 0.5 * (vy0[:, :-1] + vy0[:, 1:])
    h = float(dt) / 4
    for k in range(int(n_steps)):
        for _ in range(4):
            gx = np.zeros_like(vx)
            gy = np.zeros_like(vy)
            gx[1:nx] = (p[1:] - p[:-1]) / dx
            gy[:, 1:ny] = (p[:, 1:] - p[:, :-1]) / dy
            vx[1:nx] -= h * gx[1:nx] / rho[1:]
            vy[:, 1:ny] -= h * gy[:, 1:ny] / rho[:, 1:]
            div = (vx[1:] - vx[:-1]) / dx + (vy[:, 1:] - vy[:, :-1]) / dy
            p -= h * K * div
        out[k, ..., 0] = p
        out[k, ..., 1] = 0.5 * (vx[:-1] + vx[1:])
        out[k, ..., 2] = 0.5 * (vy[:, :-1] + vy[:, 1:])
    return out
"""

# Godunov normal-wave update in a helper class: the faces are slices of a padded, axis-moved field.
ACOUSTIC_GODUNOV_HELPER = """
import numpy as np

class _NormalWaves:
    def __init__(self, rho, c):
        self.bulk = rho * c * c
        self.inv_rho = 1.0 / rho
        self.spacing = (2.0 / rho.shape[0], 2.0 / rho.shape[1])

    def rhs(self, q):
        derivative = np.zeros_like(q)
        for axis in (0, 1):
            state = np.moveaxis(q, axis, 0)
            change = np.moveaxis(derivative, axis, 0)
            p = np.pad(state[..., 0], ((1, 1), (0, 0)), mode="edge")
            v = np.pad(state[..., axis + 1], ((1, 1), (0, 0)), mode="edge")
            pl, pr, vl, vr = p[:-1], p[1:], v[:-1], v[1:]
            p_face = 0.5 * (pl + pr) + 0.5 * (vl - vr)
            v_face = 0.5 * (vl + vr) + 0.5 * (pl - pr)
            change[..., 0] -= np.moveaxis(self.bulk, axis, 0) * (v_face[1:] - v_face[:-1]) / self.spacing[axis]
            change[..., axis + 1] -= np.moveaxis(self.inv_rho, axis, 0) * (p_face[1:] - p_face[:-1]) / self.spacing[axis]
        return derivative

def rollout(initial_window, scalars, dt, n_steps, static_fields):
    window = np.asarray(initial_window, dtype=np.float64)
    output = np.empty((n_steps,) + window.shape[1:3] + (3,), dtype=np.float64)
    q = window[-1, ..., :3].copy()
    scheme = _NormalWaves(static_fields[..., 0], static_fields[..., 1])
    for frame in range(n_steps):
        for _ in range(8):
            q += dt / 8 * scheme.rhs(q)
        output[frame] = q
    return output
"""

# Leapfrog wave step through a temporary: no statement reassigns `p` from itself.
ACOUSTIC_LEAPFROG_TEMPORARY = """
import numpy as np
from scipy.ndimage import laplace

def rollout(initial_window, scalars, dt, n_steps, static_fields):
    w = np.asarray(initial_window, dtype=np.float64)
    K = np.asarray(static_fields)[..., 0]
    p0, p1 = w[-2, ..., 0], w[-1, ..., 0]
    dp = (p1 - p0) / float(dt)
    out = np.empty((int(n_steps),) + w.shape[1:], dtype=np.float64)
    p = p1.copy()
    for k in range(int(n_steps)):
        accel = K * laplace(p, mode="nearest")
        pnext = p + float(dt) * dp + 0.5 * float(dt) ** 2 * accel
        dp = (pnext - p) / float(dt)
        p = pnext
        out[k, ..., 0] = p
    return out
"""

# Gray-Scott integrated frame by frame with solve_ivp; the state comes back through `result.y`.
GRAY_SCOTT_SOLVE_IVP = """
import numpy as np
from scipy.integrate import solve_ivp

def rollout(initial_window, scalars, dt, n_steps):
    state = np.asarray(initial_window[-1], dtype=np.float64).copy()
    lx, ly, _ = state.shape
    F, kill = map(float, scalars[:2])

    def rhs(_t, flat):
        u = flat.reshape(lx, ly, 2)
        A, B = u[..., 0], u[..., 1]
        lapA = np.roll(A, 1, 0) + np.roll(A, -1, 0) + np.roll(A, 1, 1) + np.roll(A, -1, 1) - 4 * A
        lapB = np.roll(B, 1, 0) + np.roll(B, -1, 0) + np.roll(B, 1, 1) + np.roll(B, -1, 1) - 4 * B
        out = np.empty_like(u)
        out[..., 0] = 2e-5 * lapA - A * B * B + F * (1.0 - A)
        out[..., 1] = 1e-5 * lapB + A * B * B - (F + kill) * B
        return out.ravel()

    outputs = []
    for _ in range(int(n_steps)):
        result = solve_ivp(rhs, (0.0, float(dt)), state.ravel(), method="RK45")
        state = result.y[:, -1].reshape(lx, ly, 2)
        outputs.append(state.copy())
    return np.asarray(outputs, dtype=np.float32)
"""

# A tuple step `A, B = _rk4_step(A, B, …)` with the Laplacian in a helper.
GRAY_SCOTT_TUPLE_STEP = """
import numpy as np

def _lap5_periodic(u, inv_dx2):
    return (np.roll(u, 1, 0) + np.roll(u, -1, 0) + np.roll(u, 1, 1) + np.roll(u, -1, 1) - 4 * u) * inv_dx2

def _rk4_step(A, B, h, F, k, inv_dx2):
    def f(a, b):
        r = a * b * b
        return 2e-5 * _lap5_periodic(a, inv_dx2) - r + F * (1 - a), 1e-5 * _lap5_periodic(b, inv_dx2) + r - (F + k) * b
    k1a, k1b = f(A, B)
    return A + h * k1a, B + h * k1b

def rollout(initial_window, scalars, dt, n_steps):
    w = np.asarray(initial_window, dtype=np.float64)
    A, B = w[-1, ..., 0].copy(), w[-1, ..., 1].copy()
    out = []
    for _ in range(int(n_steps)):
        for _ in range(10):
            A, B = _rk4_step(A, B, dt / 10, scalars[0], scalars[1], 1.0)
        out.append(np.stack((A, B), axis=-1))
    return np.stack(out)
"""

# Scalarflow: a one-cell upward translation with anchored rows (a shifted-slice copy).
SCALARFLOW_SHIFTED_COPY = """
import numpy as np

def rollout(initial_window, scalars, dt, n_steps):
    frame = np.asarray(initial_window, dtype=np.float32)[-1].copy()
    lx, ly, fields = frame.shape
    out = np.empty((n_steps, lx, ly, fields), dtype=np.float32)
    anchor_rows = min(24, lx)
    for k in range(n_steps):
        moved = np.zeros_like(frame)
        moved[1:] = frame[:-1]
        moved[:anchor_rows] = frame[:anchor_rows]
        frame = np.maximum(moved, 0.0)
        out[k] = frame
    return out
"""

# Scalarflow: semi-Lagrangian rise by linear interpolation between neighbouring rows.
SCALARFLOW_ROW_INTERPOLATION = """
import numpy as np

def rollout(initial_window, scalars, dt, n_steps):
    obs = np.asarray(initial_window, dtype=np.float32)
    state = obs[-1].copy()
    lx, ly, nf = state.shape
    out = np.empty((n_steps, lx, ly, nf), dtype=np.float32)
    base = min(30, lx)
    for k in range(n_steps):
        nxt = np.zeros_like(state)
        nxt[:base] = state[:base]
        for r in range(base, lx):
            src = r - 0.5
            lo = int(np.floor(src))
            frac = src - lo
            if lo >= base and lo + 1 < lx:
                nxt[r] = (1.0 - frac) * state[lo] + frac * state[lo + 1]
        state = np.maximum(nxt, 0.0)
        out[k] = state
    return out
"""

# Scalarflow: the neighbour row index is precomputed with a wrap (`np.minimum(lo + 1, lx - 1)`).
SCALARFLOW_WRAPPED_NEIGHBOUR = """
import numpy as np

def rollout(initial_window, scalars, dt, n_steps):
    frame = np.asarray(initial_window, dtype=np.float32)[-1].copy()
    lx, ly, fields = frame.shape
    out = np.empty((n_steps, lx, ly, fields), dtype=np.float32)
    rows = np.arange(lx, dtype=np.float32)
    for k in range(n_steps):
        src = np.maximum(rows - 0.7, 0.0)
        lo = np.floor(src).astype(np.int32)
        hi = np.minimum(lo + 1, lx - 1)
        frac = (src - lo)[:, None, None]
        moved = frame[lo] * (1.0 - frac) + frame[hi] * frac
        frame = np.maximum(moved, 0.0)
        out[k] = frame
    return out
"""

# Scalarflow: advection by `scipy.ndimage.shift` and by `map_coordinates` (named operators).
SCALARFLOW_NDIMAGE_SHIFT = """
import numpy as np
from scipy.ndimage import shift

def rollout(initial_window, scalars, dt, n_steps):
    current = np.asarray(initial_window, dtype=np.float32)[-1].copy()
    out = np.empty((n_steps,) + current.shape, dtype=np.float32)
    for k in range(n_steps):
        moved = shift(current, shift=(0.6, 0.0, 0.0), order=1, mode="constant", cval=0.0)
        moved[:30] = current[:30]
        current = np.clip(moved, 0.0, 1.0)
        out[k] = current
    return out
"""

SCALARFLOW_MAP_COORDINATES = """
import numpy as np
from scipy.ndimage import map_coordinates

def rollout(initial_window, scalars, dt, n_steps):
    x = np.asarray(initial_window, dtype=np.float32)[-1].copy()
    lx, ly, nf = x.shape
    yy, xx = np.meshgrid(np.arange(lx), np.arange(ly), indexing="ij")
    result = np.empty((n_steps, lx, ly, nf), dtype=np.float32)
    for k in range(n_steps):
        moved = np.empty_like(x)
        for f in range(nf):
            moved[..., f] = map_coordinates(x[..., f], [yy - 0.6, xx], order=1, mode="constant")
        x = np.clip(moved, 0.0, 1.0)
        result[k] = x
    return result
"""

# An in-place update of a carried array region (subscript target), with a slice stencil.
IN_PLACE_SLICE_STENCIL = """
import numpy as np

def rollout(initial_window, scalars, dt, n_steps):
    u = np.asarray(initial_window, dtype=np.float64)[-1, ..., 0].copy()
    out = np.empty((n_steps,) + u.shape, dtype=np.float64)
    for k in range(n_steps):
        u[1:-1, 1:-1] += dt * (u[2:, 1:-1] + u[:-2, 1:-1] + u[1:-1, 2:] + u[1:-1, :-2] - 4 * u[1:-1, 1:-1])
        out[k] = u
    return out[..., None]
"""

SOLVERS = {
    "acoustic staggered flux": ACOUSTIC_STAGGERED_FLUX,
    "acoustic godunov helper": ACOUSTIC_GODUNOV_HELPER,
    "acoustic leapfrog temporary": ACOUSTIC_LEAPFROG_TEMPORARY,
    "gray-scott solve_ivp": GRAY_SCOTT_SOLVE_IVP,
    "gray-scott tuple step": GRAY_SCOTT_TUPLE_STEP,
    "plume_ds shifted copy": SCALARFLOW_SHIFTED_COPY,
    "plume_ds row interpolation": SCALARFLOW_ROW_INTERPOLATION,
    "plume_ds wrapped neighbour": SCALARFLOW_WRAPPED_NEIGHBOUR,
    "plume_ds ndimage shift": SCALARFLOW_NDIMAGE_SHIFT,
    "plume_ds map_coordinates": SCALARFLOW_MAP_COORDINATES,
    "in-place slice stencil": IN_PLACE_SLICE_STENCIL,
}


@pytest.mark.parametrize("name", sorted(SOLVERS))
def test_python_solver_without_a_named_operator_or_self_assignment_is_genuine(name):
    assert classify_rollout_sources([SOLVERS[name]]) == GENUINE
    assert classify_rollout_sources([SOLVERS[name]], language="python") == GENUINE


# ── carriers and per-cell models that must stay `persistence` ────────────────────────────────────

# Constant-derivative continuation: output slots written from the last frame, no carried state.
LINEAR_EXTRAPOLATION = """
import numpy as np

def rollout(initial_window, scalars, dt, n_steps, static_fields):
    w = np.asarray(initial_window)
    last = w[-1]
    rate = (last - w[-2]) / float(dt)
    out = np.empty((n_steps,) + last.shape)
    for k in range(1, n_steps + 1):
        out[k - 1] = last + (k * float(dt)) * rate
    return out
"""

# A per-cell decaying trend: state advances, but every cell only from itself.
PER_CELL_TREND = """
import numpy as np

def rollout(initial_window, scalars, dt, n_steps, static_fields):
    x = np.asarray(initial_window, dtype=np.float32)
    last = x[-1]
    slope = x[-1] - x[-2]
    out = np.empty((int(n_steps),) + last.shape, dtype=np.float32)
    state = last.copy()
    velocity = slope.copy()
    for k in range(int(n_steps)):
        velocity *= 0.88
        state = state + velocity
        out[k] = state
    return out
"""

# Time differences of the window (`w[1:] - w[:-1]`) feed a per-cell march: slot 0 of the window
# is time, so the slice pair is a frame difference and couples no cells.
FRAME_DIFFERENCE_MARCH = """
import numpy as np

def rollout(initial_window, scalars, dt, n_steps):
    w = np.asarray(initial_window, dtype=np.float64)
    trend = np.mean(w[1:] - w[:-1], axis=0)
    u = w[-1].copy()
    out = np.empty((n_steps,) + u.shape)
    for k in range(n_steps):
        u = u + trend
        out[k] = u
    return out
"""

# Replay of observed frames into output slots chosen by the loop variable.
CYCLIC_REPLAY = """
import numpy as np

def rollout(initial_window, scalars, dt, n_steps):
    w = np.asarray(initial_window)
    out = np.empty((n_steps,) + w.shape[1:])
    for k in range(n_steps):
        out[k] = w[k % len(w)]
        if k > 0:
            out[k] = 0.5 * (out[k] + out[k - 1])
    return out
"""

# A channel search with a running maximum, then `np.repeat`. The maximum is carried across the
# loop, but its new value never depends on its old one, and `np.gradient` is used only to score.
ARGMAX_THEN_REPEAT = """
import numpy as np

def rollout(initial_window, scalars, dt, n_steps):
    win = np.asarray(initial_window, dtype=np.float64)
    best, best_score = 0, -np.inf
    for c in range(win.shape[-1]):
        score = float(np.abs(np.gradient(win[-1, ..., c])[0]).mean())
        if score > best_score:
            best_score = score
            best = c
    last = win[-1].copy()
    return np.repeat(last[None, ...], n_steps, axis=0)
"""

# A DMD fit: snapshot pairs are time shifts of a matrix whose LAST axis is time, and the fallback
# is a per-cell damped extrapolation. No cell is coupled to a neighbour by the slices.
DMD_SNAPSHOT_SHIFT = """
import numpy as np

def rollout(initial_window, scalars, dt, n_steps):
    w = np.asarray(initial_window, dtype=np.float64)
    T = w.shape[0]
    Xc = (w - w.mean(axis=0)).reshape(T, -1).T
    X1, X2 = Xc[:, :-1], Xc[:, 1:]
    A = X2 @ np.linalg.pinv(X1)
    x = Xc[:, -1]
    out = []
    for _ in range(n_steps):
        x = A @ x
        out.append(x)
    return np.stack(out).reshape((n_steps,) + w.shape[1:])
"""

# A per-cell complex rotation; the phase is estimated from consecutive frames in a helper whose
# `z` is a stack of frames, while `rollout` binds another `z` to one frame.
PER_CELL_ROTATION_NAME_COLLISION = """
import numpy as np

def _estimate_theta(data):
    z = data[..., 0] + 1j * data[..., 1]
    acc = 0.0
    for i in range(z.shape[0] - 1):
        acc += np.vdot(z[i], z[i + 1])
    return float(np.angle(acc))

def rollout(initial_window, scalars, dt, n_steps):
    theta = _estimate_theta(np.asarray(initial_window))
    z = initial_window[-1, :, :, 0] + 1j * initial_window[-1, :, :, 1]
    out = []
    for _ in range(n_steps):
        z = z * np.exp(1j * theta)
        out.append(np.stack((z.real, z.imag), axis=-1))
    return np.stack(out)
"""

CARRIERS = {
    "linear extrapolation": LINEAR_EXTRAPOLATION,
    "per-cell trend": PER_CELL_TREND,
    "frame-difference march": FRAME_DIFFERENCE_MARCH,
    "cyclic replay": CYCLIC_REPLAY,
    "argmax then repeat": ARGMAX_THEN_REPEAT,
    "dmd snapshot shift": DMD_SNAPSHOT_SHIFT,
    "per-cell rotation name collision": PER_CELL_ROTATION_NAME_COLLISION,
}


@pytest.mark.parametrize("name", sorted(CARRIERS))
def test_carrier_or_per_cell_model_stays_persistence(name):
    assert classify_rollout_sources([CARRIERS[name]]) == PERSISTENCE


def test_a_container_loop_carries_no_state():
    # `prev = frame` walks the OBSERVED frames; it is an estimate of the input, not a time step.
    src = """
import numpy as np

def rollout(initial_window, scalars, dt, n_steps):
    frames = np.asarray(initial_window)
    prev = None
    diffs = []
    for frame in frames:
        if prev is not None:
            diffs.append(np.roll(frame, 1, 0) - prev)
        prev = frame
    return np.repeat(frames[-1:], n_steps, axis=0)
"""
    assert classify_rollout_sources([src]) == PERSISTENCE


def test_an_accumulator_slot_is_not_carried_state():
    # `gram[0, 0] += …` in a range loop accumulates a fit; it advances no field.
    src = """
import numpy as np

def rollout(initial_window, scalars, dt, n_steps):
    w = np.asarray(initial_window, dtype=np.float64)
    gram = np.zeros((2, 2))
    for c in range(w.shape[-1]):
        gram[0, 0] += float(np.sum(np.gradient(w[-1, ..., c])[0] ** 2))
    return np.repeat(w[-1:], n_steps, axis=0)
"""
    assert classify_rollout_sources([src]) == PERSISTENCE
