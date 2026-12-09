"""Python code genuineness for solvers whose time step lives in a helper, a closure or a jax loop.

The python reader looks for the time step in the statements of a `for`/`while` loop. Three common
spellings put it elsewhere and read `persistence` before this reader:

  - the loop calls a helper that updates its array arguments in place (`_advance(q, dq, …)` with
    `q[2:-2, 2:-2] += dq[2:-2, 2:-2]` inside), and the loop body assigns nothing;
  - the loop calls a closure that updates arrays of the enclosing scope (`nonlocal p` and
    `vx[1:, :] -= h * gx` inside `advance()`);
  - there is no python loop: `jax.lax.scan`, `lax.while_loop` or `lax.fori_loop` calls a body
    function with the carry and takes the carry it returns as the next state.

A `persistence` label removes the version from the reported-version
choice and from the solved stop, so an acoustic solver at validation RMSE 2.4e-7 was not reported and
its run did not stop. The solver sources below are shortened excerpts of measured candidates
(acoustic and turbulent-radiative-layer runs, a 2D Euler run); each read `persistence` before this
reader. The carriers after them return the input, a copy of it, or values computed from no state
the program advances, and must keep reading `persistence`; each has a spatial operator, so the
recurrence half alone decides.
"""

from __future__ import annotations

import pytest

from autosim_eval.code_genuineness import GENUINE, PERSISTENCE, classify_rollout_sources

# ── solvers that read `persistence` before this reader ─────────────────────────────────────────────

# Wave-propagation step in a helper that updates its padded state argument in place; the time loop
# only calls it and copies the interior into the output frame.
ACOUSTIC_IN_PLACE_HELPER = """
import numpy as np

def _fill_ghost(q):
    q[1, 2:-2] = q[2, 2:-2]
    q[0, 2:-2] = q[3, 2:-2]
    q[-2:, 2:-2] = q[-3:-2, 2:-2]
    q[:, 1] = q[:, 2]
    q[:, 0] = q[:, 3]
    q[:, -2:] = q[:, -3:-2]

def _advance(q, dq, K, c, Z, sx, sy):
    _fill_ghost(q)
    dq.fill(0.0)
    zl, zr = Z[:-1, 1:-1], Z[1:, 1:-1]
    dp = q[1:, 1:-1, 0] - q[:-1, 1:-1, 0]
    du = q[1:, 1:-1, 1] - q[:-1, 1:-1, 1]
    am = (-dp + zr * du) / (zl + zr)
    ap = (dp + zl * du) / (zl + zr)
    am_face, ap_face = am[1:-1], ap[1:-1]
    kl, kr = K[1:-2, 1:-1], K[2:-1, 1:-1]
    cl, cr = c[1:-2, 1:-1], c[2:-1, 1:-1]
    dq[1:-2, 1:-1, 0] -= sx * kl * am_face
    dq[2:-1, 1:-1, 0] -= sx * kr * ap_face
    dq[1:-2, 1:-1, 1] += sx * cl * am_face
    dq[2:-1, 1:-1, 1] -= sx * cr * ap_face
    q[2:-2, 2:-2] += dq[2:-2, 2:-2]

def rollout(initial_window, scalars, dt, n_steps, static_fields):
    initial = np.asarray(initial_window[-1, ..., :3], dtype=np.float64)
    nx, ny, _ = initial.shape
    output = np.empty((n_steps, nx, ny, 3), dtype=np.float32)
    aux = np.asarray(static_fields, dtype=np.float64)
    rho = np.pad(np.maximum(aux[..., 0], 1e-12), 2, mode="edge")
    c = np.pad(np.maximum(aux[..., 1], 1e-12), 2, mode="edge")
    K, Z = rho * c * c, rho * c
    dx, dy = 2.0 / nx, 2.0 / ny
    max_substep = 0.9 * min(dx, dy) / max(float(np.max(aux[..., 1])), 1e-12)
    substeps = [max_substep] * int(abs(float(dt)) / max_substep)
    q = np.empty((nx + 4, ny + 4, 3), dtype=np.float64)
    q[2:-2, 2:-2] = initial
    dq = np.empty_like(q)
    for frame in range(n_steps):
        for h in substeps:
            _advance(q, dq, K, c, Z, h / dx, h / dy)
        output[frame] = q[2:-2, 2:-2]
    return output
"""

# Staggered pressure-velocity update in a closure over the enclosing scope (`nonlocal`).
ACOUSTIC_NONLOCAL_CLOSURE = """
import numpy as np

def rollout(initial_window, scalars, dt, n_steps, static_fields):
    x = np.asarray(initial_window, dtype=np.float64)
    rho = np.maximum(np.asarray(static_fields)[..., 0], 1e-8)
    c = np.maximum(np.asarray(static_fields)[..., 1], 1e-8)
    K = rho * c * c
    dx = 2.0 / max(x.shape[1] - 1, 1)
    dy = 2.0 / max(x.shape[2] - 1, 1)
    p = x[-1, ..., 0].copy()
    vx = x[-1, ..., 1].copy()
    vy = x[-1, ..., 2].copy()
    nsub = max(1, int(np.ceil(float(dt) * float(np.max(c)) / (0.42 * min(dx, dy)))))
    h = float(dt) / nsub
    irho = 1.0 / rho

    def advance():
        nonlocal p, vx, vy
        gx = np.diff(p, axis=0) / dx
        gy = np.diff(p, axis=1) / dy
        vx[1:, :] -= h * (0.5 * (irho[:-1, :] + irho[1:, :])) * gx
        vy[:, 1:] -= h * (0.5 * (irho[:, :-1] + irho[:, 1:])) * gy
        vx[0, :] = 0.0
        vy[:, 0] = 0.0
        dvx = np.zeros_like(p)
        dvy = np.zeros_like(p)
        dvx[:-1, :] = (vx[1:, :] - vx[:-1, :]) / dx
        dvy[:, :-1] = (vy[:, 1:] - vy[:, :-1]) / dy
        p -= h * K * (dvx + dvy)

    out = np.empty((n_steps,) + p.shape + (3,), dtype=np.float32)
    for k in range(n_steps):
        for _ in range(nsub):
            advance()
        out[k, ..., 0] = p
        out[k, ..., 1] = vx
        out[k, ..., 2] = vy
    return out
"""

# The same closure without `nonlocal`: the arrays of the enclosing scope are updated through
# subscripts only, which needs no declaration.
ACOUSTIC_FREE_NAME_CLOSURE = ACOUSTIC_NONLOCAL_CLOSURE.replace(
    "        nonlocal p, vx, vy\n", "").replace(
    "        p -= h * K * (dvx + dvy)", "        p[...] -= h * K * (dvx + dvy)")

# Finite-volume Euler step with cooling, adaptive substeps in `lax.while_loop` inside `lax.scan`.
TRL_JAX_SCAN_WHILE = """
import jax
import jax.numpy as jnp
import numpy as np

_GAMMA = 5.0 / 3.0

def _primitive(q):
    rho = jnp.maximum(q[..., 0], 1e-6)
    vx, vy = q[..., 1] / rho, q[..., 2] / rho
    pressure = jnp.maximum((_GAMMA - 1.0) * (q[..., 3] - 0.5 * rho * (vx * vx + vy * vy)), 1e-6)
    return jnp.stack((rho, vx, vy, pressure), axis=-1)

def _euler_rhs(q, dx, dy):
    w = _primitive(q)
    flux_x = q * w[..., 1:2]
    flux_y = q * w[..., 2:3]
    return (-(flux_x - jnp.roll(flux_x, 1, axis=0)) / dx
            - (flux_y - jnp.roll(flux_y, 1, axis=1)) / dy)

def _evolve(q0, interval, dx, dy, n_steps):
    def one_frame(q, _):
        def advance(state):
            q_now, t = state
            w = _primitive(q_now)
            sound = jnp.sqrt(_GAMMA * w[..., 3] / w[..., 0])
            sx = jnp.max(jnp.abs(w[..., 1]) + sound)
            sy = jnp.max(jnp.abs(w[..., 2]) + sound)
            h = jnp.minimum(interval - t, 0.65 / (sx / dx + sy / dy + 1.0e-10))
            first = q_now + h * _euler_rhs(q_now, dx, dy)
            end = 0.5 * (q_now + first + h * _euler_rhs(first, dx, dy))
            return end, t + h

        q, _ = jax.lax.while_loop(
            lambda state: state[1] < interval - 5.0e-7,
            advance, (q, jnp.asarray(0.0, dtype=q.dtype)))
        w = _primitive(q)
        frame = jnp.stack((w[..., 0], w[..., 3], w[..., 1], w[..., 2]), axis=-1)
        return q, frame

    _, trajectory = jax.lax.scan(one_frame, q0, xs=None, length=n_steps)
    return trajectory

def rollout(initial_window, scalars, dt, n_steps):
    latest = np.asarray(initial_window)[-1].astype(np.float32)
    nx, ny = latest.shape[:2]
    rho, pressure, vx, vy = (latest[..., k] for k in range(4))
    energy = pressure / (_GAMMA - 1.0) + 0.5 * rho * (vx * vx + vy * vy)
    conserved = np.stack((rho, rho * vx, rho * vy, energy), axis=-1)
    result = _evolve(jnp.asarray(conserved), float(dt), 1.0 / nx, 3.0 / ny, int(n_steps))
    return np.asarray(result, dtype=np.float32)
"""

# 2D Euler with an RK2 step in `lax.fori_loop` inside `lax.scan` (imported as `from jax import lax`).
EULER_JAX_FORI_SCAN = """
import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

def _flux_div_x(U, dx):
    F = jnp.concatenate([U[:1], U, U[-1:]], axis=0)
    nx = U.shape[0]
    return -(F[1:nx + 1] - F[0:nx]) / dx

def _flux_div_y(U, dy):
    F = jnp.concatenate([U[:, :1], U, U[:, -1:]], axis=1)
    ny = U.shape[1]
    return -(F[:, 1:ny + 1] - F[:, 0:ny]) / dy

def _Lop(U, dx, dy):
    return _flux_div_x(U, dx) + _flux_div_y(U, dy)

def _rk2_step(U, h, dx, dy):
    U1 = U + h * _Lop(U, dx, dy)
    return 0.5 * U + 0.5 * (U1 + h * _Lop(U1, dx, dy))

def _make_rollout(dx, dy, dt, nsub, n_steps):
    h = dt / nsub

    def frame_step(U, _):
        def sub_step(i, Ui):
            return _rk2_step(Ui, h, dx, dy)
        U = lax.fori_loop(0, nsub, sub_step, U)
        return U, U

    @jax.jit
    def run(U0):
        _, traj = lax.scan(frame_step, U0, None, length=n_steps)
        return traj

    return run

def rollout(initial_window, scalars, dt, n_steps):
    w = np.asarray(initial_window)
    run = _make_rollout(1.0 / w.shape[1], 1.0 / w.shape[2], float(dt), 4, int(n_steps))
    return np.asarray(run(jnp.asarray(w[-1], dtype=jnp.float32)))
"""

SOLVERS = {
    "in-place helper": ACOUSTIC_IN_PLACE_HELPER,
    "nonlocal closure": ACOUSTIC_NONLOCAL_CLOSURE,
    "free-name closure": ACOUSTIC_FREE_NAME_CLOSURE,
    "jax scan and while_loop": TRL_JAX_SCAN_WHILE,
    "jax fori_loop in scan": EULER_JAX_FORI_SCAN,
}


@pytest.mark.parametrize("name", sorted(SOLVERS))
def test_solver_stepping_in_a_helper_closure_or_jax_loop_is_genuine(name):
    assert classify_rollout_sources([SOLVERS[name]]) == GENUINE


# ── carriers: input returned unchanged, a copy returned, nothing derived from the state ──────────

_HEAD = """
import numpy as np

def _lap(a):
    return np.roll(a, 1, 0) + np.roll(a, -1, 0) + np.roll(a, 1, 1) + np.roll(a, -1, 1) - 4 * a
"""

# The input frame returned unchanged; a helper in the loop only reads it.
INPUT_UNCHANGED = _HEAD + """
def _energy(u):
    return float(np.sum(_lap(u) ** 2))

def rollout(initial_window, scalars, dt, n_steps):
    w = np.asarray(initial_window, dtype=np.float64)
    last = w[-1]
    for k in range(int(n_steps)):
        _energy(last)
    return np.repeat(w[-1:], int(n_steps), axis=0)
"""

# A copy of the last frame written to every output slot by a helper that receives the slot index.
COPY_PER_SLOT_HELPER = _HEAD + """
def _emit(out, k, frame):
    out[k, ...] = frame.copy()

def rollout(initial_window, scalars, dt, n_steps):
    w = np.asarray(initial_window, dtype=np.float64)
    last = w[-1].copy()
    out = np.empty((int(n_steps),) + last.shape)
    for k in range(int(n_steps)):
        _emit(out, k, last)
    return out
"""

# A helper resets the carried array to the observed frame each step: nothing derived from the state.
RESET_TO_OBSERVED_HELPER = _HEAD + """
def _reset(state, frame):
    state[...] = frame

def rollout(initial_window, scalars, dt, n_steps):
    w = np.asarray(initial_window, dtype=np.float64)
    last = w[-1]
    state = np.empty_like(last)
    out = np.empty((int(n_steps),) + last.shape)
    for k in range(int(n_steps)):
        _reset(state, last)
        out[k] = state
    return out
"""

# A closure writes output slots chosen by the loop.
SLOT_WRITING_CLOSURE = _HEAD + """
def rollout(initial_window, scalars, dt, n_steps):
    w = np.asarray(initial_window, dtype=np.float64)
    last = w[-1]
    out = np.empty((int(n_steps),) + last.shape)

    def emit(k):
        out[k, ...] = last

    for k in range(int(n_steps)):
        emit(k)
    return out
"""

# A helper rebinds its parameter (`u = u + …`) and the call discards the result: the caller's array
# is never advanced.
REBOUND_PARAMETER_HELPER = _HEAD + """
def _step(u, dt):
    u = u + dt * _lap(u)
    return u

def rollout(initial_window, scalars, dt, n_steps):
    w = np.asarray(initial_window, dtype=np.float64)
    state = w[-1].copy()
    out = np.empty((int(n_steps),) + state.shape)
    for k in range(int(n_steps)):
        _step(state, dt)
        out[k] = state
    return out
"""

# A `fit()` closure accumulates normal equations over observed frame pairs (`nonlocal XtX`); the
# rollout repeats the last frame.
FIT_ACCUMULATOR_CLOSURE = _HEAD + """
def fit(train):
    XtX = np.zeros((2, 2))
    Xty = np.zeros(2)
    n_acc = 0

    def add_pair(u_last, y):
        nonlocal XtX, Xty, n_acc
        X = np.stack([u_last.ravel(), _lap(u_last).ravel()], axis=1)
        XtX += X.T @ X
        Xty += X.T @ y.ravel()
        n_acc += 1

    for item in train:
        frames = np.asarray(item["data_in"], dtype=np.float64)
        for t in range(1, frames.shape[0]):
            add_pair(frames[t - 1, ..., 0], frames[t, ..., 0])
    return "fitted" if n_acc else "no pairs"

def rollout(initial_window, scalars, dt, n_steps):
    w = np.asarray(initial_window)
    return np.repeat(w[-1:], int(n_steps), axis=0)
"""

# jax loops that hand the carry back as it came.
JAX_CARRY_UNCHANGED = """
import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

def _lap(a):
    return jnp.roll(a, 1, 0) + jnp.roll(a, -1, 0) - 2 * a

def _hold(i, v):
    return v

def _repack(state):
    q, t = state
    return q, t

def rollout(initial_window, scalars, dt, n_steps):
    x0 = jnp.asarray(np.asarray(initial_window)[-1])
    _ = _lap(x0)
    x1 = lax.fori_loop(0, 4, _hold, x0)
    x2, _ = lax.while_loop(lambda s: False, _repack, (x1, 0.0))
    _, traj = jax.lax.scan(lambda c, _: (c, c), x2, None, length=int(n_steps))
    return np.asarray(traj)
"""

# A scan over the observed frames (the jax form of `for frame in frames`) estimates a mean; the
# rollout repeats it.
JAX_SCAN_OVER_OBSERVED = """
import jax
import jax.numpy as jnp
import numpy as np

def rollout(initial_window, scalars, dt, n_steps):
    window = jnp.asarray(np.asarray(initial_window))
    total, _ = jax.lax.scan(lambda c, x: (c + x, None), jnp.zeros_like(window[0]), xs=window)
    mean = total / window.shape[0] + 0.0 * jnp.roll(window[-1], 1, 0)
    return np.repeat(np.asarray(mean)[None], int(n_steps), axis=0)
"""

CARRIERS = {
    "input returned unchanged": INPUT_UNCHANGED,
    "copy written per slot by a helper": COPY_PER_SLOT_HELPER,
    "reset to the observed frame by a helper": RESET_TO_OBSERVED_HELPER,
    "closure writing output slots": SLOT_WRITING_CLOSURE,
    "helper rebinding its parameter": REBOUND_PARAMETER_HELPER,
    "fit accumulator closure": FIT_ACCUMULATOR_CLOSURE,
    "jax carry handed back": JAX_CARRY_UNCHANGED,
    "jax scan over observed frames": JAX_SCAN_OVER_OBSERVED,
}


@pytest.mark.parametrize("name", sorted(CARRIERS))
def test_carrier_with_a_helper_closure_or_jax_loop_stays_persistence(name):
    assert classify_rollout_sources([CARRIERS[name]]) == PERSISTENCE


def test_helper_outside_a_time_loop_carries_no_state():
    # The in-place helper is called once, outside any loop: one update is not a time integration.
    src = ACOUSTIC_IN_PLACE_HELPER.replace(
        "    for frame in range(n_steps):\n        for h in substeps:\n"
        "            _advance(q, dq, K, c, Z, h / dx, h / dy)\n        output[frame] = q[2:-2, 2:-2]\n",
        "    _advance(q, dq, K, c, Z, max_substep / dx, max_substep / dy)\n    output[:] = q[2:-2, 2:-2]\n")
    assert "for frame" not in src
    assert classify_rollout_sources([src]) == PERSISTENCE


def test_array_bound_in_the_loop_before_the_call_is_not_carried():
    # `u` is copied from the observed frame at the start of every iteration, so the helper smooths a
    # per-iteration copy: every output frame is the same smoothed input.
    src = _HEAD + """
def _relax(u):
    u[1:-1] += 0.1 * (u[2:] - 2 * u[1:-1] + u[:-2])

def rollout(initial_window, scalars, dt, n_steps):
    w = np.asarray(initial_window, dtype=np.float64)
    out = np.empty((int(n_steps),) + w.shape[1:])
    for k in range(int(n_steps)):
        u = w[-1].copy()
        _relax(u)
        out[k] = u
    return out
"""
    assert classify_rollout_sources([src]) == PERSISTENCE
    # The same helper on an array carried across iterations advances it.
    carried = src.replace("        u = w[-1].copy()\n", "").replace(
        "    for k in range(int(n_steps)):\n", "    u = w[-1].copy()\n    for k in range(int(n_steps)):\n")
    assert classify_rollout_sources([carried]) == GENUINE
