"""Python code genuineness for solvers whose time loop is a scipy ODE integrator.

A method-of-lines solver writes the spatial right-hand side and hands the time loop to
`scipy.integrate.solve_ivp` (`rhs(t, y)`) or `scipy.integrate.odeint` (`rhs(y, t)`). It has no
python loop that advances state, so the time-recurrence reader labeled it `persistence`, and under
the dynamics gate a solving version of that form was not reported and did not fire the
solved stop. The solvers below are shortened excerpts of a measured acoustic candidate (an
MC-limited wave-propagation right-hand side integrated by RK23) and of the same scheme through
`odeint`, `tfirst=True`, a lambda and `functools.partial`; each read `persistence` before this
reader. The carriers after them call an integrator with a derivative that does not read the state,
call it only inside `fit()`, or integrate a per-cell decay without spatial coupling, and must keep
reading `persistence`.
"""

from __future__ import annotations

import pytest

from autosim_eval.code_genuineness import GENUINE, PERSISTENCE, classify_rollout_sources

# ── solvers that read `persistence` before this reader ─────────────────────────────────────────────

# The measured form: a nested right-hand side that reshapes the flat state, accumulates face fluxes
# into a zero array by partial updates, and returns it flat; the integrator's trajectory is returned.
SOLVE_IVP_ACOUSTIC = """
import numpy as np
from scipy.integrate import solve_ivp

def rollout(initial_window, scalars, dt, n_steps, static_fields):
    observations = np.asarray(initial_window)
    nx, ny = observations.shape[1:3]
    material = np.asarray(static_fields, dtype=np.float64)
    impedance = material[..., 0] * material[..., 1]
    zl_x, zr_x = impedance[:-1, :], impedance[1:, :]
    inv_z_x = 1.0 / (zl_x + zr_x)

    def acoustic_rhs(t, state):
        q = state.reshape(nx, ny, 3)
        pressure = q[..., 0]
        ux = q[..., 1]
        tendency = np.zeros_like(q)
        jump_p = pressure[1:, :] - pressure[:-1, :]
        jump_u = ux[1:, :] - ux[:-1, :]
        left_wave = (jump_p - zr_x * jump_u) * inv_z_x
        right_wave = (jump_p + zl_x * jump_u) * inv_z_x
        tendency[:-1, :, 0] += zl_x * left_wave
        tendency[:-1, :, 1] -= left_wave
        tendency[1:, :, 0] -= zr_x * right_wave
        tendency[1:, :, 1] -= right_wave
        return tendency.ravel()

    times = float(dt) * np.arange(1, n_steps + 1)
    result = solve_ivp(acoustic_rhs, (0.0, float(times[-1])), observations[-1].ravel(),
                       method="RK23", t_eval=times)
    if not result.success:
        raise RuntimeError(result.message)
    return result.y.T.reshape(n_steps, nx, ny, 3)
"""

# `odeint` takes `rhs(y, t)`; the right-hand side is a module-level function with extra `args`.
ODEINT_DIFFUSION = """
import numpy as np
from scipy.integrate import odeint

def _rhs(y, t, nx, ny, kappa):
    u = y.reshape(nx, ny)
    lap = np.zeros_like(u)
    lap[1:-1, 1:-1] = u[2:, 1:-1] + u[:-2, 1:-1] + u[1:-1, 2:] + u[1:-1, :-2] - 4 * u[1:-1, 1:-1]
    return (kappa * lap).ravel()

def rollout(initial_window, scalars, dt, n_steps):
    w = np.asarray(initial_window, dtype=np.float64)
    nx, ny = w.shape[1:3]
    t = dt * np.arange(n_steps + 1)
    traj = odeint(_rhs, w[-1, ..., 0].ravel(), t, args=(nx, ny, 0.1))
    return traj[1:].reshape(n_steps, nx, ny, 1)
"""

# `odeint(..., tfirst=True)` takes `rhs(t, y)`; called through the `integrate` module.
ODEINT_TFIRST_ADVECTION = """
import numpy as np
from scipy import integrate

def rollout(initial_window, scalars, dt, n_steps):
    w = np.asarray(initial_window, dtype=np.float64)
    c = float(scalars[0])
    def rhs(t, y):
        return -c * (y - np.roll(y, 1)) / 0.01
    t = dt * np.arange(n_steps + 1)
    traj = integrate.odeint(rhs, w[-1].ravel(), t, tfirst=True)
    return traj[1:].reshape((n_steps,) + w.shape[1:])
"""

# A lambda right-hand side and an aliased import.
SOLVE_IVP_LAMBDA_ALIAS = """
import numpy as np
from scipy.integrate import solve_ivp as integrate_ivp

def _rhs(t, y, k):
    return k * (np.roll(y, 1) - 2 * y + np.roll(y, -1))

def rollout(initial_window, scalars, dt, n_steps):
    w = np.asarray(initial_window, dtype=np.float64)
    times = dt * np.arange(1, n_steps + 1)
    sol = integrate_ivp(lambda t, y: _rhs(t, y, 0.2), (0.0, times[-1]), w[-1].ravel(), t_eval=times)
    return sol.y.T.reshape((n_steps,) + w.shape[1:])
"""

# `functools.partial` binds the leading parameters; the state is the parameter after `t`.
SOLVE_IVP_PARTIAL = """
import numpy as np
from functools import partial
from scipy.integrate import solve_ivp

def _rhs(k, nx, ny, t, y):
    u = y.reshape(nx, ny)
    du = np.empty_like(u)
    du[:, 1:-1] = k * (u[:, 2:] - 2 * u[:, 1:-1] + u[:, :-2])
    du[:, 0] = du[:, -1] = 0.0
    return du.ravel()

def rollout(initial_window, scalars, dt, n_steps):
    w = np.asarray(initial_window, dtype=np.float64)
    nx, ny = w.shape[1:3]
    times = dt * np.arange(1, n_steps + 1)
    sol = solve_ivp(partial(_rhs, 0.3, nx, ny), (0.0, times[-1]), w[-1, ..., 0].ravel(), t_eval=times)
    return sol.y.T.reshape(n_steps, nx, ny, 1)
"""

SOLVERS = {
    "solve_ivp_acoustic": SOLVE_IVP_ACOUSTIC,
    "odeint_diffusion": ODEINT_DIFFUSION,
    "odeint_tfirst_advection": ODEINT_TFIRST_ADVECTION,
    "solve_ivp_lambda_alias": SOLVE_IVP_LAMBDA_ALIAS,
    "solve_ivp_partial": SOLVE_IVP_PARTIAL,
}


@pytest.mark.parametrize("name", sorted(SOLVERS))
def test_solver_stepped_by_an_ode_integrator_is_genuine(name):
    assert classify_rollout_sources([SOLVERS[name]]) == GENUINE


# ── carriers that keep `persistence` ───────────────────────────────────────────────────────────────

# The derivative is zero: the integrator returns the last frame at every step. `zeros_like(y)` reads
# only the shape of the state; the spatial operator elsewhere does not change the verdict.
ZERO_DERIVATIVE = """
import numpy as np
from scipy.integrate import solve_ivp

def rollout(initial_window, scalars, dt, n_steps):
    w = np.asarray(initial_window, dtype=np.float64)
    smooth = np.gradient(w[-1], axis=0)
    times = dt * np.arange(1, n_steps + 1)
    sol = solve_ivp(lambda t, y: np.zeros_like(y), (0.0, times[-1]), w[-1].ravel(), t_eval=times)
    return sol.y.T.reshape((n_steps,) + w.shape[1:])
"""

# The derivative is a function of time only (a drift fixed in advance), shape from `y.shape`.
TIME_ONLY_DRIFT = """
import numpy as np
from scipy.integrate import odeint

def _drift(y, t, rate):
    return rate * np.ones(y.shape) * np.cos(t)

def rollout(initial_window, scalars, dt, n_steps):
    w = np.asarray(initial_window, dtype=np.float64)
    d = np.diff(w[-1], axis=0)
    t = dt * np.arange(n_steps + 1)
    traj = odeint(_drift, w[-1].ravel(), t, args=(0.01,))
    return traj[1:].reshape((n_steps,) + w.shape[1:])
"""

# `odeint` fits a decay rate in `fit()`; `rollout` repeats the last frame.
INTEGRATOR_IN_FIT_ONLY = """
import numpy as np
from scipy.integrate import odeint

RATE = 0.0

def fit(train):
    global RATE
    def decay(y, t, k):
        return -k * y
    best = None
    for k in (0.1, 0.2, 0.3):
        for sample in train:
            y = odeint(decay, np.asarray(sample["data_in"])[-1].ravel(), [0.0, 1.0], args=(k,))
            err = float(np.mean((y[-1] - np.asarray(sample["data_out"])[0].ravel()) ** 2))
            if best is None or err < best[0]:
                best = (err, k)
    RATE = best[1]
    return f"k={RATE}"

def rollout(initial_window, scalars, dt, n_steps):
    w = np.asarray(initial_window)
    edges = np.gradient(w[-1], axis=0)
    return np.repeat(w[-1:], n_steps, axis=0)
"""

# A per-cell decay through `solve_ivp`: the state evolves, no cell is coupled to a neighbour. The
# integrator's own name is not the spatial half.
PER_CELL_DECAY = """
import numpy as np
from scipy.integrate import solve_ivp

def rollout(initial_window, scalars, dt, n_steps):
    w = np.asarray(initial_window, dtype=np.float64)
    k = 0.05
    times = dt * np.arange(1, n_steps + 1)
    sol = solve_ivp(lambda t, y: -k * y, (0.0, times[-1]), w[-1].ravel(), t_eval=times)
    return sol.y.T.reshape((n_steps,) + w.shape[1:])
"""

# Imports the integrator and never calls it.
IMPORT_ONLY = """
import numpy as np
from scipy.integrate import solve_ivp

def rollout(initial_window, scalars, dt, n_steps):
    w = np.asarray(initial_window)
    lap = w[-1, 2:] - 2 * w[-1, 1:-1] + w[-1, :-2]
    return np.repeat(w[-1:], n_steps, axis=0)
"""

CARRIERS = {
    "zero_derivative": ZERO_DERIVATIVE,
    "time_only_drift": TIME_ONLY_DRIFT,
    "integrator_in_fit_only": INTEGRATOR_IN_FIT_ONLY,
    "per_cell_decay": PER_CELL_DECAY,
    "import_only": IMPORT_ONLY,
}


@pytest.mark.parametrize("name", sorted(CARRIERS))
def test_carrier_with_an_ode_integrator_stays_persistence(name):
    assert classify_rollout_sources([CARRIERS[name]]) == PERSISTENCE
