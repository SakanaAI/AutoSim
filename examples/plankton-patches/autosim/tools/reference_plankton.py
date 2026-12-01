"""Exact program of the dataset `plankton_patches`: the hidden model that generated the data.

    autosim evaluate --app <application repo>/autosim --datasets plankton_patches \
        --program <application repo>/autosim/tools/reference_plankton.py

`tools/stage_plankton.py` generates the data with `advance()` of this file, so this program
reproduces the data up to the float32 rounding of the stored frames. It lives in `tools/`, which
the seed does not read, so no run gives it to the agent. Read it after a run to compare what the
search found with the law; reading it before a run removes the point of the example.

The law, on a doubly periodic square of side 48 with prey P (field `prey`), grazers Z (field
`grazer`), and the current (ux, uy) and nutrient level K given per trajectory:

    dP/dt = -u.grad P + D_X P_xx + D_Y P_yy + r P (1 - P / K) - g Z P / (h + P)
    dZ/dt = -a u.grad Z + D_Z lap Z - chi div(Z grad P) + e g Z P / (h + P) - m Z - q Z^2

Derivatives are spectral (FFT); time stepping is the classical fourth-order Runge-Kutta scheme
with 20 steps per time unit.
"""

import numpy as np

# The hidden constants.
D_X, D_Y = 0.45, 0.1        # prey diffusivities along x and along y
D_Z = 0.5                   # grazer diffusivity
R, G, H = 1.0, 1.6, 0.3     # prey growth rate, maximum grazing rate, half-saturation prey level
E, M, Q = 0.6, 0.2, 0.3     # conversion efficiency, linear and quadratic grazer loss rates
CHI = 1.5                   # prey-taxis: grazers move up the prey gradient
A = 0.5                     # grazers drift at this fraction of the current
LENGTH = 48.0               # side of the periodic square
STEPS_PER_TIME = 20         # Runge-Kutta steps per time unit


def _wavenumbers(n):
    k = 2.0 * np.pi * np.fft.fftfreq(n, d=LENGTH / n)
    kx, ky = np.meshgrid(k, k, indexing="xy")   # fields are [y, x]: kx varies along the columns
    return kx, ky


def _tendency(p, z, ux, uy, nutrient, kx, ky):
    ph, zh = np.fft.fft2(p), np.fft.fft2(z)
    px, py = np.real(np.fft.ifft2(1j * kx * ph)), np.real(np.fft.ifft2(1j * ky * ph))
    zx, zy = np.real(np.fft.ifft2(1j * kx * zh)), np.real(np.fft.ifft2(1j * ky * zh))
    lap = -(kx ** 2 + ky ** 2)
    lap_prey = -(D_X * kx ** 2 + D_Y * ky ** 2)
    grazing = G * z * p / (H + p)
    taxis = np.real(np.fft.ifft2(1j * kx * np.fft.fft2(z * px) + 1j * ky * np.fft.fft2(z * py)))
    dp = (-(ux * px + uy * py) + np.real(np.fft.ifft2(lap_prey * ph))
          + R * p * (1.0 - p / nutrient) - grazing)
    dz = (-A * (ux * zx + uy * zy) + D_Z * np.real(np.fft.ifft2(lap * zh)) - CHI * taxis
          + E * grazing - M * z - Q * z ** 2)
    return dp, dz


def advance(p, z, scalars, dt, n_frames):
    """The frames at dt, 2 dt, ..., n_frames dt after the state (p, z): float64 [n_frames, ny, nx, 2]."""
    ux, uy, nutrient = (float(v) for v in scalars[:3])
    p, z = np.asarray(p, dtype=np.float64), np.asarray(z, dtype=np.float64)
    kx, ky = _wavenumbers(p.shape[1])
    n_sub = max(1, int(round(dt * STEPS_PER_TIME)))
    h = dt / n_sub
    out = np.empty((n_frames, *p.shape, 2))
    for frame in range(n_frames):
        for _ in range(n_sub):
            k1 = _tendency(p, z, ux, uy, nutrient, kx, ky)
            k2 = _tendency(p + 0.5 * h * k1[0], z + 0.5 * h * k1[1], ux, uy, nutrient, kx, ky)
            k3 = _tendency(p + 0.5 * h * k2[0], z + 0.5 * h * k2[1], ux, uy, nutrient, kx, ky)
            k4 = _tendency(p + h * k3[0], z + h * k3[1], ux, uy, nutrient, kx, ky)
            p = p + h / 6.0 * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
            z = z + h / 6.0 * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
        out[frame, ..., 0], out[frame, ..., 1] = p, z
    return out


def rollout(initial_window, scalars, dt, n_steps):
    last = np.asarray(initial_window[-1], dtype=np.float64)   # [ny, nx, 2]
    return advance(last[..., 0], last[..., 1], scalars, float(dt), int(n_steps))
