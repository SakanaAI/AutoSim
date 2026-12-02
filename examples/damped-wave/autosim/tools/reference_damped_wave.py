"""Exact program of the template dataset, for the agent-free install check:

    autosim evaluate --app <application repo>/autosim --datasets damped_wave \
        --program <application repo>/autosim/tools/reference_damped_wave.py

It advects the last input frame and damps it, so it reproduces the data up to the sampling of the
grid. It lives in `tools/`, which the seed does not read, so no run gives it to the agent; an
application's `references/` directory is the place for sources the agent should receive.
"""

import numpy as np


def rollout(initial_window, scalars, dt, n_steps):
    damping, speed = float(scalars[0]), float(scalars[1])
    last = np.asarray(initial_window[-1], dtype=np.float64)       # [ny, nx, 1]
    nx = last.shape[1]
    spectrum = np.fft.rfft(last, axis=1)
    wavenumber = 2.0 * np.pi * np.fft.rfftfreq(nx, d=1.0 / nx)    # per domain length
    out = np.empty((n_steps, *last.shape))
    for k in range(1, n_steps + 1):
        t = k * dt
        # A shift by speed * t / (2 pi) domain lengths in x, then the decay of the amplitude.
        phase = np.exp(-1j * wavenumber * speed * t / (2.0 * np.pi))[None, :, None]
        out[k - 1] = np.exp(-damping * t) * np.fft.irfft(spectrum * phase, n=nx, axis=1)
    return out
