import numpy as np


def rollout(initial_window, scalars, dt, n_steps):
    x = initial_window[-1].copy()
    d = 1.0
    out = []
    for _ in range(n_steps):
        x = d * x
        out.append(x.copy())
    return np.stack(out)
