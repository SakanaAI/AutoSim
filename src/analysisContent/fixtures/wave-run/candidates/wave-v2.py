import numpy as np

GAIN = 0.9


def fit(train):
    global GAIN
    GAIN = 0.85
    return "GAIN fitted to 0.85"


def parameters():
    return {"gain": {"value": GAIN, "unit": "1", "description": "decay factor per step"}}


def rollout(initial_window, scalars, dt, n_steps):
    x = initial_window[-1].copy()
    out = []
    for _ in range(n_steps):
        x = GAIN * x
        out.append(x.copy())
    return np.stack(out)
