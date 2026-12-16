"""Analytic steady-state frequency response solver for the driven-oscillator `predict` example.

    autosim evaluate --app examples/driven-oscillator/autosim --datasets driven_oscillator \
        --program examples/driven-oscillator/autosim/tools/reference_driven_oscillator.py

Fits the overall static gain scale on training data and predicts gain and phase lag on held-out
examples without needing any rollout loop. Never given to the agent (tools/ stays out of seeds).
"""

import numpy as np

_STATE = {"static_scale": 1.0}


def _transfer(driving_params):
    x = np.asarray(driving_params, dtype=np.float64)
    omega = x[:, 0]
    zeta = x[:, 1]
    denom = np.sqrt((1.0 - omega**2) ** 2 + (2.0 * zeta * omega) ** 2)
    gain = 1.0 / np.maximum(denom, 1e-12)
    phase = np.arctan2(2.0 * zeta * omega, 1.0 - omega**2)
    return gain, phase


def fit(train):
    x = train["inputs"]["driving_params"] if isinstance(train["inputs"], dict) else train["inputs"]
    y = train["targets"]["steady_response"] if isinstance(train["targets"], dict) else train["targets"]
    gain, _ = _transfer(x)
    denom = float(np.dot(gain, gain))
    if denom > 0.0:
        _STATE["static_scale"] = float(np.dot(gain, y[:, 0]) / denom)
    return f"fitted static_scale={_STATE['static_scale']:.6f}"


def parameters():
    return {"static_scale": float(_STATE["static_scale"])}


def predict(driving_params):
    gain, phase = _transfer(driving_params)
    return np.stack([_STATE["static_scale"] * gain, phase], axis=1)
