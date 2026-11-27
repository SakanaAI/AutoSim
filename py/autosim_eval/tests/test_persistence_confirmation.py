"""The `persistence` label needs a rollout that copies the observed frames.

The static read finds no time-recurrence loop in an exact closed-form program, so it reads it as
`persistence`. `confirm_persistence` keeps that verdict only when the rollout also copies the observed
window, and labels the computed rollout `genuine`. The closed-form program here is the reference
program of the application template (`examples/application-template`): exact advection and damping
of the last input frame.
"""

from __future__ import annotations

import numpy as np
import pytest

from autosim_eval.code_genuineness import (
    COPY_MATCH_RTOL,
    GENUINE,
    PERSISTENCE,
    UNKNOWN_JULIA,
    classify_rollout_sources,
    confirm_persistence,
    rollout_copies_observed_frames,
)

CLOSED_FORM_SRC = """
import numpy as np


def rollout(initial_window, scalars, dt, n_steps):
    damping, speed = float(scalars[0]), float(scalars[1])
    last = np.asarray(initial_window[-1], dtype=np.float64)
    nx = last.shape[1]
    spectrum = np.fft.rfft(last, axis=1)
    wavenumber = 2.0 * np.pi * np.fft.rfftfreq(nx, d=1.0 / nx)
    out = np.empty((n_steps, *last.shape))
    for k in range(1, n_steps + 1):
        t = k * dt
        phase = np.exp(-1j * wavenumber * speed * t / (2.0 * np.pi))[None, :, None]
        out[k - 1] = np.exp(-damping * t) * np.fft.irfft(spectrum * phase, n=nx, axis=1)
    return out
"""

PERSISTENCE_SRC = """
import numpy as np


def rollout(initial_window, scalars, dt, n_steps):
    last = np.asarray(initial_window[-1], dtype=np.float64)
    return np.repeat(last[None], n_steps, axis=0)
"""

REPLAY_SRC = """
import numpy as np


def rollout(initial_window, scalars, dt, n_steps):
    window = np.asarray(initial_window, dtype=np.float64)
    return np.stack([window[k % len(window)] for k in range(n_steps)])
"""


def _load(src: str):
    namespace: dict = {}
    exec(compile(src, "<candidate>", "exec"), namespace)  # noqa: S102  (test fixture source)
    return namespace["rollout"]


def _cases(n_cases: int = 3, window: int = 4, horizon: int = 8, ny: int = 4, nx: int = 32):
    """Damped travelling waves, decoded to float32 as the evaluator hands them to the child."""
    rng = np.random.default_rng(0)
    x = np.arange(nx) / nx
    cases = []
    for _ in range(n_cases):
        damping, speed, dt = rng.uniform(0.1, 0.5), rng.uniform(0.5, 2.0), 0.05
        phase = rng.uniform(0, 2 * np.pi, size=(ny, 1))
        times = dt * np.arange(window + horizon)
        frames = np.stack([
            np.exp(-damping * t) * np.sin(2 * np.pi * (x[None, :] - speed * t / (2 * np.pi)) + phase)
            for t in times
        ])[..., None].astype(np.float32)
        cases.append({"data_in": frames[:window], "data_out": frames[window:],
                      "scalars": np.array([damping, speed]), "dt": dt})
    return cases


def _rolled(src: str, cases):
    rollout = _load(src)
    out = []
    for case in cases:
        preds = np.asarray(rollout(case["data_in"], case["scalars"], case["dt"], len(case["data_out"])))
        # The child returns float32 predictions with a singleton axis before each frame.
        out.append({"shape_ok": True, "finite": bool(np.isfinite(preds).all()),
                    "preds": preds.astype(np.float32)[:, None]})
    return out


@pytest.mark.parametrize("src", [CLOSED_FORM_SRC, PERSISTENCE_SRC, REPLAY_SRC])
def test_static_read_alone_says_persistence(src):
    # None of the three programs has a time-recurrence loop, so the static read cannot separate them.
    assert classify_rollout_sources([src], "python") == PERSISTENCE


def test_closed_form_program_is_not_labelled_persistence():
    cases = _cases()
    rolled = _rolled(CLOSED_FORM_SRC, cases)
    assert rollout_copies_observed_frames(rolled, cases) is False
    assert confirm_persistence(PERSISTENCE, rolled, cases) == GENUINE
    # The program is exact: its error is far above the copy tolerance only because the field moves.
    err = max(float(np.sqrt(np.mean((r["preds"][:, 0] - c["data_out"]) ** 2))) for r, c in zip(rolled, cases))
    assert err < 1e-5


@pytest.mark.parametrize("src", [PERSISTENCE_SRC, REPLAY_SRC])
def test_copy_programs_keep_the_persistence_label(src):
    cases = _cases()
    rolled = _rolled(src, cases)
    assert rollout_copies_observed_frames(rolled, cases) is True
    assert confirm_persistence(PERSISTENCE, rolled, cases) == PERSISTENCE


def test_one_computed_step_is_enough_to_drop_the_label():
    cases = _cases()
    rolled = _rolled(PERSISTENCE_SRC, cases)
    preds = rolled[-1]["preds"]
    preds[-1] = preds[-1] * np.float32(1.0 + 100 * COPY_MATCH_RTOL)
    assert rollout_copies_observed_frames(rolled, cases) is False


def test_without_a_comparable_case_the_static_verdict_stands():
    cases = _cases(n_cases=2)
    rolled = _rolled(CLOSED_FORM_SRC, cases)
    for result in rolled:
        result["finite"] = False
    assert rollout_copies_observed_frames(rolled, cases) is None
    assert confirm_persistence(PERSISTENCE, rolled, cases) == PERSISTENCE


def test_other_verdicts_pass_through():
    cases = _cases(n_cases=1)
    rolled = _rolled(PERSISTENCE_SRC, cases)
    assert confirm_persistence(GENUINE, rolled, cases) == GENUINE
    assert confirm_persistence(UNKNOWN_JULIA, rolled, cases) == UNKNOWN_JULIA
