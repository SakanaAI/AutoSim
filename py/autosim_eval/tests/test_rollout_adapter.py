from __future__ import annotations

import numpy as np
import pytest

from autosim_eval.rollout_adapter import accepts_static_context, call_rollout


WINDOW = np.zeros((2, 3, 4, 1))
SCALARS = np.empty(0)
STATIC = np.arange(24.0).reshape(3, 4, 2)


def test_five_argument_rollout_receives_a_defensive_static_copy():
    seen = {}

    def rollout(window, scalars, dt, n_steps, static_fields=None):
        seen["before"] = static_fields.copy()
        static_fields[:] = -1
        return np.repeat(window[-1:], n_steps, axis=0)

    result, delivery = call_rollout(rollout, WINDOW, SCALARS, 0.1, 2, STATIC)
    assert delivery == "passed"
    assert result.shape == (2, 3, 4, 1)
    assert np.array_equal(seen["before"], STATIC)
    assert np.array_equal(STATIC, np.arange(24.0).reshape(3, 4, 2))


def test_legacy_rollout_runs_once_and_reports_omission():
    calls = 0

    def rollout(window, scalars, dt, n_steps):
        nonlocal calls
        calls += 1
        return np.repeat(window[-1:], n_steps, axis=0)

    _, delivery = call_rollout(rollout, WINDOW, SCALARS, 0.1, 2, STATIC)
    assert delivery == "legacy_omitted"
    assert calls == 1


def test_internal_type_error_is_not_retried_as_legacy():
    calls = 0

    def rollout(window, scalars, dt, n_steps, static_fields):
        nonlocal calls
        calls += 1
        raise TypeError("candidate bug")

    with pytest.raises(TypeError, match="candidate bug"):
        call_rollout(rollout, WINDOW, SCALARS, 0.1, 2, STATIC)
    assert calls == 1


def test_no_static_context_uses_exact_legacy_call():
    def rollout(window, scalars, dt, n_steps):
        return n_steps

    result, delivery = call_rollout(rollout, WINDOW, SCALARS, 0.1, 2)
    assert result == 2
    assert delivery == "absent"


def test_varargs_accepts_static_but_keyword_only_does_not():
    def varargs(a, b, c, d, *args):
        return args

    def keyword_only(a, b, c, d, *, static_fields=None):
        return static_fields

    assert accepts_static_context(varargs)
    assert not accepts_static_context(keyword_only)
