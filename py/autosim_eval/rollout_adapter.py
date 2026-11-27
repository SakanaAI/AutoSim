"""One-shot adapter for optional static rollout context.

The adapter decides from the callable signature before invocation. It never
retries a candidate after ``TypeError`` because that would misclassify errors
raised inside a valid five-argument rollout as legacy-signature fallbacks.
"""

from __future__ import annotations

import inspect
from typing import Literal

import numpy as np

StaticContextDelivery = Literal["absent", "passed", "legacy_omitted"]


def accepts_static_context(rollout) -> bool:
    """Whether ``rollout`` accepts a fifth positional argument (or ``*args``)."""
    try:
        parameters = inspect.signature(rollout).parameters.values()
    except (TypeError, ValueError):
        return False
    positional = 0
    for parameter in parameters:
        if parameter.kind is inspect.Parameter.VAR_POSITIONAL:
            return True
        if parameter.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            positional += 1
    return positional >= 5


def call_rollout(
    rollout,
    window: np.ndarray,
    scalars: np.ndarray,
    dt: float,
    n_steps: int,
    static_fields: np.ndarray | None = None,
) -> tuple[object, StaticContextDelivery]:
    """Invoke once, defensively copying supplied static context."""
    if static_fields is None:
        return rollout(window, scalars, dt, n_steps), "absent"
    if not accepts_static_context(rollout):
        return rollout(window, scalars, dt, n_steps), "legacy_omitted"
    static_copy = np.asarray(static_fields, dtype=np.float64).copy()
    result = rollout(window, scalars, dt, n_steps, static_copy)
    # Framework-owned language adapters may discover applicability only after
    # juliacall sees concrete argument types. Candidate Python functions do not
    # set this attribute and therefore use the ordinary "passed" result.
    delivery = getattr(rollout, "_autosim_static_delivery", "passed")
    if delivery not in ("passed", "legacy_omitted"):
        delivery = "passed"
    return result, delivery
