"""Trajectory loader of the renderer.

A re-rolled render (`autosim viz animate`, `autosim viz frames`) runs the simulation on one real
trajectory of its dataset. `load_trajectory` returns that trajectory:

  - for a dataset whose application module defines
    `load_trajectory(dataset_id, n_in, n_out, seed, field_names)`: that loader, which may return a
    longer trajectory than the scored windows;
  - for every other dataset: one window of the validation split (the training split when the
    dataset has no validation split) from the dataset's access code, the loader the evaluator runs.
    The request handler registers the access code with `use_access_code`; the window keeps the
    dataset's input length and horizon.

Returns: {"data_in": [Tin,*spatial,F], "data_out": [N,*spatial,F], "scalars": [S], "dt": float},
the shape the rollout code consumes.
"""

from __future__ import annotations

import os
import sys
from typing import Any

import numpy as np

# The application hooks come from dataset_registry (the applications named in AUTOSIM_APP_DIR).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # py/
import dataset_registry  # noqa: E402

# Access code per dataset id, registered by the request handler; the loaded windows are kept for the
# process, because a render draws several trajectories (and the fit draws more) from one dataset.
_ACCESS_CODES: dict[str, str] = {}
_ACCESS_WINDOWS: dict[str, list[dict[str, Any]]] = {}


def use_access_code(dataset_id: str | None, access_code: str | None) -> None:
    """Register the access code (the KB dataset's `accessCode`) that loads `dataset_id`."""
    if dataset_id and access_code:
        _ACCESS_CODES[dataset_id] = access_code
        _ACCESS_WINDOWS.pop(dataset_id, None)


def _access_windows(dataset_id: str) -> list[dict[str, Any]]:
    if dataset_id in _ACCESS_WINDOWS:
        return _ACCESS_WINDOWS[dataset_id]
    code = _ACCESS_CODES.get(dataset_id)
    if code is None:
        raise RuntimeError(
            f"no trajectory loader for {dataset_id!r}: its application defines no load_trajectory "
            "and the request carries no access code")
    # The access code builds only the splits the evaluator names in AUTOSIM_INTERNAL_EVAL_SPLITS.
    previous = os.environ.get("AUTOSIM_INTERNAL_EVAL_SPLITS")
    os.environ["AUTOSIM_INTERNAL_EVAL_SPLITS"] = "train,val"
    try:
        ns: dict[str, Any] = {"__name__": "_access"}
        exec(compile(code, "<access>", "exec"), ns)  # noqa: S102 - trusted dataset access code
        load = ns.get("load_samples")
        if not callable(load):
            raise RuntimeError(f"access code of {dataset_id!r} defines no load_samples()")
        data = load()
    finally:
        if previous is None:
            os.environ.pop("AUTOSIM_INTERNAL_EVAL_SPLITS", None)
        else:
            os.environ["AUTOSIM_INTERNAL_EVAL_SPLITS"] = previous
    windows = list(data.get("val") or []) or list(data.get("train") or [])
    if not windows:
        raise RuntimeError(f"access code of {dataset_id!r} returned no validation or training windows")
    _ACCESS_WINDOWS[dataset_id] = windows
    return windows


def _access_trajectory(dataset_id: str, n_out: int, seed: int) -> dict[str, Any]:
    windows = _access_windows(dataset_id)
    w = windows[int(np.random.default_rng(seed).integers(0, len(windows)))]
    traj = {"data_in": np.asarray(w["data_in"], dtype=np.float64),
            "data_out": np.asarray(w["data_out"], dtype=np.float64)[:n_out],
            "scalars": np.asarray(w.get("scalars", []), dtype=np.float64).ravel(),
            "dt": float(w["dt"])}
    return traj


def application_hook(dataset_id: str, name: str):
    """The function `name` of the application module that registered `dataset_id`, or None."""
    app = dataset_registry.application_for(dataset_id)
    hook = getattr(app.module, name, None) if app is not None else None
    return hook if callable(hook) else None


def load_trajectory(dataset_id: str, n_in: int = 4, n_out: int = 24, seed: int = 0,
                    field_names: list[str] | None = None) -> dict[str, Any]:
    """Load one real trajectory of a dataset (see the module docstring for the two loaders).

    `field_names`: the run's channel layout, from its KB or seed `fieldNames`. When given it takes
    precedence over the dataset's default layout (a run can use another channel set), so the render
    gives a simulation the channels the evaluator scored it on. An application loader receives it.

    A window whose channel count differs from `field_names` raises a ValueError: a simulation given
    the wrong channel count can produce a plausible picture of the wrong data, so the render never
    truncates or pads channels.
    """
    hook = application_hook(dataset_id, "load_trajectory")
    traj = hook(dataset_id, n_in, n_out, seed, field_names) if hook is not None else None
    if traj is None:
        traj = _access_trajectory(dataset_id, n_out, seed)
    if field_names is not None:
        got = int(np.asarray(traj["data_in"]).shape[-1])
        if got != len(field_names):
            raise ValueError(
                f"channel-count mismatch for {dataset_id!r}: the run's fieldNames declare "
                f"{len(field_names)} channels {field_names}, but the loaded window stacks {got}. "
                f"Refusing to render on a layout the eval never scored."
            )
    return traj
