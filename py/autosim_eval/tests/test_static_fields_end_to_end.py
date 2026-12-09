"""End-to-end static-context plumbing through trusted parent and sandbox child."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from autosim_eval.runner import run_eval


COMPARISON = (
    Path(__file__).resolve().parents[1] / "seed" / "rollout_rmse.py"
).read_text()

ACCESS = """
import numpy as np
def load_samples():
    records = []
    for scale in (1.0, 2.0):
        static = np.zeros((4, 5, 2), dtype=np.float64)
        static[..., 0] = scale
        static[..., 1] = np.linspace(0.5, 1.5, 20).reshape(4, 5)
        target = np.repeat(static[None, ..., :1], 2, axis=0)
        records.append({
            "data_in": np.zeros((2, 4, 5, 1), dtype=np.float64),
            "data_out": target,
            "static_fields": static,
            "scalars": np.empty(0),
            "dt": 0.1,
        })
    return {"train": records, "val": records}
"""

STATIC_SOLVER = """
import numpy as np
def fit(train):
    assert all(sample["static_fields"].shape == (4, 5, 2) for sample in train)
    return "fit saw static material maps"
def rollout(initial_window, scalars, dt, n_steps, static_fields=None):
    if static_fields is None:
        return np.zeros((n_steps, *initial_window.shape[1:]), dtype=np.float64)
    return np.repeat(static_fields[None, ..., :1], n_steps, axis=0)
"""

LEGACY_SOLVER = """
import numpy as np
def rollout(initial_window, scalars, dt, n_steps):
    return np.zeros((n_steps, *initial_window.shape[1:]), dtype=np.float64)
"""


def request(run_code: str, *, expose: bool) -> dict:
    return {
        "simulationId": "static-smoke",
        "datasetId": "maze_ds",
        "accessCode": ACCESS,
        "comparisonCode": COMPARISON,
        "runCode": run_code,
        "fieldNames": ["state"],
        "staticFieldNames": ["density", "speed_of_sound"],
        "exposeStaticFields": expose,
        "splits": ["train", "val"],
    }


def test_treatment_delivers_static_context_to_fit_and_rollout():
    response = run_eval(request(STATIC_SOLVER, expose=True))
    assert response["ran"] and response["shapeOk"] and response["finite"]
    assert response["staticContextDelivery"] == "passed"
    assert response["valRmse"] < 1e-12
    assert response["findings"] == "fit saw static material maps"


def test_control_removes_static_context_before_serialization():
    control = request(STATIC_SOLVER, expose=False)
    control["fit"] = False
    response = run_eval(control)
    assert response["ran"] and response["shapeOk"] and response["finite"]
    assert response["staticContextDelivery"] == "absent"
    assert response["valRmse"] > 0.1


def test_legacy_candidate_still_runs_and_records_omission():
    response = run_eval(request(LEGACY_SOLVER, expose=True))
    assert response["ran"] and response["shapeOk"] and response["finite"]
    assert response["staticContextDelivery"] == "legacy_omitted"


def test_static_channels_cannot_enter_dynamic_prediction_shape():
    bad = """
import numpy as np
def rollout(initial_window, scalars, dt, n_steps, static_fields=None):
    return np.repeat(static_fields[None, ...], n_steps, axis=0)
"""
    response = run_eval(request(bad, expose=True))
    assert response["ran"] and not response["shapeOk"]


def test_map_swap_changes_treatment_output_with_identical_dynamic_window():
    namespace: dict = {}
    exec(STATIC_SOLVER, namespace)  # noqa: S102 - fixed test fixture
    rollout = namespace["rollout"]
    window = np.zeros((2, 4, 5, 1))
    low = np.zeros((4, 5, 2)); low[..., 0] = 1
    high = np.zeros((4, 5, 2)); high[..., 0] = 7
    a = rollout(window, np.empty(0), 0.1, 2, low)
    b = rollout(window, np.empty(0), 0.1, 2, high)
    assert not np.array_equal(a, b)
