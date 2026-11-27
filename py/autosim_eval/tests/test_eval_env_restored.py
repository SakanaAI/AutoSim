"""`run_eval` restores the process environment it sets for the access code.

The evaluator advertises the seed, the horizon and the requested splits to the trusted access code
through environment variables. Before the restore, an in-process caller (a test, a setup check)
handed them to the next evaluation: a later seeded draw read a stale `AUTOSIM_INTERNAL_EVAL_SEED`, a later
split check saw `AUTOSIM_INTERNAL_EVAL_SPLITS` set.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

PY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PY))

from autosim_eval.runner import EVAL_ENV_KEYS, run_eval  # noqa: E402

ROTATE = """
import numpy as np
def rollout(initial_window, scalars, dt, n_steps):
    last = np.asarray(initial_window, dtype=np.float64)[-1]
    return np.stack([last for _ in range(int(n_steps))], axis=0)
"""


@pytest.fixture()
def rotation_request(monkeypatch):
    monkeypatch.setenv("AUTOSIM_AGENT_SANDBOX", "none")
    proc = subprocess.run([sys.executable, "seed_kb.py"], cwd=str(PY), capture_output=True, text=True, timeout=600)
    if proc.returncode != 0:  # pragma: no cover - environment problem
        pytest.skip(f"seed_kb.py failed: {proc.stderr[-300:]}")
    seed = json.loads(proc.stdout)
    ds = next(d for d in seed["datasets"] if d["id"] == "rotation")
    return {
        "simulationId": "env", "datasetId": "rotation", "runCode": ROTATE, "accessCode": ds["accessCode"],
        "comparisonCode": seed["comparisonCode"], "fieldNames": ds.get("fieldNames", []),
        "splits": ["val", "train"], "fit": False, "feedback": False, "objective": "rmse",
        "seed": 7, "rolloutHorizon": 4,
    }


def test_run_eval_restores_the_environment(rotation_request, monkeypatch):
    for key in EVAL_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("AUTOSIM_INTERNAL_EVAL_SPLITS", "test")
    resp = run_eval(rotation_request)
    assert resp["ran"], resp.get("message")
    assert os.environ.get("AUTOSIM_INTERNAL_EVAL_SPLITS") == "test"
    assert os.environ.get("AUTOSIM_INTERNAL_EVAL_SEED") is None
    assert os.environ.get("AUTOSIM_INTERNAL_RP_HORIZON") is None
    assert os.environ.get("AUTOSIM_INTERNAL_STATIC_FIELDS") is None
