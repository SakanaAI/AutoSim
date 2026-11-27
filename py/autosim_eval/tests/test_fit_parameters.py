"""`parameters()` capture: bounded JSON of the fitted values, recorded with the fit's identity.

The pinned properties:

  * the call happens AFTER every scored rollout, so the scores of a candidate with and without a
    `parameters()` function are identical, and a failing `parameters()` never fails the evaluation;
  * the conversion is bounded (depth, keys, elements, bytes) and never emits a non-JSON number;
  * `stateMatchesFit` says whether the program state at the call still equals the state right after
    `fit`, tri-state as the fit witness;
  * the fit identity is computed parent-side and moves when one training value moves.
"""

import collections
import json
import os
import subprocess
import unittest
from pathlib import Path

import numpy as np
import pytest

from autosim_eval import fit_parameters as fp

PY_DIR = Path(__file__).resolve().parents[2]   # .../py


# --- conversion and bounds ----------------------------------------------------------------------

def test_a_dict_of_named_values_with_matrices_converts_to_rows():
    Entry = collections.namedtuple("Entry", ["value", "description"])
    raw = {
        "damping": Entry(np.float64(0.12), "monthly damping, 1/month"),
        "coupling": {"value": np.arange(6.0).reshape(2, 3), "description": "2x3 coupling"},
        "count": np.int64(4),
        "flag": np.bool_(True),
    }
    out = fp.to_jsonable(raw)
    assert out["damping"] == {"value": 0.12, "description": "monthly damping, 1/month"}
    assert out["coupling"]["value"] == [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]
    assert out["count"] == 4 and out["flag"] is True
    json.dumps(out, allow_nan=False)


def test_non_finite_values_become_named_strings_never_invalid_json():
    out = fp.to_jsonable({"a": float("nan"), "b": np.array([np.inf, -np.inf, 1.0])})
    assert out == {"a": "NaN", "b": ["Inf", "-Inf", 1.0]}
    json.dumps(out, allow_nan=False)


def test_a_large_array_is_summarized_with_its_shape():
    big = np.linspace(-1.0, 1.0, fp.MAX_ELEMENTS + 1)
    out = fp.to_jsonable({"pattern": big})["pattern"]
    assert out["shape"] == [fp.MAX_ELEMENTS + 1]
    assert "exceed" in out["omitted"]
    assert out["min"] == -1.0 and out["max"] == 1.0


def test_depth_and_unknown_objects_are_bounded_without_calling_their_methods():
    class Opaque:
        def __repr__(self):  # pragma: no cover - must never be called
            raise AssertionError("repr was called")

    nested: dict = {}
    cur = nested
    for _ in range(fp.MAX_DEPTH + 3):
        cur["x"] = {}
        cur = cur["x"]
    out = fp.to_jsonable({"deep": nested, "obj": Opaque()})
    assert out["obj"] == {"type": "Opaque"}
    assert "[depth limit]" in json.dumps(out)


def test_an_oversized_mapping_keeps_entries_in_order_and_names_what_it_left_out():
    value = {f"k{i:03d}": "x" * 1000 for i in range(200)}
    kept, size, truncated = fp.bound(value, max_bytes=20_000)
    assert truncated and size > 20_000
    assert len(json.dumps(kept)) <= 20_000
    names = [k for k in kept if not k.startswith("[")]
    assert names == sorted(names) and names[0] == "k000"
    marker = kept["[bounded]"]
    assert marker["omittedCount"] + len(names) == 200


def test_every_scalar_survives_large_matrices_and_large_arrays_are_summarized():
    """Large monthly matrices named first must not push the small scalars out of the record."""
    big = [[float(i * 31 + j) for j in range(31)] for i in range(120)]
    value = {"a_matrix": {"value": big, "unit": "1/month", "description": "coupling by month"},
             "b_matrix": big, "relaxation_rate": {"value": 0.125, "unit": "1/month"},
             "stability_shift": -0.5, "c_matrix": big}
    kept, size, truncated = fp.bound(value, max_bytes=20_000)
    assert truncated and size > 20_000 and len(json.dumps(kept)) <= 20_000
    assert kept["relaxation_rate"] == {"value": 0.125, "unit": "1/month"} and kept["stability_shift"] == -0.5
    assert [k for k in kept if not k.startswith("[")] == ["a_matrix", "b_matrix", "relaxation_rate",
                                                          "stability_shift", "c_matrix"][:len(kept) - 1]
    shortened = kept["[bounded]"]["shortened"]
    assert shortened, kept["[bounded]"]
    for name in shortened:
        entry = kept[name]
        summary = entry["value"] if isinstance(entry, dict) and "value" in entry else entry
        assert summary["shape"] == [120, 31] and summary["min"] == 0.0 and len(summary["head"]) == 8
    if "a_matrix" in shortened:
        assert kept["a_matrix"]["unit"] == "1/month"


def test_a_record_within_the_limit_is_unchanged():
    value = {"rate": 0.5, "matrix": [[1.0, 2.0], [3.0, 4.0]]}
    assert fp.bound(value) == (value, len(json.dumps(value, separators=(",", ":"))), False)


def test_capture_records_an_error_and_never_raises():
    def broken():
        raise RuntimeError("no fitted state")

    out = fp.capture(broken, state_matches_fit=None, after_fit=True)
    assert out["parameters_defined"] is True and out["parameters_called"] is False
    assert "RuntimeError: no fitted state" in out["parameters_error"]
    assert fp.capture(None, None, False)["parameters_defined"] is False


def test_pre_serialized_julia_text_is_parsed_and_bounded():
    text = fp.PreSerialized('{"gain":{"value":[[1.0,2.0]],"description":"d"}}')
    out = fp.capture(lambda: text, state_matches_fit=True, after_fit=True)
    assert out["parameters"] == {"gain": {"value": [[1.0, 2.0]], "description": "d"}}
    assert out["parameters_state_matches_fit"] is True


def test_the_parent_rejects_a_record_with_non_json_numbers():
    out = fp.from_status({"parameters": {"a": float("nan")}, "parameters_defined": True,
                          "parameters_called": True})
    assert out["fitParameters"] is None
    assert "rejected" in out["fitParametersStatus"]["error"]


def test_the_fit_identity_names_calendar_windows_and_moves_with_one_value():
    def window(year, month, v=0.0):
        return {"data_in": np.full((12, 2, 3, 1), v, dtype=np.float32),
                "data_out": np.zeros((24, 2, 3, 1), dtype=np.float32),
                "scalars": np.array([year, month], dtype=np.float64), "dt": 1.0}

    train = [window(1983, 4), window(1990, 12)]
    ident = fp.fit_identity(train, seed=0, seed_source="request", fit_horizon=0,
                            scalar_names=["init_year", "init_month"], dtype=np.float32)
    assert ident["nWindows"] == 2 and ident["fitHorizon"] == 24
    assert ident["windowScalars"] == [[1983.0, 4.0], [1990.0, 12.0]]
    moved = fp.fit_identity([window(1983, 4), window(1990, 12, v=1e-3)], seed=0, seed_source="request",
                            fit_horizon=0, scalar_names=["init_year", "init_month"], dtype=np.float32)
    assert moved["trainSha256"] != ident["trainSha256"]
    assert fp.fit_identity([], seed=0, seed_source="request", fit_horizon=0, scalar_names=[],
                           dtype=np.float32) is None


# --- the Julia serializer ------------------------------------------------------------------------
#
# Exercised in a SUBPROCESS for the same reason as the fit witness's Julia half: juliacall embeds a
# Julia runtime and can fault during interpreter teardown.

_JULIA_PROBE = r"""
import json, os, sys
sys.path.insert(0, %(py_dir)r)
from autosim_eval import fit_parameters as fp
from juliacall import Main as jl

jl.seval('''
const _DAMP = Ref(0.25)
const _C = [1.0 2.0 3.0; 4.0 5.0 6.0]
parameters() = Dict(
    "damping" => (value = _DAMP[], description = "monthly damping, 1/month \"quoted\""),
    "coupling" => (value = _C, description = "2x3 coupling"),
    "bad" => (value = NaN, description = "undefined"),
    "pattern" => (value = zeros(5000), description = "too large"),
    "label" => :sym,
)
''')
call = fp.julia_caller(jl, jl.parameters)
out = fp.capture(call, state_matches_fit=True, after_fit=True)
print("RESULT " + json.dumps(out["parameters"]), flush=True)
os._exit(0)
"""


def _python() -> str:
    return os.environ.get("AUTOSIM_EVAL_PYTHON", "")


def test_the_julia_serializer_writes_rows_named_values_and_bounded_arrays():
    py = _python()
    if not py:
        pytest.skip("needs AUTOSIM_EVAL_PYTHON with juliacall")
    proc = subprocess.run([py, "-c", _JULIA_PROBE % {"py_dir": str(PY_DIR)}],
                          capture_output=True, text=True, timeout=900)
    line = next((l for l in proc.stdout.splitlines() if l.startswith("RESULT ")), None)
    if line is None:
        pytest.skip(f"no usable Julia runtime here: {proc.stderr[-300:]}")
    out = json.loads(line[len("RESULT "):])
    assert out["damping"] == {"value": 0.25, "description": 'monthly damping, 1/month "quoted"'}
    assert out["coupling"]["value"] == [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    assert out["bad"]["value"] == "NaN"
    assert out["pattern"]["value"]["shape"] == [5000]
    assert out["label"] == "sym"


# --- end to end through the real eval child ------------------------------------------------------

FITTED = '''
import numpy as np

_GAIN = np.ones(1)

def fit(train_samples):
    _GAIN[0] = 0.5
    return "FITTED"

def rollout(initial_window, scalars, dt, n_steps):
    last = np.asarray(initial_window, dtype=np.float64)[-1] * _GAIN[0]
    return np.stack([last for _ in range(int(n_steps))], axis=0)
'''

WITH_PARAMETERS = FITTED + '''
def parameters():
    return {"gain": {"value": float(_GAIN[0]), "description": "multiplier of the last input frame"}}
'''

BROKEN_PARAMETERS = FITTED + '''
def parameters():
    raise ValueError("parameters are not available")
'''

STATE_MOVES_IN_ROLLOUT = '''
import numpy as np

_GAIN = np.ones(1)
_CALLS = [0]

def fit(train_samples):
    _GAIN[0] = 0.5
    return "FITTED"

def rollout(initial_window, scalars, dt, n_steps):
    _CALLS[0] += 1
    last = np.asarray(initial_window, dtype=np.float64)[-1] * _GAIN[0]
    return np.stack([last for _ in range(int(n_steps))], axis=0)

def parameters():
    return {"gain": float(_GAIN[0])}
'''


def _seed() -> dict:
    proc = subprocess.run([_python(), "seed_kb.py"], cwd=str(PY_DIR),
                          capture_output=True, text=True, timeout=600)
    if proc.returncode != 0:  # pragma: no cover - environment problem, not a contract failure
        raise RuntimeError(f"seed_kb.py failed: {proc.stderr[-500:]}")
    return json.loads(proc.stdout)


def _run_eval(run_code: str) -> dict:
    seed = _seed()
    ds = next(d for d in seed["datasets"] if d["id"] == "rotation")
    req = {
        "simulationId": "fit-parameters", "datasetId": "rotation", "runCode": run_code,
        "accessCode": ds["accessCode"], "comparisonCode": seed["comparisonCode"],
        "fieldNames": ds.get("fieldNames", []), "splits": ["val", "train"],
        "fit": True, "feedback": True, "objective": "rmse", "seed": 0,
    }
    proc = subprocess.run([_python(), "-m", "autosim_eval", "run"], cwd=str(PY_DIR),
                          input=json.dumps(req), capture_output=True, text=True, timeout=1200)
    if proc.returncode != 0:  # pragma: no cover
        raise RuntimeError(f"autosim_eval run failed: {proc.stderr[-800:]}")
    return json.loads(proc.stdout)


@unittest.skipUnless(_python(), "needs AUTOSIM_EVAL_PYTHON")
class ParametersEndToEnd(unittest.TestCase):
    def test_values_are_recorded_with_the_fit_and_scores_are_unchanged(self):
        plain = _run_eval(FITTED)
        resp = _run_eval(WITH_PARAMETERS)
        self.assertTrue(resp["ran"], resp.get("message"))
        self.assertEqual(resp["valRmse"], plain["valRmse"])
        self.assertEqual(resp["fitParameters"],
                         {"gain": {"value": 0.5, "description": "multiplier of the last input frame"}})
        status = resp["fitParametersStatus"]
        self.assertTrue(status["called"] and status["afterFit"])
        self.assertIs(status["stateMatchesFit"], True)
        self.assertIsNone(status["error"])
        ident = resp["fitIdentity"]
        self.assertEqual(ident["seed"], 0)
        self.assertEqual(ident["nWindows"], len(ident["windowScalars"]))
        self.assertEqual(len(ident["trainSha256"]), 64)
        self.assertIsNone(plain["fitParameters"])
        self.assertFalse(plain["fitParametersStatus"]["defined"])

    def test_a_failing_parameters_function_never_fails_the_evaluation(self):
        plain = _run_eval(FITTED)
        resp = _run_eval(BROKEN_PARAMETERS)
        self.assertTrue(resp["ran"], resp.get("message"))
        self.assertEqual(resp["valRmse"], plain["valRmse"])
        self.assertIsNone(resp["fitParameters"])
        self.assertIn("ValueError", resp["fitParametersStatus"]["error"])

    def test_state_changed_by_the_rollouts_is_reported(self):
        resp = _run_eval(STATE_MOVES_IN_ROLLOUT)
        self.assertTrue(resp["ran"], resp.get("message"))
        self.assertEqual(resp["fitParameters"], {"gain": 0.5})
        self.assertIs(resp["fitParametersStatus"]["stateMatchesFit"], False)

