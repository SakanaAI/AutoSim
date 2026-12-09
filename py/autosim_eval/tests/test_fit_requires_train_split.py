"""`fit()` runs ONLY when the `train` split is requested — the runner-side seam.

`test_selection_split.py` pins the SCORER's half; this pins the RUNNER's half, which is where a
silent no-op would live:

    runner.py            builds `by_split` from the REQUESTED splits, and writes
                         `train_fit.npz` only when `train` is among them.
    simulation_runner.py calls `fit()` only if that file exists.

So `{"splits": ["test"], "fit": true}` skips `fit()` entirely and the candidate is scored in its
UNFITTED fallback state. A held-out pass that sends exactly that grades a program whose
calibration never ran.

The skip stays a skip (the unfitted rollout is an honest measurement of a different program, so
discarding it would destroy evidence rather than label it), but it is LOUD: `fitContractViolation` on the response plus the `fitRequested` / `fitDefined` /
`fitStaged` / `fitExecuted` lifecycle. The tests below pin BOTH halves.

These are CHARACTERIZATION tests: they pin today's contract so that
  * a future change that silently auto-includes `train` breaks loudly, and
  * `fit: true` can never again be mistaken for evidence that fitting happened.

The candidate reports the supervision depth it was handed through `findings` — the only
audit trail a fitted quantity has. An empty `findings` therefore means `fit()` was never
called, distinguishably from "fit() ran and returned nothing".

Hermetic: `rotation` is the data-free dataset, so this needs no downloaded data.
It emits only `train` and `val`, so `val` stands in for the scored split here; the seam under
test is "is `train` among the requested splits", not which split is scored.
Skips when `AUTOSIM_EVAL_PYTHON` is unset.
"""

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

PY_DIR = Path(__file__).resolve().parents[2]   # .../py

# `fit()` announces the depth it received; `rollout` is pure persistence. We are testing the
# harness, not a simulation.
RUN_CODE = '''
import numpy as np

def fit(train_samples):
    depths = sorted({int(np.asarray(s["data_out"]).shape[0]) for s in train_samples})
    return f"FIT_RAN depths={depths}"

def rollout(initial_window, scalars, dt, n_steps):
    last = np.asarray(initial_window, dtype=np.float64)[-1]
    return np.stack([last for _ in range(int(n_steps))], axis=0)
'''


def _python() -> str:
    return os.environ.get("AUTOSIM_EVAL_PYTHON", "")


def _seed() -> dict:
    proc = subprocess.run([_python(), "seed_kb.py"], cwd=str(PY_DIR),
                          capture_output=True, text=True, timeout=600)
    if proc.returncode != 0:  # pragma: no cover - environment problem, not a contract failure
        raise RuntimeError(f"seed_kb.py failed: {proc.stderr[-500:]}")
    return json.loads(proc.stdout)


def _run_eval(req: dict) -> dict:
    """Fresh SUBPROCESS per call.

    Deliberate: `run_eval` exports `AUTOSIM_INTERNAL_RP_HORIZON` and never restores it, so repeated
    IN-PROCESS calls leak the previous request's horizon into the next one. A subprocess per
    eval is immune, and any harness issuing the same request twice (e.g. a determinism check)
    must do the same or use the `_clean_env` autouse fixture.
    """
    proc = subprocess.run([_python(), "-m", "autosim_eval", "run"], cwd=str(PY_DIR),
                          input=json.dumps(req), capture_output=True, text=True, timeout=1200)
    if proc.returncode != 0:  # pragma: no cover
        raise RuntimeError(f"autosim_eval run failed: {proc.stderr[-800:]}")
    return json.loads(proc.stdout)


def _request(splits: list[str], **kw) -> dict:
    seed = _seed()
    ds = next(d for d in seed["datasets"] if d["id"] == "rotation")
    return {
        "simulationId": "fit-seam", "datasetId": "rotation", "runCode": RUN_CODE,
        "accessCode": ds["accessCode"], "comparisonCode": seed["comparisonCode"],
        "fieldNames": ds.get("fieldNames", []), "splits": splits,
        "fit": True, "feedback": True, "objective": "rmse", "seed": 0, **kw,
    }


@unittest.skipUnless(_python(), "needs AUTOSIM_EVAL_PYTHON")
class FitRequiresTrainSplitTest(unittest.TestCase):
    def test_fit_does_not_run_without_the_train_split(self):
        """`fit: true` + no `train` => fit() NEVER RUNS."""
        resp = _run_eval(_request(["val"]))
        self.assertTrue(resp["ran"], resp.get("message"))
        # The eval succeeds and returns plausible numbers -- that is precisely the hazard.
        self.assertIsNotNone(resp["valRmse"])
        self.assertEqual(resp.get("findings", ""), "",
                         "fit() ran without the train split; the fit/split contract has changed")

    def test_the_skip_is_a_loud_contract_violation_not_a_silent_noop(self):
        """A callable fit() with no staged train split must SAY the candidate ran unfitted.

        This is the seam that hid the Julia detector bug. The numbers below are honest about the
        candidate's UNFITTED FALLBACK -- a different program from the one its author wrote -- and
        before this the record could not tell you that. Same doctrine as `_horizon_mismatch` and
        `test_fit_invariant.py`: never substitute a plausible wrong number in silence.
        """
        resp = _run_eval(_request(["val"]))
        self.assertTrue(resp["ran"], resp.get("message"))
        self.assertTrue(resp["fitRequested"])
        self.assertTrue(resp["fitDefined"], "the child loaded a callable fit()")
        self.assertFalse(resp["fitStaged"], "no train split was requested, so nothing was staged")
        self.assertFalse(resp["fitExecuted"])
        violation = resp.get("fitContractViolation") or ""
        self.assertIn("train_fit.npz", violation)
        self.assertIn("UNFITTED FALLBACK", violation)

    def test_a_fit_that_ran_reports_a_clean_lifecycle_and_no_violation(self):
        """The mirror: fit executed => all four true, and NO violation on the record."""
        resp = _run_eval(_request(["val", "train"]))
        self.assertTrue(resp["ran"], resp.get("message"))
        self.assertTrue(resp["fitRequested"])
        self.assertTrue(resp["fitDefined"])
        self.assertTrue(resp["fitStaged"])
        self.assertTrue(resp["fitExecuted"])
        self.assertIsNone(resp.get("fitContractViolation"))

    def test_a_hook_written_under_fit_off_is_recorded_not_discarded(self):
        """The INVERSE defect: `fit: false` + a candidate that defines `fit` anyway.

        The hook can never run there, and it is direct evidence the NO_FIT prompt text did not land.
        `fitRequested=False` + `fitDefined=True` is the signature the run summary counts.
        """
        resp = _run_eval(_request(["val", "train"], fit=False))
        self.assertTrue(resp["ran"], resp.get("message"))
        self.assertFalse(resp["fitRequested"])
        self.assertTrue(resp["fitDefined"])
        self.assertFalse(resp["fitStaged"])
        self.assertFalse(resp["fitExecuted"])

    def test_fit_runs_when_the_train_split_is_requested(self):
        resp = _run_eval(_request(["val", "train"]))
        self.assertTrue(resp["ran"], resp.get("message"))
        self.assertIn("FIT_RAN", resp.get("findings", ""),
                      "fit() did not run even though `train` was requested")

    def test_fit_horizon_is_inert_without_the_train_split(self):
        """`fitHorizon` is applied inside `if "train" in by_split` -- so it, too, is silent."""
        resp = _run_eval(_request(["val"], fitHorizon=1))
        self.assertTrue(resp["ran"], resp.get("message"))
        self.assertEqual(resp.get("findings", ""), "",
                         "fitHorizon appeared to act without a train split")

    def test_fit_false_does_not_run_fit_even_with_train(self):
        """The explicit switch still works: `fit: false` suppresses the hook."""
        resp = _run_eval(_request(["val", "train"], fit=False))
        self.assertTrue(resp["ran"], resp.get("message"))
        self.assertEqual(resp.get("findings", ""), "")

