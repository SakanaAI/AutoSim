"""The fit-EFFECT witness: did calling `fit()` change anything `rollout` can read?

`fitExecuted: true` means "the callable was invoked". A candidate's `fit` can provably fail to move
`rollout` (it accumulates a diagnostic and returns a string). That is contract-conformant (the
framework's fit contract says the hook is optional, and a candidate whose `rollout` already encodes
the generator's dynamics has nothing left to calibrate), but without a witness it is invisible:
telling the two apart takes a static dataflow read of every candidate's source or a second rollout.

Two things make the runtime witness sound, and both are pinned below:

  * the child stringifies `fit`'s return value into `findings` and DISCARDS it, so module-level
    mutable state is the only channel from `fit` to `rollout`;
  * a value the witness cannot digest yields `None` (unknown), never `False`. A false "inert" is the
    one error with a cost — it would license re-executing a candidate unfitted and reporting a
    differently-calibrated program under the run's label.

Mutation checks (each performed, then restored):
  - make `verdict` return `d0 != d1` regardless of completeness → the unknown tests fail;
  - drop the `__dict__` branch from `_feed`                     → the instance-attribute test fails;
  - hash arrays by `id` instead of by bytes                     → the ndarray test fails.
"""

import json
import os
import subprocess
import unittest
from pathlib import Path

import numpy as np
import pytest

from autosim_eval import fit_witness

PY_DIR = Path(__file__).resolve().parents[2]   # .../py


# --- the digest, by value ----------------------------------------------------------------------

def test_an_untouched_namespace_digests_identically():
    ns = {"_COEFF": np.zeros(4), "_CAL": {"a": 1.0}, "rollout": lambda: None}
    assert fit_witness.snapshot_python(ns) == fit_witness.snapshot_python(ns)


@pytest.mark.parametrize("mutate", [
    pytest.param(lambda ns: ns.__setitem__("_G", 2.0), id="rebound-global"),
    pytest.param(lambda ns: ns["_ARR"].__setitem__(0, 9.0), id="array-element"),
    pytest.param(lambda ns: ns["_CAL"].__setitem__("time_scale", 3.0), id="dict-entry"),
    pytest.param(lambda ns: ns["_CAL"].__setitem__("a", 99.0), id="dict-value"),
    pytest.param(lambda ns: setattr(ns["_OBJ"], "coeff", 7.0), id="instance-attribute"),
    pytest.param(lambda ns: setattr(ns["_CLS"], "coeff", 7.0), id="class-attribute"),
    pytest.param(lambda ns: setattr(ns["helper"], "cached", 5.0), id="function-attribute"),
])
def test_every_write_channel_a_fit_can_use_moves_the_digest(mutate):
    # These are the write forms real candidates use: a rebound global, an
    # in-place array write, a dict entry, a struct/instance field, a class attribute. Each one is a
    # path by which `fit` reaches `rollout`, so each one must move the hash.
    class _Holder:
        coeff = 1.0

    def helper():
        return None

    ns = {"_G": 1.0, "_ARR": np.zeros(4), "_CAL": {"a": 1.0}, "_OBJ": _Holder(),
          "_CLS": _Holder, "helper": helper}
    before = fit_witness.snapshot_python(ns)
    mutate(ns)
    after = fit_witness.snapshot_python(ns)

    assert before[1] and after[1], "the witness could not digest this namespace at all"
    assert fit_witness.verdict(before, after) is True


def test_an_array_that_is_written_back_UNCHANGED_reads_as_inert():
    # The honest negative, and the one the whole feature exists for: a hook that recomputes the same
    # constants is dataflow-load-bearing (a static classifier calls it live) and numerically inert.
    ns = {"_ARR": np.arange(8.0)}
    before = fit_witness.snapshot_python(ns)
    ns["_ARR"][:] = np.arange(8.0)
    assert fit_witness.verdict(before, fit_witness.snapshot_python(ns)) is False


# --- the asymmetry: unknown is never folded to "inert" ------------------------------------------

class _Opaque:
    """No `__dict__`, so its state cannot be digested by value."""
    __slots__ = ("x",)

    def __init__(self):
        self.x = 1


def test_a_binding_that_cannot_be_digested_makes_the_verdict_unknown():
    ns = {"_OPAQUE": _Opaque()}
    snap = fit_witness.snapshot_python(ns)
    assert snap[1] is False                                  # ...the snapshot says so...
    assert fit_witness.verdict(snap, snap) is None           # ...and the verdict refuses to answer


def test_an_incomplete_snapshot_never_reports_inert_even_when_the_digest_matches():
    # THE asymmetry, stated directly. Equal digests over an incomplete snapshot would read as
    # "provably inert" — the exact claim that would license an unfitted re-roll.
    incomplete = ("same-digest", False)
    assert fit_witness.verdict(incomplete, incomplete) is None
    assert fit_witness.verdict(("a", True), ("a", False)) is None
    assert fit_witness.verdict((None, True), (None, True)) is None
    assert fit_witness.verdict(("a", True), ("a", True)) is False     # both complete => an answer


def test_an_oversized_array_is_unknown_rather_than_sampled():
    # Sampling would be cheap and UNSOUND: one mutated coefficient in a large array would read as
    # inert. Over the cap the witness declines to answer instead.
    ns = {"_BIG": np.zeros(fit_witness.MAX_ARRAY_BYTES // 8 + 1024)}
    assert fit_witness.snapshot_python(ns)[1] is False


def test_the_witness_never_raises_out_of_snapshot(monkeypatch):
    class _Hostile:
        @property
        def __dict__(self):                     # noqa: D105 - deliberately hostile
            raise RuntimeError("boom")

    assert fit_witness.snapshot("python", {"_H": _Hostile()})[1] is False

    # A failing Julia reflection reads as unknown. Simulated: a real in-process juliacall import
    # embeds a Julia runtime that faults at interpreter exit and fails the whole test session (the
    # end-to-end Julia check below runs in a subprocess for that reason).
    def _fails():
        raise RuntimeError("juliacall unavailable")

    monkeypatch.setattr(fit_witness, "snapshot_julia", _fails)
    assert fit_witness.snapshot("julia", {}) == (None, False)


# --- end to end through the real eval child ------------------------------------------------------
#
# The unit tests above pin the digest; these pin the PLUMBING — that the verdict and the hook's
# return string reach the eval response, where the trace and metrics.json read them.

NOOP_FIT = '''
import numpy as np

_REPORT = None

def fit(train_samples):
    # Contract-conformant and completely inert: it computes a diagnostic and returns a String, which
    # the harness stringifies into findings and discards. Nothing rollout reads is touched.
    depths = sorted({int(np.asarray(s["data_out"]).shape[0]) for s in train_samples})
    return f"NOOP_FIT depths={depths}"

def rollout(initial_window, scalars, dt, n_steps):
    last = np.asarray(initial_window, dtype=np.float64)[-1]
    return np.stack([last for _ in range(int(n_steps))], axis=0)
'''

MUTATING_FIT = '''
import numpy as np

_GAIN = np.ones(1)

def fit(train_samples):
    _GAIN[0] = 0.5 + 0.001 * len(train_samples)
    return "MUTATING_FIT set _GAIN"

def rollout(initial_window, scalars, dt, n_steps):
    last = np.asarray(initial_window, dtype=np.float64)[-1] * _GAIN[0]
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


def _run_eval(run_code: str) -> dict:
    seed = _seed()
    ds = next(d for d in seed["datasets"] if d["id"] == "rotation")
    req = {
        "simulationId": "fit-effect", "datasetId": "rotation", "runCode": run_code,
        "accessCode": ds["accessCode"], "comparisonCode": seed["comparisonCode"],
        "fieldNames": ds.get("fieldNames", []), "splits": ["val", "train"],
        "fit": True, "feedback": True, "objective": "rmse", "seed": 0,
    }
    proc = subprocess.run([_python(), "-m", "autosim_eval", "run"], cwd=str(PY_DIR),
                          input=json.dumps(req), capture_output=True, text=True, timeout=1200)
    if proc.returncode != 0:  # pragma: no cover
        raise RuntimeError(f"autosim_eval run failed: {proc.stderr[-800:]}")
    return json.loads(proc.stdout)


# --- the Julia half ------------------------------------------------------------------------------
#
# A full Julia eval needs bubblewrap (the evaluator refuses Julia without it) and cannot
# run on a dev mac, but the witness itself only needs `Main` — so it is exercised directly, in a
# SUBPROCESS: juliacall embeds a Julia runtime in the process that imports it, and it is known to
# fault during interpreter teardown, which would take the whole pytest session with it.

_JULIA_PROBE = r"""
import os, sys
sys.path.insert(0, %(py_dir)r)
from autosim_eval import fit_witness
from juliacall import Main as jl

jl.seval("const _R = Ref(0.0)")
jl.seval("const _COEFF = [1.0, 2.0]")
jl.seval("rollout(w, s, dt, n) = w")

before = fit_witness.snapshot_julia()
after_noop = fit_witness.snapshot_julia()
jl.seval("_R[] = 0.5")
after_ref = fit_witness.snapshot_julia()
jl.seval("_COEFF[1] = 9.0")
after_arr = fit_witness.snapshot_julia()

print("RESULT", fit_witness.verdict(before, after_noop),
      fit_witness.verdict(before, after_ref),
      fit_witness.verdict(after_ref, after_arr), flush=True)
os._exit(0)   # juliacall faults during teardown; the answer is already printed
"""


def _julia_probe():
    py = _python() or os.environ.get("AUTOSIM_EVAL_PYTHON", "")
    if not py:
        pytest.skip("needs AUTOSIM_EVAL_PYTHON with juliacall")
    proc = subprocess.run([py, "-c", _JULIA_PROBE % {"py_dir": str(PY_DIR)}],
                          capture_output=True, text=True, timeout=900)
    line = next((l for l in proc.stdout.splitlines() if l.startswith("RESULT")), None)
    if line is None:
        pytest.skip(f"no usable Julia runtime here: {proc.stderr[-300:]}")
    return line.split()[1:]


def test_the_julia_witness_reads_Ref_and_array_writes_in_Main():
    # The three shapes a real Julia candidate uses, in the polarity that matters: an untouched Main
    # is INERT, a `Ref[]` write is MUTATION (the shape of a load-bearing fit that
    # Ref-sets its gains in `fit` and reads them in `rollout`), and an in-place array element write is MUTATION.
    noop, ref_write, array_write = _julia_probe()
    assert noop == "False"
    assert ref_write == "True"
    assert array_write == "True"


@unittest.skipUnless(_python(), "needs AUTOSIM_EVAL_PYTHON")
class FitEffectWitnessEndToEnd(unittest.TestCase):
    def test_an_inert_fit_reads_as_inert_with_its_report_captured(self):
        resp = _run_eval(NOOP_FIT)
        self.assertTrue(resp["ran"], resp.get("message"))
        self.assertTrue(resp["fitExecuted"], "the hook did not run; this proves nothing")
        # The whole point: EXECUTED and INERT, distinguishable at last.
        self.assertIs(resp["fitMutatedState"], False)
        # ...and the candidate's own account of what it fitted is on the eval record, not only in
        # the KB's discovery channel where no trace reader could see it.
        self.assertIn("NOOP_FIT", resp["fitReturn"])
        self.assertEqual(resp["fitStateDigestBefore"], resp["fitStateDigestAfter"])

    def test_a_load_bearing_fit_reads_as_mutating(self):
        resp = _run_eval(MUTATING_FIT)
        self.assertTrue(resp["ran"], resp.get("message"))
        self.assertTrue(resp["fitExecuted"])
        self.assertIs(resp["fitMutatedState"], True)
        self.assertIn("MUTATING_FIT", resp["fitReturn"])
        self.assertNotEqual(resp["fitStateDigestBefore"], resp["fitStateDigestAfter"])

