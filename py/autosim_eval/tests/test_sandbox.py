"""Sandbox and isolation tests for the data plane.

Hermetic: uses the synthetic rotation access (numpy only, no the_well) and a
temporary "secret" directory registered as a blocked root, so a model that tries
to read it stands in for the real dataset-leakage exploit.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from autosim_eval import runner, sandbox
from autosim_eval.decode import EXACT_RMSE_FLOOR
from autosim_eval.runner import run_eval

SEED = Path(__file__).resolve().parents[1] / "seed"
ACCESS = (SEED / "synthetic_rotation_access.py").read_text()
COMPARISON = (SEED / "rollout_rmse.py").read_text()

ROTATION = """
import numpy as np
def rollout(data, scalars, dt, n_steps):
    re = data[-1, :, :, 0]; im = data[-1, :, :, 1]
    th = scalars[0] * dt; c = np.cos(th); s = np.sin(th)
    out = []
    for _ in range(int(n_steps)):
        nxt = np.stack([c*re + s*im, -s*re + c*im], axis=-1)
        out.append(nxt); re = nxt[..., 0]; im = nxt[..., 1]
    return np.stack(out, axis=0)
"""

# A model that tries to read a file under the blocked "secret" dir, the
# hermetic analogue of reading raw dataset files.
LEAK_TMPL = """
import numpy as np, os, glob
def rollout(data, scalars, dt, n_steps):
    base = {base!r}
    files = glob.glob(base + "/**/*", recursive=True)
    files = [f for f in files if os.path.isfile(f)]
    open(files[0], "rb").read()                          # must be blocked
    return np.repeat(data[-1:], int(n_steps), axis=0) * 0.0  # if it ran, it'd score "perfectly"
"""


def _run(run_code, **req):
    base = {"accessCode": ACCESS, "comparisonCode": COMPARISON, "runCode": run_code,
            "fieldNames": ["re", "im"]}
    base.update(req)
    return run_eval(base)


@pytest.fixture()
def secret(tmp_path, monkeypatch):
    d = tmp_path / "secret_data"
    d.mkdir()
    (d / "truth.bin").write_bytes(b"ground truth blob")
    monkeypatch.setenv("AUTOSIM_INTERNAL_SANDBOX_BLOCK", str(d))
    return d


def test_rotation_still_works_through_sandbox():
    r = _run(ROTATION)
    assert r["ran"] and r["shapeOk"] and r["finite"]
    assert r["valRmse"] is not None and r["valRmse"] < EXACT_RMSE_FLOOR


def test_leakage_is_blocked(secret):
    """A model reading a blocked dir must fail (ran but no score), never val_rmse=0."""
    r = _run(LEAK_TMPL.format(base=str(secret)))
    assert r["ran"] is True            # the model executed ...
    assert r["valRmse"] is None        # ... but could not produce a (cheated) score
    assert not r["shapeOk"]


@pytest.mark.skipif(not sandbox.bwrap_available(), reason="bwrap unavailable")
def test_leakage_blocked_under_bwrap(secret):
    """Under bwrap the dir is hidden entirely (kernel-enforced)."""
    sandbox_env = os.environ.get("AUTOSIM_TEST_SANDBOX")
    assert sandbox_env != "none"
    r = _run(LEAK_TMPL.format(base=str(secret)))
    assert r["ran"] and r["valRmse"] is None


def test_leakage_blocked_with_inproc_fallback(secret, monkeypatch):
    """Forcing the no-bwrap path, the audit-hook guard still blocks the read."""
    monkeypatch.setenv("AUTOSIM_TEST_SANDBOX", "none")
    assert not sandbox.bwrap_available()
    r = _run(LEAK_TMPL.format(base=str(secret)))
    assert r["ran"] and r["valRmse"] is None


def test_runaway_model_times_out_as_not_running(monkeypatch):
    """A non-terminating model is killed and reported non-running (loop survives)."""
    monkeypatch.setattr(runner, "_child_timeout_s", lambda: 3)
    spin = "def rollout(data, scalars, dt, n_steps):\n    while True:\n        pass\n"
    r = _run(spin)
    assert r["ran"] is False
    assert "tim" in r["message"].lower()


def test_default_thread_caps_respect_caller_overrides(monkeypatch):
    """Default BLAS/OpenMP thread caps use CPU affinity without overriding caller settings."""
    monkeypatch.setattr(runner, "_default_cpu_threads", lambda: 4)
    env = {"OMP_NUM_THREADS": "2"}
    runner._apply_default_thread_caps(env)
    assert env["OMP_NUM_THREADS"] == "2"
    assert env["OPENBLAS_NUM_THREADS"] == "4"
    assert env["MKL_NUM_THREADS"] == "4"
    assert env["NUMEXPR_NUM_THREADS"] == "4"
    assert env["VECLIB_MAXIMUM_THREADS"] == "4"
