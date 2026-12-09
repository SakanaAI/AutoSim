"""The Julia eval refuse-gate.

The load-bearing safety property: a Julia rollout runs via juliacall IN the CPython process, so the
off-bubblewrap audit-hook guard (CPython-only) cannot see it. A Julia eval must therefore REFUSE off
bwrap, never run unguarded (an unguarded child could read the hidden targets). These tests EXERCISE
the refusal in both bwrap states (team-lead's requirement: a guard that never fires is a state that
never occurs) by monkeypatching `sandbox.bwrap_available`, so they are deterministic on any host.
"""

import pytest

from autosim_eval import runner
from autosim_eval import sandbox


def test_guard_refuses_off_bwrap(monkeypatch):
    """No bwrap → refuse, and the message names bwrap (the reason a reader must see)."""
    monkeypatch.setattr(sandbox, "bwrap_available", lambda: False)
    msg = runner._julia_eval_guard()
    assert msg is not None
    assert "bubblewrap" in msg.lower() and "refused" in msg.lower()


def test_guard_allows_julia_under_bwrap(monkeypatch):
    """WITH bwrap, the guard PROCEEDS (juliacall child wired) — the process-level isolation makes
    the in-process Julia runtime safe, unlike the CPython-only audit hook off bwrap."""
    monkeypatch.setattr(sandbox, "bwrap_available", lambda: True)
    assert runner._julia_eval_guard() is None


def test_run_eval_refuses_julia_before_any_access(monkeypatch):
    """End-to-end: a language=julia request is refused at the TOP of run_eval — before any dataset
    access — so a minimal request (no valid accessCode) still refuses cleanly with ran=False."""
    monkeypatch.setattr(sandbox, "bwrap_available", lambda: False)
    resp = runner.run_eval({"simulationId": "s1", "datasetId": "d", "language": "julia",
                            "runCode": "function rollout() end", "accessCode": "", "comparisonCode": ""})
    assert resp["ran"] is False
    assert "REFUSED" in resp["message"]
    # The refusal names the flag that selects Python, the run default.
    assert "--simulation-lang python" in resp["message"]


def test_run_eval_refuses_unknown_language(monkeypatch):
    """An unknown language is refused too — never silently run as python."""
    resp = runner.run_eval({"simulationId": "s1", "datasetId": "d", "language": "fortran",
                            "runCode": "x", "accessCode": "", "comparisonCode": ""})
    assert resp["ran"] is False and "unsupported" in resp["message"].lower()


def test_bwrap_argv_threads_sim_lang():
    """#24: the bwrap child gets a CONTROLLED env, so the simulation language must ride `--setenv`
    (the parent's os.environ does not propagate) — else a julia row's child would default to python
    and mis-run. Verifies the plumbing without needing juliacall/bwrap."""
    argv = sandbox.build_bwrap_argv(
        "py", "/pd", "/s", "/tmp", ["-m", "autosim_eval", "simulation-run", "/tmp"], [], "julia")
    assert "AUTOSIM_INTERNAL_SIM_LANG" in argv
    i = argv.index("AUTOSIM_INTERNAL_SIM_LANG")
    assert argv[i - 1] == "--setenv" and argv[i + 1] == "julia"
    # default stays python (byte-identical for every python eval)
    dflt = sandbox.build_bwrap_argv("py", "/pd", "/s", "/tmp", ["x"], [])
    j = dflt.index("AUTOSIM_INTERNAL_SIM_LANG")
    assert dflt[j + 1] == "python"


def test_run_eval_python_is_not_gated(monkeypatch):
    """Negative control: the default python path does NOT hit the language gate (it fails later on the
    empty access code, NOT with a language-refusal message)."""
    resp = runner.run_eval({"simulationId": "s1", "datasetId": "d", "language": "python",
                            "runCode": "x", "accessCode": "", "comparisonCode": ""})
    assert "REFUSED" not in resp["message"] and "unsupported" not in resp["message"].lower()
