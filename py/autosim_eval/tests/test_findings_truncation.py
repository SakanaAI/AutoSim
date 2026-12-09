"""#30 — `fit()`'s findings must not be silently, content-dependently truncated.

**The bug.** `simulation_runner` hard-clipped the `fit(train)` return to **600 chars** before it reached
the KB (`calibrations.findings`). Every ref-arm rubric's mandatory FIT-VERIFY step reads that string —
"the file's defaults lie, score the FITTED behaviour" — so the clip made its evidence depend on where the
agent happened to put the number:

  * a candidate leading with `selected MODE=fv, gamma=1.6667` kept its gamma (68527/s028);
  * one leading with prose lost it (68519/s013) — genuinely unrecoverable from the bundle.

And the string carried no sign of it, so **a dropped value reads exactly like an absent one**: "no gamma
reported" and "gamma reported and discarded" were the same observation. Measured at the time: 20/28
calibrations in 68527 and 8/16 in 68519 sat exactly at the cap.

Reading `agent_logs/*.rollout.jsonl` is NOT a fallback: those embed the KB's calibration DESCRIPTION
strings, so a value there may belong to a sibling calibration echoed into the prompt (68519: `gamma=1.4285`
appears 222× identically across all 15 sims). Attributing it to a sim is prose contamination.

Hermetic: `_clip_findings` directly, plus one end-to-end `run_eval` on the synthetic rotation access.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

PY = Path(__file__).resolve().parents[2]  # py/
sys.path.insert(0, str(PY))

from autosim_eval import simulation_runner as sr  # noqa: E402
from autosim_eval.runner import run_eval  # noqa: E402

ACCESS = (PY / "autosim_eval" / "seed" / "synthetic_rotation_access.py").read_text()
COMPARE = (PY / "autosim_eval" / "seed" / "rollout_rmse.py").read_text()

#: The 68519/s013 shape: prose first, the fitted constants at the very TAIL.
TAIL_CAND = '''
def fit(train):
    prose = "added a low-frequency trend anchor component; " * 40
    return prose + " FITTED: gamma=1.6667 beta=0.8111 L=300"
def rollout(w, s, dt, n):
    import numpy as np
    return np.repeat(np.asarray(w)[-1:], n, axis=0)
'''


@pytest.fixture(autouse=True)
def _clean_env():
    """`run_eval` sets AUTOSIM_INTERNAL_RP_HORIZON and never restores it."""
    saved = {k: os.environ.get(k) for k in ("AUTOSIM_INTERNAL_RP_HORIZON", "AUTOSIM_AGENT_SANDBOX")}
    os.environ["AUTOSIM_AGENT_SANDBOX"] = "none"
    try:
        yield
    finally:
        for k, v in saved.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)


# ── the regression the 600-char clip caused ──────────────────────────────────────────────────────

def test_a_fitted_constant_at_the_tail_survives_a_long_prose_findings():
    """The exact 68519/s013 failure: ~1.8k chars of prose, gamma at the end. 600 chars ate it."""
    r = run_eval({"accessCode": ACCESS, "comparisonCode": COMPARE, "runCode": TAIL_CAND,
                  "splits": ["val", "train"], "fit": True, "seed": 0})
    f = r["findings"]
    assert len(f) > 600, "the old cap would have clipped this to exactly 600"
    assert "gamma=1.6667" in f and "beta=0.8111" in f, "the fitted constants must be auditable"
    assert r["findingsTruncated"] is False


def test_a_short_findings_is_byte_identical_passthrough():
    assert sr._clip_findings("k=3") == ("k=3", False)


# ── the runaway-catcher, when it does fire ───────────────────────────────────────────────────────

def test_over_cap_elides_the_MIDDLE_and_keeps_head_and_tail(monkeypatch):
    """Fitted constants cluster at the head AND the tail. A head-only clip loses half of them."""
    monkeypatch.setattr(sr, "FINDINGS_MAX", 400)
    raw = "HEAD gamma=1.6667 " + ("filler " * 500) + " TAIL beta=0.8111"
    out, truncated = sr._clip_findings(raw)
    assert truncated is True
    assert "gamma=1.6667" in out, "head constant kept"
    assert "beta=0.8111" in out, "tail constant kept"
    assert len(out) <= 400


def test_the_elision_announces_itself_inside_the_string(monkeypatch):
    """A consumer reading ONLY `calibrations.findings` must still see that content was dropped."""
    monkeypatch.setattr(sr, "FINDINGS_MAX", 400)
    out, truncated = sr._clip_findings("x" * 5000)
    assert truncated is True
    assert "FINDINGS TRUNCATED" in out
    assert "5000 chars" in out, "the ORIGINAL length is stated, so the loss is quantified"


def test_no_fit_means_empty_findings_and_not_truncated():
    """'fit() reported nothing' — the case that must stay distinguishable from a dropped value."""
    cand = "def rollout(w, s, dt, n):\n    import numpy as np\n    return np.repeat(np.asarray(w)[-1:], n, axis=0)\n"
    r = run_eval({"accessCode": ACCESS, "comparisonCode": COMPARE, "runCode": cand,
                  "splits": ["val"], "fit": False, "seed": 0})
    assert r["findings"] == ""
    assert r["findingsTruncated"] is False
