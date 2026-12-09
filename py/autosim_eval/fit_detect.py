"""Does a candidate define a `fit()` hook? The Python data plane's single answer.

MIRRORS `definesFit` in `src/loop/discovery.ts` EXACTLY, and is tested against the same shared corpus
(`fixtures/fit-detection-cases.json`) so the two cannot drift.

Why this module exists rather than a regex per call site. The detection is needed in three places:
the TS loop (which decides whether the `train` split is REQUESTED), the TS calibration harvester,
and `restage.py` (deep re-eval). A Python-only ``\\bdef\\s+fit\\s*\\(`` answers "no" for a Julia
candidate, which writes ``function fit(train)``: the loop would not stage `train_fit.npz`, the
candidate would be scored on an unfitted fallback, and `restage.py` would re-run a Julia sim
UNFITTED. One definition, one corpus, both suites.

TWO FORMS ARE MATCHED, and only two. The long form covers Python's ``def fit(`` and Julia's
``function fit(`` in a single pattern. Julia's SHORT form (``fit(train) = ...``) needs its own,
because a bare ``fit\\s*\\(`` would also match every CALL to a function named ``fit`` — so it is
anchored to the start of a line and required to be an ASSIGNMENT, which no call site is. That
rejects ``bestfit(x) = x`` (word boundary) and ``p = fit(w)`` (line anchor).

FALSE POSITIVES ARE CHEAP AND DELIBERATE, in the same direction as the TS original: a stray
``def fit(`` inside a comment costs one extra train rollout, never a wrong score. Under-detection is
the expensive direction — it silently grades a different program — so the patterns err toward yes.
"""

from __future__ import annotations

import re

#: Python ``def fit(`` and Julia ``function fit(``. Matched anywhere, like the TS original.
_LONG_FORM = re.compile(r"\b(?:def|function)\s+fit\s*\(")

#: Julia short form ``fit(train) = …`` / ``fit(train)::T = …``. Line-anchored and assignment-required
#: so a call can never match; ``(?!=)`` keeps ``fit(a) == b`` out.
_JULIA_SHORT_FORM = re.compile(r"^[ \t]*fit\s*\([^)\n]*\)\s*(?:::[^\n=]*)?=(?!=)", re.M)


def defines_fit(run_code: str) -> bool:
    """True when `run_code` defines a `fit` hook in either supported language."""
    if not run_code:
        return False
    return bool(_LONG_FORM.search(run_code) or _JULIA_SHORT_FORM.search(run_code))
