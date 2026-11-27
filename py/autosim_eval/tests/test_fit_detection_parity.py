"""All three `fit` detector sites must agree, across both languages and both stacks.

`fit` detection is implemented THREE times, in TWO languages:

  1. src/loop/discovery.ts        definesFit()          - is the `train` split REQUESTED?
  2. src/analysis/extract.ts      extractFit()          - is a calibration HARVESTED?
  3. py/autosim_eval/fit_detect.py   defines_fit()         - does restage.py fit the deep re-eval?

A Python-only `\\bdef\\s+fit\\s*\\(` answers "no" for every Julia candidate. Independent regexes
drift, and each drift is silent: detect-but-not-harvest loses calibrations, harvest-but-not-detect
records a hook that never ran, and a restage that disagrees with the loop grades a different program
than the one admitted.

So both stacks assert against ONE corpus, `fixtures/fit-detection-cases.json`. The TS side reads the
same file (`src/loop/discovery.test.ts`). A regression on either side fails on both.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from autosim_eval.fit_detect import defines_fit

CASES_PATH = Path(__file__).resolve().parents[3] / "fixtures" / "fit-detection-cases.json"
CASES = json.loads(CASES_PATH.read_text())["cases"]


def test_the_shared_corpus_is_actually_present_and_covers_both_languages():
    """A corpus that silently shrank to python would make every assertion below vacuous — which is
    exactly the state this whole class of defect lived in."""
    assert len(CASES) >= 8, f"corpus too small to be meaningful: {len(CASES)}"
    langs = {c["language"] for c in CASES}
    assert {"python", "julia"} <= langs, f"corpus must cover both languages, got {langs}"
    assert any(c["definesFit"] for c in CASES) and any(not c["definesFit"] for c in CASES)
    # Julia must carry BOTH verdicts, or a julia-blind detector could still pass.
    jl = [c for c in CASES if c["language"] == "julia"]
    assert any(c["definesFit"] for c in jl), "no positive julia case — the original blind spot"
    assert any(not c["definesFit"] for c in jl), "no negative julia case — false positives unpinned"


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_defines_fit_matches_the_shared_corpus(case):
    assert defines_fit(case["code"]) is case["definesFit"], (
        f"{case['name']}: python data-plane detector disagrees with the shared corpus "
        f"(and therefore with the TS loop)"
    )


def test_a_commented_out_definition_counts():
    """The detector counts a commented-out definition (cheap: one extra train rollout), as the TS
    loop's `definesFit` does."""
    for commented in ("# def fit(train): pass\n", "# function fit(train)\n"):
        assert defines_fit(commented) is True
