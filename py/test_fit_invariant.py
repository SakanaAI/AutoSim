"""Structural guard for the fit-then-rollout invariant (repo-level lint test).

INVARIANT: any code path that EXECS an agent simulation and drives its ``rollout()`` MUST first call
its optional ``fit(train)`` — otherwise a data-calibrated sim silently runs its UNFITTED fallback and
produces plausible-but-wrong output. This bit us FOUR times (the eval-adjacent drivers each grew their
own rollout path): the original throwaway driver, `autosim_render/animate.py`, `autosim_render/error_panel.py`,
and `autosim_render/frames.py`.

This test makes the invariant STRUCTURAL: it discovers every driver by the tell-tale signal of pulling
``rollout`` out of an exec'd namespace (``.get("rollout")`` / ``["rollout"]``) and asserts the SAME
file also references fit (a `fit(` / `_maybe_fit` / `.get("fit")` call, or the eval child's
`train_fit` npz). A new driver that rolls out without fitting fails HERE, before it ships.
"""
import os
import re

HERE = os.path.dirname(__file__)

# A driver PULLS rollout from an exec'd sim namespace (vs a sim/template that `def rollout`s).
_DRIVES_ROLLOUT = re.compile(r"""(?:get\(\s*["']rollout["']\s*\)|\[\s*["']rollout["']\s*\])""")
# Evidence the same file feeds fit(train) before rolling out.
_FEEDS_FIT = re.compile(r"""_maybe_fit|train_fit|get\(\s*["']fit["']\s*\)|\[\s*["']fit["']\s*\]|\bfit\s*\(""")

# Documented exceptions: files that drive rollout() without fit(train), with the reason. None now.
_ALLOWLIST: set[str] = set()


def _py_sources():
    for root, _dirs, files in os.walk(HERE):
        if "__pycache__" in root:
            continue
        for f in files:
            if f.endswith(".py") and not f.startswith("test_") and f != "conftest.py":
                yield os.path.join(root, f)


def test_every_rollout_driver_feeds_fit():
    drivers, offenders = [], []
    for path in _py_sources():
        rel = os.path.relpath(path, HERE)
        if rel in _ALLOWLIST:
            continue
        with open(path, encoding="utf-8") as fh:
            src = fh.read()
        if not _DRIVES_ROLLOUT.search(src):
            continue
        drivers.append(rel)
        if not _FEEDS_FIT.search(src):
            offenders.append(rel)
    # The guard must actually be finding the known drivers — else the detection regex silently rotted.
    assert len(drivers) >= 4, f"fit-invariant guard found only {drivers} drivers — detection regex may be stale"
    assert not offenders, (
        "fit-then-rollout INVARIANT violated: these files drive rollout() but never feed fit(train) "
        f"(a fit-dependent sim would render/score its UNFITTED fallback): {offenders}. "
        "Call the sim's fit(train) before rollout (see autosim_render/animate.py::_maybe_fit or the eval "
        "child), or allowlist with justification in test_fit_invariant.py."
    )
