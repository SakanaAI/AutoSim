"""the_well access must not silently truncate at 100 output frames.

**The bug.** `the_well.data.WellDataset` takes `max_rollout_steps` with a LIBRARY DEFAULT of 100, and
applies it as `output_steps = min(self.n_steps_output, self.max_rollout_steps)` — a silent `min`, never
a raise. A `WELL_ACCESS_TEMPLATE` that does not pass it caps every the_well access at 100 output frames.

Only a dataset whose ceiling exceeds 100 can witness it: a dataset with `max_horizon=194` that asks for
128 silently receives 100 (measured on a baked accessCode: 16→16, 95→95, 100→100, 101→100, 128→100,
194→100, while the HDF5 holds 200 frames).

`runner._horizon_mismatch` refuses to score a roll shorter than requested, so evals fail LOUDLY rather
than report a truncated score. Renders have no such guard: a truncated render would be captioned as the
*simulation's* rollout length.

These tests are a drift guard on the template plus a check that the kwarg remains valid. A behavioural
test is impossible on this machine: witnessing the cap needs a dataset with a ceiling above 100, and the
only the_well data available locally may have T=101 (ceiling 95). **Stated, not silently skipped.**
"""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

import pytest

PY = Path(__file__).resolve().parent
sys.path.insert(0, str(PY))

import seed_kb  # noqa: E402


def _code_only(src: str) -> str:
    """The template's CODE, with comments stripped.

    A comment explaining the bug contains the string `max_rollout_steps`, so a substring check over a
    file that documents the fix cannot distinguish the fix from its description. Strip the prose and
    assert on the code.
    """
    return "\n".join(ln.split("#", 1)[0] for ln in src.splitlines())


def test_the_well_access_template_passes_max_rollout_steps():
    """The fix. Without this kwarg the library silently caps every access at 100 output frames."""
    code = _code_only(seed_kb.WELL_ACCESS_TEMPLATE)
    assert "max_rollout_steps" in code, (
        "WELL_ACCESS_TEMPLATE must pass max_rollout_steps IN CODE (not merely mention it in a comment); "
        "its library default is 100 and it truncates silently: "
        "output_steps = min(n_steps_output, max_rollout_steps)"
    )


def test_max_rollout_steps_is_tied_to_the_requested_output_length():
    """It must track `n_out`, not a constant. A constant is how the first cap got there.

    Tying it to `n_out` makes `min(n_steps_output, max_rollout_steps)` an identity, so the access
    delivers exactly what was asked for — or the library raises, rather than quietly returning less.
    """
    code = _code_only(seed_kb.WELL_ACCESS_TEMPLATE)
    assert "max_rollout_steps=n_out" in code, (
        "max_rollout_steps must equal n_out; any literal re-introduces a silent ceiling"
    )
    # …and it must sit inside the WellDataset construction, not somewhere inert.
    ctor = code.split("WellDataset(", 1)[1].split(")", 1)[0]
    assert "max_rollout_steps=n_out" in ctor, "the kwarg must be passed to WellDataset, not merely present"


def test_the_well_still_accepts_the_kwarg_we_rely_on():
    """If the library drops or renames `max_rollout_steps`, our generated access dies with a TypeError
    at eval time, inside a subprocess. Fail here instead."""
    the_well = pytest.importorskip("the_well.data", reason="the_well not installed in this interpreter")
    params = inspect.signature(the_well.WellDataset.__init__).parameters
    assert "max_rollout_steps" in params, "WellDataset no longer accepts max_rollout_steps — access will TypeError"


def test_the_library_default_is_the_trap_we_are_defending_against():
    """Documents the assumption. If upstream changes the default, this test tells us the blast radius
    changed — our fix stays correct either way, because we pass the value explicitly."""
    the_well = pytest.importorskip("the_well.data", reason="the_well not installed in this interpreter")
    default = inspect.signature(the_well.WellDataset.__init__).parameters["max_rollout_steps"].default
    assert default == 100, (
        f"the_well's max_rollout_steps default is now {default!r}, not 100. The truncation "
        "depth of an access that does not pass the kwarg is 100; update the notes if this changes."
    )


# --- the mechanism, measured --------------------------------------------
# The docstring above says the truncation is a silent `min`. That is checkable on this machine even
# though the >100 case is not: `max_rollout_steps` truncates ANY `n_steps_output` above it, without
# raising. Locally the data may hold only T=101 (so n_out <= 97), which cannot exceed 100 — but it can
# demonstrate the mechanism at a smaller cap. A claim that can be measured should not be left as prose.

_WELL_BASE = None


def _trl2d():
    """A the_well dataset on the test machine, under the root named by AUTOSIM_TEST_WELL_ROOT (only
    this test reads it). Skips (loudly) when absent."""
    import os
    the_well = pytest.importorskip("the_well.data", reason="the_well not installed")
    base = os.environ.get("AUTOSIM_TEST_WELL_ROOT")
    if not base:
        pytest.skip("AUTOSIM_TEST_WELL_ROOT unset: no the_well data root")
    path = Path(base) / "layer_ds" / "data" / "valid"
    if not path.is_dir() or not any(path.glob("*.hdf5")):
        pytest.skip(f"no layer_ds valid HDF5 under {path}")
    return the_well.WellDataset, base


def _delivered(n_out: int, **kw) -> int:
    WellDataset, base = _trl2d()
    ds = WellDataset(well_base_path=base, well_dataset_name="layer_ds",
                     well_split_name="valid", n_steps_input=4, n_steps_output=n_out, **kw)
    return int(ds[0]["output_fields"].shape[0])


def test_max_rollout_steps_truncates_silently_rather_than_raising():
    """THE MECHANISM. `min(n_steps_output, max_rollout_steps)` — a short cap returns fewer frames and
    does NOT raise. That silence is the whole bug: with the default 100, every request above 100 came
    back short and looked like a successful access."""
    assert _delivered(50, max_rollout_steps=10) == 10, "expected a SILENT truncation to the cap"


def test_passing_the_cap_equal_to_n_out_is_an_identity():
    """The fix's invariant: cap == request ⇒ `min` is the identity ⇒ the access delivers what it asked
    for, or the library raises (too few frames). Never silently less."""
    assert _delivered(50, max_rollout_steps=50) == 50
    assert _delivered(50) == 50, "50 < the library default 100, so the uncapped path is unaffected here"


def test_a_request_beyond_the_trajectory_raises_rather_than_truncating():
    """Guards the other half: when the FILE is too short the library asserts. So after the fix, a
    too-deep request fails loudly instead of returning a short roll. (The dataset holds 101 frames.)"""
    with pytest.raises(AssertionError):
        _delivered(128, max_rollout_steps=128)


# --- structural guard: a FOURTH construction site must not appear uncapped --------------------------
# The template fix (seed_kb) was necessary but not sufficient: `autosim_render/trajectory.py` (the render
# loader) and an offline analysis script each built their own WellDataset without the kwarg, and the render path
# has no `_horizon_mismatch` guard — which is how 68520's truncated trajectory got captioned as the
# simulation's own rollout length. Same shape as `test_fit_invariant.py`: discover every driver, assert
# the invariant, so a new one fails CI instead of shipping a silent cap.

def _welldataset_calls():
    import ast
    root = Path(__file__).resolve().parent          # py/
    for f in sorted(root.rglob("*.py")):
        if "tests" in f.parts or f.name == Path(__file__).name:
            continue
        try:
            tree = ast.parse(f.read_text())
        except SyntaxError:                          # pragma: no cover - templates aren't all parseable
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "WellDataset":
                yield f, node.lineno, {k.arg for k in node.keywords}


def test_every_welldataset_construction_passes_max_rollout_steps():
    """Discovers each construction by its call node. `seed_kb`'s lives inside a STRING template, so it
    is covered by the code-only assertions above; these are the executable ones."""
    offenders = [f"{f}:{ln}" for f, ln, kws in _welldataset_calls() if "max_rollout_steps" not in kws]
    assert not offenders, (
        "these WellDataset constructions omit max_rollout_steps and will silently truncate at the "
        f"library default of 100 output frames: {offenders}"
    )


def test_at_least_one_construction_is_discovered():
    """Guard the guard: an AST walk that finds nothing would pass the test above vacuously.
    (`0/0 safe` has cost this repo an afternoon once already.)"""
    assert list(_welldataset_calls()), "the AST walk found no WellDataset construction — the guard is inert"
