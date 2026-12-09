"""The render path must be able to load a candidate in EITHER language.

A julia simulation without a staged rollout npz is re-rolled, so the renderer must load julia
source the way the eval child does; a python `exec` of it fails.

These tests pin the LOADER's routing, which is the part that can be checked without a julia runtime
(juliacall is Linux-only here, and julia cannot be exercised on macOS at all — `_julia_eval_guard`
refuses any julia eval outside bubblewrap). The routing is the whole defect: python source was the
only thing the renderer could load.
"""
import sys
import types

import pytest

from autosim_render import animate as an

PY_SRC = "def fit(train):\n    return 'k'\n\n\ndef rollout(w, s, dt, n):\n    return w\n"
JL_SRC = (
    "using WaterLily\n"
    "function fit(train)\n"
    "    return \"k\"\n"
    "end\n"
    "function rollout(w, s, dt, n)\n"
    "    return w\n"
    "end\n"
)


def test_python_source_loads_as_a_python_namespace():
    ns, err = an.load_simulation_namespace(PY_SRC)
    assert err is None
    assert callable(ns["rollout"])
    assert callable(ns["fit"])          # _maybe_fit reads it straight off this namespace
    assert ns["__name__"] == "_simulation"


def test_python_is_the_default_and_the_fallback():
    for language in (None, "python", "PYTHON", "something-else"):
        ns, err = an.load_simulation_namespace(PY_SRC, language)
        assert err is None, language
        assert callable(ns["rollout"]), language


@pytest.mark.parametrize("bad, expected", [
    ("def rollout(:\n", "compile failed"),
    ("def not_rollout(w, s, dt, n):\n    return w\n", "no callable rollout"),
])
def test_python_failure_messages_are_unchanged(bad, expected):
    ns, err = an.load_simulation_namespace(bad)
    assert ns is None
    assert expected in err


def test_julia_routes_to_the_eval_childs_own_loader(monkeypatch, tmp_path):
    """The julia branch must reuse `autosim_eval.simulation_runner._load_julia`, not grow a second
    juliacall wrapper. That function owns the `jl.applicable` probe for the optional fifth
    static-fields argument, the single fallback to the legacy four-argument contract, and the numpy
    round-trip — a private copy would drift from the contract the eval scores against, and a render
    that rolls a candidate differently from the eval is exactly the render-honesty defect this
    module exists to prevent.

    Stubbed so the assertion holds with no julia runtime present. What is checked: the loader is
    called, it is handed a scratch directory holding the VERBATIM source as `run_code.jl`, its
    namespace is returned unchanged, and the scratch is cleaned up afterwards.
    """
    seen = {}

    def fake_load_julia(scratch):
        with open(f"{scratch}/run_code.jl", encoding="utf8") as fh:
            seen["source"] = fh.read()
        seen["scratch"] = scratch
        return {"rollout": lambda *a, **k: "rolled", "fit": lambda train: "fitted"}

    module = types.ModuleType("autosim_eval.simulation_runner")
    module._load_julia = fake_load_julia
    monkeypatch.setitem(sys.modules, "autosim_eval.simulation_runner", module)

    ns, err = an.load_simulation_namespace(JL_SRC, "julia")
    assert err is None
    assert seen["source"] == JL_SRC          # verbatim: a mangled source is a different program
    assert ns["rollout"]() == "rolled"
    assert ns["fit"](None) == "fitted"       # so _maybe_fit calibrates a julia render too
    import os
    assert not os.path.exists(seen["scratch"])   # scratch removed, not leaked per render


def test_julia_source_is_never_exec_d_as_python(monkeypatch):
    """The regression itself. `using WaterLily` / `function rollout(...)` is a SyntaxError to
    CPython, so the OLD behaviour on a julia reroll was a `compile failed: SyntaxError` — which read
    as "the agent could not write runnable code" rather than "the renderer cannot read this
    language". With no julia runtime available the load must still fail as a JULIA load, never as a
    python compile.
    """
    monkeypatch.delitem(sys.modules, "autosim_eval.simulation_runner", raising=False)
    ns, err = an.load_simulation_namespace(JL_SRC, "julia")
    if err is not None:
        assert "SyntaxError" not in err
        assert err.startswith("julia simulation load failed") or "no callable rollout" in err
    else:
        assert callable(ns["rollout"])


def test_julia_load_failure_is_a_render_result_not_a_crash(monkeypatch):
    """A missing/broken juliacall must degrade to `ok: false` with a message, the same shape every
    other loader failure returns — the render process must not die on it."""
    module = types.ModuleType("autosim_eval.simulation_runner")

    def boom(scratch):
        raise ImportError("no module named juliacall")

    module._load_julia = boom
    monkeypatch.setitem(sys.modules, "autosim_eval.simulation_runner", module)

    ns, err = an.load_simulation_namespace(JL_SRC, "julia")
    assert ns is None
    assert "julia simulation load failed" in err
    assert "juliacall" in err


def test_julia_program_without_rollout_reports_the_shared_message(monkeypatch):
    module = types.ModuleType("autosim_eval.simulation_runner")
    module._load_julia = lambda scratch: {}      # what _load_julia returns when `rollout` is absent
    monkeypatch.setitem(sys.modules, "autosim_eval.simulation_runner", module)

    ns, err = an.load_simulation_namespace(JL_SRC, "julia")
    assert ns is None
    assert err == "simulation defines no callable rollout"
