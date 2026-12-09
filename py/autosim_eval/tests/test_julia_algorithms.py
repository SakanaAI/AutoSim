"""`autosim-eval julia-libraries` — the ALGORITHM half of the probe.

A package that LOADS is not an algorithm you can CALL. In a measured Julia environment the
curated project exposes `SplitODEProblem` from `OrdinaryDiffEq` while every IMEX algorithm that
solves one lives in `OrdinaryDiffEqBDF`, which is Manifest-only and not loadable — so a candidate
constructs the problem and dies at `solve`, and the package-level advertisement reads as if the
formulation were supported.

The rule these tests enforce is the same one the package half already obeys: report a MEASUREMENT or
report nothing. A silent stdout must never be rendered as "every algorithm is missing" (the same
failure as a hard-coded snapshot, with a different subject).

Hermetic: every subprocess is faked, so no Julia (and no juliacall) is required.
"""

import json
import subprocess

from autosim_eval import cli


def _result(returncode: int, stdout: str = ""):
    class R:
        pass

    r = R()
    r.returncode = returncode
    r.stdout = stdout.encode()
    return r


IDENTITY = json.dumps({"project": "/venv/julia_env/Project.toml", "version": "1.12.6"})


def _fake_run(loadable, reachable):
    """Fake `subprocess.run`: `loadable` decides the `using`, `reachable` the isdefined answers."""

    def run(argv, **kwargs):
        source = argv[-1]
        if "Base.active_project()" in source:
            return _result(0, IDENTITY)
        name = next((n for n in cli.CURATED_JULIA_LIBS if f"using {n}'" in source), None)
        if name is None or name not in loadable:
            return _result(1)
        symbols = cli.CURATED_JULIA_SYMBOLS.get(name, [])
        if not symbols:
            return _result(0)
        found = [s for s in symbols if s in reachable]
        return _result(0, json.dumps({"symbols": found}))

    return run


def _report(capsys) -> dict:
    return json.loads(capsys.readouterr().out.strip().splitlines()[-1])["julia"]


def test_splits_curated_symbols_into_reachable_and_not(monkeypatch, capsys):
    """The measured environment: SplitODEProblem is constructible, no IMEX solver is."""
    monkeypatch.setattr(subprocess, "run", _fake_run(
        loadable={"OrdinaryDiffEq", "FFTW"},
        reachable={"ODEProblem", "SplitODEProblem", "Tsit5", "FBDF", "QNDF"},
    ))
    assert cli._cmd_julia_libraries() == 0
    report = _report(capsys)

    odeq = report["symbols"]["OrdinaryDiffEq"]
    assert "SplitODEProblem" in odeq["available"]
    assert "Tsit5" in odeq["available"]
    # The load-bearing half: the IMEX algorithms are named as MISSING rather than silently omitted.
    for imex in ("SBDF2", "CNAB2", "KenCarp4", "ETDRK4"):
        assert imex in odeq["unavailable"], imex
    # Every curated symbol lands in exactly one list, and the union is the curated list itself.
    assert sorted(odeq["available"] + odeq["unavailable"]) == sorted(
        cli.CURATED_JULIA_SYMBOLS["OrdinaryDiffEq"])
    assert set(odeq["available"]).isdisjoint(odeq["unavailable"])


def test_reports_them_reachable_when_they_are(monkeypatch, capsys):
    """The falsification pair: on an environment that HAS the IMEX solvers, they must read available.

    Without this the first test would pass just as well against a probe hardcoded to report SBDF2
    missing — which is the exact class of claim this feature must not reintroduce."""
    monkeypatch.setattr(subprocess, "run", _fake_run(
        loadable={"OrdinaryDiffEq"},
        reachable=set(cli.CURATED_JULIA_SYMBOLS["OrdinaryDiffEq"]),
    ))
    assert cli._cmd_julia_libraries() == 0
    odeq = _report(capsys)["symbols"]["OrdinaryDiffEq"]
    assert odeq["unavailable"] == []
    assert "SBDF2" in odeq["available"]


def test_a_package_that_did_not_load_gets_no_symbol_claim(monkeypatch, capsys):
    """Its algorithms are unreachable BY the package verdict; a second claim would be noise."""
    monkeypatch.setattr(subprocess, "run", _fake_run(loadable=set(), reachable=set()))
    assert cli._cmd_julia_libraries() == 0
    report = _report(capsys)
    assert report["available"] == []
    assert report["symbols"] == {}


def test_unreadable_stdout_reports_UNPROBED_not_all_missing(monkeypatch, capsys):
    """A loaded package whose child said nothing readable must produce NO symbol entry.

    Rendering silence as "every algorithm is missing" would fabricate the very measurement the probe
    exists to supply. The package verdict itself is unaffected — it still reads available."""
    def run(argv, **kwargs):
        if "Base.active_project()" in argv[-1]:
            return _result(0, IDENTITY)
        return _result(0, "juliapkg noise with no json")

    monkeypatch.setattr(subprocess, "run", run)
    assert cli._cmd_julia_libraries() == 0
    report = _report(capsys)
    assert "OrdinaryDiffEq" in report["available"]      # the `using` verdict still stands
    assert report["symbols"] == {}                      # ...and nothing is claimed about its symbols


def test_symbol_probe_rides_inside_the_same_using_subprocess(monkeypatch, capsys):
    """No extra process and no second `using`: the isdefined checks are in the package's own child.

    This is the build constraint the fix was accepted under — the probe is EXTENDED, not duplicated,
    so the cost of the algorithm half is zero additional Julia startups."""
    sources = []

    def run(argv, **kwargs):
        sources.append(argv[-1])
        if "Base.active_project()" in argv[-1]:
            return _result(0, IDENTITY)
        return _result(0, json.dumps({"symbols": []}))

    monkeypatch.setattr(subprocess, "run", run)
    assert cli._cmd_julia_libraries() == 0
    # One identity probe + exactly one child per curated package. Nothing extra for the symbols.
    assert len(sources) == 1 + len(cli.CURATED_JULIA_LIBS)
    odeq = next(s for s in sources if "using OrdinaryDiffEq'" in s)
    assert "isdefined(OrdinaryDiffEq, :" in odeq          # ...and the symbols ride in that child
    assert odeq.count("using OrdinaryDiffEq'") == 1       # ...loading it exactly once


def test_packages_without_a_curated_symbol_list_get_the_plain_load_probe(monkeypatch, capsys):
    """Keeping the lists SHORT is deliberate; the other packages get the one-line load probe."""
    sources = []

    def run(argv, **kwargs):
        sources.append(argv[-1])
        return _result(0, IDENTITY if "Base.active_project()" in argv[-1] else "")

    monkeypatch.setattr(subprocess, "run", run)
    assert cli._cmd_julia_libraries() == 0
    waterlily = next(s for s in sources if "using WaterLily'" in s)
    assert waterlily == "from juliacall import Main as jl; jl.seval('using WaterLily')"
    assert "isdefined" not in waterlily
