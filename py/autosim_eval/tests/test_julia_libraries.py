"""`autosim-eval julia-libraries` — reality-based Julia package advertisement.

A prompt that hard-codes "Trixi/Gridap/XCALibre are precompiled + verified importable in THIS
eval sandbox" with no probe behind it can be false on the host: candidates then die at
`using`. This command replaces the claim with a probe that reports what loads AND what explicitly
does not — the negative list is the load-bearing half.

Hermetic: every subprocess is faked, so no Julia (and no juliacall) is required to run these.
"""

import json
import subprocess

from autosim_eval import cli

IDENTITY = json.dumps({"project": "/venv/julia_env/Project.toml", "version": "1.12.6"})


class _Result:
    def __init__(self, returncode: int, stdout: str = "") -> None:
        self.returncode = returncode
        self.stdout = stdout.encode()


def _is_identity(source: str) -> bool:
    return "Base.active_project()" in source


def _fake_run(decide, identity_ok: bool = True):
    """Build a `subprocess.run` replacement that decides per probe from its `-c` source."""
    calls = []

    def run(argv, **kwargs):
        source = argv[-1]
        calls.append((source, kwargs.get("env") or {}, kwargs.get("timeout")))
        if _is_identity(source):
            return _Result(0 if identity_ok else 1, IDENTITY if identity_ok else "")
        return _Result(0 if decide(source) else 1)

    run.calls = calls
    return run


def _sha256(data: bytes) -> str:
    import hashlib

    return hashlib.sha256(data).hexdigest()


def _report(capsys) -> dict:
    out = capsys.readouterr().out.strip().splitlines()[-1]
    return json.loads(out)["julia"]


def test_partitions_available_and_unavailable(monkeypatch, capsys):
    """Every curated package lands in exactly one list, and the negative list names the misses.

    The set below mirrors a measured environment: the CFD stack loads, but
    DifferentialEquations/OrdinaryDiffEq do NOT (a disjoint LinearSolve pin), so they must appear
    in the negative list rather than being silently omitted."""
    loadable = {"WaterLily", "Trixi", "Gridap", "XCALibre", "SciMLBase", "StaticArrays",
                "FFTW", "LinearAlgebra", "Statistics"}
    monkeypatch.setattr(subprocess, "run", _fake_run(
        lambda src: any(f"using {name}'" in src for name in loadable),
    ))
    assert cli._cmd_julia_libraries() == 0
    report = _report(capsys)
    # The optimisation packages are not in `loadable` either (the default project of that date
    # carried none of them as a direct dependency), so they follow in curated order.
    assert report["unavailable"] == ["DifferentialEquations", "OrdinaryDiffEq", "Optim", "LsqFit",
                                     "NLopt", "BlackBoxOptim", "ForwardDiff", "LineSearches"]
    assert "Trixi" in report["available"] and "XCALibre" in report["available"]
    assert "error" not in report
    assert sorted(report["available"] + report["unavailable"]) == sorted(cli.CURATED_JULIA_LIBS)


def test_reports_the_project_julia_itself_activates_with_its_hashes(monkeypatch, capsys, tmp_path):
    """The probe must report the env the CHILD activates, asked of Julia (`Base.active_project()`),
    not a path the caller guessed: the juliapkg per-venv project, the one packages must actually be
    installed into."""
    project = tmp_path / "julia_env" / "Project.toml"
    project.parent.mkdir()
    project.write_text("[deps]\n")
    manifest = project.parent / "Manifest.toml"
    manifest.write_text("julia_version = \"1.12.6\"\n")
    identity = json.dumps({"project": str(project), "version": "1.12.6"})

    def run(argv, **kwargs):
        if _is_identity(argv[-1]):
            return _Result(0, identity)
        return _Result(0)

    monkeypatch.setattr(subprocess, "run", run)
    assert cli._cmd_julia_libraries() == 0
    report = _report(capsys)
    assert report["project"] == str(project)
    assert report["manifest"] == str(manifest)
    assert report["version"] == "1.12.6"
    # The hashes pin which side of an environment change a bundle is on.
    assert report["projectSha256"] == _sha256(project.read_bytes())
    assert report["manifestSha256"] == _sha256(manifest.read_bytes())


def test_unresolvable_manifest_is_null_not_a_hash_of_nothing(monkeypatch, capsys, tmp_path):
    """`run.json.env.juliaManifestHash` must be null when the manifest cannot be resolved. A bundle
    that cannot say which side of an environment boundary it is on must say NOTHING, never a hash
    that a reader would compare against a real one."""
    project = tmp_path / "julia_env" / "Project.toml"
    project.parent.mkdir()
    project.write_text("[deps]\n")
    # No Manifest.toml beside it — an unresolved environment, not an empty one.
    identity = json.dumps({"project": str(project), "version": "1.12.6"})

    def run(argv, **kwargs):
        return _Result(0, identity if _is_identity(argv[-1]) else "")

    monkeypatch.setattr(subprocess, "run", run)
    assert cli._cmd_julia_libraries() == 0
    report = _report(capsys)
    assert report["manifest"] is None
    assert report["manifestSha256"] is None
    assert report["projectSha256"] == _sha256(project.read_bytes())   # the half that DID resolve


def test_probe_children_get_no_julia_project(monkeypatch, capsys):
    """Mirrors sandbox.py exactly, including what it does NOT set. Forcing a named project here
    would probe a DIFFERENT environment than the candidate runs in."""
    monkeypatch.delenv("JULIA_PROJECT", raising=False)
    fake = _fake_run(lambda src: True)
    monkeypatch.setattr(subprocess, "run", fake)
    assert cli._cmd_julia_libraries() == 0
    _report(capsys)
    for _source, env, _timeout in fake.calls:
        assert "JULIA_PROJECT" not in env


def test_unreachable_juliacall_reports_error_not_an_all_absent_list(monkeypatch, capsys):
    """A broken bridge must NOT be reported as "every package is missing" — that is a worse lie
    than the hard-coded claim it replaces. The caller falls back on `error`."""
    monkeypatch.setattr(subprocess, "run", _fake_run(lambda src: False, identity_ok=False))
    assert cli._cmd_julia_libraries() == 0
    report = _report(capsys)
    assert report["available"] == [] and report["unavailable"] == []
    assert "juliacall" in report["error"]


def test_a_hanging_package_is_unavailable_not_fatal(monkeypatch, capsys):
    """A `using` that never returns marks that ONE package unavailable; the report still finishes."""
    def run(argv, **kwargs):
        if "using Trixi'" in argv[-1]:
            raise subprocess.TimeoutExpired(argv, kwargs.get("timeout", 0))
        return _Result(0)

    monkeypatch.setattr(subprocess, "run", run)
    assert cli._cmd_julia_libraries() == 0
    report = _report(capsys)
    assert report["unavailable"] == ["Trixi"]
    assert "WaterLily" in report["available"]


def test_probe_children_get_the_eval_sandbox_depot(monkeypatch, capsys, tmp_path):
    """The probe must answer for the environment the CANDIDATE runs in: the same
    AUTOSIM_JULIA_DEPOT the eval child gets (sandbox.py)."""
    depot = tmp_path / "depot"
    depot.mkdir()
    monkeypatch.setenv("AUTOSIM_JULIA_DEPOT", str(depot))
    fake = _fake_run(lambda src: True)
    monkeypatch.setattr(subprocess, "run", fake)
    assert cli._cmd_julia_libraries() == 0
    report = _report(capsys)
    assert report["depot"] == str(depot)
    # `project` is what JULIA reports as active, never a path the caller guessed (a named depot
    # project that nothing activates was once believed to be the eval environment).
    assert report["project"] == "/venv/julia_env/Project.toml"
    for _source, env, timeout in fake.calls:
        assert env["JULIA_DEPOT_PATH"] == str(depot)
        assert timeout and timeout > 0


def test_every_probe_uses_the_probe_timeout(monkeypatch, capsys):
    fake = _fake_run(lambda src: True)
    monkeypatch.setattr(subprocess, "run", fake)
    assert cli._cmd_julia_libraries() == 0
    _report(capsys)
    assert {timeout for _s, _e, timeout in fake.calls} == {cli.JULIA_PROBE_TIMEOUT_S}
