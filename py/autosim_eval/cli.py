"""`autosim-eval` — the data-plane CLI (stateless; never touches the KB).

Subcommands:
  run        read an EvalRequest JSON on stdin, write an EvalResponse JSON on stdout
  observe    read an ObservationRequest JSON on stdin, write compact train observations
  libraries  report which curated scientific libraries import (advertised to agents)
  goal-check read a goal-check request JSON on stdin, check a problem's goal metrics on
             training cases of the dataset
  julia-libraries
             report which curated Julia packages load in the eval sandbox's own
             project/depot (advertised to agents, positively AND negatively)

Run as a module from the repo's py/ dir:  python -m autosim_eval run
"""

from __future__ import annotations

import argparse
import json
import os
import sys


def _cmd_run() -> int:
    from .runner import run_eval

    raw = sys.stdin.read()
    try:
        req = json.loads(raw) if raw.strip() else {}
    except json.JSONDecodeError as e:
        sys.stderr.write(f"autosim-eval: invalid request JSON: {e}\n")
        return 2
    resp = run_eval(req)
    sys.stdout.write(json.dumps(resp))
    sys.stdout.write("\n")
    return 0


def _cmd_observe() -> int:
    from .observation import observe_profile
    from .operator_symbol import observe_operator

    raw = sys.stdin.read()
    try:
        req = json.loads(raw) if raw.strip() else {}
    except json.JSONDecodeError as e:
        sys.stderr.write(f"autosim-eval: invalid observation request JSON: {e}\n")
        return 2
    if (req.get("protocol") or {}).get("kind") == "predict":
        # A `predict` problem has its own observation tools (`predict_observe.py`).
        from .predict_observe import observe_predict

        sys.stdout.write(json.dumps(observe_predict(req), separators=(",", ":")))
        sys.stdout.write("\n")
        return 0
    tools = {"profile": observe_profile, "operator": observe_operator}
    tool = tools.get(str(req.get("toolName", "profile")))
    if tool is None:
        sys.stderr.write(f"autosim-eval: unsupported observation tool {req.get('toolName')!r}\n")
        return 2
    sys.stdout.write(json.dumps(tool(req), separators=(",", ":")))
    sys.stdout.write("\n")
    return 0


# Import names (py-pde imports as `pde`); reported by `autosim-eval libraries` and
# injected into the agent prompt so it only reaches for libraries that import here.
# Covers the high-level solver frameworks the prompt advertises, not just fit-tools.
CURATED_LIBS = ["numpy", "scipy", "sympy", "torch", "findiff", "xarray",
                "dedalus", "pde", "clawpack", "jax", "diffrax", "equinox",
                "jax_cfd", "pysindy", "pysr", "optuna"]


def _cmd_libraries() -> int:
    # Probe each import in a SUBPROCESS with a timeout. A bare `import` in-process is
    # not safe for the advertise check: some backends fail in ways `except Exception`
    # can't catch — a Julia precompile (pysr → juliacall/PythonCall) can raise a
    # BaseException or *hang* indefinitely, killing the whole report. Isolating each
    # import means a crash (non-zero/signal) or a hang (timeout) just marks that one
    # library unavailable, and the report always finishes.
    import subprocess

    available = []
    timed_out = []
    for name in CURATED_LIBS:
        mod = name.replace("-", "_")
        try:
            r = subprocess.run(
                [sys.executable, "-c", f"import {mod}"],
                capture_output=True, timeout=60,
            )
            if r.returncode == 0:
                available.append(name)
        except subprocess.TimeoutExpired:  # a slow first import (pysr warms Julia): unavailable now
            timed_out.append(name)
        except Exception:  # noqa: BLE001 — spawn failure → unavailable
            pass
    sys.stdout.write(json.dumps({"available": available, **({"timedOut": timed_out} if timed_out else {})}))
    sys.stdout.write("\n")
    return 0


# Julia packages the julia-language prompt advertises, plus the ones observed candidates
# actually reach for. Probed by `julia-libraries` and reported BOTH ways: the negative list
# is the load-bearing half: a hard-coded "importable" claim with no probe behind it can be false on
# the host, and candidates then die at `using`.
# The optimisation and differentiation packages a `fit()` can call (the calibration prompt names an
# optimiser only when this probe reports it loadable) are listed after the solvers.
CURATED_JULIA_LIBS = ["WaterLily", "Trixi", "Gridap", "XCALibre",
                      "DifferentialEquations", "OrdinaryDiffEq", "SciMLBase",
                      "StaticArrays", "FFTW", "LinearAlgebra", "Statistics",
                      "Optim", "LsqFit", "NLopt", "BlackBoxOptim", "ForwardDiff", "LineSearches"]

# A package that LOADS is not the same as an algorithm you can call, and the difference has a
# measured cost. The curated project exposes `SplitODEProblem` from `OrdinaryDiffEq` — the idiomatic
# way to state a stiff semi-implicit PDE — while every IMEX algorithm that solves one lives in
# `OrdinaryDiffEqBDF`, which is Manifest-only and not directly loadable in that project. So a candidate can construct the problem and then die at `solve`, and the package-level
# advertisement reads as if the formulation were supported.
#
# These are probed with `isdefined(Mod, :Sym)` INSIDE the same subprocess that already runs
# `using Mod`, so the whole check costs no extra process and no extra `using`. It is deliberately a
# probe and not a hardcoded answer: a hardcoded "SBDF2 is unavailable" list is the same shape of
# claim as a hard-coded "Trixi is importable", and can be just as false on another host. Keep the lists SHORT — this is the reachability question
# candidates actually hit, not an inventory of the package.
CURATED_JULIA_SYMBOLS = {
    "OrdinaryDiffEq": ["ODEProblem", "SplitODEProblem", "Tsit5", "Vern7", "Rodas5P", "FBDF",
                       "QNDF", "TRBDF2", "KenCarp4", "SBDF2", "CNAB2", "ETDRK4"],
    "DifferentialEquations": ["ODEProblem", "SplitODEProblem", "Tsit5", "Vern7", "Rodas5P", "FBDF",
                              "QNDF", "TRBDF2", "KenCarp4", "SBDF2", "CNAB2", "ETDRK4"],
    "SciMLBase": ["ODEProblem", "SplitODEProblem", "MatrixOperator", "DiagonalOperator",
                  "FunctionOperator"],
}


def _julia_package_probe_src(name: str, symbols: list) -> str:
    """The per-package probe child: `using <name>`, then `isdefined` for each curated symbol.

    The `using` is written exactly as it always was, so a failed load still shows up purely as a
    nonzero exit — the symbol half rides along and never changes the availability verdict. Symbols
    are reported on stdout as JSON; an unreadable or absent line means "not probed", never
    "unavailable" (the same rule the package probe follows for a dead juliacall)."""
    if not symbols:
        return f"from juliacall import Main as jl; jl.seval('using {name}')"
    return (
        "import json, sys\n"
        "from juliacall import Main as jl\n"
        f"jl.seval('using {name}')\n"
        f"_symbols = {symbols!r}\n"
        "_found = [s for s in _symbols "
        f"if bool(jl.seval('isdefined({name}, :' + s + ')'))]\n"
        "sys.stdout.write(json.dumps({'symbols': _found}))\n"
        "sys.stdout.write('\\n')\n"
    )


def _parse_probed_symbols(result, symbols: list) -> dict | None:
    """Split a curated symbol list into reachable/unreachable from the child's stdout.

    Returns None when the child said nothing readable — an older probe, or a package whose `using`
    succeeded but whose stdout was lost. That is reported as UNPROBED upstream rather than as
    "every symbol missing", which would be a fabrication of exactly the kind this probe exists to
    prevent."""
    try:
        line = result.stdout.decode().strip().splitlines()[-1]
        found = json.loads(line)["symbols"]
    except Exception:  # noqa: BLE001 — unreadable stdout is a non-measurement, not a negative
        return None
    if not isinstance(found, list):
        return None
    reachable = [s for s in symbols if s in found]
    return {"available": reachable, "unavailable": [s for s in symbols if s not in reachable]}


def _julia_probe_env() -> dict:
    """The environment a probe child gets. It must reproduce EXACTLY what ``sandbox.py`` gives the
    eval child: the depot (``AUTOSIM_JULIA_DEPOT``, else ``~/.julia``) as ``JULIA_DEPOT_PATH``, and no
    project setting. juliacall starts Julia with ``--project=<juliapkg project>``, so the environment
    the candidate runs in is the juliapkg per-venv project (``<sys.prefix>/julia_env``);
    ``PYTHON_JULIAPKG_PROJECT`` (an absolute path holding its own ``pyjuliapkg/meta.json``) selects
    another one, and it reaches this child and the eval child unchanged through the inherited
    environment. Probing any other project would report on an environment nothing activates."""
    env = dict(os.environ)
    depot = os.environ.get("AUTOSIM_JULIA_DEPOT", os.path.expanduser("~/.julia"))
    if os.path.isdir(depot):
        env["JULIA_DEPOT_PATH"] = depot
    env.setdefault("PYTHON_JULIACALL_HANDLE_SIGNALS", "yes")
    return env


# Asks Julia ITSELF which project is active, rather than guessing the path the way the caller
# thinks activation works. `Base.active_project()` is the authoritative answer, and it doubles as
# the juliacall-reachability check.
_JULIA_IDENTITY_SRC = """
import json, sys
from juliacall import Main as jl
sys.stdout.write(json.dumps({
    "project": str(jl.seval("Base.active_project()")),
    "version": str(jl.seval("string(VERSION)")),
}))
"""


def _sha256_file(path: str) -> str | None:
    import hashlib

    try:
        with open(path, "rb") as stream:
            return hashlib.sha256(stream.read()).hexdigest()
    except OSError:
        return None


#: Seconds one Julia package probe may take (a `using` can precompile for minutes).
JULIA_PROBE_TIMEOUT_S = 120.0


def _cmd_julia_libraries() -> int:
    # Subprocess-isolated per package with a timeout, exactly like `libraries`: a Julia
    # `using` can precompile for minutes, abort the process, or hang, and none of those may
    # take the whole report down. The identity probe runs FIRST and separately: if the bridge
    # itself is unreachable, every package would report "unavailable", which is a much worse lie
    # than saying nothing — so that case reports `error` and the caller falls back.
    import subprocess

    timeout = JULIA_PROBE_TIMEOUT_S
    env = _julia_probe_env()
    report = {"available": [], "unavailable": [], "symbols": {},
              "depot": env.get("JULIA_DEPOT_PATH")}

    timed_out: list[str] = []

    def probe(code: str, name: str = "") -> subprocess.CompletedProcess | None:
        try:
            return subprocess.run([sys.executable, "-c", code], capture_output=True,
                                  timeout=timeout, env=env)
        except subprocess.TimeoutExpired:  # a slow precompile: not loadable within the cap
            timed_out.append(name or "identity")
            return None
        except Exception:  # noqa: BLE001 — spawn failure → not loadable
            return None

    identity = probe(_JULIA_IDENTITY_SRC)
    if identity is None or identity.returncode != 0:
        report["error"] = "juliacall could not start an embedded Julia in this environment"
    else:
        try:
            parsed = json.loads(identity.stdout.decode().strip().splitlines()[-1])
        except Exception:  # noqa: BLE001 — unreadable identity is still a failed probe
            parsed = {}
        # The ACTIVE project (Project.toml path), plus the hashes that pin which side of an
        # environment change a bundle is on. run.json records `juliaManifestHash` from this.
        active = parsed.get("project")
        if isinstance(active, str) and active:
            report["project"] = active
            report["projectSha256"] = _sha256_file(active)
            manifest = os.path.join(os.path.dirname(active), "Manifest.toml")
            report["manifest"] = manifest if os.path.isfile(manifest) else None
            report["manifestSha256"] = _sha256_file(manifest)
        version = parsed.get("version")
        if isinstance(version, str) and version:
            report["version"] = version
        for name in CURATED_JULIA_LIBS:
            symbols = CURATED_JULIA_SYMBOLS.get(name, [])
            result = probe(_julia_package_probe_src(name, symbols), name)
            ok = result is not None and result.returncode == 0
            report["available" if ok else "unavailable"].append(name)
            # Symbols only mean anything for a package that loaded; an unloadable package's
            # algorithms are unreachable BY the package verdict and need no second claim.
            if ok and symbols:
                parsed = _parse_probed_symbols(result, symbols)
                if parsed is not None:
                    report["symbols"][name] = parsed
    if timed_out:
        report["timedOut"] = timed_out
    sys.stdout.write(json.dumps({"julia": report}))
    sys.stdout.write("\n")
    return 0


def _seed_access_code(seed_path: str, dataset_id: str) -> str:
    """The access code of one dataset of a seed JSON (`py/seed_kb.py` output)."""
    with open(seed_path, encoding="utf-8") as fh:
        seed = json.load(fh)
    for entry in seed.get("datasets", []) if isinstance(seed, dict) else []:
        if isinstance(entry, dict) and entry.get("id") == dataset_id:
            code = str(entry.get("accessCode") or "")
            if code.strip():
                return code
            raise ValueError(f"dataset {dataset_id!r} of {seed_path} has no access code")
    raise ValueError(f"seed {seed_path} has no dataset {dataset_id!r}")


def _cmd_metrics_check(app_dir: str, kind: str, cases: str | None,
                       seed: str | None = None, dataset: str | None = None) -> int:
    """Print the setup check of every problem-defined metric as JSON. Exit 0 when every
    metric passes, 1 when one does not, 2 when the display file or the cases cannot be read.

    The cases come from an npz (``--cases``) or from the first four training cases of a dataset of
    a seed (``--seed`` and ``--dataset``), loaded through the dataset's access code. Each call may
    take at most one second."""
    import numpy as np  # noqa: PLC0415

    from . import goal_metrics, metric_hooks, problem_metrics  # noqa: PLC0415

    try:
        hook = metric_hooks.load_hook(os.path.abspath(app_dir), kind)
        if cases:
            with np.load(cases) as z:
                data_in, data_out = np.asarray(z["data_in"]), np.asarray(z["data_out"])
            samples = [{"data_in": a, "data_out": b, "scalars": np.zeros(0), "dt": 1.0}
                       for a, b in zip(data_in, data_out)]
        elif seed and dataset:
            samples = goal_metrics.train_cases(_seed_access_code(seed, dataset), goal_metrics.CHECK_FIRST_CASES)
        else:
            raise ValueError("give --cases, or --seed and --dataset")
    except Exception as exc:  # noqa: BLE001 - reported to the operator
        sys.stderr.write(f"autosim-eval metrics-check: {type(exc).__name__}: {exc}\n")
        return 2
    if hook.problem is None or not hook.problem.computed():
        sys.stderr.write(f"autosim-eval metrics-check: {kind}.json defines no computed metric\n")
        return 2
    profile = {"kind": kind, "appDir": os.path.abspath(app_dir)}
    report = problem_metrics.check(hook.problem, hook.problem_functions, profile, samples,
                                   goal_metrics.CHECK_BUDGET_SECONDS)
    json.dump({"kind": kind, "cases": len(samples), "metrics": report}, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0 if all(r["ok"] for r in report.values()) else 1


def _cmd_goal_check() -> int:
    """Read a goal-check request on stdin and print the report (`goal_metrics.check_request`).
    Exit 0 after a report, whatever the verdict; 2 on an unreadable request."""
    from . import goal_metrics  # noqa: PLC0415

    raw = sys.stdin.read()
    try:
        req = json.loads(raw) if raw.strip() else {}
    except json.JSONDecodeError as e:
        sys.stderr.write(f"autosim-eval goal-check: invalid request JSON: {e}\n")
        return 2
    out = goal_metrics.check_request(req)
    json.dump(out, sys.stdout, default=float)
    sys.stdout.write("\n")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="autosim-eval", description="AutoSim data plane")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("run", help="evaluate a model (EvalRequest JSON on stdin)")
    sub.add_parser("observe", help="profile train samples (ObservationRequest JSON on stdin)")
    sub.add_parser("libraries", help="report importable curated libraries")
    sub.add_parser("julia-libraries", help="report which curated Julia packages load in the eval sandbox")
    # Deep-stage re-eval: faithfully re-run a named sim at a horizon, dumping a v2-provenance npz.
    rs = sub.add_parser("restage", help="re-run a named sim at a horizon; dump a v2-provenance npz")
    rs.add_argument("--bundle", required=True, help="bundle dir (holds kb.sqlite + run.json)")
    rs.add_argument("--sim", required=True, help="simulation id to re-stage")
    rs.add_argument("--horizon", type=int, required=True, help="rollout horizon (e.g. 128 for deep)")
    rs.add_argument("--out", required=True, help="output npz path")
    rs.add_argument("--seed", type=int, default=None, help="sample seed override (default: staged/0)")
    mc = sub.add_parser("metrics-check",
                        help="check the problem-defined metrics of a display file on cases with known answers")
    mc.add_argument("--app-dir", required=True, help="application directory (holds metrics/<kind>.json and .py)")
    mc.add_argument("--kind", required=True, help="metric kind (the display file name without .json)")
    mc.add_argument("--cases", default=None,
                    help="npz with data_in [n, t_in, *spatial, field] and data_out [n, horizon, *spatial, field]")
    mc.add_argument("--seed", default=None, help="seed JSON whose dataset supplies training cases (with --dataset)")
    mc.add_argument("--dataset", default=None, help="dataset id of --seed")
    sub.add_parser("goal-check",
                   help="check the goal metrics of a problem directory on training cases (JSON request on stdin)")
    sub.add_parser("app-check", help="check the application code of datasets before a run (metric files and "
                   "objective; JSON request on stdin, report on stdout)")
    sub.add_parser("metric-preflight", help="start one sandboxed metric worker as an evaluation would and "
                   "check that it answers (JSON on stdout; exit 1 with the worker's error)")
    # Internal: the sandboxed metric worker, spawned by metric_sandbox.py (not for humans).
    mw = sub.add_parser("metric-worker", help=argparse.SUPPRESS)
    mw.add_argument("scratch")
    # Internal: the sandboxed model child, spawned by runner.py (not for humans).
    mr = sub.add_parser("simulation-run", help=argparse.SUPPRESS)
    mr.add_argument("scratch", help="scratch dir with request.npz + *_code.py")
    pn = sub.add_parser("problem-new", help="scaffold a predict or rollout problem from a data file and a draft")
    pn.add_argument("--data", required=True, help="an .npz of named arrays, a directory of .npz, or a .csv")
    pn.add_argument("--draft", required=True, help="the draft JSON (schema autosim-problem/1)")
    pn.add_argument("--out", required=True, help="the application directory to write (must not exist)")
    pn.add_argument("--data-root", action="store_true",
                    help="reference the .npz in place (its directory becomes the data root) instead of copying it")
    pn.add_argument("--check", action="store_true", help="validate and print the plan; write nothing")
    # Internal: the sandboxed child of a `predict` evaluation, spawned by predict_eval.py.
    pr = sub.add_parser("predict-run", help=argparse.SUPPRESS)
    pr.add_argument("scratch", help="scratch dir with predict_request.npz + run_code.*")
    st = sub.add_parser("stage-train", help="stage train split data/helpers into an agent workspace")
    st.add_argument("--dataset", required=True, help="dataset id")
    st.add_argument("--out-dir", required=True, help="output directory for train_data")
    st.add_argument("--kb", default=None, help="path to KB sqlite file")
    st.add_argument("--app-dir", default=None, help="application directory")
    st.add_argument("--seed", type=int, default=0, help="eval sample seed")
    st.add_argument("--horizon", type=int, default=None, help="rollout horizon override")
    args = parser.parse_args(argv)

    if args.command == "restage":
        from .restage import RestageError, restage

        try:
            resp = restage(args.bundle, args.sim, args.horizon, args.out, seed=args.seed)
        except RestageError as e:
            sys.stderr.write(f"autosim-eval restage: {e}\n")
            return 2
        json.dump(
            {"sim": args.sim, "out": args.out, "rolloutHorizon": resp.get("rolloutHorizon"),
             "valRmse": resp.get("valRmse"), "language": resp.get("language", "python")},
            sys.stdout,
        )
        sys.stdout.write("\n")
        return 0

    if args.command == "metrics-check":
        return _cmd_metrics_check(args.app_dir, args.kind, args.cases, args.seed, args.dataset)
    if args.command == "goal-check":
        return _cmd_goal_check()
    if args.command == "app-check":
        from .app_checks import main as app_check_main  # noqa: PLC0415

        return app_check_main()
    if args.command == "metric-preflight":
        from .metric_sandbox import preflight  # noqa: PLC0415

        report = preflight()
        sys.stdout.write(json.dumps(report) + "\n")
        return 0 if report.get("ok") else 1
    if args.command == "metric-worker":
        from .metric_sandbox import worker_main  # noqa: PLC0415

        return worker_main(args.scratch)
    if args.command == "run":
        return _cmd_run()
    if args.command == "observe":
        return _cmd_observe()
    if args.command == "libraries":
        return _cmd_libraries()
    if args.command == "julia-libraries":
        return _cmd_julia_libraries()
    if args.command == "simulation-run":
        from .simulation_runner import main as sim_main

        return sim_main([args.scratch])
    if args.command == "problem-new":
        from .scaffold import ScaffoldError, run as scaffold_run

        try:
            report = scaffold_run(args.data, args.draft, args.out, args.data_root, args.check)
        except (ScaffoldError, OSError, json.JSONDecodeError) as exc:
            sys.stdout.write(json.dumps({"status": "refused", "error": str(exc)}) + "\n")
            return 2
        sys.stdout.write(json.dumps(report, default=str) + "\n")
        return 0 if report["status"] in ("planned", "written") else 1
    if args.command == "predict-run":
        from .predict_runner import main as predict_main

        return predict_main([args.scratch])
    if args.command == "stage-train":
        from .stage_train import stage_train_workspace  # noqa: PLC0415

        try:
            meta = stage_train_workspace(
                dataset_id=args.dataset,
                out_dir=args.out_dir,
                kb_path=args.kb,
                app_dir=args.app_dir,
                seed=args.seed,
                horizon=args.horizon,
            )
        except Exception as exc:  # noqa: BLE001
            sys.stderr.write(f"autosim-eval stage-train: {type(exc).__name__}: {exc}\n")
            return 2
        sys.stdout.write(json.dumps(meta) + "\n")
        return 0
    return 2
