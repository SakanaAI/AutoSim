"""Isolation for untrusted model code (TODO P0#1 / P0#2).

The data plane exec()s agent-authored ``rollout`` code. Agents have
repeatedly produced "models" that read the raw dataset files and return ground
truth (``val_rmse = 0``). The defence has two parts, implemented here and driven
by ``runner.py``:

  1. The model runs in a CHILD process that is given only the input arrays —
     never the targets and never a dataset path (see ``runner.py``).
  2. That child is wrapped in a ``bubblewrap`` mount namespace where the dataset
     directories are replaced by empty tmpfs mounts (kernel-enforced: even a
     C-level ``h5py``/``ctypes`` open cannot see them), the whole filesystem is
     read-only except a scratch dir, and the network is unshared.

If ``bwrap`` is unavailable (e.g. a colleague's laptop) we fall back to an
in-process audit-hook guard — weaker (C-level opens bypass it) but better than
nothing, and loudly flagged so the operator knows the run is not hardened.

Resource limits (P0#2): a CPU-time ``setrlimit`` on the child catches runaway
model code; the wall-clock timeout + process-group kill lives in ``runner.py`` /
``subprocess.ts``. We deliberately do NOT set ``RLIMIT_AS`` — CUDA reserves huge
virtual address space and an AS cap spuriously kills GPU models.
"""

from __future__ import annotations

import os
import shutil
import sys

# Dataset roots to hide from / block for the model: the data roots of the loaded applications
# (`application_roots`) and the paths in AUTOSIM_INTERNAL_SANDBOX_BLOCK (os.pathsep list), which the
# evaluator sets for its fallback child.


def application_roots() -> list[str]:
    """Roots hidden on behalf of the applications named by ``AUTOSIM_APP_DIR``: each application
    directory, the repository that holds it, and the data roots its datasets declare
    (``dataset_registry.application_sandbox_roots``). Empty when the variable is unset. Called in
    the trusted parent only; the child receives the result through its argv or environment."""
    if not os.environ.get("AUTOSIM_APP_DIR", "").strip():
        return []
    try:
        import dataset_registry  # noqa: PLC0415 - parent side, py/ is on sys.path
    except ImportError:
        return []
    return list(dataset_registry.application_sandbox_roots())


def problem_roots() -> list[str]:
    """The run's problem root (``AUTOSIM_INTERNAL_PROBLEM_ROOT``: goal records and goal metric code), hidden
    from the candidate child like an application directory. Empty when the run has no goal."""
    root = os.environ.get("AUTOSIM_INTERNAL_PROBLEM_ROOT", "").strip()
    return [root] if root else []


def without_runtime(roots: list[str], keep: list[str]) -> list[str]:
    """Drop every root that contains a path the child needs (the evaluator's ``py/`` directory, the
    interpreter's prefix). Blanking such a root would hide the evaluator from its own child, for
    example when the checkout sits inside an application repository; the drop is logged."""
    kept = [os.path.realpath(k) for k in keep if k]
    out = []
    for r in roots:
        rr = os.path.realpath(r)
        if any(k == rr or k.startswith(rr + os.sep) for k in kept):
            sys.stderr.write(f"[sandbox] not hiding {rr}: it contains the evaluator\n")
            continue
        out.append(r)
    return out


def blocked_roots(extra: list[str] | None = None) -> list[str]:
    """The roots hidden from the candidate child: `AUTOSIM_INTERNAL_SANDBOX_BLOCK` and `extra` (the
    parent passes the application roots here)."""
    roots: list[str] = []
    env_extra = os.environ.get("AUTOSIM_INTERNAL_SANDBOX_BLOCK", "")
    if env_extra:
        roots += [p for p in env_extra.split(os.pathsep) if p]
    roots += list(extra or [])
    # Real, existing, de-duplicated absolute paths.
    seen: dict[str, None] = {}
    for r in roots:
        try:
            ap = os.path.realpath(r)
        except OSError:
            continue
        if os.path.isdir(ap):
            seen.setdefault(ap, None)
    return list(seen)


def bwrap_available() -> bool:
    """bwrap present AND unprivileged user namespaces usable."""
    if os.environ.get("AUTOSIM_TEST_SANDBOX") == "none":
        return False
    if shutil.which("bwrap") is None:
        return False
    # A cheap functional probe: clusters sometimes ship bwrap but disable userns.
    import subprocess  # noqa: PLC0415

    try:
        r = subprocess.run(
            ["bwrap", "--ro-bind", "/", "/", "--unshare-net", "true"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10,
        )
        return r.returncode == 0
    except Exception:  # noqa: BLE001
        return False


def build_bwrap_argv(
    python: str,
    py_dir: str,
    scratch_host: str,
    inner_scratch: str,
    inner_argv: list[str],
    block: list[str],
    sim_lang: str = "python",
) -> list[str]:
    """bwrap invocation: hide datasets, ro root, writable scratch, no network. ``sim_lang`` selects
    the child's simulation language, passed in via ``--setenv`` because the bwrap
    child gets a CONTROLLED env (the parent's os.environ does NOT propagate through bwrap)."""
    argv = [
        "bwrap",
        "--ro-bind", "/", "/",          # whole fs visible but read-only ...
        "--dev-bind", "/dev", "/dev",   # ... incl. GPU device nodes for torch
        "--proc", "/proc",
        "--bind", scratch_host, inner_scratch,   # the only writable surface
        "--unshare-net",                # no exfiltration / re-download of data
        "--die-with-parent",
        "--chdir", inner_scratch,
        "--setenv", "HOME", inner_scratch,
        "--setenv", "TMPDIR", inner_scratch,
        "--setenv", "PYTHONPATH", py_dir,
        "--setenv", "AUTOSIM_INTERNAL_SIM_LANG", sim_lang,   # python (default) or julia
    ]
    for root in block:                  # replace each dataset dir with empty tmpfs
        argv += ["--tmpfs", root]
    # PySR's Julia backend (symbolic regression in a model's fit()) needs WRITABLE
    # state: a pre-warmed depot (compile cache) AND the juliapkg env dir (it writes
    # a lock + resolution there). Bind both read-write if the depot is present;
    # network stays unshared, so the depot must be precompiled. Only Julia state is
    # writable — no dataset access — so isolation is preserved.
    # Default to ~/.julia (a precompiled depot with a working PythonCall/juliacall); a host that keeps
    # its depot elsewhere exports AUTOSIM_JULIA_DEPOT, and this is the fallback default. The Julia
    # environment is the juliapkg project that juliacall activates (<venv>/julia_env, or
    # PYTHON_JULIAPKG_PROJECT from the inherited environment).
    depot = os.environ.get("AUTOSIM_JULIA_DEPOT", os.path.expanduser("~/.julia"))
    if os.path.isdir(depot):
        argv += [
            "--bind", depot, depot,
            "--setenv", "JULIA_DEPOT_PATH", depot,
            "--setenv", "PYTHON_JULIACALL_HANDLE_SIGNALS", "yes",
        ]
        # juliapkg env lives at <venv>/julia_env (sys.prefix of the child python).
        julia_env = os.path.join(os.path.dirname(os.path.dirname(python)), "julia_env")
        if os.path.isdir(julia_env):
            argv += ["--bind", julia_env, julia_env]
    argv += [python, *inner_argv]
    return argv


# --- in-process fallback guard (only when bwrap is unavailable) ---------------

def install_inproc_guard(block: list[str]) -> None:
    """Audit-hook fallback: block Python-level access to dataset dirs + escapes.

    Weaker than bwrap (a C-level h5py/ctypes open bypasses Python audit events),
    so this is a backstop, not the primary defence. Logged by the caller.
    """
    norm = [os.path.realpath(b) for b in block]

    def _under(path: str) -> bool:
        try:
            ap = os.path.realpath(path)
        except Exception:  # noqa: BLE001
            return False
        return any(ap == r or ap.startswith(r + os.sep) for r in norm)

    def hook(event: str, args: tuple) -> None:
        if event in ("open", "os.open") and args and isinstance(args[0], (str, bytes)):
            p = args[0].decode() if isinstance(args[0], bytes) else args[0]
            if _under(p):
                raise PermissionError(f"sandbox: dataset access blocked: {p}")
        elif event in ("os.scandir", "os.listdir") and args and isinstance(args[0], (str, bytes)):
            p = args[0].decode() if isinstance(args[0], bytes) else args[0]
            if _under(p):
                raise PermissionError(f"sandbox: dataset listing blocked: {p}")
        elif event in ("socket.connect",):
            raise PermissionError("sandbox: network blocked")
        elif event in ("subprocess.Popen", "os.system", "os.exec"):
            raise PermissionError("sandbox: subprocess blocked")

    sys.addaudithook(hook)
