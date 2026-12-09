"""The static CODE-genuineness AST classifier.

The tests use SYNTHETIC fixtures (one per idiom) so they run anywhere. The julia reader's verdicts
are pinned by `test_julia_genuineness.py` and `test_julia_spatial_coupling.py`.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from capability_fixtures import pack_capability_directory
from autosim_eval.code_genuineness import (
    GENUINE,
    PERSISTENCE,
    UNKNOWN_JULIA,
    classify_rollout_sources,
)
from autosim_eval.runner import _static_read_sources

GENUINE_SRC = """
import numpy as np
def rollout(w, s, dt, n):
    u = np.asarray(w)[-1]
    out = []
    for _ in range(int(n)):
        u = u + dt * np.gradient(u, axis=0)   # state advanced from itself + a spatial op
        out.append(u)
    return np.stack(out)
"""

# The defensive-fallback case (caveat 1 of the classifier): the PRIMARY path recurs; a persistence copy sits in the
# except. Keyword matching would demote it; the AST keys on the recurrence loop's presence → GENUINE.
GENUINE_WITH_FALLBACK_SRC = """
import numpy as np
def rollout(w, s, dt, n):
    try:
        u = np.asarray(w)[-1]; out = []
        for _ in range(int(n)):
            u += dt * np.roll(u, 1, axis=0)   # AugAssign self-recurrence + spatial op
            out.append(u)
        return np.stack(out)
    except Exception:
        return np.repeat(np.asarray(w)[-1:], int(n), axis=0)   # fallback copy — must NOT demote
"""

PERSISTENCE_SRC = """
import numpy as np
from scipy.ndimage import laplace   # unused derivative import (caveat: presence != use)
def rollout(w, s, dt, n):
    last = np.asarray(w)[-1]
    return np.repeat(last[None], int(n), axis=0)   # no evolving state
"""

# Recurrence but NO spatial op (a bare ODE / scalar march) — fails the AND; not a field solver → persistence.
NO_SPATIAL_SRC = """
import numpy as np
def rollout(w, s, dt, n):
    x = np.asarray(w)[-1]; out = []
    for _ in range(int(n)):
        x = x * 0.99   # self-referential but no spatial derivative
        out.append(x)
    return np.stack(out)
"""

JULIA_SRC = """
using WaterLily
function rollout(w, s, dt, n)
    sim = Simulation((64,64),(1,0),16)
    for k in 1:n; sim_step!(sim); end
    return traj
end
"""


def test_genuine_recurrence_plus_spatial():
    assert classify_rollout_sources([GENUINE_SRC]) == GENUINE


def test_defensive_fallback_does_not_demote_a_genuine_solver():
    assert classify_rollout_sources([GENUINE_WITH_FALLBACK_SRC]) == GENUINE


def test_persistence_repeat_is_not_genuine_despite_unused_derivative_import():
    assert classify_rollout_sources([PERSISTENCE_SRC]) == PERSISTENCE


def test_recurrence_without_a_spatial_op_is_not_a_field_solver():
    assert classify_rollout_sources([NO_SPATIAL_SRC]) == PERSISTENCE


def test_julia_reaches_the_same_verdicts_as_python():
    # `JULIA_SRC` is a WaterLily `sim_step!` march — a genuine solver by exactly the standard
    # `GENUINE_SRC` meets, and it is read as one.
    assert classify_rollout_sources([JULIA_SRC]) == GENUINE                # content-detected
    assert classify_rollout_sources([JULIA_SRC], language="julia") == GENUINE

    # The `language` hint routes to the julia reader even when the source is python. Python source
    # read structurally has no julia block structure to balance, so it stays UNDECIDABLE rather than
    # being called persistence — the conservative direction, and the one that cannot cause the gate
    # to reject a real solver.
    assert classify_rollout_sources([GENUINE_SRC], language="julia") == UNKNOWN_JULIA


# ── multi-file capability candidates: the read must cover the WHOLE bundle ────────────────────────────

# A capability whose entrypoint is a thin dispatcher. Read alone it has no recurrence and no spatial op
# — indistinguishable from a persistence carrier — yet the program that runs is a genuine solver.
DISPATCH_ENTRYPOINT_SRC = """
from solver import step_field

def configure(instance):
    del instance

def rollout(w, s, dt, n):
    return step_field(w, dt, int(n))
"""

HELPER_SOLVER_SRC = """
import numpy as np

def step_field(w, dt, n):
    u = np.asarray(w)[-1]
    out = []
    for _ in range(int(n)):
        u = u + dt * np.gradient(u, axis=0)   # the real dynamics live OFF the entrypoint
        out.append(u)
    return np.stack(out)
"""

_ROTATION_FIXTURE = (
    Path(__file__).resolve().parents[3] / "src" / "fixtures" / "capabilities" / "rotation_python"
)


def _multi_file_bundle(tmp_path: Path, entrypoint_src: str, helper_src: str, language: str = "python"):
    """Pack a two-file capability from the shipped fixture's manifest shape."""
    manifest = json.loads((_ROTATION_FIXTURE / "manifest.json").read_text())
    manifest["id"] = "multi-file-solver"
    manifest["runtime"]["language"] = language
    manifest["runtime"]["entrypoint"] = "source/entry.py"
    manifest["sourceFiles"] = ["source/entry.py", "source/solver.py"]
    (tmp_path / "source").mkdir(parents=True)
    (tmp_path / "source" / "entry.py").write_text(entrypoint_src)
    (tmp_path / "source" / "solver.py").write_text(helper_src)
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    (tmp_path / "instance.json").write_text((_ROTATION_FIXTURE / "instance.json").read_text())
    return pack_capability_directory(tmp_path)


def test_entrypoint_only_read_misses_dynamics_in_a_helper_module():
    # The pre-fix surface, stated as the defect it is: `runCode` mirrors the entrypoint alone.
    assert classify_rollout_sources([DISPATCH_ENTRYPOINT_SRC]) == PERSISTENCE


def test_bundle_read_sees_dynamics_in_a_non_entrypoint_file():
    assert classify_rollout_sources([DISPATCH_ENTRYPOINT_SRC, HELPER_SOLVER_SRC]) == GENUINE


def test_runner_reads_every_declared_capability_source(tmp_path):
    bundle = _multi_file_bundle(tmp_path, DISPATCH_ENTRYPOINT_SRC, HELPER_SOLVER_SRC)
    req = {"runCode": DISPATCH_ENTRYPOINT_SRC, "capabilityBundle": bundle}
    sources = _static_read_sources(req)
    assert sources[0] == DISPATCH_ENTRYPOINT_SRC  # entrypoint first
    assert sorted(sources) == sorted([DISPATCH_ENTRYPOINT_SRC, HELPER_SOLVER_SRC])
    assert classify_rollout_sources(sources, "python") == GENUINE
    # …whereas the entrypoint mirror alone — what the request's runCode carries — reads as persistence.
    assert classify_rollout_sources([str(req["runCode"])], "python") == PERSISTENCE


def test_non_capability_request_reads_runcode_alone(tmp_path):
    del tmp_path
    assert _static_read_sources({"runCode": GENUINE_SRC}) == [GENUINE_SRC]
    assert _static_read_sources({}) == [""]


def test_unverifiable_bundle_falls_back_to_the_mirror_instead_of_failing(tmp_path):
    bundle = _multi_file_bundle(tmp_path, DISPATCH_ENTRYPOINT_SRC, HELPER_SOLVER_SRC)
    bundle["files"][0]["sha256"] = "0" * 64  # tampered: verification must refuse it
    assert _static_read_sources({"runCode": GENUINE_SRC, "capabilityBundle": bundle}) == [GENUINE_SRC]


def test_a_julia_capability_stays_unknown_across_all_its_files(tmp_path):
    bundle = _multi_file_bundle(tmp_path, DISPATCH_ENTRYPOINT_SRC, HELPER_SOLVER_SRC, language="julia")
    sources = _static_read_sources({"runCode": DISPATCH_ENTRYPOINT_SRC, "capabilityBundle": bundle})
    assert classify_rollout_sources(sources, "julia") == UNKNOWN_JULIA
