"""Portable simulator-capability bundle contract and non-CFD execution fixture."""

from __future__ import annotations

import copy
import json
import os
import stat
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from autosim_eval.capability_bundle import (
    CapabilityBundleError,
    load_python_capability,
    materialize_capability_bundle,
    verify_capability_bundle,
)
from capability_fixtures import pack_capability_directory
from autosim_eval import runner as eval_runner
from autosim_eval.simulation_runner import _load_capability, main as run_simulation_child

ROOT = Path(__file__).resolve().parents[3]
FIXTURE = ROOT / "src" / "fixtures" / "capabilities" / "rotation_python"


def test_rotation_fixture_packs_verifies_and_executes(tmp_path):
    bundle = pack_capability_directory(FIXTURE)
    expected_hashes = json.loads((FIXTURE / "expected.json").read_text())
    verified = verify_capability_bundle(bundle)
    assert verified["manifest"]["id"] == "rotation-python"
    assert verified["capabilityHash"] == expected_hashes["capabilityHash"]
    assert verified["instanceHash"] == expected_hashes["instanceHash"]

    loaded = load_python_capability(bundle, tmp_path / "materialized")
    last = np.arange(9, dtype=np.float64).reshape(3, 3, 1)
    initial = np.stack([np.zeros_like(last), last], axis=0)
    actual = loaded["rollout"](initial, np.empty(0), 0.25, 2)
    expected_1 = np.rot90(last, k=1, axes=(0, 1))
    expected_2 = np.rot90(expected_1, k=1, axes=(0, 1))
    np.testing.assert_array_equal(actual, np.stack([expected_1, expected_2]))


def test_content_tampering_fails_before_materialization(tmp_path):
    bundle = pack_capability_directory(FIXTURE)
    tampered = copy.deepcopy(bundle)
    tampered["files"][0]["content"] += "AA=="
    with pytest.raises(CapabilityBundleError, match="base64|byte count|hash"):
        materialize_capability_bundle(tampered, tmp_path / "never-written")
    assert not (tmp_path / "never-written").exists()


@pytest.mark.parametrize("path", ["../escape.py", "/tmp/escape.py", "source//x.py", r"source\x.py"])
def test_unsafe_packed_paths_fail_closed(path):
    bundle = pack_capability_directory(FIXTURE)
    bundle["files"][0]["path"] = path
    with pytest.raises(CapabilityBundleError, match="unsafe capability path"):
        verify_capability_bundle(bundle)


def test_instance_hash_and_bounds_are_checked():
    bundle = pack_capability_directory(FIXTURE)
    out_of_range = copy.deepcopy(bundle)
    out_of_range["instance"]["parameters"]["quarter_turns_per_step"] = 4
    with pytest.raises(CapabilityBundleError, match="above maximum"):
        verify_capability_bundle(out_of_range)

    stale_hash = copy.deepcopy(bundle)
    stale_hash["instanceHash"] = "0" * 64
    with pytest.raises(CapabilityBundleError, match="instance hash mismatch"):
        verify_capability_bundle(stale_hash)


def test_existing_materialization_destination_is_never_overwritten(tmp_path):
    bundle = pack_capability_directory(FIXTURE)
    destination = tmp_path / "existing"
    destination.mkdir()
    marker = destination / "owned-by-user"
    marker.write_text("preserve")
    with pytest.raises(CapabilityBundleError, match="already exists"):
        materialize_capability_bundle(bundle, destination)
    assert marker.read_text() == "preserve"


def test_sandbox_child_executes_bundle_and_records_exact_hashes(tmp_path, monkeypatch):
    bundle = pack_capability_directory(FIXTURE)
    (tmp_path / "capability_bundle.json").write_text(json.dumps(bundle))
    last = np.arange(9, dtype=np.float64).reshape(3, 3, 1)
    inputs = np.stack([np.stack([np.zeros_like(last), last])])
    np.savez(
        tmp_path / "request.npz",
        val_in=inputs,
        val_sc=np.empty((1, 0), dtype=np.float64),
        val_dt=np.array([0.25]),
        val_R=np.array([2], dtype=np.int64),
        val_es=np.array([[3, 3, 1]], dtype=np.int64),
    )
    (tmp_path / "splits.json").write_text(json.dumps({"splits": ["val"]}))
    monkeypatch.setenv("AUTOSIM_INTERNAL_SIM_LANG", "python")
    monkeypatch.setenv("AUTOSIM_INTERNAL_SANDBOX_MODE", "bwrap")

    assert run_simulation_child([os.fspath(tmp_path)]) == 0
    status = json.loads((tmp_path / "status.json").read_text())
    assert status["status"] == "ok"
    assert status["capability_hash"] == bundle["capabilityHash"]
    assert status["instance_hash"] == bundle["instanceHash"]
    response = np.load(tmp_path / "response.npz")
    assert response["val_shape"].tolist() == [True]
    assert response["val_finite"].tolist() == [True]
    expected_1 = np.rot90(last, axes=(0, 1))
    expected_2 = np.rot90(expected_1, axes=(0, 1))
    np.testing.assert_array_equal(
        response["val_0_p"][:, 0],
        np.stack([expected_1, expected_2]),
    )


def test_trusted_parent_stages_exact_bundle_for_the_simulation_child(monkeypatch):
    bundle = pack_capability_directory(FIXTURE)
    captured = {}

    def inspect_staged_bundle(scratch, language):
        captured["language"] = language
        captured["bundle"] = json.loads((Path(scratch) / "capability_bundle.json").read_text())
        return 1, "intentional test stop"

    monkeypatch.setattr(eval_runner, "_spawn_simulation_child", inspect_staged_bundle)
    # run_eval mutates this process-global setting because production uses one process per request.
    # Give pytest an original value to restore after this in-process contract test.
    monkeypatch.setenv("AUTOSIM_INTERNAL_EVAL_SPLITS", "restore-after-test")
    response = eval_runner.run_eval({
        "simulationId": "rotation-capability",
        "datasetId": "rotation",
        "language": "python",
        "runCode": "def rollout(initial_window, scalars, dt, n_steps): return initial_window[-1:]",
        "capabilityBundle": bundle,
        "accessCode": (
            "import numpy as np\n"
            "def load_samples():\n"
            "    z = np.zeros((1, 2, 2, 1), dtype=np.float64)\n"
            "    return {'val': [{'data_in': z, 'data_out': z, "
            "'scalars': np.empty(0), 'dt': 1.0}]}\n"
        ),
        "comparisonCode": "def score_splits(*args, **kwargs): return {}\n",
        "fieldNames": ["state"],
        "splits": ["val"],
        "fit": False,
    })

    assert captured == {"language": "python", "bundle": bundle}
    assert response["ran"] is True
    assert "intentional test stop" in response["message"]


def test_legacy_parent_request_does_not_stage_a_capability_file(monkeypatch):
    captured = {}

    def inspect_legacy_scratch(scratch, language):
        captured["language"] = language
        captured["has_bundle"] = (Path(scratch) / "capability_bundle.json").exists()
        captured["run_code"] = (Path(scratch) / "run_code.py").read_text()
        return 1, "intentional test stop"

    monkeypatch.setattr(eval_runner, "_spawn_simulation_child", inspect_legacy_scratch)
    monkeypatch.setenv("AUTOSIM_INTERNAL_EVAL_SPLITS", "restore-after-test")
    source = "def rollout(initial_window, scalars, dt, n_steps): return initial_window[-1:]"
    eval_runner.run_eval({
        "simulationId": "legacy",
        "datasetId": "rotation",
        "language": "python",
        "runCode": source,
        "accessCode": (
            "import numpy as np\n"
            "def load_samples():\n"
            "    z = np.zeros((1, 2, 2, 1), dtype=np.float64)\n"
            "    return {'val': [{'data_in': z, 'data_out': z, "
            "'scalars': np.empty(0), 'dt': 1.0}]}\n"
        ),
        "comparisonCode": "def score_splits(*args, **kwargs): return {}\n",
        "fieldNames": ["state"],
        "splits": ["val"],
        "fit": False,
    })

    assert captured == {
        "language": "python",
        "has_bundle": False,
        "run_code": source,
    }


def test_julia_bundle_uses_same_materialization_and_instance_contract(tmp_path, monkeypatch):
    fixture_manifest = json.loads((FIXTURE / "manifest.json").read_text())
    fixture_manifest["runtime"]["language"] = "julia"
    fixture_manifest["runtime"]["entrypoint"] = "source/simulation.jl"
    fixture_manifest["sourceFiles"] = ["source/simulation.jl"]
    root = tmp_path / "julia-fixture"
    (root / "source").mkdir(parents=True)
    (root / "manifest.json").write_text(json.dumps(fixture_manifest))
    (root / "instance.json").write_text((FIXTURE / "instance.json").read_text())
    (root / "source" / "simulation.jl").write_text("# loaded by fake juliacall")
    bundle = pack_capability_directory(root)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    (scratch / "capability_bundle.json").write_text(json.dumps(bundle))

    class FakeJulia:
        configured = None
        included = None

        def include(self, path):
            self.included = path

        def configure(self, instance):
            self.configured = instance

        @staticmethod
        def rollout(window, scalars, dt, n_steps):
            del scalars, dt
            return np.repeat(np.asarray(window)[-1:], int(n_steps), axis=0)

    fake = FakeJulia()
    monkeypatch.setitem(sys.modules, "juliacall", SimpleNamespace(Main=fake))
    loaded, provenance = _load_capability(os.fspath(scratch), "julia")
    initial = np.arange(4, dtype=np.float64).reshape(1, 2, 2, 1)
    np.testing.assert_array_equal(
        loaded["rollout"](initial, np.empty(0), 0.1, 2),
        np.repeat(initial[-1:], 2, axis=0),
    )
    assert fake.configured == bundle["instance"]
    assert fake.included.endswith("source/simulation.jl")
    assert provenance == {
        "capability_hash": bundle["capabilityHash"],
        "instance_hash": bundle["instanceHash"],
    }


# ── importable (`uses`) mode ─────────────────────────────────────────────────────
#
# The utils/-shelf half of the design: the candidate keeps its own `rollout` and merely IMPORTS
# shared code, instead of a whole bundle replacing its program. The child re-verifies every used
# bundle with the same independent hash checks the whole-bundle path applies.


def _used_capabilities_request(tmp_path, run_code: str, used: list) -> Path:
    """A minimal simulation-child scratch: one val sample, one candidate, N used capabilities."""
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    (scratch / "run_code.py").write_text(run_code)
    (scratch / "used_capabilities.json").write_text(json.dumps(used))
    last = np.arange(9, dtype=np.float64).reshape(3, 3, 1)
    inputs = np.stack([np.stack([np.zeros_like(last), last])])
    np.savez(
        scratch / "request.npz",
        val_in=inputs,
        val_sc=np.empty((1, 0), dtype=np.float64),
        val_dt=np.array([0.25]),
        val_R=np.array([2], dtype=np.int64),
        val_es=np.array([[3, 3, 1]], dtype=np.int64),
    )
    (scratch / "splits.json").write_text(json.dumps({"splits": ["val"]}))
    return scratch


def test_used_capability_root_is_importable_by_inline_run_code(tmp_path, monkeypatch):
    """An `inline` candidate imports the materialized utility and keeps owning `rollout`."""
    bundle = pack_capability_directory(FIXTURE)
    scratch = _used_capabilities_request(
        tmp_path,
        # The source root is on sys.path, so the capability's own layout is importable. Nothing
        # here calls configure(): the module default (one quarter turn) is what a plain import gets.
        "from source.simulation import rollout as spin\n"
        "def rollout(initial_window, scalars, dt, n_steps):\n"
        "    return spin(initial_window, scalars, dt, n_steps)\n",
        [bundle],
    )
    monkeypatch.setenv("AUTOSIM_INTERNAL_SIM_LANG", "python")
    monkeypatch.setenv("AUTOSIM_INTERNAL_SANDBOX_MODE", "bwrap")
    original_path = list(sys.path)
    try:
        assert run_simulation_child([os.fspath(scratch)]) == 0
    finally:
        sys.path[:] = original_path
    status = json.loads((scratch / "status.json").read_text())
    assert status["status"] == "ok"
    # Provenance names WHICH definitions were on the import path, not merely that some were.
    assert status["used_capability_hashes"] == bundle["capabilityHash"]
    # No whole-bundle candidate ran, so no capability/instance hash is claimed for the program.
    assert "capability_hash" not in status
    last = np.arange(9, dtype=np.float64).reshape(3, 3, 1)
    expected_1 = np.rot90(last, axes=(0, 1))
    expected_2 = np.rot90(expected_1, axes=(0, 1))
    response = np.load(scratch / "response.npz")
    np.testing.assert_array_equal(
        response["val_0_p"][:, 0], np.stack([expected_1, expected_2]),
    )


def test_used_capability_materializes_read_only_under_the_hash(tmp_path):
    from autosim_eval.capability_bundle import materialize_used_capabilities

    bundle = pack_capability_directory(FIXTURE)
    roots = materialize_used_capabilities([bundle], tmp_path / "uses", language="python")
    assert [root.name for root in roots] == [bundle["capabilityHash"]]
    source = roots[0] / "source" / "simulation.py"
    assert source.read_text() == (FIXTURE / "source" / "simulation.py").read_text()
    assert stat.S_IMODE(source.stat().st_mode) == 0o444


def test_used_capability_tampering_fails_before_materialization(tmp_path):
    from autosim_eval.capability_bundle import materialize_used_capabilities

    tampered = copy.deepcopy(pack_capability_directory(FIXTURE))
    tampered["files"][0]["sha256"] = "0" * 64
    with pytest.raises(CapabilityBundleError, match="hash mismatch"):
        materialize_used_capabilities([tampered], tmp_path / "uses", language="python")
    assert not (tmp_path / "uses").exists()


def test_used_capability_language_mismatch_fails_closed(tmp_path):
    from autosim_eval.capability_bundle import materialize_used_capabilities

    bundle = pack_capability_directory(FIXTURE)
    with pytest.raises(CapabilityBundleError, match="!= request language"):
        materialize_used_capabilities([bundle], tmp_path / "uses", language="julia")


def test_duplicate_used_capabilities_fail_closed(tmp_path):
    from autosim_eval.capability_bundle import materialize_used_capabilities

    bundle = pack_capability_directory(FIXTURE)
    with pytest.raises(CapabilityBundleError, match="duplicate used capability"):
        materialize_used_capabilities([bundle, bundle], tmp_path / "uses", language="python")


def test_unverifiable_used_capability_stops_the_child_before_the_rollout(tmp_path, monkeypatch):
    tampered = copy.deepcopy(pack_capability_directory(FIXTURE))
    tampered["capabilityHash"] = "0" * 64
    scratch = _used_capabilities_request(
        tmp_path,
        "def rollout(initial_window, scalars, dt, n_steps):\n"
        "    return initial_window[-1:].repeat(n_steps, axis=0)\n",
        [tampered],
    )
    monkeypatch.setenv("AUTOSIM_INTERNAL_SIM_LANG", "python")
    monkeypatch.setenv("AUTOSIM_INTERNAL_SANDBOX_MODE", "bwrap")
    assert run_simulation_child([os.fspath(scratch)]) == 0
    status = json.loads((scratch / "status.json").read_text())
    assert status["status"] == "compile_error"
    assert "capability hash mismatch" in status["message"]
    assert not (scratch / "response.npz").exists()


def test_trusted_parent_stages_used_capabilities_for_the_child(monkeypatch):
    bundle = pack_capability_directory(FIXTURE)
    captured = {}

    def inspect_staged_uses(scratch, language):
        captured["used"] = json.loads((Path(scratch) / "used_capabilities.json").read_text())
        captured["has_bundle"] = (Path(scratch) / "capability_bundle.json").exists()
        return 1, "intentional test stop"

    monkeypatch.setattr(eval_runner, "_spawn_simulation_child", inspect_staged_uses)
    monkeypatch.setenv("AUTOSIM_INTERNAL_EVAL_SPLITS", "restore-after-test")
    eval_runner.run_eval({
        "simulationId": "inline-with-uses",
        "datasetId": "rotation",
        "language": "python",
        "runCode": "def rollout(initial_window, scalars, dt, n_steps): return initial_window[-1:]",
        "usedCapabilities": [bundle],
        "accessCode": (
            "import numpy as np\n"
            "def load_samples():\n"
            "    z = np.zeros((1, 2, 2, 1), dtype=np.float64)\n"
            "    return {'val': [{'data_in': z, 'data_out': z, "
            "'scalars': np.empty(0), 'dt': 1.0}]}\n"
        ),
        "comparisonCode": "def score_splits(*args, **kwargs): return {}\n",
        "fieldNames": ["state"],
        "splits": ["val"],
        "fit": False,
    })

    # An inline+uses request stages the imports WITHOUT a whole-bundle candidate: the two are
    # orthogonal, and staging a bundle here would silently switch the child to the capability path.
    assert captured == {"used": [bundle], "has_bundle": False}
