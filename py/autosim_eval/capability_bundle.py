"""Generic, untrusted simulator-capability bundle support.

This module is deliberately domain- and dataset-neutral. A trusted parent packs
and hashes a capability definition; the sandboxed simulation child verifies and
materializes it before importing the declared entry point. Capability dynamics
remain untrusted candidate code.
"""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
import math
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Mapping

CAPABILITY_SCHEMA = "autosim.simulator-capability/v1"
INSTANCE_SCHEMA = "autosim.capability-instance/v1"
BUNDLE_SCHEMA = "autosim.capability-bundle/v1"
MAX_CAPABILITY_FILES = 64
MAX_CAPABILITY_BYTES = 4 * 1024 * 1024


class CapabilityBundleError(ValueError):
    """A capability bundle failed a fail-closed contract check."""


def _sha256(value: bytes | str) -> str:
    raw = value.encode("utf-8") if isinstance(value, str) else value
    return hashlib.sha256(raw).hexdigest()


def _safe_path(value: Any) -> str:
    if not isinstance(value, str) or not value:
        raise CapabilityBundleError("capability path must be a non-empty string")
    if value.startswith("/") or "\\" in value or "\x00" in value:
        raise CapabilityBundleError(f"unsafe capability path: {value!r}")
    parts = value.split("/")
    if any(not part or part in {".", ".."} for part in parts):
        raise CapabilityBundleError(f"unsafe capability path: {value!r}")
    return value


def _require_mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise CapabilityBundleError(f"{label} must be an object")
    return value


def _validate_manifest(raw: Any) -> dict[str, Any]:
    manifest = _require_mapping(raw, "manifest")
    if manifest.get("schema") != CAPABILITY_SCHEMA:
        raise CapabilityBundleError("unsupported capability manifest schema")
    runtime = _require_mapping(manifest.get("runtime"), "manifest.runtime")
    entrypoint = _safe_path(runtime.get("entrypoint"))
    language = runtime.get("language")
    if not isinstance(language, str) or not language:
        raise CapabilityBundleError("manifest.runtime.language must be non-empty")
    source_files = manifest.get("sourceFiles")
    if not isinstance(source_files, list) or not 1 <= len(source_files) <= MAX_CAPABILITY_FILES:
        raise CapabilityBundleError("manifest.sourceFiles has invalid length")
    paths = [_safe_path(item) for item in source_files]
    if len(set(paths)) != len(paths):
        raise CapabilityBundleError("manifest.sourceFiles contains duplicates")
    if entrypoint not in paths:
        raise CapabilityBundleError("entrypoint must be listed in sourceFiles")
    if not isinstance(manifest.get("parameters", {}), dict):
        raise CapabilityBundleError("manifest.parameters must be an object")
    return manifest


def _parameter_value(name: str, spec: Mapping[str, Any], value: Any) -> None:
    kind = spec.get("type")
    if kind == "number":
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise CapabilityBundleError(f"{name} must be finite number")
    elif kind == "integer":
        if isinstance(value, bool) or not isinstance(value, int):
            raise CapabilityBundleError(f"{name} must be integer")
    elif kind == "boolean":
        if not isinstance(value, bool):
            raise CapabilityBundleError(f"{name} must be boolean")
    elif kind == "string":
        if not isinstance(value, str):
            raise CapabilityBundleError(f"{name} must be string")
    elif kind == "enum":
        if not isinstance(value, str) or value not in spec.get("values", []):
            raise CapabilityBundleError(f"{name} is outside its enum")
    else:
        raise CapabilityBundleError(f"{name} has unsupported parameter type {kind!r}")
    if kind in {"number", "integer"}:
        if spec.get("minimum") is not None and value < spec["minimum"]:
            raise CapabilityBundleError(f"{name} is below minimum")
        if spec.get("maximum") is not None and value > spec["maximum"]:
            raise CapabilityBundleError(f"{name} is above maximum")


def _validate_instance(raw: Any, manifest: Mapping[str, Any]) -> dict[str, Any]:
    instance = _require_mapping(raw, "instance")
    if instance.get("schema") != INSTANCE_SCHEMA:
        raise CapabilityBundleError("unsupported capability instance schema")
    bindings = _require_mapping(instance.get("bindings", {}), "instance.bindings")
    parameters = _require_mapping(instance.get("parameters", {}), "instance.parameters")
    declared = _require_mapping(manifest.get("parameters", {}), "manifest.parameters")
    extra = sorted(set(parameters) - set(declared))
    missing = sorted(set(declared) - set(parameters))
    if extra:
        raise CapabilityBundleError(f"undeclared capability parameters: {', '.join(extra)}")
    if missing:
        raise CapabilityBundleError(f"missing capability parameters: {', '.join(missing)}")
    for name, spec in declared.items():
        _parameter_value(name, _require_mapping(spec, f"parameter {name}"), parameters[name])

    ports = _require_mapping(manifest.get("ports"), "manifest.ports").get("inputs", [])
    port_names = {port.get("name") for port in ports if isinstance(port, dict)}
    extra_bindings = sorted(set(bindings) - port_names)
    if extra_bindings:
        raise CapabilityBundleError(f"bindings for undeclared ports: {', '.join(extra_bindings)}")
    required = {
        port.get("name") for port in ports
        if isinstance(port, dict) and port.get("suppliedBy", "framework") == "instance"
    }
    missing_bindings = sorted(required - set(bindings))
    if missing_bindings:
        raise CapabilityBundleError(f"missing capability bindings: {', '.join(missing_bindings)}")
    return instance


def verify_capability_bundle(raw: Any) -> dict[str, Any]:
    bundle = _require_mapping(raw, "bundle")
    if bundle.get("schema") != BUNDLE_SCHEMA:
        raise CapabilityBundleError("unsupported capability bundle schema")
    manifest = _validate_manifest(bundle.get("manifest"))
    instance = _validate_instance(bundle.get("instance"), manifest)
    files = bundle.get("files")
    if not isinstance(files, list) or not 1 <= len(files) <= MAX_CAPABILITY_FILES:
        raise CapabilityBundleError("bundle.files has invalid length")

    total = 0
    seen: set[str] = set()
    descriptors = []
    for item_raw in files:
        item = _require_mapping(item_raw, "bundle file")
        path = _safe_path(item.get("path"))
        if path in seen:
            raise CapabilityBundleError(f"duplicate packed file: {path}")
        seen.add(path)
        if item.get("encoding") != "base64" or not isinstance(item.get("content"), str):
            raise CapabilityBundleError(f"unsupported packed encoding for {path}")
        try:
            content = base64.b64decode(item["content"], validate=True)
        except ValueError as exc:
            raise CapabilityBundleError(f"invalid base64 for {path}") from exc
        if item.get("bytes") != len(content):
            raise CapabilityBundleError(f"byte count mismatch for {path}")
        if item.get("sha256") != _sha256(content):
            raise CapabilityBundleError(f"content hash mismatch for {path}")
        total += len(content)
        descriptors.append({"path": path, "bytes": len(content), "sha256": item["sha256"]})
    if total > MAX_CAPABILITY_BYTES:
        raise CapabilityBundleError("capability source exceeds byte limit")
    if seen != set(manifest["sourceFiles"]):
        raise CapabilityBundleError("packed file set does not match manifest")

    definition = {"manifest": manifest, "files": descriptors}
    definition_canonical = bundle.get("definitionCanonical")
    if not isinstance(definition_canonical, str):
        raise CapabilityBundleError("bundle lacks definitionCanonical")
    try:
        canonical_definition = json.loads(definition_canonical)
    except json.JSONDecodeError as exc:
        raise CapabilityBundleError("definitionCanonical is invalid JSON") from exc
    if canonical_definition != definition:
        raise CapabilityBundleError("definitionCanonical does not describe the bundle")
    if bundle.get("capabilityHash") != _sha256(definition_canonical):
        raise CapabilityBundleError("capability hash mismatch")

    instance_value = {"capabilityHash": bundle["capabilityHash"], "instance": instance}
    instance_canonical = bundle.get("instanceCanonical")
    if not isinstance(instance_canonical, str):
        raise CapabilityBundleError("bundle lacks instanceCanonical")
    try:
        canonical_instance = json.loads(instance_canonical)
    except json.JSONDecodeError as exc:
        raise CapabilityBundleError("instanceCanonical is invalid JSON") from exc
    if canonical_instance != instance_value:
        raise CapabilityBundleError("instanceCanonical does not describe the bundle")
    if bundle.get("instanceHash") != _sha256(instance_canonical):
        raise CapabilityBundleError("instance hash mismatch")
    return bundle


def capability_source_texts(raw: Any) -> list[str]:
    """Every declared source file's text, entrypoint first — the surface a STATIC read must cover.

    `runCode` mirrors the entrypoint only, so any parent-side read of it (the AST mechanism read) is
    blind to a multi-file capability that carries its dynamics in a helper module. Verification runs
    first, so the returned text is exactly the hash-covered bytes the child will import — never an
    unchecked descriptor. Raises `CapabilityBundleError` on an unverifiable bundle; the caller decides
    whether to fall back (the child re-verifies independently and refuses it there).
    """
    bundle = verify_capability_bundle(raw)
    entrypoint = bundle["manifest"]["runtime"]["entrypoint"]
    ordered = sorted(bundle["files"], key=lambda item: item["path"] != entrypoint)
    return [
        base64.b64decode(item["content"], validate=True).decode("utf-8", errors="replace")
        for item in ordered
    ]


def materialize_capability_bundle(raw: Any, destination: str | Path) -> Path:
    """Verify and atomically materialize source beneath an absent destination."""
    bundle = verify_capability_bundle(raw)
    target = Path(destination).resolve()
    if target.exists():
        raise CapabilityBundleError(f"capability destination already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".capability-", dir=target.parent))
    try:
        for item in bundle["files"]:
            relative = _safe_path(item["path"])
            output = temporary / relative
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(base64.b64decode(item["content"], validate=True))
            output.chmod(0o444)
        os.replace(temporary, target)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return target


def materialize_used_capabilities(
    raw: Any, destination_root: str | Path, language: str | None = None,
) -> list[Path]:
    """Verify and materialize every IMPORTED capability; return the roots, in declared order.

    This is the importable (`uses`) mode: the candidate keeps its own ``rollout`` and merely imports
    shared utility code. Each bundle is re-verified here, inside the untrusted child, with exactly the
    same independent hash checks the whole-bundle path applies — the parent's validation is never
    trusted. No entry point is imported and ``configure()`` is NOT called: importing a module is not
    instantiating a solver, so the instance riding along is provenance only.

    Roots are ``<destination_root>/<capabilityHash>`` and are put on the import path in declared
    order, so a name defined by two used capabilities resolves to the earlier declaration.
    """
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise CapabilityBundleError("usedCapabilities must be a list")
    root = Path(destination_root)
    roots: list[Path] = []
    seen: set[str] = set()
    for item in raw:
        bundle = verify_capability_bundle(item)
        capability_hash = str(bundle["capabilityHash"])
        if capability_hash in seen:
            raise CapabilityBundleError(f"duplicate used capability: {capability_hash}")
        seen.add(capability_hash)
        used_language = str(bundle["manifest"]["runtime"]["language"]).lower()
        if language is not None and used_language != language.lower():
            raise CapabilityBundleError(
                f"used capability {capability_hash} runtime language {used_language!r} "
                f"!= request language {language.lower()!r}"
            )
        roots.append(materialize_capability_bundle(bundle, root / capability_hash))
    return roots


def load_python_capability(raw: Any, destination: str | Path) -> dict[str, Any]:
    """Materialize and load one Python capability inside the untrusted child."""
    bundle = verify_capability_bundle(raw)
    runtime = bundle["manifest"]["runtime"]
    if runtime["language"].lower() != "python":
        raise CapabilityBundleError(
            f"Python loader cannot execute runtime language {runtime['language']!r}"
        )
    root = materialize_capability_bundle(bundle, destination)
    entrypoint = root / runtime["entrypoint"]
    module_name = f"_autosim_capability_{bundle['capabilityHash']}"
    spec = importlib.util.spec_from_file_location(module_name, entrypoint)
    if spec is None or spec.loader is None:
        raise CapabilityBundleError(f"cannot load capability entrypoint {runtime['entrypoint']}")
    module = importlib.util.module_from_spec(spec)
    old_path = list(sys.path)
    try:
        sys.path[:0] = [str(root), str(entrypoint.parent)]
        spec.loader.exec_module(module)
    finally:
        sys.path[:] = old_path

    configure_name = runtime.get("configure")
    if configure_name is not None:
        configure = getattr(module, configure_name, None)
        if not callable(configure):
            raise CapabilityBundleError(f"capability defines no callable {configure_name}()")
        configure(bundle["instance"])

    rollout_name = runtime.get("rollout", "rollout")
    rollout = getattr(module, rollout_name, None)
    if not callable(rollout):
        raise CapabilityBundleError(f"capability defines no callable {rollout_name}()")
    loaded: dict[str, Any] = {"rollout": rollout}
    fit_name = runtime.get("fit")
    if fit_name is not None:
        fit = getattr(module, fit_name, None)
        if not callable(fit):
            raise CapabilityBundleError(f"capability defines no callable {fit_name}()")
        loaded["fit"] = fit
    return loaded
