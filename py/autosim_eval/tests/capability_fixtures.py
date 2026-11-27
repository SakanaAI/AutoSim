"""Python packer of a capability directory, for hermetic test fixtures.

The TypeScript control plane is the production packer. This mirror makes the cross-language fixture
executable without invoking Node from Python tests.
"""

from __future__ import annotations

import base64
import json
import stat
from pathlib import Path
from typing import Any

from autosim_eval.capability_bundle import (
    BUNDLE_SCHEMA,
    MAX_CAPABILITY_BYTES,
    CapabilityBundleError,
    _sha256,
    _validate_instance,
    _validate_manifest,
)


def _canonical(value: Any) -> str:
    """Canonical JSON of the fixture packer. Production verification hashes the canonical strings
    of the TypeScript packer; this form is not relied on for cross-runtime floating-point spelling."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def pack_capability_directory(root: str | Path) -> dict[str, Any]:
    """Pack a capability directory (`manifest.json`, `instance.json`, the source files) into a bundle."""
    bundle_root = Path(root).resolve()
    try:
        manifest = _validate_manifest(json.loads((bundle_root / "manifest.json").read_text()))
        instance = _validate_instance(
            json.loads((bundle_root / "instance.json").read_text()), manifest,
        )
    except (OSError, json.JSONDecodeError) as exc:
        raise CapabilityBundleError(f"cannot read capability directory: {exc}") from exc

    files = []
    total = 0
    for relative in manifest["sourceFiles"]:
        path = bundle_root / relative
        try:
            info = path.lstat()
        except OSError as exc:
            raise CapabilityBundleError(f"cannot stat capability source {relative}: {exc}") from exc
        if not stat.S_ISREG(info.st_mode) or stat.S_ISLNK(info.st_mode):
            raise CapabilityBundleError(f"capability source is not a regular file: {relative}")
        raw = path.read_bytes()
        total += len(raw)
        files.append({
            "path": relative,
            "encoding": "base64",
            "content": base64.b64encode(raw).decode("ascii"),
            "bytes": len(raw),
            "sha256": _sha256(raw),
        })
    if total > MAX_CAPABILITY_BYTES:
        raise CapabilityBundleError("capability source exceeds byte limit")

    definition = {
        "manifest": manifest,
        "files": [
            {"path": item["path"], "bytes": item["bytes"], "sha256": item["sha256"]}
            for item in files
        ],
    }
    definition_canonical = _canonical(definition)
    capability_hash = _sha256(definition_canonical)
    instance_value = {"capabilityHash": capability_hash, "instance": instance}
    instance_canonical = _canonical(instance_value)
    return {
        "schema": BUNDLE_SCHEMA,
        "manifest": manifest,
        "instance": instance,
        "files": files,
        "definitionCanonical": definition_canonical,
        "instanceCanonical": instance_canonical,
        "capabilityHash": capability_hash,
        "instanceHash": _sha256(instance_canonical),
    }
