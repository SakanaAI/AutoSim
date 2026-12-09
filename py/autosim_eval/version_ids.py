"""Version ids of admitted simulations, as the TypeScript side writes them (``src/util/versionIds.ts``).

The knowledge base stores ``<dataset>-v<n>``, with ``n`` counted from 1 per dataset and written
without zero padding (``plankton_patches-v3``). Text for people names a version ``V<n>`` (``V3``).
Runs made before this format stored ``<dataset>-s<nnn>`` (``plankton_patches-s003``); those ids
parse, sort and display the same way. Analysis (``-a001``), calibration (``-c001``) and observation
(``-o-<hash>``) ids are not version ids.
"""

from __future__ import annotations

import re
from typing import NamedTuple

_VERSION_ID = re.compile(r"^(.+)-([vs])(\d+)$")


class VersionId(NamedTuple):
    dataset_id: str
    number: int
    legacy: bool


def version_id(dataset_id: str, number: int) -> str:
    """The stored id of version ``number`` of a dataset: ``<dataset>-v<n>``."""
    if int(number) != number or number < 1:
        raise ValueError(f"version number must be a positive integer, got {number!r}")
    return f"{dataset_id}-v{int(number)}"


def parse_version_id(value: object) -> VersionId | None:
    """The dataset and number of a version id, either form; None for any other value."""
    m = _VERSION_ID.match(str(value or ""))
    if not m or int(m.group(3)) < 1:
        return None
    return VersionId(m.group(1), int(m.group(3)), m.group(2) == "s")


def version_number(value: object) -> int | None:
    """The number of a version id, None for any other value."""
    parsed = parse_version_id(value)
    return parsed.number if parsed else None


def version_label(value: object, dataset_prefix: bool = False) -> str:
    """``V<n>`` for a version id (``<dataset> V<n>`` with ``dataset_prefix``); any other value as a string."""
    parsed = parse_version_id(value)
    if parsed is None:
        return str(value)
    return f"{parsed.dataset_id} V{parsed.number}" if dataset_prefix else f"V{parsed.number}"


def version_sort_key(value: object) -> tuple:
    """Sort key that orders the versions of one dataset by number (``v9`` before ``v10``) and keeps
    every other id in string order."""
    parsed = parse_version_id(value)
    if parsed is None:
        return (str(value), 0)
    return (parsed.dataset_id, parsed.number)
