"""The list of runs an interface serves.

A run list is a TOML file::

    title = "AutoSim runs"

    [[run]]
    key = "run-a"                  # short name used in links and selectors
    label = "Run A"                # shown in the run selector
    path = "/data/runs/run-a"      # run directory (holds kb.sqlite, trace.jsonl, ...)
    media = ["/data/clips/run-a"]  # optional extra directories with <simulation id>.<case>.mp4

Relative run paths are resolved against the data root: ``AUTOSIM_VIZ_DATA_ROOT`` if set, else the
``data_root`` key of the file (relative to the file), else the directory of the file. The runs come
from ``--runs`` / ``AUTOSIM_VIZ_RUNS`` (a TOML file or run path), ``--run`` / ``AUTOSIM_VIZ_RUN``,
or ``AUTOSIM_VIZ_RUN_PATHS`` (JSON list of run directories or ``kb.sqlite`` paths).
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from .run import Run, open_run


@dataclass(frozen=True)
class RunEntry:
    key: str
    label: str
    path: Path
    media: tuple[Path, ...] = ()
    dataset_description: str = ""


@dataclass
class Catalog:
    """The configured runs, loaded on first use and kept in memory."""

    title: str
    entries: list[RunEntry]
    source: Path | None = None
    _loaded: dict[str, Run] = field(default_factory=dict, repr=False)

    @property
    def keys(self) -> list[str]:
        return [e.key for e in self.entries]

    def entry(self, key: str) -> RunEntry:
        for e in self.entries:
            if e.key == key:
                return e
        raise KeyError(key)

    def load(self, key: str) -> Run:
        if key not in self._loaded:
            e = self.entry(key)
            self._loaded[key] = open_run(e.path, key=e.key, label=e.label, media_dirs=e.media)
        return self._loaded[key]

    def reload(self, key: str) -> Run:
        """Read the run again from disk (a run that is still writing shows its new iterations)."""
        self._loaded.pop(key, None)
        return self.load(key)


def _resolve(base: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (base / path).resolve()


def load_catalog(path: str | Path) -> Catalog:
    path = Path(path).expanduser().resolve()
    data = tomllib.loads(path.read_text())
    base = path.parent
    if os.environ.get("AUTOSIM_VIZ_DATA_ROOT"):
        data_root = Path(os.environ["AUTOSIM_VIZ_DATA_ROOT"]).expanduser().resolve()
    else:
        data_root = _resolve(base, data.get("data_root", "."))
    entries = []
    for item in data.get("run", []):
        entries.append(
            RunEntry(
                key=str(item["key"]),
                label=str(item.get("label") or item["key"]),
                path=_resolve(data_root, item["path"]),
                media=tuple(_resolve(data_root, m) for m in item.get("media", [])),
                dataset_description=str(item.get("dataset_description") or ""),
            )
        )
    if len({e.key for e in entries}) != len(entries):
        raise ValueError(f"duplicate run keys in {path}")
    return Catalog(title=str(data.get("title", "AutoSim runs")), entries=entries, source=path)


def catalog_from_paths(paths: list[str | Path]) -> Catalog:
    """A catalog of run directories (or kb.sqlite paths) given directly (no TOML file)."""
    entries: list[RunEntry] = []
    seen_keys: set[str] = set()
    for p in paths:
        target = Path(p).expanduser().resolve()
        root = target.parent if target.is_file() else target
        base_key = root.name or "run"
        key = base_key
        if key in seen_keys:
            parent_tag = f"{root.parent.name}/{base_key}" if root.parent.name else base_key
            key = parent_tag
            idx = 2
            while key in seen_keys:
                key = f"{parent_tag}-{idx}"
                idx += 1
        seen_keys.add(key)
        entries.append(RunEntry(key=key, label=key, path=root))
    return Catalog(title="AutoSim runs", entries=entries)
