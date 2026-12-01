"""Helpers for notebooks that analyse runs in code (``notebooks/analysis.py``)."""

from __future__ import annotations

import json
import os
from pathlib import Path

from .config import Catalog, catalog_from_paths, load_catalog


def _as_list(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value if str(v).strip()]
    text = str(value).strip()
    return [text] if text else []


async def open_runs(mo) -> Catalog | None:
    """The runs a notebook can analyse.

    Reads the first source present:
    - ``--runs`` CLI argument or ``AUTOSIM_VIZ_RUNS`` (a TOML catalog file, or a run directory / ``kb.sqlite``);
    - ``--run`` CLI argument (repeatable), ``AUTOSIM_VIZ_RUN_PATHS`` (JSON list of paths), or
      ``AUTOSIM_VIZ_RUN`` (single path).
    """
    cli = mo.cli_args()
    runs_arg = cli.get("runs") or os.environ.get("AUTOSIM_VIZ_RUNS")
    if runs_arg:
        runs_path = Path(str(runs_arg)).expanduser().resolve()
        if runs_path.is_dir() or runs_path.suffix.lower() in (".sqlite", ".db"):
            return catalog_from_paths([runs_path])
        return load_catalog(runs_path)

    run_paths = _as_list(cli.get("run"))
    if not run_paths and os.environ.get("AUTOSIM_VIZ_RUN_PATHS"):
        try:
            parsed = json.loads(os.environ["AUTOSIM_VIZ_RUN_PATHS"])
            run_paths = _as_list(parsed)
        except Exception:
            run_paths = []
    if not run_paths and os.environ.get("AUTOSIM_VIZ_RUN"):
        run_paths = [os.environ["AUTOSIM_VIZ_RUN"]]
    if run_paths:
        if len(run_paths) == 1 and Path(run_paths[0]).expanduser().suffix.lower() == ".toml":
            return load_catalog(run_paths[0])
        return catalog_from_paths(run_paths)
    return None
