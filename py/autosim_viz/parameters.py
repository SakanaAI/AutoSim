"""Significant parameters and term categories per program version (``analysis-content/parameters.json``).

Format (documented in ``docs/analysis-content.md``)::

    <run>/analysis-content/parameters.json

    {
      "schema": "autosim.parameter-tracking/v1",
      "runKey": "example-run",
      "parameters": [
        {"name": "F", "unit": "1/s", "description": "feed rate"}
      ],
      "categories": ["diffusion", "reaction"],
      "termCategories": {"diffusion of u": "diffusion"},
      "versions": [
        {
          "versionId": "my_problem-s009",
          "parameters": {"F": {"value": 0.037, "unit": "1/s", "fitted": true}},
          "categories": ["diffusion", "reaction"],
          "terms": ["diffusion of u", "reaction u v^2"]
        }
      ]
    }
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from .mapping import CONTENT_DIR
from .run import Run, display_unit

SCHEMA = "autosim.parameter-tracking/v1"


@dataclass
class Tracking:
    """Parameters and term categories of the versions of one run."""

    parameters: list[dict]
    categories: list[str]
    versions: dict[str, dict]
    path: Path | None = None
    run_key: str = ""
    notes: list[str] = field(default_factory=list)
    term_categories: dict[str, str] = field(default_factory=dict)


class TrackingError(ValueError):
    """The tracking file exists but does not follow the format."""


def tracking_path(run: Run) -> Path:
    return run.root / CONTENT_DIR / "parameters.json"


def parse_tracking(data: dict, path: Path | None = None) -> Tracking:
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        raise TrackingError(f"schema is {data.get('schema') if isinstance(data, dict) else None!r}, expected {SCHEMA!r}")
    params = [p if isinstance(p, dict) else {"name": str(p)} for p in data.get("parameters") or []]
    params = [p for p in params if p.get("name")]
    versions = {}
    for row in data.get("versions") or []:
        if isinstance(row, dict) and row.get("versionId"):
            versions[row["versionId"]] = {
                "parameters": {k: v if isinstance(v, dict) else {"value": v} for k, v in (row.get("parameters") or {}).items()},
                "categories": [str(c) for c in row.get("categories") or []],
                "terms": [str(t) for t in row.get("terms") or []],
            }
    categories = [str(c) for c in data.get("categories") or []] or sorted({c for v in versions.values() for c in v["categories"]})
    term_categories = {str(k): str(v) for k, v in (data.get("termCategories") or {}).items()} if isinstance(data.get("termCategories"), dict) else {}
    return Tracking(parameters=params, categories=categories, versions=versions, path=path, run_key=str(data.get("runKey") or ""), term_categories=term_categories)


def load_tracking(run: Run) -> Tracking | None:
    """The tracking of a run, or ``None`` when the run has none."""
    path = tracking_path(run)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text())
    except ValueError as error:
        raise TrackingError(f"{path.name} is not valid JSON: {error}") from error
    return parse_tracking(data, path)


def _value(entry) -> float | None:
    value = (entry or {}).get("value")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def tracking_table(run: Run, metric: str | None = None) -> pd.DataFrame:
    """One row per tracked version of the run: version, label, one column per tracked parameter
    (value or NaN), one column per category (1 present, 0 absent), and the metric last."""
    tracking = load_tracking(run)
    metric = metric or run.objective_key
    if tracking is None:
        return pd.DataFrame()
    rows = []
    for v in run.ordered:
        info = tracking.versions.get(v.id)
        if info is None:
            continue
        row = {"version": v.id, "label": v.label}
        for p in tracking.parameters:
            value = _value(info["parameters"].get(p["name"]))
            row[p["name"]] = value if value is not None else float("nan")
        for c in tracking.categories:
            row[f"term: {c}"] = 1 if c in info["categories"] else 0
        value = run.metric(v.id, metric)
        row[metric] = value if value is not None else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def _fmt(x: float) -> str:
    return f"{x:.3g}"


def _parameter_dimension(name: str, unit: str, values: list[float | None]) -> dict:
    present = [x for x in values if x is not None]
    unit = display_unit(unit)
    label = f"{name} [{unit}]" if unit else name
    if not present:
        return {"label": label, "values": [0.0] * len(values), "range": [-1, 1], "tickvals": [0.0], "ticktext": ["absent"]}
    low, high = min(present), max(present)
    log = low > 0 and high / low > 100
    if log:
        present_t = [math.log10(x) for x in present]
        low_t, high_t = min(present_t), max(present_t)
        label = f"log10 {label}"
    else:
        low_t, high_t = low, high
    span = (high_t - low_t) or (abs(high_t) or 1.0) * 0.1
    absent = low_t - 0.25 * span
    data = [absent if x is None else (math.log10(x) if log else x) for x in values]
    ticks = [low_t + span * k / 3 for k in range(4)] if high_t > low_t else [low_t]
    tickvals, ticktext = list(ticks), [_fmt(10**t if log else t) for t in ticks]
    if any(x is None for x in values):
        tickvals.insert(0, absent)
        ticktext.insert(0, "absent")
    top = high_t if high_t > low_t else low_t + span
    return {"label": label, "values": data, "range": [absent if any(x is None for x in values) else low_t, top], "tickvals": tickvals, "ticktext": ticktext}
