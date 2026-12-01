"""Dataset-agnostic analysis components for ``notebooks/analysis.py``.

Provides:
- Dataset-first executive header and bottom-folded setup criteria.
- Persistent interactive Search Lineage Tree for assigning Model A (Focus) and Model B (Compare).
- High-level mathematical shift summary across the search.
- Synchronized visual agreement (MP4 clips, still images, and direct ``rollouts/*.npz`` plots)
  paired with auto-log forecast-horizon error curves.
- Clickable Model A vs. Model B metric table coupled to an all-versions 2D comparison scatter,
  plus diff-filtered equations, parameter-annotated math-to-code views, and arbitrary code diffs.
"""

from __future__ import annotations

import difflib
import hashlib
import html as _html
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from . import components as av
from . import mapping as am
from . import parameters as ap
from .run import PROGRAM_LINES, Clip, Run, Version, display_unit
from .summary import (
    change_label,
    clean_text,
    compare_metrics,
    diff_summary,
    metric_direction,
    outline,
    references,
    rejected_attempts,
    step_curves,
)

# ---------------------------------------------------------------- CSS & layout helpers

V2_CSS = """<style>
/* Remove Marimo edit-mode 610px inner scroll traps on primary v2 containers */
div[id^="output-"], .marimo-output-area, [data-testid="marimo-cell-output"] {
  max-height: none !important;
  overflow-y: visible !important;
}
.v2-wrap { font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; color: #18222a; }
.v2-hero {
  background: linear-gradient(180deg, #f7fafc 0%, #ffffff 100%);
  border: 1px solid #d9e2ec; border-radius: 10px; padding: 11px 16px; margin-bottom: 4px;
}
.v2-title-row { display: flex; flex-wrap: wrap; align-items: baseline; justify-content: space-between; gap: 8px; margin-bottom: 4px; }
.v2-title { font-size: 20px; font-weight: 700; color: #102a43; margin: 0; letter-spacing: -0.01em; }
.v2-pill { display: inline-block; font-size: 11.5px; font-weight: 600; padding: 2px 8px; border-radius: 999px; border: 1px solid #cbd5e1; background: #f1f5f9; color: #334e68; }
.v2-pill-ok { background: #e6f4ea; border-color: #81c995; color: #137333; }
.v2-pill-warn { background: #fef7e0; border-color: #f6c343; color: #8a4b00; }
.v2-desc { font-size: 13.5px; line-height: 1.45; color: #243b53; margin: 3px 0 6px 0; }
.v2-meta { font-size: 12px; color: #486581; margin-bottom: 8px; }
.v2-kpi-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 8px; }
@media (max-width: 1000px) { .v2-kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
.v2-kpi {
  background: #ffffff; border: 1px solid #d9e2ec; border-radius: 7px; padding: 8px 10px; min-width: 0;
}
.v2-kpi-label { font-size: 10.5px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em; color: #627d98; margin-bottom: 2px; }
.v2-kpi-val { font-size: 14px; font-weight: 700; color: #102a43; line-height: 1.28; word-break: break-word; }
.v2-kpi-sub { font-size: 11.5px; color: #486581; margin-top: 2px; line-height: 1.3; }
.v2-banner {
  background: #f8fafc; border-left: 4px solid #2a78d6; border-radius: 0 6px 6px 0;
  padding: 10px 14px; margin: 6px 0 10px 0; font-size: 13.5px; line-height: 1.48;
}
.v2-banner-sub { font-size: 12.5px; color: #334e68; margin-top: 4px; }
.v2-card-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; }
@media (max-width: 900px) { .v2-card-grid { grid-template-columns: 1fr; } }
.v2-card { border: 1px solid #e2e8f0; border-radius: 8px; padding: 10px 13px; background: #fff; min-width: 0; }
.v2-card h4 { margin: 0 0 6px 0; font-size: 13.5px; font-weight: 700; color: #102a43; }
.v2-badge { display: inline-block; padding: 1px 7px; border-radius: 999px; font-size: 11px; font-weight: 600; margin-right: 4px; }
.v2-b-fit { background: #e8f0fe; color: #1a56db; border: 1px solid #bfdbfe; }
.v2-b-fix { background: #f1f5f9; color: #475569; border: 1px solid #cbd5e1; }
.v2-b-add { background: #e6f4ea; color: #137333; border: 1px solid #a8dab5; }
.v2-b-rem { background: #fce8e6; color: #b42318; border: 1px solid #f5c2c7; }
.v2-b-mod { background: #fef7e0; color: #8a4b00; border: 1px solid #f6c343; }
.v2-sbs { width: 100%; border-collapse: collapse; font: 12px/1.45 ui-monospace, Menlo, monospace; }
.v2-sbs td { padding: 1px 6px; vertical-align: top; white-space: pre-wrap; word-break: break-word; border-bottom: 1px solid #f1f5f9; }
.v2-sbs .ln { width: 38px; text-align: right; color: #94a3b8; user-select: none; background: #f8fafc; }
.v2-sbs .add { background: #e6f4ea; }
.v2-sbs .del { background: #fce8e6; }
.v2-sbs .ctx { background: #ffffff; }
.v2-sbs .sep { background: #e8f0fe; color: #1e40af; font-weight: 600; }
.v2-eq .katex-display { overflow-x: auto; overflow-y: hidden; margin: 4px 0; padding: 2px 0; }
.v2-sel-strip { display: flex; flex-direction: column; gap: 5px; margin-top: 6px; font-size: 12.5px; }
.v2-sel-row { display: flex; align-items: baseline; gap: 7px; padding: 5px 9px; border-radius: 6px; line-height: 1.35; }
.v2-sel-a { background: #fffbeb; border: 1px solid #f59e0b; color: #78350f; }
.v2-sel-b { background: #eff6ff; border: 1px solid #60a5fa; color: #1e3a8a; }
.v2-sel-tag { display: inline-block; font-size: 11px; font-weight: 700; padding: 1px 6px; border-radius: 4px; color: #fff; flex-shrink: 0; }
.v2-tag-a { background: #d97706; }
.v2-tag-b { background: #2a78d6; }
.v2-tree-legend { font-size: 11.5px; color: #627d98; margin-top: 2px; }
.v2-panel-title { font-size: 14px; font-weight: 700; color: #102a43; margin: 0 0 2px 0; }
</style>"""


def _mo():
    import marimo as mo

    return mo


# ---------------------------------------------------------------- plain-English vocabulary & naming

_METRIC_FRIENDLY = {
    "objectiveScore": "Primary selection objective",
    "valRmse": "Validation RMSE",
    "trainRmse": "Training RMSE",
    "testRmse": "Held-out test RMSE",
    "programLines": "Program length (lines)",
    "valPersistenceBaseline": "Persistence baseline RMSE",
    "valMeanBaseline": "Mean-field baseline RMSE",
    "valHomogenizedBaselineRmse": "Homogenized baseline RMSE",
    "valMeanFieldControl": "Mean-field control RMSE",
    "valVariancePenalty": "Variance mismatch penalty",
    "valSpectralPenalty": "Spatial spectrum penalty",
    "valSpectralPenaltyUnbounded": "Unbounded spatial spectrum penalty",
    "valDynamicsPenalty": "Dynamics fidelity penalty",
    "valEnergyFraction": "Retained energy fraction",
    "valEnergyFractionMin": "Minimum retained energy fraction",
    "valTargetHomogenization": "Target homogenization index",
    "tempVarRatioMin": "Min temporal variance ratio",
    "phaseTrackMinIcObs": "Min phase tracking correlation",
    "spectralMaxIcObs": "Max spectral mismatch",
    "valEkDist": "Energy spectrum distance",
    "valGradPdfW1": "Gradient PDF Wasserstein-1",
    "valJointW1": "Joint distribution Wasserstein-1",
    "rolloutHorizon": "Rollout horizon (steps)",
    "valNScoredIc": "Scored validation cases",
    "valNTotalIc": "Total validation cases",
}

_SKIP_SUMMARY_METRICS = (
    "rolloutHorizon",
    "valNScoredIc",
    "valNTotalIc",
    "testFitted",
    "testFitFallback",
    "testFailed",
    "testNotRun",
    "Reference",
    "Baseline",
    "Climatology",
    "Floor",
    "Control",
    "Nominal",
    "Steps",
    "Count",
    "Samples",
    "Height",
    "Width",
)

_PARAM_FRIENDLY = {
    "abstol": "ODE absolute tolerance",
    "reltol": "ODE relative tolerance",
}


def friendly_metric_name(run: Run, key: str) -> str:
    """Translate raw telemetry/camelCase metric keys into clear scientific labels."""
    if key == "objectiveScore":
        name = (run.objective_name or "").strip()
        if name and name != "objectiveScore" and name != "Selection objective":
            # Strip trailing parenthetical raw camelCase key like "(valRmse)"
            name = re.sub(r"\s*\([a-z][A-Za-z0-9_]+\)\s*$", "", name).strip()
            return name[:1].upper() + name[1:]
        return "Validation RMSE" if run.metric(run.best() or "", "valRmse") == run.metric(run.best() or "", "objectiveScore") else "Selection objective"
    if key in _METRIC_FRIENDLY:
        return _METRIC_FRIENDLY[key]
    if "::" in key:
        base, channel = key.split("::", 1)
        return f"{friendly_metric_name(run, base)} ({channel})"
    recorded = run.metric_label(key)
    if recorded and recorded != key and len(recorded) <= 52 and not re.search(r"[a-z][A-Z]", recorded):
        return recorded
    # Convert camelCase / snake_case into readable words
    cleaned = re.sub(r"^val(?=[A-Z])", "Validation ", key)
    cleaned = re.sub(r"^train(?=[A-Z])", "Training ", cleaned)
    cleaned = re.sub(r"^test(?=[A-Z])", "Held-out test ", cleaned)
    cleaned = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", cleaned).replace("_", " ")
    cleaned = re.sub(r"\bRmse\b", "RMSE", cleaned)
    return cleaned[:1].upper() + cleaned[1:]


def friendly_param_name(name: str, unit: str = "") -> str:
    base = _PARAM_FRIENDLY.get(name, name.lstrip("_").replace("_", " "))
    u = display_unit(unit)
    return f"{base} [{u}]" if u else base


def _clean_run_title(run: Run) -> str:
    """Human-readable physical system title without internal run/model plumbing."""
    ds = run.datasets[0] if run.datasets else {}
    desc = clean_text(ds.get("description") or "").strip()
    first_line = desc.splitlines()[0].strip() if desc else ""
    if first_line.startswith("#"):
        heading = first_line.lstrip("#").strip()
        heading = re.sub(r"^[a-z0-9_]+:\s*", "", heading, flags=re.I)
        if heading:
            return heading[:1].upper() + heading[1:]
    ds_id = str(ds.get("id") or run.key)
    return ds_id.replace("_", " ").replace("-", " ").title()


def clean_run_picker_options(catalog) -> dict[str, str]:
    """Deduplicated run labels for the dropdown."""
    out = {}
    counts: dict[str, int] = {}
    for entry in catalog.entries:
        label = entry.label.strip() or entry.key
        if label in counts:
            counts[label] += 1
            label = f"{label} ({entry.key})"
        else:
            counts[label] = 1
        out[label] = entry.key
    return out


def _extract_markdown_section(text: str, headings: tuple[str, ...]) -> str:
    """Return body text under the first matching markdown ## heading (ignoring fenced code blocks)."""
    no_code = re.sub(r"```.*?```", "", text, flags=re.S)
    lines = no_code.splitlines()
    collecting = False
    collected: list[str] = []
    for line in lines:
        s = line.strip()
        if s.startswith("#"):
            title = s.lstrip("#").strip().lower()
            if any(h in title for h in headings):
                collecting = True
                continue
            if collecting:
                break
        elif collecting:
            collected.append(line)
    return "\n".join(collected).strip()


def _clean_prose_sentences(raw: str, max_sentences: int = 2, max_chars: int = 280) -> str:
    """Clean markdown/code/post-hoc confidence noise into 1-2 dataset-focused sentences."""
    if not raw:
        return ""
    no_code = re.sub(r"```.*?```", "", raw, flags=re.S)
    # Join wrapped markdown lines into whole paragraphs first so mid-sentence line wraps never break
    paras = []
    cur: list[str] = []
    for line in no_code.splitlines():
        s = line.strip()
        if not s:
            if cur:
                paras.append(" ".join(cur))
                cur = []
            continue
        if s.startswith(("#", "|", ">", "```")) or re.match(r"^[-*]\s+", s):
            if cur:
                paras.append(" ".join(cur))
                cur = []
            continue
        cur.append(s)
    if cur:
        paras.append(" ".join(cur))

    prose = re.sub(r"\s+", " ", " ".join(paras)).strip()
    if not prose:
        return ""
    # Strip post-hoc run-confidence prefixes and suffixes so the header describes the dataset, not run findings
    prose = re.sub(r"^(?:With\s+(?:very\s+)?high\s+confidence,\s*(?:this\s+is\s+)?|Evidence\s+strongly\s+supports\s+)", "", prose, flags=re.I)
    prose = re.sub(r";\s*confidence in this mechanism is [a-z]+\b", "", prose, flags=re.I)
    prose = re.sub(r"\s*\(\[[^\]]+\]\([^)]+\)\)", "", prose)
    if prose:
        prose = prose[:1].upper() + prose[1:]
    # Split on sentence-ending punctuation without breaking inside author initials like "(Lee, X."
    sentences = [s.strip() for s in re.split(r"(?<![A-Z])(?<=[.!?])\s+(?=[A-Z0-9$]|s0\d{2}\b)", prose) if s.strip()]
    chosen: list[str] = []
    total = 0
    for s in sentences:
        if re.match(r"^Forecast\.$", s, re.I):
            continue
        if re.match(
            r"^(Return |Implement |Keep |Avoid |Signature|def |function |You own the|Advance the|The suite is|Simulation output|These are field measurements|There is one record|One example is)",
            s,
            re.I,
        ):
            continue
        if re.search(
            r"\b(s0\d{2}|RMSE|confidence|generator is directly confirmed|doi:|License CC|The rollout is free-running|sub-stepping|solver step)\b",
            s,
            re.I,
        ):
            continue
        chosen.append(s)
        total += len(s)
        if len(chosen) >= max_sentences or total >= max_chars:
            break
    return " ".join(chosen)


def _dataset_description(run: Run, override: str = "") -> tuple[str, str]:
    """Return (pre-run dataset-focused description, long setup/problem details for bottom fold).

    Priority for the top sentence:
    1. Explicit pre-run dataset description (from runs.toml ``dataset_description`` or run_info).
    2. ``## What the data are`` / ``## Dataset`` section (when descriptive of fields/observations).
    3. Data-describing sentences from ``## Task`` or dataset prose (stripped of run findings).
    4. Structured metadata fallback from dataset title, grid, fields, and horizon.
    """
    ds = run.datasets[0] if run.datasets else {}
    raw_desc = clean_text(ds.get("description") or "").strip()
    spec = (run.run_info.get("spec") or {}) if isinstance(run.run_info, dict) else {}
    explicit = (
        override.strip()
        or str(run.run_info.get("datasetDescription") or "").strip()
        or str(spec.get("datasetDescription") or "").strip()
    )

    top_text = explicit
    if not top_text and raw_desc:
        data_sec = _extract_markdown_section(raw_desc, ("what the data are", "dataset", "the data"))
        if data_sec:
            cand = _clean_prose_sentences(data_sec, max_sentences=2, max_chars=280)
            if len(cand) >= 70:
                top_text = cand
    if not top_text and raw_desc:
        task_sec = _extract_markdown_section(raw_desc, ("task",))
        if task_sec:
            top_text = _clean_prose_sentences(task_sec, max_sentences=2, max_chars=280)
    if not top_text and raw_desc and not raw_desc.lstrip().startswith("#"):
        top_text = _clean_prose_sentences(raw_desc, max_sentences=1, max_chars=280)
    if not top_text:
        # Structured metadata fallback (e.g. runs whose description is only a code signature)
        title = _clean_run_title(run)
        ds_fields = [str(f) for f in run.dataset_field_names(ds.get("id")) if str(f) not in ("y", "x")]
        grid_m = re.search(r"Grid:\s*([^\n]+)", raw_desc)
        dt_m = re.search(r"stored-frame interval\s*\(=\s*([^)]+)\)", raw_desc)
        bits = [f"{title} dataset"]
        if ds_fields:
            bits.append(f"observing fields {', '.join(ds_fields)}")
        if grid_m:
            bits.append(f"on {grid_m.group(1).strip().rstrip('.')}")
        if dt_m:
            bits.append(f"sampled every {dt_m.group(1).strip()}")
        top_text = " ".join(bits) + "."

    # Build long setup & problem criteria text for the bottom-of-page accordion
    extra: list[str] = []
    if run.goals:
        g = run.goals[0]
        if g.get("question"):
            extra.append(f"**Scientific question:** {clean_text(g['question']).strip()}")
        if g.get("hypothesis"):
            extra.append(f"**Working hypothesis:** {clean_text(g['hypothesis']).strip()}")
        if g.get("criteria"):
            crit = "\n".join(f"{i}. {clean_text(c)}" for i, c in enumerate(g["criteria"], 1))
            extra.append(f"**Evaluation criteria recorded in setup:**\n\n{crit}")
    if raw_desc:
        desc_no_code = re.sub(r"```.*?```", "", raw_desc, flags=re.S).strip()
        if len(desc_no_code) > len(top_text) + 30:
            extra.append(f"**Full recorded dataset & problem specification:**\n\n{desc_no_code[:2000]}")
    return top_text, "\n\n".join(extra)


# ---------------------------------------------------------------- mechanism labels & synthesis


def _load_all_mappings(run: Run) -> dict[str, am.Mapping]:
    out = {}
    for v in run.ordered:
        if not v.admitted:
            continue
        try:
            m = am.load_mapping(run, v.id)
        except am.MappingError:
            m = None
        if m is not None:
            out[v.id] = m
    return out


def version_mechanism_label(run: Run, version_id: str, tracking: ap.Tracking | None = None, mappings: dict[str, am.Mapping] | None = None) -> str:
    """Short human-readable scientific label for a model version."""
    del tracking
    v = run.versions.get(version_id)
    if v is None:
        return str(version_id)

    # 1. For child versions with mappings, summarize added or reformulated terms vs parent
    if mappings and version_id in mappings and v.parent in mappings:
        ma, mb = mappings[version_id], mappings[v.parent]
        ea = {e.term: e for e in ma.entries}
        eb = {e.term: e for e in mb.entries}
        added = [t for t in ea if t not in eb and ea[t].category != "other"]
        changed = [
            t
            for t in ea
            if t in eb
            and ea[t].category != "other"
            and re.sub(r"\s+", " ", ea[t].equation) != re.sub(r"\s+", " ", eb[t].equation)
        ]
        dist = list(dict.fromkeys(x for x in [*added[:2], *changed[:2]] if x))
        if dist:
            label = " + ".join(dist[:2])
            return label if len(label) <= 60 else label[:57].rstrip() + "..."

    # 2. For root/unpaired versions with mappings, summarize key non-boilerplate terms
    if mappings and version_id in mappings:
        m = mappings[version_id]
        key_terms = [
            e.term
            for e in m.entries
            if e.category in ("diffusion", "reaction", "closure", "advection", "forcing", "numerical scheme")
        ]
        if key_terms:
            label = ", ".join(dict.fromkeys(key_terms[:3]))
            return label if len(label) <= 58 else label[:55].rstrip() + "..."

    # 3. Fallback: clean distinguishing change text or summary
    text = change_label(v, 76) or v.summary or ""
    text = clean_text(text)
    text = re.sub(r"^(?:s\d+|version \d+)\s*[:\-]?\s*", "", text, flags=re.I)
    text = re.sub(r"^(?:Replace only s\d+'s|Apply|Add|Switch to)\s+", "", text, flags=re.I)
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return "Initial model" if v.parent is None else "Model variant"
    first = re.split(r"(?<=[.;])\s+", text, maxsplit=1)[0].rstrip(".;")
    first = first[:1].upper() + first[1:]
    return first if len(first) <= 64 else first[:61].rstrip() + "..."


def primary_objective_key(run: Run) -> str:
    """Return the run's primary selection objective key."""
    return run.objective_key


def _format_val(x: float | None) -> str:
    if x is None or not math.isfinite(x):
        return "—"
    if x == 0:
        return "0"
    if abs(x) < 1e-3 or abs(x) >= 1e4:
        return f"{x:.3e}"
    return f"{x:.4g}"


def _format_factor(old: float | None, new: float | None, direction: str) -> str:
    if old is None or new is None or old == 0 or new == 0:
        return ""
    if direction == "lower" and old > 0 and new > 0:
        ratio = old / new
        if ratio >= 1e4:
            return f"{ratio:.2e}x lower error"
        if ratio >= 1.8:
            return f"{ratio:.1f}x lower error" if ratio < 100 else f"{ratio:,.0f}x lower error"
        if ratio <= 0.55:
            inv = 1 / ratio
            return f"{inv:.2e}x higher error" if inv >= 1e4 else f"{inv:.1f}x higher error"
        pct = 100.0 * (new - old) / old
        return f"{pct:+.1f}%"
    if direction == "higher":
        pct = 100.0 * (new - old) / abs(old)
        return f"{pct:+.1f}%"
    return f"{new - old:+.3g}"


# ---------------------------------------------------------------- Mechanism Toggle Matrix


def build_mechanism_matrix(run: Run) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Build a dataset-agnostic Mechanism Toggle Matrix across all admitted versions.

    Returns ``(matrix_df, versions_df, meta)`` where:
    - ``matrix_df``: index = readable mechanism rows, columns = version IDs ordered by
      search order, values in ``{0: absent, 1: present (base), 2: modified equation}``.
    - ``versions_df``: one row per admitted version with id, label, mechanism_label, iteration,
      objective value, parent, programLines, and key metadata.
    - ``meta``: dict with ``categories``[row -> str] and ``hover``[(row, vid) -> str].
    """
    tracking = ap.load_tracking(run)
    mappings = _load_all_mappings(run)
    obj_key = primary_objective_key(run)
    admitted = [v for v in run.ordered if v.admitted]
    if not admitted:
        return pd.DataFrame(), pd.DataFrame(), {}

    # Read exploration_marks if present in the knowledge base
    exp_marks: dict[str, dict] = {}
    if run.kb is not None and "exploration_marks" in run.kb.tables:
        try:
            for row in run.kb.rows("SELECT simulationId, changeKind, fitEffect, lostCause FROM exploration_marks"):
                if row.get("simulationId"):
                    exp_marks[row["simulationId"]] = row
        except Exception:
            pass

    ver_rows = []
    for v in admitted:
        val = run.metric(v.id, obj_key)
        mark = exp_marks.get(v.id, {})
        ver_rows.append(
            {
                "version": v.id,
                "label": v.label,
                "mechanism": version_mechanism_label(run, v.id, tracking, mappings),
                "iteration": (v.iteration + 1) if v.iteration is not None else None,
                "parent": run.versions[v.parent].label if v.parent in run.versions else "root",
                "objective": val,
                "valRmse": run.metric(v.id, "valRmse"),
                "lines": run.metric(v.id, PROGRAM_LINES),
                "changeKind": mark.get("changeKind") or "",
                "fitEffect": mark.get("fitEffect") or "",
            }
        )
    versions_df = pd.DataFrame(ver_rows)
    ids = [v.id for v in admitted]

    # Collect candidate mechanism rows from fine-grained terms in mappings and tracking,
    # falling back to exploration_marks if neither is present.
    state: dict[str, dict[str, int]] = {}
    hover: dict[tuple[str, str], str] = {}
    categories: dict[str, str] = {}

    term_order: list[str] = []
    term_entries: dict[str, dict[str, am.Entry]] = {}
    for vid in ids:
        m = mappings.get(vid)
        if m:
            for e in m.entries:
                tname = e.term
                if tname not in term_entries:
                    term_order.append(tname)
                    term_entries[tname] = {}
                term_entries[tname][vid] = e
                categories.setdefault(tname, e.category)
        elif tracking and vid in tracking.versions:
            for tname in tracking.versions[vid].get("terms") or []:
                if tname not in term_entries:
                    term_order.append(tname)
                    term_entries[tname] = {}
                term_entries[tname].setdefault(vid, am.Entry(term=tname, category=tracking.term_categories.get(tname, "other"), equation=""))
                categories.setdefault(tname, tracking.term_categories.get(tname, "other"))

    for tname in term_order:
        emap = term_entries[tname]
        present_ids = [vid for vid in ids if vid in emap]
        if not present_ids:
            continue
        eqs = [re.sub(r"\s+", " ", emap[vid].equation or "").strip() for vid in present_ids]
        distinct_eqs = list(dict.fromkeys(e for e in eqs if e))
        toggles = 0 < len(present_ids) < len(ids)
        changes_form = len(distinct_eqs) >= 2
        if not toggles and not changes_form:
            continue
        base_eq = distinct_eqs[0] if distinct_eqs else ""
        categories[tname] = categories.get(tname, "other")
        state[tname] = {}
        for vid in ids:
            entry = emap.get(vid)
            if entry is None:
                state[tname][vid] = 0
                hover[(tname, vid)] = f"{tname}: OFF"
            else:
                eq_norm = re.sub(r"\s+", " ", entry.equation or "").strip()
                desc_bit = f" — {entry.description[:120]}" if entry.description else ""
                if changes_form and eq_norm and base_eq and eq_norm != base_eq:
                    state[tname][vid] = 2
                    hover[(tname, vid)] = f"{tname}: MODIFIED{desc_bit}"
                else:
                    state[tname][vid] = 1
                    hover[(tname, vid)] = f"{tname}: ON{desc_bit}"

    if not state and exp_marks:
        kinds = sorted({m.get("changeKind") for m in exp_marks.values() if m.get("changeKind")})
        for kind in kinds:
            row_name = f"Change type: {kind}"
            categories[row_name] = "search move"
            state[row_name] = {vid: (1 if exp_marks.get(vid, {}).get("changeKind") == kind else 0) for vid in ids}
            for vid in ids:
                hover[(row_name, vid)] = f"{row_name} ({'yes' if state[row_name][vid] else 'no'})"

    if len(state) > 14:
        def _score_row(rname: str) -> tuple:
            vals = list(state[rname].values())
            has_mod = 2 in vals
            n_on = sum(1 for x in vals if x > 0)
            balance = abs(n_on - len(ids) / 2.0)
            return (not has_mod, balance)

        keep = sorted(state.keys(), key=_score_row)[:14]
        state = {k: state[k] for k in keep}

    matrix_df = pd.DataFrame({vid: [state[r][vid] for r in state] for vid in ids}, index=list(state.keys()))
    return matrix_df, versions_df, {"hover": hover, "categories": categories}


def mechanism_impact_summary(run: Run) -> str:
    """High-level mathematical exploration summary (mechanism shifts instead of s001->s002 logs)."""
    tracking = ap.load_tracking(run)
    mappings = _load_all_mappings(run)
    obj_key = primary_objective_key(run)
    obj_label = friendly_metric_name(run, obj_key)
    direction = metric_direction(run, obj_key)
    admitted = [v for v in run.ordered if v.admitted and run.metric(v.id, obj_key) is not None]
    if not admitted:
        return "No scored models are recorded yet."

    best_id = run.best()
    first = admitted[0]
    best = run.versions.get(best_id) if best_id else admitted[-1]
    best_val = run.metric(best.id, obj_key) if best else None
    first_val = run.metric(first.id, obj_key)

    # Identify major jumps along the search (parent -> child with big improvement) and dead-end/flat ideas
    jumps = []
    flat_or_worse = []
    for v in admitted[1:]:
        p = run.versions.get(v.parent or "")
        if p is None:
            continue
        pv, cv = run.metric(p.id, obj_key), run.metric(v.id, obj_key)
        if pv is None or cv is None:
            continue
        improved = (cv < pv) if direction == "lower" else (cv > pv)
        rel = abs(cv - pv) / max(abs(pv), 1e-12)
        mech_shift = _diff_summary_sentence(run, v.id, p.id, mappings, tracking)
        if improved and rel >= 0.05:
            jumps.append((rel, pv, cv, v, p, mech_shift))
        elif not improved or rel < 0.01:
            flat_or_worse.append((rel, pv, cv, v, p, mech_shift))

    lines = []
    # Headline high-level synthesis
    if best and first and best.id != first.id:
        factor = _format_factor(first_val, best_val, direction)
        lines.append(
            f"**Highest-agreement model ({best.label}):** {version_mechanism_label(run, best.id, tracking, mappings)} "
            f"reaches **{obj_label} = {_format_val(best_val)}** (from {_format_val(first_val)} initially; **{factor}**)."
        )
    elif best:
        lines.append(f"**Current model ({best.label}):** {version_mechanism_label(run, best.id, tracking, mappings)} (**{obj_label} = {_format_val(best_val)}**).")

    if jumps:
        jumps.sort(key=lambda x: -x[0])
        bullets = []
        for _, pv, cv, v, p, shift in jumps[:4]:
            gain = _format_factor(pv, cv, direction)
            bullets.append(f"- **{shift}** ({_format_val(pv)} -> {_format_val(cv)}, {gain}; `{v.label}`)")
        lines.append("**Key mathematical shifts that improved data agreement:**\n" + "\n".join(bullets))

    rejected = rejected_attempts(run, limit=3, text_chars=120)
    discarded_bullets = []
    for _, pv, cv, v, _, shift in flat_or_worse[:3]:
        verdict = "no gain" if abs(cv - pv) / max(abs(pv), 1e-12) < 0.01 else "worsened error"
        discarded_bullets.append(f"- {shift} ({verdict}: {_format_val(pv)} -> {_format_val(cv)}; `{v.label}`)")
    for r in rejected[:2]:
        reason = r["reason"]
        if "SyntaxError" in reason or "Traceback" in reason or "<_simulation>" in reason:
            reason = "candidate code failed to compile"
        discarded_bullets.append(f"- Rejected attempt (`{r['label']}`): {r['tried']} (reason: {reason})")
    if discarded_bullets:
        lines.append("**Directions explored with no gain or rejected:**\n" + "\n".join(discarded_bullets))

    return "\n\n".join(lines)


def _diff_summary_sentence(run: Run, vid_a: str, vid_b: str, mappings: dict[str, am.Mapping] | None = None, tracking: ap.Tracking | None = None) -> str:
    """Plain-English 1-sentence summary of what changed mathematically between B and A."""
    mappings = mappings if mappings is not None else _load_all_mappings(run)
    ma, mb = mappings.get(vid_a), mappings.get(vid_b)
    if ma and mb:
        ea = {e.term: e for e in ma.entries}
        eb = {e.term: e for e in mb.entries}
        added = [t for t in ea if t not in eb]
        removed = [t for t in eb if t not in ea]
        changed = [
            t
            for t in ea
            if t in eb and re.sub(r"\s+", " ", ea[t].equation) != re.sub(r"\s+", " ", eb[t].equation)
        ]
        bits = []
        if added:
            bits.append("added " + ", ".join(added[:3]))
        if removed:
            bits.append("removed " + ", ".join(removed[:3]))
        if changed:
            bits.append("reformulated " + ", ".join(changed[:3]))
        if bits:
            return bits[0][:1].upper() + bits[0][1:] + ("; " + "; ".join(bits[1:]) if len(bits) > 1 else "")
    return version_mechanism_label(run, vid_a, tracking, mappings)


# ---------------------------------------------------------------- Fixed parameter influence plot


def parameter_influence_view(run: Run, selected_a: str | None = None):
    """Fixed parallel-coordinates plot: readable parameter names, auto-log metric axis & colorbar."""
    mo = _mo()
    tracking = ap.load_tracking(run)
    if tracking is None or not tracking.parameters:
        return None
    obj_key = primary_objective_key(run)
    obj_label = friendly_metric_name(run, obj_key)
    versions = [v for v in run.ordered if v.admitted and v.id in tracking.versions and run.metric(v.id, obj_key) is not None]
    if len(versions) < 2:
        return None

    # Only keep parameters that actually vary (or are present in at least 2 versions)
    ids = [v.id for v in versions]
    varying_params = []
    for p in tracking.parameters:
        vals = [ap._value(tracking.versions[vid]["parameters"].get(p["name"])) for vid in ids]
        present = [x for x in vals if x is not None]
        if present and (len(set(present)) > 1 or len(present) < len(ids)):
            varying_params.append((p, vals))
    if not varying_params:
        return mo.md("_Tracked physical constants stayed fixed across all versions of this run (changes were purely structural)._")

    selected = run.resolve(selected_a) if selected_a else None
    versions.sort(key=lambda v: v.id == selected)
    ids = [v.id for v in versions]

    dims = []
    for p, _ in varying_params[:7]:
        vals = [ap._value(tracking.versions[vid]["parameters"].get(p["name"])) for vid in ids]
        dim = ap._parameter_dimension(friendly_param_name(p["name"], p.get("unit", "")), "", vals)
        dims.append(dim)

    obj_vals = [float(run.metric(vid, obj_key)) for vid in ids]
    use_log = all(x > 0 for x in obj_vals) and (max(obj_vals) / min(obj_vals) > 30)
    plot_vals = [math.log10(x) for x in obj_vals] if use_log else obj_vals
    low, high = min(plot_vals), max(plot_vals)
    span = (high - low) or 1.0
    ticks_m = [low + span * k / 3 for k in range(4)]
    ticktext_m = [_format_val(10**t if use_log else t) for t in ticks_m]
    dims.append(
        {
            "label": f"{obj_label[:22]}" + (" (log)" if use_log else ""),
            "values": plot_vals,
            "range": [low, high] if high > low else [low - 0.5, high + 0.5],
            "tickvals": ticks_m,
            "ticktext": ticktext_m,
        }
    )

    higher_better = metric_direction(run, obj_key) == "higher"
    top = 0.85
    scale = [[0.0, "#08306b"], [0.3, "#2171b5"], [0.6, "#4292c6"], [0.85, "#9ecae1"], [0.9, "#9ecae1"], [0.9, "#d97706"], [1.0, "#d97706"]]

    def _shade(x: float) -> float:
        if high == low:
            return top / 2
        frac = (x - low) / (high - low)
        return top * ((1 - frac) if higher_better else frac)

    colors = [1.0 if vid == selected else _shade(x) for vid, x in zip(ids, plot_vals)]
    cb_ticks = [0.0, top / 2, top]
    cb_vals = [(high - t / top * (high - low)) if higher_better else (low + t / top * (high - low)) for t in cb_ticks]
    cb_text = [_format_val(10**x if use_log else x) for x in cb_vals]
    if selected in ids:
        cb_ticks.append(0.95)
        cb_text.append(run.versions[selected].label)

    fig = go.Figure(
        go.Parcoords(
            dimensions=dims,
            line={
                "color": colors,
                "colorscale": scale,
                "cmin": 0,
                "cmax": 1,
                "showscale": True,
                "colorbar": {"title": {"text": "darker = better", "side": "right"}, "tickvals": cb_ticks, "ticktext": cb_text, "thickness": 12, "len": 0.82},
            },
            labelangle=-18,
            labelside="top",
            tickfont={"size": 10},
            labelfont={"size": 11},
        )
    )
    fig.update_layout(template="plotly_white", height=390, margin={"l": 70, "r": 100, "t": 95, "b": 25})
    note = f"Parameters that varied across {len(ids)} models vs. **{obj_label}**" + (" (log-scaled)" if use_log else "") + (f". Orange line: **{run.versions[selected].label}**." if selected in ids else ".")
    return mo.vstack([mo.md(note), mo.as_html(fig)], gap=0.2)


# ---------------------------------------------------------------- Visual & Quantitative Agreement (incl. rollouts/*.npz)


def find_rollout_npz(run: Run, version_id: str) -> Path | None:
    """Locate an eval-time scored rollout NPZ written by AutoSim (rollouts/<id>@<attempt>.npz or <id>.npz)."""
    return run.rollout_npz_path(version_id)


def _read_npz_field_names(z, fallback_fields: list[str] | None = None) -> list[str] | None:
    """Read field_names safely without enabling pickle on object arrays; fall back to KB dataset fieldNames."""
    if "field_names" in z:
        try:
            raw = z["field_names"]
            if getattr(raw, "dtype", None) is not None and raw.dtype.kind in ("U", "S"):
                names = [str(x) for x in raw.tolist() if str(x)]
                if names:
                    return names
        except ValueError:
            pass
    if fallback_fields:
        return [str(x) for x in fallback_fields]
    return None


def _squeeze_singleton_spatial(arr: np.ndarray) -> np.ndarray:
    """Collapse degenerate spatial axes (e.g. [T, 1, 1, F] or [T, 1, F]) to [T, F] for time-series plots."""
    if arr.ndim == 1:
        return arr.reshape(arr.shape[0], 1)
    if arr.ndim >= 3 and math.prod(arr.shape[1:-1]) == 1:
        return arr.reshape(arr.shape[0], arr.shape[-1])
    return arr


def _safe_max_abs(arr: np.ndarray) -> float:
    finite = arr[np.isfinite(arr)]
    return float(np.max(np.abs(finite))) if finite.size else 0.0


def _safe_minmax(arrs: list[np.ndarray]) -> tuple[float, float]:
    chunks = [a[np.isfinite(a)] for a in arrs]
    chunks = [c for c in chunks if c.size]
    if not chunks:
        return 0.0, 1.0
    lo = min(float(np.min(c)) for c in chunks)
    hi = max(float(np.max(c)) for c in chunks)
    return (lo, hi) if hi > lo else (lo - 0.5, hi + 0.5)


def inspect_rollout_npz(run: Run, version_id: str) -> dict | None:
    """Return sample count, step count, channel names, and spatial rank of a version's staged rollout NPZ."""
    path = find_rollout_npz(run, version_id)
    if path is None:
        return None
    v = run.versions.get(version_id)
    fallback_fields = run.dataset_field_names(v.dataset if v else None)
    try:
        with np.load(path, allow_pickle=False) as z:
            sample_indices = sorted(
                int(k.split("_", 1)[1])
                for k in z.files
                if k.startswith("truth_") and k.split("_", 1)[1].isdigit() and f"pred_{k.split('_', 1)[1]}" in z
            )
            if not sample_indices:
                return None
            first = sample_indices[0]
            truth = _squeeze_singleton_spatial(z[f"truth_{first}"])
            pred = _squeeze_singleton_spatial(z[f"pred_{first}"])
            n_steps = int(min(truth.shape[0], pred.shape[0])) if truth.ndim >= 1 and pred.ndim >= 1 else 0
            if n_steps == 0:
                return None
            n_channels = int(truth.shape[-1]) if truth.ndim >= 2 else 1
            fnames = _read_npz_field_names(z, fallback_fields)
            if not fnames or len(fnames) < n_channels:
                base = list(fnames or [])
                fnames = [base[i] if i < len(base) else f"Channel {i}" for i in range(n_channels)]
            else:
                fnames = fnames[:n_channels]
            frame_dtype = str(z["frame_dtype"]) if "frame_dtype" in z else "float16"
            return {
                "path": path,
                "samples": sample_indices,
                "n_samples": len(sample_indices),
                "n_steps": n_steps,
                "n_channels": n_channels,
                "field_names": fnames,
                "ndim": int(truth.ndim),
                "frame_dtype": frame_dtype,
            }
    except Exception:
        return None


def _load_npz_case(path: Path, case: int = 0, fallback_fields: list[str] | None = None) -> dict | None:
    try:
        with np.load(path, allow_pickle=False) as z:
            tk, pk = f"truth_{case}", f"pred_{case}"
            if tk not in z or pk not in z:
                return None
            fields = _read_npz_field_names(z, fallback_fields)
            err_vmax_c = None
            if "error_vmax_c" in z:
                try:
                    arr = np.asarray(z["error_vmax_c"], dtype=np.float64).reshape(-1)
                    if arr.size:
                        err_vmax_c = [float(x) for x in arr]
                except Exception:
                    err_vmax_c = None
            return {
                "truth": np.asarray(z[tk], dtype=np.float32),
                "pred": np.asarray(z[pk], dtype=np.float32),
                "field_names": fields,
                "frame_dtype": str(z["frame_dtype"]) if "frame_dtype" in z else "float16",
                "error_vmax_c": err_vmax_c,
            }
    except Exception:
        return None


def rollout_npz_figure(
    run: Run, vid_a: str, vid_b: str | None, case: int = 0, step: int = -1,
    channel: int = 0, *, case_b: int | None = None,
) -> go.Figure | None:
    """Dataset-agnostic interactive Plotly comparison (Observed | Model A | Model B | Signed Residual) from rollouts/*.npz."""
    pa = find_rollout_npz(run, vid_a)
    if pa is None:
        return None
    va = run.versions.get(vid_a)
    fallback_fields = run.dataset_field_names(va.dataset if va else None)
    da = _load_npz_case(pa, case, fallback_fields=fallback_fields)
    if da is None:
        return None
    pb = find_rollout_npz(run, vid_b) if vid_b else None
    vb = run.versions.get(vid_b) if vid_b else None
    db = _load_npz_case(pb, case if case_b is None else case_b, fallback_fields=run.dataset_field_names(vb.dataset if vb else None)) if pb else None
    if db is not None and not np.array_equal(da["truth"], db["truth"]):
        db = None

    truth = _squeeze_singleton_spatial(da["truth"])
    pred_a = _squeeze_singleton_spatial(da["pred"])
    if db is not None:
        db = {**db, "pred": _squeeze_singleton_spatial(db["pred"])}
    if truth.ndim == 5:
        # 3D spatial grid [T, D, H, W, F]: show the mid-depth slice.
        mid = truth.shape[1] // 2
        truth = truth[:, mid]
        pred_a = pred_a[:, mid]
        if db is not None and db["pred"].ndim == 5:
            db = {**db, "pred": db["pred"][:, mid]}
    t_len = min(len(truth), len(pred_a))
    if t_len == 0:
        return None
    idx = (t_len - 1) if step < 0 else min(max(step, 0), t_len - 1)
    n_ch = truth.shape[-1] if truth.ndim >= 2 else 1
    fnames = da["field_names"] or [f"Channel {i}" for i in range(n_ch)]
    if len(fnames) < n_ch:
        fnames = [fnames[i] if i < len(fnames) else f"Channel {i}" for i in range(n_ch)]
    ch = min(max(channel, 0), len(fnames) - 1)
    ch_name = fnames[ch]

    if truth.ndim == 4:
        t_img = truth[idx, :, :, ch]
        a_img = pred_a[idx, :, :, ch]
        res_img = a_img - t_img
        panels = [("Observed", t_img), (f"Model A ({run.versions[vid_a].label})", a_img)]
        if db is not None and len(db["pred"]) > idx:
            b_img = db["pred"][idx, :, :, ch]
            panels.append((f"Model B ({run.versions[vid_b].label})", b_img))
            all_vals = [t_img, a_img, b_img]
            res_scale = max(_safe_max_abs(res_img), _safe_max_abs(b_img - t_img), 1e-12)
        else:
            all_vals = [t_img, a_img]
            res_scale = max(_safe_max_abs(res_img), 1e-12)
        if da.get("error_vmax_c") and ch < len(da["error_vmax_c"]):
            carried = da["error_vmax_c"][ch]
            if math.isfinite(carried) and carried > 0:
                res_scale = max(res_scale, carried)
        vmin, vmax = _safe_minmax(all_vals)
        n_cols = len(panels) + 1
        titles = [t for t, _ in panels] + [f"Model A - Observed (±{res_scale:.2g})"]
        fig = make_subplots(rows=1, cols=n_cols, subplot_titles=titles, horizontal_spacing=0.04)
        for col, (_, img) in enumerate(panels, start=1):
            fig.add_trace(
                go.Heatmap(z=img, zmin=vmin, zmax=vmax, colorscale="Viridis", showscale=(col == len(panels)), colorbar={"title": ch_name, "x": (len(panels) / n_cols) - 0.01, "thickness": 10} if col == len(panels) else None),
                row=1, col=col,
            )
        fig.add_trace(
            go.Heatmap(z=res_img, zmin=-res_scale, zmax=res_scale, colorscale="RdBu_r", showscale=True, colorbar={"title": "residual", "x": 1.01, "thickness": 10}),
            row=1, col=n_cols,
        )
        fig.update_xaxes(showticklabels=False, fixedrange=True)
        fig.update_yaxes(showticklabels=False, scaleanchor="x", fixedrange=True)
        fig.update_layout(
            template="plotly_white", height=340, margin={"l": 12, "r": 60, "t": 46, "b": 12},
            meta={"includes_model_b": len(panels) == 3, "frame_dtype": da["frame_dtype"]},
            title={"text": f"Sample {case + 1} · {ch_name} · step +{idx + 1}/{t_len} (stored {da['frame_dtype']} preview)", "font": {"size": 12}},
        )
        return fig

    if truth.ndim in (2, 3):
        fig = make_subplots(rows=1, cols=2, subplot_titles=(f"{ch_name}: Observed vs. Predicted", f"{ch_name}: Signed Residual"), horizontal_spacing=0.08)
        if truth.ndim == 3:
            x = list(range(truth.shape[1]))
            y_t, y_a = truth[idx, :, ch].tolist(), pred_a[idx, :, ch].tolist()
            xlabel = "Spatial index"
            title_text = f"Sample {case + 1} · {ch_name} · step +{idx + 1}/{t_len} (stored {da['frame_dtype']} preview)"
        else:
            x = list(range(1, t_len + 1))
            y_t, y_a = truth[:t_len, ch].tolist(), pred_a[:t_len, ch].tolist()
            xlabel = "Forecast step"
            title_text = f"Sample {case + 1} · {ch_name} · steps 1–{t_len} (stored {da['frame_dtype']} preview)"
        fig.add_scatter(x=x, y=y_t, mode="lines", line={"color": "#102a43", "width": 2.2}, name="Observed", row=1, col=1)
        fig.add_scatter(x=x, y=y_a, mode="lines", line={"color": "#d97706", "width": 2.0}, name=f"Model A ({run.versions[vid_a].label})", row=1, col=1)
        res_a = [a - t for a, t in zip(y_a, y_t)]
        fig.add_scatter(x=x, y=res_a, mode="lines", line={"color": "#d97706", "width": 2.0}, name=f"{run.versions[vid_a].label} - Observed", row=1, col=2)
        if db is not None and (truth.ndim == 2 or len(db["pred"]) > idx):
            y_b = db["pred"][idx, :, ch].tolist() if truth.ndim == 3 else db["pred"][:t_len, ch].tolist()
            fig.add_scatter(x=x, y=y_b, mode="lines", line={"color": "#2a78d6", "width": 1.6, "dash": "dash"}, name=f"Model B ({run.versions[vid_b].label})", row=1, col=1)
            fig.add_scatter(x=x, y=[b - t for b, t in zip(y_b, y_t)], mode="lines", line={"color": "#2a78d6", "width": 1.5, "dash": "dash"}, name=f"{run.versions[vid_b].label} - Observed", row=1, col=2)
        fig.add_hline(y=0, row=1, col=2, line_dash="dot", line_color="#94a3b8", line_width=1)
        fig.update_xaxes(title_text=xlabel, fixedrange=True)
        fig.update_yaxes(fixedrange=True)
        fig.update_layout(
            template="plotly_white", height=340, margin={"l": 50, "r": 16, "t": 46, "b": 42},
            legend={"orientation": "h", "y": -0.22},
            meta={"includes_model_b": db is not None, "frame_dtype": da["frame_dtype"]},
            title={"text": title_text, "font": {"size": 12}},
        )
        return fig
    return None


def case_key(clip: Clip) -> str:
    """A stable identity of a validation case across versions: the recorded case id with its
    recorded label (both must agree), the id alone when the loader made the label, else the label."""
    if clip.case_id:
        return clip.case_id if clip.generated_label else f"{clip.case_id}|{clip.label}"
    return f"label|{clip.label}"


def same_case(key: str | None, other: str | None) -> bool:
    """Whether two case keys name one case: equal keys, or the same case id where at least one
    side has only the id (its label was made by the loader). Two recorded labels must agree."""
    if key is None or other is None:
        return False
    if key == other:
        return True
    if key.startswith("label|") or other.startswith("label|"):
        return False
    id_a, _, label_a = key.partition("|")
    id_b, _, label_b = other.partition("|")
    return id_a == id_b and not (label_a and label_b)


def clip_for_case(version: Version | None, key: str | None) -> Clip | None:
    """The clip of ``version`` for the case ``key``, or None when that version recorded no such case
    (never another case in its place)."""
    if version is None or key is None:
        return None
    return next((c for c in version.clips if case_key(c) == key), None) or next((c for c in version.clips if same_case(case_key(c), key)), None)


def case_choices(run: Run, vid_a: str | None, vid_b: str | None) -> dict[str, str]:
    """Validation cases of Model A and Model B aligned by case identity: label -> case key, A's
    cases first in their order, then B's other cases. A case only one model recorded says so."""
    va = run.versions.get(vid_a) if vid_a else None
    vb = run.versions.get(vid_b) if vid_b and vid_b != vid_a else None
    out: dict[str, str] = {}
    if va is None:
        return out
    for clip in [*va.clips, *(vb.clips if vb else [])]:
        key = case_key(clip)
        if any(same_case(key, k) for k in out.values()):
            continue
        # Prefer the recorded label of either model, so a swap keeps the same key.
        recorded = next((c for c in (clip_for_case(va, key), clip_for_case(vb, key)) if c is not None and not c.generated_label), clip)
        key = case_key(recorded)
        label = recorded.label[:60] + ("…" if len(recorded.label) > 60 else "")
        if vb is not None and clip_for_case(vb, key) is None:
            label += f" (only Model A, {va.label})"
        elif vb is not None and clip_for_case(va, key) is None:
            label += f" (only Model B, {vb.label})"
        while label in out:
            label += f" [{clip.case_id or len(out) + 1}]"
        out[label] = key
    return out


def clip_state_key(run: Run, vid_a: str | None, vid_b: str | None, key: str) -> str:
    """The browser-session key of the clip time of one case: the same for A/B swapped and for any
    pair of the same run, datasets and case, different otherwise. A hash, so no run, dataset or
    path name is written into the browser's storage."""
    datasets = sorted({run.versions[v].dataset for v in (vid_a, vid_b) if v in run.versions})
    if not key.startswith("label|"):
        case_id, _, label = key.partition("|")
        recorded_keys = {
            case_key(clip)
            for version in run.versions.values() if version.dataset in datasets
            for clip in version.clips if clip.case_id == case_id and not clip.generated_label
        }
        if len(recorded_keys) == 1 and not label:
            key = next(iter(recorded_keys))
    raw = json.dumps([run.key, str(run.root), datasets, key])
    return "autosim-clip-time:" + hashlib.sha256(raw.encode()).hexdigest()[:24]


def unified_agreement_view(
    run: Run, vid_a: str, vid_b: str | None, case_idx: int = 0, case: str | None = None,
    *, step: int = -1, channel: int = 0,
):
    """Show visual agreement (rollouts NPZ, synchronized clips, or stills) AND per-lead error curve
    together. ``case`` is a case key (``case_key``); without it, the ``case_idx``-th case of Model A."""
    mo = _mo()
    va = run.versions[vid_a]
    vb = run.versions.get(vid_b) if vid_b and vid_b != vid_a else None
    items = []
    if case is None and va.clips:
        case = case_key(va.clips[min(case_idx, len(va.clips) - 1)])
    clip_a, clip_b = clip_for_case(va, case), clip_for_case(vb, case)

    def _has(path) -> bool:
        return path is not None and path.is_file()

    # 1. Visual agreement: prefer live rollouts/*.npz if present, else MP4 clips, else still PNGs
    npz_fig = None
    if clip_a is not None or case is None:
        npz_fig = rollout_npz_figure(
            run, vid_a, vb.id if vb and (clip_b is not None or case is None) else None,
            case=va.clips.index(clip_a) if clip_a else case_idx,
            step=step,
            channel=channel,
            case_b=vb.clips.index(clip_b) if clip_b else None,
        )
    player = None
    if npz_fig is None and (_has(clip_a and clip_a.video) or _has(clip_b and clip_b.video)):
        entries = [(f"Model A ({va.label})", clip_a.video if clip_a else None)]
        if vb is not None:
            entries.append((f"Model B ({vb.label})", clip_b.video if clip_b else None))
        player = av.synced_clips_page(entries, (clip_a or clip_b).label, state_key=clip_state_key(run, vid_a, vb.id if vb else None, case))
    if npz_fig is not None:
        items.append(mo.ui.plotly(npz_fig, config=av.SCATTER_CONFIG))
        if npz_fig.layout.meta.get("frame_dtype") == "float16":
            items.append(mo.md(
                "<small>Preview frames are stored at float16 for compact replay; per-step error curves below use the scorer's exact float64/float32 values.</small>"
            ))
        if vb is not None and not npz_fig.layout.meta["includes_model_b"]:
            items.append(mo.md(f"_No stored array with matching observations is available for Model B ({vb.label})._"))
    elif player is not None:
        items.append(player)
        items.append(mo.md(
            "<small>Clip time uses playback seconds. Forecast lead is shown in the error plot when available. "
            "Each clip was rendered on its own, so its embedded axes and colour scales can differ between "
            "Model A and Model B. The error plot uses a shared axis.</small>"
        ))
    elif _has(clip_a and clip_a.preview) or _has(clip_b and clip_b.preview):
        imgs = []
        for tag, v, clip in (("A", va, clip_a), ("B", vb, clip_b)):
            if v is None:
                continue
            if clip is not None and _has(clip.preview):
                imgs.append(mo.vstack([mo.md(f"**Model {tag} ({v.label})** — {clip.label[:90]}"), mo.image(clip.preview, width="100%")]))
            else:
                imgs.append(mo.md(f"**Model {tag} ({v.label})**: no image of this case is recorded."))
        items.append(mo.hstack(imgs, widths="equal", gap=1))
    elif va.clips or (vb is not None and vb.clips):
        items.append(mo.md("_No clip or image file of this case is available in this run copy._"))
    else:
        items.append(mo.md("_No rollout animation or forecast array is stored in this run copy._"))

    # 2. Simultaneous quantitative per-lead error curve (auto-log when values span >20x, compact legend)
    curves_a = step_curves(run, vid_a)
    if curves_a:
        curves_b = step_curves(run, vb.id) if vb else {}
        fig = go.Figure()
        all_pos = []
        # Show up to 3 cases cleanly so multi-case runs never clip the legend
        case_items = list(curves_a.items())[:3]
        palette = ("#d97706", "#0b7f93", "#7b3fb8")
        for idx_c, (cname, vals) in enumerate(case_items):
            short_c = cname.split("(")[0].split(":")[0].strip()[:26]
            all_pos.extend(v for v in vals if isinstance(v, (int, float)) and math.isfinite(v) and v > 0)
            fig.add_scatter(
                x=list(range(1, len(vals) + 1)), y=vals, mode="lines+markers",
                marker={"size": 4}, line={"color": palette[idx_c % len(palette)], "width": 2},
                name=f"{va.label}: {short_c}",
            )
            if cname in curves_b:
                bvals = curves_b[cname]
                all_pos.extend(v for v in bvals if isinstance(v, (int, float)) and math.isfinite(v) and v > 0)
                fig.add_scatter(
                    x=list(range(1, len(bvals) + 1)), y=bvals, mode="lines",
                    line={"color": "#2a78d6", "width": 1.6, "dash": "dash"},
                    name=f"{vb.label}: {short_c}",
                )
        refs = references(run, vid_a)
        pers = next((r for r in refs if "persistence" in r.key.lower() and r.value > 0), None)
        if pers is not None:
            all_pos.append(pers.value)
            fig.add_hline(y=pers.value, line_dash="dot", line_color="#b42318", line_width=1.2, annotation_text=f"Persistence ({_format_val(pers.value)})", annotation_position="top right", annotation_font={"size": 10, "color": "#b42318"})
        use_log = bool(all_pos) and (max(all_pos) / min(all_pos) > 20)
        unit = next((c.error_unit for c in va.clips if c.error_unit), "")
        fig.update_layout(
            template="plotly_white",
            height=300,
            margin={"l": 60, "r": 16, "t": 18, "b": 60},
            xaxis={"title": "Forecast step", "fixedrange": True},
            yaxis={"title": f"Error{f' ({unit})' if unit else ''}" + (" (log)" if use_log else ""), "type": "log" if use_log else "linear", "fixedrange": True},
            legend={"orientation": "h", "y": -0.25, "font": {"size": 11}},
            dragmode=False,
        )
        items.append(mo.md("#### Quantitative error over forecast horizon"))
        items.append(mo.ui.plotly(fig, config=av.SCATTER_CONFIG))

    # 3. Diagnostic Evidence & Limits cards (cleaned of mid-word [cut] artifacts and code plumbing)
    e = va.explanation or {}
    cards = []
    for key, title in (("evidence", "Where it agrees & quantitative evidence"), ("limits", "Known limits & residual failure modes")):
        txt = clean_text(e.get(key) or "").strip()
        if txt:
            txt = re.sub(r"\s*\[cut\]\s*$", "...", txt)
            cards.append(f'<div class="v2-card"><h4>{title}</h4>{mo.md(txt).text}</div>')
    if cards:
        items.append(mo.Html(f'<div class="v2-card-grid">{"".join(cards)}</div>'))

    return mo.vstack(items, gap=0.6)


# ---------------------------------------------------------------- Central Search Lineage Tree Navigation


def lineage_nav_tree_figure(
    run: Run,
    selected_a: str | None = None,
    selected_b: str | None = None,
    click_target: str = "a",
    tracking: ap.Tracking | None = None,
    mappings: dict[str, am.Mapping] | None = None,
) -> tuple[go.Figure, list[str], int]:
    """Build the central half-page Search Lineage Tree highlighting Model A (orange) and Model B (blue)."""
    from .tree import tree_positions

    tracking = tracking if tracking is not None else ap.load_tracking(run)
    mappings = mappings if mappings is not None else _load_all_mappings(run)
    obj_key = primary_objective_key(run)
    obj_label = friendly_metric_name(run, obj_key)
    direction = metric_direction(run, obj_key)
    best_id = run.best()

    order = [v.id for v in run.ordered]
    parents = {vid: run.versions[vid].parent for vid in order}
    placed = tree_positions(order, parents, wrap=6)
    path_a = {selected_a, *run.ancestors(selected_a)} if selected_a else set()
    path_b = {selected_b, *run.ancestors(selected_b)} if selected_b else set()

    def _connectors(pairs: list[tuple[str, str]]) -> tuple[list, list]:
        xs, ys = [], []
        for up, child in pairs:
            (x0, y0), (x1, y1) = placed[up], placed[child]
            ym = (y0 + y1) / 2
            xs += [x0, x0, x1, x1, None]
            ys += [y0, ym, ym, y1, None]
        return xs, ys

    links = [(p, c) for c, p in parents.items() if p in placed]
    all_links = _connectors(links)
    a_links = _connectors([(p, c) for p, c in links if p in path_a and c in path_a])
    b_links = _connectors([(p, c) for p, c in links if p in path_b and c in path_b])

    ncols = (max(p[0] for p in placed.values()) + 1) if placed else 1
    nrows = (max(p[1] for p in placed.values()) + 1) if placed else 1
    base_size = int(max(22, min(32, 340 / max(ncols + 2, 5))))

    # Subtle quality tinting for non-selected admitted versions based on primary objective rank
    scored = [run.metric(vid, obj_key) for vid in order if run.versions[vid].admitted and run.metric(vid, obj_key) is not None]
    med_score = float(np.median(scored)) if scored else None

    fills, border_colors, border_widths, sizes, labels, hovers = [], [], [], [], [], []
    click_hint = "Click to set as Model B (Compare)" if click_target == "b" else "Click to set as Model A (Focus)"

    for vid in order:
        v = run.versions[vid]
        val = run.metric(vid, obj_key)
        p_val = run.metric(v.parent, obj_key) if v.parent in run.versions else None
        gain = _format_factor(p_val, val, direction) if (p_val is not None and val is not None) else ""
        mech = version_mechanism_label(run, vid, tracking, mappings) if v.admitted else "Rejected attempt"
        tags = []
        if vid == selected_a:
            tags.append("Model A")
        if vid == selected_b:
            tags.append("Model B")
        if vid == best_id:
            tags.append("Best")
        tag_str = f" ({' · '.join(tags)})" if tags else ("" if v.admitted else " (rejected)")

        if not v.admitted:
            fills.append("#f8fafc")
            border_colors.append("#94a3b8")
            border_widths.append(1.2)
            sizes.append(max(18, base_size - 6))
            labels.append("×")
            reason = clean_text(v.evaluator_message or v.details.get("deadEnd") or v.details.get("reason") or v.summary or "failed checks")
            if "SyntaxError" in reason or "<_simulation>" in reason:
                reason = "candidate code failed to compile"
            hovers.append(f"<b>{v.label}</b> (rejected)<br>{_html.escape(reason[:120])}<br><i>Not selectable as A or B</i>")
        else:
            short_num = v.label
            if len(short_num) > 4:
                short_num = v.short[:4]
            labels.append(short_num)
            if vid == selected_a:
                fills.append("#fef3c7")
                border_colors.append("#d97706")
                border_widths.append(3.5)
                sizes.append(base_size + 6)
            elif vid == selected_b:
                fills.append("#dbeafe")
                border_colors.append("#2a78d6")
                border_widths.append(3.5)
                sizes.append(base_size + 4)
            else:
                good = False
                if med_score is not None and val is not None:
                    good = (val <= med_score) if direction == "lower" else (val >= med_score)
                fills.append("#dcfce7" if good else "#e2e8f0")
                border_colors.append("#15803d" if vid == best_id else "#475569")
                border_widths.append(2.2 if vid == best_id else 1.2)
                sizes.append(base_size + (2 if vid == best_id else 0))
            tip = f"<b>{v.label}</b>{tag_str}<br>{_html.escape(mech)}"
            if val is not None:
                tip += f"<br>{_html.escape(obj_label)}: {_format_val(val)}" + (f" ({_html.escape(gain)} vs {run.versions[v.parent].label})" if gain and v.parent in run.versions else "")
            tip += f"<br><i>{click_hint}</i>"
            hovers.append(tip)

    fig = go.Figure()
    fig.add_scatter(x=all_links[0], y=all_links[1], mode="lines", line={"color": "#cbd5e1", "width": 1.4}, hoverinfo="skip", showlegend=False)
    fig.add_scatter(x=b_links[0], y=b_links[1], mode="lines", line={"color": "#2a78d6", "width": 2.0, "dash": "dot"}, hoverinfo="skip", showlegend=False)
    fig.add_scatter(x=a_links[0], y=a_links[1], mode="lines", line={"color": "#d97706", "width": 2.6}, hoverinfo="skip", showlegend=False)
    fig.add_scatter(
        x=[placed[v][0] for v in order],
        y=[placed[v][1] for v in order],
        mode="markers+text",
        text=labels,
        textposition="middle center",
        textfont={"size": 10 if base_size >= 24 else 9, "color": "#102a43"},
        hovertext=hovers,
        hoverinfo="text",
        marker={
            "size": sizes,
            "color": fills,
            "line": {"color": border_colors, "width": border_widths},
        },
        selected={"marker": {"opacity": 1}},
        unselected={"marker": {"opacity": 1}},
        showlegend=False,
        meta=order,
    )
    node_curve = len(fig.data) - 1

    # Crisp badge annotations for A, B, and Best star
    annotations = []
    for vid, badge_txt, bg, xshift, yshift in (
        (selected_a, "A", "#d97706", -18, 16),
        (selected_b, "B", "#2a78d6", -18, 16),
        (best_id, "★", "#b45309", 18, 16),
    ):
        if vid and vid in placed:
            px_, py_ = placed[vid]
            annotations.append(
                {
                    "x": px_,
                    "y": py_,
                    "text": f"<b>{badge_txt}</b>",
                    "showarrow": False,
                    "xshift": xshift,
                    "yshift": yshift,
                    "font": {"size": 10, "color": "#ffffff" if badge_txt in ("A", "B") else "#b45309"},
                    "bgcolor": bg if badge_txt in ("A", "B") else "rgba(255,255,255,0.85)",
                    "borderpad": 2,
                }
            )

    height = int(min(max(nrows * 54 + 56, 250), 390))
    xs_all = [p[0] for p in placed.values()] if placed else [0]
    x_min, x_max = min(xs_all), max(xs_all)
    x_pad = max(0.85, (x_max - x_min) * 0.22 + 0.65)
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin={"l": 8, "r": 8, "t": 16, "b": 12},
        clickmode="event+select",
        dragmode=False,
        hovermode="closest",
        annotations=annotations,
    )
    fig.update_xaxes(visible=False, range=[x_min - x_pad, x_max + x_pad], fixedrange=True)
    fig.update_yaxes(visible=False, range=[nrows - 0.35, -0.65], fixedrange=True)
    return fig, order, node_curve


def lineage_nav_tree(
    run: Run,
    selected_a: str | None = None,
    selected_b: str | None = None,
    click_target: str = "a",
    on_select=None,
    tracking: ap.Tracking | None = None,
    mappings: dict[str, am.Mapping] | None = None,
):
    """Interactive Marimo Plotly Search Lineage Tree calling ``on_select(version_id)`` on click."""
    mo = _mo()
    fig, order, node_curve = lineage_nav_tree_figure(
        run, selected_a=selected_a, selected_b=selected_b, click_target=click_target, tracking=tracking, mappings=mappings
    )

    def _clicked(points):
        for pt in points or []:
            if pt.get("curveNumber") == node_curve and pt.get("pointIndex") is not None and on_select is not None:
                idx = pt["pointIndex"]
                if isinstance(idx, int) and 0 <= idx < len(order):
                    on_select(order[idx])
                    return

    return mo.ui.plotly(fig, on_change=_clicked, config=av.SCATTER_CONFIG)


def selection_status_strip(
    run: Run,
    vid_a: str | None,
    vid_b: str | None,
    tracking: ap.Tracking | None = None,
    mappings: dict[str, am.Mapping] | None = None,
):
    """Compact active Model A / Model B status pills beneath the Search Lineage Tree."""
    mo = _mo()
    tracking = tracking if tracking is not None else ap.load_tracking(run)
    mappings = mappings if mappings is not None else _load_all_mappings(run)
    obj_key = primary_objective_key(run)
    obj_label = friendly_metric_name(run, obj_key)

    def _pill(tag: str, cls_row: str, cls_tag: str, vid: str | None) -> str:
        if not vid or vid not in run.versions:
            return f'<div class="v2-sel-row {cls_row}"><span class="v2-sel-tag {cls_tag}">{tag}</span><span>None selected</span></div>'
        v = run.versions[vid]
        mech = version_mechanism_label(run, vid, tracking, mappings)
        val = run.metric(vid, obj_key)
        score_txt = f' · {obj_label}: <b style="white-space:nowrap">{_format_val(val)}</b>' if val is not None else ""
        return (
            f'<div class="v2-sel-row {cls_row}">'
            f'<span class="v2-sel-tag {cls_tag}">{tag}</span>'
            f'<span><b>{_html.escape(v.label)}</b> · {_html.escape(mech)}{score_txt}</span></div>'
        )

    html = (
        '<div class="v2-wrap"><div class="v2-sel-strip">'
        + _pill("A · Focus", "v2-sel-a", "v2-tag-a", vid_a)
        + _pill("B · Compare", "v2-sel-b", "v2-tag-b", vid_b)
        + '<div class="v2-tree-legend">Orange ring = Model A &middot; Blue ring = Model B &middot; ★ = Best on objective &middot; × = Rejected</div>'
        + "</div></div>"
    )
    return mo.Html(html)


# ---------------------------------------------------------------- Diff-filtered Comparison (A vs B) & 2D All-Versions Plot


TERM_COMPARISON_ANCHOR = "autosim-term-comparison"
NO_RESULT = "No result recorded"


def _same_equation(a: str, b: str) -> bool:
    return re.sub(r"\s+", " ", a or "").strip() == re.sub(r"\s+", " ", b or "").strip()


def term_comparison(run: Run, vid_a: str, vid_b: str) -> dict:
    """The mapped terms of A and B, the one source of the term table and of the counts quoted
    elsewhere: ``changed`` and ``same`` rows (``am.comparison_rows``), the ``added`` (only in A),
    ``removed`` (only in B) and ``modified`` counts, and ``unmapped``: the ids without a mapping
    (then nothing is counted, since an absent mapping is not an absent term)."""
    ids, rows = am.comparison_rows(run, [vid_a, vid_b])
    ia, ib = ids
    unmapped = [vid for vid in ids if not rows or all(r.get(vid) is None for r in rows)]
    out = {"ids": ids, "changed": [], "same": [], "added": 0, "removed": 0, "modified": 0, "unmapped": unmapped}
    if unmapped:
        return out
    for r in rows:
        eq_a, eq_b = r.get(ia) or "", r.get(ib) or ""
        if _same_equation(eq_a, eq_b):
            out["same"].append(r)
            continue
        out["changed"].append(r)
        out["added" if not eq_b else "removed" if not eq_a else "modified"] += 1
    return out


def objective_context(run: Run) -> str:
    """What the objective of the run is, as far as the run files say: the recorded selection
    objective (or validation RMSE), its selection mode, and that it is not the held-out test RMSE."""
    key = primary_objective_key(run)
    parts = ["The run used this score to select models"]
    spec = run.run_info.get("spec") or {}
    if spec.get("selectionObjective"):
        parts.append(f"Recorded selection mode “{spec['selectionObjective']}” (run.json)")
    headline = run.run_metrics.get("headline") or {}
    if key != "testRmse" and ("testRmse" in run.metric_keys(min_versions=1) or "testRmse" in headline):
        parts.append("Held-out test RMSE is reported separately")
    return ". ".join(parts)


def comparison_evidence_note(run: Run, vid_a: str, vid_b: str) -> str:
    """How far the pair supports a claim about terms: the count of changed mapped terms (from
    ``term_comparison``), and that a score difference is an observed association, not an effect
    isolated to one term."""
    terms = term_comparison(run, vid_a, vid_b)
    va, vb = run.versions[vid_a], run.versions[vid_b]
    if terms["unmapped"]:
        names = ", ".join(run.versions[v].label for v in terms["unmapped"] if v in run.versions)
        count = f"The changed-term count requires a mapping for {names}."
    else:
        n = len(terms["changed"])
        detail = ", ".join(f"{c} {w}" for c, w in ((terms["added"], "only in A"), (terms["removed"], "only in B"), (terms["modified"], "reformulated")) if c)
        count = f"{n} of {n + len(terms['same'])} mapped terms changed" + (f" ({detail})." if detail else ".")
    if va.parent == vb.id or vb.parent == va.id:
        step = "A direct parent/child step."
    else:
        step = "This pair spans multiple search steps or branches."
    if not terms["unmapped"] and not terms["changed"]:
        claim = "Inspect parameter values and source code for other differences."
    else:
        claim = (
            "This comparison shows the combined score difference. "
            "Attributing it to an individual term would require a matched experiment."
        )
    return f"{count} {step} {claim}"


def comparison_banner(run: Run, vid_a: str, vid_b: str | None):
    """One-sentence plain-English mathematical difference and headline objective delta, the
    objective's context, the changed mapped terms and how far the pair supports a causal reading."""
    mo = _mo()
    va = run.versions[vid_a]
    vb = run.versions.get(vid_b) if vid_b and vid_b != vid_a else None
    if vb is None:
        return mo.md("Select a second model as **Model B (Compare)** in the Search Lineage Tree above to compare two approaches side by side.")
    tracking = ap.load_tracking(run)
    mappings = _load_all_mappings(run)
    obj_key = primary_objective_key(run)
    obj_label = friendly_metric_name(run, obj_key)
    direction = metric_direction(run, obj_key)
    val_a, val_b = run.metric(vid_a, obj_key), run.metric(vb.id, obj_key)
    delta_txt = _format_factor(val_b, val_a, direction)
    math_shift = _diff_summary_sentence(run, vid_a, vb.id, mappings, tracking)
    return mo.Html(
        f'<div class="v2-banner"><b>{va.label} vs {vb.label}:</b> {_html.escape(math_shift)}. '
        f'<b>{_html.escape(obj_label)}:</b> {_format_val(val_b)} ({vb.label}) &rarr; <b>{_format_val(val_a)} ({va.label})</b>'
        + (f" ({_html.escape(delta_txt)})" if delta_txt else "")
        + "."
        + f'<div class="v2-banner-sub">{_html.escape(objective_context(run))}.</div>'
        + f'<div class="v2-banner-sub">{_html.escape(comparison_evidence_note(run, vid_a, vb.id))} '
        f'<a href="#{TERM_COMPARISON_ANCHOR}">Go to the term comparison &darr;</a></div>'
        + "</div>"
    )


def comparison_metrics_data(
    run: Run,
    vid_a: str,
    vid_b: str | None,
    include_all: bool = False,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Return (display_df, label_to_metric_key) for the clickable comparison metrics table.

    Every row corresponds to a metric recorded across versions so clicking any row drives the
    Y-axis of the 2D all-versions comparison plot.
    """
    va = run.versions[vid_a]
    vb = run.versions.get(vid_b) if vid_b and vid_b != vid_a else None
    obj_key = primary_objective_key(run)
    all_keys = run.metric_keys(min_versions=1)

    core_keys = [k for k in [obj_key, *av.goal_keys(run), "valRmse", "trainRmse", "testRmse", PROGRAM_LINES] if k in all_keys]
    # Drop redundant valRmse row when primary objectiveScore is identical to valRmse
    if (
        obj_key == "objectiveScore"
        and "valRmse" in core_keys
        and friendly_metric_name(run, obj_key) == friendly_metric_name(run, "valRmse")
        and run.metric(vid_a, obj_key) == run.metric(vid_a, "valRmse")
    ):
        core_keys = [k for k in core_keys if k != "valRmse"]
    core_keys += [k for k in all_keys if k.startswith("valRmse::") and k not in core_keys][:4]
    if vb is not None:
        better, worse = compare_metrics(run, vid_a, vb.id, limit=4)
        for m in [*better[:2], *worse[:2]]:
            if m["key"] not in core_keys:
                core_keys.append(m["key"])
    core_keys = list(dict.fromkeys(core_keys))[:10]

    if include_all:
        extra = [k for k in all_keys if k not in core_keys and not any(s in k for s in _SKIP_SUMMARY_METRICS)]
        keys = [*core_keys, *extra]
    else:
        keys = core_keys

    rows = []
    label_to_key: dict[str, str] = {}
    used_labels: set[str] = set()
    for k in keys:
        a_v = run.metric(vid_a, k)
        b_v = run.metric(vb.id, k) if vb is not None else None
        # Keep only metrics that at least one admitted version records numerically
        has_any = any(run.metric(v.id, k) is not None for v in run.ordered if v.admitted)
        if not has_any or (a_v is None and b_v is None):
            continue
        lbl = friendly_metric_name(run, k)
        if k == obj_key and "objective" not in lbl.lower():
            lbl += " (selection objective)"
        if lbl in used_labels:
            lbl = f"{lbl} [{k}]"
        used_labels.add(lbl)
        label_to_key[lbl] = k

        # A held-out score missing for a version may never have been computed or not been kept.
        def _cell(x, held_out=k.startswith("test")):
            return NO_RESULT if (x is None and held_out) else _format_val(x)

        row = {"Metric": lbl, f"A ({va.label})": _cell(a_v)}
        if vb is not None:
            d_txt = _format_factor(b_v, a_v, metric_direction(run, k)) if (a_v is not None and b_v is not None) else "—"
            row[f"B ({vb.label})"] = _cell(b_v)
            row["Change B→A"] = d_txt or "same"
        rows.append(row)
    return pd.DataFrame(rows), label_to_key


def all_versions_metric_plot(
    run: Run,
    x_key: str = "iteration",
    y_key: str | None = None,
    selected_a: str | None = None,
    selected_b: str | None = None,
):
    """2D comparison plot across ALL versions (X = iteration or code length, Y = chosen metric).

    Model A (orange) and Model B (blue) are highlighted with lineage links; selection stays on
    the Search Lineage Tree (display/hover-only).
    """
    mo = _mo()
    y_key = y_key or primary_objective_key(run)
    y_label = friendly_metric_name(run, y_key)
    direction = metric_direction(run, y_key)
    tracking = ap.load_tracking(run)
    mappings = _load_all_mappings(run)

    def _xval(v: Version):
        return (v.iteration + 1 if v.iteration is not None else None) if x_key == "iteration" else run.metric(v.id, x_key)

    pts = [(v.id, _xval(v), run.metric(v.id, y_key), v.iteration) for v in run.ordered if v.admitted]
    pts = [p for p in pts if p[1] is not None and p[2] is not None]
    fig = go.Figure()
    if not pts:
        fig.add_annotation(
            text=f"No admitted versions record both {_html.escape(x_key)} and {_html.escape(y_label)}.",
            showarrow=False, xref="paper", yref="paper", x=0.5, y=0.5,
        )
        fig.update_layout(template="plotly_white", height=320, dragmode=False)
        return mo.as_html(fig)

    order = [p[0] for p in pts]
    where = {vid: (xv, yv) for vid, xv, yv, _ in pts}
    # Parent-to-child lineage edges across all plotted versions
    lx, ly = [], []
    for vid, xv, yv, _ in pts:
        up = run.versions[vid].parent
        if up in where:
            lx += [where[up][0], xv, None]
            ly += [where[up][1], yv, None]
    if lx:
        fig.add_scatter(x=lx, y=ly, mode="lines", line={"color": "#cbd5e1", "width": 1.3}, hoverinfo="skip", showlegend=False)

    x_title = "Search iteration" if x_key == "iteration" else "Code length (lines)"
    hover = [
        f"<b>{run.versions[vid].label}</b>"
        + (" (Model A)" if vid == selected_a else (" (Model B)" if vid == selected_b else ""))
        + f": {_html.escape(version_mechanism_label(run, vid, tracking, mappings))}"
        + f"<br>{_html.escape(x_title)}: {_format_val(xv)}"
        + f"<br>{_html.escape(y_label)}: {_format_val(yv)}"
        for vid, xv, yv, _ in pts
    ]
    colors = ["#d97706" if vid == selected_a else ("#2a78d6" if vid == selected_b else "#64748b") for vid in order]
    sizes = [18 if vid == selected_a else (15 if vid == selected_b else 10) for vid in order]
    fig.add_scatter(
        x=[p[1] for p in pts],
        y=[p[2] for p in pts],
        mode="markers+text",
        text=[run.versions[vid].label for vid in order],
        textposition="top center",
        textfont={"size": 10, "color": "#243b53"},
        hovertext=hover,
        hoverinfo="text",
        marker={"size": sizes, "color": colors, "line": {"color": "#102a43", "width": [2.5 if v in (selected_a, selected_b) else 1 for v in order]}},
        showlegend=False,
    )

    y_vals = [float(p[2]) for p in pts]
    pos_vals = [y for y in y_vals if y > 0]
    refs = references(run, run.best()) if run.best() else []
    pers = next((r for r in refs if "persistence" in r.key.lower() and r.compare_key == y_key and r.value > 0), None)
    if pers is not None:
        pos_vals.append(float(pers.value))
        fig.add_hline(
            y=pers.value, line_dash="dot", line_color="#b42318", line_width=1.2,
            annotation_text=f"Persistence ({_format_val(pers.value)})",
            annotation_position="top right", annotation_font={"size": 10, "color": "#b42318"},
        )

    use_log = bool(pos_vals) and len(pos_vals) == len(y_vals) + (1 if pers is not None else 0) and (max(pos_vals) / min(pos_vals) > 20)
    dir_note = "lower is better" if direction == "lower" else ("higher is better" if direction == "higher" else "")
    short_y = y_label if len(y_label) <= 24 else y_label[:23].rstrip() + "…"
    yaxis_cfg: dict = {"title": short_y + (f"<br>({dir_note})" if dir_note else ""), "type": "log" if use_log else "linear", "fixedrange": True}
    if use_log and pos_vals:
        lo_log, hi_log = math.log10(min(pos_vals)), math.log10(max(pos_vals))
        pad = max(0.3, 0.18 * (hi_log - lo_log))
        yaxis_cfg["range"] = [lo_log - pad * 0.5, hi_log + pad]
    elif y_vals:
        lo_lin, hi_lin = min(y_vals), max(y_vals)
        if pers is not None:
            hi_lin = max(hi_lin, float(pers.value))
        span = (hi_lin - lo_lin) or abs(hi_lin) * 0.2 or 1.0
        yaxis_cfg["range"] = [lo_lin - 0.12 * span, hi_lin + 0.25 * span]

    fig.update_layout(
        template="plotly_white",
        height=340,
        margin={"l": 76, "r": 18, "t": 22, "b": 46},
        clickmode="none",
        hovermode="closest",
        dragmode=False,
        xaxis={"title": x_title, "fixedrange": True},
        yaxis=yaxis_cfg,
    )
    return mo.as_html(fig)


def comparison_equations_view(run: Run, vid_a: str, vid_b: str | None, show_shared: bool = False):
    """Diff-filtered side-by-side rendered LaTeX equations comparing Model A and Model B."""
    mo = _mo()
    va = run.versions[vid_a]
    vb = run.versions.get(vid_b) if vid_b and vid_b != vid_a else None
    if vb is None:
        return mo.md("")

    items = [mo.Html(f'<div id="{TERM_COMPARISON_ANCHOR}" style="scroll-margin-top:60px"></div>')]
    terms = term_comparison(run, vid_a, vb.id)
    diff_route = mo.md(
        f"<small>Exact code changes behind these terms: open the **Source & Diff** tab above; it shows the same pair ({va.label} against {vb.label}).</small>"
    )
    if terms["unmapped"] and len(terms["unmapped"]) < 2:
        missing = run.versions[terms["unmapped"][0]].label if terms["unmapped"][0] in run.versions else terms["unmapped"][0]
        items.append(mo.md(f"#### Mathematical term comparison\n\n_No term mapping is recorded for {missing}, so its terms cannot be compared with the other model's._"))
        items.append(diff_route)
    elif not terms["unmapped"]:
        diff_rows, same_rows = terms["changed"], terms["same"]

        def _render_eq_rows(target_rows: list[dict]) -> str:
            blocks = []
            for r in target_rows:
                eq_a, eq_b = r.get(vid_a) or "", r.get(vb.id) or ""
                if eq_a and not eq_b:
                    badge = '<span class="v2-badge v2-b-add">Added in A</span>'
                elif eq_b and not eq_a:
                    badge = '<span class="v2-badge v2-b-rem">Removed in A</span>'
                elif re.sub(r"\s+", " ", eq_a).strip() != re.sub(r"\s+", " ", eq_b).strip():
                    badge = '<span class="v2-badge v2-b-mod">Modified</span>'
                else:
                    badge = '<span class="v2-badge v2-b-fix">Shared</span>'
                term_title = r["term"]
                col_a = mo.md(am._equation_md(eq_a)).text if eq_a else '<div style="color:#94a3b8;margin-top:4px">absent</div>'
                col_b = mo.md(am._equation_md(eq_b)).text if eq_b else '<div style="color:#94a3b8;margin-top:4px">absent</div>'
                blocks.append(
                    '<div style="display:grid;grid-template-columns:180px minmax(0,1fr) minmax(0,1fr);gap:10px;border-bottom:1px solid #e2e8f0;padding:8px 0;align-items:start">'
                    f'<div><b>{_html.escape(term_title)}</b><br>{badge}<br><small style="color:#627d98">{_html.escape(r["category"])}</small></div>'
                    f'<div class="v2-eq" style="min-width:0"><div style="color:#8a4b00;font-size:12px;font-weight:700;margin-bottom:2px">{_html.escape(va.label)}</div>{col_a}</div>'
                    f'<div class="v2-eq" style="min-width:0"><div style="color:#1e40af;font-size:12px;font-weight:700;margin-bottom:2px">{_html.escape(vb.label)}</div>{col_b}</div>'
                    "</div>"
                )
            return '<div style="font-size:13px">' + "".join(blocks) + "</div>"

        items.append(mo.md(f"#### Mathematical term comparison ({len(diff_rows)} changed/unique, {len(same_rows)} shared)"))
        items.append(diff_route)
        if diff_rows:
            items.append(mo.Html(_render_eq_rows(diff_rows)))
        else:
            items.append(mo.md("_Both models share identical mapped equations (differences are in parameters or implementation details)._"))
        if same_rows:
            if show_shared:
                items.append(mo.Html(_render_eq_rows(same_rows)))
            else:
                items.append(av.folded(f"Show {len(same_rows)} unchanged shared terms", lambda sr=same_rows: mo.Html(_render_eq_rows(sr))))
    else:
        items.append(mo.md("_Term-level equation mappings are not recorded for these versions; inspect Source & Diff tab for exact code changes._"))
    return mo.vstack(items, gap=0.4)


# ---------------------------------------------------------------- Parameter-Annotated Equations & Math-to-Code


def equations_and_mapping_view(run: Run, version_id: str, mode: str = "equations"):
    """Parameter-annotated equation view: 'equations' (no code), 'by_term' (side-by-side code), 'file' (full annotated source)."""
    mo = _mo()
    v = run.versions[version_id]
    tracking = ap.load_tracking(run)
    p_info = tracking.versions.get(version_id, {}).get("parameters", {}) if tracking else {}
    mapping = None
    try:
        mapping = am.load_mapping(run, version_id)
    except am.MappingError:
        mapping = None

    if mapping is None:
        # Clean fallback to recorded summary when analysis-content/ is absent or unmapped
        e = v.explanation or {}
        text = clean_text(e.get("model") or v.summary or "No mathematical summary recorded for this version.")
        note = mo.md(
            "<small>No math-to-code mapping is stored for this version. "
            "Run <code>autosim analyze --kb &lt;run&gt;/kb.sqlite</code> to generate mappings and parameter tracking.</small>"
        )
        return mo.vstack([mo.md(f"#### Mathematical description of {v.label}"), mo.md(text), note])

    source = run.source(version_id) or ""
    items = [mo.md(f"**{v.label}** ({len(mapping.entries)} mathematical terms). {mapping.overview}")]

    if mode == "file":
        items.append(am.mapping_view(run, version_id, layout="file"))
    else:
        cards_html = []
        for i, entry in enumerate(mapping.entries):
            _, border = am.PALETTE[i % len(am.PALETTE)]
            title = entry.term
            param_badges = []
            for pname in entry.parameters:
                rec = p_info.get(pname)
                if rec and rec.get("value") is not None:
                    val_s = _format_val(ap._value(rec))
                    unit_s = display_unit(rec.get("unit", ""))
                    fit_s = "fitted" if rec.get("fitted") else "fixed"
                    cls = "v2-b-fit" if rec.get("fitted") else "v2-b-fix"
                    param_badges.append(
                        f'<span class="v2-badge {cls}">{_html.escape(friendly_param_name(pname))} = {val_s}'
                        + (f" {_html.escape(unit_s)}" if unit_s else "")
                        + f" ({fit_s})</span>"
                    )
                else:
                    param_badges.append(f'<span class="v2-badge v2-b-fix">{_html.escape(friendly_param_name(pname))}</span>')
            p_line = f'<div style="margin-top:6px">{"".join(param_badges)}</div>' if param_badges else ""
            eq_html = mo.md(am._equation_md(entry.equation)).text
            desc_html = mo.md(entry.description).text if entry.description else ""
            card = (
                f'<div class="v2-eq" style="border-left:4px solid {border};background:#fff;border-top:1px solid #edf2f7;'
                f'border-right:1px solid #edf2f7;border-bottom:1px solid #edf2f7;border-radius:0 6px 6px 0;padding:8px 12px;margin-bottom:8px;min-width:0">'
                f'<div><b>{i + 1}. {_html.escape(title)}</b> <small style="color:#627d98">({_html.escape(entry.category)}'
                + (f", {entry.line_text()}" if mode == "by_term" else "")
                + f")</small></div>{eq_html}{desc_html}{p_line}</div>"
            )
            if mode == "by_term" and source:
                code_box = am._excerpt_html(source, entry, i, max_height=340)
                cards_html.append(
                    '<div style="display:grid;grid-template-columns:minmax(0,5fr) minmax(0,6fr);gap:12px;align-items:start;margin-bottom:8px">'
                    f'<div style="min-width:0">{card}</div><div style="min-width:0">{code_box}</div></div>'
                )
            else:
                cards_html.append(card)
        items.append(mo.Html("".join(cards_html)))

    # Physical parameter summary table (all tracked parameters for this version)
    if p_info:
        prows = []
        p_descs = {p["name"]: p.get("description", "") for p in tracking.parameters} if tracking else {}
        for pname, rec in p_info.items():
            prows.append(
                {
                    "Parameter": friendly_param_name(pname),
                    "Value": _format_val(ap._value(rec)),
                    "Unit": display_unit(rec.get("unit", "")) or "—",
                    "Status": "Fitted" if rec.get("fitted") else "Fixed",
                    "Role": rec.get("description") or p_descs.get(pname, ""),
                }
            )
        items.append(av.folded(f"Parameter table ({len(prows)} constants)", lambda: mo.ui.table(pd.DataFrame(prows), selection=None, show_column_summaries=False, show_data_types=False, show_download=False)))

    if mapping.symbols:
        srows = "\n".join(f"| ${s.get('symbol', '')}$ | {s.get('meaning', '')} | {display_unit(s.get('unit', ''), dimensionless=False) or '—'} |" for s in mapping.symbols)
        items.append(av.folded(f"Symbol glossary ({len(mapping.symbols)} symbols)", lambda: mo.md("| Symbol | Meaning | Unit |\n|---|---|---|\n" + srows)))

    return mo.vstack(items, gap=0.4)


# ---------------------------------------------------------------- Arbitrary A vs B Code Diff + Outline


def _side_by_side_diff_html(old: str, new: str, old_label: str, new_label: str) -> str:
    old_lines, new_lines = old.splitlines(), new.splitlines()
    sm = difflib.SequenceMatcher(None, old_lines, new_lines)
    rows = [
        f'<tr><th class="ln"></th><th style="text-align:left;padding:4px 6px;background:#f8fafc">Model B ({_html.escape(old_label)})</th>'
        f'<th class="ln"></th><th style="text-align:left;padding:4px 6px;background:#f8fafc">Model A ({_html.escape(new_label)})</th></tr>'
    ]
    for group in sm.get_grouped_opcodes(3):
        first, last = group[0], group[-1]
        rows.append(f'<tr><td class="sep" colspan="4">@@ -{first[1] + 1},{last[2] - first[1]} +{first[3] + 1},{last[4] - first[3]} @@</td></tr>')
        for tag, i1, i2, j1, j2 in group:
            if tag == "equal":
                for i, j in zip(range(i1, i2), range(j1, j2)):
                    rows.append(f'<tr><td class="ln">{i + 1}</td><td class="ctx">{_html.escape(old_lines[i])}</td><td class="ln">{j + 1}</td><td class="ctx">{_html.escape(new_lines[j])}</td></tr>')
            else:
                n = max(i2 - i1, j2 - j1)
                for k in range(n):
                    lo = (i1 + k + 1, old_lines[i1 + k]) if i1 + k < i2 else ("", "")
                    ln = (j1 + k + 1, new_lines[j1 + k]) if j1 + k < j2 else ("", "")
                    cls_o = "del" if lo[0] != "" else "ctx"
                    cls_n = "add" if ln[0] != "" else "ctx"
                    rows.append(f'<tr><td class="ln">{lo[0]}</td><td class="{cls_o}">{_html.escape(lo[1])}</td><td class="ln">{ln[0]}</td><td class="{cls_n}">{_html.escape(ln[1])}</td></tr>')
    return f'<div style="max-height:520px;overflow:auto;border:1px solid #d9e2ec;border-radius:6px"><table class="v2-sbs">{"".join(rows)}</table></div>'


def code_and_diff_view(run: Run, vid_a: str, vid_b: str | None, style: str = "side-by-side"):
    """Arbitrary A vs B code diff (side-by-side or unified) + function outline + full source."""
    mo = _mo()
    va = run.versions[vid_a]
    vb = run.versions.get(vid_b) if vid_b and vid_b != vid_a else None
    src_a = run.source(vid_a) or ""
    src_b = run.source(vb.id) if vb else None
    items = []

    if vb and src_b is not None and src_a:
        diff_lines = list(difflib.unified_diff(src_b.splitlines(), src_a.splitlines(), fromfile=vb.short, tofile=va.short, lineterm=""))
        stats = diff_summary(diff_lines, src_a, va.language)
        where = ", ".join(f"`{n}`" for n, _ in stats["definitions"][:6]) or "module level"
        items.append(mo.md(f"**Code diff ({vb.label} -> {va.label}):** +{stats['added']} / -{stats['removed']} lines in {where}."))
        if style == "side-by-side":
            items.append(mo.Html(_side_by_side_diff_html(src_b, src_a, vb.label, va.label)))
        else:
            items.append(av.diff_html(src_b, src_a, vb.label, va.label))
    elif vb is None:
        items.append(mo.md("_Select a second model in **Compare with (B)** to view a diff._"))

    # Functions outline
    defs = outline(src_a, va.language) if src_a else []
    if defs:
        def_rows = pd.DataFrame([{"Definition": d["name"], "Lines": f"{d['start']}-{d['end']}", "Length": d["end"] - d["start"] + 1} for d in defs])
        items.append(av.folded(f"Functions & definitions in {va.label} ({len(defs)})", lambda: mo.ui.table(def_rows, selection=None, show_column_summaries=False, show_data_types=False, show_download=False)))

    items.append(av.folded(f"Full source of {va.label} ({len(src_a.splitlines())} lines, {va.language or 'text'})", lambda: av.source_view(run, vid_a, max_height=560)))
    return mo.vstack(items, gap=0.5)


# ---------------------------------------------------------------- Screen-1 Hero & Trust Banner


def hero_header(run: Run, dataset_description: str = ""):
    """Screen-1 Dataset & Executive Header: pre-run dataset description, best model, baseline, trust scope."""
    mo = _mo()
    tracking = ap.load_tracking(run)
    mappings = _load_all_mappings(run)
    obj_key = primary_objective_key(run)
    obj_label = friendly_metric_name(run, obj_key)
    direction = metric_direction(run, obj_key)
    title = _clean_run_title(run)
    prob_text, _ = _dataset_description(run, override=dataset_description)

    # Progress & status pill
    p = run.progress()
    stops = [x for x in (run.run_metrics.get("solvedStops") or []) if isinstance(x, dict) and x.get("solved")]
    if stops:
        pill = f'<span class="v2-pill v2-pill-ok">Solved ({p["iterations"]} iterations)</span>'
    elif p["finished"]:
        pill = f'<span class="v2-pill">{p["iterations"]} iterations · Complete</span>'
    else:
        pill = f'<span class="v2-pill v2-pill-warn">In progress ({p["iterations"]} iterations)</span>'

    # Physical metadata line (fields, horizon, cases)
    ds = run.datasets[0] if run.datasets else {}
    protocol = next((v.details.get("protocol") for v in run.ordered if v.details.get("protocol")), {}) or {}
    meta_bits = []
    ds_fields = [str(f) for f in run.dataset_field_names(ds.get("id")) if str(f) not in ("y", "x")]
    if ds_fields:
        meta_bits.append("Fields: " + ", ".join(ds_fields))
    horizon = protocol.get("rolloutHorizon") or ds.get("maxHorizon") or (run.run_info.get("spec") or {}).get("windowHorizon")
    if horizon:
        meta_bits.append(f"Forecast horizon: {horizon} steps")
    if protocol.get("validationSamples"):
        meta_bits.append(f"Validation cases: {protocol['validationSamples']}")
    meta_line = " &middot; ".join(meta_bits)

    # KPI 1: Best model (aligned strictly to run.objective_key)
    best_id = run.best()
    best_v = run.versions.get(best_id) if best_id else None
    best_name = version_mechanism_label(run, best_id, tracking, mappings) if best_id else "None yet"
    best_sub = f"Model {best_v.label}" + (f" ({best_v.language})" if best_v and best_v.language else "") if best_v else ""

    # KPI 2: Primary data agreement + baseline / initial gain
    best_val = run.metric(best_id, obj_key) if best_id else None
    admitted = [v for v in run.ordered if v.admitted and run.metric(v.id, obj_key) is not None]
    first_val = run.metric(admitted[0].id, obj_key) if admitted else None
    gain_sub = []
    if first_val is not None and best_val is not None and admitted and admitted[0].id != best_id:
        gain_sub.append(f"Initial: {_format_val(first_val)} ({_format_factor(first_val, best_val, direction)})")
    refs = references(run, best_id) if best_id else []
    pers = next((r for r in refs if "persistence" in r.key.lower()), None)
    if pers is not None and pers.value:
        if pers.compare_key == obj_key and best_val is not None:
            gain_sub.append(f"Persistence: {_format_val(pers.value)} ({_format_factor(pers.value, best_val, direction)})")
        else:
            gain_sub.append(f"Persistence RMSE: {_format_val(pers.value)}")

    # KPI 3: Exploration coverage
    n_adm = sum(v.admitted for v in run.versions.values())
    n_rej = sum(not v.admitted for v in run.versions.values())
    n_map = len(mappings)
    scope_sub = f"{n_rej} rejected" + (f" &middot; {n_map}/{n_adm} equation-mapped" if n_map else "")

    # KPI 4: Validation & trust scope
    headline = run.run_metrics.get("headline") or {}
    held_out = (best_v.details.get("heldOutTest") if best_v else None) or (
        {
            "status": headline.get("testStatus"),
            "fitFallback": bool(headline.get("testFitFallback", False)),
            "reason": headline.get("testReason"),
            "value": headline.get("testRmse"),
        }
        if headline.get("testStatus")
        else None
    )
    test_score = headline.get("testRmse")
    if test_score is None and best_id:
        test_score = run.metric(best_id, "testRmse")
    if test_score is None and held_out is not None:
        test_score = held_out.get("value")
    val_rmse = run.metric(best_id, "valRmse") if best_id else None
    fitted_n = 0
    if tracking and best_id and best_id in tracking.versions:
        fitted_n = sum(1 for rec in tracking.versions[best_id]["parameters"].values() if (rec or {}).get("fitted"))
    fit_txt = f"{fitted_n} fitted parameter{'s' if fitted_n != 1 else ''}" if fitted_n else "No fitted parameters (or fixed constants)"

    ho_status = (held_out or {}).get("status")
    ho_reason = (held_out or {}).get("reason") or ""
    ho_fallback = bool((held_out or {}).get("fitFallback", False))
    if ho_status == "scored_fitted" and isinstance(test_score, (int, float)) and math.isfinite(test_score):
        trust_val = f"Held-out test RMSE: {_format_val(test_score)} (fitted)"
        if obj_key != "valRmse" and val_rmse is not None:
            trust_val += f" (val RMSE {_format_val(val_rmse)})"
        trust_badge = '<span class="v2-pill v2-pill-ok">Held-out: scored (fitted)</span>'
    elif ho_status == "scored_unfitted" and isinstance(test_score, (int, float)) and math.isfinite(test_score):
        if ho_fallback:
            trust_val = f"Held-out test RMSE: {_format_val(test_score)} (unfitted fallback)"
            trust_badge = '<span class="v2-pill v2-pill-warn">Held-out: unfitted fallback</span>'
            if ho_reason:
                fit_txt = f"{ho_reason} · {fit_txt}"
        else:
            trust_val = f"Held-out test RMSE: {_format_val(test_score)} (unfitted)"
            trust_badge = '<span class="v2-pill v2-pill-ok">Held-out: scored (unfitted)</span>'
            if ho_reason:
                fit_txt = f"{ho_reason} · {fit_txt}"
    elif ho_status == "failed":
        trust_val = "Held-out test failed"
        trust_badge = '<span class="v2-pill v2-pill-warn">Held-out: failed</span>'
        if ho_reason:
            fit_txt = f"{ho_reason} · {fit_txt}"
    elif ho_status == "not_run":
        trust_val = "Held-out test not run"
        trust_badge = '<span class="v2-pill v2-pill-warn">Held-out: not run</span>'
        if ho_reason:
            fit_txt = f"{ho_reason} · {fit_txt}"
    elif isinstance(test_score, (int, float)) and math.isfinite(test_score):
        trust_val = f"Held-out test RMSE: {_format_val(test_score)}"
        if obj_key != "valRmse" and val_rmse is not None:
            trust_val += f" (val RMSE {_format_val(val_rmse)})"
        trust_badge = '<span class="v2-pill v2-pill-ok">Held-out reported</span>'
    else:
        trust_val = "Validation split only"
        trust_badge = '<span class="v2-pill v2-pill-warn">No held-out test recorded</span>'

    # Render prob_text through mo.md() so inline LaTeX ($[-1,1]^2$, $2\times 10^{-5}$) renders cleanly!
    prob_html = mo.md(prob_text).text
    hero_html = f"""{V2_CSS}
<div class="v2-wrap">
  <div class="v2-hero">
    <div class="v2-title-row">
      <h1 class="v2-title">{_html.escape(title)}</h1>
      <div>{pill} {trust_badge}</div>
    </div>
    <div class="v2-desc">{prob_html}</div>
    {f'<div class="v2-meta">{meta_line}</div>' if meta_line else ''}
    <div class="v2-kpi-grid">
      <div class="v2-kpi">
        <div class="v2-kpi-label">Best Discovered Model</div>
        <div class="v2-kpi-val">{_html.escape(best_name)}</div>
        <div class="v2-kpi-sub">{_html.escape(best_sub)}</div>
      </div>
      <div class="v2-kpi">
        <div class="v2-kpi-label">{_html.escape(obj_label)}</div>
        <div class="v2-kpi-val">{_format_val(best_val)}</div>
        <div class="v2-kpi-sub">{" &middot; ".join(_html.escape(x) for x in gain_sub) or "Validation split"}</div>
      </div>
      <div class="v2-kpi">
        <div class="v2-kpi-label">Search Exploration</div>
        <div class="v2-kpi-val">{n_adm} models evaluated</div>
        <div class="v2-kpi-sub">{scope_sub}</div>
      </div>
      <div class="v2-kpi">
        <div class="v2-kpi-label">Validation & Fitting Scope</div>
        <div class="v2-kpi-val">{_html.escape(trust_val)}</div>
        <div class="v2-kpi-sub">{_html.escape(fit_txt)}</div>
      </div>
    </div>
  </div>
</div>"""
    return mo.Html(hero_html)


def problem_details_view(run: Run, dataset_description: str = ""):
    """Long problem setup criteria and full dataset specification, placed at the bottom of the notebook."""
    mo = _mo()
    _, protocol_extra = _dataset_description(run, override=dataset_description)
    if not protocol_extra:
        return None
    return av.folded("Problem details & setup criteria", lambda txt=protocol_extra: mo.md(txt))


def default_compare_id(run: Run, vid_a: str) -> str | None:
    """Default comparison Model B: parent if present, else first admitted model."""
    v = run.versions.get(vid_a)
    if v and v.parent in run.versions and v.parent != vid_a:
        return v.parent
    admitted = [x.id for x in run.ordered if x.admitted and x.id != vid_a]
    if not admitted:
        return None
    return admitted[0]
