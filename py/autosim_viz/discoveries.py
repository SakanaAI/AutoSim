"""The written description of what a run found, stored as ``analysis-content/discoveries.md``.

The file is Markdown of 150 to 250 words in the order a reader needs: the best version and what
distinguishes it, the changes that moved the metrics, what was tried and rejected, and open limits.
Every statement names the version ids it rests on. Its producer, model and date go in
``analysis-content/provenance.json`` under the key ``discoveries``. See ``docs/analysis-content.md``.

    import autosim_viz.discoveries as ad
    ad.discoveries_view(run)   # a marimo element, or None when the run has no file
"""

from __future__ import annotations

import json

from .mapping import content_dir
from .run import Run

FILE = "discoveries.md"


def _mo():
    import marimo as mo

    return mo


def discoveries_text(run: Run) -> str | None:
    """The Markdown text of the run's discoveries file, or ``None`` when the run has none."""
    path = content_dir(run) / FILE
    if not path.is_file():
        return None
    text = path.read_text().strip()
    return text or None


def discoveries_provenance(run: Run) -> dict:
    """The ``discoveries`` entry of ``provenance.json`` (empty when absent or unreadable)."""
    path = content_dir(run) / "provenance.json"
    try:
        info = json.loads(path.read_text()) if path.is_file() else {}
    except ValueError:
        return {}
    entry = info.get("discoveries") if isinstance(info, dict) else None
    return entry if isinstance(entry, dict) else {}


def discoveries_view(run: Run):
    """The discoveries text as a marimo element with a line on who wrote it; ``None`` when the run
    has no discoveries file (the notebook decides what to show then)."""
    text = discoveries_text(run)
    if text is None:
        return None
    mo = _mo()
    info = discoveries_provenance(run)
    by = info.get("generatedBy", "a producer that is not recorded")
    detail = ", ".join(str(info[k]) for k in ("model", "date") if info.get(k))
    note = f"<small>Written by {by}{f' ({detail})' if detail else ''} from the run's records; `{FILE}` in `analysis-content/`.</small>"
    return mo.vstack([mo.md(text), mo.md(note)])
