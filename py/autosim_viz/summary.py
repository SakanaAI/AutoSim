"""Metric directions, references, rejected attempts, code outlines, diffs, and per-step curves."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from .run import Run, Version


@dataclass
class Reference:
    key: str
    label: str
    value: float
    compare_key: str
    compare_value: float | None
    note: str = ""

    @property
    def ratio(self) -> float | None:
        if self.compare_value is None or not self.value:
            return None
        return self.compare_value / self.value


# ---------------------------------------------------------------- metrics

_LOWER = re.compile(r"(rmse|crps|error|penalty|dist|w1|objective|floor)", re.I)
_HIGHER = re.compile(r"(corr|msess|skill|coverage(?!nominal))", re.I)


def metric_direction(run: Run, key: str) -> str:
    """``lower``, ``higher``, ``one`` (1 is ideal) or ``neutral``: the direction the run recorded for
    the metric (the problem's metric definitions, then the KB metric catalog), else from the recorded
    label and the key."""
    recorded = getattr(run, "metric_directions", {}).get(key.split("::")[0])
    if recorded:
        return recorded
    label = run.metric_label(key).lower()
    if "1 is ideal" in label or "near 1" in label:
        return "one"
    if "lower is" in label:
        return "lower"
    if "higher is" in label:
        return "higher"
    if key in ("objectiveScore",) or key.startswith(("val", "train", "test")) and _LOWER.search(key) and "Reference" not in key and "Baseline" not in key:
        return "lower"
    if _HIGHER.search(key) and "Bias" not in key:
        return "higher"
    return "neutral"


def compare_metrics(run: Run, version_id: str, reference_id: str | None, limit: int = 6) -> tuple[list[dict], list[dict]]:
    """Improved and worsened metrics of a version against a reference, largest relative change first."""
    if reference_id is None:
        return [], []
    improved, worsened = [], []
    for key in run.metric_keys(min_versions=1):
        if any(s in key for s in ("Reference", "Baseline", "Climatology", "Floor", "Control", "Horizon", "Nominal", "Steps", "Count", "Samples")) or ":" in key:
            continue
        direction = metric_direction(run, key)
        if direction == "neutral":
            continue
        new, old = run.metric(version_id, key), run.metric(reference_id, key)
        if new is None or old is None or new == old:
            continue
        if direction == "one":
            better = abs(new - 1) < abs(old - 1)
        else:
            better = (new < old) if direction == "lower" else (new > old)
        scale = max(abs(old), 1e-12)
        item = {"key": key, "label": run.metric_label(key), "new": new, "old": old, "change": new - old, "relative": (new - old) / scale}
        (improved if better else worsened).append(item)
    order = lambda item: (item["key"] != run.objective_key, -abs(item["relative"]))  # noqa: E731
    return sorted(improved, key=order)[:limit], sorted(worsened, key=order)[:limit]


def references(run: Run, version_id: str) -> list[Reference]:
    """Reference scores recorded with a version, paired with the version's comparable score."""
    out = []
    keys = run.metrics[run.metrics["version"] == version_id]["key"].tolist() if not run.metrics.empty else []
    objective_label = run.objective_name.lower()
    for key in keys:
        if ":" in key or not any(s in key for s in ("Reference", "Baseline", "Climatology", "PersistenceFloor", "MeanFieldControl")):
            continue
        value = run.metric(version_id, key)
        if value is None:
            continue
        label = run.metric_label(key)
        if "Crps" in key and "crps" in objective_label:
            compare = run.objective_key
        elif "Crps" in key:
            continue
        else:
            compare = "valRmse"
        note = ""
        compare_label = run.metric_label(compare).lower()
        if "all fields" in label.lower() and "scored fields" in compare_label and "all" not in compare_label:
            note = f"reference over all fields, version over {compare_label.split('scored fields:')[-1].strip()}"
        out.append(Reference(key, label, value, compare, run.metric(version_id, compare), note))
    return out


# ---------------------------------------------------------------- text & attempts

_CITATION = re.compile("\ue200cite\ue202.*?\ue201|[\ue200-\ue2ff]")


def clean_text(text: str) -> str:
    """Remove the citation markers some agents leave in their text (private-use characters)."""
    return _CITATION.sub("", text or "")


def change_label(version: Version, limit: int = 60) -> str:
    """A short statement of what the version changed, from the proposal or the explanation."""
    text = version.change or (version.explanation or {}).get("changes", "") or version.hypothesis
    text = re.sub(r"\s+", " ", text or "").strip()
    sentence = re.split(r"(?<=[.;:])\s", text, maxsplit=1)[0]
    return sentence if len(sentence) <= limit else sentence[: limit - 3].rstrip() + "..."


def rejected_attempts(run: Run, limit: int | None = None, text_chars: int = 160) -> list[dict]:
    """Rejected attempts in search order: id, iteration, parent, why it was rejected, what it tried.

    The reason is the evaluator's message, else the recorded dead end; ``text_chars`` bounds each text.
    """
    def cut(text):
        text = re.sub(r"\s+", " ", text or "").strip()
        return text if len(text) <= text_chars else text[: text_chars - 3].rstrip() + "..."

    rows = []
    for v in run.ordered:
        if v.admitted:
            continue
        rows.append(
            {
                "id": v.short,
                "label": v.label,
                "iteration": None if v.iteration is None else v.iteration + 1,
                "parent": run.versions[v.parent].short if v.parent in run.versions else v.parent,
                "reason": cut(v.evaluator_message or v.details.get("deadEnd") or "") or "not recorded",
                "tried": cut(change_label(v, 400)) or "not recorded",
            }
        )
    return rows[:limit] if limit else rows


# ---------------------------------------------------------------- code and diff

_DEF = {
    "python": re.compile(r"^(\s*)(?:async\s+)?(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)"),
    "julia": re.compile(r"^(\s*)(?:function|macro|struct|mutable\s+struct)\s+([A-Za-z_][A-Za-z0-9_!.]*)"),
}


def outline(source: str, language: str) -> list[dict]:
    """Top-level and nested definitions: name, first line, last line (1-based)."""
    pattern = _DEF.get(language, _DEF["python"])
    lines = source.splitlines()
    found = []
    for i, line in enumerate(lines):
        match = pattern.match(line)
        if match:
            found.append({"name": match.group(2), "indent": len(match.group(1)), "start": i + 1})
    for n, item in enumerate(found):
        end = len(lines)
        for later in found[n + 1:]:
            if later["indent"] <= item["indent"]:
                end = later["start"] - 1
                break
        while end > item["start"] and not lines[end - 1].strip():
            end -= 1
        item["end"] = end
    return found


def diff_summary(lines: list[str], new_source: str | None, language: str) -> dict:
    """Added and removed line counts, and the definitions of the new source the changes fall in."""
    added = sum(1 for line in lines if line.startswith("+") and not line.startswith("+++"))
    removed = sum(1 for line in lines if line.startswith("-") and not line.startswith("---"))
    touched: dict[str, int] = {}
    if new_source:
        defs = outline(new_source, language)
        new_line = 0
        for line in lines:
            header = re.match(r"^@@ -\d+(?:,\d+)? \+(\d+)", line)
            if header:
                new_line = int(header.group(1))
                continue
            if line.startswith(("+++", "---")):
                continue
            if line.startswith("+") or line.startswith("-"):
                position = new_line if line.startswith("+") else max(new_line, 1)
                inside = [d for d in defs if d["start"] <= position <= d["end"]]
                name = inside[-1]["name"] if inside else "(module level)"
                touched[name] = touched.get(name, 0) + 1
            if not line.startswith("-"):
                new_line += 1
    return {"added": added, "removed": removed, "definitions": sorted(touched.items(), key=lambda kv: -kv[1])}


def _npz_step_curves(path) -> dict[str, list[float]]:
    """Read carried per-step RMSE arrays from a staged rollout archive without recomputing from fp16 frames."""
    try:
        import numpy as np
    except ImportError:
        return {}
    curves: dict[str, list[float]] = {}
    try:
        with np.load(path, allow_pickle=False) as z:
            if "val_per_step_rmse" in z:
                arr = np.asarray(z["val_per_step_rmse"], dtype=np.float64).reshape(-1)
                vals = [float(x) for x in arr if math.isfinite(float(x))]
                if vals:
                    curves["mean over validation cases"] = vals
            n_samples = int(z["n_samples"]) if "n_samples" in z else 0
            for idx in range(min(n_samples, 3)):
                key = f"val_per_step_rmse_{idx}"
                if key not in z:
                    continue
                arr = np.asarray(z[key], dtype=np.float64).reshape(-1)
                vals = [float(x) for x in arr if math.isfinite(float(x))]
                if vals:
                    curves[f"Sample {idx + 1}"] = vals
    except Exception:
        return {}
    return curves


def step_curves(run: Run, version_id: str) -> dict[str, list]:
    """Per-step error curves of a version: one per rendered case, else the scorer's mean curve or rollout NPZ."""
    version = run.versions.get(version_id)
    if version is None:
        return {}
    curves = {}
    for clip in version.clips:
        if clip.rmse:
            curves[clip.label] = list(clip.rmse)
    if not curves and isinstance(version.details.get("perStepRmse"), list):
        values = [v for v in version.details["perStepRmse"] if isinstance(v, (int, float))]
        if values:
            curves["mean over validation cases"] = values
    if not curves:
        npz_path = run.rollout_npz_path(version_id)
        if npz_path is not None:
            curves = _npz_step_curves(npz_path)
    return curves
