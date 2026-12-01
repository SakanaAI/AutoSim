"""Load one AutoSim run directory into typed records and dataframes.

The loader reads whatever the run directory holds and never executes candidate code:

* ``kb.sqlite``: simulations, lineage, analyses, datasets, and, when present, the
  ``explanations``, ``journal`` and ``comparisons`` tables;
* ``trace.jsonl``: one line per attempt, admitted or rejected;
* ``explanations/index.json`` (schema ``autosim.explanation-artifacts/v1``) or the earlier
  ``notebooks/index.json`` (schema ``autosim.notebook-artifacts/v2``): per-version records with
  source, explanation, metrics and media;
* ``run.json``, ``metrics.json``, ``result.json``, ``summary.md``;
* rendered clips in ``viz/<simulation id>.<case>.mp4`` and in extra media directories.

Three generations of runs are recognized (``Run.era``):

* ``paper``: knowledge base and trace only; the summary text is ``simulations.notes``;
* ``notebooks``: adds ``notebooks/`` with per-version explanations and media;
* ``explanations``: the knowledge base holds an ``explanations`` table (and possibly
  ``journal`` and ``comparisons``), and the bundle holds ``explanations/``.
"""

from __future__ import annotations

import difflib
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from .kb import KnowledgeBase
from .slim import _read_index, _slim_trace_row, slim_copy

EXPLANATION_SECTIONS = ("model", "changes", "evidence", "limits")
# Direction words of the KB metric catalog and of application metric files; "neutral" records none.
_DIRECTIONS = {"lower": "lower", "min": "lower", "minimize": "lower", "higher": "higher", "max": "higher", "maximize": "higher", "toward1": "one"}
_BUILTIN_LABELS = {
    "valRmse": "Validation RMSE",
    "trainRmse": "Training RMSE",
    "testRmse": "Test RMSE",
    "objectiveScore": "Selection objective",
}
_SOURCE_SUFFIX = {"python": "py", "julia": "jl"}
VIDEO_SUFFIXES = (".mp4", ".webm", ".gif")
PROGRAM_LINES = "programLines"


@dataclass
class Clip:
    """One rendered case of a version: a rollout clip with its preview image, or a still image only."""

    label: str
    video: Path | None = None
    preview: Path | None = None
    steps: list | None = None  # rollout steps of the per-step error curve
    rmse: list | None = None  # per-step error of this case, from the scorer
    rmse_label: str = ""
    error_unit: str = ""
    case_id: str = ""  # the recorded case id ("case-0"), or one made from a file name
    generated_label: bool = False  # the label was made by the loader, not recorded by the run


@dataclass
class Version:
    """One attempt of the search: an admitted program version or a rejected attempt."""

    id: str
    short: str
    label: str
    dataset: str
    status: str  # "admitted" or "rejected"
    iteration: int | None = None
    parent: str | None = None
    attempt: str | None = None
    language: str = ""
    created: str | None = None
    summary: str = ""
    hypothesis: str = ""
    change: str = ""
    explanation: dict | None = None
    explanation_path: Path | None = None
    evaluator_message: str = ""
    tier: str = ""
    lineage_rationale: str = ""
    clips: list[Clip] = field(default_factory=list)
    source_path: Path | None = None
    details: dict = field(default_factory=dict)

    @property
    def admitted(self) -> bool:
        return self.status == "admitted"


_UNKNOWN_UNITS = {"", "unknown", "n/a", "na", "none", "?", "not recorded", "unspecified", "unreported", "not reported"}


def display_unit(unit, dimensionless: bool = True) -> str:
    """The unit as a label shows it: empty for an unknown or unrecorded unit ("unknown", "n/a", ...)
    and, with ``dimensionless``, for a pure number ("1", "-", "dimensionless")."""
    text = str(unit or "").strip()
    low = text.lower()
    if low in _UNKNOWN_UNITS or low.startswith("unknown"):
        return ""
    if dimensionless and low in ("1", "-", "dimensionless", "unitless"):
        return ""
    return text


def _read_json(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _loads(text, default):
    if text in (None, ""):
        return default
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return default


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def _short(version_id: str, dataset: str) -> str:
    prefix = f"{dataset}-"
    return version_id[len(prefix):] if dataset and version_id.startswith(prefix) else version_id


def _trace_version_id(row: dict) -> str:
    sim = row.get("simulationId") or f"attempt-{row.get('attemptId', '')[:8]}"
    if (row.get("decision") or {}).get("admitted"):
        return sim
    return f"{sim}-rejected-i{row.get('iteration')}"


class Run:
    """A run directory read into memory. Construct with :func:`open_run`."""

    def __init__(self, root: Path, key: str | None = None, label: str | None = None, media_dirs=()):
        self.root = Path(root).resolve()
        self.key = key or self.root.name
        self.label = label or self.key
        self.media_dirs = [Path(p).resolve() for p in media_dirs]
        self.kb: KnowledgeBase | None = KnowledgeBase(self.root / "kb.sqlite") if (self.root / "kb.sqlite").is_file() else None
        self.artifact_dir: Path | None = None
        self.artifact_schema: str | None = None
        for name in ("explanations", "notebooks"):
            index_path = self.root / name / "index.json"
            index = _read_index(slim_copy(index_path, "index")) if index_path.is_file() else None
            if isinstance(index, dict) and isinstance(index.get("versions"), list):
                self.artifact_dir, self.artifact_schema, self._index = self.root / name, index.get("schema"), index
                break
        else:
            self._index = None
        self.run_info = _read_json(self.root / "run.json") or {}
        self.run_metrics = _read_json(self.root / "metrics.json") or {}
        self.result = _read_json(self.root / "result.json") or {}
        self.summary_md = (self.root / "summary.md").read_text() if (self.root / "summary.md").is_file() else ""
        self._trace = self._read_trace()
        self.versions: dict[str, Version] = {}
        self._metric_rows: list[dict] = []
        self._metric_labels: dict[str, str] = {}
        self._kb_sources: dict[str, str] = {}
        # Metric directions the run recorded ("lower", "higher" or "one"): the problem's metric
        # definitions (problem/<dataset>/metrics/*.json) first, then the KB metric catalog.
        self.metric_directions: dict[str, str] = {}
        self._load_versions()
        self._attach_media()
        self._add_program_lengths()
        self.metrics = pd.DataFrame(self._metric_rows, columns=["version", "key", "value", "source"])
        if not self.metrics.empty:
            self.metrics = self.metrics.drop_duplicates(["version", "key"], keep="first")
        # The goal of each dataset (problem/<dataset>/goal.json) and the problem's own metrics.
        self.goals: list[dict] = []
        self._problem_metrics: list[str] = []
        self._load_metric_definitions()
        self.goals = self._load_goals()
        self.datasets = self._load_datasets()
        # A rejected attempt without an evaluator message: the dataset's recorded dead end for it.
        dead_ends = [str(t) for d in self.datasets for t in (d.get("deadEnds") or [])]
        for v in self.versions.values():
            if not v.admitted and not v.evaluator_message:
                sim = v.id.split("-rejected-")[0]
                hit = next((t for t in dead_ends if sim in t), None)
                if hit:
                    v.details["deadEnd"] = hit
        self.journal = self._load_journal()
        self.comparisons = self._load_comparisons()
        self.era = self._detect_era()

    # ------------------------------------------------------------------ loading

    def _read_trace(self) -> list[dict]:
        path = self.root / "trace.jsonl"
        rows = []
        if path.is_file():
            path = slim_copy(path, "trace")
            with path.open() as handle:
                for line in handle:
                    try:
                        row = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(row, dict):
                        rows.append(_slim_trace_row(row))
        return rows

    def _add_metric(self, version: str, key: str, value, source: str, label: str | None = None):
        number = _number(value)
        if number is None:
            return
        self._metric_rows.append({"version": version, "key": key, "value": number, "source": source})
        if label and key not in self._metric_labels:
            self._metric_labels[key] = label

    def _load_versions(self) -> None:
        # 1. Per-version artifact records (all attempts, with explanations and media).
        if self._index:
            for record in self._index["versions"]:
                vid = record.get("versionId")
                if not vid:
                    continue
                dataset = record.get("datasetId", "")
                status = "admitted" if record.get("status") == "admitted" else "rejected"
                version = Version(
                    id=vid,
                    short=_short(vid, dataset),
                    label=record.get("displayId") or _short(vid, dataset),
                    dataset=dataset,
                    status=status,
                    iteration=record.get("iteration"),
                    parent=record.get("parentId"),
                    attempt=record.get("attemptId"),
                    language=record.get("language", ""),
                    explanation=record.get("explanation") or None,
                    evaluator_message=record.get("evaluatorMessage") or "",
                    tier=(record.get("protocol") or {}).get("admissionTier", ""),
                )
                if record.get("source") and (self.artifact_dir / record["source"]).is_file():
                    version.source_path = self.artifact_dir / record["source"]
                if record.get("explanationPath"):
                    version.explanation_path = self.artifact_dir / record["explanationPath"]
                for case in (record.get("media") or {}).get("cases") or []:
                    if case.get("video") or case.get("preview"):
                        version.clips.append(
                            Clip(
                                label=case.get("label") or case.get("id") or "case",
                                video=self.artifact_dir / case["video"] if case.get("video") else None,
                                preview=self.artifact_dir / case["preview"] if case.get("preview") else None,
                                steps=case.get("steps"),
                                rmse=case.get("rmse"),
                                rmse_label=case.get("rmseLabel") or "",
                                error_unit=case.get("errorUnit") or "",
                                case_id=str(case.get("id") or ""),
                                generated_label=not case.get("label"),
                            )
                        )
                protocol = record.get("protocol") or {}
                version.details["objectiveName"] = protocol.get("objectiveName")
                version.details["protocol"] = protocol
                self._add_metric(vid, "objectiveScore", protocol.get("objectiveScore"), "index", protocol.get("objectiveName"))
                for metric in record.get("metrics") or []:
                    self._add_metric(vid, metric.get("key"), metric.get("value"), "index", metric.get("label"))
                self.versions[vid] = version

        # 2. The trace: every attempt, including runs without per-version artifacts.
        by_attempt = {v.attempt: v for v in self.versions.values() if v.attempt}
        for row in self._trace:
            vid = _trace_version_id(row)
            version = by_attempt.get(row.get("attemptId")) or self.versions.get(vid)
            admitted = bool((row.get("decision") or {}).get("admitted"))
            if version is None:
                dataset = row.get("datasetId", "")
                version = Version(
                    id=vid,
                    short=_short(vid, dataset),
                    label=_short(vid, dataset) if admitted else f"failed attempt {int(row.get('iteration', 0)) + 1}",
                    dataset=dataset,
                    status="admitted" if admitted else "rejected",
                    iteration=row.get("iteration"),
                    attempt=row.get("attemptId"),
                    language=row.get("language", ""),
                )
                parents = (row.get("proposal") or {}).get("parentSimulationIds") or row.get("declaredParents") or []
                version.parent = (row.get("selection") or {}).get("parentId") or (parents[0] if parents else None)
                self.versions[vid] = version
            version.created = version.created or row.get("ts")
            version.tier = version.tier or (row.get("decision") or {}).get("tier", "")
            proposal = row.get("proposal") or {}
            version.hypothesis = version.hypothesis or proposal.get("hypothesis", "")
            version.change = version.change or proposal.get("change", "")
            summary = (row.get("summary") or {}).get("text")
            if summary and not version.summary:
                version.summary = summary
            if not version.summary and row.get("attemptId"):
                reply_summary = self.root / "attempts" / row["attemptId"] / "reply_summary.md"
                if reply_summary.is_file():
                    text = reply_summary.read_text().strip()
                    if text:
                        version.summary = text
            version.details.setdefault("agent", row.get("agent"))
            version.details.setdefault("timingMs", row.get("timingMs"))
            version.details.setdefault("tokens", row.get("tokens"))
            evaluation = row.get("eval") or {}
            for key, value in evaluation.items():
                self._add_metric(version.id, key, value, "trace")
            if isinstance(evaluation.get("valPerStepRmse"), list):
                version.details.setdefault("perStepRmse", evaluation["valPerStepRmse"])
            if isinstance(evaluation.get("fitParameters"), dict):
                version.details.setdefault("fitParameters", evaluation["fitParameters"])
            if version.source_path is None and row.get("attemptId"):
                for suffix in ("py", "jl"):
                    candidate = self.root / "attempts" / row["attemptId"] / f"candidate.{suffix}"
                    if candidate.is_file():
                        version.source_path = candidate
                        break

        # 3. The knowledge base: admitted simulations, lineage, proposals, explanations.
        if self.kb is None:
            return
        kb = self.kb
        if kb.has("simulations", "id"):
            for row in kb.rows("SELECT * FROM simulations ORDER BY createdAt"):
                vid = row["id"]
                dataset = row.get("datasetId", "")
                version = self.versions.get(vid)
                if version is None:
                    version = Version(id=vid, short=_short(vid, dataset), label=_short(vid, dataset), dataset=dataset, status="admitted")
                    self.versions[vid] = version
                version.language = version.language or row.get("language") or ""
                version.created = version.created or row.get("createdAt")
                if row.get("notes") and not version.summary:
                    version.summary = row["notes"]
                if row.get("runCode"):
                    self._kb_sources[vid] = row["runCode"]
                version.details["tags"] = _loads(row.get("tags"), [])
                version.details["kbStatus"] = row.get("status")
                version.details["mcTier"] = row.get("mcTier")
                for key, value in _loads(row.get("metrics"), {}).items():
                    self._add_metric(vid, key, value, "kb")
                for key, value in _loads(row.get("metricValues"), {}).items():
                    if isinstance(value, dict):
                        if key == "heldOutTest::test::held-out":
                            note = _loads(value.get("note"), {})
                            if isinstance(note, dict) and note.get("status"):
                                version.details["heldOutTest"] = {
                                    "status": str(note["status"]),
                                    "fitFallback": bool(note.get("fitFallback", False)),
                                    "reason": note.get("reason"),
                                    "value": value.get("value"),
                                }
                            continue
                        self._add_metric(vid, key.split("::")[0], value.get("value"), "kb")
        if kb.has("lineage", "childId", "parentId"):
            for row in kb.rows("SELECT * FROM lineage"):
                version = self.versions.get(row["childId"])
                if version is not None:
                    version.parent = version.parent or row["parentId"]
                    version.lineage_rationale = version.lineage_rationale or row.get("rationale") or ""
                    version.details.setdefault("relation", row.get("relation"))
        if kb.has("analyses", "producedSimulationId"):
            for row in kb.rows("SELECT * FROM analyses"):
                version = self.versions.get(row.get("producedSimulationId") or "")
                if version is not None:
                    version.hypothesis = version.hypothesis or row.get("hypothesis") or ""
                    version.change = version.change or row.get("proposedChange") or ""
                    version.details.setdefault("diagnostics", row.get("diagnostics"))
                    version.details.setdefault("predictionResults", _loads(row.get("predictionResults"), None))
        if kb.has("explanations", "attemptId"):
            by_attempt = {v.attempt: v for v in self.versions.values() if v.attempt}
            for row in kb.rows("SELECT * FROM explanations ORDER BY iteration"):
                version = by_attempt.get(row["attemptId"]) or self.versions.get(row.get("simulationId") or "")
                if version is None:
                    continue
                text = {k: row.get(k) or "" for k in EXPLANATION_SECTIONS}
                text["codeReferences"] = _loads(row.get("codeReferences"), [])
                if any(text[k] for k in EXPLANATION_SECTIONS):
                    # The KB row is the authoritative store of the newest runs; the index copy is the same text.
                    version.explanation = {**(version.explanation or {}), **{k: v for k, v in text.items() if v}}
                if row.get("summary"):
                    version.explanation = {**(version.explanation or {}), "summary": row["summary"]}
                    if not version.summary:
                        version.summary = row["summary"]
                self._add_kb_media(version, [item for column in ("media", "mediaPaths") for item in (_loads(row.get(column), []) or [])])
                version.details["explanationRow"] = {k: row.get(k) for k in ("attemptId", "iteration", "tier", "parentId", "createdAt")}

    def _add_kb_media(self, version: Version, items: list) -> None:
        """Clips from the media paths of a KB row: each video file is a clip, a PNG of the same stem
        its preview, and a standalone PNG is an image-only case."""
        paths = [item if isinstance(item, str) else (item or {}).get("video") for item in items]
        paths = [Path(p) for p in paths if p]
        previews = {p.stem: p for p in paths if p.suffix.lower() == ".png"}

        def same(file: Path | None, path: Path) -> bool:
            return file is not None and file.name == path.name and file.parent.name == path.parent.name

        videos = [p for p in paths if p.suffix.lower() in VIDEO_SUFFIXES]
        for path in videos:
            existing = next((c for c in version.clips if same(c.video, path)), None)
            if existing is None:
                existing = Clip(label=path.stem.replace("case-", "Validation case "), video=self.root / path, case_id=path.stem, generated_label=True)
                version.clips.append(existing)
            if existing.preview is None and path.stem in previews:
                existing.preview = self.root / previews[path.stem]
        for stem, image in previews.items():
            if stem in {p.stem for p in videos} or any(same(c.preview, image) for c in version.clips):
                continue
            version.clips.append(Clip(label=stem.replace("case-", "Validation case "), preview=self.root / image, case_id=stem, generated_label=True))

    def _attach_media(self) -> None:
        directories = [self.root / "viz", *self.media_dirs]
        pattern = re.compile(r"^(?P<sim>.+)\.(?P<case>\d+)\.(mp4|webm|gif)$")
        found: dict[str, list[tuple[int, Path]]] = {}
        for directory in directories:
            if not directory.is_dir():
                continue
            for path in sorted(directory.iterdir()):
                match = pattern.match(path.name)
                if match and match["sim"] in self.versions:
                    found.setdefault(match["sim"], []).append((int(match["case"]), path))
        for vid, items in found.items():
            version = self.versions[vid]
            if version.clips:
                continue
            seen = {}
            for case, path in items:
                seen.setdefault(case, path)
            n = len(seen)
            version.clips = [Clip(label=f"Validation trajectory {i + 1} of {n}", video=p, case_id=f"case-{case}", generated_label=True) for i, (case, p) in enumerate(sorted(seen.items()))]
        self._attach_named_media(directories)

    def _attach_named_media(self, directories: list[Path]) -> None:
        """Figures and animations rendered after a run: ``<simulation id>.<name>.<png|mp4|webm|gif>``
        with a name that is not a case number (``my_dataset-s003.rollout-summary.mp4``). Each file
        is one case labeled by its name, appended after the version's other cases; videos first."""
        pattern = re.compile(r"^(?P<sim>[^.]+)\.(?P<name>[^.]*[A-Za-z][^.]*)\.(?P<ext>png|mp4|webm|gif)$", re.I)
        named: dict[str, dict[str, Path]] = {}
        for directory in directories:
            if not directory.is_dir():
                continue
            for path in sorted(directory.iterdir()):
                match = pattern.match(path.name)
                if match and match["sim"] in self.versions:
                    named.setdefault(match["sim"], {}).setdefault(path.name, path)
        for vid, files in named.items():
            version = self.versions[vid]
            known = {p.name for c in version.clips for p in (c.video, c.preview) if p is not None}
            ordered = sorted(files.values(), key=lambda p: (p.suffix.lower() not in VIDEO_SUFFIXES, p.name))
            for path in ordered:
                if path.name in known:
                    continue
                raw_name = path.name.split(".")[1]
                label = raw_name.replace("-", " ").replace("_", " ")
                label = label[:1].upper() + label[1:]
                if path.suffix.lower() in VIDEO_SUFFIXES:
                    version.clips.append(Clip(label=label, video=path, case_id=raw_name))
                else:
                    version.clips.append(Clip(label=label, preview=path, case_id=raw_name))

    def _add_program_lengths(self) -> None:
        # A computed metric: non-empty source lines of each admitted version (the central plot's default x).
        for version in self.versions.values():
            if version.admitted:
                text = self.source(version.id)
                if text:
                    lines = sum(1 for line in text.splitlines() if line.strip())
                    self._add_metric(version.id, PROGRAM_LINES, lines, "computed", "Program length (non-empty source lines)")

    def _load_metric_definitions(self) -> None:
        """The problem's metric definitions, ``problem/<dataset id>/metrics/*.json`` (schema
        ``autosim-metrics/1``, written with the goal): a direction stated there is the metric's
        direction, and the title names a metric of the problem (not a built-in one)."""
        for path in sorted(self.root.glob("problem/*/metrics/*.json")):
            data = _read_json(path)
            if not isinstance(data, dict) or not str(data.get("schema", "")).startswith("autosim-metrics/"):
                continue
            for entry in data.get("metrics") or []:
                if not isinstance(entry, dict) or not entry.get("name"):
                    continue
                name = str(entry["name"])
                stated = str(entry.get("direction", "")).lower()
                # "neutral" or "none" (reported-only builtins in autosim-metrics/1): no direction inferred from the name.
                direction = _DIRECTIONS.get(stated) or ("neutral" if stated in ("neutral", "none") else None)
                if direction:
                    self.metric_directions[name] = direction
                if entry.get("title") and not entry.get("builtin"):
                    self._metric_labels[name] = str(entry["title"])
                if not entry.get("builtin") and entry.get("enabled", True) and name not in self._problem_metrics:
                    self._problem_metrics.append(name)

    def _load_goals(self) -> list[dict]:
        """The goal of each dataset, ``problem/<dataset id>/goal.json``: the question the run answers,
        the hypothesis, the criteria of a good answer and the goal metrics."""
        goals = []
        for path in sorted(self.root.glob("problem/*/goal.json")):
            data = _read_json(path)
            if not isinstance(data, dict) or not (data.get("question") or data.get("criteria")):
                continue
            goals.append({
                "datasetId": str(data.get("datasetId") or path.parent.name),
                "question": str(data.get("question") or ""),
                "hypothesis": str(data.get("hypothesis") or ""),
                "criteria": [str(c) for c in data.get("criteria") or [] if isinstance(c, str) and c.strip()],
                "metrics": [str(m) for m in data.get("metrics") or [] if isinstance(m, str)],
            })
        return goals

    @property
    def goal_metric_keys(self) -> list[str]:
        """The goal metrics: those the goal names, then the problem's own metrics (not built in)."""
        return list(dict.fromkeys([m for g in self.goals for m in g["metrics"]] + self._problem_metrics))

    def _load_datasets(self) -> list[dict]:
        if self.kb is None or not self.kb.has("datasets", "id"):
            return [{"id": d} for d in sorted({v.dataset for v in self.versions.values()})]
        out = []
        for row in self.kb.rows("SELECT * FROM datasets"):
            catalog = _loads(row.get("metrics"), [])
            for entry in catalog if isinstance(catalog, list) else []:
                if isinstance(entry, dict) and entry.get("name") and entry.get("interpretation"):
                    self._metric_labels.setdefault(entry["name"], entry["interpretation"])
                direction = _DIRECTIONS.get(str(entry.get("direction", "")).lower()) if isinstance(entry, dict) else None
                if direction and entry.get("name"):
                    self.metric_directions.setdefault(entry["name"], direction)
            out.append(
                {
                    "id": row["id"],
                    "description": row.get("description") or "",
                    "fields": _loads(row.get("fieldNames"), []),
                    "tags": _loads(row.get("tags"), []),
                    "deadEnds": _loads(row.get("deadEnds"), []),
                    "discovered": _loads(row.get("discovered"), []),
                    "notes": row.get("notes") or "",
                    "maxHorizon": row.get("maxHorizon"),
                }
            )
        return out

    def _load_journal(self) -> pd.DataFrame | None:
        if self.kb is not None and "journal" in self.kb.tables:
            return self.kb.query("SELECT * FROM journal")
        return None

    def _load_comparisons(self) -> pd.DataFrame | None:
        if self.kb is not None and "comparisons" in self.kb.tables:
            return self.kb.query("SELECT * FROM comparisons")
        return None

    def _detect_era(self) -> str:
        if (self.kb is not None and "explanations" in self.kb.tables) or (self.artifact_dir is not None and self.artifact_dir.name == "explanations"):
            return "explanations"
        if self.artifact_dir is not None:
            return "notebooks"
        return "paper"

    # ------------------------------------------------------------------ queries

    @property
    def ordered(self) -> list[Version]:
        """Versions in search order (iteration, then creation time, then id)."""
        return sorted(
            self.versions.values(),
            key=lambda v: (v.iteration if v.iteration is not None else 10**9, v.created or "", v.id),
        )

    @property
    def objective_key(self) -> str:
        keys = set(self.metrics["key"]) if not self.metrics.empty else set()
        return "objectiveScore" if "objectiveScore" in keys else "valRmse"

    @property
    def objective_name(self) -> str:
        for version in self.versions.values():
            if version.details.get("objectiveName"):
                return version.details["objectiveName"]
        return self.metric_label(self.objective_key)

    def metric_label(self, key: str) -> str:
        return self._metric_labels.get(key) or _BUILTIN_LABELS.get(key) or key

    def metric(self, version_id: str, key: str) -> float | None:
        if self.metrics.empty:
            return None
        hit = self.metrics[(self.metrics["version"] == version_id) & (self.metrics["key"] == key)]
        return float(hit["value"].iloc[0]) if len(hit) else None

    def metric_keys(self, min_versions: int = 2) -> list[str]:
        """Metric keys with a value on at least ``min_versions`` versions, objective first."""
        if self.metrics.empty:
            return []
        counts = self.metrics.groupby("key", sort=False)["version"].nunique()
        keys = [k for k, n in counts.items() if n >= min_versions]  # first appearance: index order
        objective = self.objective_key
        return ([objective] if objective in keys else []) + [k for k in keys if k != objective]

    def metric_table(self) -> pd.DataFrame:
        """Wide table: one row per version, one column per metric key."""
        if self.metrics.empty:
            return pd.DataFrame()
        return self.metrics.pivot(index="version", columns="key", values="value")

    def best(self) -> str | None:
        values = [(self.metric(v.id, self.objective_key), v.id) for v in self.versions.values() if v.admitted]
        values = [(value, vid) for value, vid in values if value is not None]
        return min(values)[1] if values else None

    def resolve(self, ref: str | None) -> str | None:
        """Map a full id, a short id (``s019``) or a display label to the version id."""
        if not ref:
            return None
        if ref in self.versions:
            return ref
        for version in self.versions.values():
            if ref in (version.short, version.label):
                return version.id
        return None

    def source(self, version_id: str) -> str | None:
        version = self.versions.get(version_id)
        if version is None:
            return None
        if version.source_path is not None and version.source_path.is_file():
            return version.source_path.read_text()
        if version_id in self._kb_sources:
            return self._kb_sources[version_id]
        suffix = _SOURCE_SUFFIX.get(version.language, "txt")
        for directory in ("candidates", "code"):
            candidate = self.root / directory / f"{version_id}.{suffix}"
            if candidate.is_file():
                return candidate.read_text()
        return None

    def rollout_npz_path(self, version_id: str) -> Path | None:
        """Locate the staged rollout archive for ``version_id`` under ``rollouts/``.

        Matches attempt-keyed ``<id>@<attempt8>.npz`` first (the layout written by the evaluator),
        then newest ``<id>@*.npz``, then legacy ``<id>.npz`` and ``<short>.npz``.
        """
        rdir = self.root / "rollouts"
        if not rdir.is_dir():
            return None
        v = self.versions.get(version_id)
        if v and v.attempt:
            tag = re.sub(r"[^0-9a-zA-Z]", "", str(v.attempt))[:8]
            if tag:
                exact = rdir / f"{version_id}@{tag}.npz"
                if exact.is_file():
                    return exact
        # Scan non-recursively so rollouts/rejected/ never shadows an admitted rollout.
        prefixes = [version_id] + ([v.short] if v and v.short != version_id else [])
        for prefix in prefixes:
            matched = []
            for p in rdir.iterdir():
                if not p.is_file() or p.suffix != ".npz":
                    continue
                stem = p.stem
                if stem == prefix or stem.partition("@")[0] == prefix:
                    try:
                        matched.append((p.stat().st_mtime, p.name, p))
                    except OSError:
                        continue
            if matched:
                matched.sort(reverse=True)
                return matched[0][2]
        return None

    def dataset_field_names(self, dataset_id: str | None = None) -> list[str]:
        """Field/channel names declared on the run's dataset metadata."""
        for ds in self.datasets:
            if dataset_id and ds.get("id") != dataset_id:
                continue
            names = ds.get("fields") or ds.get("fieldNames")
            if isinstance(names, list) and names:
                return [str(x) for x in names]
        if dataset_id:
            for ds in self.datasets:
                names = ds.get("fields") or ds.get("fieldNames")
                if isinstance(names, list) and names:
                    return [str(x) for x in names]
        return []

    def explanation_markdown(self, version_id: str) -> str | None:
        version = self.versions.get(version_id)
        if version is None:
            return None
        if version.explanation_path is not None and version.explanation_path.is_file():
            return version.explanation_path.read_text()
        if version.explanation:
            parts = [f"## {name.title()}\n\n{version.explanation[name]}" for name in EXPLANATION_SECTIONS if version.explanation.get(name)]
            return "\n\n".join(parts) or None
        return None

    def stored_comparison(self, child: str, parent: str) -> dict | None:
        """The ``comparisons`` row of a lineage edge, when the knowledge base holds one."""
        if self.comparisons is None or self.comparisons.empty:
            return None
        columns = set(self.comparisons.columns)
        child_col = next((c for c in ("childId", "simulationId", "child", "childAttemptId", "attemptId") if c in columns), None)
        parent_col = next((c for c in ("parentId", "parent") if c in columns), None)
        if child_col is None or parent_col is None:
            return None
        version = self.versions.get(child)
        keys = {child, version.attempt if version else None} - {None}
        hit = self.comparisons[self.comparisons[child_col].isin(keys) & (self.comparisons[parent_col] == parent)]
        return hit.iloc[0].to_dict() if len(hit) else None

    def journal_entries(self, version_id: str) -> list[dict]:
        """Journal rows written for a version's attempt, oldest first: the ``selection`` row of the
        iteration that produced it (why its parent was chosen, and the dataset description written
        then) or the ``tried`` row of a rejected attempt."""
        version = self.versions.get(version_id)
        if self.journal is None or self.journal.empty or version is None or not version.attempt or "attemptId" not in self.journal.columns:
            return []
        rows = self.journal[self.journal["attemptId"] == version.attempt]
        order = [c for c in ("iteration", "id") if c in rows.columns]
        return [{k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in r.items()} for r in (rows.sort_values(order) if order else rows).to_dict("records")]

    def journal_frame(self) -> pd.DataFrame:
        """The whole journal, one row per entry: iteration, kind, version, parent and text."""
        if self.journal is None or self.journal.empty:
            return pd.DataFrame(columns=["iteration", "kind", "version", "parent", "text"])
        by_attempt = {v.attempt: v for v in self.versions.values() if v.attempt}
        rows = []
        for r in self.journal.sort_values([c for c in ("iteration", "id") if c in self.journal.columns]).to_dict("records"):
            version = by_attempt.get(r.get("attemptId"))
            parent = self.versions.get(r.get("parentId") or "")
            rows.append({
                "iteration": (int(r["iteration"]) + 1) if r.get("iteration") is not None and r["iteration"] == r["iteration"] else None,
                "kind": r.get("kind") or "",
                "version": version.label if version else "",
                "parent": parent.label if parent else (r.get("parentId") or ""),
                "text": r.get("text") or "",
            })
        return pd.DataFrame(rows)

    def metric_deltas(self, child: str, parent: str) -> dict[str, dict]:
        """Metric changes of a lineage edge as stored in the ``comparisons`` row (``{key: {parent,
        child, delta}}``); empty when the run stored none."""
        stored = self.stored_comparison(child, parent)
        deltas = _loads(stored.get("metricDeltas"), {}) if stored else {}
        return deltas if isinstance(deltas, dict) else {}

    def diff(self, version_id: str, reference_id: str, context: int = 3) -> list[str]:
        """Unified diff from ``reference_id`` to ``version_id``; the stored diff when one exists."""
        version, reference = self.versions.get(version_id), self.versions.get(reference_id)
        if version is None or reference is None:
            return []
        stored = self.stored_comparison(version_id, reference_id)
        if stored:
            text = next((stored[c] for c in ("diff", "unifiedDiff") if c in stored and stored[c]), None)
            if text:
                return text.splitlines()
        new, old = self.source(version_id), self.source(reference_id)
        if new is None or old is None:
            return []
        return list(
            difflib.unified_diff(old.splitlines(), new.splitlines(), fromfile=reference.label, tofile=version.label, lineterm="", n=context)
        )

    def ancestors(self, version_id: str) -> list[str]:
        out, seen = [], set()
        current = self.versions.get(version_id)
        while current is not None and current.parent and current.parent not in seen:
            seen.add(current.parent)
            out.append(current.parent)
            current = self.versions.get(current.parent)
        return out

    def versions_frame(self) -> pd.DataFrame:
        """One row per version with identity, lineage and the objective."""
        objective = self.objective_key
        return pd.DataFrame(
            [
                {
                    "id": v.id,
                    "short": v.short,
                    "label": v.label,
                    "dataset": v.dataset,
                    "status": v.status,
                    "iteration": v.iteration,
                    "parent": v.parent,
                    "objective": self.metric(v.id, objective),
                    "has_explanation": bool(v.explanation),
                    "clips": len(v.clips),
                    "summary": v.summary,
                }
                for v in self.ordered
            ]
        )

    def availability(self) -> dict[str, bool]:
        """Which interface panels have data in this run."""
        versions = list(self.versions.values())
        return {
            "knowledge_base": self.kb is not None,
            "trace": bool(self._trace),
            "rejected_attempts": any(not v.admitted for v in versions),
            "lineage": any(v.parent for v in versions),
            "source": any(self.source(v.id) for v in versions[:5]) if versions else False,
            "summary": any(v.summary for v in versions),
            "explanations": any(v.explanation for v in versions),
            "media": any(v.clips for v in versions),
            "metrics": not self.metrics.empty,
            "journal": self.journal is not None,
            "comparisons": self.comparisons is not None,
            "development_log": any(d.get("notes") for d in self.datasets),
        }

    def progress(self) -> dict:
        """How far the search got: completed iterations, admitted versions, last attempt time, status.

        Read from the trace (one line per finished attempt) and the knowledge base, so a run that is
        still writing shows the iterations finished at the time it was loaded.
        """
        iterations = {row.get("iteration") for row in self._trace if row.get("iteration") is not None}
        iterations |= {v.iteration for v in self.versions.values() if v.iteration is not None}
        times = [v.created for v in self.versions.values() if v.created]
        status = self.run_metrics.get("status") or self.result.get("status")
        planned = (self.run_info.get("spec") or {}).get("iterations") or self.run_info.get("iterations")
        return {
            "iterations": len(iterations),
            "planned": planned if isinstance(planned, int) else None,
            "attempts": len(self.versions),
            "admitted": sum(v.admitted for v in self.versions.values()),
            "last": max(times) if times else None,
            "status": status,
            "finished": bool(status),
        }


def open_run(path: str | Path, key: str | None = None, label: str | None = None, media_dirs=()) -> Run:
    """Read a run directory (or the directory of a ``kb.sqlite`` path)."""
    path = Path(path).expanduser()
    if path.is_file():
        path = path.parent
    if not path.is_dir():
        raise FileNotFoundError(path)
    return Run(path, key=key, label=label, media_dirs=media_dirs)
