"""Viewer data: the files the AutoSim results page loads, read from run directories.

``python -m autosim_render viewer-data`` reads one JSON request on stdin::

    {"runs": ["<run dir>", ...], "out": "<dir>"}

and writes, for each dataset of each run (``docs/protocols/viewer-data.md`` lists every field)::

    <out>/runs.json                     the runs the page offers: key, title, label, versions, rollout kind
    <out>/<key>/run.json                versions, lineage, metrics, texts, code, mappings, rollout series
    <out>/<key>/rollout/<version>.json  2D prediction and error frames of one version (PNG sprites), for 2D fields
    <out>/<key>/views/...               files listed in the run's views/manifest.json
    <out>/<key>/code/<version>.<ext>    a displayed program that no file of the run directory holds
    <out>/<key>/media/<file>            rollout clips of <run>/viz/, used when no rollout arrays exist

It prints ``{"ok": true, "out": ..., "runs": [...], "warnings": [...]}``. The files hold only
relative paths, so an output directory can be moved or published. The run directory is only read: the KB and its write-ahead log are copied to a temporary directory and opened read-only.

Every setting comes from the run itself: the display of the rollouts from the shape of the stored
arrays and the dataset's ``ProblemSpec`` (``render_profile``, ``calendar_scalars``), titles from the
application's display name and the dataset description, the default metric from ``run.json``
``defaultMetrics``, metric names and directions from the seed's ``metricDefinitions``.
"""

from __future__ import annotations

import base64
import datetime
import hashlib
import io
import json
import math
import os
import re
import shutil
import sqlite3
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from autosim_eval.version_ids import parse_version_id

SCHEMA = "autosim-viewer-data/1"
#: 2D trajectories kept per version (the run retains three validation samples).
MAX_SAMPLES = 3
#: Validation examples kept per version in a series view.
MAX_CASES = 8
#: Metric rows of a dataset.
MAX_METRICS = 40

FRIENDLY = {
    "objectiveScore": "Selection objective",
    "valRmse": "RMSE",
    "testRmse": "RMSE",
    "trainRmse": "RMSE",
    "valNormalizedRmse": "Normalized RMSE",
    "trainNormalizedRmse": "Normalized RMSE",
    "valFirstStepRmse": "RMSE at the first step",
    "valLastStepRmse": "RMSE at the last step",
    "valSpectralPenalty": "Spectral penalty",
    "valEnergyFraction": "Energy fraction",
    "valDynamicsPenalty": "Dynamics penalty",
    "valVariancePenalty": "Variance penalty",
    "terminalStateCorrelation": "Terminal state correlation",
    "terminalRmse": "Terminal RMSE",
    "valHomogenizedBaselineRmse": "Homogenized baseline RMSE",
}
HIGHER_HINTS = ("corr", "correlation", "skill", "ss", "r2", "fraction")
LOWER_HINTS = ("rmse", "mae", "mse", "crps", "loss", "nll", "error", "penalty", "dist")
#: Keys whose values are identifiers or file paths: version ids in them keep their stored form.
RENAME_SKIP = {"id", "parents", "parent", "bestId", "attemptId", "versionsWithRollout", "clips", "key",
               "datasetId", "versionId", "codeFile", "generatedViews", "runStatus", "path", "viewer"}
STATUS_KEYS = ("status", "startedAt", "updatedAt", "refreshSeconds", "datasetId", "iteration", "totalIterations",
               "phase", "phaseKey", "elapsedSeconds", "agentSeconds", "evalSeconds", "tokens", "lastIteration",
               "lastError", "lastFailure", "recentLines")
DISCOVERIES_HEADING = re.compile(r"^\s*#{1,6}\s*What the run found\s*\n+", re.IGNORECASE)
DISCOVERIES_FOOTER = re.compile(r"\n*\s*_Written after iteration (\d+) of the run\._\s*$")


# ------------------------------------------------------------------------------------------ input


def read_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


def read_text(path: Path) -> str:
    try:
        return path.read_text()
    except (OSError, UnicodeDecodeError):
        return ""


def finite(x: Any) -> float | None:
    if isinstance(x, bool) or x is None:
        return None
    if isinstance(x, (int, float)) and math.isfinite(x):
        return float(x)
    return None


def json_list(value: Any) -> list:
    try:
        out = json.loads(value) if isinstance(value, str) else value
    except ValueError:
        return []
    return out if isinstance(out, list) else []


def json_dict(value: Any) -> dict:
    try:
        out = json.loads(value) if isinstance(value, str) else value
    except ValueError:
        return {}
    return out if isinstance(out, dict) else {}


def _stat(path: Path) -> os.stat_result | None:
    try:
        return path.stat()
    except FileNotFoundError:
        return None


class KbCopy:
    """A read-only connection to a copy of the run's KB (with its WAL and SHM files), so a running
    run is never touched and committed WAL content is visible."""

    def __init__(self, run_dir: Path):
        self.tmp = Path(tempfile.mkdtemp(prefix="autosim-viewer-kb-"))
        sources = [run_dir / f"kb.sqlite{suffix}" for suffix in ("", "-wal", "-shm")]

        def state() -> list:
            return [(p.name, st.st_size, st.st_mtime_ns) for p in sources if (st := _stat(p))]

        # A running run writes the KB while it is copied: the copy is taken again (at most three
        # times) until no file changed during it.
        for _ in range(3):
            before = state()
            for p in sources:
                (self.tmp / p.name).unlink(missing_ok=True)
                if p.exists():
                    try:
                        shutil.copyfile(p, self.tmp / p.name)
                    except FileNotFoundError:  # the WAL was checkpointed away meanwhile
                        pass
            if state() == before:
                break
        else:
            shutil.rmtree(self.tmp, ignore_errors=True)
            raise RuntimeError(f"{run_dir / 'kb.sqlite'} changed during each of three copies; try again")
        self.con = sqlite3.connect(f"file:{self.tmp / 'kb.sqlite'}?mode=ro", uri=True)

    def rows(self, table: str, where: str = "", args: tuple = ()) -> list[dict]:
        cols = [r[1] for r in self.con.execute(f"pragma table_info({table})")]
        if not cols:
            return []
        return [dict(zip(cols, r)) for r in self.con.execute(f"select * from {table} {where}", args)]

    def close(self) -> None:
        self.con.close()
        shutil.rmtree(self.tmp, ignore_errors=True)


def read_trace(run_dir: Path) -> list[dict]:
    """The rows of ``trace.jsonl``, one per attempt; a torn last line is skipped."""
    out = []
    for line in read_text(run_dir / "trace.jsonl").splitlines():
        if line.strip():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict):
                out.append(row)
    return out


def read_seed(run_dir: Path, run_json: dict) -> dict:
    """The seed the run started from: ``run.json`` ``seed.path`` (relative to the run directory when
    not absolute), else ``application-seed.json`` beside the KB (a bundle moved to another place)."""
    path = (run_json.get("seed") or {}).get("path") if isinstance(run_json.get("seed"), dict) else None
    for candidate in ([run_dir / path] if path else []) + [run_dir / "application-seed.json"]:
        seed = read_json(candidate)
        if isinstance(seed, dict):
            return seed
    return {}


def load_specs(run_json: dict, warnings: list[str]) -> dict:
    """The ``ProblemSpec`` of each dataset of the run's application directories (``run.json``
    ``spec.applications``), loaded into a private registry. Empty when a directory is gone or fails
    to load: the reader then infers the display from the stored arrays alone."""
    dirs = ((run_json.get("spec") or {}).get("applications")) or []
    if not dirs:
        return {}
    try:
        import dataset_registry  # noqa: PLC0415 - the data plane directory is on sys.path
    except Exception as exc:  # noqa: BLE001 - display facts only
        warnings.append(f"the dataset registry did not load ({type(exc).__name__}: {exc}); display inferred from the arrays")
        return {}
    specs: dict = {}
    for d in dirs:
        if not (Path(d) / "__init__.py").is_file():
            warnings.append(f"application directory {d} of run.json not found; display inferred from the arrays")
            continue
        try:
            dataset_registry.load_application(d, registry=specs)
        except Exception as exc:  # noqa: BLE001 - display facts only
            warnings.append(f"application directory {d} did not load ({type(exc).__name__}: {exc}); display inferred from the arrays")
    return specs


# ------------------------------------------------------------------------------------ version ids


def short_id(version_id: str) -> str:
    parsed = parse_version_id(version_id)
    return f"V{parsed.number}" if parsed else version_id


def version_number(version_id: str) -> int:
    parsed = parse_version_id(version_id)
    return parsed.number if parsed else 0


def version_renamer(dataset_ids: list[str], own: str, older_ids: bool = False):
    """A function that names the version ids of the run in a text as people read them: ``V<n>`` for
    the dataset of the bundle, ``<dataset> V<n>`` for the other datasets of the run. Both stored forms
    (``<dataset>-v<n>`` and ``<dataset>-s<nnn>``) are renamed; other words are left alone. With
    ``older_ids`` (a run whose versions have the older ``<dataset>-s<nnn>`` form), a bare ``s<nnn>``,
    as agents of such runs wrote it, is renamed ``V<n>`` too."""
    if not dataset_ids:
        return lambda text: text
    names = "|".join(re.escape(d) for d in sorted(dataset_ids, key=len, reverse=True))
    pattern = re.compile(rf"\b({names})-(?:v(\d+)|s(\d{{3}}))\b")
    bare = re.compile(r"(?<![\w-])s(\d{3})\b")

    def sub(m: re.Match) -> str:
        n = int(m.group(2) or m.group(3))
        return f"V{n}" if m.group(1) == own else f"{m.group(1)} V{n}"

    def text(value: str) -> str:
        value = pattern.sub(sub, value)
        return bare.sub(lambda m: f"V{int(m.group(1))}", value) if older_ids else value

    def rename(obj: Any, key: str | None = None) -> Any:
        if key in RENAME_SKIP:
            return obj
        if isinstance(obj, str):
            return obj if obj.startswith("data:") else text(obj)
        if isinstance(obj, dict):
            return {k: rename(v, k) for k, v in obj.items()}
        if isinstance(obj, list):
            return [rename(x, key) for x in obj]
        return obj

    return rename


# ---------------------------------------------------------------------------------------- texts


def section(markdown: str, heading: str) -> str:
    """The body of the ``## <heading>`` section of a prompt, up to the next level-2 heading."""
    lines = markdown.splitlines()
    try:
        start = lines.index(f"## {heading}") + 1
    except ValueError:
        return ""
    end = next((i for i in range(start, len(lines)) if lines[i].startswith("## ")), len(lines))
    return "\n".join(lines[start:end]).strip()


def dataset_description(run_dir: Path, rows: list[dict], seed_description: str) -> str:
    """The problem description given to the agent: the ``## Dataset description`` section of the
    modification prompt (``attempts/<id>/prompt.md``) of the dataset's first attempt. The KB keeps the
    description as the selection call rewrote it, so the prompt is the record of what the agent was
    given. A description with level-2 headings of its own is taken whole from the seed when the
    prompt starts with it."""
    for row in sorted(rows, key=lambda r: r.get("iteration", 0)):
        prompt = read_text(run_dir / "attempts" / str(row.get("attemptId", "")) / "prompt.md")
        if not prompt:
            continue
        text = section(prompt, "Dataset description")
        if text.startswith("(withheld"):
            return ""
        marker = "## Dataset description\n"
        rest = prompt[prompt.find(marker) + len(marker):] if marker in prompt else ""
        if seed_description and rest.startswith(seed_description.strip()):
            return seed_description.strip()
        return text
    return seed_description.strip()


def title_and_task(description: str, display_name: str, dataset_id: str) -> tuple[str, str]:
    """Header title and task line: the application's display name (else the first heading of the
    description, else the dataset id), and the first paragraph of the description after its heading."""
    heading, paragraphs = "", []
    for block in re.split(r"\n\s*\n", description.strip()):
        b = block.strip()
        if not b:
            continue
        if b.startswith("#") and not heading and not paragraphs:
            heading = re.sub(r"^#+\s*", "", b.splitlines()[0]).strip()
            rest = "\n".join(b.splitlines()[1:]).strip()
            if rest:
                paragraphs.append(rest)
            continue
        if not b.startswith("#"):
            paragraphs.append(b)
    if heading.startswith(f"{dataset_id}:"):
        heading = heading[len(dataset_id) + 1:].strip()
    title = display_name or (heading[:1].upper() + heading[1:] if heading else "") or dataset_id
    task = " ".join(paragraphs[0].split()) if paragraphs else ""
    return title, task


def discoveries(run_dir: Path) -> tuple[str, int | None]:
    """The run summary (``analysis-content/discoveries.md``) without the heading of files written
    by earlier versions, and the iteration of its closing line ``_Written after iteration N of the
    run._`` (removed from the text) or None."""
    text = DISCOVERIES_HEADING.sub("", read_text(run_dir / "analysis-content" / "discoveries.md"))
    m = DISCOVERIES_FOOTER.search(text)
    if not m:
        return text.strip(), None
    return text[:m.start()].strip(), int(m.group(1))


def summary_run_lines(text: str) -> list[str]:
    """The list lines of the ``## Run`` section of ``summary.md``."""
    part = text.split("\n## Run\n", 1)
    if len(part) != 2:
        return []
    body = part[1].split("\n## ", 1)[0]
    return [ln[2:].strip() for ln in body.splitlines() if ln.startswith("- ")][:12]


# ---------------------------------------------------------------------------------------- metrics


def metric_direction(key: str, declared: dict) -> str:
    if declared.get(key, {}).get("direction") in ("lower", "higher"):
        return declared[key]["direction"]
    low = key.lower()
    if any(h in low for h in LOWER_HINTS):
        return "lower"
    if any(h in low for h in HIGHER_HINTS):
        return "higher"
    return "lower"


def metric_group(key: str) -> str:
    if key.startswith("test"):
        return "test"
    if key.startswith("train"):
        return "train"
    return "validation"


def metric_label(key: str, declared: dict) -> str:
    if declared.get(key, {}).get("title"):
        return declared[key]["title"]
    if key in FRIENDLY:
        return FRIENDLY[key]
    if "::" in key:
        base, chan = key.split("::", 1)
        base = base.replace("PerChannel", "")
        base_label = FRIENDLY.get(base) or re.sub(r"(?<!^)([A-Z])", r" \1", re.sub(r"^(val|test|train)", "", base)).strip()
        return f"{base_label} · {chan}"
    words = re.sub(r"(?<!^)([A-Z])", r" \1", re.sub(r"^(val|test|train)", "", key)).strip()
    return words[:1].upper() + words[1:] if words else key


def declared_metrics(seed: dict, run_dir: Path, dataset_id: str) -> dict:
    """Metrics the problem declares: the seed's ``applications[].metricDefinitions[<dataset>]`` and
    the goal metrics copied to ``problem/<dataset>/metrics/*.json``. Earlier sources win per field;
    disabled metrics are dropped."""
    sources: list[dict] = []
    for app in seed.get("applications") or []:
        sources.append(((app.get("metricDefinitions") or {}).get(dataset_id)) or {})
    mdir = run_dir / "problem" / dataset_id / "metrics"
    for f in sorted(mdir.glob("*.json")) if mdir.is_dir() else []:
        sources.append(read_json(f, {}) or {})
    declared: dict = {}
    for src in sources:
        if not isinstance(src, dict):
            continue
        items = list(src.get("metrics") or [])
        keys = src.get("keys")
        if isinstance(keys, dict):
            items += [{"name": k, **(v if isinstance(v, dict) else {})} for k, v in keys.items()]
        elif isinstance(keys, list):
            items += [k if isinstance(k, dict) else {"name": k} for k in keys]
        for m in items:
            name = m.get("name") if isinstance(m, dict) else None
            if not name:
                continue
            cur = declared.setdefault(name, {})
            for k, v in m.items():
                if v not in (None, "") and k not in cur:
                    cur[k] = v
    return {k: m for k, m in declared.items() if m.get("enabled", True)}


def select_metric_keys(all_keys: set[str], declared: dict, first: list[str]) -> list[str]:
    keys: list[str] = []

    def add(k: str) -> None:
        if k in all_keys and k not in keys:
            keys.append(k)

    for k in [*first, "objectiveScore", "valRmse", *declared]:
        add(k)
    for k in sorted(all_keys):
        if k.startswith("valRmsePerChannel::"):
            add(k)
    for k in ("valNormalizedRmse", "trainRmse", "trainNormalizedRmse", "testRmse"):
        add(k)
    for k in sorted(all_keys):
        if k.startswith(("trainRmsePerChannel::", "testRmsePerChannel::")):
            add(k)
    return keys[:MAX_METRICS]


# --------------------------------------------------------------------------------------- rollouts


def png_data_uri(frames: np.ndarray) -> str:
    """frames: (T, H, W) uint8 -> vertical sprite PNG as a data URI."""
    from PIL import Image  # noqa: PLC0415 - only 2D fields need it

    t, h, w = frames.shape
    img = Image.fromarray(np.ascontiguousarray(frames.reshape(t * h, w)), mode="L")
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def quantize(a: np.ndarray, lo: float, hi: float) -> np.ndarray:
    span = hi - lo if hi > lo else 1.0
    return np.clip(np.round((np.nan_to_num(a, nan=lo) - lo) / span * 255.0), 0, 255).astype(np.uint8)


# The error frames of a version are encoded around zero on their own scale, so a version with a
# small error shows its pattern: 128 is zero, 1 and 255 are -scale and +scale (larger errors are
# clipped to them), 0 marks a value that is not finite. The scale is the 99.5th percentile of the
# absolute error of the frames (the largest absolute error when that percentile is zero).
ERROR_PERCENTILE = 99.5


def error_scale(err: np.ndarray) -> float:
    a = np.abs(err[np.isfinite(err)])
    if not a.size:
        return 0.0
    s = float(np.percentile(a, ERROR_PERCENTILE))
    return s if s > 0 else float(a.max())


def signed_frames(err: np.ndarray, scale: float) -> np.ndarray:
    with np.errstate(all="ignore"):
        q = np.clip(np.round(128.0 + 127.0 * err / scale), 1, 255) if scale > 0 else np.full(err.shape, 128.0)
    return np.where(np.isfinite(err), q, 0).astype(np.uint8)


def rms_per_step(err: np.ndarray, axes: tuple) -> list[float | None]:
    with np.errstate(all="ignore"):
        return [finite(float(x)) for x in np.sqrt(np.nanmean(err.astype(np.float64) ** 2, axis=axes))]


def scored_per_step(z) -> list[float | None] | None:
    """The scorer's per-step validation RMSE over all scored windows (``val_per_step_rmse``)."""
    if "val_per_step_rmse" not in z.files:
        return None
    return [finite(float(x)) for x in np.asarray(z["val_per_step_rmse"], dtype=np.float64).ravel()]


def rollout_layout(truth: np.ndarray, spec: Any) -> str:
    """How to draw a dataset from one stored truth array ``[T, *spatial, C]``: ``series`` when it has
    no spatial extent (every spatial axis of size 1), ``profile1d`` for one spatial axis, for a 2D
    field with one row, or for a dataset whose ``ProblemSpec.render_profile`` declares a profile tiled
    over the first spatial axis, else ``field2d`` (a 3D field shows the mid-plane of its last axis)."""
    spatial = [int(s) for s in truth.shape[1:-1]]
    big = [s for s in spatial if s > 1]
    if not big:
        return "series"
    prof = getattr(spec, "render_profile", None) if spec is not None else None
    if len(spatial) == 1 or (len(spatial) == 2 and (spatial[0] == 1 or (isinstance(prof, dict) and prof))):
        return "profile1d"
    return "field2d"


def plane(a: np.ndarray) -> np.ndarray:
    """``[T, *spatial, C]`` as ``[T, H, W, C]``: a 3D field as the mid-plane of its last spatial axis."""
    if a.ndim == 5:
        return np.take(a, a.shape[3] // 2, axis=3)
    return a


def slice_note(truth: np.ndarray) -> str | None:
    if truth.ndim != 5:
        return None
    n = truth.shape[3]
    return f"z={n // 2} mid-plane slice (x-y plane)"


def calendar_label(spec: Any, scalars: np.ndarray) -> str | None:
    """The date of the last input frame of a sample, for a dataset that declares ``calendar_scalars``
    (``YYYY-MM-DD`` with ``calendar_step_days``, else ``YYYY-MM``); None otherwise."""
    if spec is None or not getattr(spec, "calendar_scalars", False):
        return None
    sc = np.asarray(scalars, dtype=np.float64).ravel()
    end = len(spec.scalar_names) if getattr(spec, "forcing_scalar_names", None) else sc.size
    if end < 2 or sc.size < end or not np.all(np.isfinite(sc[end - 2:end])):
        return None
    year, second = int(round(sc[end - 2])), int(round(sc[end - 1]))
    if int(getattr(spec, "calendar_step_days", 0) or 0) > 0:
        if not (1 <= year <= 9000 and 1 <= second <= 366):
            return None
        return (datetime.date(year, 1, 1) + datetime.timedelta(days=second - 1)).isoformat()
    return f"{year:04d}-{second:02d}" if 1 <= second <= 12 else None


def sample_label(kind: str, z, i: int, spec: Any) -> str:
    sc = z[f"scalars_{i}"] if f"scalars_{i}" in z.files else None
    date = calendar_label(spec, sc) if sc is not None else None
    if date:
        return f"Forecast from {date}"
    ids = np.asarray(z["sample_ids"]).ravel() if "sample_ids" in z.files else np.arange(i + 1)
    n = int(ids[i]) + 1 if i < ids.size else i + 1
    return {"series": f"Validation example {n}", "profile1d": f"Validation window {n}"}.get(kind, f"Validation trajectory {n}")


def time_axis(z, spec: Any) -> tuple[float, str]:
    dt = float(np.asarray(z["dt"]).ravel()[0]) if "dt" in z.files and np.asarray(z["dt"]).size else 1.0
    prof = getattr(spec, "render_profile", None) if spec is not None else None
    unit = str(prof.get("lead_unit") or "") if isinstance(prof, dict) else ""
    # Rollouts store dt as float64 converted from float32 data (0.1 becomes 0.10000000149011612):
    # six significant digits give back the value the data was written with.
    dt = float(f"{dt:.6g}") if math.isfinite(dt) and dt > 0 else 1.0
    return dt, (unit or "step")


def build_field2d(versions: list[dict], npzs: dict[str, Path], out_dir: Path, spec: Any) -> dict | None:
    first = np.load(next(iter(npzs.values())), allow_pickle=True)
    n = min(int(first["n_samples"]), MAX_SAMPLES)
    fields = [str(x) for x in first["field_names"]]
    dt, unit = time_axis(first, spec)
    samples, ranges = [], []
    for i in range(n):
        truth = plane(first[f"truth_{i}"].astype(np.float32))
        lo = [float(np.nanpercentile(truth[..., c], 0.5)) for c in range(truth.shape[-1])]
        hi = [float(np.nanpercentile(truth[..., c], 99.5)) for c in range(truth.shape[-1])]
        ranges.append((lo, hi))
        samples.append({
            "index": i,
            "label": sample_label("field2d", first, i, spec),
            "steps": int(truth.shape[0]),
            "height": int(truth.shape[1]),
            "width": int(truth.shape[2]),
            "range": [[lo[c], hi[c]] for c in range(len(lo))],
            "truth": [png_data_uri(quantize(truth[..., c], lo[c], hi[c])) for c in range(truth.shape[-1])],
        })
    per_version: dict[str, dict] = {}
    rollout_out = out_dir / "rollout"
    rollout_out.mkdir(parents=True, exist_ok=True)
    for vid, path in npzs.items():
        z = np.load(path, allow_pickle=True)
        vs, step_err, chan_step = [], [], [[] for _ in fields]
        for i in range(n):
            if f"pred_{i}" not in z.files:
                continue
            truth = first[f"truth_{i}"].astype(np.float64)
            pred = z[f"pred_{i}"].astype(np.float64)
            t = min(len(truth), len(pred))
            err = pred[:t] - truth[:t]
            space = tuple(range(1, err.ndim - 1))
            with np.errstate(all="ignore"):
                for c in range(len(fields)):
                    chan_step[c].append(np.nanmean(err[..., c] ** 2, axis=space))
                step_err.append(np.nanmean(err ** 2, axis=tuple(range(1, err.ndim))))
            lo, hi = ranges[i]
            p, e = plane(pred[:t]), plane(err)
            scales = [error_scale(e[..., c]) for c in range(len(fields))]
            vs.append({
                "pred": [png_data_uri(quantize(p[..., c], lo[c], hi[c])) for c in range(len(fields))],
                "error": [png_data_uri(signed_frames(e[..., c], scales[c])) for c in range(len(fields))],
                "errorScale": scales,
            })
        if not vs:
            continue
        (rollout_out / f"{vid}.json").write_text(json.dumps({"versionId": vid, "samples": vs}))
        tmin = min(len(a) for a in step_err)
        with np.errstate(all="ignore"):
            retained = [finite(float(x)) for x in np.sqrt(np.mean([a[:tmin] for a in step_err], axis=0))]
        per_version[vid] = {"valRmse": scored_per_step(z) or retained}
        for c, name in enumerate(fields):
            tc = min(len(a) for a in chan_step[c])
            with np.errstate(all="ignore"):
                per_version[vid][f"valRmsePerChannel::{name}"] = [
                    finite(float(x)) for x in np.sqrt(np.mean([a[:tc] for a in chan_step[c]], axis=0))]
    return {
        "kind": "field2d",
        "fields": fields,
        "origin": "upper",
        "dt": dt,
        "timeUnit": unit,
        "samples": samples,
        "versionsWithRollout": [v["id"] for v in versions if v["id"] in per_version],
        "perStep": per_version,
        "sliceNote": slice_note(first["truth_0"]),
    }


def profile(a: np.ndarray) -> np.ndarray:
    """``[T, X, C]`` or ``[T, Y, X, C]`` as the first channel's profile ``[T, X]`` (the mean over the
    repeated first axis of a tiled profile)."""
    a = np.asarray(a, dtype=np.float64)[..., 0]
    return np.round(a.mean(axis=1) if a.ndim == 3 else a, 4)


def build_profile1d(versions: list[dict], npzs: dict[str, Path], spec: Any) -> dict | None:
    first = np.load(next(iter(npzs.values())), allow_pickle=True)
    n = min(int(first["n_samples"]), MAX_SAMPLES)
    prof = getattr(spec, "render_profile", None) if spec is not None else None
    prof = prof if isinstance(prof, dict) else {}
    fields = [str(x) for x in first["field_names"]] if "field_names" in first.files else ["value"]
    samples = []
    for i in range(n):
        truth = profile(first[f"truth_{i}"])
        start = profile(first[f"data_in_{i}"])[-1] if f"data_in_{i}" in first.files else None
        samples.append({"index": i, "label": sample_label("profile1d", first, i, spec), "truth": truth.tolist(),
                        "start": start.tolist() if start is not None else None})
    nx = len(samples[0]["truth"][0])
    x0, dx = float(prof.get("x0", 0) or 0), float(prof.get("dx", 1) or 1)
    dt, unit = time_axis(first, spec)
    pred, per_step = {}, {}
    for vid, path in npzs.items():
        z = np.load(path, allow_pickle=True)
        pred[vid] = [profile(z[f"pred_{i}"]).tolist() for i in range(n) if f"pred_{i}" in z.files]
        scored = scored_per_step(z)
        if scored:
            per_step[vid] = {"valRmse": scored}
    return {
        "kind": "profile1d",
        "fields": fields,
        "x": [round(x0 + dx * k, 6) for k in range(nx)],
        "xLabel": str(prof.get("xlabel") or "Position"),
        "yLabel": str(prof.get("ylabel") or fields[0]),
        "steps": len(samples[0]["truth"]),
        "dt": dt,
        "timeUnit": unit,
        "samples": samples,
        "pred": pred,
        "versionsWithRollout": [v["id"] for v in versions if v["id"] in pred],
        "perStep": per_step,
    }


def build_series(versions: list[dict], npzs: dict[str, Path], spec: Any, n_examples: int | None) -> dict | None:
    first = np.load(next(iter(npzs.values())), allow_pickle=True)
    n = min(int(first["n_samples"]), MAX_CASES)
    fields = [str(x) for x in first["field_names"]] if "field_names" in first.files else []
    flat = lambda a: np.asarray(a, dtype=np.float64).reshape(a.shape[0], -1)  # noqa: E731 - [T, C]
    targets = [flat(first[f"truth_{i}"]) for i in range(n)]
    channels = fields if len(fields) == targets[0].shape[1] else [f"channel {c + 1}" for c in range(targets[0].shape[1])]
    dt, unit = time_axis(first, spec)
    per_version: dict[str, dict] = {}
    case_pred: dict[str, list] = {}
    for vid, path in npzs.items():
        z = np.load(path, allow_pickle=True)
        preds = [flat(z[f"pred_{i}"]) for i in range(n) if f"pred_{i}" in z.files]
        if len(preds) != n:
            continue
        t = min(min(len(p) for p in preds), min(len(g) for g in targets))
        err = np.stack([p[:t] - g[:t] for p, g in zip(preds, targets)])     # [case, T, C]
        per_version[vid] = {"valRmse": scored_per_step(z) or rms_per_step(err, (0, 2))}
        for c, lab in enumerate(channels):
            per_version[vid][f"channel::{lab}"] = rms_per_step(err[..., c:c + 1], (0, 2))
        case_pred[vid] = [np.round(p, 5).tolist() for p in preds]
    return {
        "kind": "series",
        "output": fields[0] if len(fields) == 1 else "state",
        "channels": channels,
        "steps": int(targets[0].shape[0]),
        "dt": dt,
        "timeUnit": unit,
        "cases": [{"index": i, "label": sample_label("series", first, i, spec)} for i in range(n)],
        "caseTarget": [np.round(g, 5).tolist() for g in targets],
        "casePred": case_pred,
        "versionsWithRollout": [v["id"] for v in versions if v["id"] in per_version],
        "perStep": per_version,
        "nExamples": n_examples or n,
    }


def build_clips(versions: list[dict], media_dir: Path, out_dir: Path) -> dict | None:
    """Rendered clips in ``<run>/viz/`` (``autosim viz animate --out-dir <run>/viz``), used when the
    run stored no rollout arrays."""
    if not media_dir.is_dir():
        return None
    clips = {}
    for v in versions:
        # `<id>.mp4` for one trajectory, `<id>.<n>.mp4` for several; other files of viz/ are not clips.
        named = re.compile(rf"{re.escape(v['id'])}(\.\d+)?\.mp4")
        hits = sorted((p for p in media_dir.glob(f"{v['id']}*.mp4") if named.fullmatch(p.name)),
                      key=lambda p: (p.name.count("."), p.name))
        if hits:
            (out_dir / "media").mkdir(parents=True, exist_ok=True)
            shutil.copy2(hits[0], out_dir / "media" / hits[0].name)
            clips[v["id"]] = f"media/{hits[0].name}"
    if not clips:
        return None
    return {"kind": "clip", "clips": clips, "clipLayout": "Observed | Simulated | Error",
            "versionsWithRollout": [v["id"] for v in versions if v["id"] in clips]}


def rollout_files(run_dir: Path, versions: list[dict], admitted_rows: dict[str, dict]) -> dict[str, Path]:
    """The stored rollout of each version: the file the admitted attempt's trace row names
    (``rolloutArtifact``), else ``rollouts/<version>@*.npz``."""
    root = run_dir / "rollouts"
    out: dict[str, Path] = {}
    for v in versions:
        named = (admitted_rows.get(v["id"]) or {}).get("rolloutArtifact")
        hits = [root / named] if isinstance(named, str) and named else []
        hits += sorted(root.glob(f"{v['id']}@*.npz")) if root.is_dir() else []
        hit = next((p for p in hits if p.is_file()), None)
        if hit:
            out[v["id"]] = hit
    return out


def build_rollout(run_dir: Path, out_dir: Path, versions: list[dict], admitted_rows: dict[str, dict], spec: Any,
                  n_examples: int | None, warnings: list[str]) -> dict | None:
    npzs = rollout_files(run_dir, versions, admitted_rows)
    if npzs:
        try:
            with np.load(next(iter(npzs.values())), allow_pickle=True) as first:
                truth = first["truth_0"] if "truth_0" in first.files else None
            if truth is not None:
                layout = rollout_layout(truth, spec)
                if layout == "series":
                    return build_series(versions, npzs, spec, n_examples)
                if layout == "profile1d":
                    return build_profile1d(versions, npzs, spec)
                return build_field2d(versions, npzs, out_dir, spec)
        except Exception as exc:  # noqa: BLE001 - one unreadable artifact leaves the metrics shown
            warnings.append(f"rollouts not shown ({type(exc).__name__}: {exc})")
    return build_clips(versions, run_dir / "viz", out_dir)


# --------------------------------------------------------------------------------- generated views


def generated_views(run_dir: Path, out_dir: Path, dataset_id: str) -> dict | None:
    """Views that the application's ``view_*`` functions wrote (``views/manifest.json``, schema
    ``autosim-views/1``); the listed files and the optional viewer module are copied."""
    manifest = read_json(run_dir / "views" / "manifest.json", None)
    if not isinstance(manifest, dict) or manifest.get("schema") != "autosim-views/1":
        return None
    ds = (manifest.get("datasets") or {}).get(dataset_id) or {}
    views_root = (run_dir / "views").resolve()

    def copy(rel: str) -> str | None:
        src = (views_root / rel).resolve()
        if not rel or not src.is_file() or views_root not in src.parents:
            return None
        dst = out_dir / "views" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        return f"views/{rel}"

    versions = {}
    for vid, rec in (manifest.get("versions") or {}).items():
        if not isinstance(rec, dict) or rec.get("datasetId", dataset_id) != dataset_id:
            continue
        views = []
        for view in rec.get("views") or []:
            files = [{"path": p, "kind": f.get("kind", "other")} for f in view.get("files") or [] if (p := copy(f.get("path", "")))]
            views.append({"name": view.get("name"), "title": view.get("title") or view.get("name"),
                          "caption": view.get("caption") or "", "error": view.get("error"), "files": files})
        versions[vid] = {"label": rec.get("label") or short_id(vid), "error": rec.get("error"), "views": views}
    if not versions:
        return None
    return {"views": ds.get("views") or [], "viewer": copy(ds["viewer"]) if ds.get("viewer") else None, "versions": versions}


def run_status(run_dir: Path) -> dict | None:
    """The run's live status file (``status.json``, schema ``autosim-run-status/1``), when present."""
    st = read_json(run_dir / "status.json", None)
    if not isinstance(st, dict) or st.get("schema") != "autosim-run-status/1":
        return None
    return {k: st.get(k) for k in STATUS_KEYS}


# ------------------------------------------------------------------------------------------ code


EXTENSIONS = {"python": "py", "julia": "jl"}


def program(run_dir: Path, attempt_id: str | None, mapping: dict | None, kb_code: str, language: str) -> tuple[str, str, str | None]:
    """The program of a version, its origin and the file of the run directory that holds it.

    The candidates are the attempt's ``attempts/<id>/candidate.<ext>`` (origin ``attempt``) and the
    KB copy (origin ``kb``); the one whose SHA-256 the mapping records wins (its line ranges refer to
    it), else the attempt file. The file is None when no file of the run holds the chosen text."""
    ext = EXTENSIONS.get(language, "py")
    rel = f"attempts/{attempt_id}/candidate.{ext}" if attempt_id else None
    file_text = read_text(run_dir / rel) if rel else ""
    options = [(t, o) for t, o in ((file_text, "attempt"), (kb_code, "kb")) if t.strip()]
    if not options:
        return "", "kb", None
    want = (mapping or {}).get("sourceSha256")
    text, origin = next(((t, o) for t, o in options if want and hashlib.sha256(t.encode()).hexdigest() == want), options[0])
    return text, origin, rel if file_text.strip() and file_text.strip() == text.strip() else None


def language_of(sim: dict, attempt_id: str | None, run_dir: Path) -> str:
    lang = str(sim.get("language") or "")
    if lang in EXTENSIONS:
        return lang
    if attempt_id and (run_dir / "attempts" / attempt_id / "candidate.jl").is_file():
        return "julia"
    return "python"


# ------------------------------------------------------------------------------------------ build


def run_key(run_dir: Path) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", run_dir.name).strip("-.") or "run"


def replace_viewer_dir(out_dir: Path) -> None:
    """Empty ``out_dir`` for a new write. Only an empty directory or one this reader wrote (its
    ``run.json`` carries the schema) is replaced; anything else, a run directory among them, is
    refused."""
    if out_dir.exists() or out_dir.is_symlink():
        marker = read_json(out_dir / "run.json") if out_dir.is_dir() and not out_dir.is_symlink() else None
        written = isinstance(marker, dict) and marker.get("schema") == SCHEMA
        if not written and not (out_dir.is_dir() and not out_dir.is_symlink() and not any(out_dir.iterdir())):
            raise ValueError(f"{out_dir} exists and is not viewer data; give another output directory")
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)


def split_text(spec: Any, trace: list[dict] | None = None) -> str:
    """Split sizes from the dataset's ``ProblemSpec`` (or ``predictExamples`` in trace); empty without one."""
    if spec is None:
        return ""
    if getattr(spec, "protocol", "rollout") == "predict":
        ex = next((r.get("predictExamples") for r in (trace or []) if isinstance(r.get("predictExamples"), dict)), None)
        if isinstance(ex, dict) and all(k in ex for k in ("train", "val")):
            parts = [f"{ex['train']} training, {ex['val']} validation"]
            if "test" in ex:
                parts.append(f"and {ex['test']} held-out test")
            return " ".join(parts) + " examples"
        return ""
    parts = [f"{getattr(spec, 'n_train', 0)} training, {getattr(spec, 'n_val', 0)} validation and "
             f"{getattr(spec, 'n_test', 0)} held-out test samples"]
    if getattr(spec, "n_steps_input", None) and getattr(spec, "rollout_horizon", None):
        parts.append(f"{spec.n_steps_input} input frames, forecast of {spec.rollout_horizon} steps")
    return "; ".join(parts)


def build_dataset(run_dir: Path, key: str, out_dir: Path, ctx: dict, dataset: dict) -> dict:
    kb: KbCopy = ctx["kb"]
    dataset_id = dataset["id"]
    warnings: list[str] = ctx["warnings"]
    spec = ctx["specs"].get(dataset_id)
    seed, run_json, status = ctx["seed"], ctx["run_json"], ctx["status"]
    replace_viewer_dir(out_dir)

    trace = [r for r in ctx["trace"] if r.get("datasetId") == dataset_id]
    admitted_rows = {r["simulationId"]: r for r in trace
                     if (r.get("decision") or {}).get("admitted") is True and r.get("simulationId")}
    analyses = {a["producedSimulationId"]: a for a in kb.rows("analyses", "where datasetId = ?", (dataset_id,))
                if a.get("producedSimulationId")}
    parents: dict[str, list[str]] = {}
    for r in kb.rows("lineage"):
        parents.setdefault(r["childId"], []).append(r["parentId"])
    ac = run_dir / "analysis-content"
    tracking = read_json(ac / "parameters.json", {}) or {}
    params_by_version = {v.get("versionId"): v for v in tracking.get("versions", []) if isinstance(v, dict)}

    versions = []
    all_keys: set[str] = set()
    metrics_by_id: dict[str, dict] = {}
    for s in kb.rows("simulations", "where datasetId = ?", (dataset_id,)):
        vid = s["id"]
        metrics = json_dict(s.get("metrics"))
        metrics_by_id[vid] = metrics
        all_keys |= {k for k, v in metrics.items() if finite(v) is not None}
        row = admitted_rows.get(vid) or {}
        attempt_id = row.get("attemptId")
        language = language_of(s, attempt_id, run_dir)
        mapping = read_json(ac / "mappings" / f"{vid}.json")
        mapping = mapping if isinstance(mapping, dict) else None
        code, origin, rel = program(run_dir, attempt_id, mapping, s.get("runCode") or "", language)
        if rel:
            code_file = {"base": "run", "path": rel}
        else:
            rel = f"code/{vid}.{EXTENSIONS.get(language, 'py')}"
            (out_dir / "code").mkdir(exist_ok=True)
            (out_dir / rel).write_text(code)
            code_file = {"base": "data", "path": rel}
        proposal = row.get("proposal") if isinstance(row.get("proposal"), dict) else {}
        tracked = params_by_version.get(vid) or {}
        versions.append({
            "id": vid,
            "short": short_id(vid),
            "number": version_number(vid),
            "iteration": row.get("iteration") if isinstance(row.get("iteration"), int) else None,
            "parents": parents.get(vid, []),
            "status": "admitted",
            "tier": s.get("mcTier"),
            "language": language,
            "createdAt": s.get("createdAt"),
            "attemptId": attempt_id,
            "metrics": metrics,
            "notes": s.get("notes") or "",
            "modification": str(proposal.get("change") or "").strip()
                            or str((analyses.get(vid) or {}).get("proposedChange") or "").strip(),
            "code": code,
            "codeOrigin": origin,
            "codeFile": code_file,
            "mapping": mapping,
            "parameters": tracked.get("parameters", {}),
            "terms": tracked.get("terms", []),
        })
    versions.sort(key=lambda v: (v["createdAt"] or "", v["number"]))

    rejected = []
    for r in trace:
        if (r.get("decision") or {}).get("admitted") is not False:
            continue
        ev = r.get("eval") if isinstance(r.get("eval"), dict) else {}
        parent = ((r.get("exploration") or {}).get("parentId") or (r.get("selection") or {}).get("parentId")
                  or next(iter(((r.get("proposal") or {}).get("parentSimulationIds") or [])), None)
                  or next(iter(r.get("declaredParents") or []), None))
        msg = str(ev.get("message") or "").strip()
        summary = r.get("summary") if isinstance(r.get("summary"), dict) else {}
        rejected.append({
            "id": f"rejected-{r.get('iteration')}",
            "iteration": r.get("iteration"),
            "attemptId": r.get("attemptId"),
            "parent": parent,
            "reason": msg.split("\n", 1)[0][:240],
            "detail": msg[:1200],
            "summary": str(summary.get("text") or "") if summary.get("target") == "journal" else "",
            "modification": str((r.get("proposal") or {}).get("change") or "").strip(),
        })

    # metrics
    declared = declared_metrics(seed, run_dir, dataset_id)
    default_metric = str(((run_json.get("defaultMetrics") or {}).get(dataset_id) or {}).get("metric") or "")
    if default_metric not in all_keys:
        default_metric = "valRmse" if "valRmse" in all_keys else ""
    metric_keys = select_metric_keys(all_keys, declared, [default_metric] if default_metric else [])
    default_metric = default_metric or (metric_keys[0] if metric_keys else "valRmse")
    selection_metric = "objectiveScore" if "objectiveScore" in all_keys else "valRmse"
    metric_meta = []
    for k in metric_keys:
        d = declared.get(k, {})
        metric_meta.append({
            "key": k,
            "label": metric_label(k, declared),
            "description": d.get("description") or "",
            "unit": d.get("unit") or "",
            "direction": metric_direction(k, declared),
            "group": metric_group(k),
            "custom": bool(d) and not d.get("builtin", False),
            "selection": k == selection_metric,
        })
    for v in versions:
        v["metrics"] = {k: finite(v["metrics"].get(k)) for k in metric_keys}

    # reported version: the last attempt's record of the version the run reports
    best = next((r["reportedVersion"].get("simulationId") for r in reversed(trace)
                 if isinstance(r.get("reportedVersion"), dict)), None)
    if best not in {v["id"] for v in versions}:
        lower = metric_direction(default_metric, declared) == "lower"
        scored = [v for v in versions if v["metrics"].get(default_metric) is not None]
        best = ((min if lower else max)(scored, key=lambda v: v["metrics"][default_metric])["id"]) if scored else None

    n_examples = None
    if best and finite(metrics_by_id.get(best, {}).get("valNScoredIc")):
        n_examples = int(metrics_by_id[best]["valNScoredIc"])
    rollout = build_rollout(run_dir, out_dir, versions, admitted_rows, spec, n_examples, warnings)

    seed_ds = next((d for d in seed.get("datasets") or [] if isinstance(d, dict) and d.get("id") == dataset_id), {})
    display_name = next((str((a.get("displayNames") or {}).get(dataset_id) or "") for a in seed.get("applications") or []
                         if (a.get("displayNames") or {}).get(dataset_id)), "") or str(getattr(spec, "display_name", "") or "")
    description = dataset_description(run_dir, trace, str(seed_ds.get("description") or ""))
    title, task = title_and_task(description, display_name, dataset_id)
    goal = read_json(run_dir / "problem" / dataset_id / "goal.json", {}) or {}
    disc, disc_iteration = discoveries(run_dir)
    metrics_json = ctx["metrics_json"]
    tokens = None
    by_call = metrics_json.get("tokensByCall") if isinstance(metrics_json.get("tokensByCall"), dict) else {}
    t_in = sum(int(c.get("inputTokens") or 0) for c in by_call.values() if isinstance(c, dict))
    t_out = sum(int(c.get("outputTokens") or 0) for c in by_call.values() if isinstance(c, dict))
    if t_in or t_out:
        tokens = {"input": t_in, "output": t_out}
    spec_run = run_json.get("spec") if isinstance(run_json.get("spec"), dict) else {}
    agent = str(spec_run.get("agent") or ",".join(spec_run.get("agents") or []))
    duration = finite(metrics_json.get("durationMs"))
    info = {
        "runId": run_json.get("runId"),
        "startedAt": run_json.get("startedAt"),
        "agent": Path(agent).name if "/" in agent else agent,
        "language": spec_run.get("modelLang"),
        "durationS": duration / 1000.0 if duration is not None else finite((status or {}).get("elapsedSeconds")),
        "tokens": tokens,
        "iterations": len(trace),
        "admitted": len(versions),
        "rejected": len(rejected),
        "lines": summary_run_lines(read_text(run_dir / "summary.md")),
        "source": run_dir.name,
        "git": (run_json.get("git") or {}).get("sha") if isinstance(run_json.get("git"), dict) else None,
    }
    continuation = run_json.get("continuation") if isinstance(run_json.get("continuation"), dict) else None

    bundle = {
        "schema": SCHEMA,
        "key": key,
        "title": title,
        "description": task,
        "datasetId": dataset_id,
        "datasetDescription": description,
        "fieldNames": json_list(dataset.get("fieldNames")),
        "goal": {k: goal.get(k) for k in ("question", "hypothesis", "criteria") if goal.get(k)},
        "split": split_text(spec, trace),
        "info": info,
        "defaultMetric": default_metric,
        "selectionMetric": selection_metric,
        "metrics": metric_meta,
        "bestId": best,
        "versions": versions,
        "rejected": rejected,
        "rollout": rollout,
        "timeLabel": "Forecast step",
        "discoveries": disc,
        "discoveriesAfterIteration": disc_iteration,
        "summary": read_text(ac / "plain-summary.md").strip(),
        "generatedViews": generated_views(run_dir, out_dir, dataset_id),
        "runStatus": status,
        "continuation": continuation,
        "parameterTracking": {"parameters": tracking.get("parameters", []), "categories": tracking.get("categories", [])},
    }
    older_ids = any(re.search(r"-s\d{3}$", v["id"]) for v in versions)
    bundle = version_renamer(ctx["dataset_ids"], dataset_id, older_ids)(bundle)
    (out_dir / "run.json").write_text(json.dumps(bundle, separators=(",", ":"), allow_nan=False))
    return {"key": key, "title": title, "description": task, "label": title, "datasetId": dataset_id,
            "versions": len(versions), "rollout": rollout["kind"] if rollout else "none"}


def export_run(run_dir: Path, out: Path, used_keys: set[str], warnings: list[str]) -> list[dict]:
    """Write the viewer data of every dataset of one run; returns the ``runs.json`` entries."""
    if not (run_dir / "kb.sqlite").is_file():
        raise ValueError(f"{run_dir} is not a run directory (no kb.sqlite)")
    run_json = read_json(run_dir / "run.json", {}) or {}
    kb = KbCopy(run_dir)
    try:
        datasets = kb.rows("datasets")
        order = [d.get("id") for d in (run_json.get("spec") or {}).get("datasets") or [] if isinstance(d, dict)]
        datasets.sort(key=lambda d: (order.index(d["id"]) if d["id"] in order else len(order), d.get("createdAt") or ""))
        ctx = {
            "kb": kb, "warnings": warnings, "run_json": run_json, "seed": read_seed(run_dir, run_json),
            "trace": read_trace(run_dir), "status": run_status(run_dir),
            "metrics_json": read_json(run_dir / "metrics.json", {}) or {},
            "specs": load_specs(run_json, warnings), "dataset_ids": [d["id"] for d in datasets],
        }
        base = run_key(run_dir)
        entries = []
        for d in datasets:
            stem = base if len(datasets) == 1 else f"{base}-{d['id']}"
            key, n = stem, 2
            while key in used_keys:
                key, n = f"{stem}-{n}", n + 1
            used_keys.add(key)
            entries.append(build_dataset(run_dir, key, out / key, ctx, d))
        return entries
    finally:
        kb.close()


def export(req: dict[str, Any]) -> dict[str, Any]:
    """The ``viewer-data`` request: write the viewer data of the listed runs into ``out``."""
    runs = [Path(os.path.abspath(os.path.expanduser(p))) for p in req.get("runs") or []]
    if not runs or not req.get("out"):
        return {"ok": False, "error": "viewer-data: give 'runs' (run directories) and 'out' (output directory)"}
    out = Path(os.path.abspath(os.path.expanduser(req["out"])))
    out.mkdir(parents=True, exist_ok=True)
    warnings: list[str] = []
    entries: list[dict] = []
    used: set[str] = set()
    try:
        for run_dir in runs:
            entries += export_run(run_dir, out, used, warnings)
    except Exception as exc:  # noqa: BLE001 - reported to the caller as one line
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}", "warnings": warnings}
    (out / "runs.json").write_text(json.dumps({"schema": SCHEMA, "title": "AutoSim runs", "runs": entries}, indent=1))
    return {"ok": True, "out": str(out), "runs": entries, "warnings": warnings}
