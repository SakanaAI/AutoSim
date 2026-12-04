"""Small run directories of the three generations, written into a temporary directory.

The tables and files follow the shapes AutoSim writes. The loader matches columns by name, so older
layouts load alongside current bundles.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

DATASET = "wave"

SIMULATIONS_DDL = """
CREATE TABLE datasets (id TEXT PRIMARY KEY, accessCode TEXT, description TEXT, tags TEXT, fieldNames TEXT,
  staticFieldNames TEXT, deadEnds TEXT, discovered TEXT, refs TEXT, rubric TEXT, maxHorizon INTEGER,
  notes TEXT, metrics TEXT, createdAt TEXT);
CREATE TABLE simulations (id TEXT PRIMARY KEY, datasetId TEXT, tags TEXT, runCode TEXT, language TEXT,
  capabilityBundle TEXT, capabilityInstanceHash TEXT, capabilityUses TEXT, implementationKind TEXT,
  baseCapabilityHash TEXT, createdByAnalysisId TEXT, mcTier TEXT, metrics TEXT, metricValues TEXT,
  status TEXT, supersededBy TEXT, notes TEXT, createdAt TEXT);
CREATE TABLE lineage (childId TEXT NOT NULL, parentId TEXT NOT NULL, relation TEXT NOT NULL DEFAULT 'refinement',
  rationale TEXT NOT NULL DEFAULT '', PRIMARY KEY (childId, parentId));
CREATE TABLE analyses (id TEXT PRIMARY KEY, datasetId TEXT, hypothesis TEXT, proposedChange TEXT,
  diagnostics TEXT, predictionResults TEXT, producedSimulationId TEXT, status TEXT, createdAt TEXT);
CREATE TABLE kb_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""

EXPLANATIONS_DDL = """
CREATE TABLE explanations (attemptId TEXT PRIMARY KEY, datasetId TEXT NOT NULL, simulationId TEXT,
  iteration INTEGER NOT NULL, datasetIteration INTEGER NOT NULL, admitted INTEGER NOT NULL,
  tier TEXT NOT NULL DEFAULT '', parentId TEXT, summary TEXT NOT NULL DEFAULT '', model TEXT NOT NULL DEFAULT '',
  changes TEXT NOT NULL DEFAULT '', evidence TEXT NOT NULL DEFAULT '', limits TEXT NOT NULL DEFAULT '',
  codeReferences TEXT NOT NULL DEFAULT '[]', media TEXT NOT NULL DEFAULT '[]', createdAt TEXT NOT NULL);
CREATE TABLE journal (id INTEGER PRIMARY KEY, datasetId TEXT NOT NULL, iteration INTEGER NOT NULL,
  datasetIteration INTEGER NOT NULL, kind TEXT NOT NULL, attemptId TEXT, parentId TEXT, text TEXT NOT NULL,
  description TEXT, createdAt TEXT NOT NULL);
CREATE TABLE comparisons (attemptId TEXT PRIMARY KEY, parentId TEXT NOT NULL, datasetId TEXT NOT NULL,
  diff TEXT NOT NULL, changes TEXT NOT NULL DEFAULT '', metricDeltas TEXT NOT NULL DEFAULT '{}', createdAt TEXT NOT NULL);
"""

# Four attempts: s001 (root), s002 (child of s001), a rejected attempt from s002, s003 (child of s002).
ATTEMPTS = [
    {"iteration": 0, "attempt": "a-0001", "sim": "wave-s001", "admitted": True, "parent": None, "val": 0.9},
    {"iteration": 1, "attempt": "a-0002", "sim": "wave-s002", "admitted": True, "parent": "wave-s001", "val": 0.5},
    {"iteration": 2, "attempt": "a-0003", "sim": "wave-s003", "admitted": False, "parent": "wave-s002", "val": None},
    {"iteration": 3, "attempt": "a-0004", "sim": "wave-s003", "admitted": True, "parent": "wave-s002", "val": 0.4},
]


def source_of(i: int) -> str:
    lines = ["import numpy as np", "", "def rollout(x, n):", "    out = []"]
    lines += [f"    damping = {1.0 - 0.1 * i:.1f}", "    for _ in range(n):", "        x = damping * x", "        out.append(x)", "    return np.array(out)"]
    return "\n".join(lines) + "\n"


def _kb(root: Path, *, explanations: bool) -> None:
    conn = sqlite3.connect(root / "kb.sqlite")
    conn.executescript(SIMULATIONS_DDL + (EXPLANATIONS_DDL if explanations else ""))
    conn.execute(
        "INSERT INTO datasets VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (DATASET, "", "A wave damping problem.", "[]", json.dumps(["u"]), "[]", json.dumps(["rejected wave-s003: no change"]),
         json.dumps(["damping near 0.8"]), "[]", None, 8, "Goal: lower RMSE.", json.dumps([{"name": "valRmse", "interpretation": "Validation RMSE"}]), "2026-01-01T00:00:00Z"),
    )
    for n, a in enumerate(a for a in ATTEMPTS if a["admitted"]):
        conn.execute(
            "INSERT INTO simulations (id, datasetId, tags, runCode, language, metrics, metricValues, status, notes, createdAt) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (a["sim"], DATASET, "[]", source_of(a["iteration"]), "python", json.dumps({"valRmse": a["val"], "trainRmse": a["val"] / 2}), "{}", "active",
             f"Summary of {a['sim']} with $x_{{t+1}} = d x_t$.", f"2026-01-01T00:0{a['iteration']}:00Z"),
        )
        if a["parent"]:
            conn.execute("INSERT INTO lineage VALUES (?,?,?,?)", (a["sim"], a["parent"], "refinement", "lower damping"))
        conn.execute(
            "INSERT INTO analyses (id, datasetId, hypothesis, proposedChange, producedSimulationId, status, createdAt) VALUES (?,?,?,?,?,?,?)",
            (f"wave-a00{n + 1}", DATASET, f"Hypothesis for {a['sim']}", f"Change for {a['sim']}", a["sim"], "active", "2026-01-01T00:00:00Z"),
        )
    if explanations:
        for a in ATTEMPTS:
            vid = a["sim"] if a["admitted"] else f"{a['sim']}-rejected-i{a['iteration']}"
            conn.execute(
                "INSERT INTO explanations VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (a["attempt"], DATASET, a["sim"] if a["admitted"] else None, a["iteration"], a["iteration"], int(a["admitted"]), "error",
                 a["parent"], f"Summary {vid}", f"Model of {vid}: $x_{{t+1}} = d x_t$.", f"Changes of {vid}", "Evidence", "Limits", json.dumps(["rollout"]),
                 json.dumps([f"explanations/versions/{vid}/media/case-0.mp4", f"explanations/versions/{vid}/media/case-0.png"]) if a["admitted"] else "[]", "2026-01-01T00:00:00Z"),
            )
            if a["parent"]:  # call 1 writes one selection row per iteration with a chosen parent; call 3 a tried row per rejected attempt
                conn.execute(
                    "INSERT INTO journal (datasetId, iteration, datasetIteration, kind, attemptId, parentId, text, description, createdAt) VALUES (?,?,?,?,?,?,?,?,?)",
                    (DATASET, a["iteration"], a["iteration"], "selection", a["attempt"], a["parent"], f"chose {a['parent']} in iteration {a['iteration']}", "Description.", "2026-01-01T00:00:00Z"),
                )
            if not a["admitted"]:
                conn.execute(
                    "INSERT INTO journal (datasetId, iteration, datasetIteration, kind, attemptId, parentId, text, createdAt) VALUES (?,?,?,?,?,?,?,?)",
                    (DATASET, a["iteration"], a["iteration"], "tried", a["attempt"], a["parent"], f"tried in iteration {a['iteration']}", "2026-01-01T00:00:00Z"),
                )
        conn.execute(
            "INSERT INTO comparisons VALUES (?,?,?,?,?,?,?)",
            ("a-0002", "wave-s001", DATASET, "--- s001\n+++ s002\n@@ -5 +5 @@\n-    damping = 1.0\n+    damping = 0.9", "Stored change text.",
             json.dumps({"valRmse": {"parent": 0.9, "child": 0.5, "delta": -0.4}, "valPersistenceReference": {"parent": 1.0, "child": 1.0, "delta": 0}}), "2026-01-01T00:00:00Z"),
        )
    conn.commit()
    conn.close()


def _trace(root: Path) -> None:
    with (root / "trace.jsonl").open("w") as handle:
        for a in ATTEMPTS:
            row = {
                "iteration": a["iteration"],
                "attemptId": a["attempt"],
                "ts": f"2026-01-01T00:0{a['iteration']}:00Z",
                "datasetId": DATASET,
                "agent": "wave-agent",
                "simulationId": a["sim"],
                "declaredParents": [a["parent"]] if a["parent"] else [],
                "decision": {"admitted": a["admitted"], "tier": "error" if a["admitted"] else "rejected"},
                "eval": {"ran": a["admitted"], "valRmse": a["val"]},
                "proposal": {"parentSimulationIds": [a["parent"]] if a["parent"] else [], "hypothesis": "trace hypothesis", "change": "trace change"},
                "language": "python",
            }
            handle.write(json.dumps(row) + "\n")
        handle.write("not json\n")


def make_paper_run(root: Path) -> Path:
    root.mkdir(parents=True)
    _kb(root, explanations=False)
    _trace(root)
    (root / "candidates").mkdir()
    for a in ATTEMPTS:
        if a["admitted"]:
            (root / "candidates" / f"{a['sim']}.py").write_text(source_of(a["iteration"]))
    (root / "attempts" / "a-0003").mkdir(parents=True)
    (root / "attempts" / "a-0003" / "candidate.py").write_text(source_of(9))
    (root / "viz").mkdir()
    for case in (0, 1):
        (root / "viz" / f"wave-s002.{case}.mp4").write_bytes(b"\x00")
    (root / "run.json").write_text(json.dumps({"runId": "wave-run", "spec": {"agents": ["wave-agent"]}}))
    (root / "metrics.json").write_text(json.dumps({"status": "ok", "iterations": 4, "admitted": 3}))
    return root


def _index(root: Path, directory: str, schema: str) -> None:
    base = root / directory
    versions = []
    for a in ATTEMPTS:
        vid = a["sim"] if a["admitted"] else f"{a['sim']}-rejected-i{a['iteration']}"
        folder = base / "versions" / vid
        (folder / "media").mkdir(parents=True)
        (folder / "source.py").write_text(source_of(a["iteration"] if a["admitted"] else 9))
        (folder / "explanation.md").write_text(f"# {vid}\n\n## Model\n\nModel text $a$.\n")
        record = {
            "versionId": vid,
            "displayId": vid.split("-", 1)[1] if a["admitted"] else f"failed attempt {a['iteration'] + 1}",
            "datasetId": DATASET,
            "iteration": a["iteration"],
            "attemptId": a["attempt"],
            "simulationId": a["sim"],
            "status": "admitted" if a["admitted"] else "rejected",
            "parentId": a["parent"],
            "language": "python",
            "source": f"versions/{vid}/source.py",
            "explanationPath": f"versions/{vid}/explanation.md",
            "metrics": [{"key": "valRmse", "label": "Validation RMSE (index)", "value": a["val"]}] if a["val"] is not None else [],
            "explanation": {"model": f"Index model of {vid}", "changes": "Index changes", "evidence": "", "limits": "", "codeReferences": []},
            "media": {"cases": [{"id": "case-0", "label": "Case 0", "video": f"versions/{vid}/media/case-0.mp4"}]} if a["admitted"] else {"cases": []},
            "protocol": {"objectiveName": "wave objective", "objectiveScore": a["val"]},
        }
        if a["admitted"]:
            (folder / "media" / "case-0.mp4").write_bytes(b"\x00")
        versions.append(record)
    (base / "index.json").write_text(json.dumps({"schema": schema, "versions": versions}))


def make_notebook_run(root: Path) -> Path:
    make_paper_run(root)
    _index(root, "notebooks", "autosim.notebook-artifacts/v2")
    return root


def make_explanation_run(root: Path) -> Path:
    """A run of the newest generation. Synthetic: it carries the SYNTHETIC marker file."""
    root.mkdir(parents=True)
    (root / "SYNTHETIC").write_text("Invented data for tests and demonstrations; no AutoSim search produced it.\n")
    _kb(root, explanations=True)
    _trace(root)
    for a in ATTEMPTS:
        if a["admitted"]:
            folder = root / "explanations" / "versions" / a["sim"] / "media"
            folder.mkdir(parents=True)
            (folder / "case-0.mp4").write_bytes(b"\x00")
            (folder / "case-0.png").write_bytes(b"\x89PNG")
    return root
