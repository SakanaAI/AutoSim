"""Viewer data (`autosim_render.viewer_data`): the files of the results page read from a run directory.
The run directories here are written by hand with the files a run writes, so each source of a field
is checked on its own."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import subprocess
import sys

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from autosim_render import viewer_data as vd

PY_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

KB_SCHEMA = """
create table datasets (id text primary key, description text, fieldNames text not null default '[]',
  createdAt text not null default '');
create table simulations (id text primary key, datasetId text not null, runCode text not null default '',
  language text not null default 'python', mcTier text not null default 'execution',
  metrics text not null default '{}', notes text not null default '', createdAt text not null default '');
create table analyses (id text primary key, datasetId text not null, proposedChange text not null default '',
  producedSimulationId text);
create table lineage (childId text not null, parentId text not null);
"""

ANTS_DESCRIPTION = "# ants_path: ant walks\n\nTwo-channel paths of walking ants.\n\n## Data\nOne path per ant."
KB_CODE_S002 = "def rollout(initial_window, scalars, dt, n_steps):\n    return initial_window[-1:]  # KB copy\n"


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def write_rollout(path: Path, truth_shape: tuple, fields: list[str], n: int = 2, per_step=None) -> None:
    """A stored rollout as the evaluator writes it: truth_i, pred_i, data_in_i, scalars_i and the
    scorer's summary keys. dt is float32 data stored as float64."""
    arrays = {}
    size = int(np.prod(truth_shape))
    for i in range(n):
        truth = np.linspace(-1, 1, size).reshape(truth_shape) + 0.1 * i
        arrays[f"truth_{i}"] = truth.astype(np.float32)
        arrays[f"pred_{i}"] = (truth * 0.9).astype(np.float32)
        arrays[f"data_in_{i}"] = truth[:2].astype(np.float32)
        arrays[f"scalars_{i}"] = np.array([2001.0, 3.0 + i])
    arrays.update(n_samples=np.int64(n), sample_ids=np.arange(n), dt=np.full(n, np.float64(np.float32(0.1))),
                  field_names=np.array(fields, dtype=object), val_rmse=np.float64(0.2))
    if per_step is not None:
        arrays["val_per_step_rmse"] = np.asarray(per_step, dtype=np.float64)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)


def make_run(root: Path, name: str = "ants-run") -> Path:
    """A run of two datasets: `wave2d` (stored ids `-v<n>`, a 3D field, no trace rows) and
    `ants_path` (stored ids `-s<nnn>`, a two-channel series, one rejected attempt)."""
    run = root / name
    run.mkdir(parents=True)
    con = sqlite3.connect(run / "kb.sqlite")
    con.executescript(KB_SCHEMA)
    con.executemany("insert into datasets (id, description, fieldNames, createdAt) values (?, ?, ?, ?)", [
        ("ants_path", "rewritten by the selection call", json.dumps(["x", "y"]), "2026-01-01T00:00:00Z"),
        ("wave2d", "a wave", json.dumps(["u"]), "2026-01-01T00:00:01Z"),
    ])
    con.executemany("insert into simulations (id, datasetId, runCode, metrics, notes, createdAt) values (?, ?, ?, ?, ?, ?)", [
        ("ants_path-s001", "ants_path", "def rollout(): pass  # KB copy of s001\n",
         json.dumps({"valRmse": 0.5, "valTurnCorr": 0.2, "trainRmse": 0.4, "valNScoredIc": 6}), "First walk.", "2026-01-01T01:00:00Z"),
        ("ants_path-s002", "ants_path", KB_CODE_S002,
         json.dumps({"valRmse": 0.4, "valTurnCorr": 0.6, "trainRmse": 0.3, "valNScoredIc": 6}),
         "Improves on ants_path-s001; compare wave2d-v1.", "2026-01-01T03:00:00Z"),
        ("wave2d-v1", "wave2d", "def rollout(): pass  # wave\n", json.dumps({"valRmse": 0.1}), "", "2026-01-01T04:00:00Z"),
    ])
    con.execute("insert into analyses values ('an2', 'ants_path', 'Add a heading memory.', 'ants_path-s002')")
    con.execute("insert into lineage values ('ants_path-s002', 'ants_path-s001')")
    con.commit()
    con.close()

    write_json(run / "run.json", {
        "runId": "r-1", "startedAt": "2026-01-01T00:00:00Z", "git": {"sha": "abc123"},
        "seed": {"path": "seed-copy.json"},
        "spec": {"agent": "/somewhere/agents/walker.cjs", "modelLang": "python",
                 "datasets": [{"id": "wave2d"}, {"id": "ants_path"}]},
        "defaultMetrics": {"ants_path": {"metric": "valTurnCorr", "source": "metricDefinitions"}},
        "continuation": {"schema": "autosim-continuation/1", "datasets": [{"datasetId": "ants_path", "fromIteration": 1}]},
    })
    write_json(run / "seed-copy.json", {
        "datasets": [{"id": "ants_path", "description": ANTS_DESCRIPTION}],
        "applications": [{"displayNames": {"ants_path": "Ant paths"}, "metricDefinitions": {"ants_path": {"metrics": [
            {"name": "valTurnCorr", "title": "Turn correlation", "description": "Correlation of turn angles.",
             "unit": "1", "direction": "higher"}]}}}],
    })
    rows = [
        {"iteration": 0, "datasetId": "ants_path", "attemptId": "a0", "simulationId": "ants_path-s001",
         "decision": {"admitted": True, "tier": "execution"}, "proposal": {"change": "Start from a straight walk."},
         "rolloutArtifact": "ants_path-s001@a0.npz"},
        {"iteration": 1, "datasetId": "ants_path", "attemptId": "a1", "simulationId": "ants_path-s002",
         "decision": {"admitted": False, "tier": "none"}, "eval": {"message": "fit() error: boom\nTraceback line"},
         "proposal": {"parentSimulationIds": ["ants_path-s001"], "change": "Add a turn rate."},
         "summary": {"text": "Tried a turn rate on ants_path-s001.", "target": "journal"}},
        {"iteration": 2, "datasetId": "ants_path", "attemptId": "a2", "simulationId": "ants_path-s002",
         "decision": {"admitted": True, "tier": "execution"}, "exploration": {"parentId": "ants_path-s001"},
         "reportedVersion": {"simulationId": "ants_path-s002"}},
    ]
    (run / "trace.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n{torn")
    write_json(run / "metrics.json", {"durationMs": 90_000, "tokensByCall": {
        "generation": {"inputTokens": 100, "outputTokens": 20}, "selection": {"inputTokens": 5, "outputTokens": 1}}})
    write_json(run / "status.json", {"schema": "autosim-run-status/1", "status": "complete", "iteration": 3,
                                     "totalIterations": 3, "datasetId": "ants_path"})
    (run / "summary.md").write_text("# Summary\n\n## Run\n- agent: walker\n- iterations: 3\n\n## Datasets\n- x\n")

    prompt = f"# Write a candidate\n\n## Dataset description\n{ANTS_DESCRIPTION}\n\n## Parent\nnone\n"
    (run / "attempts" / "a0").mkdir(parents=True)
    (run / "attempts" / "a0" / "prompt.md").write_text(prompt)
    (run / "attempts" / "a0" / "candidate.py").write_text("def rollout(): pass  # attempt a0, after ants_path-s001\n")
    (run / "attempts" / "a2").mkdir(parents=True)
    (run / "attempts" / "a2" / "candidate.py").write_text("def rollout(): pass  # attempt file differs from the KB copy\n")

    ac = run / "analysis-content"
    write_json(ac / "mappings" / "ants_path-s002.json", {
        "overview": "Holds the last step.", "sourceSha256": hashlib.sha256(KB_CODE_S002.encode()).hexdigest(), "entries": []})
    write_json(ac / "parameters.json", {"parameters": [{"name": "rate"}], "categories": ["kinetics"],
                                        "versions": [{"versionId": "ants_path-s002", "parameters": {"rate": 0.3}, "terms": ["turn"]}]})
    (ac / "discoveries.md").write_text("## What the run found\n\nThe best is ants_path-s002.\n\n_Written after iteration 3 of the run._\n")
    (ac / "plain-summary.md").write_text("The search looks for a program that walks like an ant.\n")

    write_rollout(run / "rollouts" / "ants_path-s001@a0.npz", (5, 1, 2), ["x", "y"], per_step=[0.1, 0.2, 0.3, 0.4, 0.5])
    write_rollout(run / "rollouts" / "ants_path-s002@a2.npz", (5, 1, 2), ["x", "y"])
    write_rollout(run / "rollouts" / "wave2d-v1@w1.npz", (4, 4, 5, 3, 1), ["u"])

    write_json(run / "views" / "manifest.json", {"schema": "autosim-views/1", "datasets": {"wave2d": {"views": ["energy"]}},
                                                 "versions": {"wave2d-v1": {"datasetId": "wave2d", "views": [{
                                                     "name": "energy", "title": "Energy", "files": [
                                                         {"path": "wave2d-v1/energy.png", "kind": "image"},
                                                         {"path": "../kb.sqlite", "kind": "other"}]}]}}})
    (run / "views" / "wave2d-v1").mkdir(parents=True)
    (run / "views" / "wave2d-v1" / "energy.png").write_bytes(b"png")
    return run


@pytest.fixture()
def exported(tmp_path):
    run = make_run(tmp_path / "runs")
    out = tmp_path / "viewer"
    resp = vd.export({"runs": [str(run)], "out": str(out)})
    assert resp["ok"], resp
    load = lambda key: json.loads((out / key / "run.json").read_text())  # noqa: E731
    return SimpleNamespace(run=run, out=out, resp=resp, ants=load("ants-run-ants_path"), wave=load("ants-run-wave2d"))


# ------------------------------------------------------------------------------------- a whole run


def test_runs_index_orders_datasets_by_the_run_spec_and_names_keys_per_dataset(exported):
    index = json.loads((exported.out / "runs.json").read_text())
    assert index["schema"] == vd.SCHEMA
    assert [(r["key"], r["datasetId"], r["versions"], r["rollout"]) for r in index["runs"]] == [
        ("ants-run-wave2d", "wave2d", 1, "field2d"), ("ants-run-ants_path", "ants_path", 2, "series")]
    # An application that cannot be loaded is not a warning when the run names none.
    assert exported.resp["warnings"] == []
    for f in ("runs.json", "ants-run-ants_path/run.json", "ants-run-wave2d/run.json"):
        assert str(exported.run.parent) not in (exported.out / f).read_text()


def test_versions_take_lineage_iteration_and_modification_from_the_trace_and_the_kb(exported):
    v1, v2 = exported.ants["versions"]
    assert [(v["id"], v["short"], v["number"], v["iteration"], v["parents"]) for v in (v1, v2)] == [
        ("ants_path-s001", "V1", 1, 0, []), ("ants_path-s002", "V2", 2, 2, ["ants_path-s001"])]
    # proposal.change of the admitted attempt first, else the analysis's proposedChange.
    assert v1["modification"] == "Start from a straight walk."
    assert v2["modification"] == "Add a heading memory."
    assert v2["parameters"] == {"rate": 0.3} and v2["terms"] == ["turn"]
    assert exported.ants["parameterTracking"] == {"parameters": [{"name": "rate"}], "categories": ["kinetics"]}


def test_version_ids_in_texts_are_renamed_and_identifiers_keep_the_stored_form(exported):
    v1, v2 = exported.ants["versions"]
    assert v2["notes"] == "Improves on V1; compare wave2d V1."
    assert exported.ants["bestId"] == "ants_path-s002"
    assert exported.ants["discoveries"] == "The best is V2."
    assert exported.ants["rejected"][0]["summary"] == "Tried a turn rate on V1."
    assert exported.ants["rejected"][0]["parent"] == "ants_path-s001"


def test_runs_with_the_older_id_form_rename_bare_ids_too():
    text = "The best is s002, after wave2d-v1 and ants_path-s001; ss003 and x-s004 stay."
    assert vd.version_renamer(["ants_path", "wave2d"], "ants_path", older_ids=True)(text) == \
        "The best is V2, after wave2d V1 and V1; ss003 and x-s004 stay."
    assert vd.version_renamer(["ants_path", "wave2d"], "ants_path")(text) == \
        "The best is s002, after wave2d V1 and V1; ss003 and x-s004 stay."


def test_error_frames_are_signed_around_zero_on_their_own_scale():
    err = np.array([[[-2e-4, 0.0, 1e-4, np.nan, 5e-4]]])
    assert vd.signed_frames(err, 2e-4).tolist() == [[[1, 128, 192, 0, 255]]]
    assert vd.signed_frames(np.zeros((1, 1, 2)), vd.error_scale(np.zeros((1, 1, 2)))).tolist() == [[[128, 128]]]
    assert vd.error_scale(np.array([np.nan, np.inf])) == 0.0
    # A near-exact version keeps its error pattern: an error of 1e-4 spreads over the 8-bit levels.
    x = np.linspace(0, 2 * np.pi, 400)
    near = 1e-4 * np.sin(x).reshape(1, 20, 20)
    frames = vd.signed_frames(near, vd.error_scale(near))
    assert frames.min() <= 3 and frames.max() >= 253 and len(np.unique(frames)) > 100


def test_program_is_the_file_the_mapping_hash_names(exported):
    v1, v2 = exported.ants["versions"]
    assert v1["codeOrigin"] == "attempt"
    assert v1["codeFile"] == {"base": "run", "path": "attempts/a0/candidate.py"}
    assert v1["code"].endswith("after V1\n")
    # The mapping's sourceSha256 is the KB copy's: its line ranges refer to it, so it is shown and written out.
    assert v2["codeOrigin"] == "kb"
    assert v2["codeFile"] == {"base": "data", "path": "code/ants_path-s002.py"}
    assert (exported.out / "ants-run-ants_path" / "code" / "ants_path-s002.py").read_text() == KB_CODE_S002
    # A version without an attempt row (no trace) takes the KB copy.
    assert exported.wave["versions"][0]["codeFile"] == {"base": "data", "path": "code/wave2d-v1.py"}


def test_rejected_attempt_has_its_parent_reason_detail_and_proposed_change(exported):
    assert exported.ants["rejected"] == [{
        "id": "rejected-1", "iteration": 1, "attemptId": "a1", "parent": "ants_path-s001",
        "reason": "fit() error: boom", "detail": "fit() error: boom\nTraceback line",
        "summary": "Tried a turn rate on V1.", "modification": "Add a turn rate.",
    }]


def test_metrics_come_from_the_seed_definitions_and_the_default_metric_of_run_json(exported):
    ants = exported.ants
    assert ants["defaultMetric"] == "valTurnCorr"
    assert ants["selectionMetric"] == "valRmse"
    assert [m["key"] for m in ants["metrics"]] == ["valTurnCorr", "valRmse", "trainRmse"]
    assert ants["metrics"][0] == {"key": "valTurnCorr", "label": "Turn correlation", "description": "Correlation of turn angles.",
                                  "unit": "1", "direction": "higher", "group": "validation", "custom": True, "selection": False}
    assert ants["metrics"][2]["group"] == "train"
    assert ants["versions"][1]["metrics"] == {"valTurnCorr": 0.6, "valRmse": 0.4, "trainRmse": 0.3}


def test_texts_title_and_run_facts(exported):
    ants = exported.ants
    assert ants["title"] == "Ant paths"
    assert ants["description"] == "Two-channel paths of walking ants."
    # The prompt starts with the seed description, which has a level-2 heading of its own: taken whole.
    assert ants["datasetDescription"] == ANTS_DESCRIPTION
    assert ants["discoveriesAfterIteration"] == 3
    assert ants["summary"] == "The search looks for a program that walks like an ant."
    assert ants["runStatus"]["status"] == "complete" and ants["runStatus"]["iteration"] == 3
    assert ants["continuation"]["datasets"][0]["fromIteration"] == 1
    assert ants["info"] == {
        "runId": "r-1", "startedAt": "2026-01-01T00:00:00Z", "agent": "walker.cjs", "language": "python",
        "durationS": 90.0, "tokens": {"input": 105, "output": 21}, "iterations": 3, "admitted": 2, "rejected": 1,
        "lines": ["agent: walker", "iterations: 3"], "source": "ants-run", "git": "abc123",
        "analysisMedia": "none",
    }
    # No seed description and no prompt: the dataset id is the title.
    assert exported.wave["title"] == "wave2d" and exported.wave["datasetDescription"] == ""


def test_series_rollout_uses_the_scorer_per_step_rmse(exported):
    r = exported.ants["rollout"]
    assert r["kind"] == "series"
    assert r["channels"] == ["x", "y"] and r["output"] == "state"
    assert r["dt"] == 0.1 and r["timeUnit"] == "step"
    assert [c["label"] for c in r["cases"]] == ["Validation example 1", "Validation example 2"]
    assert r["perStep"]["ants_path-s001"]["valRmse"] == [0.1, 0.2, 0.3, 0.4, 0.5]
    assert len(r["perStep"]["ants_path-s002"]["valRmse"]) == 5
    assert set(r["perStep"]["ants_path-s002"]) == {"valRmse", "channel::x", "channel::y"}
    assert r["versionsWithRollout"] == ["ants_path-s001", "ants_path-s002"]
    assert r["nExamples"] == 6


def test_3d_field_shows_the_mid_plane_and_views_stay_inside_views(exported):
    r = exported.wave["rollout"]
    assert r["kind"] == "field2d" and r["sliceNote"] == "z=1 mid-plane slice (x-y plane)"
    assert (r["samples"][0]["height"], r["samples"][0]["width"], r["samples"][0]["steps"]) == (4, 5, 4)
    frames = json.loads((exported.out / "ants-run-wave2d" / "rollout" / "wave2d-v1.json").read_text())
    assert len(frames["samples"]) == 2 and frames["samples"][0]["pred"][0].startswith("data:image/png;base64,")
    # The error frames of each sample have their own scale: pred = 0.9 truth, so the error is -0.1 truth.
    sample = frames["samples"][0]
    assert sample["error"][0].startswith("data:image/png;base64,") and len(sample["errorScale"]) == 1
    assert 0.05 < sample["errorScale"][0] <= 0.11 and "errorScale" not in r
    views = exported.wave["generatedViews"]
    assert views["versions"]["wave2d-v1"]["views"][0]["files"] == [{"path": "views/wave2d-v1/energy.png", "kind": "image"}]
    assert not (exported.out / "ants-run-wave2d" / "kb.sqlite").exists()


def test_a_second_export_replaces_its_own_files(exported):
    (exported.out / "ants-run-ants_path" / "stale.json").write_text("{}")
    resp = vd.export({"runs": [str(exported.run)], "out": str(exported.out)})
    assert resp["ok"], resp
    assert not (exported.out / "ants-run-ants_path" / "stale.json").exists()
    assert json.loads((exported.out / "ants-run-ants_path" / "run.json").read_text()) == exported.ants


def test_clips_are_only_the_files_viz_animate_writes(tmp_path):
    media = tmp_path / "viz"
    media.mkdir()
    for name in ("ds-v1.event-animation.mp4", "ds-v1.1.mp4", "ds-v1.0.mp4", "ds-v2.mp4", "ds-v3.views.mp4"):
        (media / name).write_bytes(b"mp4")
    versions = [{"id": "ds-v1"}, {"id": "ds-v2"}, {"id": "ds-v3"}]
    clips = vd.build_clips(versions, media, tmp_path / "out")
    assert clips["clips"] == {"ds-v1": "media/ds-v1.0.mp4", "ds-v2": "media/ds-v2.mp4"}
    assert clips["versionsWithRollout"] == ["ds-v1", "ds-v2"]


def test_refuses_to_replace_a_directory_it_did_not_write(tmp_path):
    run = make_run(tmp_path / "runs")
    out = tmp_path / "viewer"
    (out / "ants-run-wave2d").mkdir(parents=True)
    (out / "ants-run-wave2d" / "keep.txt").write_text("user file")
    resp = vd.export({"runs": [str(run)], "out": str(out)})
    assert not resp["ok"] and "is not viewer data" in resp["error"]
    assert (out / "ants-run-wave2d" / "keep.txt").read_text() == "user file"
    # A run directory whose name is a key of the export is refused the same way.
    (out / "ants-run-wave2d" / "keep.txt").unlink()
    write_json(out / "ants-run-wave2d" / "run.json", {"runId": "another run"})
    resp = vd.export({"runs": [str(run)], "out": str(out)})
    assert not resp["ok"] and json.loads((out / "ants-run-wave2d" / "run.json").read_text()) == {"runId": "another run"}


def test_the_same_run_twice_gets_distinct_keys(tmp_path):
    run = make_run(tmp_path / "a")
    other = make_run(tmp_path / "b")
    resp = vd.export({"runs": [str(run), str(other)], "out": str(tmp_path / "viewer")})
    assert [r["key"] for r in resp["runs"]] == ["ants-run-wave2d", "ants-run-ants_path", "ants-run-wave2d-2", "ants-run-ants_path-2"]


def test_command_reports_a_directory_without_a_kb(tmp_path):
    proc = subprocess.run([sys.executable, "-m", "autosim_render", "viewer-data"], cwd=PY_DIR, capture_output=True, text=True,
                          input=json.dumps({"runs": [str(tmp_path)], "out": str(tmp_path / "out")}))
    assert proc.returncode == 1
    resp = json.loads(proc.stdout)
    assert resp["ok"] is False and "no kb.sqlite" in resp["error"]


# --------------------------------------------------------------------------------------- one source


def test_renamer_handles_both_id_forms_and_leaves_other_words():
    rename = vd.version_renamer(["ds", "other"], "ds")
    assert rename("ds-v3, ds-s012, other-v2, dsx-v1, ds-v3a") == "V3, V12, other V2, dsx-v1, ds-v3a"
    assert rename({"id": "ds-v1", "parents": ["ds-v1"], "notes": ["ds-v1"], "img": "data:ds-v1"}) == {
        "id": "ds-v1", "parents": ["ds-v1"], "notes": ["V1"], "img": "data:ds-v1"}
    assert vd.short_id("ds-s007") == "V7" and vd.short_id("ds-v12") == "V12" and vd.short_id("free") == "free"


def test_discoveries_with_and_without_the_old_heading_and_the_footer(tmp_path):
    ac = tmp_path / "analysis-content"
    ac.mkdir()
    (ac / "discoveries.md").write_text("The best version so far is V2.\n\n_Written after iteration 12 of the run._")
    assert vd.discoveries(tmp_path) == ("The best version so far is V2.", 12)
    (ac / "discoveries.md").write_text("# What the run found\n\nV1 holds the last frame.\n")
    assert vd.discoveries(tmp_path) == ("V1 holds the last frame.", None)
    (ac / "discoveries.md").unlink()
    assert vd.discoveries(tmp_path) == ("", None)


def test_dataset_description_from_the_first_prompt(tmp_path):
    rows = [{"iteration": 3, "attemptId": "late"}, {"iteration": 0, "attemptId": "first"}]
    (tmp_path / "attempts" / "first").mkdir(parents=True)
    prompt = tmp_path / "attempts" / "first" / "prompt.md"
    prompt.write_text("# Task\n\n## Dataset description\nA wave on a ring.\n\n## Parent\nnone\n")
    assert vd.dataset_description(tmp_path, rows, "") == "A wave on a ring."
    prompt.write_text("# Task\n\n## Dataset description\n(withheld for this run)\n\n## Parent\nnone\n")
    assert vd.dataset_description(tmp_path, rows, "seed text") == ""
    prompt.unlink()
    assert vd.dataset_description(tmp_path, rows, " seed text\n") == "seed text"


def test_title_and_task_without_a_display_name():
    desc = "# damped_wave: damped travelling wave\n\nSynthetic data.\nTwo lines.\n\n## Data\nmore"
    assert vd.title_and_task(desc, "", "damped_wave") == ("Damped travelling wave", "Synthetic data. Two lines.")
    assert vd.title_and_task("", "", "ds") == ("ds", "")
    assert vd.title_and_task(desc, "Starter", "damped_wave")[0] == "Starter"


def test_metric_keys_put_the_default_first_and_skip_disabled_declarations(tmp_path):
    keys = {"valRmse", "trainRmse", "valCorr", "valRmsePerChannel::u", "testRmse", "objectiveScore", "valOff"}
    declared = vd.declared_metrics({"applications": [{"metricDefinitions": {"ds": {"metrics": [
        {"name": "valCorr", "direction": "higher"}, {"name": "valOff", "enabled": False}]}}}]}, tmp_path, "ds")
    assert set(declared) == {"valCorr"}
    assert vd.select_metric_keys(keys, declared, ["valCorr"]) == [
        "valCorr", "objectiveScore", "valRmse", "valRmsePerChannel::u", "trainRmse", "testRmse"]
    assert vd.metric_direction("valCorr", declared) == "higher"
    assert vd.metric_direction("valSpectralPenalty", {}) == "lower"
    # The page groups metrics by split, so labels carry no split word.
    assert vd.metric_label("valRmsePerChannel::u", {}) == "RMSE · u"


def test_default_metric_falls_back_to_valrmse_when_run_json_names_an_unknown_key(tmp_path):
    run = make_run(tmp_path / "runs")
    meta = json.loads((run / "run.json").read_text())
    meta["defaultMetrics"]["ants_path"]["metric"] = "valGone"
    (run / "run.json").write_text(json.dumps(meta))
    resp = vd.export({"runs": [str(run)], "out": str(tmp_path / "viewer")})
    ants = json.loads((tmp_path / "viewer" / "ants-run-ants_path" / "run.json").read_text())
    assert resp["ok"] and ants["defaultMetric"] == "valRmse"
    assert [m["key"] for m in ants["metrics"]][:2] == ["valRmse", "valTurnCorr"]


@pytest.mark.parametrize(("shape", "spec", "layout"), [
    ((8, 1, 2), None, "series"),
    ((8, 1, 1, 3), None, "series"),
    ((8, 16, 1), None, "profile1d"),
    ((8, 1, 16, 1), None, "profile1d"),
    ((8, 4, 16, 1), SimpleNamespace(render_profile={"x0": 0}), "profile1d"),
    ((8, 4, 16, 1), None, "field2d"),
    ((8, 4, 5, 3, 1), None, "field2d"),
])
def test_rollout_layout_from_the_array_shape_and_the_problem(shape, spec, layout):
    assert vd.rollout_layout(np.zeros(shape), spec) == layout


def test_profile_rollout_with_a_render_profile(tmp_path):
    path = tmp_path / "rollouts" / "ds-v1@a.npz"
    write_rollout(path, (6, 3, 4, 1), ["h"], per_step=[1, 2, 3, 4, 5, 6])
    spec = SimpleNamespace(render_profile={"x0": 10, "dx": 0.5, "xlabel": "Distance (m)", "ylabel": "Height", "lead_unit": "day"},
                           calendar_scalars=True, calendar_step_days=0, scalar_names=["year", "month"], forcing_scalar_names=None)
    r = vd.build_profile1d([{"id": "ds-v1"}], {"ds-v1": path}, spec)
    assert r["x"] == [10.0, 10.5, 11.0, 11.5]
    assert (r["xLabel"], r["yLabel"], r["timeUnit"], r["dt"], r["steps"]) == ("Distance (m)", "Height", "day", 0.1, 6)
    assert [s["label"] for s in r["samples"]] == ["Forecast from 2001-03", "Forecast from 2001-04"]
    assert len(r["samples"][0]["truth"][0]) == 4 and len(r["samples"][0]["start"]) == 4
    assert r["perStep"]["ds-v1"]["valRmse"] == [1, 2, 3, 4, 5, 6]


def test_dt_keeps_six_significant_digits():
    class Z(dict):
        files = ["dt"]

    assert vd.time_axis(Z(dt=np.array([np.float64(np.float32(0.1))])), None) == (0.1, "step")
    assert vd.time_axis(Z(dt=np.array([np.nan])), None) == (1.0, "step")


def test_build_predict1d_tabular_and_legacy_pairs_format(tmp_path):
    p1 = tmp_path / "rollouts" / "ds-v1@a.npz"
    p2 = tmp_path / "rollouts" / "ds-v2@b.npz"
    p1.parent.mkdir(parents=True, exist_ok=True)
    x_all = np.arange(20, dtype=np.float32).reshape(10, 2)
    y_all = (x_all[:, :1] * 2.0 + 1.0).astype(np.float32)
    np.savez(p1, predict_format=np.int64(1), n_samples=np.int64(4), n_examples=np.int64(10),
             input_names=np.array(["params"], dtype=object), output_names=np.array(["y"], dtype=object),
             all_target__y=y_all, all_pred__y=(y_all + 0.1).astype(np.float32),
             all_input__params=x_all, case_input__params=x_all[:4],
             case_target__y=y_all[:4], case_pred__y=(y_all[:4] + 0.1).astype(np.float32))
    np.savez(p2, pairs_format=np.int64(1), n_samples=np.int64(4), n_examples=np.int64(10),
             input_names=np.array(["params"], dtype=object), output_names=np.array(["y"], dtype=object),
             all_target__y=y_all, all_pred__y=(y_all - 0.1).astype(np.float32),
             case_input__params=x_all[:4], case_target__y=y_all[:4],
             case_pred__y=(y_all[:4] - 0.1).astype(np.float32))
    versions = [{"id": "ds-v1"}, {"id": "ds-v2"}]
    w = []
    out_all = vd.build_rollout(tmp_path, tmp_path / "out1", versions, {}, None, 10, w)
    assert out_all["kind"] == "predict1d" and out_all["mode"] == "tabular"
    assert out_all["inputCoverage"] == "all" and len(out_all["inputValues"]) == 10
    assert out_all["outputs"] == ["y"] and out_all["versionsWithRollout"] == ["ds-v1", "ds-v2"]
    assert not w

    # Legacy pairs_format archive as first version falls back cleanly to case_input__*
    out_cases = vd.build_predict([{"id": "ds-v2"}], {"ds-v2": p2}, tmp_path / "out2", None, 10)
    assert out_cases["kind"] == "predict1d" and out_cases["inputCoverage"] == "cases"
    assert len(out_cases["inputValues"]) == 4 and len(out_cases["allPred"]["ds-v2"]) == 10


def test_build_predict1d_profile_and_predict2d(tmp_path):
    prof = tmp_path / "prof" / "rollouts" / "p-v1@a.npz"
    prof.parent.mkdir(parents=True, exist_ok=True)
    x1 = np.linspace(0, 1, 16, dtype=np.float32)[None, :].repeat(5, axis=0)
    y1 = (x1 ** 2).astype(np.float32)
    np.savez(prof, predict_format=np.int64(1), n_samples=np.int64(3), n_examples=np.int64(5),
             input_names=np.array(["grid"], dtype=object), output_names=np.array(["curve"], dtype=object),
             all_target__curve=y1, all_pred__curve=(y1 + 0.01).astype(np.float32),
             case_target__curve=y1[:3], case_pred__curve=(y1[:3] + 0.01).astype(np.float32),
             case_input__grid=x1[:3])
    r1 = vd.build_rollout(tmp_path / "prof", tmp_path / "outp", [{"id": "p-v1"}], {}, None, 5, [])
    assert r1["kind"] == "predict1d" and r1["mode"] == "profile"
    assert len(r1["x"]) == 16 and len(r1["caseProfileTarget"]) == 3 and len(r1["caseInputProfile"]) == 3

    p2d = tmp_path / "f2d" / "rollouts" / "d-v1@a.npz"
    p2d.parent.mkdir(parents=True, exist_ok=True)
    a2 = np.linspace(0.1, 1.0, 4 * 8 * 8, dtype=np.float32).reshape(4, 8, 8)
    u2 = (a2 * 0.5).astype(np.float32)
    np.savez(p2d, predict_format=np.int64(1), n_samples=np.int64(2), n_examples=np.int64(4),
             input_names=np.array(["perm"], dtype=object), output_names=np.array(["head"], dtype=object),
             all_target__head=u2, all_pred__head=(u2 + 0.05).astype(np.float32),
             case_target__head=u2[:2], case_pred__head=(u2[:2] + 0.05).astype(np.float32),
             case_input__perm=a2[:2])
    out2d = tmp_path / "out2d"
    r2 = vd.build_rollout(tmp_path / "f2d", out2d, [{"id": "d-v1"}], {}, None, 4, [])
    assert r2["kind"] == "predict2d" and r2["outputs"] == ["head"]
    assert r2["inputs"] == [{"name": "perm", "kind": "field2d"}]
    assert len(r2["samples"]) == 2 and r2["samples"][0]["inputs"][0]["data"].startswith("data:image/png;base64,")
    assert r2["samples"][0]["outputs"][0]["truth"].startswith("data:image/png;base64,")
    ver_json = json.loads((out2d / "rollout" / "d-v1.json").read_text())
    assert len(ver_json["samples"]) == 2 and ver_json["samples"][0]["rmse"][0] == pytest.approx(0.05, abs=1e-4)


def test_video_mode_fields_exported_in_run_info(tmp_path):
    run = make_run(tmp_path / "runs")
    meta = json.loads((run / "run.json").read_text())
    meta["spec"].update({
        "analysisMedia": "video",
        "analysisMediaFps": 8,
        "analysisMediaCases": 2,
        "metricsFeedback": "minimal",
    })
    (run / "run.json").write_text(json.dumps(meta))
    resp = vd.export({"runs": [str(run)], "out": str(tmp_path / "viewer")})
    assert resp["ok"]
    ants = json.loads((tmp_path / "viewer" / "ants-run-ants_path" / "run.json").read_text())
    assert ants["info"]["analysisMedia"] == "video"
    assert ants["info"]["analysisMediaFps"] == 8
    assert ants["info"]["analysisMediaCases"] == 2
    assert ants["info"]["metricsFeedback"] == "minimal"

    meta["spec"].pop("analysisMedia")
    meta["spec"].pop("analysisMediaFps")
    meta["spec"].pop("analysisMediaCases")
    meta["spec"].pop("metricsFeedback")
    (run / "run.json").write_text(json.dumps(meta))
    resp2 = vd.export({"runs": [str(run)], "out": str(tmp_path / "viewer2")})
    assert resp2["ok"]
    ants2 = json.loads((tmp_path / "viewer2" / "ants-run-ants_path" / "run.json").read_text())
    assert ants2["info"]["analysisMedia"] == "none"
    assert "analysisMediaFps" not in ants2["info"]
    assert "analysisMediaCases" not in ants2["info"]
    assert "metricsFeedback" not in ants2["info"]
