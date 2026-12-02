import json
import shutil
import sqlite3

import pytest

from autosim_viz.kb import KnowledgeBase, connect_readonly
from autosim_viz.run import open_run
from autosim_viz.tree import tree_positions

from fixtures import make_explanation_run, make_notebook_run, make_paper_run


@pytest.fixture
def paper(tmp_path):
    return open_run(make_paper_run(tmp_path / "paper"))


@pytest.fixture
def notebook(tmp_path):
    return open_run(make_notebook_run(tmp_path / "notebook"))


@pytest.fixture
def explained(tmp_path):
    return open_run(make_explanation_run(tmp_path / "explained"))


def test_era_detection(paper, notebook, explained):
    assert (paper.era, notebook.era, explained.era) == ("paper", "notebooks", "explanations")


def test_versions_include_rejected_attempts(paper):
    assert [v.id for v in paper.ordered] == ["wave-s001", "wave-s002", "wave-s003-rejected-i2", "wave-s003"]
    rejected = paper.versions["wave-s003-rejected-i2"]
    assert not rejected.admitted and rejected.parent == "wave-s002" and rejected.label == "failed attempt 3"


def test_paper_run_reads_kb_and_trace(paper):
    v = paper.versions["wave-s002"]
    assert v.parent == "wave-s001" and v.lineage_rationale == "lower damping"
    assert v.summary.startswith("Summary of wave-s002") and v.hypothesis == "trace hypothesis"
    assert paper.metric("wave-s002", "valRmse") == 0.5 and paper.metric("wave-s002", "trainRmse") == 0.25
    assert paper.best() == "wave-s003" and paper.objective_key == "valRmse"
    assert [c.video.name for c in v.clips] == ["wave-s002.0.mp4", "wave-s002.1.mp4"]
    assert v.clips[0].label == "Validation trajectory 1 of 2"
    assert paper.versions["wave-s001"].explanation is None
    available = paper.availability()
    assert available["knowledge_base"] and available["media"] and not available["explanations"] and not available["journal"]


def test_named_media_after_cases(tmp_path):
    root = make_paper_run(tmp_path / "paper")
    for name in ("wave-s002.model-rankings.png", "wave-s002.pre-event-animation.mp4", "wave-s003.paths_all-18.png", "wave-s009.unknown.png"):
        (root / "viz" / name).write_bytes(b"\x00")
    run = open_run(root)
    s002, s003 = run.versions["wave-s002"], run.versions["wave-s003"]
    assert [c.label for c in s002.clips] == ["Validation trajectory 1 of 2", "Validation trajectory 2 of 2", "Pre event animation", "Model rankings"]
    assert s002.clips[2].video.name == "wave-s002.pre-event-animation.mp4" and s002.clips[2].preview is None
    assert s002.clips[3].preview.name == "wave-s002.model-rankings.png" and s002.clips[3].video is None
    assert [(c.label, c.preview.name) for c in s003.clips] == [("Paths all 18", "wave-s003.paths_all-18.png")]


def test_sources_and_diff(paper):
    assert "damping = 0.9" in paper.source("wave-s002")  # KB runCode
    assert "damping = 0.1" in paper.source("wave-s003-rejected-i2")  # attempts/<id>/candidate.py
    lines = paper.diff("wave-s002", "wave-s001")
    assert "-    damping = 1.0" in lines and "+    damping = 0.9" in lines
    assert paper.resolve("s002") == "wave-s002" and paper.resolve("failed attempt 3") == "wave-s003-rejected-i2"
    assert paper.resolve("nothing") is None


def test_notebook_run_prefers_index(notebook):
    v = notebook.versions["wave-s002"]
    assert v.explanation["model"] == "Index model of wave-s002"
    assert notebook.explanation_markdown("wave-s002").startswith("# wave-s002")
    assert [c.label for c in v.clips] == ["Case 0"]
    assert notebook.metric_label("valRmse") == "Validation RMSE (index)"
    assert notebook.objective_key == "objectiveScore" and notebook.objective_name == "wave objective"
    assert len(notebook.versions) == 4


def test_explanation_run_reads_new_tables(explained):
    v = explained.versions["wave-s002"]
    assert v.explanation["model"].startswith("Model of wave-s002")
    assert v.explanation["codeReferences"] == ["rollout"]
    # The KB media list holds the video and its PNG preview: one clip, the PNG as its preview.
    assert [(c.video.name, c.preview.name) for c in v.clips] == [("case-0.mp4", "case-0.png")]
    assert explained.journal is not None and len(explained.journal) == 4
    # The stored diff of the lineage edge replaces a computed one.
    assert explained.diff("wave-s002", "wave-s001")[0] == "--- s001"
    assert explained.stored_comparison("wave-s002", "wave-s001")["changes"] == "Stored change text."
    assert explained.availability()["comparisons"]


def test_kb_refuses_writes_and_attach(tmp_path):
    root = make_paper_run(tmp_path / "run")
    before = sorted(p.name for p in root.iterdir())
    kb = KnowledgeBase(root / "kb.sqlite")
    for sql in ("DELETE FROM simulations", "UPDATE simulations SET notes = ''", "CREATE TABLE x (a)", f"ATTACH '{tmp_path / 'other.db'}' AS o", "PRAGMA journal_mode = WAL"):
        with pytest.raises(sqlite3.DatabaseError):
            kb.query(sql)
    assert len(kb.query("SELECT id FROM simulations")) == 3
    assert kb.query("PRAGMA table_info('simulations')").shape[0] > 0
    kb.close()
    assert sorted(p.name for p in root.iterdir()) == before


def test_kb_with_wal_is_copied(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOSIM_VIZ_CACHE", str(tmp_path / "cache"))
    path = tmp_path / "live.sqlite"
    writer = sqlite3.connect(path)
    writer.execute("PRAGMA journal_mode = WAL")
    writer.execute("CREATE TABLE t (a)")
    writer.execute("INSERT INTO t VALUES (1)")
    writer.commit()
    assert (tmp_path / "live.sqlite-wal").stat().st_size > 0
    shutil.copy(tmp_path / "live.sqlite-wal", tmp_path / "wal-before")
    conn = connect_readonly(path)
    assert conn.execute("SELECT count(*) FROM t").fetchone()[0] == 1
    assert (tmp_path / "wal-before").read_bytes() == (tmp_path / "live.sqlite-wal").read_bytes()
    assert any((tmp_path / "cache").iterdir())
    writer.close()


def test_tree_layout_main_line_and_isolated():
    order = ["a", "b", "c", "d", "e", "x"]
    parents = {"b": "a", "c": "b", "d": "b", "e": "d", "x": None}
    placed = tree_positions(order, parents)
    assert placed["a"][1] == 0 and placed["b"][1] == 1 and placed["e"][1] == 3
    # b sits above its largest subtree (d, e): the main line stays straight.
    assert placed["b"][0] == placed["d"][0] == placed["e"][0]
    # x has no parent and no children: placed below the tree after an empty row.
    assert placed["x"][1] == 5


def test_tree_layout_survives_cycles_and_missing_parents():
    placed = tree_positions(["a", "b", "c"], {"a": "b", "b": "a", "c": "zzz"})
    assert set(placed) == {"a", "b", "c"}


def test_tree_layout_wraps_wide_fans():
    order = ["root", *[f"k{i}" for i in range(25)]]
    placed = tree_positions(order, {f"k{i}": "root" for i in range(25)}, wrap=10)
    assert max(p[0] for p in placed.values()) == 9 and max(p[1] for p in placed.values()) == 3


def test_summary_helpers(paper, notebook):
    from autosim_viz.summary import change_label, compare_metrics, diff_summary, outline, step_curves

    assert change_label(paper.versions["wave-s002"]) == "trace change"
    improved, worsened = compare_metrics(paper, "wave-s003", "wave-s002")
    assert [i["key"] for i in improved][:1] == ["valRmse"] and not worsened
    source = paper.source("wave-s002")
    assert [d["name"] for d in outline(source, "python")] == ["rollout"]
    stats = diff_summary(paper.diff("wave-s002", "wave-s001"), source, "python")
    assert stats["added"] == 1 and stats["removed"] == 1 and stats["definitions"][0][0] == "rollout"
    assert step_curves(notebook, "wave-s002") == {} or isinstance(step_curves(notebook, "wave-s002"), dict)


def test_julia_outline():
    from autosim_viz.summary import outline

    src = "module M\nfunction step!(u)\n  u\nend\n\nfunction rollout(x)\n  x\nend\n"
    assert [(d["name"], d["start"]) for d in outline(src, "julia")] == [("step!", 2), ("rollout", 6)]


def test_large_files_are_read_through_slim_copies(tmp_path, monkeypatch):
    import json as _json

    from autosim_viz import slim

    monkeypatch.setenv("AUTOSIM_VIZ_CACHE", str(tmp_path / "cache"))
    root = make_notebook_run(tmp_path / "big")
    index_path = root / "notebooks" / "index.json"
    data = _json.loads(index_path.read_text())
    data["versions"][1]["protocol"]["fitParameters"] = {"window": list(range(20000))}
    index_path.write_text(_json.dumps(data))
    trace_path = root / "trace.jsonl"
    rows = [_json.loads(l) for l in trace_path.read_text().splitlines() if l.startswith("{")]
    rows[1]["eval"]["hugeSeries"] = {"values": list(range(20000))}
    trace_path.write_text("\n".join(_json.dumps(r) for r in rows) + "\n")
    monkeypatch.setattr(slim, "_STREAM_ABOVE_BYTES", 1000)
    run = open_run(root)
    cached = sorted(p.name for p in (tmp_path / "cache" / "slim").iterdir())
    assert any(n.endswith("index.json") for n in cached) and any(n.endswith("trace.jsonl") for n in cached)
    assert "fitParameters" not in run.versions["wave-s002"].details["protocol"]
    assert run.metric("wave-s002", "valRmse") == 0.5 and len(run.versions) == 4
    # The streaming reader gives the same records as a plain parse.
    streamed = slim._read_index.__wrapped__(index_path) if hasattr(slim._read_index, "__wrapped__") else slim._read_index(index_path)
    assert [v["versionId"] for v in streamed["versions"]] == [v["versionId"] for v in data["versions"]]


def _with_metrics(run, values):
    """Replace the run's metrics by ``values``: {version id: {key: value}}."""
    import pandas as pd

    rows = [{"version": vid, "key": k, "value": float(v), "source": "test"} for vid, metrics in values.items() for k, v in metrics.items()]
    run.metrics = pd.DataFrame(rows, columns=["version", "key", "value", "source"])
    return run


def test_program_length_is_a_metric(paper):
    from autosim_viz.run import PROGRAM_LINES

    assert paper.metric("wave-s002", PROGRAM_LINES) == 8  # nine lines, one empty
    assert PROGRAM_LINES in [k for k in paper.metrics["key"].unique()]


def test_live_kb_with_wal_shows_new_iterations(tmp_path, monkeypatch):
    """A run that is still writing: the knowledge base is in WAL mode, the writer keeps it open, and
    the new rows sit in the -wal file. Opening the file with immutable=1 misses them without an
    error; the interface reads a copy of the database and its log, and a reload sees each new row."""
    from autosim_viz.config import catalog_from_paths

    monkeypatch.setenv("AUTOSIM_VIZ_CACHE", str(tmp_path / "cache"))
    root = make_paper_run(tmp_path / "live")
    writer = sqlite3.connect(root / "kb.sqlite")
    writer.execute("PRAGMA journal_mode = WAL")
    writer.execute("PRAGMA wal_autocheckpoint = 0")

    def add(sim, value):
        writer.execute(
            "INSERT INTO simulations (id, datasetId, runCode, language, metrics, status, createdAt) VALUES (?,?,?,?,?,?,?)",
            (sim, "wave", "x = 1\n", "python", f'{{"valRmse": {value}}}', "active", "2026-11-14T10:00:00Z"),
        )
        writer.commit()

    add("wave-s010", 0.3)
    assert (root / "kb.sqlite-wal").stat().st_size > 0
    hazard = sqlite3.connect(f"file:{root / 'kb.sqlite'}?mode=ro&immutable=1", uri=True)
    assert hazard.execute("SELECT count(*) FROM simulations WHERE id = 'wave-s010'").fetchone()[0] == 0
    hazard.close()

    catalog = catalog_from_paths([str(root)])
    run = catalog.reload("live")
    assert run.metric("wave-s010", "valRmse") == 0.3
    add("wave-s011", 0.2)
    assert "wave-s011" not in catalog.load("live").versions  # the loaded run stays as it was read
    run = catalog.reload("live")
    assert run.best() == "wave-s011"
    assert run.progress()["admitted"] == 5
    writer.close()


def test_video_size_reads_track_header(tmp_path):
    from autosim_viz.components import video_size

    payload = bytearray(84)
    payload[-8:-4] = (792 << 16).to_bytes(4, "big")
    payload[-4:] = (360 << 16).to_bytes(4, "big")
    box = (8 + len(payload)).to_bytes(4, "big") + b"tkhd" + bytes(payload)
    (tmp_path / "clip.mp4").write_bytes(b"\x00\x00\x00\x08moov" + box)
    assert video_size(tmp_path / "clip.mp4") == (792, 360)
    assert video_size(tmp_path / "missing.mp4") is None


def test_explanation_summary_and_journal_of_a_version(explained):
    v = explained.versions["wave-s002"]
    assert v.explanation["summary"] == "Summary wave-s002"
    entries = explained.journal_entries("wave-s002")
    assert [(e["kind"], e["parentId"]) for e in entries] == [("selection", "wave-s001")]
    rejected = next(x for x in explained.versions.values() if not x.admitted)
    assert [e["kind"] for e in explained.journal_entries(rejected.id)] == ["selection", "tried"]
    frame = explained.journal_frame()
    assert list(frame.columns) == ["iteration", "kind", "version", "parent", "text"] and len(frame) == 4
    assert frame.iloc[0]["iteration"] == 2 and frame.iloc[0]["version"] == "s002"
    assert explained.metric_deltas("wave-s002", "wave-s001")["valRmse"]["delta"] == -0.4


def test_metric_direction_recorded_in_the_kb(tmp_path):
    from autosim_viz.summary import metric_direction

    root = make_explanation_run(tmp_path / "run")
    conn = sqlite3.connect(root / "kb.sqlite")
    catalog = [{"name": "valRmse", "interpretation": "Validation RMSE"}, {"name": "skill", "direction": "higher", "interpretation": "forecast skill"},
               {"name": "tvarRatio", "direction": "neutral", "interpretation": "temporal variance ratio"}]
    conn.execute("UPDATE datasets SET metrics = ?", (json.dumps(catalog),))
    conn.commit()
    conn.close()
    run = open_run(root)
    assert run.metric_directions == {"skill": "higher"}
    assert metric_direction(run, "skill") == "higher" and metric_direction(run, "valRmse") == "lower"


def test_unknown_units_are_not_shown():
    from autosim_viz.parameters import _parameter_dimension
    from autosim_viz.run import display_unit

    assert [display_unit(u) for u in ("unknown", "Unknown unit", "n/a", "1", "m/s", None)] == ["", "", "", "", "m/s", ""]
    assert display_unit("1", dimensionless=False) == "1"
    assert _parameter_dimension("L", "unknown", [1.0, 2.0])["label"] == "L"
    assert _parameter_dimension("c", "m/s", [1.0, 2.0])["label"] == "c [m/s]"


def _metric_definitions(root, entries):
    """Write the problem's metric definitions as the goal step does (schema autosim-metrics/1)."""
    folder = root / "problem" / "wave" / "metrics"
    folder.mkdir(parents=True)
    (folder / "goal.json").write_text(json.dumps({"schema": "autosim-metrics/1", "metrics": entries}))


def test_goal_record_sets_metric_directions(tmp_path):
    from autosim_viz.summary import metric_direction

    root = make_paper_run(tmp_path / "run")
    _metric_definitions(root, [
        {"name": "valRmse", "title": "RMSE", "direction": "lower", "builtin": True},
        {"name": "valNseMedian", "title": "", "description": "median basin NSE", "direction": "higher", "builtin": True},
        {"name": "valGoalIntervalScore68", "title": "68 percent interval score", "direction": "lower", "builtin": False},
        {"name": "valGoalCoverage", "title": "coverage of the interval", "direction": "neutral", "builtin": False},
    ])
    run = _with_metrics(open_run(root), {
        "wave-s001": {"valRmse": 0.9, "valNseMedian": 0.2, "valGoalIntervalScore68": 3.0, "valGoalCoverage": 0.1},
        "wave-s002": {"valRmse": 0.5, "valNseMedian": 0.7, "valGoalIntervalScore68": 1.0, "valGoalCoverage": 0.9},
        "wave-s003": {"valRmse": 0.4, "valNseMedian": 0.5, "valGoalIntervalScore68": 2.0, "valGoalCoverage": 0.5},
    })
    assert run.metric_directions == {"valRmse": "lower", "valNseMedian": "higher", "valGoalIntervalScore68": "lower", "valGoalCoverage": "neutral"}
    # Stated neutral: no direction is inferred from the name ("coverage" alone would read as higher is better).
    assert metric_direction(run, "valGoalCoverage") == "neutral"
    assert run.metric_label("valGoalIntervalScore68") == "68 percent interval score"  # the problem's own metric
    assert run.metric_label("valRmse") != "RMSE"  # a built-in metric keeps its label


def test_goal_question_criteria_and_metrics_first(tmp_path):
    from autosim_viz.components import goal_keys

    root = make_paper_run(tmp_path / "run")
    _metric_definitions(root, [
        {"name": "valRmse", "title": "RMSE", "direction": "lower", "builtin": True},
        {"name": "valGoalB", "title": "goal metric B", "direction": "higher", "builtin": False},
        {"name": "valGoalOff", "title": "switched off", "direction": "lower", "builtin": False, "enabled": False},
    ])
    (root / "problem" / "wave" / "goal.json").write_text(json.dumps({
        "datasetId": "wave", "question": "Which damping law holds?", "hypothesis": "Linear damping.",
        "criteria": ["RMSE below the persistence control.", "The damping is a named parameter."], "metrics": ["valGoalA"],
    }))
    run = _with_metrics(open_run(root), {vid: {"aaa": i, "valRmse": 1.0 / i, "valGoalA": 2.0 * i, "valGoalB": 3.0 * i, "ref:persistence:valGoalA": 9.0}
                                         for i, vid in enumerate(["wave-s001", "wave-s002", "wave-s003"], start=1)})
    assert run.goals[0]["question"] == "Which damping law holds?" and len(run.goals[0]["criteria"]) == 2
    assert run.goal_metric_keys == ["valGoalA", "valGoalB"]  # the goal's list, then the problem's own enabled metrics
    assert goal_keys(run, references=True) == ["valGoalA", "ref:persistence:valGoalA", "valGoalB"]


def test_run_without_goal_has_empty_goals(paper):
    assert paper.goals == [] and paper.goal_metric_keys == []
