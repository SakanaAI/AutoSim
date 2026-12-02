"""Math-to-code mappings: format, checks against the source, views and comparison."""

import shutil
from pathlib import Path

import pytest

from autosim_viz import mapping as am
from autosim_viz.run import open_run

from fixtures import make_paper_run

CONTENT = Path(__file__).resolve().parent / "data" / "analysis-content"


@pytest.fixture
def run(tmp_path):
    root = make_paper_run(tmp_path / "run")
    shutil.copytree(CONTENT, root / am.CONTENT_DIR)
    return open_run(root)


def test_load_and_check(run):
    mapping = am.load_mapping(run, "s001")  # short ids resolve
    assert mapping.version_id == "wave-s001"
    assert [e.term for e in mapping.entries] == ["linear decay", "time stepping"]
    assert mapping.entries[0].lines == [(5, 5), (7, 7)]
    assert mapping.entries[0].line_text() == "lines 5, 7"
    assert am.check_mapping(run, mapping) == []
    assert "differs" in am.check_mapping(run, am.load_mapping(run, "wave-s002"))[0]
    assert am.load_mapping(run, "wave-s003") is None
    lines = run.source("wave-s001").splitlines()
    assert lines[4].strip().startswith("damping") and lines[6].strip() == "x = damping * x"


def test_check_finds_ranges_outside_the_file(run):
    data = {"schema": am.SCHEMA, "versionId": "wave-s001", "entries": [{"term": "t", "equation": "x", "lines": [[8, 99]]}]}
    problems = am.check_mapping(run, am.parse_mapping(data))
    assert problems and "end after the last line" in problems[0]


@pytest.mark.parametrize(
    "data",
    [
        {"schema": "other", "entries": []},
        {"schema": am.SCHEMA, "entries": [{"term": "t", "equation": "x", "lines": [[5, 2]]}]},
        {"schema": am.SCHEMA, "entries": [{"term": "t", "lines": [[1, 2]]}]},
    ],
)
def test_parse_rejects_bad_files(data):
    with pytest.raises(am.MappingError):
        am.parse_mapping(data)


def test_comparison_rows(run):
    ids, rows = am.comparison_rows(run, ["wave-s001", "wave-s002", "wave-s003"])
    assert ids == ["wave-s001", "wave-s002", "wave-s003"]
    by_term = {r["term"]: r for r in rows}
    assert by_term["time stepping"]["wave-s002"] == ""  # absent in s002
    assert by_term["linear decay"]["wave-s002"] == "x_{n+1} = 0.9\\,x_n"
    assert by_term["linear decay"]["wave-s003"] is None  # s003 has no mapping


def test_views_build(run):
    pytest.importorskip("marimo")
    for vid in ("wave-s001", "wave-s002", "wave-s003", "s001"):
        assert am.mapping_view(run, vid) is not None
    assert "No math-to-code mapping" in am.mapping_view(run, "wave-s003").text
    shown = am.mapping_view(run, "wave-s001").text
    assert "linear decay" in shown and "damping * x" in shown


def test_run_without_content(tmp_path):
    pytest.importorskip("marimo")
    run = open_run(make_paper_run(tmp_path / "run"))
    assert "No math-to-code mapping" in am.mapping_view(run, "wave-s001").text


def test_split_equation():
    assert am.split_equation(r"a = b,\quad c = d \qquad e = f") == ["a = b", "c = d", "e = f"]
    assert am.split_equation(r"a = b,\;c = d") == ["a = b", "c = d"]
    assert am.split_equation("f(x, y) = 0") == ["f(x, y) = 0"]  # a comma inside parentheses stays
    assert am.split_equation(r"\begin{cases} a, \quad b \end{cases} = 1") == [r"\begin{cases} a, \quad b \end{cases} = 1"]
    assert am.split_equation(r"x \quad y") == [r"x \quad y"]  # a short line keeps its \quad


def test_by_term_layout(run):
    pytest.importorskip("marimo")
    by_term = am.mapping_view(run, "wave-s001", layout="by_term").text
    whole = am.mapping_view(run, "wave-s001", layout="file").text
    # by_term shows only each entry's own lines; the file layout adds two lines of context
    assert "x = damping * x" in by_term and "out = []" not in by_term.split("Whole source")[0]
    assert "out = []" in whole
    with pytest.raises(ValueError):
        am.mapping_view(run, "wave-s001", layout="other")


def test_content_status_of_a_run_that_writes_its_own_content(run):
    """A run with analysis content writes `calls.jsonl` and `state.json`; a version whose
    mapping call failed gets a plain sentence with the recorded problems, one not reached yet another."""
    import json

    directory = am.content_dir(run)
    assert am.content_status(run, "wave-s003") == ""  # hand-written content: the how-to notice applies
    calls = [
        {"seq": 1, "kind": "mapping", "versionId": "wave-s001", "ok": True, "problems": []},
        {"seq": 2, "kind": "mapping", "versionId": "wave-s003", "ok": False, "failure": None, "problems": ["entry 2 (decay) has no lines"]},
    ]
    (directory / "calls.jsonl").write_text("".join(json.dumps(c) + "\n" for c in calls))
    (directory / "state.json").write_text(json.dumps({"failed": {"wave-s003": 1}, "callSeq": 2}))
    text = am.content_status(run, "wave-s003")
    assert "failed once" in text and "entry 2 (decay) has no lines" in text and "--retry-failed" in text
    (directory / "state.json").write_text(json.dumps({"failed": {}, "callSeq": 2}))
    assert "has not written one for s003 yet" in am.content_status(run, "wave-s003")
    rejected = next(v.id for v in run.versions.values() if not v.admitted)
    assert "rejected attempt" in am.content_status(run, rejected)
    run.run_info = {"spec": {"analysisContent": False}}
    assert "--no-analysis-content" in am.content_status(run, "wave-s003")
