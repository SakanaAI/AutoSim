"""The notebook components build on every run generation without a browser."""

import pytest

from autosim_viz import analysis as aa
from autosim_viz.run import open_run

from fixtures import make_explanation_run, make_notebook_run, make_paper_run

av = pytest.importorskip("autosim_viz.components")


@pytest.mark.parametrize("make", [make_paper_run, make_notebook_run, make_explanation_run])
def test_components_build(tmp_path, make):
    run = open_run(make(tmp_path / "run"))
    assert av.steps_table(run, "wave-s003") is not None
    assert av.journal_view(run) is not None
    assert av.source_view(run, "wave-s003") is not None
    src_a = run.source("wave-s003") or ""
    src_b = run.source("wave-s002") or ""
    assert av.diff_html(src_b, src_a, "s002", "s003") is not None


def test_folds_build_on_open():
    built = []
    fold = av.folded("More", lambda: built.append(1) or "content")
    assert fold is not None and built == []  # nothing is built until the reader opens the fold


def test_selection_cells_rerun_after_their_own_click():
    # marimo does not re-run the cell whose UI element called a state setter unless the state allows
    # self loops, and UI elements must be returned as non-underscore globals for click dispatch.
    import ast
    from pathlib import Path

    source = (Path(__file__).parent.parent / "notebooks" / "analysis.py").read_text()
    tree = ast.parse(source)
    cells = [ast.unparse(f) for f in tree.body if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef))]
    state = next(code for code in cells if "set_pair = mo.state(" in code)
    assert "allow_self_loops=True" in state
    nav = next(code for code in cells if "aa.lineage_nav_tree(" in code)
    assert "selected_a=version_a" in nav and "selected_b=version_b" in nav and "on_select=" in nav
    assert "tree_el" in nav and "swap_btn" in nav and "reset_btn" in nav


def _image_only_media(root, with_index):
    """Turn a fixture run into a run whose cases are images only (preview PNGs, no MP4 video)."""
    import json
    import sqlite3

    conn = sqlite3.connect(root / "kb.sqlite")
    records = []
    for (vid,) in conn.execute("SELECT simulationId FROM explanations WHERE admitted = 1").fetchall():
        media = root / "explanations" / "versions" / vid / "media"
        (media / "case-0.mp4").unlink()
        (media / "case-1.png").write_bytes(b"\x89PNG")
        paths = [f"explanations/versions/{vid}/media/case-{i}.png" for i in (0, 1)]
        conn.execute("UPDATE explanations SET media = ? WHERE simulationId = ?", (json.dumps(paths), vid))
        cases = [
            {"id": f"case-{i}", "label": label, "video": None, "preview": f"versions/{vid}/media/case-{i}.png"}
            for i, label in enumerate(("validation predictions against targets, 60 examples", "validation example 0"))
        ]
        records.append({"versionId": vid, "simulationId": vid, "datasetId": "wave", "status": "admitted", "media": {"status": "ready", "cases": cases}})
    conn.commit()
    conn.close()
    if with_index:
        (root / "explanations" / "index.json").write_text(json.dumps({"schema": "autosim.explanation-artifacts/v1", "versions": records}))
    return root


@pytest.mark.parametrize("with_index", [False, True])
def test_image_only_cases_are_shown(tmp_path, with_index):
    run = open_run(_image_only_media(make_explanation_run(tmp_path / "run"), with_index))
    clips = run.versions["wave-s003"].clips
    assert len(clips) == 2 and all(c.video is None and c.preview.is_file() for c in clips)
    if with_index:
        assert clips[0].label == "validation predictions against targets, 60 examples"
    assert run.availability()["media"]
    view = aa.unified_agreement_view(run, "wave-s003", "wave-s002", case_idx=1)
    assert view is not None
