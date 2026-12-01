"""The discoveries text: read from the run directory, shown with its producer, absent without a file."""

import shutil
from pathlib import Path

import pytest

from autosim_viz import discoveries as ad
from autosim_viz.mapping import CONTENT_DIR
from autosim_viz.run import open_run

from fixtures import make_paper_run

CONTENT = Path(__file__).resolve().parent / "data" / "analysis-content"


def test_discoveries_view(tmp_path):
    root = make_paper_run(tmp_path / "run")
    shutil.copytree(CONTENT, root / CONTENT_DIR)
    run = open_run(root)
    assert ad.discoveries_text(run).startswith("### What the run found")
    assert ad.discoveries_provenance(run)["generatedBy"] == "test fixture"
    pytest.importorskip("marimo")
    view = ad.discoveries_view(run)
    assert "s003" in view.text and "Written by test fixture" in view.text


def test_no_file_returns_none(tmp_path):
    run = open_run(make_paper_run(tmp_path / "run"))
    assert ad.discoveries_text(run) is None
    assert ad.discoveries_view(run) is None
    assert ad.discoveries_provenance(run) == {}
