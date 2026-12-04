"""Parameter and term tracking: format, table, and parameter influence view."""

import math
import shutil
from pathlib import Path

import pytest

from autosim_viz import analysis as aa
from autosim_viz import parameters as ap
from autosim_viz.mapping import CONTENT_DIR
from autosim_viz.run import open_run

from fixtures import make_paper_run

CONTENT = Path(__file__).resolve().parent / "data" / "analysis-content"


@pytest.fixture
def run(tmp_path):
    root = make_paper_run(tmp_path / "run")
    shutil.copytree(CONTENT, root / CONTENT_DIR)
    return open_run(root)


def test_tracking_table(run):
    table = ap.tracking_table(run, "valRmse")
    assert list(table["version"]) == ["wave-s001", "wave-s002", "wave-s003"]
    assert list(table.columns)[-1] == "valRmse"
    assert list(table["d"]) == [1.0, 0.9, 0.7]
    assert math.isnan(table["gain"].iloc[0]) and table["gain"].iloc[2] == 2.0
    assert list(table["term: numerical scheme"]) == [1, 0, 1]


def test_parameter_influence_view_builds(run, tmp_path):
    pytest.importorskip("marimo")
    view = aa.parameter_influence_view(run, selected_a="wave-s003")
    assert view is not None and "s003" in view.text
    empty = open_run(make_paper_run(tmp_path / "plain"))
    assert aa.parameter_influence_view(empty) is None


def test_parse_rejects_wrong_schema():
    with pytest.raises(ap.TrackingError):
        ap.parse_tracking({"schema": "other"})
