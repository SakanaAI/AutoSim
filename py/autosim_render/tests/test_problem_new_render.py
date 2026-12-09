"""A re-rolled render of a `problem new` dataset: the application defines no `load_trajectory`, so
`viz frames` and `viz animate` load the trajectory through the dataset's access code, as the
evaluator does."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

PY = Path(__file__).resolve().parents[2]  # py/
sys.path.insert(0, str(PY))
sys.path.insert(0, str(PY / "autosim_eval" / "tests"))

import test_scaffold_rollout as problem  # noqa: E402

from autosim_eval import scaffold  # noqa: E402


@pytest.fixture()
def access_code(tmp_path, monkeypatch):
    import seed_kb

    import autosim_render.trajectory as traj_mod

    out = tmp_path / "app"
    scaffold.run(str(problem._trajectories(tmp_path)), str(problem._draft(tmp_path)), str(out))
    import dataset_registry as reg
    registry: dict = {}
    app = reg.load_application(str(out), registry)
    spec = registry[app.datasets[0]]
    # The access code finds the split manifest through the application directory, which
    # `autosim viz` exports from run.json.
    monkeypatch.setenv("AUTOSIM_APP_DIR", str(out))
    monkeypatch.delenv("AUTOSIM_INTERNAL_EVAL_SPLITS", raising=False)
    monkeypatch.setattr(traj_mod, "_ACCESS_CODES", {})
    monkeypatch.setattr(traj_mod, "_ACCESS_WINDOWS", {})
    return seed_kb.rollout_access(spec)


def test_frames_of_a_problem_new_dataset(tmp_path, access_code):
    from autosim_render.frames import frames

    res = frames({"datasetId": "wave_decay", "accessCode": access_code, "runCode": problem.DECAY,
                  "outDir": str(tmp_path / "frames"), "fieldNames": ["u", "v"]})
    assert res["ok"], res["message"]
    assert res["count"] >= 1 and all(os.path.exists(p) for p in res["paths"])
    # The exact program reproduces the validation window.
    assert res["meanRmse"] < 1e-6


def test_animate_of_a_problem_new_dataset(tmp_path, access_code):
    from autosim_render.animate import animate

    res = animate({"datasetId": "wave_decay", "accessCode": access_code, "runCode": problem.DECAY,
                   "outPath": str(tmp_path / "media" / "wave_decay-s001.mp4"), "fieldNames": ["u", "v"],
                   "nSamples": 2})
    assert res["ok"], res["message"]
    assert res["count"] == 2 and all(os.path.exists(p) for p in res["paths"])


def test_frames_without_an_access_code_say_which_loader_is_missing(tmp_path, access_code):
    from autosim_render.frames import frames

    res = frames({"datasetId": "wave_decay", "runCode": problem.DECAY, "outDir": str(tmp_path / "frames")})
    assert not res["ok"]
    assert "no load_trajectory and the request carries no access code" in res["message"]
