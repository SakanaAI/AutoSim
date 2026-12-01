"""Contract tests of the plankton example, run against the Python data plane of AutoSim.

They check what the example guarantees: the registry loads the dataset with its description and
gives the agent no reference program, the staged data load through the generated access code with
the declared layout, the generating model of `tools/` reproduces the data, and the data move: a
copy of the last input frame (persistence) is far from the targets.
"""

import dataclasses
import importlib.util
import os
import pathlib

import numpy as np
import pytest

import dataset_registry as reg
import seed_kb

APP_DIR = pathlib.Path(__file__).resolve().parents[1]
ID = "plankton_patches"
h5py = pytest.importorskip("h5py")


def _load(path: pathlib.Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


stage = _load(APP_DIR / "tools" / "stage_plankton.py", "plankton_stage")
reference = _load(APP_DIR / "tools" / "reference_plankton.py", "plankton_reference")


@pytest.fixture(scope="module")
def staged(tmp_path_factory):
    root = tmp_path_factory.mktemp("plankton")
    stage.stage(root)
    return dataclasses.replace(reg.BUILTIN[ID], data_root=str(root))


def _samples(spec, splits="train,val,test"):
    previous = os.environ.get("AUTOSIM_INTERNAL_EVAL_SPLITS")
    os.environ["AUTOSIM_INTERNAL_EVAL_SPLITS"] = splits
    try:
        ns: dict = {}
        exec(compile(seed_kb.rollout_access(spec), "<access>", "exec"), ns)
        return ns["load_samples"]()
    finally:
        if previous is None:
            os.environ.pop("AUTOSIM_INTERNAL_EVAL_SPLITS", None)
        else:
            os.environ["AUTOSIM_INTERNAL_EVAL_SPLITS"] = previous


def test_registry_loads_the_application():
    spec = reg.BUILTIN[ID]
    assert pathlib.Path(spec.app_dir) == APP_DIR
    assert spec.description().startswith("# plankton_patches")
    # The agent receives neither a reference program nor a rubric of this dataset.
    assert spec.rubric() is None
    assert seed_kb.app_references(spec, "python") == []
    app = reg.application_for(ID)
    assert app is not None and app.name == "plankton-patches"
    root = os.environ.get("PLANKTON_DATA_ROOT") or str(APP_DIR / "data")
    assert app.provenance()["datasetRoots"] == {ID: os.path.join(root, ID)}


def test_staged_data_load_with_the_declared_layout(staged):
    assert stage.check(pathlib.Path(staged.data_root))
    splits = _samples(staged)
    assert {k: len(v) for k, v in splits.items() if v} == {"train": 24, "val": 12, "test": 12}
    s = splits["val"][0]
    assert s["data_in"].shape == (4, 48, 48, 2)
    assert s["data_out"].shape == (12, 48, 48, 2)
    assert s["scalars"].shape == (3,)
    assert s["dt"] == pytest.approx(1.0)


def test_reference_reproduces_the_data_and_persistence_does_not(staged):
    val = _samples(staged, "val")["val"]
    for s in val[:4]:
        truth = s["data_out"]
        pred = reference.rollout(s["data_in"], s["scalars"], s["dt"], truth.shape[0])
        assert np.sqrt(np.mean((pred - truth) ** 2)) < 1e-5
        persistence = np.broadcast_to(s["data_in"][-1], truth.shape)
        assert np.sqrt(np.mean((persistence - truth) ** 2)) > 0.05
