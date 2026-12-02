"""Contract tests of the template application, run against the Python data plane of AutoSim.

They check what an application must guarantee: the registry loads the dataset with its description,
the staged data load through the generated access code with the declared layout, the exact program
of `tools/` reproduces the data and stays out of the seed, and the problem metrics follow the
interface.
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
ID = "damped_wave"
h5py = pytest.importorskip("h5py")


def _load(path: pathlib.Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


stage_damped_wave = _load(APP_DIR / "tools" / "stage_damped_wave.py", "app_template_stage_damped_wave")
damped_wave_metrics = _load(APP_DIR / "metrics" / "damped_wave.py", "damped_wave_metrics")
reference = _load(APP_DIR / "tools" / "reference_damped_wave.py", "app_template_reference")


@pytest.fixture()
def staged(tmp_path):
    stage_damped_wave.stage(tmp_path)
    return dataclasses.replace(reg.BUILTIN[ID], data_root=str(tmp_path))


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
    assert spec.description().startswith("# damped_wave")
    # The agent receives neither a reference program nor a rubric of this dataset.
    assert spec.rubric() is None
    assert seed_kb.app_references(spec, "python") == []
    app = reg.application_for(ID)
    assert app is not None and app.name == "damped-wave"
    prov = app.provenance()
    assert prov["datasets"] == [ID] and prov["displayNames"] == {ID: spec.display_name}
    # The resolved data location: `DAMPED_WAVE_DATA_ROOT`, else `data/` of the application directory.
    root = os.environ.get("DAMPED_WAVE_DATA_ROOT") or str(APP_DIR / "data")
    assert prov["datasetRoots"] == {ID: os.path.join(root, "damped_wave")}


def test_staged_data_load_with_the_declared_layout(staged):
    assert stage_damped_wave.check(pathlib.Path(staged.data_root))
    splits = _samples(staged)
    assert {k: len(v) for k, v in splits.items() if v} == {"train": 8, "val": 4, "test": 4}
    s = splits["val"][0]
    assert s["data_in"].shape == (4, 4, 16, 1)
    assert s["data_out"].shape == (8, 4, 16, 1)
    assert s["scalars"].shape == (2,)
    assert s["dt"] == pytest.approx(0.1, abs=1e-6)


def test_reference_reproduces_the_data_and_the_metrics_read_it(staged):
    val = _samples(staged, "val")["val"]
    for s in val:
        pred = reference.rollout(s["data_in"], s["scalars"], s["dt"], s["data_out"].shape[0])
        truth = s["data_out"]
        assert np.abs(pred - truth).max() < 1e-4
        assert damped_wave_metrics.corr_mean(pred, truth, s, {}) == pytest.approx(1.0, abs=1e-4)
        assert damped_wave_metrics.corr_last(pred, truth, s, {}) == pytest.approx(1.0, abs=1e-4)
        assert damped_wave_metrics.amp_ratio(pred, truth, s, {}) == pytest.approx(1.0, abs=1e-4)
    # A constant prediction has no pattern; the metric leaves the window out.
    s = val[0]
    assert damped_wave_metrics.corr_last(np.zeros_like(s["data_out"]), s["data_out"], s, {}) is None
