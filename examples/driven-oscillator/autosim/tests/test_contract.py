"""Contract tests for the driven-oscillator `predict` example application."""

import dataclasses
import importlib.util
import os
import pathlib

import numpy as np
import pytest

import dataset_registry as reg
import seed_kb

APP_DIR = pathlib.Path(__file__).resolve().parents[1]
ID = "driven_oscillator"


def _load(path: pathlib.Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


stage_mod = _load(APP_DIR / "tools" / "stage_driven_oscillator.py", "driven_oscillator_stage")
metrics_mod = _load(APP_DIR / "metrics" / "driven_oscillator.py", "driven_oscillator_metrics")
reference = _load(APP_DIR / "tools" / "reference_driven_oscillator.py", "driven_oscillator_reference")


@pytest.fixture()
def staged(tmp_path):
    stage_mod.stage(tmp_path)
    return dataclasses.replace(reg.BUILTIN[ID], data_root=str(tmp_path))


def _examples(spec, splits="train,val,test"):
    previous = os.environ.get("AUTOSIM_INTERNAL_EVAL_SPLITS")
    os.environ["AUTOSIM_INTERNAL_EVAL_SPLITS"] = splits
    try:
        ns: dict = {}
        exec(compile(seed_kb.predict_access(spec), "<access>", "exec"), ns)
        return ns["load_samples"]()
    finally:
        if previous is None:
            os.environ.pop("AUTOSIM_INTERNAL_EVAL_SPLITS", None)
        else:
            os.environ["AUTOSIM_INTERNAL_EVAL_SPLITS"] = previous


def test_registry_loads_predict_application():
    spec = reg.BUILTIN[ID]
    assert pathlib.Path(spec.app_dir) == APP_DIR
    assert spec.protocol == "predict"
    assert spec.entry_function == "predict"
    assert spec.input_names == ["driving_params"]
    assert spec.output_names == ["steady_response"]
    assert spec.protocol_record() == {
        "kind": "predict",
        "entry": "predict",
        "inputs": ["driving_params"],
        "outputs": ["steady_response"],
    }
    assert spec.description().startswith("# driven_oscillator")
    assert spec.rubric() is None
    assert seed_kb.app_references(spec, "python") == []


def test_staged_data_load_with_predict_layout(staged):
    assert stage_mod.check(pathlib.Path(staged.data_root))
    splits = _examples(staged)
    assert {k: len(v) for k, v in splits.items()} == {"train": 256, "val": 128, "test": 128}
    ex = splits["val"][0]
    assert ex["inputs"]["driving_params"].shape == (2,)
    assert ex["targets"]["steady_response"].shape == (2,)


def test_reference_solver_matches_validation_and_metrics(staged):
    splits = _examples(staged, "train,val")
    train_x = np.stack([e["inputs"]["driving_params"] for e in splits["train"]], axis=0)
    train_y = np.stack([e["targets"]["steady_response"] for e in splits["train"]], axis=0)
    val_x = np.stack([e["inputs"]["driving_params"] for e in splits["val"]], axis=0)
    val_y = np.stack([e["targets"]["steady_response"] for e in splits["val"]], axis=0)

    reference.fit({"inputs": {"driving_params": train_x}, "targets": {"steady_response": train_y}})
    assert 0.98 < reference.parameters()["static_scale"] < 1.02
    preds = reference.predict(val_x)
    assert preds.shape == val_y.shape
    rmse = float(np.sqrt(np.mean((preds - val_y) ** 2)))
    assert rmse < 0.1
    rel_err = np.mean([metrics_mod.gain_rel_error(p, t, e, {}) for p, t, e in zip(preds, val_y, splits["val"])])
    phase_err = np.mean([metrics_mod.phase_mae(p, t, e, {}) for p, t, e in zip(preds, val_y, splits["val"])])
    assert rel_err < 0.05
    assert phase_err < 0.05
