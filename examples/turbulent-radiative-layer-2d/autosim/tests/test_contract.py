"""Contract tests of the turbulent radiative layer example, run against the Python data plane of
AutoSim.

They check what the application guarantees: the registry loads the dataset with the description,
rubric and reference source of the paper's runs and with no data location unless
`TRL2D_DATA_ROOT` names one; on the downloaded data, the channel order of the files matches the
registry, the windows of each split load with the declared layout, and the persistence program of
`tools/` returns that layout. The data tests skip when the data or The Well's loader is absent.
"""

import importlib.util
import json
import os
import pathlib

import numpy as np
import pytest

import dataset_registry as reg
import seed_kb

APP_DIR = pathlib.Path(__file__).resolve().parents[1]
ID = "turbulent_radiative_layer_2D"
SPEC = reg.BUILTIN[ID]
VALID = pathlib.Path(SPEC.data_root or "") / ID / "data" / "valid"
HAS_DATA = bool(SPEC.data_root) and any(VALID.glob("*.hdf5"))
needs_data = pytest.mark.skipif(
    not HAS_DATA, reason="TRL2D_DATA_ROOT unset or without turbulent_radiative_layer_2D/data/valid/*.hdf5")


def _persistence():
    spec = importlib.util.spec_from_file_location("trl2d_persistence", APP_DIR / "tools" / "persistence.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _samples(splits: str) -> dict:
    """The windows of the named splits, through the access code that the seed bakes."""
    pytest.importorskip("the_well.data", reason="The Well's loader is not installed: autosim setup --extras well")
    previous = os.environ.get("AUTOSIM_INTERNAL_EVAL_SPLITS")
    os.environ["AUTOSIM_INTERNAL_EVAL_SPLITS"] = splits
    try:
        ns: dict = {}
        exec(compile(seed_kb.well_access(SPEC), "<access>", "exec"), ns)
        return ns["load_samples"]()
    finally:
        if previous is None:
            os.environ.pop("AUTOSIM_INTERNAL_EVAL_SPLITS", None)
        else:
            os.environ["AUTOSIM_INTERNAL_EVAL_SPLITS"] = previous


def test_registry_loads_the_dataset_with_the_text_of_the_paper_runs():
    assert pathlib.Path(SPEC.app_dir) == APP_DIR
    app = reg.application_for(ID)
    assert app is not None and app.name == "turbulent-radiative-layer-2d"
    assert SPEC.description() == (APP_DIR / "descriptions" / f"{ID}.md").read_text()
    assert SPEC.rubric() == json.loads((APP_DIR / "rubrics" / f"{ID}.json").read_text())
    assert SPEC.field_names == ["density", "pressure", "velocity_x", "velocity_y"]
    assert SPEC.scalar_names == ["t_cool"]
    # The data location comes from the environment only.
    assert SPEC.data_root == (os.environ.get("TRL2D_DATA_ROOT") or None)


def test_the_reference_source_is_the_athena_generator_with_its_licence():
    refs = seed_kb.app_references(SPEC, "python")
    assert len(refs) == 1
    ref = refs[0]
    assert ref["tags"] == ["generator", "reference"]
    assert ref["source"] == "github.com/PrincetonUniversity/athena @ src/pgen/kh.cpp (Athena++)"
    assert "Licensed under the 3-clause BSD License" in ref["runCode"]
    # The entry names no language, so Julia runs receive the same source.
    assert seed_kb.app_references(SPEC, "julia") == refs
    licence = (APP_DIR / "references" / "LICENSE.athena").read_text()
    assert licence.startswith("BSD 3-Clause License") and "PrincetonUniversity" in licence
    # The persistence program of tools/ is a check of the installation, never a reference.
    assert all("def rollout" not in r["runCode"] for r in refs)


@needs_data
def test_the_files_deliver_the_registry_channel_order():
    assert seed_kb.well_hdf5_field_names(SPEC) == SPEC.field_names


@needs_data
def test_windows_load_with_the_declared_layout_and_persistence_returns_it():
    splits = _samples("train,val,test")
    assert {k: len(v) for k, v in splits.items() if v} == {"train": SPEC.n_train, "val": SPEC.n_val, "test": SPEC.n_test}
    s = splits["val"][0]
    assert s["data_in"].shape == (SPEC.n_steps_input, 128, 384, 4)
    assert s["data_out"].shape == (SPEC.rollout_horizon, 128, 384, 4)
    assert s["scalars"].shape == (1,)
    # The files store t_cool in float32.
    t_cool = float(s["scalars"][0])
    assert min(abs(t_cool - v) for v in (0.03, 0.06, 0.10, 0.18, 0.32, 0.56, 1.00, 1.78, 3.16)) < 1e-6
    assert s["dt"] == pytest.approx(1.597033, abs=1e-5)
    pred = _persistence().rollout(s["data_in"], s["scalars"], s["dt"], s["data_out"].shape[0])
    assert pred.shape == s["data_out"].shape and np.isfinite(pred).all()
