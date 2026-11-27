"""The trajectory loader of the renderer (`autosim_render/trajectory.py`): the application loader
hook, the dataset access code as the loader of every other dataset, and the channel guard."""

import types

import numpy as np
import pytest

import dataset_registry
import autosim_render.trajectory as traj_mod

# An access code as `autosim problem new` and the seed write it: `load_samples()` returns the windows
# of each split. It records the splits the renderer asked for.
ACCESS_CODE = """
import os
import numpy as np
SPLITS_SEEN = os.environ.get("AUTOSIM_INTERNAL_EVAL_SPLITS")
def _window(k):
    return {"data_in": np.full((2, 3, 3, 2), float(k)), "data_out": np.full((5, 3, 3, 2), float(k)),
            "scalars": np.array([0.1 * k]), "dt": 0.25}
def load_samples():
    assert SPLITS_SEEN == "train,val", SPLITS_SEEN
    return {"train": [_window(100)], "val": [_window(k) for k in range(3)]}
"""


@pytest.fixture(autouse=True)
def _no_application(monkeypatch):
    monkeypatch.setattr(dataset_registry, "application_for", lambda dataset_id: None)
    monkeypatch.setattr(traj_mod, "_ACCESS_CODES", {})
    monkeypatch.setattr(traj_mod, "_ACCESS_WINDOWS", {})


def test_an_application_loader_wins_and_none_falls_back_to_the_access_code(monkeypatch):
    calls = []

    def load_trajectory(dataset_id, n_in, n_out, seed, field_names):
        calls.append((dataset_id, n_in, n_out, seed, field_names))
        if dataset_id != "app_ds":
            return None
        return {"data_in": np.ones((n_in, 2, 2, 3)), "data_out": np.ones((n_out, 2, 2, 3)),
                "scalars": np.zeros(1), "dt": 0.5}

    app = types.SimpleNamespace(module=types.SimpleNamespace(load_trajectory=load_trajectory))
    monkeypatch.setattr(dataset_registry, "application_for", lambda dataset_id: app)
    traj_mod.use_access_code("other_ds", ACCESS_CODE)
    got = traj_mod.load_trajectory("app_ds", n_in=2, n_out=3, seed=7, field_names=["a", "b", "c"])
    assert got["dt"] == 0.5 and got["data_in"].shape[-1] == 3
    assert calls == [("app_ds", 2, 3, 7, ["a", "b", "c"])]
    assert traj_mod.load_trajectory("other_ds", n_in=2, n_out=3)["dt"] == 0.25


def test_the_access_code_gives_a_validation_window_cut_to_the_requested_horizon(monkeypatch):
    monkeypatch.delenv("AUTOSIM_INTERNAL_EVAL_SPLITS", raising=False)
    traj_mod.use_access_code("heat1d", ACCESS_CODE)
    got = traj_mod.load_trajectory("heat1d", n_out=4, seed=0, field_names=["u", "v"])
    assert got["data_in"].shape == (2, 3, 3, 2)
    assert got["data_out"].shape == (4, 3, 3, 2)
    assert got["dt"] == 0.25
    # A validation window (values 0 to 2), never the training window (value 100).
    assert float(got["data_in"].flat[0]) < 3
    # A horizon longer than the window keeps the dataset's horizon.
    assert traj_mod.load_trajectory("heat1d", n_out=256)["data_out"].shape[0] == 5
    # The seed picks the window; the same seed picks the same window.
    a = traj_mod.load_trajectory("heat1d", seed=3)["data_in"].flat[0]
    assert traj_mod.load_trajectory("heat1d", seed=3)["data_in"].flat[0] == a
    # The split variable of the evaluator is restored.
    assert "AUTOSIM_INTERNAL_EVAL_SPLITS" not in __import__("os").environ


def test_a_dataset_without_hook_or_access_code_names_both_loaders():
    with pytest.raises(RuntimeError, match="no load_trajectory and the request carries no access code"):
        traj_mod.load_trajectory("heat1d")


def test_channel_guard_raises_on_mismatch_and_never_truncates():
    traj_mod.use_access_code("layer_ds", ACCESS_CODE)
    ok = traj_mod.load_trajectory("layer_ds", n_out=2, field_names=["u", "v"])
    assert ok["data_in"].shape[-1] == 2

    with pytest.raises(ValueError, match="channel-count mismatch"):
        traj_mod.load_trajectory("layer_ds", n_out=2, field_names=["u", "v", "p", "mask"])

    # Omitting field_names takes the dataset's layout: no guard, no raise.
    assert traj_mod.load_trajectory("layer_ds", n_out=2)["data_in"].shape[-1] == 2
