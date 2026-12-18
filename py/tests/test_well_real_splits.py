"""Tests that WELL_ACCESS_TEMPLATE loads dedicated train/valid/test split dirs when present."""
from __future__ import annotations

import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest

PY_DIR = Path(__file__).resolve().parents[1]
if str(PY_DIR) not in sys.path:
    sys.path.insert(0, str(PY_DIR))

import seed_kb  # noqa: E402


class _SplitFakeWellDataset:
    """Fake WellDataset distinguishing train/valid/test via distinct value offsets."""

    _OFFSETS = {"train": 100.0, "valid": 200.0, "test": 300.0}

    def __init__(self, path="", well_split_name="valid", n_steps_input=2, n_steps_output=4,
                 max_rollout_steps=None, **_kwargs):
        self.split = well_split_name
        self.base = self._OFFSETS[well_split_name]
        # 2 files x 3 trajectories x 4 windows = 24 windows per split
        self.n_windows_per_trajectory = np.array([4, 4])
        self.file_index_offsets = np.array([-1, 12, 24])
        self._n_in = n_steps_input
        self._n_out = min(n_steps_output, max_rollout_steps or n_steps_output)

    def __len__(self):
        return 24

    def __getitem__(self, idx):
        t = np.arange(self._n_out, dtype=np.float32)[:, None, None, None]
        val = np.float32(self.base + idx) + 0.1 * t
        return {
            "input_fields": np.broadcast_to(np.float32(self.base + idx), (self._n_in, 4, 4, 1)).copy(),
            "output_fields": np.broadcast_to(val, (self._n_out, 4, 4, 1)).copy(),
            "constant_scalars": np.array([self.base, float(idx)], dtype=np.float64),
            "input_time_grid": np.arange(self._n_in, dtype=np.float64) * 0.1,
            "output_time_grid": (self._n_in + np.arange(self._n_out, dtype=np.float64)) * 0.1,
        }


def _render_load_samples(root: Path, *, group_aware: bool = False):
    code = seed_kb.WELL_ACCESS_TEMPLATE.format(
        well_locator=f"path={str(root)!r}",
        name="fake_split_ds",
        n_in=2,
        horizon=4,
        ood_h=6,
        n_train=4,
        n_val=3,
        n_test=5,
        n_ood=2,
        static_field_names=[],
        group_aware=repr(group_aware),
        well_extra="",
        calendar_code="",
        forcing_code="",
        file_split_code="",
    )
    ns: dict = {}
    exec(compile(code, "<well_access_test>", "exec"), ns)
    return ns["load_samples"]


def _make_split_dirs(tmp_path: Path, splits: tuple[str, ...]) -> Path:
    root = tmp_path / "fake_split_ds"
    for sp in splits:
        d = root / "data" / sp
        d.mkdir(parents=True, exist_ok=True)
        (d / "data_0.hdf5").write_bytes(b"")
    return root


def _with_fake_well(monkeypatch):
    fake_data = types.ModuleType("the_well.data")
    fake_data.WellDataset = _SplitFakeWellDataset
    fake_pkg = types.ModuleType("the_well")
    fake_pkg.data = fake_data
    monkeypatch.setitem(sys.modules, "the_well", fake_pkg)
    monkeypatch.setitem(sys.modules, "the_well.data", fake_data)


def test_dedicated_train_valid_test_splits_and_independent_rngs(tmp_path, monkeypatch):
    _with_fake_well(monkeypatch)
    root = _make_split_dirs(tmp_path, ("train", "valid", "test"))
    load_samples = _render_load_samples(root, group_aware=False)

    monkeypatch.setenv("AUTOSIM_INTERNAL_EVAL_SEED", "7")
    monkeypatch.setenv("AUTOSIM_INTERNAL_EVAL_SPLITS", "train,val,test,ood")
    full = load_samples()

    assert len(full["train"]) == 4
    assert len(full["val"]) == 3
    assert len(full["test"]) == 5
    assert len(full["ood"]) == 2
    assert all(100.0 <= r["scalars"][0] == 100.0 for r in full["train"])
    assert all(r["scalars"][0] == 200.0 for r in full["val"])
    assert all(r["scalars"][0] == 300.0 for r in full["test"])
    assert all(r["scalars"][0] == 300.0 for r in full["ood"])

    monkeypatch.setenv("AUTOSIM_INTERNAL_EVAL_SPLITS", "train")
    train_only = load_samples()
    assert [r["scalars"][1] for r in train_only["train"]] == [r["scalars"][1] for r in full["train"]]

    monkeypatch.setenv("AUTOSIM_INTERNAL_EVAL_SPLITS", "val")
    val_only = load_samples()
    assert [r["scalars"][1] for r in val_only["val"]] == [r["scalars"][1] for r in full["val"]]


def test_dedicated_splits_with_group_aware_enabled(tmp_path, monkeypatch):
    _with_fake_well(monkeypatch)
    root = _make_split_dirs(tmp_path, ("train", "valid", "test"))
    load_samples = _render_load_samples(root, group_aware=True)

    monkeypatch.setenv("AUTOSIM_INTERNAL_EVAL_SEED", "3")
    monkeypatch.setenv("AUTOSIM_INTERNAL_EVAL_SPLITS", "train,val,test")
    full = load_samples()
    assert [r["scalars"][0] for r in full["train"]] == [100.0] * 4
    assert [r["scalars"][0] for r in full["val"]] == [200.0] * 3
    assert [r["scalars"][0] for r in full["test"]] == [300.0] * 5


def test_train_plus_valid_without_test_splits_valid_for_val_and_test(tmp_path, monkeypatch):
    _with_fake_well(monkeypatch)
    root = _make_split_dirs(tmp_path, ("train", "valid"))
    load_samples = _render_load_samples(root, group_aware=False)

    monkeypatch.setenv("AUTOSIM_INTERNAL_EVAL_SEED", "5")
    monkeypatch.setenv("AUTOSIM_INTERNAL_EVAL_SPLITS", "train,val,test")
    full = load_samples()
    assert all(r["scalars"][0] == 100.0 for r in full["train"])
    assert all(r["scalars"][0] == 200.0 for r in full["val"])
    assert all(r["scalars"][0] == 200.0 for r in full["test"])
    val_idx = {r["scalars"][1] for r in full["val"]}
    test_idx = {r["scalars"][1] for r in full["test"]}
    assert val_idx.isdisjoint(test_idx)


def test_valid_only_directory_keeps_legacy_single_pool_fallback(tmp_path, monkeypatch):
    _with_fake_well(monkeypatch)
    root = _make_split_dirs(tmp_path, ("valid",))
    load_samples = _render_load_samples(root, group_aware=False)

    monkeypatch.setenv("AUTOSIM_INTERNAL_EVAL_SEED", "9")
    monkeypatch.setenv("AUTOSIM_INTERNAL_EVAL_SPLITS", "train,val,test")
    full = load_samples()
    for split_name in ("train", "val", "test"):
        assert all(r["scalars"][0] == 200.0 for r in full[split_name])
    seen = (
        {r["scalars"][1] for r in full["train"]}
        | {r["scalars"][1] for r in full["val"]}
        | {r["scalars"][1] for r in full["test"]}
    )
    assert len(seen) == 12
