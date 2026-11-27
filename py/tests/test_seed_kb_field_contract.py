"""The seed-time channel-contract assertion (`seed_kb.assert_well_field_names`).

Written because a dataset shipped a wrong `field_names` for the entire life of the dataset: the registry
declared `[density, velocity_x, velocity_y, pressure]` while the HDF5 delivers
`[density, pressure, velocity_x, velocity_y]`, so every candidate ever written for it advected the
flow with the pressure channel standing in for `velocity_x`. A hand-written list nobody compared
against the source is what made that possible, so the check reads the source.

These tests build REAL HDF5 files with the same attribute layout the_well uses, rather than stubbing
the reader — a stubbed reader would only prove the stub agrees with itself. The last test closes the
loop against actual downloaded the_well data when it is present, in both polarities.

Lives in py/tests/ rather than py/autosim_eval/tests/: py/autosim_eval/ is the frozen scorer surface and
this change does not touch it.
"""
import pathlib
import sys
import types

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import seed_kb  # noqa: E402

h5py = pytest.importorskip("h5py")


def spec(name="ds", field_names=()):
    return types.SimpleNamespace(problem_id=name, well_dataset_name=name,
                                 field_names=list(field_names))


def write_well_hdf5(root, name, tiers, dims=("x", "y"), constants=(), split="valid"):
    """A minimal the_well-shaped file: /dimensions + /t{0,1,2}_fields, attrs only.

    `constants` names entries to mark `time_varying=False`, the way the_well flags a field that
    belongs to `constant_fields` rather than to the scored channels. Marked entries get a real
    child dataset (that is where the flag lives); everything else stays attribute-only.
    """
    d = pathlib.Path(root) / name / "data" / split
    d.mkdir(parents=True)
    with h5py.File(d / f"{name}.hdf5", "w") as h:
        h.create_group("dimensions").attrs["spatial_dims"] = list(dims)
        for tier, names in tiers.items():
            g = h.create_group(tier)
            g.attrs["field_names"] = list(names)
            for n in names:
                if n in constants:
                    g.create_dataset(n, data=[0.0]).attrs["time_varying"] = False
    return d


# ───────────────────────────────────────── flattening: tier order and vector expansion

def test_flattens_t0_then_t1_and_expands_vectors(tmp_path, monkeypatch):
    """A the_well layout: t0 scalars first, then the t1 vector split per spatial dim."""
    write_well_hdf5(tmp_path, "trl", {"t0_fields": ["density", "pressure"],
                                      "t1_fields": ["velocity"], "t2_fields": []})
    monkeypatch.setattr(seed_kb, "_well_base", lambda _spec: str(tmp_path))

    assert seed_kb.well_hdf5_field_names(spec("trl")) == [
        "density", "pressure", "velocity_x", "velocity_y"]


def test_expands_rank_two_tier_over_dim_pairs(tmp_path, monkeypatch):
    """tensor_ds's `D_xx, D_xy, D_yx, D_yy` naming — outer dim major."""
    write_well_hdf5(tmp_path, "am", {"t0_fields": ["concentration"],
                                     "t1_fields": ["velocity"], "t2_fields": ["D", "E"]})
    monkeypatch.setattr(seed_kb, "_well_base", lambda _spec: str(tmp_path))

    assert seed_kb.well_hdf5_field_names(spec("am")) == [
        "concentration", "velocity_x", "velocity_y",
        "D_xx", "D_xy", "D_yx", "D_yy", "E_xx", "E_xy", "E_yx", "E_yy"]


# ───────────────────────────────────── non-time-varying entries are NOT scored channels

def test_non_time_varying_tier_entries_are_excluded(tmp_path, monkeypatch):
    """A `t*_fields` entry flagged `time_varying=False` goes to the_well's `constant_fields`.

    REGRESSION. A version of this check that counts every name in the tier attr reports maze_ds as
    `[pressure, density, speed_of_sound, velocity_x, velocity_y]` and refuses to seed it against a
    registry that is correct. Four of thirteen the_well datasets carry such an entry.
    """
    write_well_hdf5(tmp_path, "maze",
                    {"t0_fields": ["pressure", "density", "speed_of_sound"],
                     "t1_fields": ["velocity"]},
                    constants=("density", "speed_of_sound"))
    monkeypatch.setattr(seed_kb, "_well_base", lambda _spec: str(tmp_path))

    # the static context fields are inputs, not channels
    assert seed_kb.well_hdf5_field_names(spec("maze")) == [
        "pressure", "velocity_x", "velocity_y"]
    assert seed_kb.assert_well_field_names(
        spec("maze", ["pressure", "velocity_x", "velocity_y"])) is not None


def test_non_time_varying_scalar_tier_entry_is_excluded(tmp_path, monkeypatch):
    """wave_ds's `mask`: a rank-0 constant sitting in t0_fields beside real channels."""
    write_well_hdf5(tmp_path, "helm",
                    {"t0_fields": ["pressure_re", "pressure_im", "mask"]},
                    constants=("mask",))
    monkeypatch.setattr(seed_kb, "_well_base", lambda _spec: str(tmp_path))

    assert seed_kb.well_hdf5_field_names(spec("helm")) == ["pressure_re", "pressure_im"]


def test_the_valid_split_is_the_one_checked(tmp_path, monkeypatch):
    """`valid` is the only split WELL_ACCESS_TEMPLATE reads, so it is the one worth asserting.

    A plain `*/*.hdf5` glob sorts `test` ahead of it and would validate a split nobody consumes.
    """
    write_well_hdf5(tmp_path, "ds", {"t0_fields": ["right"]}, split="valid")
    write_well_hdf5(tmp_path, "ds", {"t0_fields": ["wrong"]}, split="test")
    monkeypatch.setattr(seed_kb, "_well_base", lambda _spec: str(tmp_path))

    assert seed_kb.well_hdf5_field_names(spec("ds")) == ["right"]


# ───────────────────────────────────────── the assertion, both polarities

def test_raises_with_both_lists_when_the_contract_is_wrong(tmp_path, monkeypatch):
    write_well_hdf5(tmp_path, "trl", {"t0_fields": ["density", "pressure"],
                                      "t1_fields": ["velocity"]})
    monkeypatch.setattr(seed_kb, "_well_base", lambda _spec: str(tmp_path))
    wrong = spec("trl", ["density", "velocity_x", "velocity_y", "pressure"])

    with pytest.raises(ValueError) as e:
        seed_kb.assert_well_field_names(wrong)

    msg = str(e.value)
    assert "trl" in msg
    assert "['density', 'velocity_x', 'velocity_y', 'pressure']" in msg  # what the registry claims
    assert "['density', 'pressure', 'velocity_x', 'velocity_y']" in msg  # what the data delivers


def test_passes_and_returns_the_verified_list_when_correct(tmp_path, monkeypatch):
    write_well_hdf5(tmp_path, "trl", {"t0_fields": ["density", "pressure"],
                                      "t1_fields": ["velocity"]})
    monkeypatch.setattr(seed_kb, "_well_base", lambda _spec: str(tmp_path))
    right = spec("trl", ["density", "pressure", "velocity_x", "velocity_y"])

    assert seed_kb.assert_well_field_names(right) == [
        "density", "pressure", "velocity_x", "velocity_y"]


# ───────────────────────────────────────── scope: only fires where data is reachable

def test_absent_data_skips_the_check_rather_than_failing(tmp_path, monkeypatch):
    """Hermetic (`rotation`), application access-code, and undownloaded the_well datasets must be unaffected —
    a machine without the data must still be able to seed, with any field_names at all."""
    monkeypatch.setattr(seed_kb, "_well_base", lambda _spec: str(tmp_path / "nothing-here"))
    nonsense = spec("absent", ["not", "even", "close"])

    assert seed_kb.well_hdf5_field_names(nonsense) is None
    assert seed_kb.assert_well_field_names(nonsense) is None


def test_file_without_field_attrs_is_a_skip_not_a_pass(tmp_path, monkeypatch):
    """An HDF5 with no t*_fields yields no opinion. It must NOT read as "matches []"."""
    d = tmp_path / "bare" / "data" / "valid"
    d.mkdir(parents=True)
    with h5py.File(d / "bare.hdf5", "w") as h:
        h.create_group("dimensions").attrs["spatial_dims"] = ["x", "y"]
    monkeypatch.setattr(seed_kb, "_well_base", lambda _spec: str(tmp_path))

    assert seed_kb.assert_well_field_names(spec("bare", ["density"])) is None


# ───────────────────────────────────────── against the real downloaded data

