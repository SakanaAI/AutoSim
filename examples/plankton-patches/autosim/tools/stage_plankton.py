"""Generate and stage the dataset `plankton_patches` into a data root, as HDF5 files written with h5py.

    python stage_plankton.py <data root>     writes <data root>/plankton_patches/data/valid/*.hdf5

The data are generated here, so the repository holds no data. The time loop is `advance()` of
`reference_plankton.py` (the hidden model, beside this file). Each split file holds whole
trajectories on a 48 x 48 periodic grid, 48 frames each at a spacing of 1 time unit, recorded after
a spin-up of 30 time units from smooth random patches: train 8, val 4, test 4.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import pathlib
import sys

import numpy as np

NAME = "plankton_patches"
N, N_T, DT, SPIN_UP = 48, 48, 1.0, 30
FIELDS = ["prey", "grazer"]
SCALARS = ["current_x", "current_y", "nutrient"]
SPLITS = {"train": 8, "val": 4, "test": 4}
_SEEDS = {"train": 11, "val": 12, "test": 13}


def _reference():
    path = pathlib.Path(__file__).resolve().with_name("reference_plankton.py")
    spec = importlib.util.spec_from_file_location("plankton_reference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _patches(rng: np.random.Generator) -> np.ndarray:
    """A smooth random field on the grid with mean 0.25: Gaussian-filtered noise, clipped at 0.02."""
    k = 2.0 * np.pi * np.fft.fftfreq(N)
    kx, ky = np.meshgrid(k, k, indexing="xy")
    noise = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
    f = np.real(np.fft.ifft2(np.exp(-8.0 * (kx ** 2 + ky ** 2)) * noise))
    return np.clip(0.25 * (1.0 + 0.6 * f / f.std()), 0.02, None)


def trajectories(split: str, n: int) -> tuple[np.ndarray, np.ndarray]:
    """(fields [n, time, ny, nx, 2] float32, scalars [n, 3] float64) of one split, deterministic."""
    reference = _reference()
    rng = np.random.default_rng(_SEEDS[split])
    fields, scalars = [], []
    for _ in range(n):
        s = np.array([*rng.uniform(-1.0, 1.0, 2), rng.uniform(0.75, 1.0)])
        p, z = _patches(rng), _patches(rng)
        frames = reference.advance(p, z, s, DT, SPIN_UP + N_T)[SPIN_UP:]
        fields.append(frames.astype(np.float32))
        scalars.append(s)
    return np.stack(fields), np.stack(scalars)


def write_split(path: pathlib.Path, fields: np.ndarray, scalars: np.ndarray) -> None:
    import h5py  # noqa: PLC0415 - staging only

    with h5py.File(path, "w") as f:
        f.attrs["dataset_name"] = NAME
        f.attrs["grid_type"] = "cartesian"
        f.attrs["n_spatial_dims"] = 2
        f.attrs["n_trajectories"] = fields.shape[0]
        f.attrs["simulation_parameters"] = SCALARS
        dims = f.create_group("dimensions")
        dims.attrs["spatial_dims"] = ["y", "x"]
        tt = dims.create_dataset("time", data=(np.arange(N_T) * DT).astype(np.float32))
        tt.attrs["sample_varying"], tt.attrs["time_varying"] = False, True
        for name in ("y", "x"):
            c = dims.create_dataset(name, data=np.arange(N, dtype=np.float32))
            c.attrs["sample_varying"], c.attrs["time_varying"] = False, False
        bcs = f.create_group("boundary_conditions")
        for name in ("y", "x"):
            g = bcs.create_group(f"{name}_periodic")
            g.attrs["associated_dims"] = [name]
            g.attrs["associated_fields"] = []
            g.attrs["bc_type"] = "PERIODIC"
            g.attrs["sample_varying"], g.attrs["time_varying"] = False, False
            mask = np.zeros(N, dtype=bool)
            mask[0] = mask[-1] = True
            g.create_dataset("mask", data=mask)
        sg = f.create_group("scalars")
        sg.attrs["field_names"] = SCALARS
        for j, name in enumerate(SCALARS):
            d = sg.create_dataset(name, data=scalars[:, j])
            d.attrs["sample_varying"], d.attrs["time_varying"] = True, False
        t0 = f.create_group("t0_fields")
        t0.attrs["field_names"] = FIELDS
        for j, name in enumerate(FIELDS):
            d = t0.create_dataset(name, data=fields[..., j])
            d.attrs["dim_varying"] = [True, True]
            d.attrs["sample_varying"], d.attrs["time_varying"] = True, True
        for tier in ("t1_fields", "t2_fields"):
            f.create_group(tier).attrs["field_names"] = []


def stage(root: pathlib.Path) -> dict:
    """Write every split under `root` and return the manifest (file name to sha256)."""
    out = pathlib.Path(root) / NAME / "data" / "valid"
    out.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for split, n in SPLITS.items():
        path = out / f"{split}.hdf5"
        write_split(path, *trajectories(split, n))
        manifest[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (pathlib.Path(root) / NAME / "stage-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def check(root: pathlib.Path) -> bool:
    """True when every staged split holds the generated fields and scalars."""
    import h5py  # noqa: PLC0415

    ok = True
    for split, n in SPLITS.items():
        fields, scalars = trajectories(split, n)
        with h5py.File(pathlib.Path(root) / NAME / "data" / "valid" / f"{split}.hdf5", "r") as f:
            for j, name in enumerate(FIELDS):
                ok &= bool(np.array_equal(f["t0_fields"][name][()], fields[..., j]))
            ok &= bool(np.array_equal(np.stack([f["scalars"][s][()] for s in SCALARS], 1), scalars))
    return ok


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("root", type=pathlib.Path)
    args = ap.parse_args(argv)
    print(json.dumps(stage(args.root), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
