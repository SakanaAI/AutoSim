"""Stage the damped-wave dataset into a data root, as HDF5 files written with h5py.

    python stage_damped_wave.py <data root>        writes <data root>/damped_wave/data/valid/*.hdf5

An application's staging tool turns its prepared product into the dataset layout and records the
checksums of what it wrote; this one generates the data. Each split file holds whole trajectories:
train 4, val 2, test 2, 24 frames each on a 4 x 16 grid.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys

import numpy as np

NAME = "damped_wave"
FIELD = "displacement"  # the one field, as `field_names` of the ProblemSpec in __init__.py names it
NY, NX, N_T, DT = 4, 16, 24, 0.1
SPLITS = {"train": 4, "val": 2, "test": 2}


def trajectories(split: str, n: int) -> tuple[np.ndarray, np.ndarray]:
    """(fields [n, time, ny, nx, 1] float32, scalars [n, 2] float64) of one split, deterministic."""
    rng = np.random.default_rng({"train": 1, "val": 2, "test": 3}[split])
    damping = rng.uniform(0.1, 0.6, n)
    speed = rng.uniform(1.0, 4.0, n)
    phase = rng.uniform(0.0, 2.0 * np.pi, n)
    t = np.arange(N_T)[:, None, None] * DT
    y = np.arange(NY)[None, :, None]
    x = np.arange(NX)[None, None, :] / NX
    displacement = np.stack([np.exp(-damping[i] * t) * np.sin(2.0 * np.pi * x - speed[i] * t + phase[i])
                             * np.cos(np.pi * y / NY) for i in range(n)])
    return displacement[..., None].astype(np.float32), np.stack([damping, speed], axis=1)


def write_split(path: pathlib.Path, fields: np.ndarray, scalars: np.ndarray) -> None:
    import h5py  # noqa: PLC0415 - staging only

    n = fields.shape[0]
    with h5py.File(path, "w") as f:
        f.attrs["dataset_name"] = NAME
        f.attrs["grid_type"] = "cartesian"
        f.attrs["n_spatial_dims"] = 2
        f.attrs["n_trajectories"] = n
        f.attrs["simulation_parameters"] = ["damping", "speed"]
        dims = f.create_group("dimensions")
        dims.attrs["spatial_dims"] = ["y", "x"]
        tt = dims.create_dataset("time", data=(np.arange(N_T) * DT).astype(np.float32))
        tt.attrs["sample_varying"], tt.attrs["time_varying"] = False, True
        for name, size in (("y", NY), ("x", NX)):
            c = dims.create_dataset(name, data=np.arange(size, dtype=np.float32))
            c.attrs["sample_varying"], c.attrs["time_varying"] = False, False
        bcs = f.create_group("boundary_conditions")
        for name, size in (("y", NY), ("x", NX)):
            g = bcs.create_group(f"{name}_periodic")
            g.attrs["associated_dims"] = [name]
            g.attrs["associated_fields"] = []
            g.attrs["bc_type"] = "PERIODIC"
            g.attrs["sample_varying"], g.attrs["time_varying"] = False, False
            mask = np.zeros(size, dtype=bool)
            mask[0] = mask[-1] = True
            g.create_dataset("mask", data=mask)
        sg = f.create_group("scalars")
        sg.attrs["field_names"] = ["damping", "speed"]
        for j, name in enumerate(("damping", "speed")):
            d = sg.create_dataset(name, data=scalars[:, j])
            d.attrs["sample_varying"], d.attrs["time_varying"] = True, False
        t0 = f.create_group("t0_fields")
        t0.attrs["field_names"] = [FIELD]
        d = t0.create_dataset(FIELD, data=fields[..., 0])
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
            ok &= bool(np.array_equal(f["t0_fields"][FIELD][()], fields[..., 0]))
            ok &= bool(np.array_equal(np.stack([f["scalars"]["damping"][()], f["scalars"]["speed"][()]], 1), scalars))
    return ok


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("root", type=pathlib.Path)
    args = ap.parse_args(argv)
    print(json.dumps(stage(args.root), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
