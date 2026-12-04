# Access file of the template dataset `damped_wave`. Trusted evaluator code: it reads the HDF5
# files that `tools/stage_damped_wave.py` writes, with h5py only, and cuts the windows of each split. The
# seed generator prepends DATASET_ID, DATA_ROOT, FIELD_NAMES, STATIC_FIELD_NAMES, N_STEPS_INPUT,
# HORIZON and OOD_HORIZON.
#
# Layout: <DATA_ROOT>/<DATASET_ID>/data/valid/{train,val,test}.hdf5, one file per split, each holding
# whole trajectories: `t0_fields/<field>` [trajectory, time, y, x], `scalars/<name>` [trajectory],
# `dimensions/time` [time]. Every trajectory gives the windows that start at 0, W, 2W, ... with
# W = N_STEPS_INPUT + HORIZON, so the windows of one trajectory do not overlap.
import os

import numpy as np


def _split_file(split):
    if not DATA_ROOT:  # noqa: F821
        raise RuntimeError(f"{DATASET_ID}: no data root; stage the data with tools/stage_damped_wave.py "  # noqa: F821
                           "and set DAMPED_WAVE_DATA_ROOT, or stage into <application>/data")
    path = os.path.join(DATA_ROOT, DATASET_ID, "data", "valid", f"{split}.hdf5")  # noqa: F821
    if not os.path.isfile(path):
        raise RuntimeError(f"{DATASET_ID}: {path} is missing; run tools/stage_damped_wave.py {DATA_ROOT}")  # noqa: F821
    return path


def load_samples():
    import h5py

    want = [s for s in os.environ.get("AUTOSIM_INTERNAL_EVAL_SPLITS", "train,val,test").split(",") if s]
    horizon = int(os.environ.get("AUTOSIM_INTERNAL_RP_HORIZON") or 0) or HORIZON  # noqa: F821
    stride = N_STEPS_INPUT + HORIZON  # noqa: F821
    out = {}
    for split in ("train", "val", "test"):
        if split not in want:
            continue
        with h5py.File(_split_file(split), "r") as f:
            missing = [name for name in FIELD_NAMES if name not in f["t0_fields"]]  # noqa: F821
            if missing:  # data staged by an earlier version of tools/stage_damped_wave.py
                raise RuntimeError(f"{DATASET_ID}: {f.filename} has no field {', '.join(missing)} (it holds "  # noqa: F821
                                   f"{', '.join(f['t0_fields'])}); stage the data again: "
                                   f"run tools/stage_damped_wave.py {DATA_ROOT}")  # noqa: F821
            fields = np.stack([f["t0_fields"][name][()] for name in FIELD_NAMES], axis=-1)  # noqa: F821
            names = [n.decode() if isinstance(n, bytes) else str(n) for n in f["scalars"].attrs["field_names"]]
            scalars = np.stack([f["scalars"][n][()] for n in names], axis=1).astype(np.float64)
            time = f["dimensions"]["time"][()]
        dt = float(time[1] - time[0])
        samples = []
        for i in range(fields.shape[0]):
            for s in range(0, fields.shape[1] - N_STEPS_INPUT - horizon + 1, stride):  # noqa: F821
                samples.append({
                    "data_in": np.asarray(fields[i, s:s + N_STEPS_INPUT], dtype=np.float32),  # noqa: F821
                    "data_out": np.asarray(fields[i, s + N_STEPS_INPUT:s + N_STEPS_INPUT + horizon],  # noqa: F821
                                           dtype=np.float32),
                    "scalars": scalars[i],
                    "dt": dt,
                    "meta": {"trajectory": i, "start": s},
                })
        if not samples:
            raise ValueError(f"{DATASET_ID}: split {split} has no window of horizon {horizon}")  # noqa: F821
        out[split] = samples
    return out
