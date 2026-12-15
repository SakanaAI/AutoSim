# Access file of `driven_oscillator`. Trusted evaluator code: it reads the `.npz` archive written
# by `tools/stage_driven_oscillator.py` (or generated from the `DRIVEN_OSCILLATOR_DATA_ROOT` dir).
# The seed generator prepends DATASET_ID, DATA_ROOT, INPUT_NAMES, and OUTPUT_NAMES.
import os

import numpy as np


def _archive_path():
    if not DATA_ROOT:  # noqa: F821
        raise RuntimeError(
            f"{DATASET_ID}: no data root; stage data with tools/stage_driven_oscillator.py "  # noqa: F821
            "and set DRIVEN_OSCILLATOR_DATA_ROOT, or stage into <application>/data"
        )
    path = os.path.join(DATA_ROOT, DATASET_ID, "examples.npz")  # noqa: F821
    if not os.path.isfile(path):
        raise RuntimeError(
            f"{DATASET_ID}: {path} is missing; run tools/stage_driven_oscillator.py {DATA_ROOT}"  # noqa: F821
        )
    return path


def load_samples():
    want = [s for s in os.environ.get("AUTOSIM_INTERNAL_EVAL_SPLITS", "train,val,test").split(",") if s]
    out = {}
    with np.load(_archive_path()) as data:
        split_labels = data["split"].astype(str)
        driving = data["driving_params"]
        response = data["steady_response"]
        for split in ("train", "val", "test"):
            if split not in want:
                continue
            mask = split_labels == split
            idx = np.flatnonzero(mask)
            if idx.size == 0:
                raise ValueError(f"{DATASET_ID}: split {split} is empty")  # noqa: F821
            out[split] = [
                {
                    "inputs": {"driving_params": np.asarray(driving[i], dtype=np.float64)},
                    "targets": {"steady_response": np.asarray(response[i], dtype=np.float64)},
                }
                for i in idx
            ]
    return out
