"""Starter `predict` application: steady-state frequency response of a driven, damped oscillator.

AutoSim imports this package when its directory is named in `AUTOSIM_APP_DIR` (or passed to
`autosim run --app`) and calls `problems(registry)` once. Replace this dataset with your own
non-autoregressive regression problem; keep `__init__.py` free of heavy imports and data files.
"""

import os

NAME = "driven-oscillator"
_HERE = os.path.dirname(os.path.abspath(__file__))

# The data root of the dataset: `DRIVEN_OSCILLATOR_DATA_ROOT`, else `data/` in this directory.
# `tools/stage_driven_oscillator.py <root>` writes `<root>/driven_oscillator/examples.npz`.
DATA_ROOT_ENV = "DRIVEN_OSCILLATOR_DATA_ROOT"


def problems(registry):
    """The datasets of this application, as `registry.ProblemSpec` entries."""
    yield registry.ProblemSpec(
        problem_id="driven_oscillator",
        well_dataset_name="driven_oscillator",
        protocol="predict",
        entry_function="predict",
        input_names=["driving_params"],
        output_names=["steady_response"],
        access_file="access/driven_oscillator.py",
        data_root=os.environ.get(DATA_ROOT_ENV) or os.path.join(_HERE, "data"),
        physics_tags=["synthetic", "oscillator", "resonance", "regression", "predict"],
        n_train=256,
        n_val=128,
        n_test=128,
        n_ood=0,
        metric_kind="driven_oscillator",
        display_name="Driven damped oscillator response (predict starter)",
    )
