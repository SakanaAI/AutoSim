"""Template application: one dataset (a damped travelling wave) registered from outside AutoSim.

AutoSim imports this package when its directory is named in `AUTOSIM_APP_DIR` (or passed to
`autosim run --app`) and calls `problems(registry)` once. Replace this dataset with the
application's datasets; keep the module free of data and of heavy imports (it is imported by every
process that loads the registry).
"""

import os

NAME = "damped-wave"
_HERE = os.path.dirname(os.path.abspath(__file__))

# The data root of the dataset: `DAMPED_WAVE_DATA_ROOT`, else `data/` in this directory.
# `tools/stage_damped_wave.py <root>` writes `<root>/damped_wave/data/valid/{train,val,test}.hdf5`.
DATA_ROOT_ENV = "DAMPED_WAVE_DATA_ROOT"


def problems(registry):
    """The datasets of this application, as `registry.ProblemSpec` entries."""
    yield registry.ProblemSpec(
        problem_id="damped_wave",
        # The loader of this directory reads the staged HDF5 files with h5py.
        access_file="access/damped_wave.py",
        # Hidden from candidate programs and agents, as every application data root.
        data_root=os.environ.get(DATA_ROOT_ENV) or os.path.join(_HERE, "data"),
        physics_tags=["synthetic", "advection", "damping", "template"],
        # The displacement u(t, y, x) = exp(-damping * t) * sin(2 pi x / L - speed * t + phase) * cos(pi y / Ly)
        field_names=["displacement"],
        scalar_names=["damping", "speed"],
        n_steps_input=4,
        rollout_horizon=8,
        max_horizon=8,
        # Windows of 12 frames that do not overlap: 2 per trajectory of 24 frames (access file).
        n_train=8,
        n_val=4,
        n_test=4,
        n_ood=0,
        exclude_static_zero_cells=False,
        # Problem metrics: the functions of `metrics/damped_wave.py`, listed in `metrics/damped_wave.json` (the form
        # `autosim problem new` writes).
        metric_kind="damped_wave",
        # The name run views show for this dataset.
        display_name="Damped travelling wave (starter)",
    )
