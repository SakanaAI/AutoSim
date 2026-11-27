"""Template application: one toy dataset registered from outside AutoSim.

AutoSim imports this package when its directory is named in `AUTOSIM_APP_DIR` (or passed to
`autosim run --app`) and calls `problems(registry)` once. Replace the toy dataset with the
application's datasets; keep the module free of data and of heavy imports (it is imported by every
process that loads the registry).
"""

import os

NAME = "application-template"
_HERE = os.path.dirname(os.path.abspath(__file__))

# The data root of the toy dataset: `APP_TEMPLATE_DATA_ROOT`, else `data/` in this directory.
# `tools/stage_toy.py <root>` writes `<root>/app_template_toy/data/valid/{train,val,test}.hdf5`.
DATA_ROOT_ENV = "APP_TEMPLATE_DATA_ROOT"


def problems(registry):
    """The datasets of this application, as `registry.ProblemSpec` entries."""
    yield registry.ProblemSpec(
        problem_id="app_template_toy",
        # The loader of this directory reads the staged HDF5 files with h5py.
        access_file="access/app_template_toy.py",
        # Hidden from candidate programs and agents, as every application data root.
        data_root=os.environ.get(DATA_ROOT_ENV) or os.path.join(_HERE, "data"),
        physics_tags=["synthetic", "advection", "damping", "template"],
        # u(t, y, x) = exp(-damping * t) * sin(2 pi x / L - speed * t + phase) * cos(pi y / Ly)
        field_names=["u"],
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
        # Problem metrics: the functions of `metrics/toy.py`, listed in `metrics/toy.json` (the form
        # `autosim problem new` writes).
        metric_kind="toy",
        # The name run views show for this dataset.
        display_name="Template: damped travelling wave",
    )
