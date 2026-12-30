"""Example application: The Well's `turbulent_radiative_layer_2D`, a dataset of the AutoSim paper.

AutoSim imports this package when its directory is named in `AUTOSIM_APP_DIR` (or passed to
`autosim run --app`) and calls `problems(registry)` once. The dataset is read with The Well's own
loader (`the_well`, installed by `autosim setup --extras well`) from the data root in
`TRL2D_DATA_ROOT`. The description, the rubric and the reference source are the ones the paper's
runs received.
"""

import os

NAME = "turbulent-radiative-layer-2d"

# The directory that holds `turbulent_radiative_layer_2D/data/valid/*.hdf5`: the `datasets/`
# directory that The Well's download tool creates under its `--base-path`. There is no default;
# unset, the dataset has no data location and every evaluation of it fails.
DATA_ROOT_ENV = "TRL2D_DATA_ROOT"


def problems(registry):
    """The dataset of this application, as a `registry.ProblemSpec`."""
    yield registry.ProblemSpec(
        problem_id="turbulent_radiative_layer_2D",
        well_dataset_name="turbulent_radiative_layer_2D",
        data_root=os.environ.get(DATA_ROOT_ENV) or None,
        physics_tags=["compressible", "euler", "radiative-cooling", "turbulence"],
        # The order the_well delivers: t0_fields [density, pressure], then t1_fields [velocity].
        field_names=["density", "pressure", "velocity_x", "velocity_y"],
        pressure_mode="absolute",  # Temperature is P / density, so a pressure shift changes cooling.
        scalar_names=["t_cool"],
        # 101 frames per trajectory, minus 6 input frames.
        max_horizon=95,
        display_name="Turbulent radiative layer",
    )
