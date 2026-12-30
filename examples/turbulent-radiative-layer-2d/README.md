# Example: Turbulent Radiative Layer 2D (The Well)

An AutoSim application directory ([applications guide](https://github.com/SakanaAI/AutoSim/blob/main/docs/applications.md)) for `turbulent_radiative_layer_2D`, a benchmark dataset from the AutoSim paper. It provides the paper's dataset description, rubric, and Athena++ setup reference (`kh.cpp`, initial conditions only; no solver is included).

## The dataset

From **The Well** (Ohana et al., NeurIPS 2024) simulating a 2D multiphase mixing layer between cold dense gas and hot dilute gas with radiative cooling using Athena++ (Fielding et al., ApJL 894, L24, 2020):

| Property | Value |
|---|---|
| Grid | `128 x 384`, periodic in `x`, open in `y` |
| Channels | `density`, `pressure`, `velocity_x`, `velocity_y` |
| Control scalar | Cooling time `t_cool` (9 values from `0.03` to `3.16`) |
| Split used by AutoSim | `valid` split only (9 simulations, 101 frames each, **0.72 GB**; CC-BY-4.0) |

A candidate receives 6 input frames and `t_cool` and predicts 16 future frames (plus longer OOD windows). Because the flow is chaotic and couples compressible hydrodynamics with radiative cooling, runs typically use their full iteration budget without triggering `--solved-rmse`.

## Setup and run

```sh
# 1. Copy the example and install The Well extra (~600 MB, includes PyTorch)
autosim example copy trl2d --example turbulent-radiative-layer-2d && cd trl2d
git init
autosim setup --extras well
eval "$(autosim setup --show)"

# 2. Download the 0.72 GB valid split (resumable via curl) and export TRL2D_DATA_ROOT
mkdir -p ../the_well
"$AUTOSIM_EVAL_PYTHON" -m the_well.utils.download --base-path ../the_well \
  --dataset turbulent_radiative_layer_2D --split valid
export TRL2D_DATA_ROOT="$(cd ../the_well && pwd)/datasets"

# 3. Verify setup and score the persistence baseline (no LLM call)
autosim doctor --app autosim
autosim evaluate --app autosim --datasets turbulent_radiative_layer_2D --program autosim/tools/persistence.py

# 4. Run a search (start with --iterations 2 to check runtime, or 10 for a fuller search)
autosim run --app autosim --datasets turbulent_radiative_layer_2D --iterations 2 --kb ../runs/trl2d-1/kb.sqlite
```

Keep `../the_well` outside your `trl2d` repository, and export `TRL2D_DATA_ROOT` for every command.

Application contract tests (needs pytest: `autosim setup --extras well,test`):

```sh
eval "$(autosim setup --show)"
"$AUTOSIM_EVAL_PYTHON" -m pytest autosim/tests -q
```

**Runtime and disk notes:** Expect several minutes to ~30 minutes per iteration with a frontier coding agent (the framework evaluation itself takes a few minutes per iteration for simple candidates and longer for sub-stepped solvers). Retained validation rollouts use ~40 MB per iteration.

## Inspecting results

Open the results viewer in your browser, read `../runs/trl2d-1/summary.md` ([run bundle docs](https://github.com/SakanaAI/AutoSim/blob/main/docs/run-bundle.md)), or inspect from the CLI:

```sh
autosim viz ui ../runs/trl2d-1
autosim simulation best --kb ../runs/trl2d-1/kb.sqlite --dataset turbulent_radiative_layer_2D
autosim viz rmse ../runs/trl2d-1 --simulation <id>
autosim viz frames ../runs/trl2d-1 --simulation <id> --steps 0,8,15 --field 0
```

`viz frames` writes images to `../runs/trl2d-1/viz/frames/<id>/`.

### Interpreting frame overlap

The default draw shuffles windows from one pool. Different starts can share frames.
For each held-out horizon, see `summary.md` and `metrics.json` under
`perDataset.<dataset>.testFrameOverlap`. The warning counts target occurrences
also present in another split's inputs or targets, matching file, trajectory and
time index. A target appearing in two test windows counts twice, but only once
in `uniqueTestTargets`. Training targets stop at the requested fit depth. A
test-only pass compares against the training draw even when the program has no
`fit()`. The counts describe the draw at that horizon. They do not measure
what the program learned or predict a change in RMSE.

To hold out whole recordings, set `group_aware_split=True` in the problem
definition in `autosim/__init__.py` and start a fresh run. Each simulation here
has a different cooling time, so this also tests unseen physical conditions.
Compare scores only within the same sampling policy.

## Layout

| Path | Role |
|---|---|
| `autosim/__init__.py` | `NAME` and `problems(registry)` reading `TRL2D_DATA_ROOT` |
| `autosim/descriptions/turbulent_radiative_layer_2D.md` | Agent-facing problem description |
| `autosim/rubrics/turbulent_radiative_layer_2D.json` | Rubric shown to every modification call |
| `autosim/references/manifest.json`, `athena_kh_cpp.txt` | Reference Athena++ initial-condition setup (`src/pgen/kh.cpp`) |
| `autosim/references/LICENSE.athena` | BSD 3-Clause licence for the Athena++ excerpt |
| `autosim/tools/persistence.py` | Persistence baseline for `autosim evaluate` (never shown to the agent) |
| `autosim/tests/` | Contract tests (data-reading tests skip if `TRL2D_DATA_ROOT` is unset) |

## Licences

- **Data:** CC-BY-4.0, Polymathic AI (The Well; not bundled in this directory).
- **`athena_kh_cpp.txt`:** `src/pgen/kh.cpp` from Athena++ (`github.com/PrincetonUniversity/athena`), BSD 3-Clause (`autosim/references/LICENSE.athena`).
- **`the_well` loader:** BSD 3-Clause, Polymathic AI (installed via `autosim setup --extras well`).
