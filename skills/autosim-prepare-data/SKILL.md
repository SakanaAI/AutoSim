---
name: autosim-prepare-data
description: Prepare scientific trajectory (rollout) or paired input-output (predict) data and scaffold an AutoSim application directory (.npz or .csv layout, draft.json, leakage-free splits, goals, custom metrics). Use when bringing a user's own dataset to AutoSim, writing draft.json, running autosim problem new, or editing application descriptions, goals, rubrics, or metrics.
---

# Prepare Data for AutoSim

Turn a scientist's raw data (time trajectories under `rollout`, or paired input-output examples under `predict`) into a validated AutoSim application directory. Ask the user for domain facts before guessing.

## Rules for every step

- **Ask, then act.** When the data, the fields, the split, the metrics or the scientific question are unclear, ask the user. Do not fill gaps with guesses.
- **No launch without approval.** This skill prepares data; it never starts `autosim run`, `autosim init` or `autosim iter`, a 1-iteration smoke run included. Launching belongs to the `autosim-search` skill, which shows the user a launch summary and waits for an explicit yes.
- **Say before writing.** Before `autosim problem new` (without `--check`), `autosim skills install` or `git init`, tell the user which files and folders will be written and where, and wait for a yes. For `autosim skills install`, show the directories that `autosim skills install --dry-run` prints (the home directory of every detected agent, or with `--project` the top level of the enclosing Git repository).
- **Errors stop the work.** When an `autosim` command exits with a non-zero status, or prints a line that says it refused, failed or halted, show the user the error text verbatim and the fix it names, then stop. Do not retry, work around the error, or edit the installed AutoSim package, the application or the data to get past it, unless the user approves that step.
- **Plain words.** Explain AutoSim terms when you use them. The glossary is `docs/glossary.md` of the AutoSim package (the `docs/` folder beside the `skills/` folder that `autosim skills list` prints).

## 0. Check that the task fits AutoSim and pick the protocol

AutoSim searches for an executable scientific model (`rollout` for dynamical trajectories, or `predict` for non-autoregressive input-output regression). Before any data work, check which protocol applies and tell the user the result:

1. **Sequential trajectories (`rollout`, default protocol):**
   - Each sample is ordered in time (or another ordered axis) with a constant step `dt` inside a trajectory and length >= `input + horizon` frames.
   - Numeric arrays have the trajectory axis first (`[n_traj, time]` for 0D series or `[n_traj, time, *space]` for 1D/2D/3D grids), with optional `[n_traj]` scalars and `[n_traj, *space]` static fields.
   - One candidate file defines `rollout(initial_window, scalars, dt, n_steps, static_fields=None)` and optional `fit(train)`.
2. **Paired input-output examples (`predict` protocol, `"protocol": "predict"`):**
   - Each sample maps one or more fixed-shape numeric input arrays (scalars, vectors, profiles, or 1D/2D/3D spatial fields) directly to one or more fixed-shape numeric target arrays without stepping forward in time. Fits constitutive laws, transfer functions, steady-state PDE solvers, and static regression from `.npz` archives or `.csv` tables.
   - One candidate file defines optional `fit(train)` and `predict(x)` (one input, one output) or `predict(inputs)` (dict keyed by input name when multiple inputs or outputs are declared, customisable via `"entry"`).

Tasks that do not fit include discrete classification without continuous numerical targets, non-numeric or text outputs, ragged unaligned records that cannot share a fixed per-example shape, and questions answered solely by a descriptive statistic.

When the task does not fit, say which condition fails and why, then ask the user what to do: reshape the task so it fits (for example cut a long record into equal blocks, aggregate irregular events onto a regular grid, or turn tabular features and continuous measurements into a `predict` dataset), or continue with ordinary analysis without AutoSim. Never solve the task yourself without AutoSim and present the result as an AutoSim result, and never switch to ordinary analysis without the user's answer.

## 1. Gather domain information from the user

Ask for:
- Raw data location and file format (`.npz`, directory of `.npz` files, or `.csv` table for `predict`).
- Protocol (`rollout` for time evolution, or `predict` for static input-output regression) and physical meaning and units of each field (`fields`/`scalars` for `rollout`, or `inputs`/`targets` for `predict`).
- For `rollout`: time step `dt` (constant positive number, or per-trajectory array) and spatial layout (`0D` or regular grid with spacing and boundary conditions). For `predict`: coordinate/grid layout of inputs and outputs and any boundary conditions or auxiliary error arrays (`aux`).
- Natural split boundary that prevents leakage (`train` data is staged read-only for the search agent at `./train_data/` and passed to `fit(train)`, while `val` and optional `test` remain held out): whole trajectories or examples, groups/experiments/geometries, time blocks with a gap, or explicit split column; whether a held-out `test` split is wanted or validation-only.
- Representative and bounded training size: because AutoSim stages the `train` split into `./train_data/` for inspection and local testing under both `rollout` and `predict`, keep `train` representative and compact (for example with `windows.limit.train` on large trajectory datasets) so staging and local checks stay fast without drawing on `val` or `test`.
- Scientific question (`goal`) and how a scientist would judge a good prediction, so you can propose domain metrics beyond RMSE (see section 3).

When the user needs sources (physical parameter ranges, canonical models or conservation laws for the description, or a public dataset to try AutoSim on), offer the `autosim-find-literature` skill. It searches and reports with checked citations, edits no file, starts no run, and asks before any download.

### Check scientific fit with the user before packing

Before packing raw arrays into `.npz`, ask four questions to make sure the representation, split, metrics, and gates fit the scientific problem:

1. **State representation and nuisance signals:** Ask whether the raw arrays hold the physical state variables directly, or whether a nuisance mode dominates pointwise error (such as bulk drift, imaging speckle, sensor noise, or uncertain pixel positions). When raw arrays are dominated by nuisance variation, discuss packing a reduced physical state (such as object tracks, modal amplitudes, envelopes, or regional indices).
2. **Baselines and unacceptable shortcuts:** Ask what simple baselines exist beyond persistence (for example linear regression, mean reversion, spatial smoothing or diffusion, or a Gaussian process) and what shortcuts would look accurate on RMSE while missing the physics. Record those shortcuts for `cheatSignatures` in `rubrics/<id>.json` and propose custom metrics that separate real dynamics from them.
3. **Generalization split:** Ask whether validation or test should hold out a distinct forcing regime, parameter range, or experiment so the search is tested on generalization across conditions. Use `"rule": "group"` (with a group array in `.npz`) or `"rule": "column"` (with explicit `train`, `val`, `test`, or `ood` labels) to enforce that boundary.
4. **Noisy observations and the dynamics gate:** Under `rollout`, on noisy experimental or observational trajectories a skillful prediction often has lower temporal variance than the raw measurements. By default, the dynamics gate penalizes candidates whose predicted temporal variation is much smaller than the data's; on noisy trajectories ask whether to set `"penalties": {"dynamics": false, "variance": true}` in `draft.json` (or in `metrics/<id>.json` later). Under `predict`, the dynamics gate is off automatically.

### Confirm the field names before packing and drafting

The viewer, the plots and the search agent's prompts show the field names exactly as the draft writes them. A field named `y` tells the reader nothing. Before you pack the `.npz` (section 2) or write `draft.json` (section 3):

1. List the field (channel) names you extracted from the raw data, each with the array, variable or column it comes from.
2. When a name is generic (one character such as `u`, `y` or `T`, a number, or a placeholder such as `field_0`, `channel_1`, `var2` or `x1`), propose a name for the quantity it holds (for example `sea_surface_temperature`). Infer it from the problem description or the file metadata: netCDF variable attributes (`long_name`, `standard_name`, `units`), HDF5 dataset names and attributes, CSV column headers, `.npz` key names.
3. Show the user one line per field: the current name, the proposed name, the unit, and the source of the proposal. Ask the user to confirm or edit each name. When neither the metadata nor the description says what a field holds, ask; do not invent a quantity.
4. Use the confirmed names as the keys of `fields` in the draft and, when each field is its own array, as the `.npz` array names.

`autosim problem new` prints a `warning: generic field names ...` line and a `fix:` line when a field name is still generic. The warning does not stop the command: show it to the user and ask whether to rename the fields before you go on.

## 2. Pack data (`.npz` or `.csv`)

**For `rollout` (trajectories):** store arrays with the trajectory axis first:
- Dynamic fields: one array `[n_traj, time, *space]` per field, or one stacked array `[n_traj, time, *space, n_fields]` named by `fieldsArray`.
- 0D time series: one array `[n_traj, time]` per field, with no spatial axes. The candidate then receives `initial_window` as `[T, F]` and returns `[n_steps, F]`, and the search agent's prompt states these shapes. Do not add singleton spatial axes such as `[n_traj, time, 1, 1]`.
- Optional constant scalars: `[n_traj]` per scalar.
- Optional static fields: `[n_traj, *space]` per static field.
- Single long recording: set `n_traj = 1` and use `"rule": "block"` with a non-zero `gap` (at least `input + horizon` frames).

**For `predict` (input-output examples):**
- Either a `.npz` archive (or directory of `.npz` files) with the example axis first: one `[n_examples, *input_shape]` array per key in `inputs`, one `[n_examples, *target_shape]` array per key in `targets`, and optional `[n_examples, ...]` arrays for `aux` or split `key`s (`group` / `column`).
- Or a `.csv` table with one row per example and scalar column names matching `inputs`, `targets`, optional `aux`, and optional split `key`.

## 3. Write `draft.json` (`schema: "autosim-problem/1"`)

For a **`rollout`** problem:

```json
{
  "schema": "autosim-problem/1",
  "id": "my_problem",
  "description": "What one trajectory is, how it was measured, and what drives it.",
  "fields": { "velocity": { "unit": "m/s", "description": "flow velocity along the channel" } },
  "scalars": { "forcing": { "unit": "N", "description": "constant forcing" } },
  "dt": 0.1,
  "windows": { "input": 4, "horizon": 8 },
  "split": { "rule": "trajectory", "seed": 0, "fractions": { "val": 0.25, "test": 0.25 } }
}
```

For a **`predict`** problem (`fields`, `scalars`, `dt`, and `windows` are rollout-only and cannot appear alongside `"protocol": "predict"`):

```json
{
  "schema": "autosim-problem/1",
  "id": "my_regression",
  "protocol": "predict",
  "entry": "predict",
  "description": "What one example represents, the input and target variables, units, and generalization split.",
  "inputs": { "flow_params": { "unit": "Hz, deg, m, m/s, m", "description": "wind-tunnel operating variables" } },
  "targets": { "sound_pressure_db": { "unit": "dB", "description": "scaled self-noise sound pressure level" } },
  "split": { "rule": "group", "key": "config_id", "seed": 0, "fractions": { "val": 0.2, "test": 0.2 } }
}
```

Split rules (`split`), one object per rule (`random` applies to `predict`; `trajectory` applies to `rollout`):

```json
[
  { "rule": "trajectory", "seed": 0, "fractions": { "val": 0.25, "test": 0.25 } },
  { "rule": "random", "seed": 0, "fractions": { "val": 0.2, "test": 0.2 } },
  { "rule": "group", "key": "experiment_id", "seed": 0, "fractions": { "val": 0.25, "test": 0.25 } },
  { "rule": "block", "gap": 12, "fractions": { "val": 0.2, "test": 0.2 } },
  { "rule": "column", "key": "split_label" }
]
```

- `trajectory` / `random`: whole trajectories (`rollout`) or whole examples (`predict`) go to train, validation or test.
- `group`: whole groups go to one split; `key` names an array `[n_traj]` of group labels in the `.npz`.
- `block`: each trajectory's time axis is cut into train, validation and test blocks, with `gap` frames dropped at each boundary.
- `column`: `key` names an array `[n_traj]` of split labels (`train`, `val`, `test`, `ood`); trajectories with any other label are not used.
- Cross-split identical windows are blocked by default (`"allowDuplicates": true` overrides only if explicitly intended).
- Validation-only dataset: set `"fractions": { "val": 0.25, "test": 0 }` (or give no trajectory the label `test` in a `column` split).
- How AutoSim uses the three splits: `train` is agent-facing (mounted read-only as `./train_data/` with `train_samples.npz`, `metadata.json`, `load_train.py`, and `eval_train.py` during selection, modification, and write-up calls for both `rollout` and `predict`, and passed to `fit(train)` inside the evaluator); `val` is held out (hidden under Linux `bubblewrap`, scored every iteration beside `train` to measure generalization and rank versions); `test` stays held out throughout search and scores only the reported version at run end. When `n_scored_fields` restricts scoring to leading channels, both the evaluator and rollout `./train_data/eval_train.py` validate full-channel shapes while computing metrics on the scored channels only.

Recommended scientific goal (`goal`), shown unchanged to the search agent in every call:

```json
{ "question": "Which mechanism limits the growth?", "hypothesis": "Grazing balances growth at high density.", "criteria": ["valPhaseError below 0.1"] }
```

- Recommend setting `goal` by default. With a goal, `descriptions/<id>.md` stays fixed as written; without a goal, the selection call may rewrite the dataset description after iteration 1, which can drop units, boundary conditions, or literature parameter ranges.
- Prompts display at most 600 characters of `question`, 1000 characters of `hypothesis`, and the first 12 entries of `criteria` at up to 800 characters each (`goals/<id>.json` stores the full text).
- To steer the search toward a custom metric, name that metric (key and title) in `criteria`; the agent reads the goal and the metric values in all three calls and never sees `objective(values)`.

Optional custom metrics (`metrics`), computed by functions in a Python file beside the draft:

```json
{ "file": "metrics.py", "functions": [{ "name": "valMyMetric", "function": "my_metric", "direction": "lower", "unit": "1", "description": "what the metric measures" }] }
```

- Each function has the signature `fn(pred, truth, sample, profile) -> float | None`. Metric names start with `val` and an upper-case letter.
- An optional `objective(values) -> (score, note)` in the same file changes only which version is reported (not what the agent optimizes); `values` holds only the problem's own metrics (not `valRmse`), so combine accuracy with constraint metrics (for example by adding a custom RMSE function) to prevent trivial programs from winning.
- `autosim run` and `autosim init` check these files once before the first iteration: the module imports, the functions accept their arguments, and each metric and `objective(values)` runs on 4 training cases. An error stops the start with the file, the function and the fix (`docs/applications.md` of the AutoSim package, section "Check before each run"): show it to the user (rules above) and propose the change to the metric file.
- An optional `defaultMetric` at the top of `metrics/<id>.json` (or in `draft.json`) names the metric viewers show first. No prompt reads it, and it does not change the reported version.

### Propose metrics with the user

AutoSim scores every version by validation RMSE beside the protocol baseline (`persistence` under `rollout`, or `train_mean` under `predict`, plus `valNormalizedRmse` for multi-output `predict` problems). It does not ask for other metrics. Ask the user how they judge a prediction and propose metrics with a direction (`lower` or `higher`) and, where the user has one, a threshold for "good enough". Write them down in the launch summary of the `autosim-search` skill.

- **Oscillating or cyclic dynamics** (seasons, predator-prey cycles, waves, tides): RMSE alone rewards a flat prediction near the mean: a forecast with the right period and amplitude but a phase error above 60 degrees scores worse than a flat line at the mean, so the search can settle on flat programs. Propose metrics that measure the oscillation as well, for example amplitude ratio, dominant period or spectral peak error, phase error, or correlation over the horizon, and name them in the goal criteria.
- **Conserved quantities, positivity or bounds:** a metric for the drift of the conserved quantity or the fraction of negative values.
- **Spatial fields or uncertain observations (`predict`):** relative $L_2$ error (`valRelL2`), reduced $\chi^2$ using auxiliary uncertainties (`aux`), or MAE alongside RMSE.
- **Events:** timing or size error of peaks, fronts or extinctions.

### Optional initial rubric (`rubrics/<id>.json`)

`autosim problem new` scaffolds the application directory without a rubric file. Right after scaffolding, you can add `<app>/rubrics/<id>.json` so every generation call sees required physical components and known shortcuts unchanged:

```json
{
  "components": ["conserve total mass across the domain"],
  "cheatSignatures": ["spatial smoothing toward the mean", "pure linear relaxation"],
  "notes": "Focus on transport and boundary forcing."
}
```

- `components`: physical mechanisms or interface rules every candidate should include.
- `cheatSignatures`: baselines or shortcuts from section 1 that the agent must avoid.
- `notes`: brief guidance on what counts as real progress.

Ask the user to confirm any rubric before writing it, and keep `components` limited to domain facts the user accepts as certain.

### Custom plots and animations (views)

When the user asks for a plot, an animation or a data series of the results (a phase portrait, a transect, a spectrum), write it as view code at setup, beside the metrics code: `autosim/views/<dataset id>.py`.

- Each top-level function `view_<name>(data, out)` is one view. It reads `data.cases` (per case `truth` and `pred` as float64 `[steps, *spatial, field]`, `input`, `scalars`, `dt`), `data.fields`, `data.label` and `data.metrics`, writes its files (PNG, GIF, MP4, SVG, JSON, CSV) into the directory `out`, and may return a caption; the first docstring line is the title.
- Write one function per plot and import matplotlib inside the function with the Agg backend. Compute metrics in `metrics/`, never in a view.
- Describe each view to the user (what it draws, its axes, its files) and confirm it before the run. Do not start a run to test a view: views are checked when the next run the user approved starts.
- `autosim run` dry-runs every view on training cases before the first iteration and refuses to start when one fails. Show the user the cause it prints (error rule above) and propose the fix to the view file.
- After a run, `autosim viz views <run dir>` regenerates the outputs with an edited view file. Outputs: `<run dir>/views/<version id>/<view name>/` and `views/manifest.json`. Reference: `docs/views.md` of the AutoSim package.

## 4. Scaffold, verify, and isolate raw data

After the user agreed on the files and folders to write:

```sh
mkdir -p my-project && git -C my-project init
autosim problem new --data data.npz --draft draft.json --out my-project/autosim --check
autosim problem new --data data.npz --draft draft.json --out my-project/autosim
git -C my-project add autosim && git -C my-project commit -m "application: my_problem"
autosim doctor --app my-project/autosim
```

- `--check` writes nothing: show the user the window or example counts per split, the shapes, the leakage warnings, any generic field name warning and the baseline RMSE (`persistence` or `train_mean`) it prints.
- A `refused:` line or a `FAILED` check is an error: show it verbatim with the fix it names and stop (rules above).
- Pass `--data-root` to `problem new` to reference `data.npz` in place instead of copying it into `autosim/data/`.
- Keep raw data inside the application repository or the declared data root: on Linux with `bubblewrap` AutoSim hides those folders from the coding agent, and a copy elsewhere stays readable (see `docs/sandbox.md` of the AutoSim package).
- Never place ground-truth solvers or held-out validation/test targets in `descriptions/` or `references/`.
- Stop and confirm the window or example counts, the baseline RMSE, and the metric checks (`ok`) with the user. Then hand over to the `autosim-search` skill, which prepares the launch summary.

## 5. Refine an existing application

After a sanity run, edit the live files directly:
- `descriptions/<id>.md` (domain context shown to the agent)
- `goals/<id>.json` and `rubrics/<id>.json`
- `views/<id>.py` (plots and animations of each version; see section 3)
- `metrics/<id>.py` and `metrics/<id>.json` (verify with `autosim doctor --app my-project/autosim` and `autosim evaluate --app my-project/autosim --datasets <id> --program <candidate.py>`)
- `references/` (context snippets, never seed code or hidden ground truth)

A run continued with `--previous-kb` picks up these edits and evaluates the earlier versions again when the metrics or the goal changed (skill `autosim-search`, section 4).

Do not edit `problem.json`; it is a write-only provenance record. If the underlying `.npz` or split manifest changes, delete `my-project/autosim` (or use a new output path) and re-run `autosim problem new`; such a change also needs a new run without `--previous-kb`.
