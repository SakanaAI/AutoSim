# Applications: your own data, metrics, and goals

An **application directory** (`<your-repo>/autosim/`) holds everything specific to your scientific problem: data loaders, dataset descriptions, optional rubrics, custom metrics, scientific goals, and `agent.yaml`. AutoSim loads it at run time with `--app`, leaving the installed package unmodified.

Pick the starting point that matches your data:

1. **Trajectories in an `.npz` file:** Use `autosim problem new` ([Your own problem in five steps](#your-own-problem-in-five-steps)).
2. **Custom HDF5, NetCDF, or The Well loader:** Write `autosim/__init__.py` ([Application layout and loading](#application-layout-and-loading)), starting from `examples/application-template/` or `examples/turbulent-radiative-layer-2d/`.
3. **Custom metrics, scientific goals, or renderers:** Jump to [Custom metrics and penalties](#custom-metrics-and-penalties) or [Scientific goals](#scientific-goals).

## Your own problem in five steps

`autosim problem new` turns an `.npz` trajectory dataset and a short JSON draft into a complete application directory, including split manifests, access code, and baseline checks.

### 1. Save your trajectories in `.npz`

Store arrays with the **trajectory axis first** in one `.npz` file (or a directory of `.npz` files with identical keys, concatenated in filename order):

- **Dynamic fields:** one `[n_traj, time, *space]` array per field, or a single `[n_traj, time, *space, n_fields]` array named by `fieldsArray`.
- **Optional scalars:** `[n_traj]` per constant trajectory parameter.
- **Optional static fields:** `[n_traj, *space]` per time-independent spatial field.
- **Optional split or metric arrays:** `[n_traj]` group/split labels or `aux` arrays for custom metrics.
- For a single long recording, set `n_traj = 1` and use `"rule": "block"`.

### 2. Write `draft.json`

Schema `autosim-problem/1` (unknown keys are refused):

```json
{
  "schema": "autosim-problem/1",
  "id": "my_column",
  "description": "What one trajectory is, how it was measured, and any grid or boundary details.",
  "fields": { "T": { "unit": "K", "description": "temperature" }, "S": { "unit": "psu" } },
  "scalars": { "wind": { "unit": "m/s" } },
  "dt": 600,
  "windows": { "input": 1, "horizon": 48, "perTrajectory": "first" },
  "split": { "rule": "trajectory", "seed": 0, "fractions": { "val": 0.2, "test": 0.2 } },
  "goal": { "question": "...", "hypothesis": "...", "criteria": ["..."] }
}
```

| Key | Required | Meaning |
|---|---|---|
| `schema` | yes | Must be `"autosim-problem/1"` |
| `id` | yes | Unique dataset identifier (`[A-Za-z_][A-Za-z0-9_]*`) |
| `fields` | yes | Map of field names (in channel order) to `{unit, description}` (both optional) |
| `dt` | yes | Positive number, or `{"array": "<name>"}` for a per-trajectory `[n_traj]` array |
| `windows` | yes | `input` and `horizon` frame counts; optional `perTrajectory` (`"all"` default, or `"first"`), `stride` (default `horizon`), `oodHorizon`, `limit` (`{train, val, test, ood}` caps, >= 2) |
| `description` | no | Problem description shown to the agent (include grid spacing, domain size, and boundary conditions here) |
| `name`, `displayName` | no | Short name and viewer display name (default: `id`) |
| `fieldsArray` | no | Name of a single `[n_traj, time, *space, n_fields]` array holding all `fields` |
| `scalars`, `staticFields` | no | Maps of names to optional `{unit, description}`; `staticFields` are passed to `rollout(..., static_fields)` |
| `split` | no | Default `{"rule": "trajectory", "seed": 0, "fractions": {"val": 0.2, "test": 0.2}}`. Rules: `trajectory` (whole trajectories), `group` (whole groups by `key` array), `block` (contiguous time blocks per trajectory, optional `gap` frames dropped from test at each boundary), `column` (`key` array of `train`/`val`/`test`/`ood` labels, optional `labels` map). `random` is refused to prevent leakage |
| `penalties` | no | `{"dynamics": true, "variance": true}` (both default true) |
| `metrics` | no | `{"file": "my_metrics.py", "functions": [...], "helpers": [...]}` (files beside `draft.json`); each function entry has `name` (`val...`), `function`, and optional `direction` (`lower`/`higher`), `unit`, `description`, `title`, `aggregate` (`mean`/`median`/`min`/`max`) |
| `aux` | no | Map of `[n_traj]` array names to `{"description": "..."}`; passed to custom metrics only, never to candidates |
| `goal` | no | `{"question", "hypothesis", "criteria"}`; written to `goals/<id>.json` |
| `allowDuplicates` | no | Set `true` to allow identical windows in train and test |

### 3. Validate the plan (`--check`)

```sh
autosim problem new --data data.npz --draft draft.json --out my-app --check
```

Checks the draft against the arrays, prints split window counts, checks for duplicate windows or frame overlap across splits, and lists the files that would be created. Writes nothing.

### 4. Generate the application directory

```sh
autosim problem new --data data.npz --draft draft.json --out my-app
```

This writes `__init__.py`, `access/<id>.py`, `descriptions/<id>.md`, `metrics/<id>.json`, `metrics/<id>.py`, `lib/` (helpers), `problem.json`, `goals/<id>.json` (if set), `.gitignore`, and `data/<id>/` (`trajectories.npz` + `split_manifest.json` with SHA-256 hashes). Pass `--data-root` to reference your `.npz` file in place instead of copying it. The command then verifies the persistence baseline and any custom metrics on training windows.

To add a second dataset later, scaffold it into a separate directory and pass `--app` twice, or combine the entries in `__init__.py`.

### 5. Run AutoSim

```sh
autosim run --app my-app --datasets my_column --iterations 2 --kb runs/first/kb.sqlite
```

`autosim problem new` refuses unknown keys, missing/ragged/non-finite arrays, mismatched trajectory counts, splits with fewer than 2 windows, train/test duplicates (unless `allowDuplicates`), overlapping frames across splits, invalid metric names, or an existing `--out` directory.

---

## Application layout and loading

Pass one or more application directories with repeatable `--app <dir>`, or export `AUTOSIM_APP_DIR=<dir1>:<dir2>`. (If both are set, they must match.) With neither set, only the built-in hermetic `rotation` test dataset is registered.

```text
autosim/
  __init__.py              NAME and problems(registry)
  descriptions/<id>.md     agent-facing dataset description
  rubrics/<id>.json        optional rubric (required components and shortcuts to avoid)
  goals/<id>.json          optional scientific goal (or goals/<id>/goal.json + metrics/)
  metrics/<kind>.py        optional domain metric hook (runs in trusted evaluator)
  metrics/<kind>.json      optional display and problem-metric definitions
  render/<kind>.py         optional custom residual card renderer
  references/<id>.py|.jl   optional reference code shown to the agent (or references/manifest.json)
  access/<id>.py           optional custom split loader (referenced by ProblemSpec.access_file)
  agent.yaml               optional coding agent configuration (docs/coding-agents.md)
  tools/                   staging scripts or reference checks (never given to the agent)
  tests/                   application contract tests
```

Keep raw data outside Git (either in a separate `data_root` or ignored via `autosim/.gitignore`). Both the application directory and its data roots are hidden from candidate programs and sandboxed agents.

### `__init__.py`

```python
NAME = "my-application"

def problems(registry):
    yield registry.ProblemSpec(problem_id="my_dataset", ...)
```

AutoSim passes the `dataset_registry` module as `registry` (`registry.ProblemSpec`, `registry.WELL_BASE`) so your application never imports AutoSim by path. Use `dataclasses.replace(spec, problem_id=...)` to register dataset variants. Duplicate dataset IDs or missing `NAME`/`problems` stop loading immediately.

### Descriptions, rubrics, and references

- **`descriptions/<id>.md`:** Shown to the agent as the problem statement (or set `description_text` in `ProblemSpec` for dynamic descriptions). Without a scientific goal, selection calls may rewrite this description as understanding evolves.
- **`rubrics/<id>.json`:** Shown unchanged to every modification call. Put hard interface rules (such as non-standard array shapes or required `parameters()`) in `components`:
  ```json
  {"components": ["..."], "cheatSignatures": ["..."], "notes": "..."}
  ```
- **`references/`:** Optional reference solver code shown in modification prompts (filtered by `--simulation-lang`). Either place `references/<id>.py` (or `.jl`) or declare multiple entries with provenance in `references/manifest.json`:
  ```json
  {
    "my_dataset": [
      {"file": "solvers/core.py", "tags": ["numerical", "reference"], "source": "URL @ commit", "notes": "...", "lang": "python"}
    ]
  }
  ```
  Keep verification-only exact solvers out of `references/` (put them in `tools/` so the agent never sees them).

### Application tests

```sh
eval "$(autosim setup --show)"
AUTOSIM_APP_DIR=<app-repo>/autosim "$AUTOSIM_EVAL_PYTHON" -m pytest <app-repo>/autosim/tests -q
```

Add `$AUTOSIM_EVAL_PYDIR` to `sys.path` in `tests/conftest.py` (as in `examples/application-template/`).

---

## Custom metrics and penalties

All custom metrics run on the trusted evaluator side, never inside candidate code. Metric names must start with `val` followed by an uppercase letter or `_`, and never reuse built-in names (`valRmse`, `trainRmse`, `testRmse`). Test and OOD metric values never reach the agent.

### Simple path: problem-defined metrics (`metrics/<kind>.json` + `.py`)

Declare per-case metric functions and optional penalty switches in `metrics/<kind>.json`:

```json
{
  "metrics": [
    {"name": "valRmse", "builtin": true, "direction": "lower", "unit": "field units",
     "description": "Root mean square error over scored fields and steps"},
    {"name": "valTrackError", "direction": "lower", "unit": "px",
     "description": "Mean center distance between predicted and true object",
     "function": "track_error", "aggregate": "mean"}
  ],
  "penalties": {"dynamics": true, "variance": true}
}
```

```python
# metrics/<kind>.py
def track_error(pred, truth, sample, profile):
    """pred, truth: float64 [steps, *spatial, field]. Return float or None."""
```

- `aggregate` defaults to `mean` (`median`, `min`, `max` also supported). Returning `None` or a non-finite number skips that case. Exceptions or undefined values produce `None` with an eval note and never crash evaluation.
- `builtin: true` attaches human descriptions/units to built-in metrics without defining a Python function.
- `penalties.dynamics: false` (or `variance: false`) nulls `valDynamicsPenalty` and `terminalDynamicsPenalty` (or variance penalties). When `dynamics` is `false`, AutoSim automatically disables the dynamics gate for those datasets (`dynamicsGateOffBy` in `run.json`).
- Without explicit `prompt.lines` or `prompt.bests`, AutoSim auto-generates prompt lines for every computed metric.

Validate your metrics on known cases before running a search:

```sh
"$AUTOSIM_EVAL_PYTHON" -m autosim_eval metrics-check --app-dir <app-dir> --kind <kind> --cases cases.npz
"$AUTOSIM_EVAL_PYTHON" -m autosim_eval metrics-check --app-dir <app-dir> --kind <kind> --seed seed.json --dataset <id>
```

This checks truth-vs-truth, persistence, and frozen predictions for finiteness, ordering, separation (`separatesTruth`), and runtime (exit 0 on pass, 1 on failure, 2 on load error).

### Selection objective

By default, AutoSim ranks admitted versions by validation RMSE. To rank by a domain metric instead, define `objective(values)` in `metrics/<kind>.py` returning `(score, note)` (lower is better; missing/None scores get sentinel `1e6`). RMSE stays recorded for every candidate. The reported version still applies the dynamics gate and code-copy check unless `penalties.dynamics` is `false` ([docs/design.md](design.md)).

### Full domain metric hook (`metrics/<kind>.py`)

For split-wide calculations, custom scoring, or custom viewer curves, `metrics/<kind>.py` may implement any of four optional functions:

```python
def skill_metrics(profile, rolled, samples, field_names):
    """Split-wide validation metrics. Returns (values_dict, note)."""

def objective(values):
    """Scalar selection score (lower is better). Returns (score, note)."""

def apply_score(profile, rolled_by_split, response, objective):
    """Optional in-place override of split scores (valRmse, trainRmse, testRmse, objectiveScore)."""

def case_curve(profile, pred, truth, sample):
    """Custom per-step curve for retained validation cases. Returns (curve, definition)."""
```

- `profile` holds `kind`, `datasetId`, `appDir`, `datasetRoot`, `dataDir`, `trainFile`, `nScoredFields`, plus any keys from `ProblemSpec.metric_options`.
- `rolled[i]` holds `preds` (`[k, 1, *spatial, field]`; convert with `autosim_eval.metric_hooks.prediction(rolled[i])` to float64 `[k, *spatial, field]`), `shape_ok`, and `finite`.
- `samples[i]` holds `data_in`, `data_out`, `scalars`, `dt`, and optional `static_fields`, `meta`, `controls`, `aux`.
- Display customization in `metrics/<kind>.json` supports `keys`, `labels`, `format` (default `.2f`), and `prompt` (`legend`, `facet`, `lines`, `rows`, `bests`), using `{key}` or `{key:spec}` placeholders (`.Nf`, `.Ng`, `d`).
- Note: `__init__.py`, `metrics/<kind>.py`, and `render/<kind>.py` are loaded by file path without relative imports; keep helper modules on `sys.path` or inside the same file.

---

## Scientific goals

A scientific goal gives every agent call a fixed research question, hypothesis, criteria list, and optional goal metrics. Goals guide exploration and write-ups without altering admission or the scalar selection score.

Place `goals/<id>.json` (or `goals/<id>/goal.json` plus optional `metrics/goal.json` and `metrics/goal.py`) in your application directory (`autosim problem new` writes `goals/<id>.json` automatically from a draft's `goal`):

```json
{
  "schema": "autosim-goal/1",
  "datasetId": "my_dataset",
  "question": "Does the spot pattern wavelength follow from the diffusion ratio?",
  "hypothesis": "Dominant wavelength scales with the square root of the diffusion ratio.",
  "criteria": ["dominant wavelength matches the data at every step"],
  "metrics": ["valGoalWavelengthError"]
}
```

- `metrics/goal.json` uses the same `metrics[]` schema above (with `"direction": "none"` allowed for reported-only builtins). `metrics/goal.py` defines per-case functions `f(pred, truth, sample, profile)` or split-wide `skill_metrics(...)`.
- **Pre-run check:** Before iteration 1, `autosim_eval goal-check` tests each goal metric on 4 (up to 64) training cases against truth, persistence, and frozen predictions (1 s/case budget). Failing metrics remain active with a warning recorded in `run.json`, `goalNotes`, and `summary.md`.
- **During search:** Goal text is frozen in every prompt (capped at 300 chars question, 500 chars hypothesis, 4 criteria of 240 chars each), and selection calls keep their `DESCRIPTION` in the journal instead of overwriting the dataset description.
- **Metric worker sandbox:** Under Linux with `bubblewrap`, problem-defined and goal metric functions run in an isolated worker (`metric_sandbox.py`: read-only filesystem except scratch, no network, hidden data roots, 60 s + 3 s/call timeout). Without `bubblewrap`, they run in the evaluator parent. Worker infrastructure failures abort preflight (exit 23) or count toward the consecutive-failed-calls stop (exit 25).

---

## Advanced: `ProblemSpec`, custom data contracts, and hooks

### Common `ProblemSpec` fields

Core fields (`field_names`, `scalar_names`, `n_steps_input`, `rollout_horizon`, `n_train`, `n_val`, `n_test`, `n_ood`, `max_horizon`, and more) are defined in `py/dataset_registry.py`. Fields commonly set by applications:

| Field | Meaning |
|---|---|
| `n_scored_fields` | Score only the first `N` channels of `field_names` (unset scores all channels) |
| `data_root` | Root holding `<well_dataset_name>/data/valid/*.hdf5` (hidden from agents and candidates) |
| `well_access_by_path` | Set `True` for datasets using The Well's HDF5 layout outside published Well names |
| `split_by_file`, `split_file_order` | Read `train.hdf5`, `val.hdf5`, `test.hdf5` (and optional `ood.hdf5`); order `""` (seeded shuffle), `"file"`, or `"first"` |
| `window_file` | Relative `.npz` window archive replacing HDF5 access (`py/seed_kb.py` `WINDOW_ACCESS_TEMPLATE`) |
| `access_file` | Application loader defining `load_samples()`; seed prepends dataset constants (`DATASET_ID`, `DATA_ROOT`, `FIELD_NAMES`, etc.) |
| `access_code` | Complete Python access source built in `problems()` (mutually exclusive with `access_file`) |
| `calendar_scalars`, `calendar_step_days` | Append date of last input frame (`year`, `month` or `day_of_year`) to `scalars` |
| `forcing_scalar_names`, `forcing_scalar_units`, `forcing_substeps` | Time-varying known drivers passed for input and forecast steps, never scored |
| `prompt_contract` | Markdown section inserted verbatim in modification prompts (for layout invariants) |
| `metric_kind`, `metric_options` | Connects `metrics/<kind>.py`/`.json` and passes extra keys into `profile` |
| `render_kind` | Connects `render/<kind>.py` for custom residual cards |
| `display_name`, `retained_cases`, `render_profile`, `render_zero_region_label` | Viewer and animation display settings |

### Custom data contract (`load_samples`)

Custom `access_file` or `access_code` defines `load_samples()` returning split lists (`train`, `val`, `test`, `ood`) of sample dicts:

```python
sample = {
    "data_in": input_window,       # [input_steps, *spatial_shape, dynamic_fields]
    "data_out": target_trajectory, # [output_steps, *spatial_shape, dynamic_fields]
    "scalars": parameter_vector,   # [scalar_fields] (may be empty)
    "dt": time_step,
    # "static_fields": context,    # optional [*spatial_shape, static_fields]
    # "meta": {...}, "aux": {...}, # optional, stays in trusted evaluator
}
```

Keep splits leak-free across trajectories or recording groups. Honor `AUTOSIM_INTERNAL_EVAL_SEED` for deterministic sampling, `AUTOSIM_INTERNAL_RP_HORIZON` for variable horizons, and `AUTOSIM_INTERNAL_EVAL_SPLITS` to skip decoding unused splits. See `py/autosim_eval/seed/synthetic_rotation_access.py` for a minimal example. External integrations without `--app` can also pass a generated `SeedFile` (`src/protocol/seed.ts`) via `--seed`.

### Custom comparison harness (`comparisonCode`)

The built-in harness (`py/autosim_eval/seed/rollout_rmse.py`) handles same-grid trajectory prediction. A custom `comparisonCode` must define `score_splits(by_split, ...)` returning fields mapped to `EvalResponse` (`src/protocol/evalProtocol.ts`). Unavailable metrics must return `null` with an explanatory note. For framework-wide metrics, wire `EvalResponse`, `src/kb/metricRegistry.ts`, and `src/kb/metricProjection.ts`.

### Optional hooks in `__init__.py` and `render/<kind>.py`

- **`render/<kind>.py` (`residual_panel(panel)`):** Replaces the generic agent-facing residual image (`panel` is `autosim_render.candidate_panel.ResidualPanel`). Must show validation data only and label with `panel.dataset_label` and `panel.simulation_label`. Returns `{"figure", "fields", "frameIndices", "normalization"}`.
- **Optional `__init__.py` hooks** (keep imports lazy inside the functions):
  - `observation_semantics(dataset_id, context)`: returns `{"semantics": {"schema": ...}, "summary": [...]}` appended to `observe profile`.
  - `load_trajectory(dataset_id, n_in, n_out, seed, field_names)`: custom long-trajectory loader for `autosim viz animate`.
  - `render_object_mask(dataset_id, h, w)`: boolean `[h, w]` contour mask drawn by `autosim viz animate`.

### Fitted values (`parameters()`)

If a candidate defines `parameters()`, the evaluator calls it after scoring and records bounded JSON (up to 64 KiB; oversized arrays are summarized by shape, min/max/mean, and first 8 values) in `trace.jsonl` (`fitParameters`, `fitIdentity`) and `summary.md`.

### Sandbox visibility and provenance

- **Shown to agents:** descriptions, rubrics, metric display text, and access code text (never data contents).
- **Hidden under `bubblewrap`:** every `--app` directory, its enclosing Git repository, all declared `data_root` paths, and `<bundle>/problem/`. Neither `AUTOSIM_APP_DIR` nor `AUTOSIM_INTERNAL_PROBLEM_ROOT` is passed to agents or candidates.
- **Provenance:** `application-seed.json` records loaded application metadata, data roots, and `metricDefinitions`. `run.json` records each directory's Git commit, dirty state, and deterministic `contentSha256`.
- **Interrupted non-code calls:** If a wrapper stops a selection or write-up call before completion, partial progress output is ignored and the call retries within its budget.
