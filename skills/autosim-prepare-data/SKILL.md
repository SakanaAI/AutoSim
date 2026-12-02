---
name: autosim-prepare-data
description: Prepare scientific trajectory data and scaffold an AutoSim application directory (.npz array layout, draft.json, leakage-free splits, goals, custom metrics). Use when bringing a user's own dataset to AutoSim, writing draft.json, running autosim problem new, or editing application descriptions, goals, rubrics, or metrics.
---

# Prepare Trajectory Data for AutoSim

Turn a scientist's raw trajectory data into a validated AutoSim application directory. Ask the user for domain facts before guessing.

## 1. Gather domain information from the user

Ask for:
- Raw data location and file format.
- Dynamic field names, units, and physical meaning.
- Time step `dt` (constant positive number, or per-trajectory array).
- Spatial layout: 0D time series, 1D/2D/3D grid, grid spacing, and boundary conditions.
- Optional constant per-trajectory `scalars` and time-invariant `staticFields`.
- Natural split boundary that prevents leakage (whole trajectories, groups/experiments, time blocks with a gap, or explicit split column; whether a held-out `test` split is wanted or validation-only).
- Scientific question (`goal`) and any domain agreement metrics beyond RMSE.

## 2. Pack trajectories into `.npz`

Store arrays with the trajectory axis first:
- Dynamic fields: one array `[n_traj, time, *space]` per field, or `[n_traj, time]` for 0D time series (no spatial axes needed). Alternatively, one stacked array `[n_traj, time, *space, n_fields]` named by `fieldsArray`.
- Optional constant scalars: `[n_traj]` per scalar.
- Optional static fields: `[n_traj, *space]` per static field.
- Single long recording: set `n_traj = 1` and use `"rule": "block"` with a non-zero `gap` (at least `input + horizon` frames).

## 3. Write `draft.json` (`schema: "autosim-problem/1"`)

```json
{
  "schema": "autosim-problem/1",
  "id": "my_problem",
  "description": "What one trajectory is, how it was measured, and what drives it.",
  "fields": { "u": { "unit": "m/s", "description": "velocity" } },
  "scalars": { "forcing": { "unit": "N", "description": "constant forcing" } },
  "dt": 0.1,
  "windows": { "input": 4, "horizon": 8 },
  "split": { "rule": "trajectory", "seed": 0, "fractions": { "val": 0.25, "test": 0.25 } }
}
```

Key split and extension rules:
- `split.rule`: `"trajectory"`, `"group"` (`"by": "<array>"`), `"block"` (`"gap": <frames>`), or `"column"` (`"by": "<array>"` with values `train`, `val`, `test`, `ood`, or `none`).
- Cross-split identical windows are blocked by default (`"allowDuplicates": true` overrides only if explicitly intended).
- Validation-only dataset: set `"fractions": { "val": 0.25, "test": 0 }` (or omit `test` labels in a `column` split).
- Optional `goal`: `{ "question": "...", "hypothesis": "...", "criteria": ["..."] }`. To steer the search toward a custom metric, name that metric (key and title) in `criteria`; the agent reads the goal and metric values in all three calls and never sees `objective(values)`.
- Optional `metrics`: `{ "file": "metrics.py", "functions": [{ "name": "valMyMetric", "function": "my_metric", "direction": "lower", "unit": "...", "description": "..." }] }`. Each function has signature `fn(pred, truth, sample, profile) -> float | None`. Optional `objective(values) -> (score, note)` changes only which version is reported (not what the agent optimizes); `values` holds only the problem's own metrics (not `valRmse`), so combine accuracy with constraint metrics (for example by adding a custom RMSE function) to prevent trivial programs from winning.

## 4. Scaffold, verify, and isolate raw data

```sh
mkdir -p my-project && git -C my-project init
autosim problem new --data data.npz --draft draft.json --out my-project/autosim --check
autosim problem new --data data.npz --draft draft.json --out my-project/autosim
git -C my-project add autosim && git -C my-project commit -m "application: my_problem"
autosim doctor --app my-project/autosim
```

- Pass `--data-root` to `problem new` to reference `data.npz` in place instead of copying it into `autosim/data/`.
- Keep raw data inside the application repository or declared `--data-root` so Linux `bubblewrap` hides it from the search agent.
- Never place ground-truth solvers or held-out validation/test targets in `descriptions/` or `references/`.
- Stop and confirm window counts, persistence baseline RMSE, and metric checks (`ok`) with the user before running AutoSim.

## 5. Refine an existing application

After a sanity run, edit the live files directly:
- `descriptions/<id>.md` (domain context shown to the agent)
- `goals/<id>.json` and `rubrics/<id>.json`
- `metrics/<id>.py` and `metrics/<id>.json` (verify with `autosim evaluate --app my-project/autosim --datasets <id> --program <candidate.py>` or `eval "$(autosim setup --show)" && PYTHONPATH="$AUTOSIM_EVAL_PYDIR" "$AUTOSIM_EVAL_PYTHON" -m autosim_eval metrics-check --app-dir my-project/autosim --kind <id> --cases cases.npz`)
- `references/` (context snippets, never seed code or hidden ground truth)

Do not edit `problem.json`; it is a write-only provenance record. If the underlying `.npz` or split manifest changes, delete `my-project/autosim` (or use a new output path) and re-run `autosim problem new`.
