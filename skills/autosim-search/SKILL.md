---
name: autosim-search
description: Run AutoSim simulation discovery searches, inspect results in the Marimo UI or terminal, and iterate on an application. Use when launching autosim run, choosing --agent, checking held-out test results, opening autosim viz ui, or continuing a run with --previous-kb.
---

# Run AutoSim and Inspect Results

Guide a user through a sanity run, collaborative refinement, a full discovery run, and interactive result analysis.

## 1. Confirm coding agent and safety setup

Ask which coding agent, model, and effort to use:
- Explicit flag: `--agent <harness>:<model>[@<effort>]` (for example `claude:claude-opus-5-5@high`, `codex:gpt-5.5`, `gemini`, `opencode`, `pi`, `cursor`), or save under `agent:` in `<app>/agent.yaml`.
- Verify before running: `autosim doctor --app <project>/autosim --agent <spec>`.
- Inform macOS users that AutoSim runs the coding agent with approval prompts off and no OS sandbox on macOS (full target isolation requires Linux with `bubblewrap` and data inside hidden roots).

## 2. Run a 1-iteration sanity check

Always write runs to a fresh directory outside the application repository:

```sh
autosim run --app <project>/autosim --datasets <id> \
  --agent <harness>:<model> --iterations 1 --kb runs/smoke/kb.sqlite
```

Check that:
- The persistence baseline and any custom metrics scored as expected.
- The candidate `rollout(initial_window, scalars, dt, n_steps, static_fields=None)` returned `[n_steps, *spatial_shape, n_fields]`.
- Held-out test status reported explicitly (`scored_fitted`, `scored_unfitted` with fallback note if `fit()` fell back, `failed`, or `not_run`).

## 3. Review the smoke run with the user

Summarize `runs/smoke/summary.md` and the best candidate:

```sh
autosim simulation best --dataset <id> --kb runs/smoke
```

Give the user the command to inspect rollouts, equations, and metrics interactively:

```sh
autosim viz ui runs/smoke
```

Pause and ask whether to refine live application files (`descriptions/<id>.md`, `goals/<id>.json`, `rubrics/<id>.json`, `metrics/<id>.py` + `.json`, `references/`) before spending iterations on a full search.

## 4. Launch the full search

Ask how many iterations (`N`) to run (each iteration makes up to 3 agent calls: selection, modification, write-up):
- If application files changed, start a fresh run without `--previous-kb`:
  ```sh
  autosim run --app <project>/autosim --datasets <id> \
    --agent <harness>:<model> --iterations <N> --kb runs/run-1/kb.sqlite
  ```
- If the application is unchanged and continuing from `runs/smoke`, pass `--previous-kb runs/smoke` with a new `--kb runs/run-1/kb.sqlite`.
- Useful flags: `--solved-rmse <val>` (default `1e-4`; `0` disables early stop), `--simulation-lang julia` (Linux with `bubblewrap` and `autosim setup --extras julia`), `--no-analysis-content` (skip mappings/discoveries during the run; backfill later with `autosim analyze --kb runs/run-1`), `--verbose`.
- Runs stop cleanly on provider usage limits (exit 75) or two consecutive failed iterations (exit 25) and print the continuation command. For step-by-step control, use `autosim init` and `autosim iter`.

## 5. Present results

Read `runs/run-1/summary.md` and `runs/run-1/metrics.json` and report:
- Best reported version, validation RMSE beside persistence, custom metrics, and explicit held-out test status (plus any skipped lower-scoring versions).
- Interactive inspection commands:
  ```sh
  autosim viz ui runs/run-1          # interactive browser UI
  autosim viz ui runs/run-1 --edit   # editable Marimo notebook + Python workbench
  ```
- Terminal commands: `autosim simulation best`, `autosim simulation show <id>`, `autosim analysis ls`, `autosim kb status`, `autosim viz graph`, `autosim viz rmse`, `autosim viz frames`, `autosim viz animate`.
