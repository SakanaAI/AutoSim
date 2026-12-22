---
name: autosim-search
description: Run AutoSim simulation discovery searches, inspect results in the viewer or the terminal, and iterate on an application. Use when launching autosim run, choosing --agent, checking held-out test results, opening autosim viz ui, or continuing a run with --previous-kb.
---

# Run AutoSim and Inspect Results

Guide a user through a sanity run, collaborative refinement, a full discovery run, and interactive result analysis.

## Rules for every step

- **Ask, then act.** When the dataset, the metrics, the goal or the budget is unclear, ask the user before you prepare a launch.
- **Stop and confirm before every launch.** Never start `autosim run`, `autosim init` or `autosim iter` (a 1-iteration smoke run and a continuation included) before the user has approved the launch summary of section 2 in this conversation. An approval covers only the run it described; a changed option needs a new summary and a new yes. `autosim analyze` also makes agent calls (for the versions without analysis content and for the discoveries): before you run it, tell the user the run directory, the agent (`--agent`, else the run's recorded agent) and the number of versions, and wait for a yes.
- **Say before writing.** Before `autosim skills install`, show the user the directories that `autosim skills install --dry-run` prints (without a terminal: `~/.agents/skills` and the skills directory of each agent found in the home directory; with `--project`: the top level of the Git repository that holds the current directory) and wait for a yes.
- **Errors stop the work.** When an `autosim` command exits with a non-zero status, or prints a line that says it refused, failed, stopped or halted, show the user the error text verbatim and the fix it names (a command or a step in the message), then stop. A run that stopped prints an `[error]` block: show its lines unchanged (what failed and where, `message`, `fix`, and the exit code). Do not retry, relaunch with other options, work around the error, or edit the installed AutoSim package, the application or the data, unless the user approves that step.
- **Plain words.** Explain AutoSim terms when you use them. The glossary is `docs/glossary.md` of the AutoSim package (the `docs/` folder beside the `skills/` folder that `autosim skills list` prints).

## 1. Choose the coding agent, model, and effort with the user

Ask which coding agent, model, and effort to use:
- List the installed agents: `which claude codex gemini opencode pi agy sakana` (Cursor CLI installs as `agent`, Antigravity installs as `agy`).
- Explicit flag: `--agent <harness>:<model>[@<effort>]` (for example `claude:claude-opus-5-5@high`, `codex:gpt-5.5`, `sakana:fugu-max@high`, `gemini`, `opencode`, `pi`, `cursor`, `antigravity`), or save under `agent:` in `<app>/agent.yaml`. Model names are those the agent's own `--model` flag accepts; effort is `low`, `medium`, `high` or `xhigh`.
- Match the model to the task: a fast model at effort `low` or `medium` for small systems (0D time series, ODEs, rigid-body or robot dynamics with a few fields); the strongest model of the harness at effort `high` or `xhigh` for fields on 1D to 3D grids (PDEs, several coupled fields, sub-stepped solvers). A faster model costs less time and fewer tokens per iteration. Suggest starting with a cheaper model at effort `low` and moving to a stronger model or a higher effort when the search stops improving: the model sets the tokens per iteration, and the effort changes them little.
- Verify before any launch: `autosim doctor --app <project>/autosim --agent <spec>`; its `agent` line shows the harness, model and effort a run will use, and its `agent live` line makes one short call to the agent (a few tokens) to check that it is logged in. Every `fail` or `warn` line has a `fix:` line under it: show the user both lines and run the fix only after the user agrees. A login command (for example `claude auth login`) runs in the user's own terminal. A `fail` line blocks the launch until it is fixed.
- macOS: tell the user that AutoSim runs the coding agent with approval prompts off and without an OS sandbox, so the agent can read every file the user can, the validation and test data included. On Linux with `bubblewrap` the application folder, its repository and its declared data roots (validation and test) are hidden from the agent, while the `train` split is staged and mounted read-only at `./train_data/` (`train_samples.npz`, `metadata.json`, `load_train.py`, `eval_train.py`) for local inspection and verification under both `rollout` and `predict` (see `docs/sandbox.md` of the AutoSim package).

## 2. Launch summary (before every run)

Before each `autosim run`, `autosim init` or `autosim iter`, show the user this summary in plain language and wait for an explicit yes (for example "yes", "go", "launch"). Silence, a question, or a yes to an earlier summary is not approval.

1. **Dataset:** id, protocol (`rollout` or `predict`), what one trajectory or example is, field or input/target names with units, shapes, and (for `rollout`) `dt`.
2. **Splits:** the split rule, input and horizon frames (for `rollout`), window or example counts per split, that `train` is mounted read-only at `./train_data/` for the agent while `val` and optional `test` remain held out (from `autosim problem new --check` output or dataset registration).
3. **Metrics:** validation and training RMSE against the baseline control (`persistence` for `rollout`, `train_mean` for `predict`, plus `valNormalizedRmse` on multi-output `predict`), each custom metric with its direction (`lower` or `higher`) and threshold, the `objective` if any, and the goal criteria. Check `--solved-rmse` (default `1e-4`, absolute in raw data units): when the baseline RMSE or scale is small, propose `--solved-rmse 0` or a scaled value so the run does not stop early on a coarse fit. On noisy `rollout` data, report whether `penalties.dynamics` is enabled or set to `false` in `metrics/<id>.json`. On oscillating or cyclic data, say whether a metric beyond RMSE covers the oscillation (skill `autosim-prepare-data`, section 3).
4. **Agent:** harness, model and effort as `autosim doctor --agent` printed them, plus whether `--analysis-media video` is enabled (off by default as `none`; propose `video` only with a video-capable model and warn that it increases token usage per iteration).
5. **Iterations and run folder:** the iteration count, the new `--kb` folder (outside the application repository), and whether the run continues an earlier one with `--previous-kb`.
6. **Expected time and tokens:** iterations times the per-iteration figure. Measured figures: on real datasets with Claude Opus 5.5 at effort `high`, 10 to 15 minutes and 1.3 to 1.8 M tokens per iteration (about 90% cached input); `plankton-patches` with the same agent, 12 to 21 minutes and about 2.5 M tokens per iteration; small 1D problems at effort `xhigh`, about 0.85 M tokens per iteration; with Codex CLI on two 2D PDE datasets, 3 to 8 minutes and 0.7 to 0.9 M tokens per iteration with `gpt-6.2-astra` or 1.2 to 1.8 M with `gpt-6.2-sol`, at every effort from `low` to `xhigh`. Note that when agents inspect `./train_data/` and run `eval_train.py` over multiple turns, input tokens per iteration (mostly cached input) increase accordingly, and enabling `--analysis-media video` adds video-inspection turns and increases token usage (measured at 1.3 to 1.7 M total tokens per iteration at 93% cached input with Codex `gpt-6.3-astra@medium` on `cylinder_real` and `cylinder_sim` at `H=64`). Ask the user to check their usage limit first (`/usage` in Claude Code or Sakana Code, `/status` in Codex CLI).
7. **Isolation:** on macOS, the note of section 1.
8. **Command:** the exact command line.

Ask whether the user wants to run the command in their own terminal or wants you to start it. If you start it and it runs in the background, follow it until it ends: read its output, or `<run dir>/status.json` (`status`, `phase`, `iteration`, `lastFailure`), which AutoSim rewrites at least every 30 seconds while the run works. When `status` is no longer `running`, report the exit status and the last lines. On `error`, `usage_limit` or `stopped`, or on a non-zero exit, show the user `lastError.message` verbatim and `lastError.fix`, and apply the error rule. When the run directory holds no `status.json` (a start that failed before the run, such as a failed application check or a refused `--previous-kb`), show the `[error]` lines of its stderr instead. Field reference: `docs/run-status.md` of the AutoSim package.

## 3. Run a 1-iteration sanity check

After the user approved its launch summary, write the run to a fresh directory outside the application repository:

```sh
autosim run --app <project>/autosim --datasets <id> \
  --agent <harness>:<model> --iterations 1 --kb runs/smoke/kb.sqlite
```

Check that:
- The baseline control (`persistence` for `rollout`, `train_mean` for `predict`) and any custom metrics scored as expected, with both `train` and `val` metrics recorded (and a train-validation gap checked when overfitting is possible).
- Under `rollout`: `rollout(initial_window, scalars, dt, n_steps, static_fields=None)` returned `[n_steps, *spatial_shape, n_fields]` (`[n_steps, n_fields]` for 0D). Under `predict`: `fit(train)` (if defined) ran cleanly and `predict(x)` / `predict(inputs)` returned the expected `[n_examples, *target_shape]` arrays.
- Held-out test status reported explicitly (`scored_fitted`, `scored_unfitted` with fallback note if `fit()` fell back, `failed`, or `not_run`).

## 4. Review the smoke run with the user

Summarize `runs/smoke/summary.md` and the best candidate:

```sh
autosim simulation best --dataset <id> --kb runs/smoke
```

Give the user the command to inspect rollouts, equations, metrics and code in the viewer (a local page on `127.0.0.1` that follows a run while it goes). It keeps running until Ctrl+C, so prefer having the user run it in their own terminal (which opens their default browser automatically). Only offer to start it in the background with `--headless` after the user agrees if your shell environment keeps background processes alive after a tool call exits (agents whose shell tool terminates background processes on exit, such as Sakana Code, cannot host the viewer server themselves):

```sh
autosim viz ui runs/smoke
```

Pause and walk through five checks with the user before spending iterations on a full search:

1. **Visual behavior vs data:** Inspect predicted and true outputs in `autosim viz ui` (trajectory comparisons for `rollout`, parity/residual/input-output scatter plots for `predict1d`, and 4-column input/observed/predicted/error grids for `predict2d`). Look for qualitative failures that scalar RMSE can hide, such as blurring, excessive damping, mean reversion, residual bias across regimes, or flat predictions near `persistence` or `train_mean`.
2. **Fitted parameters:** Read the fitted values in `runs/smoke/summary.md` and `runs/smoke/analysis-content/parameters.json`. Flag parameters that stayed stuck at their initial defaults, pinned on optimizer bounds, or fell outside published physical ranges; offer the `autosim-find-literature` skill to check ranges against primary sources.
3. **Active vs dead terms:** Open the linked math-to-code panel in the viewer (**Code** tab) and check whether each described equation term is genuinely active in the rollout or effectively zeroed out, overridden, or bypassed.
4. **Metric alignment:** Ask whether the top-ranked version is the one the scientist prefers. If a shortcut ranks first or a physically better rollout is penalized, update `metrics/<id>.py` and `metrics/<id>.json` (including `penalties.dynamics` on noisy data), `goals/<id>.json`, or `rubrics/<id>.json` before continuing.
5. **Next refinement:** Agree on concrete edits to the live application files (`descriptions/<id>.md`, `goals/<id>.json`, `rubrics/<id>.json`, `metrics/<id>.py` + `.json`, `references/`) or have the user attach notes in the viewer with **Annotate** and paste them via **Copy notes for agent**.

## 5. Launch the full search

Ask how many iterations (`N`) to run. Each iteration makes up to 3 agent calls (selection, modification, write-up). While hypotheses, metrics, and state representations are still evolving, recommend short scientist-in-the-loop cycles of 2 to 5 iterations with viewer review and `--previous-kb` continuation between cycles. Reserve longer searches of 10 or more iterations for once the metrics, goal, and splits consistently reward the physical behavior the user wants. Show the launch summary again for the chosen `N` and wait for a yes.

- To build on the versions of `runs/smoke`, continue it with `--previous-kb` and a new `--kb`, whether or not the application files changed since:
  ```sh
  autosim run --app <project>/autosim --datasets <id> --previous-kb runs/smoke \
    --agent <harness>:<model> --iterations <N> --kb runs/run-1/kb.sqlite
  ```
  The continuation keeps the earlier versions (code, write-ups, lineage, development log), so the agent can read them and choose one as a parent. It reads the current description, goal, rubric, references and metrics: a changed description, rubric, reference or interface contract replaces the copied one, and when the metrics, the metric code or the goal changed, every earlier version is evaluated again on the validation split under the current definition (CPU only, no agent call) before the first iteration, so earlier and new versions are compared under the same metrics and `objective`. One stderr line per dataset says what was refreshed, for example `previous_kb: refreshed definition of <id> from <project>/autosim (description, goal, metrics); 7 earlier versions re-scored`.
- AutoSim refuses the continuation when the data or protocol definition changed (data file, data location, protocol, inputs/outputs, split, input window, horizon, fields, or trajectory length): start a fresh run without `--previous-kb` then.
- Useful flags: `--solved-rmse <val>` (default `1e-4`; `0` disables early stop), `--simulation-lang julia` (Linux with `bubblewrap` and `autosim setup --extras julia`), `--analysis-media video` (opt-in MP4 rollout inspection, off by default due to higher token usage; requires a video-capable model and `ffmpeg`; optional `--analysis-media-fps <n>` default `4`, `--analysis-media-cases <n>` default `2`, and `--metrics-feedback minimal` to surface RMSE only), `--no-analysis-content` (skip mappings/discoveries during the run; backfill later with `autosim analyze --kb runs/run-1`, which makes agent calls and needs the user's yes), `--verbose`.
- A run stops at the first error that every later iteration would repeat, prints an `[error]` block, and exits with: `26` the agent cannot log in, the model is unknown (HTTP 404, model not found), or its CLI fails on every attempt; `75` a provider usage limit; `25` two iterations in a row with a failed agent call; `23` the evaluator cannot evaluate (full disk, unreadable data, broken Python environment, three failed evaluations in a row); `24` a stalled search (five rejections in a row for the same reason); `1` the application code check before the run failed, or a command or option error. A candidate that crashes or returns NaN is a search result, and the run goes on.
- Tell the user the exit code and show the `[error]` lines. The fix is the user's step: a login command runs in the user's own terminal. After exit 25, 26 or 75 and the fix, run the command the stop prints on the last log line (a continuation when a version was recorded, otherwise the same command in a new directory; for steps, `autosim iter --kb <kb>`); after exit 1, 23 or 24, the cause must be corrected and the run started again. Either way, relaunch only after a new launch summary and a new yes.
- When an agent call runs out of time or stalls, the message names `AUTOSIM_AGENT_BUDGET_SECONDS` (default 900 s per call, 720 s per attempt, 420 s idle cap). Propose either raising `AUTOSIM_AGENT_BUDGET_SECONDS` (for example 1800 for long tasks) or lowering the agent's reasoning effort (for example `@high` or `@medium` in `--agent`), and apply the change only after the user agrees.
- For step-by-step control, use `autosim init` and `autosim iter` (each `iter` needs the same approval).

## 6. Present results

Read `runs/run-1/summary.md` and `runs/run-1/metrics.json` and report:
- Best reported version, validation and training RMSE beside the baseline (`persistence` or `train_mean`, noting any train-to-validation gap from `runs/run-1/summary.md`, `runs/run-1/metrics.json`, or `autosim simulation show <id>`), custom metrics, and explicit held-out test status (plus any skipped lower-scoring versions).
- The viewer, for versions, rollouts, equations, metrics and code (`--headless` prints the address without opening a browser):
  ```sh
  autosim viz ui runs/run-1
  ```
  Notes the user attaches with **Annotate** copy out as Markdown (**Copy notes for agent**); read them when the user pastes them.
- Terminal commands: `autosim simulation best`, `autosim simulation show <id>`, `autosim analysis ls`, `autosim kb status`, `autosim viz graph`, `autosim viz rmse`, `autosim viz frames`, `autosim viz animate`.

To check whether the fitted parameter values of a version are physically plausible, or to find reference values and papers to add to the description before the next run, offer the `autosim-find-literature` skill. It searches and reports with checked citations, edits no file, starts no run, and asks before any download.
