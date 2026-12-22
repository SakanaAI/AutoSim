---
name: autosim-quickstart
description: Install, verify, and run AutoSim built-in examples (damped-wave install check, driven-oscillator predict starter, plankton-patches, turbulent-radiative-layer-2d). Use when installing AutoSim, running autosim setup or autosim doctor, testing an installation, or trying an AutoSim example.
---

# AutoSim Quickstart and Examples

Verify an AutoSim installation and run a built-in example before applying AutoSim to a user's own dataset. Never modify files inside the installed `autosim` package.

## Rules for every step

- **Ask, then act.** When the user's goal is unclear (an install check, an example, or their own data), ask before you start.
- **Stop and confirm before every launch.** Never start `autosim run`, `autosim init` or `autosim iter` before the user has approved a launch summary in this conversation, the 2-iteration install check included. The summary lists the dataset and its splits, the metrics (validation RMSE against persistence for `rollout` or `train_mean` for `predict`, plus any custom metric with its direction), the agent with its model and effort, the iteration count and run folder, the expected time and tokens, and the exact command (full list: skill `autosim-search`, section 2). Wait for an explicit yes. Ask whether the user runs the command in their own terminal or wants you to start it.
- **Say before writing or downloading.** Before `autosim example copy`, `git init`, `autosim setup`, `autosim skills install` or a data download, tell the user what will be written or downloaded and where, and wait for a yes. For `autosim skills install`, run it first with `--dry-run` and show the directories it prints: without a terminal it installs into `~/.agents/skills` and the skills directory of each agent found in the home directory, and `--project` installs into the top level of the Git repository that holds the current directory (which can be a parent directory).
- **Errors stop the work.** When an `autosim` command exits with a non-zero status, prints a `fail` line in `autosim doctor`, or prints a line that says it refused, failed, stopped or halted, show the user the error text verbatim and the fix it names, then stop. A run that stopped prints an `[error]` block (what failed and where, `message`, `fix`, exit code): show its lines unchanged. Do not retry, work around the error, or edit the installed AutoSim package or the example, unless the user approves that step. Exit codes and how to continue: autosim-search section 5.
- **Plain words.** Explain AutoSim terms when you use them. The glossary is `docs/glossary.md` of the AutoSim package (the `docs/` folder beside the `skills/` folder that `autosim skills list` prints).

## 0. Check that the request fits AutoSim

When the user brings their own task instead of an example, check which AutoSim protocol fits before anything else:

- **Time trajectories (`rollout` protocol):** ordered sequential trajectories with constant step `dt` inside each trajectory, packed as numeric arrays (time series or regular 1D, 2D or 3D grids), solved by one Python file (or one Julia file on Linux with `bubblewrap`) whose `rollout()` predicts future frames from an input window.
- **Paired input-output examples (`predict` protocol):** static regression, constitutive laws, steady-state response, tabular data, or spatial boundary-value PDE operators mapping numeric input arrays to numeric target arrays without an autoregressive rollout, solved by one Python file (or Julia file on Linux with `bubblewrap`) defining optional `fit(train)` and `predict(x)` (or `predict(inputs)` when several input arrays are declared).

If the task fits, continue with the `autosim-prepare-data` skill. If it does not (for example text/discrete classification without numeric targets, or ragged unaligned inputs), tell the user which condition fails and why, and ask whether to reshape the task or to continue with ordinary analysis without AutoSim. Never solve the task yourself without AutoSim and present it as an AutoSim result.

When the user wants reference papers (physical parameter ranges, canonical models, conservation laws) or a public dataset to try AutoSim on, use the `autosim-find-literature` skill: it searches, cites its sources, asks before any download, and starts no run.

## 1. Check the installation

First check whether `autosim` is on `PATH` (`which autosim`). If it is not installed yet (for example after installing the AutoSim desktop plugin), tell the user that the plugin installs the skills and the `autosim` CLI runs locally (requires Node.js 22.13+, Python 3.10 to 3.14 or `uv`, and Git), and ask for a yes before installing it:

```sh
npm install -g @sakana-ai/autosim
```

Once `autosim` is on `PATH`:

```sh
autosim --version
autosim doctor
```

If Python is not configured yet, ask before creating the environment, then re-check:

```sh
autosim setup
autosim doctor
```

Optional extras (`media`, `well`, `solvers`, `julia`, `test`) can be added anytime with `autosim setup --extras <profiles>`.

Choose the coding agent with the user:

- List the installed agents: `which claude codex gemini opencode pi agy sakana` (Cursor CLI installs as `agent`, Antigravity installs as `agy`).
- Ask which agent, model, and effort to use for search calls (`--agent <harness>:<model>[@<effort>]`). The `damped-wave` install check and `driven-oscillator` starter are small, and a fast model at effort `low` or `medium` is enough for them; `plankton-patches` and `turbulent-radiative-layer-2d` are fields on a grid, where the strongest model at effort `high` finds more of the model. Video analysis mode (`--analysis-media video`) is an opt-in option for video-capable models and is off by default (`none`) because it increases token usage per iteration (see `autosim-search`).
- Verify it with `autosim doctor --agent <spec>`; its `agent` line shows the harness, model and effort a run will use, and its `agent live` line makes one short call to the agent (a few tokens) to check that it is logged in. Every `fail` or `warn` line has a `fix:` line under it: show the user both lines and run the fix only after the user agrees. A login command (for example `claude auth login`) runs in the user's own terminal.
- macOS: tell the user that AutoSim runs the coding agent with approval prompts off and without an OS sandbox (see `docs/sandbox.md` of the AutoSim package).

## 2. Damped-wave install check (`damped-wave`)

Copies a small synthetic wave application (one field on a 4 x 16 periodic grid) into a fresh directory outside the package, stages data, verifies the exact reference program (`autosim evaluate` prints JSON; its `valRmse` key reads about 1.6e-8), and runs 2 search iterations.

After the user agreed to the folder `first-run/`:

```sh
autosim example copy first-run --stage && cd first-run

# No-agent check of the evaluator (no agent call; do not show reference_damped_wave.py to the search agent)
autosim evaluate --app autosim --datasets damped_wave --program autosim/tools/reference_damped_wave.py
```

Then show the launch summary for the 2-iteration search (dataset `damped_wave`, input 4 frames, horizon 8 frames, validation RMSE against persistence, the chosen agent, 2 iterations into `../runs/first/`, about 3 minutes; small synthetic problems used about 0.85 M tokens per iteration with Claude Opus 5.5 at effort `xhigh`) and wait for a yes:

```sh
# replace claude with the agent spec the user chose, for example claude:<model>@<effort>
autosim run --app autosim --datasets damped_wave --agent claude --iterations 2 --kb ../runs/first/kb.sqlite
```

After two iterations a validation RMSE above the persistence baseline is normal: the check shows that the agent (with read-only `./train_data/` access including `./train_data/eval_train.py` while validation and test stay held out), the evaluator, and the run bundle work.

## 3. Non-autoregressive starter (`driven-oscillator`, `predict` protocol)

A compact steady-state transfer-function dataset mapping dimensionless driving parameters (`omega_ratio`, `damping_ratio`) to `(gain, phase_rad)` via `fit(train)` and `predict(driving_params)`, using only the core environment from `autosim setup`. After the user agrees to the folder `oscillator/`:

```sh
autosim example copy oscillator --example driven-oscillator --stage && cd oscillator

# No-agent evaluator check (do not show reference_driven_oscillator.py to the search agent; valRmse is near 0.021)
autosim evaluate --app autosim --datasets driven_oscillator --program autosim/tools/reference_driven_oscillator.py
```

Show the launch summary (`driven_oscillator`, `predict` protocol, input `driving_params` `[2]`, target `steady_response` `[2]`, `256/128/128` grouped sweeps, validation RMSE against `train_mean` baseline `0.999` plus `valGainRelError` and `valPhaseMae`, chosen agent, 3 iterations into `../runs/oscillator/`) and wait for a yes:

```sh
# replace claude with the agent spec the user chose
autosim run --app autosim --datasets driven_oscillator --agent claude --iterations 3 --kb ../runs/oscillator/kb.sqlite
```

Open the viewer with `autosim viz ui ../runs/oscillator` to inspect parity and residual scatter plots alongside fitted constants.

## 4. Multi-iteration synthetic search (`plankton-patches`)

A two-field prey-grazer system on a 48 x 48 periodic grid whose generating model stays hidden from the search agent (`--stage` generates the data in 20 to 30 s). After the user agreed to the folder `plankton/`:

```sh
autosim example copy plankton --example plankton-patches --stage && cd plankton
```

Launch summary figures: with Claude Opus 5.5 at effort `high`, 5 iterations took 62 to 106 minutes (12 to 21 minutes per iteration) and 12 to 13 M tokens per run, about 90% cached input (agents that run multi-turn checks in `./train_data/` use more cached input tokens per iteration). After a yes:

```sh
# replace claude with the agent spec the user chose
autosim run --app autosim --datasets plankton_patches --agent claude --iterations 5 --kb ../runs/plankton-1/kb.sqlite
```

The example ships two views in `autosim/views/plankton_patches.py` (a phase portrait of the domain-mean prey and grazer, and an animated transect). After the run their files are in `../runs/plankton-1/views/<version id>/`.

## 5. Paper benchmark example (`turbulent-radiative-layer-2d`)

2D compressible turbulence from The Well (requires `autosim setup --extras well` and a 0.72 GB download; ask before both):

```sh
autosim example copy trl2d --example turbulent-radiative-layer-2d && cd trl2d
```

Follow the printed commands (keep `../the_well` outside the `trl2d` repository and export `TRL2D_DATA_ROOT`). When `data/train`, `data/valid`, and `data/test` directories are present under the dataset root, AutoSim loads each split from its own directory with independent seeds (staging `train` read-only in `./train_data/`), falling back to `data/valid` sub-splits only when separate split directories are absent. Launch summary figures: several minutes to about 30 minutes per iteration with a frontier coding agent. Wait for a yes before the run.

## 6. Custom plots and animations (views)

When the user asks for a plot, an animation or a data series of the results (a phase portrait, a transect, a spectrum), write it as view code at setup, beside the metrics code: `autosim/views/<dataset id>.py`.

- Each top-level function `view_<name>(data, out)` is one view. It reads `data.cases` (per case `truth` and `pred` as float64 `[steps, *spatial, field]`, `input`, `scalars`, `dt`), `data.fields`, `data.label` and `data.metrics`, writes its files (PNG, GIF, MP4, SVG, JSON, CSV) into the directory `out`, and may return a caption; the first docstring line is the title.
- Write one function per plot and import matplotlib inside the function with the Agg backend. Compute metrics in `metrics/`, never in a view.
- Describe each view to the user (what it draws, its axes, its files) and confirm it before the run. Do not start a run to test a view: views are checked when the next run the user approved starts.
- `autosim run` dry-runs every view on training cases before the first iteration and refuses to start when one fails. Show the user the cause it prints (error rule above) and propose the fix to the view file.
- After a run, `autosim viz views <run dir>` regenerates the outputs with an edited view file. Outputs: `<run dir>/views/<version id>/<view name>/` and `views/manifest.json`. Reference: `docs/views.md` of the AutoSim package.

## 7. Inspect the run

```sh
autosim viz ui ../runs/first
autosim simulation best --dataset damped_wave --kb ../runs/first
```

`autosim viz ui` serves the viewer on `127.0.0.1` and keeps running until Ctrl+C. Prefer giving the user the command to run in their own terminal (it opens their default browser automatically). Only offer to start it in the background with `--headless` if your shell environment keeps background processes alive after a tool call exits; agents whose shell tool cleans up background processes on exit (such as Sakana Code) cannot host the viewer server themselves.

Read `../runs/first/summary.md` to summarize validation RMSE, held-out test status, and the winning program for the user. To check whether fitted values are physically plausible against published ranges, use the `autosim-find-literature` skill (section 5).
