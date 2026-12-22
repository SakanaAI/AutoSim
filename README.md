<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/banner-light.png">
    <img src="docs/assets/banner-light.png" alt="AutoSim" width="460">
  </picture>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.11280"><img src="https://img.shields.io/badge/arXiv-2612.11280-b31b1b.svg" alt="arXiv"></a>
  <a href="https://arxiv.org/pdf/2612.11280"><img src="https://img.shields.io/badge/Paper-PDF-red.svg" alt="Paper PDF"></a>
  <a href="https://www.npmjs.com/package/@sakana-ai/autosim"><img src="https://img.shields.io/npm/v/%40sakana-ai%2Fautosim.svg" alt="npm"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License: Apache 2.0"></a>
</p>

# Agents that write simulators from data

Give AutoSim observations or trajectories of a physical system and a question about it. Your coding agent writes an executable program and revises it using feedback from AutoSim’s evaluator. The result is source code you can read, run, and edit, alongside the predictions and scores for each version.

[Interactive blog](https://pub.sakana.ai/autosim/) · [Live viewer demo](https://sakanaai.github.io/AutoSim/) · [Quickstart](#getting-started) · [Contributing](#contributing) · [Citation](#citation) · [Contact](https://docs.google.com/forms/d/e/1FAIpQLSf7ZDfvOMcC9dS-QXYpv9DTA8qeGrtswziTUQYJvyiR_8l6iA/viewform)

![Observed and simulated trajectories side by side, followed by the search history and the Gray–Scott equations paired with their Python implementation.](docs/assets/autosim-overview.gif)

## How it works

We call this **programmatic regression**. AutoSim searches over complete programs, so the agent can revise the equations, boundary conditions, numerical method, and fitted parameters together. In the paper, AutoSim achieved the lowest median error at the final prediction step on 9 of 20 physical datasets among the eight methods compared, counting ties.

1. **Propose a model.** The agent writes a Python (or Julia) prediction function from the data description, and can also write a `fit` function to estimate parameters from training data.
2. **Evaluate its predictions.** AutoSim computes scores on both the training data and held-out validation data, and compares validation predictions against simple reference baselines.
3. **Revise and inspect.** The agent records what changed and can build on an earlier version. AutoSim saves the programs, scores, and analyses in a local SQLite knowledge base. At the end of the search, the evaluator tests the selected version on a separate test split.

## Install

Use macOS or Linux with Git, Node.js 22.13 or newer (including npm), and either [uv](https://docs.astral.sh/uv/) or Python 3.10–3.14. On Linux, install `bubblewrap` (`bwrap`). The local evaluation check below runs without a model account. To search for new programs, you’ll also need an authenticated [coding agent](#coding-agents).

Install the CLI from npm and create the Python environment:

```sh
npm install -g @sakana-ai/autosim
autosim --version
autosim setup
autosim doctor
```

`autosim setup` creates the Python environment for the evaluator. If a check fails, `autosim doctor` prints a `fix:` line. See the [installation guide](docs/install.md) for building from source, install locations, npm permissions, optional scientific libraries, Julia support, and the Linux devcontainer.

### Editor plugins

Install the bundled AutoSim skills (`autosim-quickstart`, `autosim-prepare-data`, `autosim-search`, `autosim-find-literature`) directly from this repository or via `autosim skills install`:

- **Claude Code / Claude Desktop:** `/plugin install autosim --marketplace SakanaAI/AutoSim`
- **Codex CLI / Codex Desktop:** `codex plugin marketplace add SakanaAI/AutoSim --ref main && codex plugin add autosim@sakana-autosim`
- **Sakana Code Desktop / CLI:** `autosim skills install --target sakana` (or `autosim skills install`, which installs into `~/.sakana/skills/` and `~/.agents/skills/` for both Sakana Code Desktop and `sakana` CLI), then open your project folder in Sakana Code Desktop or run `sakana` in the folder
- **Other agents or local copies:** `autosim skills install`

The plugin or skills install copies the skills only; install the `autosim` CLI (`npm install -g @sakana-ai/autosim`) and Python environment (`autosim setup`) separately.

## Getting started

### Check the evaluator on a damped wave

From a fresh working directory, create an example project. The example generates a small synthetic dataset locally and runs without a model account.

```sh
autosim example copy first-run --stage
cd first-run
autosim evaluate --app autosim --datasets damped_wave --program autosim/tools/reference_damped_wave.py
```

Look for `"scored": true` and `evaluation.valRmse` near `1.6e-8` in the JSON output. That is the error of the supplied reference simulator, confirming that the local setup works.

### Search with your coding agent

Stay in `first-run`. The example below uses Claude Code. Replace `claude` in both commands with your authenticated agent. The first command makes one short provider call to verify login. The search uses your agent’s model and quota.

**Before running a live agent**, choose an environment appropriate for your data. AutoSim invokes agents with approval prompts disabled. On macOS the agent has your account’s file permissions. Linux with working `bubblewrap` isolates the application and its declared data roots. See [sandbox scope and limitations](docs/sandbox.md).

```sh
autosim doctor --agent claude
autosim run --app autosim --datasets damped_wave --agent claude --iterations 2 --kb ../runs/first/kb.sqlite
autosim viz ui ../runs/first
```

Two iterations are enough to inspect the workflow. Open the local URL printed by `autosim viz ui` to compare predictions with the data and inspect each program (press Ctrl-C to stop the viewer). Read `../runs/first/summary.md` for the selected program, validation metrics, and held-out test status. Use a fresh directory for each run.

### Bring your own data

AutoSim supports two protocols depending on whether your system evolves step by step in time or maps inputs directly to outputs:

- **`rollout` (time-ordered trajectories, default):** Use this when your data consists of sequential time series or 1D, 2D, or 3D grid trajectories with a constant time step `dt`. The model steps forward in time from an initial observation window and is scored against persistence and homogenizer baselines (`damped-wave`, `plankton-patches`, `turbulent-radiative-layer-2d`).
- **`predict` (paired input-output examples):** Use this for non-autoregressive regression without a time rollout, such as tabular measurements, constitutive laws, steady-state transfer functions, or spatial boundary-value maps stored in `.npz` or `.csv`. The model defines `predict(x)` (with optional `fit(train)`) and is scored against the `train_mean` baseline. To try a minimal starter first, run `autosim example copy oscillator --example driven-oscillator --stage` (see [examples/driven-oscillator/](examples/driven-oscillator/README.md)).

For both protocols, when subprocess evaluation runs, AutoSim mounts a read-only `./train_data/` workspace (`train_samples.npz`, `metadata.json`, `load_train.py`, and `eval_train.py`) into the agent's working directory so the agent can inspect training samples and verify candidate scripts locally while validation and test splits remain strictly held out.

Start in a dedicated project folder with your dataset. Describe what the variables measure, their units (and sampling interval for trajectories), what inputs will be known at prediction time, and which physical behavior matters to you. Reserve independent trajectories or groups for validation and testing.

For a guided setup, run `autosim skills install` in a terminal and choose your agent and installation scope. Then open the project folder in your agent and ask:

> Help me model the data in ./my_data. Ask me about the physical question, choose between rollout and predict, propose a train/validation/test split and a metric, and show me the setup before launching a smoke search.

The bundled skills cover installation, data preparation, search, and literature. You can also [prepare an application from the shell](docs/applications.md).

## Inspecting results

The viewer follows a running search or opens a finished one. Browse the [live static viewer demo](https://sakanaai.github.io/AutoSim/) (`gray-scott` and `plankton-patches`) to inspect rollouts, equations, and math-to-code mappings in your browser without installing AutoSim. Select a version to compare rollout, residual, metrics, and code. Math-to-code mappings, when available, connect terms in a model with their implementation. From `first-run`, inspect the run from the terminal with:

```sh
autosim simulation best --dataset damped_wave --kb ../runs/first
```

To see how a simulator evolved, compare a version with its parent. The [viewer guide](docs/viewer.md) covers plots and annotations. The [run bundle reference](docs/run-bundle.md) describes the saved programs, scores, and test status.

## Metrics and views

Validation RMSE measures prediction error. Decide what else matters for your system. For an oscillating signal, a flat prediction can score well on RMSE while missing every oscillation. Comparing the predicted period and amplitude can reveal that failure.

Define a [custom metric](docs/applications.md#custom-metrics-and-penalties) in `metrics/` and name it in your goal criteria to steer the agent. The [selection objective](docs/applications.md#selection-objective) chooses which version AutoSim reports. Add a [view](docs/views.md) to compare a spectrum, phase portrait, or other domain-specific plot across versions.

## The insight loop

After a short search, inspect a failed prediction, revise the goal or metrics, and continue from the saved versions using `--previous-kb` and a fresh `--kb`. If you change the underlying data, split, or fields, start a new run. See [continuing a run](docs/run-options.md#continuing-a-run).

## When a run stops on an error

Read the final `[error]` and `fix:` lines. For authentication, quota, or repeated agent failures, AutoSim prints the command to run after you fix the cause. A candidate that fails an evaluation is recorded as a search outcome. See [exit codes](docs/steps.md#exit-codes), [run progress](docs/run-status.md), and [continuation rules](docs/run-options.md#continuing-a-run).

## Coding agents

AutoSim supports Claude Code (`claude`), Codex CLI (`codex`), Gemini CLI (`gemini`), OpenCode (`opencode`), Pi (`pi`), Cursor CLI (`cursor`, installed as `agent`), Antigravity (`antigravity`, installed as `agy`), and Sakana Code (`sakana`). Use `--agent` to choose a harness, optionally with a model and reasoning effort accepted by that harness. One iteration makes up to 3 agent calls. Measured per iteration: about 0.7 to 0.9 M tokens with Codex CLI and `gpt-6.2-astra`, 1.2 to 1.8 M with `gpt-6.2-sol`, and 1.3 to 1.8 M with Claude Opus 5.5 at effort `high`, most of it cached input. With Codex, the reasoning effort changed these counts little. Start with a cheaper model at effort `low` and move to a stronger model or a higher effort when the search stops improving. Optional video mode (`--analysis-media video`) is off by default (`none`) because video tool calls add extra turns and tokens; use it only with video-capable models on runs where visual rollout inspection is needed ([run options](docs/run-options.md#video-analysis-mode-opt-in)). The [coding agent guide](docs/coding-agents.md) covers authentication, local models, custom adapters, and usage costs.

## Safety

On Linux with working `bubblewrap`, candidates run with a read-only filesystem, no network, and hidden application and data directories. The coding agent keeps provider network access, receives only the staged `./train_data/` training split mounted read-only (while validation and test data roots stay hidden), and can access host files outside the hidden directories. On macOS, Python candidates use a weaker in-process guard, and Julia candidates require Linux with `bubblewrap`. See the [sandbox guide](docs/sandbox.md) before running searches on sensitive data.

## Contributing

Bug reports, clearer examples, domain-specific metrics, and code contributions are welcome.

- **Report a problem.** [Open an issue](https://github.com/SakanaAI/AutoSim/issues) with your AutoSim version, operating system, exact command, expected result, and the error you saw. A small synthetic example is ideal for reproducing a data or evaluator issue.
- **Propose a change.** Fork the repository, create a branch from `main`, and keep the change focused. For a new scientific example, describe the data source and license, the train/validation/test split, and how to interpret the baseline.
- **Check your change.** From your checkout, run `npm ci`, `npm run build`, and `npm run typecheck`. For changes to the evaluator or search loop, set up the test dependencies and run the relevant suites using the [developer guide](CLAUDE.md#commands).
- **Open a pull request** against `main`. Explain what changed, how you verified it, and link any related issue. Include a before-and-after example for changes to evaluator output or the viewer.

## Citation

If you use AutoSim or build on this work, please cite the preprint *Programmatic Discovery of Physical Dynamics*:

```bibtex
@misc{wilson2026programmaticdiscoveryphysicaldynamics,
      title={Programmatic Discovery of Physical Dynamics}, 
      author={Dennis G. Wilson and Robert Tjarko Lange and Aravinth Kulanthaivelu and Stefania Druga},
      year={2026},
      eprint={2612.11280},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2612.11280}, 
}
```

## Documentation

- [Install and first run](docs/install.md), [applications and datasets](docs/applications.md), [glossary](docs/glossary.md)
- [Run options](docs/run-options.md), [running in steps](docs/steps.md), [run bundle](docs/run-bundle.md)
- [Analysis and math-to-code mappings](docs/analysis-content.md), [exploration measures](docs/exploration-measures.md), [viewer data format](docs/protocols/viewer-data.md)
- [System design](docs/design.md), [agent prompts](docs/prompts.md), [developer guide](CLAUDE.md)

## License

AutoSim is distributed under the [Apache License 2.0](LICENSE).
