<p align="center">
  <img src="docs/assets/banner-light.png#gh-light-mode-only" alt="AutoSim" width="460">
  <img src="docs/assets/banner-dark.png#gh-dark-mode-only" alt="AutoSim" width="460">
</p>

AutoSim discovers executable Python or Julia simulation models from scientific trajectory data. You bring measurements or simulation trajectories and describe the physical question; AutoSim runs an iterative search using your own coding agent (Claude Code, Codex CLI, Gemini CLI, OpenCode, Pi, or Cursor CLI), evaluates every proposed simulator against held-out trajectories in a trusted evaluator, and saves every version, metric, and write-up in a local knowledge base.

```text
trajectory data -> select parent -> agent writes simulator -> held-out evaluation -> repeat
```

You do not need to reformat your data by hand or memorize CLI flags. AutoSim ships bundled **agent skills** (`skills/`) so your coding agent handles installation checks, data packaging, leakage-free splits, and launching runs interactively with you. The skills ask before they act: before any run, your agent shows you a launch summary (dataset, splits, metrics, agent, model and effort, iterations, expected time and tokens) and waits for your approval, and when an AutoSim command fails, it shows you the error and the fix it names and waits. Terms such as version, KB, rollout and fit hook are explained in the [Glossary](docs/glossary.md).

## Install

**Requirements:** macOS or Linux, Node.js 22.13+, Python 3.10 to 3.14 (or [uv](https://docs.astral.sh/uv/)), Git, and a coding agent you are logged in to ([Coding agents](#coding-agents)). On Linux, also install `bubblewrap` (`bwrap`).

```sh
git clone https://github.com/SakanaAI/AutoSim && cd AutoSim
npm ci && npm pack
npm install -g ./autosim-*.tgz
autosim setup                 # creates the Python environment
autosim skills install        # installs AutoSim skills for your coding agent
autosim doctor --agent claude  # verifies Node, Python, sandbox, and that the agent is logged in (one short call)
```

`autosim skills install` installs four skills (`autosim-quickstart`, `autosim-prepare-data`, `autosim-search`, `autosim-find-literature`). In a terminal it asks whether to install them for every project (your home directory: `~/.agents/skills` and each detected agent directory, `~/.claude`, `~/.codex`, `~/.gemini`, `~/.cursor`) or for this project only, and for which agents; `--project` installs without asking into the top level of the Git repository that holds the current directory (which can be a parent directory), else into the current directory; add `--dry-run` to print the directories first. Run `autosim skills list` to inspect them. Name the agent you use in `autosim doctor --agent <spec>`: doctor then makes one short call to check the login, and every `fail` or `warn` line has a `fix:` line under it. See [docs/install.md](docs/install.md) for custom Python environments, Julia setup, and optional extras.

### Desktop app plugin (Claude Desktop and Codex)

This repository also acts as a plugin marketplace bundling the same four skills for Claude Desktop (Code tab), Claude Code, and Codex Desktop / Codex CLI:

- **Claude Desktop / Claude Code:** In Claude Desktop open **Customize > Plugins > Add marketplace**, enter `SakanaAI/AutoSim`, and install `autosim`, or run inside Claude Code:
  ```sh
  /plugin install autosim --marketplace SakanaAI/AutoSim
  ```
- **Codex Desktop / Codex CLI:** Register the marketplace and install the plugin, then restart the Codex desktop app:
  ```sh
  codex plugin marketplace add SakanaAI/AutoSim --ref main
  codex plugin add autosim@sakana-autosim
  ```

Installing the plugin adds AutoSim's skills to your desktop app. The `autosim` CLI and Python environment still run locally on your machine; if `autosim` is not installed yet, the `autosim-quickstart` skill walks you through installing it.

## Getting started

Open your coding agent in a dedicated project folder for AutoSim and tell it what you want to do in plain language. With the installed skills, your agent already knows the data formats, split rules, and CLI commands:

- **Try a built-in example:**
  > *"Verify my AutoSim install with the damped-wave example (or run a 5-iteration search on the `plankton-patches` example) and show me how to open the results UI."*
- **Run on your own dataset:**
  > *"Help me set up AutoSim on my trajectory data in `./my_data/`. Check whether my task fits AutoSim, ask me about the variables, units, split, metrics, and scientific question, and show me the launch summary before a 1-iteration sanity check. Let me review the setup before launching a longer search."*
- **Find reference papers and public datasets** (skill `autosim-find-literature`; it asks before any download and starts no run):
  > *"Here is the problem description of my run, my question and my hypothesis. Find papers with the physical parameter ranges, canonical models and conservation laws of this process, and public datasets that fit AutoSim. Cite every source, mark what you could not verify, and tell me how to add the findings to my problem description."*

**Desktop apps** (the Claude desktop app, the Codex app, Pi): open or create a project folder in the app before your first prompt. Without one, some apps write files into their own default folder (for example `Documents/Codex/`), away from your data and your runs.

**Or check the install from the shell** (the damped-wave example, about 3 minutes, `--agent` is `claude`, `codex`, `gemini`, `opencode`, `pi` or `cursor`):

```sh
autosim example copy first-run --stage && cd first-run
autosim evaluate --app autosim --datasets damped_wave --program autosim/tools/reference_damped_wave.py
autosim run --app autosim --datasets damped_wave --agent claude --iterations 2 --kb ../runs/first/kb.sqlite
```

`evaluate` prints the evaluation as JSON; for the exact reference program its `valRmse` key reads about 1.6e-8. After two iterations a val RMSE above the persistence baseline is normal; the check shows that the agent, the evaluator and the run bundle (`../runs/first/summary.md`) work.

<details>
<summary>Using an agent without skills support (click to expand)</summary>

Point your coding agent to the bundled skill guides printed by `autosim skills list`, or paste:

```markdown
I have installed AutoSim (`autosim --version`). Run `autosim skills list` to locate the bundled
`SKILL.md` guides (`autosim-quickstart`, `autosim-prepare-data`, `autosim-search`,
`autosim-find-literature`), read the ones relevant to my request, and walk me interactively through
checking the environment, preparing my data (or running an example), running a 1-iteration sanity
check, reviewing the generated files with me, and launching the full search. Before any
`autosim run`, show me the launch summary of the `autosim-search` skill and wait for my approval.
When a command fails, show me the error and stop. Never modify the installed AutoSim package.
```

</details>

## Metrics and views

AutoSim scores every version by its validation RMSE beside the persistence baseline (the last input frame repeated). It does not ask you for other metrics during a run. The `autosim-prepare-data` skill asks how you judge a good prediction and proposes custom metrics, each with a direction and a threshold, while it sets up your problem; you can also write them yourself in `metrics/<id>.py` ([Custom metrics](docs/applications.md#custom-metrics-and-penalties)). The agent sees every metric value in all three calls of an iteration. To steer the search toward a metric, name it in the goal criteria; `objective(values)` only picks which version is reported ([Selection objective](docs/applications.md#selection-objective)). `autosim run` checks the metric files and the view files before every run and stops with the file, the function and the fix when one fails ([Check before each run](docs/applications.md#check-before-each-run)).

**Oscillating or cyclic data:** RMSE alone rewards a flat prediction near the mean. A forecast with the right period and amplitude but a phase error above 60 degrees scores worse than a flat line, so a search ranked by RMSE alone can settle on flat programs. Add a metric for the oscillation (amplitude ratio, dominant period, phase error, or correlation over the horizon) and name it in the goal criteria.

**Custom plots and animations:** a phase portrait, a transect, a spectrum or another plot of each version is a view: a Python function in `views/<id>.py` of the application directory, beside the metrics code. AutoSim checks the views before the run, runs them for every admitted version, and writes the files to `views/` of the run directory; `autosim viz views <run dir>` draws them again after you edit a view ([Views](docs/views.md)).

## Inspecting results

Every run writes a self-contained bundle beside `kb.sqlite` (`summary.md`, `metrics.json`, `attempts/`, `analysis-content/`, and `views/` when the application defines views). Open the viewer on any finished or running bundle:

```sh
autosim viz ui runs/first          # the viewer in your browser: versions, rollouts, metrics, equations, code
```

The viewer is served on `127.0.0.1` and follows a run that is still going: new versions appear without a reload, and the status control shows the step, the error and its fix. Notes you attach to the page with **Annotate** stay in the browser and copy out as Markdown for your coding agent ([Viewer](docs/viewer.md)).

While a run works, the terminal prints each step (selecting a parent, writing the candidate model, evaluating the simulation, writing the analysis) with its time and tokens, a heartbeat line while a step runs (every 30 s in a terminal, every 120 s in a log file), and the cause of a failed step, also with `--quiet`. After each iteration it prints the agent time against the evaluation time, the tokens of the iteration and of the run so far, the problem's metrics, and the selection score. `status.json` in the run directory holds the live status, the error that stopped a run, and its fix ([Run progress and `status.json`](docs/run-status.md)). `summary.md` and the text at the end of a run show the table of the problem's metrics and the selection score.

From the terminal, read `runs/first/summary.md` (best version, validation and explicit held-out test status beside persistence, and write-up) or run `autosim simulation best --dataset <id> --kb runs/first`.

## When a run stops on an error

AutoSim stops a run at the first error that every later iteration would repeat:

| Exit code | Cause |
|---|---|
| `26` | The agent cannot authenticate with its provider (HTTP 401 or 403, an expired login, an invalid API key, a missing credential variable), the agent CLI or its provider does not know the model (HTTP 404, model not found), or the agent CLI is missing, cannot be executed, or exits with an error on every attempt of a call. |
| `75` | The provider refuses a call for a usage limit. |
| `25` | Two iterations in a row end with a failed agent call or metric-worker call. |
| `23` | The evaluator cannot evaluate: a full disk, data the dataset's access code cannot read, a Python environment that does not import, a metric worker that fails at start-up, or three iterations in a row that the evaluator could not run. |
| `24` | Five iterations in a row are rejected for the same reason before evaluation (stalled search). |
| `1` | The application code fails its check before the run (metric files, objective, views), before the KB or the run bundle is written; or a command or option error. The check runs at the start of `autosim run` and `autosim init` (not `autosim iter`), for the datasets of an application loaded with `--app`, and only with the Python evaluator (`--eval subprocess`, the default). |

`autosim analyze` (analysis content written after a run) stops at the first agent call with the cause of exit `26` or `75` and exits with that code; it exits `4` when a mapping, the run summary or the plain summary could not be written.

A candidate program that crashes, returns NaN, or fails a check is a search result, and the run goes on; the progress line of each iteration prints why its candidate was rejected. A stop prints an `[error]` block on stderr:

```text
[error] the agent could not authenticate with its provider (generation call, dataset my_data, iteration 3)
[error] message: Failed to authenticate. API Error: 401 OAuth access token has expired. Re-authenticate to continue
[error] fix: log in again with `claude auth login` (or start `claude` and type /login), or set ANTHROPIC_API_KEY, then continue with: autosim run --app my_app --datasets my_data --agent claude --iterations 5 --kb runs/first-2/kb.sqlite --previous-kb runs/first/kb.sqlite
[error] the run stopped with exit code 26; the unfinished iteration is not recorded, and the command of the fix runs it again
```

The first line says what failed and where (call, dataset, iteration). `message` is the text of the provider, the agent CLI or the evaluator, unchanged. `fix` is the action to take, with the exact command where one exists (`claude auth login`, `codex login`, `opencode auth login`, `agent login` for Cursor, or the provider's API key variable). For exit 25, 26 or 75 the fix ends with the command to type next, and the last log line repeats it. The run directory holds the same facts in `metrics.json` (`error`), `status.json` (`lastError`) and `summary.md` (section "Why the run stopped"). For exit 1 from the check before the run, the block lists each problem with its file, function, cause and fix ([example](docs/applications.md#check-before-each-run)).

After you fix the cause of exit 25, 26 or 75, run the command printed on the last log line. For `autosim run`, it repeats your arguments with `--kb` in a directory that does not exist yet (`runs/first-2/kb.sqlite` for `runs/first/kb.sqlite`):

- when the run recorded a version of its datasets, the command adds `--previous-kb <run directory>/kb.sqlite` and continues from those versions (`continue with: autosim run ...`);
- when the run recorded no version (a stop in the first iteration of a new run), it is the same command in a new directory, because a continuation from a KB without a version is refused.

For a run in steps, the command is `autosim iter --kb <kb>`. After an agent failure or a usage limit, the unfinished iteration is not recorded, and the command runs it again; after failed agent calls, the failed iterations stay recorded. After exit 1, 23 or 24, correct the cause and start the run again.

A start that fails before it writes `run.json` (a failed application check, a refused `--previous-kb`) removes the files it wrote in the run directory, and the directory when the start created it, so the same command runs again after the fix. Such a start writes no `status.json`; its `[error]` lines are on stderr only.

Each agent call has a time budget of `AUTOSIM_AGENT_BUDGET_SECONDS` seconds (default 900). Inside a call, one attempt stops after 720 seconds, or after 420 seconds without output; a larger budget raises the attempt limit by the difference and the output limit in proportion (1200 gives 1020 seconds per attempt and 560 seconds without output; 1800 gives 1620 and 840). When an attempt is stopped, the message names the variable, the value used, and lowering reasoning effort, for example `raise AUTOSIM_AGENT_BUDGET_SECONDS (default 900 s) to give each agent call more time, or lower the agent's reasoning effort (for example @high or @medium)`.

## The insight loop

While you set up a problem, work in short cycles:

1. **Run** 2 or 3 iterations.
2. **Inspect** candidate models, rollouts, equations, and metrics in `autosim viz ui runs/first`.
3. **Refine** the problem's goal, custom metrics, or description (`goals/`, `metrics/`, `descriptions/`) based on what failed or what you want to test next. To steer the search toward a domain metric, name it in the goal criteria; `objective(values)` only picks which version is reported ([Selection objective](docs/applications.md#selection-objective)).
4. **Continue** from the prior versions with `--previous-kb` and a fresh `--kb`. AutoSim picks up your edited description, goal, and metrics, and re-scores earlier versions on CPU when metrics or the goal changed ([Continuing a run](docs/run-options.md#continuing-a-run)):

```sh
autosim run --app my-project/autosim --datasets my_problem \
  --previous-kb runs/first --iterations 3 --kb runs/second/kb.sqlite
```

Once the setup and the metrics behave as you expect (the persistence baseline, the custom metric values, and the first candidates look right), longer searches are fine: run 10 or more iterations in one run, or continue the last run with `--previous-kb`. A change of the data itself (data file, split, windows, or fields) needs a new run without `--previous-kb`.

## Documentation

**Getting started**
- [Install and first run](docs/install.md): prerequisites, Python and Julia environments, skills, troubleshooting
- [Coding agents](docs/coding-agents.md): supported harnesses, model resolution, local models, custom adapters
- [Applications](docs/applications.md): data format, `draft.json`, custom metrics, scientific goals, `ProblemSpec`
- [Glossary](docs/glossary.md): short definitions of terms used in logs, summaries, and docs
- [Sandbox](docs/sandbox.md): what the coding agent and candidate programs can read on Linux and macOS
- [Views](docs/views.md): your own plots and animations of each version
- [Viewer](docs/viewer.md): `autosim viz ui`, the results page that follows a run, annotations for your coding agent

**Reference**
- [Run options and settings](docs/run-options.md): all CLI flags, early stops, and `AUTOSIM_*` variables
- [Run progress and `status.json`](docs/run-status.md): terminal steps, heartbeat, time and tokens, and the live status file
- [Run bundle](docs/run-bundle.md): files written beside `kb.sqlite`, attempt records, token accounting
- [Analysis content](docs/analysis-content.md): generated math-to-code mappings, parameter tracking, discoveries, and `autosim analyze`
- [Running in steps](docs/steps.md): `autosim init`, `autosim iter`, `autosim evaluate`, exit codes

**Architecture and development**
- [Design](docs/design.md): search loop, reported-version rule, admission tiers, trust boundaries, KB schema
- [Agent prompts](docs/prompts.md): prompt sections and what the search agent can read via the `autosim` shim
- [Exploration measures](docs/exploration-measures.md): lineage, change classification, and fit statistics
- [Viewer data](docs/protocols/viewer-data.md): the files `autosim viz export` writes for the results page, and the source of each field
- [CLAUDE.md](CLAUDE.md): contributor guide, tests, and architecture invariants

## How it works

Each search iteration makes up to three calls to your coding agent:

1. **Selection** (from iteration 2 onward): reviews earlier versions and chooses which parent to build on.
2. **Modification** (the generation call): writes a candidate simulator (`rollout()`, plus optional `fit(train)`), which AutoSim evaluates on hidden validation trajectories.
3. **Write-up:** records what changed and what the evaluation showed.

Every program that runs and returns the expected shape is stored in the local SQLite knowledge base so later iterations can branch from any earlier idea. At the end of each dataset, AutoSim evaluates the best reported version on the held-out test split and records its status (`scored_fitted`, `scored_unfitted`, `failed`, or `not_run`).

## Coding agents

AutoSim brings no built-in LLM. It invokes an installed coding agent you have already authenticated. Check which agents are on your `PATH`:

```sh
which claude codex gemini opencode pi
```

Supported agents: **Claude Code** (`claude`), **Codex CLI** (`codex`), **Gemini CLI** (`gemini`), **OpenCode** (`opencode`), **Pi** (`pi`), **Cursor CLI** (`cursor`, installed as `agent`), or a local model via Ollama or vLLM. Name the agent explicitly with `--agent <harness>[:<model>][@<effort>]` (for example `--agent claude:claude-opus-5-5@high` or `--agent codex:gpt-5.5`), save it in `agent.yaml`, or let AutoSim inherit the coding agent session that launched it. Model names are those the agent's own `--model` flag accepts; effort is `low`, `medium`, `high`, or `xhigh`.

Choose the model and effort by the difficulty of the task:

| Task | Examples | Model and effort |
|---|---|---|
| Small systems | 0D time series, ODEs, rigid-body or robot dynamics with a few fields | a fast model at effort `low` or `medium` (for example `--agent claude:sonnet@medium`) |
| Fields on grids | PDEs on 1D to 3D grids, several coupled fields, sub-stepped solvers | the strongest model of your agent at effort `high` or `xhigh` (for example `--agent claude:claude-opus-5-5@high`) |

A faster model takes less time and fewer tokens per iteration, and a fast model at low effort is enough to check a new setup. Expect up to 3 agent calls per iteration: on real datasets with Claude Opus 5.5 at effort `high`, each iteration uses about 1.3 to 1.8 M tokens (about 90% cached) and takes 10 to 15 minutes. Start with 2 or 3 iterations per run while you set up a problem, and check subscription usage limits (`/usage` in Claude Code, `/status` in Codex CLI); see [docs/coding-agents.md](docs/coding-agents.md) for setup, cost notes, and custom adapters.

## Safety

- **Agent permissions and target isolation:** AutoSim runs your coding agent with approval prompts disabled. On Linux with `bubblewrap`, each agent call runs with the application directory, its Git repository, its declared data roots, the folders listed in `AUTOSIM_SANDBOX_HIDE`, scratch space, and run-bundle state files hidden. The agent keeps network access for the model provider and read/write access to every other path, so a copy of your data outside those folders stays readable unless you list its folder in `AUTOSIM_SANDBOX_HIDE`. On macOS there is no agent sandbox: the agent runs with your user account's permissions and can read your validation and test data. Run AutoSim under a dedicated user account or inside a Linux VM or container with `bubblewrap`.
- **Candidate isolation:** Candidate programs are untrusted code. On every platform a candidate receives only the input arrays, never the validation or test targets. On Linux with `bubblewrap`, candidates run without network, on a read-only filesystem, with the application directory, its repository, and its data roots hidden. On macOS, Python candidates run under an in-process guard that blocks Python-level reads of those folders, network connections, and subprocesses (reads from compiled code bypass it), and Julia candidates are refused. Details and common questions: [Sandbox](docs/sandbox.md).
- **Run boundaries and secrets:** AutoSim refuses to overwrite an existing run directory. Agents receive a reduced environment containing only required provider credentials (plus any names listed under `secret_env` in `agent.yaml`), secret values are redacted from logs, and candidates containing credentials are rejected.

## License

Apache License 2.0 ([LICENSE](LICENSE)). For local development and running the test suite, see [CLAUDE.md](CLAUDE.md).
