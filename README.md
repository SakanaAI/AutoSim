<p align="center">
  <img src="docs/assets/banner-light.png#gh-light-mode-only" alt="AutoSim" width="460">
  <img src="docs/assets/banner-dark.png#gh-dark-mode-only" alt="AutoSim" width="460">
</p>

AutoSim discovers executable Python or Julia simulation models from scientific trajectory data. You bring measurements or simulation trajectories and describe the physical question; AutoSim runs an iterative search using your own coding agent (Claude Code, Codex CLI, Gemini CLI, OpenCode, Pi, or Cursor CLI), evaluates every proposed simulator against held-out trajectories in a trusted evaluator, and saves every version, metric, and write-up in a local knowledge base.

```text
trajectory data -> select parent -> agent writes simulator -> held-out evaluation -> repeat
```

You do not need to reformat your data by hand or memorize CLI flags. AutoSim ships bundled **agent skills** (`skills/`) so your coding agent handles installation checks, data packaging, leakage-free splits, and launching runs interactively with you.

## Install

**Requirements:** macOS or Linux, Node.js 22.13+, Python 3.10 to 3.14 (or [uv](https://docs.astral.sh/uv/)), Git, and a coding agent you are logged in to ([Coding agents](#coding-agents)). On Linux, also install `bubblewrap` (`bwrap`).

```sh
git clone https://github.com/SakanaAI/AutoSim && cd AutoSim
npm ci && npm pack
npm install -g ./autosim-*.tgz
autosim setup                 # creates the Python environment and Marimo UI
autosim skills install        # installs AutoSim skills for your coding agent
autosim doctor                # verifies Node, Python, sandbox, and agent
```

`autosim skills install` installs three skills (`autosim-quickstart`, `autosim-prepare-data`, `autosim-search`) into `~/.agents/skills` and any detected agent directory (`~/.claude`, `~/.codex`, `~/.gemini`, `~/.cursor`). Run `autosim skills list` to inspect them or pass `--dir <path>` for a single project. See [docs/install.md](docs/install.md) for custom Python environments, Julia setup, and optional extras.

## Getting started

Open your coding agent in a working folder and tell it what you want to do in plain language. With the installed skills, your agent already knows the data formats, split rules, and CLI commands:

- **Try a built-in example:**
  > *"Verify my AutoSim install with the damped-wave example (or run a 5-iteration search on the `plankton-patches` example) and show me how to open the results UI."*
- **Run on your own dataset:**
  > *"Help me set up AutoSim on my trajectory data in `./my_data/`. Ask me about the variables, units, split, and scientific question, run a 1-iteration sanity check, and let me review the setup before launching a longer search."*

**Or check the install from the shell** (the damped-wave example, about 3 minutes, `--agent` is `claude`, `codex`, `gemini`, `opencode`, `pi` or `cursor`):

```sh
autosim example copy first-run && cd first-run
eval "$(autosim setup --show)"
"$AUTOSIM_EVAL_PYTHON" autosim/tools/stage_damped_wave.py autosim/data
autosim evaluate --app autosim --datasets damped_wave --program autosim/tools/reference_damped_wave.py   # val RMSE about 1.6e-8
autosim run --app autosim --datasets damped_wave --agent claude --iterations 2 --kb ../runs/first/kb.sqlite
```

After two iterations a val RMSE above the persistence baseline is normal; the check shows that the agent, the evaluator and the run bundle (`../runs/first/summary.md`) work.

<details>
<summary>Using an agent without skills support (click to expand)</summary>

Point your coding agent to the bundled skill guides printed by `autosim skills list`, or paste:

```markdown
I have installed AutoSim (`autosim --version`). Run `autosim skills list` to locate the bundled
`SKILL.md` guides (`autosim-quickstart`, `autosim-prepare-data`, `autosim-search`), read the ones
relevant to my request, and walk me interactively through checking the environment, preparing my
data (or running an example), running a 1-iteration sanity check, reviewing the generated files
with me, and launching the full search. Never modify the installed AutoSim package.
```

</details>

## Inspecting results

Every run writes a self-contained bundle beside `kb.sqlite` (`summary.md`, `metrics.json`, `attempts/`, and `analysis-content/`). Launch the interactive browser interface on any finished or running bundle:

```sh
autosim viz ui runs/first          # interactive browser UI (lineage, rollouts, metrics, equations)
autosim viz ui runs/first --edit   # editable Marimo notebook and Python workbench
```

From the terminal, read `runs/first/summary.md` (best version, validation and explicit held-out test status beside persistence, and write-up) or run `autosim simulation best --dataset <id> --kb runs/first`.

## The insight loop

AutoSim works best in short cycles:

1. **Run** 2 or 3 iterations.
2. **Inspect** candidate models, rollouts, equations, and metrics in `autosim viz ui runs/first`.
3. **Refine** the problem's goal, custom metrics, or description (`goals/`, `metrics/`, `descriptions/`) based on what failed or what you want to test next. To steer the search toward a domain metric, name it in the goal criteria; `objective(values)` only picks which version is reported ([Selection objective](docs/applications.md#selection-objective)).
4. **Continue** from the prior versions with `--previous-kb` and a fresh `--kb`. AutoSim picks up your edited description, goal, and metrics, and re-scores earlier versions on CPU when metrics or the goal changed ([Continuing a run](docs/run-options.md#continuing-a-run)):

```sh
autosim run --app my-project/autosim --datasets my_problem \
  --previous-kb runs/first --iterations 3 --kb runs/second/kb.sqlite
```

## Documentation

**Getting started**
- [Install and first run](docs/install.md): prerequisites, Python and Julia environments, skills, troubleshooting
- [Coding agents](docs/coding-agents.md): supported harnesses, model resolution, local models, custom adapters
- [Applications](docs/applications.md): data format, `draft.json`, custom metrics, scientific goals, `ProblemSpec`
- [Glossary](docs/glossary.md): short definitions of terms used in logs, summaries, and docs

**Reference**
- [Run options and settings](docs/run-options.md): all CLI flags, early stops, and `AUTOSIM_*` variables
- [Run bundle](docs/run-bundle.md): files written beside `kb.sqlite`, attempt records, token accounting
- [Analysis content](docs/analysis-content.md): generated math-to-code mappings, parameter tracking, discoveries, and `autosim analyze`
- [Running in steps](docs/steps.md): `autosim init`, `autosim iter`, `autosim evaluate`, exit codes

**Architecture and development**
- [Design](docs/design.md): search loop, reported-version rule, admission tiers, trust boundaries, KB schema
- [Agent prompts](docs/prompts.md): prompt sections and what the search agent can read via the `autosim` shim
- [Exploration measures](docs/exploration-measures.md): lineage, change classification, and fit statistics
- [Run-view protocol](docs/protocols/run-view-v1.md): `autosim viz export` JSON contract
- [CLAUDE.md](CLAUDE.md): contributor guide, tests, and architecture invariants

## How it works

Each search iteration makes up to three calls to your coding agent:

1. **Selection** (from iteration 2 onward): reviews earlier versions and chooses which parent to build on.
2. **Modification:** writes a candidate simulator (`rollout()`, plus optional `fit(train)`), which AutoSim evaluates on hidden validation trajectories.
3. **Write-up:** records what changed and what the evaluation showed.

Every program that runs and returns the expected shape is stored in the local SQLite knowledge base so later iterations can branch from any earlier idea. At the end of each dataset, AutoSim evaluates the best reported version on the held-out test split and records its status (`scored_fitted`, `scored_unfitted`, `failed`, or `not_run`).

## Coding agents

AutoSim brings no built-in LLM. It invokes an installed coding agent you have already authenticated: **Claude Code** (`claude`), **Codex CLI** (`codex`), **Gemini CLI** (`gemini`), **OpenCode** (`opencode`), **Pi** (`pi`), **Cursor CLI** (`cursor`), or a local model via Ollama or vLLM. Name the agent explicitly with `--agent <harness>[:<model>][@<effort>]` (for example `--agent claude:claude-opus-5-5@high` or `--agent codex:gpt-5.5`), save it in `agent.yaml`, or let AutoSim inherit the coding agent session that launched it. Expect up to 3 agent calls per iteration: on real datasets with Claude Opus 5.5 at effort `high`, each iteration uses about 1.3 to 1.8 M tokens (about 90% cached) and takes 10 to 15 minutes. Start with 2 or 3 iterations per run and check subscription usage limits (`/usage` in Claude Code, `/status` in Codex CLI); see [docs/coding-agents.md](docs/coding-agents.md) for setup, cost notes, and custom adapters.

## Safety

- **Agent permissions and target isolation:** AutoSim runs your coding agent with approval prompts disabled. Preventing the coding agent from reading held-out data files requires Linux with `bubblewrap` and storing data inside hidden application roots (the application directory, its Git repository, and declared `data_root` paths) or listing extra paths in `AUTOSIM_SANDBOX_HIDE`. Under Linux `bubblewrap`, those data roots, scratch space, and run-bundle state files are blanked while the agent retains network access for the model provider and normal host read/write outside hidden paths. On macOS there is no agent sandbox: the agent runs with your full user account permissions. Run AutoSim under a dedicated user account or inside a Linux VM/container with `bubblewrap`.
- **Candidate isolation:** Candidate programs are untrusted code. On Linux with `bubblewrap`, they run without network or data-file access. On macOS, Python candidates run under an in-process audit guard (useful for local checks, without OS isolation), and Julia candidates are refused.
- **Run boundaries and secrets:** AutoSim refuses to overwrite an existing run directory. Agents receive a reduced environment containing only required provider credentials (plus any names listed under `secret_env` in `agent.yaml`), secret values are redacted from logs, and candidates containing credentials are rejected.

## License

Apache License 2.0 ([LICENSE](LICENSE)). For local development and running the test suite, see [CLAUDE.md](CLAUDE.md).
