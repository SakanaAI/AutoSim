# Installing and first run

This guide takes you from a fresh machine to your first AutoSim run. It assumes no prior experience with AutoSim or coding agents.

## What gets installed where

| Component | Purpose | Location |
|---|---|---|
| AutoSim | `autosim` CLI (TypeScript), Python data plane (evaluator, metrics, rendering), the viewer page (`viewer/`), and bundled Agent Skills (`skills/`) | npm global prefix (for example `/usr/local/lib/node_modules/@sakana-ai/autosim`) |
| Agent skills | Guides installed by `autosim skills install` (`autosim-quickstart`, `autosim-prepare-data`, `autosim-search`, `autosim-find-literature`) | `~/.agents/skills/` and detected `~/.claude/skills/`, `~/.codex/skills/`, `~/.gemini/skills/`, `~/.cursor/skills/`, `~/.sakana/skills/` |
| Python environment | Core numerical and visualization libraries (`py/requirements.txt`), created by `autosim setup` | `~/.cache/autosim/python` (or `$XDG_CACHE_HOME/autosim/python`) |
| Setup record | Records the interpreter path for all subsequent commands | `~/.config/autosim/python.json` (or `$XDG_CONFIG_HOME/autosim/python.json`) |
| Temporary scratch | Split caches, per-eval scratch arrays, and agent working directories | `$TMPDIR` (override eval scratch with `AUTOSIM_EVAL_SCRATCH_DIR`) |
| Your application | Your data, loaders, descriptions, and metrics (in your own Git repo) | A directory you choose (for example `~/my-project/autosim`) |
| Runs | Knowledge base (`kb.sqlite`), summaries, attempts, and rollouts | A fresh directory per run, outside your application repo (for example `~/runs/first`) |
| Coding agent | External CLI that writes candidate code (such as Claude Code or Codex CLI) | Installed and authenticated by you; invoked by AutoSim through `@roberttlange/headless` |

The installed AutoSim package is never modified after installation.

## 1. Prerequisites

| Requirement | Check | Notes |
|---|---|---|
| macOS or Linux | | |
| Node.js 22.13+ (with npm) | `node --version` | Install LTS from <https://nodejs.org> or via `nvm` (`nvm install 22 && nvm use 22`); on an older Node, `autosim` stops at start and prints this command |
| Python 3.10 to 3.14, or `uv` | `python3 --version`, `uv --version` | [uv](https://docs.astral.sh/uv/) is recommended; it downloads Python 3.12 automatically |
| Git | `git --version` | System package manager |
| A coding agent | `autosim doctor` (step 5) | See [docs/coding-agents.md](coding-agents.md) for install and login steps |
| Linux: `bubblewrap` | `bwrap --version` | Recommended: `sudo apt install bubblewrap` or `sudo dnf install bubblewrap` |

**Sandbox note** ([sandbox scope](sandbox.md)): On Linux with `bubblewrap`, candidate programs run read-only with no network and with the application and data roots hidden, and the agent cannot read files inside hidden application roots, `AUTOSIM_SANDBOX_HIDE`, scratch caches, or run state (while keeping network access and host read/write outside those hidden paths). Without `bubblewrap` (always on macOS), Python candidates use a weaker in-process audit guard, Julia candidates are refused, and the coding agent runs with your full account permissions and approval prompts disabled.

## 2. Install AutoSim

Install the published package globally from npm:

```sh
npm install -g @sakana-ai/autosim
autosim --version
```

Or build the tarball from a source clone:

```sh
git clone https://github.com/SakanaAI/AutoSim && cd AutoSim
npm ci                              # install build dependencies
npm pack                            # compile and write sakana-ai-autosim-<version>.tgz
npm install -g ./sakana-ai-autosim-*.tgz
autosim --version
```

Do not run `npm install -g github:SakanaAI/AutoSim` or `npm pack github:SakanaAI/AutoSim` directly: compiled `dist/` files are built during `npm pack` from a clone with dev dependencies installed (or distributed on npm and in release tarballs).

To run AutoSim inside a Linux container with Node.js 22, Python 3.12, `uv`, and `bubblewrap` preconfigured (for GitHub Codespaces or local Docker/VS Code), open the repository with `.devcontainer/devcontainer.json`.

- If npm 11 prints a warning that install scripts are not covered by `allowScripts`, ignore it: `npm ci` in the clone names `cbor-extract`, `esbuild`, `fsevents` and `protobufjs`, and `npm install -g` names `protobufjs` and `cbor-extract`. AutoSim does not depend on those install scripts; the build, the tarball and the tests work without them.
- If `npm install -g` hits a permissions error, set a user prefix (`npm config set prefix ~/.local` and add `~/.local/bin` to `PATH`) or use a Node version manager.

## 3. Set up the Python environment

```sh
autosim setup
```

`autosim setup` creates a virtual environment using `uv` (downloading Python 3.12 if needed), or falls back to `python3 -m venv` with the first Python 3.10 to 3.14 on `PATH`. It installs `py/requirements.txt` (NumPy, SciPy, h5py, Matplotlib, Pillow), which covers evaluation, metrics, rendering, and the data of the viewer (`autosim viz ui`). AutoSim itself is never installed with `pip`.

If your system `python3` is 3.15, install `uv` (or pass `--python 3.12` with `uv`, or `--python /path/to/python3.12` with `pip`) because h5py has no Python 3.15 wheel yet. To use your own Python environment instead, export `AUTOSIM_EVAL_PYTHON=/path/to/python`.

### Setup options and optional extras

| Option | Effect |
|---|---|
| `--extras <csv>` | Install optional profiles (table below); safe to re-run anytime to add more |
| `--venv <dir>` | Custom environment path (keep outside application repositories) |
| `--python <path\|ver>` | Base interpreter or version (for example `3.12` with `uv`) |
| `--installer pip` | Use `venv` and `pip` even when `uv` is installed |
| `--force` | Recreate the environment from scratch |
| `--dry-run` | Print the plan without making changes |
| `--show` | Print `AUTOSIM_EVAL_PYTHON` and `AUTOSIM_EVAL_PYDIR` shell exports |

| Extra | Installs | Needed for |
|---|---|---|
| `media` | `imageio-ffmpeg` | MP4 output in `autosim viz animate` (GIF otherwise) |
| `well` | `the_well`, PyTorch (~600 MB extra) | Datasets using The Well's loader (`well_access_by_path`) |
| `solvers` | SymPy, findiff, xarray, py-pde, PySINDy, Optuna | Extra scientific libraries candidates may import |
| `julia` | `juliacall`, Julia, OrdinaryDiffEq, StaticArrays, FFTW, Optim, LsqFit, ForwardDiff | Julia candidates (`--simulation-lang julia`, Linux with `bubblewrap`) |
| `test` | `pytest`, PyTorch | Running the test suites from a checkout |

### Optional: Julia candidates (Linux with `bubblewrap`)

```sh
autosim setup --extras julia
```

This installs a dedicated Julia binary and the packages in `py/julia-packages.json` into `~/.cache/autosim/python/julia_env` and your Julia depot (`JULIA_DEPOT_PATH`, default `~/.julia`), then precompiles them (~6 to 20 minutes, ~1.6 to 1.9 GB total). Set `PYTHON_JULIAPKG_EXE` before running `setup` to reuse an existing Julia binary.

Julia runs only on Linux with `bubblewrap` because `juliacall` executes outside the Python audit guard. Add extra Julia packages to the same project with:

```sh
~/.cache/autosim/python/bin/python -c "import juliapkg; juliapkg.add('Trixi'); juliapkg.resolve()"
```

## 4. Install the bundled Agent Skills (optional)

```sh
autosim skills install
```

This copies `autosim-quickstart`, `autosim-prepare-data`, `autosim-search`, and `autosim-find-literature` into the skills directories of your coding agents, so your agent knows how to check an installation, prepare scientific data, scaffold problems, run searches, launch `autosim viz ui`, and find reference papers and public datasets for a problem. Run in a terminal, the command asks two questions: install for every project (your home directory: `~/.agents/skills` and `~/.<agent>/skills`) or for this project only (`<project>/.agents/skills` and `<project>/.<agent>/skills`, where the project is the Git repository of the current directory, else the current directory), and for which agents (default: `agents` and each agent with a configuration directory in your home directory, `~/.claude`, `~/.codex`, `~/.gemini`, `~/.cursor`, `~/.sakana`).

With an option, or when no terminal is attached (for example from a coding agent's shell), it installs without asking, into the home directory by default:

- `--project`: into the current project instead of the home directory: the top level of the Git repository that holds the current directory (`git rev-parse --show-toplevel`, which can be a parent directory), else the current directory;
- `--target <claude|codex|gemini|cursor|sakana|agents|all>` (comma-separated): the agents to install for;
- `--dir <path>`: into one directory, without the per-agent layout;
- `--dry-run`: print the directories without writing (run it first when a coding agent installs the skills: without a terminal, the command writes into `~/.agents/skills` and the skills directory of each agent found in your home directory).

`autosim skills list` shows the bundled skills.

### Or install for a desktop app (Claude Desktop, Codex Desktop, and Sakana Code Desktop)

Instead of `autosim skills install` for all targets, you can set up skills directly for your desktop coding app:

- **Claude Desktop (Code tab) / Claude Code:** Add `SakanaAI/AutoSim` under **Customize > Plugins > Add marketplace** and install `autosim`, or run `/plugin install autosim --marketplace SakanaAI/AutoSim` (on earlier Claude Code versions: `claude plugin marketplace add SakanaAI/AutoSim && claude plugin install autosim@sakana-autosim`).
- **Codex Desktop / Codex CLI:** Run `codex plugin marketplace add SakanaAI/AutoSim --ref main` and `codex plugin add autosim@sakana-autosim`, then restart the desktop app.
- **Sakana Code Desktop / CLI:** Sakana Code discovers Agent Skills automatically from `~/.sakana/skills/` and `~/.agents/skills/` (or `<project>/.sakana/skills/` with `--project`). Install the bundled skills with `autosim skills install --target sakana` (or `autosim skills install`), then open your project folder in Sakana Code Desktop (`⌘O` / **Projects > +**) or run `sakana` in the folder.

The desktop plugins and skills bundle the guides only; steps 2 and 3 (`autosim` CLI and `autosim setup`) still install locally on your machine (`autosim-quickstart` checks for `autosim` and guides the install if it is missing).

## 5. Check the installation

```sh
autosim doctor --agent claude   # name the agent you use; without --agent, no live call is made
```

Example output:

```text
pass  node            Node 22.14.0
pass  node sqlite     node:sqlite loads
pass  package         @sakana-ai/autosim 0.1.0 at /usr/local/lib/node_modules/@sakana-ai/autosim
pass  python          Python 3.12.13 at ~/.cache/autosim/python/bin/python, chosen by the environment of autosim setup
pass  python imports  11 modules of the data plane import
info  python extras   imageio_ffmpeg (media) no, the_well (well) no, juliacall (julia) no, sympy (solvers) no, ...
info  julia           not set up (Python candidates only; autosim setup --extras julia adds Julia)
warn  sandbox         bubblewrap does not exist on darwin: candidate programs run under an in-process guard ...
                      fix: no command: bubblewrap does not exist on darwin; run AutoSim on Linux with bubblewrap to isolate candidates and the agent
pass  headless        /usr/local/lib/node_modules/@sakana-ai/autosim/node_modules/.bin/headless
pass  headless node   v22.14.0 on PATH meets the headless CLI (node >=22)
pass  agent           Claude Code (claude), model opus (from ~/.claude/settings.json), effort the agent's default; chosen by option; /usr/local/bin/claude (2.1.0 (Claude Code))
pass  agent live      claude:opus replied in 4.4 s (one call through the agent adapter)
ready (1 warning(s))
```

Each `fail` and `warn` line is followed by a `fix:` line: the command to run, or the step to take where no command exists. Any `fail` line exits with status 1; `warn` lines do not block runs. The `headless node` line checks the `node` first on your PATH, which is the one the headless CLI starts with, against the Node version its package requires; it can differ from the Node that runs `autosim` after a version manager switches. The model printed on the `agent` line reflects your configured value (which may be an alias such as `opus`; `call_usage.jsonl` records the full resolved model name).

When an agent is named, with `--agent <spec>` or by the `agent.yaml` of an application given with `--app <dir>`, `autosim doctor` makes one short call through the agent adapter, as a run makes it (the `agent live` line, at most 2 minutes, a few tokens). A login the provider refuses fails this line with the provider's message and the login command of the agent; a usage limit fails it with the time the limit resets; any other failure prints the command that repeats the call. Without a named agent, no call is made. `--app <dir>` also verifies an application directory.

## 6. Create your first application

AutoSim supports two protocols: **`rollout`** (default, for time-ordered trajectories with a fixed step `dt` where the model predicts forward in time) and **`predict`** (for paired input-output examples from `.npz` or `.csv` where the model maps inputs directly to targets without a time rollout). The steps below show the default `rollout` flow:

1. **Pack your trajectories into `data.npz`** with the trajectory axis first: one `[n_traj, time, *space]` array per field and one `[n_traj]` array per constant scalar. For a single long record, use `n_traj = 1` with the `block` split rule.
2. **Write `draft.json`:**

```json
{
  "schema": "autosim-problem/1",
  "id": "my_problem",
  "description": "What one trajectory is, how it was measured, and what drives it.",
  "fields": { "velocity": { "unit": "m/s", "description": "flow velocity along the channel" } },
  "scalars": { "forcing": { "unit": "N", "description": "constant forcing" } },
  "dt": 0.1,
  "windows": { "input": 4, "horizon": 8, "perTrajectory": "all" },
  "split": { "rule": "trajectory", "seed": 0, "fractions": { "val": 0.25, "test": 0.25 } },
  "goal": {
    "question": "Which mechanism damps the waves?",
    "hypothesis": "Damping is linear in the amplitude.",
    "criteria": ["the program names its damping term", "validation error below persistence"]
  }
}
```

`goal` is optional. For non-autoregressive input-output datasets (static regression, steady-state transfer functions, or PDE operator maps without a time rollout), set `"protocol": "predict"` with `inputs` and `targets` instead of `fields`, `dt`, and `windows`; `--data` can be `.npz` or `.csv`. Every draft key, `predict` example, split rule, and custom metric option is documented in [docs/applications.md](applications.md) ("Your own problem in five steps").

3. **Check and scaffold the application directory:**

```sh
mkdir my-project && git -C my-project init
autosim problem new --data data.npz --draft draft.json --out my-project/autosim --check
autosim problem new --data data.npz --draft draft.json --out my-project/autosim
git -C my-project add autosim && git -C my-project commit -m "application: my_problem"
autosim doctor --app my-project/autosim
```

`autosim problem new` writes `autosim/.gitignore` so copied data (`data/<id>/trajectories.npz`) stay out of Git while the split manifest is committed. Pass `--data-root` to reference your `.npz` file in place without copying it.

## 7. Run your first search

```sh
autosim run --app my-project/autosim --datasets my_problem --iterations 2 --kb runs/first/kb.sqlite
```

- Start with `--iterations 2`, then continue a finished run with `--previous-kb runs/first/kb.sqlite` and a fresh `--kb`; edits to the application files in between are picked up ([continuing a run](run-options.md#continuing-a-run)).
- Keep `runs/` outside your application repository, and always use a fresh run directory.
- Before iteration 1, AutoSim prints `[agent]` with the resolved agent, model, and effort so you can cancel if needed. Override with `--agent <spec>` or `my-project/autosim/agent.yaml` ([docs/coding-agents.md](coding-agents.md)).
- During or after the run, open the viewer with `autosim viz ui runs/first` ([Viewer](viewer.md)), read `runs/first/summary.md`, or run `autosim simulation best --dataset my_problem --kb runs/first/kb.sqlite`.

## Updating and removing

```sh
npm install -g @sakana-ai/autosim@latest   # update CLI from npm
autosim setup                              # install any new Python requirements
autosim skills install                     # update bundled coding-agent skills
npm uninstall -g @sakana-ai/autosim        # uninstall CLI
rm -rf ~/.cache/autosim ~/.config/autosim  # remove Python env and config
```

All optional `AUTOSIM_*` environment variables are listed in [docs/run-options.md](run-options.md).

## Troubleshooting

| Symptom | Fix |
|---|---|
| `autosim: command not found` | Add `$(npm prefix -g)/bin` to your `PATH` |
| `setup failed` building `h5py` | Base Python is too new (for example 3.15); install `uv` and run `autosim setup --python 3.12`, or pass `--python /path/to/python3.12` with `pip` |
| `doctor`: `python ... chosen by python3 on PATH` | Run `autosim setup` to create and record the data-plane environment |
| `doctor`: package or Python env is inside the application repo | Install AutoSim globally and keep the venv outside your application repo so the sandbox can hide the repo |
| `unknown dataset: ...` | Check exact IDs with `autosim doctor --app <dir>` |

## Working from a checkout (contributors)

```sh
git clone https://github.com/SakanaAI/AutoSim && cd AutoSim
npm ci && npm run build
node dist/cli/main.js setup --extras media,test
export AUTOSIM_EVAL_PYTHON=~/.cache/autosim/python/bin/python
npm test
( cd py && "$AUTOSIM_EVAL_PYTHON" -m pytest autosim_eval/tests autosim_render/tests tests -q )
.github/scripts/pack-install-smoke.sh /tmp/autosim-smoke
```

To verify evaluation and a full search loop from a checkout without calling any LLM provider, use the template application and the CI persistence stub:

```sh
node dist/cli/main.js example copy /tmp/autosim-template --stage
node dist/cli/main.js evaluate --app /tmp/autosim-template/autosim --datasets damped_wave \
  --program /tmp/autosim-template/autosim/tools/reference_damped_wave.py
node dist/cli/main.js run --app /tmp/autosim-template/autosim --datasets damped_wave \
  --agent .github/scripts/persistence-agent.cjs --iterations 2 --kb /tmp/autosim-check/kb.sqlite
```
