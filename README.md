<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.png">
    <img src="docs/assets/banner-light.png" alt="AutoSim" width="460">
  </picture>
</p>

AutoSim discovers executable Python or Julia simulation code from trajectory data. You supply trajectories and a short problem description. AutoSim runs a search loop using your own coding agent (such as Claude Code, Codex CLI, or Gemini CLI): the agent proposes candidate `rollout()` programs, and AutoSim evaluates them against held-out validation and test targets kept inside the trusted evaluator, recording every version, metric, and write-up in a local SQLite knowledge base.

```text
trajectory data -> select parent -> agent writes rollout() -> trusted evaluation -> record version -> repeat
```

AutoSim keeps dataset access, scoring, and run state inside the framework. Candidate programs receive input windows, scalars, and optional training trajectories for `fit(train)`, while validation and test targets remain in the evaluator. Preventing the coding agent itself from reading held-out data files requires the Linux `bubblewrap` sandbox with the data stored inside hidden application roots (or listed in `AUTOSIM_SANDBOX_HIDE`).

## Example output

One run on a synthetic 1D tracer problem (64 periodic sensors, 32 trajectories of 60 frames, two constant controls `a` and `b`), searched with Claude Opus 5.5 at effort `xhigh` for up to 2 iterations:

- **Hidden ground truth:** advection at speed `a`, diffusion at diffusivity `b`, and an unmentioned uniform decay of `0.5 / s`.
- **Discovered program:** spectral solver for `c_t + (alpha * a) c_x = (beta * b) c_xx - gamma * c`, with `fit()` recovering `alpha = 1`, `beta = 1`, and `gamma = 0.5 / s`.
- **Accuracy:** validation RMSE `3.3e-8` (persistence baseline `0.305`), test RMSE `2.8e-8`.
- **Runtime and cost:** solved at iteration 1 of 2 in 4 minutes, using 0.88 M tokens (0.86 M input with 0.76 M cached, 22 k output).

A single run does not represent average performance across problems; harder multi-field systems take more iterations.

On the plankton example ([examples/plankton-patches/](examples/plankton-patches/), two fields whose generating model is hidden from the agent), two 5-iteration runs with Claude Opus 5.5 at effort `high` lowered the validation RMSE from 0.134 to 0.0048 and from 0.0127 to 2.6e-7 (solved at iteration 5; persistence 0.156).

## Install

**Requirements:** macOS or Linux, Node.js 22.13+, Python 3.10 to 3.14 (or [uv](https://docs.astral.sh/uv/)), Git, and a coding agent you are logged in to ([supported agents](#coding-agents)). On Linux, also install `bubblewrap` (`bwrap`).

```sh
git clone https://github.com/SakanaAI/AutoSim && cd AutoSim
npm ci && npm pack                         # compiles and builds autosim-<version>.tgz
npm install -g ./autosim-*.tgz
autosim setup                              # creates the Python environment (data plane + Marimo UI)
autosim doctor                             # checks Node, Python, sandbox, and agent
```

`autosim setup` installs the core numerical and visualization dependencies (NumPy, SciPy, h5py, Matplotlib, Pillow, Marimo, pandas, Plotly) into `~/.cache/autosim/python`. Optional profiles (`media`, `well`, `solvers`, `julia`, `test`) can be added anytime with `autosim setup --extras <profiles>`. See [docs/install.md](docs/install.md) for custom environments, Julia setup, and troubleshooting.

> **Security note (macOS vs Linux):** AutoSim runs your coding agent with approval prompts disabled. On Linux with `bubblewrap`, candidate programs have no network or data access, and the agent cannot read files inside hidden application roots, `AUTOSIM_SANDBOX_HIDE`, or the run bundle's state (while retaining normal host read/write outside those hidden paths). On macOS there is no sandbox: the agent runs with your full user account permissions. See [Safety](#safety) before running on a personal laptop.

## Quick start

Your data and problem configuration live in your own **application directory**, outside the installed `autosim` package.

### Option A: Verify your install with the toy example

```sh
autosim example copy demo && cd demo
eval "$(autosim setup --show)"
"$AUTOSIM_EVAL_PYTHON" autosim/tools/stage_toy.py autosim/data
autosim doctor --app autosim

# Score the exact reference program (no agent call; val RMSE ~1.6e-8)
autosim evaluate --app autosim --datasets app_template_toy --program autosim/tools/reference_toy.py

# Run a 2-iteration search with your coding agent
autosim run --app autosim --datasets app_template_toy --iterations 2 --kb ../runs/demo/kb.sqlite
```

### Option B: Watch a search improve over iterations

The toy example above checks your installation. The plankton example is a synthetic two-field system (prey and grazers on a 48 x 48 periodic grid) whose generating model is hidden from the agent, so the validation error falls over several iterations as the search finds more of the model ([examples/plankton-patches/](examples/plankton-patches/)). A staging script generates the data in 20 to 30 s; the repository holds no data.

```sh
autosim example copy plankton --example plankton-patches && cd plankton
eval "$(autosim setup --show)"
"$AUTOSIM_EVAL_PYTHON" autosim/tools/stage_plankton.py autosim/data
autosim doctor --app autosim

# Run a 5-iteration search with your coding agent
autosim run --app autosim --datasets plankton_patches --iterations 5 --kb ../runs/plankton-1/kb.sqlite
```

For a larger benchmark from the AutoSim paper (2D compressible turbulence from The Well, 0.72 GB download), see [examples/turbulent-radiative-layer-2d/](examples/turbulent-radiative-layer-2d/).

### Option C: Run on your own trajectory data

1. **Save trajectories as `.npz`** with the trajectory axis first: one `[n_traj, time, *space]` array per field, optional `[n_traj]` constant scalars, and optional `[n_traj, *space]` static fields.
2. **Write a short `draft.json`** describing your arrays, time step, window sizes, and split rule:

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

You can also add an optional `goal` (research question, hypothesis, criteria) and custom `metrics` to `draft.json`; see [docs/applications.md](docs/applications.md).

3. **Scaffold the application and run 2 iterations:**

```sh
mkdir my-project && git -C my-project init
autosim problem new --data data.npz --draft draft.json --out my-project/autosim
git -C my-project add autosim && git -C my-project commit -m "application: my_problem"
autosim doctor --app my-project/autosim

autosim run --app my-project/autosim --datasets my_problem --iterations 2 --kb runs/first/kb.sqlite
```

Keep run directories (`runs/first/`) outside your application repository and use a fresh directory for each run. Two iterations are enough for a first check; continue a finished run later with `--previous-kb runs/first/kb.sqlite` and a new `--kb`.

### Working with a coding agent on your own dataset

After installing AutoSim, you can paste the prompt below into your coding agent (Claude Code, Codex CLI, Gemini CLI, OpenCode, or similar) to prepare your dataset, run a 1-iteration check, refine the problem specification together, and launch a full search.

<details>
<summary>Starter prompt for your coding agent (click to expand and copy)</summary>

```markdown
I have installed AutoSim (`autosim --version`) and want to apply it to my own trajectory dataset. Work with me interactively through these five steps and stop for my confirmation between steps 2, 3, and 4:

1. **Check the environment and agent choice.**
   Run `autosim doctor`. If Python is not set up, run `autosim setup`. Ask me which coding agent, model, and effort to use for AutoSim search calls (explicit `--agent <harness>:<model>[@<effort>]`, or saved in `autosim/agent.yaml`). Never modify the installed AutoSim package.

2. **Prepare the dataset and application directory.**
   Ask me where my raw data files live and what physical or scientific system they represent (field names and units, time step `dt`, spatial grid or 0D time series, domain/boundary conditions, constant per-trajectory scalars, static fields, split rule, research question/goal, and any domain-specific metrics).
   - Pack the trajectories into `.npz` with the trajectory axis first: `[n_traj, time, *space]` per field (or `[n_traj, time]` for 0D time series; for a single long recording, set `n_traj = 1` and use `"rule": "block"` with a non-zero `gap`).
   - Write `draft.json` (`schema: "autosim-problem/1"`). Avoid duplicate windows across splits (`autosim problem new` blocks cross-split duplicates by default). Set `split.fractions.test` to `0` if we only have train and validation splits.
   - Validate with `autosim problem new --data <data.npz> --draft <draft.json> --out <project>/autosim --check`, fix any issues, then generate `<project>/autosim` and verify with `autosim doctor --app <project>/autosim`.
   - Keep raw data inside the application repository (or a directory referenced via `--data-root`) so the Linux `bubblewrap` sandbox hides it from the search agent. Never include validation/test targets or verification-only exact solvers in `descriptions/` or `references/`.

3. **Run a 1-iteration sanity check.**
   Run 1 iteration into a fresh run directory outside `<project>`:
   `autosim run --app <project>/autosim --datasets <dataset_id> --agent <harness>:<model> --iterations 1 --kb runs/smoke/kb.sqlite`
   Confirm that the persistence baseline, custom metrics, candidate interface, and held-out test reporting (`scored_fitted`, `scored_unfitted`, `failed`, or `not_run`) all behave as expected.

4. **Inspect the smoke run and refine the application with me.**
   Summarize `runs/smoke/summary.md`, `autosim simulation best --dataset <dataset_id> --kb runs/smoke/kb.sqlite`, and remind me I can open `autosim viz ui runs/smoke` to inspect rollouts, equations, and metrics interactively.
   Ask me what to tighten before a longer search:
   - Edit the live application files directly: `descriptions/<id>.md`, `rubrics/<id>.json`, `goals/<id>.json`, `metrics/<id>.py` + `metrics/<id>.json`, or `references/`. (Do not edit `problem.json`; it is a write-only provenance record.)
   - If we change the data or split manifest, regenerate the application into a fresh directory with `autosim problem new` and re-check with `autosim doctor --app`.
   - If we change custom metrics, validate them with `eval "$(autosim setup --show)"` and `"$AUTOSIM_EVAL_PYTHON" -m autosim_eval metrics-check --app-dir <project>/autosim --kind <id> ...`.

5. **Run the full search and inspect results.**
   Ask how many iterations (`N`) to run.
   - If we edited the application files, start a fresh run with `--kb runs/run-1/kb.sqlite` (no `--previous-kb`).
   - If the application is unchanged and we want to continue from the smoke archive, pass `--previous-kb runs/smoke/kb.sqlite` with a new `--kb runs/run-1/kb.sqlite`.
   When the run finishes, summarize `runs/run-1/summary.md` (including the held-out test status and any skipped lower-scoring versions) and give me the command to inspect it in the Marimo interface (`autosim viz ui runs/run-1`, or `--edit` to open the reactive Python workbench).
```

</details>

## Inspecting results

When a run finishes, `autosim run` prints a concise summary and writes the run bundle beside `kb.sqlite`:

| Where to look | What it shows |
|---|---|
| `runs/first/summary.md` | Best reported version, validation and held-out test status (`scored_fitted`, `scored_unfitted` with fallback flag, `failed`, or `not_run`) beside persistence, per-channel RMSE, fitted values, write-up, and dataset description |
| `runs/first/analysis-content/` | Math-to-code mappings, parameter tracking, and discovery summary displayed by the Marimo interface (generated by default; disable with `--no-analysis-content`) |
| `runs/first/metrics.json` | Machine-readable run summary, explicit held-out test status (`testStatus`, `testReason`, `testFitFallback`), token counts, and skipped versions |
| `runs/first/attempts/<uuid>/` | Each attempt's exact prompt, `candidate.py`, `reply_summary.md`, and logs |

Launch the interactive Marimo analysis interface on any finished or running bundle:

```sh
autosim viz ui runs/first                          # interactive app mode (`marimo run`, default)
autosim viz ui runs/first --edit                   # editable notebook + Python workbench (`marimo edit`)
autosim viz ui runs/first runs/second              # switch between multiple runs in one session
```

`autosim viz ui` defaults to read-only `marimo run` app mode (lineage tree, visual rollout comparison, metric scatter, equations, math-to-code mapping, and source diffs). Pass `--edit` to open the same interface in `marimo edit` mode with full cell editing and the reactive Python workbench (`run`, `metrics_df`, `mechanisms_df`, `params_df`, `step_curves_df`), or pass `--notebook ./analysis.py --edit` to save edits to your own file.

Inspect a finished or running KB from the terminal (all inspection commands open SQLite read-only):

```sh
autosim simulation best --dataset my_problem --kb runs/first/kb.sqlite
autosim simulation show <simulation-id> --kb runs/first/kb.sqlite
autosim analysis ls --dataset my_problem --kb runs/first/kb.sqlite
autosim kb status --kb runs/first/kb.sqlite
```

`simulation best`, `simulation show`, and `analysis ls` print readable text by default; add `--json` for scripts. Additional CLI visualization and backfill commands:

```sh
autosim viz graph runs/first
autosim viz rmse runs/first --simulation <simulation-id>
autosim viz frames runs/first --simulation <simulation-id>
autosim viz animate runs/first --simulation <simulation-id> --out-dir media
autosim analyze --kb runs/first                    # backfill analysis-content/ if run with --no-analysis-content
```

`viz animate` writes GIFs by default, or MP4s after `autosim setup --extras media`. See [docs/run-bundle.md](docs/run-bundle.md) for every file in a run directory and [docs/analysis-content.md](docs/analysis-content.md) for the generated analysis content.

## How a search works

Each iteration runs up to three calls to your coding agent:

1. **Selection** (from iteration 2 onward): reviews the version tree, chooses which earlier version to build on, and updates the development journal.
2. **Modification:** writes one candidate program defining `rollout()` (and optionally `fit(train)`), which AutoSim evaluates on hidden validation trajectories.
3. **Write-up:** records what the attempt changed and what the evaluation showed.

Every program that runs and returns the expected shape is stored in the KB, so later iterations can branch from any earlier version. At the end of each dataset, AutoSim evaluates the best reported version on the held-out test split.

Candidate programs follow a simple signature:

```python
def rollout(initial_window, scalars, dt, n_steps, static_fields=None):
    """Return an array shaped [n_steps, *spatial_shape, n_dynamic_fields]."""
```

Optional `fit(train)` receives training trajectories before evaluation. See [docs/design.md](docs/design.md) for admission tiers, the reported-version rule, and trust boundaries, and [docs/glossary.md](docs/glossary.md) for key terms.

## Coding agents

AutoSim brings no built-in LLM. It invokes an installed coding agent you have already authenticated: **Claude Code** (`claude`), **Codex CLI** (`codex`), **Gemini CLI** (`gemini`), **OpenCode** (`opencode`), **Pi** (`pi`), **Cursor CLI** (`cursor`), or a local model via Ollama or vLLM.

AutoSim resolves the agent in order:

1. `--agent <harness>[:<model>][@<effort>]` (for example `--agent claude:claude-opus-5-5@high` or `--agent codex:gpt-5.5`)
2. `agent.yaml` in your application directory:
   ```yaml
   agent:
     harness: claude
     model: claude-opus-5-5
   ```
3. The coding agent session you launched `autosim` from (using its configured default model and effort)

Before the first iteration, AutoSim prints the resolved agent, model, and effort so you can verify them.

**Cost:** Expect about 3 agent calls per iteration. On small 1D problems with Claude Opus 5.5 at effort `xhigh`, one iteration used about 0.85 M tokens (mostly cached input). Token use grows as the search accumulates versions; choosing a smaller model or lower effort reduces cost. See [docs/coding-agents.md](docs/coding-agents.md) for agent setup, local models, and custom adapters.

## Common run options

| Option | Default | Effect |
|---|---|---|
| `--app <dir>` | none | Application directory (repeatable) |
| `--datasets <csv>` | required | Dataset IDs to search in order on one KB |
| `--iterations <n>` | `0` | Iterations per dataset (`0` prepares and scores baselines only) |
| `--kb <path>` | required | Path to `<run-dir>/kb.sqlite` (must be in a fresh directory) |
| `--agent <spec>` | `agent.yaml` or launching agent | Coding agent, model, effort, or custom adapter path |
| `--previous-kb <path>` | none | Continue from a finished run's `kb.sqlite` or run directory |
| `--solved-rmse <value>` | `1e-4` | Stop a dataset early once every scored channel meets this validation RMSE (`0` disables) |
| `--simulation-lang <lang>` | `python` | Candidate language: `python` or `julia` (Julia requires Linux with `bubblewrap`) |
| `--no-analysis-content` | off | Skip generating `analysis-content/` during the run to save tokens (backfill anytime with `autosim analyze`) |
| `--quiet` / `--verbose` | off | Hide progress lines or add provider command and horizon diagnostics |

A run also stops cleanly on provider usage limits (exit 75) or two consecutive failed agent iterations (exit 25) and prints the command to continue. For step-by-step execution (such as inside notebooks), use `autosim init` and `autosim iter` ([docs/steps.md](docs/steps.md)). Full option and environment variable reference: [docs/run-options.md](docs/run-options.md).

## Safety

- **Agent permissions and target isolation:** AutoSim runs the coding agent with approval prompts off. Preventing the agent from reading held-out data files requires Linux with `bubblewrap` and storing the data inside hidden application roots (the application directory, its Git repository, and declared `data_root` paths) or listing extra paths in `AUTOSIM_SANDBOX_HIDE`. Under Linux `bubblewrap`, those data roots, scratch space, and the run bundle's KB/state files are blanked while the agent keeps network access for the model provider and normal host read/write outside the hidden paths. On macOS there is no agent sandbox: the agent runs with your full account permissions and can read, modify, or delete any file your account can access. Run AutoSim under a dedicated user account or inside a Linux VM/container with `bubblewrap`.
- **Candidate isolation:** Candidate programs are untrusted code. On Linux with `bubblewrap`, they run without network or data-file access. On macOS, Python candidates run under an in-process audit guard (useful for local checks, not isolation), and Julia candidates are refused.
- **Run boundaries and secrets:** AutoSim refuses to overwrite an existing run directory. Agents receive a reduced environment containing only required provider credentials (plus any names you list under `secret_env` in `agent.yaml`), secret values are redacted from logs, and candidates containing credentials are rejected.

## Documentation

**Getting started**
- [Install and first run](docs/install.md): prerequisites, Python and Julia environments, troubleshooting
- [Coding agents](docs/coding-agents.md): supported harnesses, model resolution, local models, custom adapters
- [Applications](docs/applications.md): packaging your own data, custom metrics, scientific goals, `ProblemSpec`
- [Glossary](docs/glossary.md): short definitions of terms used in logs, summaries, and docs

**Reference**
- [Run options and settings](docs/run-options.md): all CLI flags, early stops, and `AUTOSIM_*` variables
- [Run bundle](docs/run-bundle.md): files written beside `kb.sqlite`, attempt records, token accounting
- [Analysis content](docs/analysis-content.md): generated math-to-code mappings, parameter tracking, discoveries, and `autosim analyze`
- [Running in steps](docs/steps.md): `autosim init`, `autosim iter`, `autosim evaluate`, exit codes

**Architecture and internals**
- [Design](docs/design.md): search loop, reported-version rule, admission tiers, trust boundaries, KB schema
- [Agent prompts](docs/prompts.md): every prompt section and what the agent can read via the `autosim` shim
- [Exploration measures](docs/exploration-measures.md): lineage, change classification, and fit statistics
- [Run-view protocol](docs/protocols/run-view-v1.md): `autosim viz export` JSON contract
- [CLAUDE.md](CLAUDE.md): contributor and coding-agent guide for this repository

## Development

```sh
npm ci && npm run build
npm run typecheck
npm test                                    # needs AUTOSIM_EVAL_PYTHON (autosim setup --extras test)
( cd py && "$AUTOSIM_EVAL_PYTHON" -m pytest autosim_eval/tests autosim_render/tests autosim_viz/tests tests -q )
```

## License

Apache License 2.0 ([LICENSE](LICENSE)).
