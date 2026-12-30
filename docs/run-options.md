# Run options and settings

Complete reference for `autosim run` flags, fixed release behaviors, automatic stops, and optional `AUTOSIM_*` environment variables. Run `autosim run --help` for the options of your installed version. `autosim init` accepts the same options ([running in steps](steps.md)).

## Options of `autosim run`

| Option | Default | Effect |
|---|---|---|
| `--kb <path>` | required | Path to `<run-dir>/kb.sqlite`. AutoSim writes the run bundle beside it ([run bundle](run-bundle.md)) and refuses a directory that already holds a run, or a KB without `run.json` left by a start that did not finish |
| `--datasets <csv>` | required | Comma-separated dataset IDs, searched in order on one shared KB |
| `--app <dir>` | none | Application directory defining datasets ([applications](applications.md)); repeatable. Exported as `AUTOSIM_APP_DIR` to subprocesses and recorded in `run.json` |
| `--iterations <n>` | `0` | Iterations per dataset (`0` prepares the run and scores reference controls only) |
| `--agent <spec>` | `agent.yaml`, else launching agent | Coding agent: `claude`, `codex`, `gemini`, `opencode`, `pi`, `cursor`, `antigravity`, or `sakana`, with optional `:<model>` and `@<effort>` (for example `claude:claude-opus-5-5@high`), or a custom adapter path ([coding agents](coding-agents.md)) |
| `--simulation-lang <lang>` | `python` | Candidate language: `python` or `julia` (Julia requires Linux with `bubblewrap`) |
| `--solved-rmse <value>` | `1e-4` | Early stop per dataset once every scored channel of its reported version has validation RMSE <= `<value>` (absolute, in data units; `0` disables early stop) |
| `--previous-kb <path>` | none | Continue a finished run by copying its `kb.sqlite` (or run directory) as the starting KB for a new `--kb`, under the current application files ([continuing a run](#continuing-a-run)) |
| `--seed <path>` | generated from `--app` | Pre-built seed JSON defining datasets (`src/protocol/seed.ts`), for integrations without `--app` |
| `--analysis-media <mode>` | `none` (off) | Opt-in rollout videos for agent analysis (`none` \| `video`). Off by default; `video` requires a video-capable model and increases token usage per iteration ([video analysis mode](#video-analysis-mode-opt-in)) |
| `--analysis-media-fps <n>` | `4` | Frame rate (fps) for analysis video renders when `--analysis-media video` is set |
| `--analysis-media-cases <n>` | `2` | Maximum validation initial conditions rendered into each comparison video when `--analysis-media video` is set |
| `--metrics-feedback <mode>` | `full` | Validation diagnostics surfaced to the agent: `full` (all validation metrics) or `minimal` (`valRmse` and `trainRmse` only, commonly paired with `--analysis-media video`; full metrics stay in `kb.sqlite` and `trace.jsonl`) |
| `--no-analysis-content` | off (content on by default) | Skip generating `analysis-content/` (math-to-code mappings, parameter tracking, run summary and plain-language summary) during the run to save tokens ([analysis-content.md](analysis-content.md)) |
| `--quiet` | off | Suppress the progress lines and the heartbeat on stderr; failure causes are still printed ([run progress](run-status.md)) |
| `--verbose` | off | Print diagnostic lines on stderr, including provider command lines (`[provider-argv]`) and held-out horizon notes (`[terminal]`) |

Progress lines count iterations starting from `1` per dataset (while `trace.jsonl` and the KB index from `0`). Each step of an iteration prints a start and an end line with its time, its tokens and the cause of a failure, and the run keeps `status.json` current in the run directory ([run progress and status.json](run-status.md)).

Other run-related commands:
- `autosim init`: takes the same options as `autosim run`.
- `autosim iter`: takes `--kb`, `--quiet`, and `--verbose`.
- `autosim evaluate`: takes `--program <file>` plus either `--kb <path>` or `--app`/`--datasets`/`--dataset`/`--seed` ([steps.md](steps.md)).
- `autosim analyze`: generates or backfills `analysis-content/` for an existing run (`--kb <dir|kb.sqlite>`, `--agent`, `--versions`, `--retry-failed`, `--no-discoveries`). It exits `4` when an item could not be written, and `26` or `75` when an agent call meets an agent failure or a usage limit (the causes of the run's exits `26` and `75`); the `[error]` fix then names the command to run again.
- `autosim viz ui`: serves the viewer on `127.0.0.1` for one or more run directories, `kb.sqlite` files, or directories that hold run directories, and opens it in the browser (`--port`; `--headless` prints the address only; [Viewer](viewer.md)).

## Fixed behaviors

These defaults have no CLI toggle in the public release (details in [design](design.md)):

- The KB starts with each dataset's description, rubric, and reference sources (if provided); `--previous-kb` copies a prior run's KB instead and brings it up to date with the current application files ([continuing a run](#continuing-a-run)).
- Admission requires tier `execution` (the program ran and returned the expected shape).
- The reported version applies the dynamics gate (`valDynamicsPenalty < 0.7`) and code-copy check unless the application sets `penalties.dynamics: false`.
- Declared static fields are passed to `rollout()`, and scored channels follow `ProblemSpec.n_scored_fields` (default: all channels).
- Rollout fields named `p` or `pressure` use `ProblemSpec.pressure_mode="gauge"` by default. The scorer subtracts each frame's mean over fluid cells separately for prediction and truth. Set `pressure_mode="absolute"` when the pressure level is physical, as in the turbulent radiative layer example where temperature is pressure divided by density. Both modes exclude solid pressure using the target mask. Compare scores only within the same convention. Check `pressureMode` in the evaluation response or `pressure_mode` in the retained rollout. Earlier seeds and rollouts used gauge alignment.
- Every scored rollout of admitted candidates is retained for replay.
- Extra credential variable names belong in `agent.yaml` under `secret_env` ([coding agents](coding-agents.md)).

## Video analysis mode (opt-in)

`--analysis-media` defaults to `none` (off) so standard runs stay text-and-image only and avoid extra video-inspection tokens. Pass `--analysis-media video` only when using a model that supports video inspection tools (for example Codex video models) and when visual inspection of 2D/spatiotemporal rollouts is worth the higher token cost per iteration:

- **What changes when enabled:** AutoSim renders `dataset_observation.mp4` and `candidate_rollout.mp4` (on modification calls) and side-by-side `Data` / `Simulation` / `|error|` clips in `media/` (on write-up calls), up to `--analysis-media-cases` (default `2`) validation trajectories at `--analysis-media-fps` (default `4`). Requires `ffmpeg` (included via `autosim setup --extras media`, checked with `autosim doctor`).
- **Token cost:** Video inspection triggers additional tool turns and visual token ingestion on top of standard prompts. Keep `--iterations` short (for example 3 to 10 iterations) when enabling `--analysis-media video`, and combine with `--metrics-feedback minimal` if you want the agent to rely on RMSE and video comparisons alone instead of domain-specific dynamics/spectral diagnostics.
- **Provenance:** `run.json` (`spec.analysisMedia`), `summary.md` (`## Run`), and the `autosim viz` interface (left panel, Run summary, and Status drawer) record whether video mode was active.

## Continuing a run

`--previous-kb` starts a run from the KB of a finished run, so the new iterations build on its versions. The application files may change between the two runs: edit `descriptions/<id>.md`, `goals/<id>.json`, `rubrics/<id>.json`, `metrics/<id>.py` and `metrics/<id>.json`, or `references/`, then continue with a new `--kb`:

```sh
autosim run --app apps/flu_us --datasets flu_us --iterations 3 \
  --previous-kb runs/flu_us --kb runs/flu_us_2/kb.sqlite
```

Before the first agent call, the continuation:

- keeps every earlier version with its code, write-up, lineage and test metrics, and the development log, so the agent can read them and choose one as a parent; new versions are numbered after the highest earlier number, so a run whose versions are `V1` to `V5` continues with `V6` (also when the earlier run stored the IDs in the form `<dataset>-s001`);
- replaces the copied description, rubric, reference sources and interface contract with those of the current files when they changed (an unchanged description keeps the restatement the selection call wrote in the earlier run);
- prepares the goal from the current `goals/` (a removed goal file removes the goal), and scores new versions with the current metrics and `objective`;
- when the metric definitions, the metric code, the scored channels or the goal changed, or the earlier run predates this record, evaluates every earlier version again on the validation split under the current definition (CPU only, no agent call). Its validation RMSE, metric values and objective score are replaced, values of removed metrics are dropped, and a version that no longer runs gets the objective score `1e6`. The selection prompt, the parent's metrics and the reported version then compare earlier and new versions under the same definition;
- prints one line per dataset on stderr, for example `previous_kb: refreshed definition of flu_us from apps/flu_us (description, goal, metrics); 7 earlier versions re-scored`, or `previous_kb: definition of flu_us from apps/flu_us unchanged; earlier versions keep their scores`;
- records a continuation event in `run.json` (`continuation`) and appends it to the KB meta key `autosim.continuations` (a JSON array that the KB keeps across later continuations), so a viewer can mark where the current definition starts. No prompt reads it. Per dataset it holds `fromIteration` (the number of attempts the copied KB records for the dataset, which is the index of this run's first iteration counted over every run of the KB), `earlierVersions` (the version ids before the boundary), `refreshed` (the parts named on the stderr line), `metricKeys` and `goalMetricKeys` (`previous` and `current` metric names of the problem and of the goal; `metricKeys.previous` is `null` when the earlier run left no seed), `defaultMetric` (`previous` and `current`, [default metric](applications.md#default-metric-for-viewers)) and `rescored` (`{versions, failed}`, or `null` when the earlier versions kept their scores).

AutoSim refuses the continuation, before it writes the run bundle, when the data of a dataset changed between the runs: its access code (data location, input window, or horizon), its data file or split (the split manifest that `autosim problem new` writes, compared from runs of this version on), its fields, its static fields, or its trajectory length. The earlier versions were fitted and scored on other data; start a new run without `--previous-kb`. It also refuses a target directory that already holds a run, and a previous KB with no simulation of the run's datasets (start a new run without `--previous-kb`). Before it copies the earlier KB, it runs the check of the metric files and refuses the continuation on an error ([check before each run](applications.md#check-before-each-run)). A refused continuation removes what it wrote (the copied KB, the application seed), and the run directory when it created it.

When the directory of `--kb` already holds a run, AutoSim writes nothing and prints the commands to type next, each with your arguments and a new `--kb`:

- `continue from that run`: with `--previous-kb` set to that run's KB, only when it holds a version of a requested dataset;
- `run again in a new directory`: the next free directory beside it (`runs/first-2` for `runs/first`), or `runs/<first dataset>` below it when it also holds files that are not the run's (for example the project root of `--kb kb.sqlite`);
- `remove that run first`: `rm -r <directory>`, only when the directory holds nothing but the run's files and is not the current directory or one of its parents.

A run that stops on exit `25`, `26` or `75` prints the same kind of command on its last log line: `continue with:` your command with `--previous-kb <kb>` and a new `--kb` when it recorded a version, else your command again with a new `--kb`.

## Automatic stops and exit codes

- **Solved dataset (exit `0`):** prints `stopped early: solved at iteration N of M` when every scored channel of the reported version meets `--solved-rmse` (falling back to pooled validation RMSE when no per-channel readouts exist).
- **Stalled search (exit `24`):** 5 consecutive iterations reject the same simulation without evaluating it.
- **Failed agent calls (exit `25`):** 2 consecutive iterations end with a failed agent or metric-worker call.
- **Agent failure (exit `26`):** the agent's provider refuses its credentials (HTTP 401 or 403, an expired login, an invalid API key), the agent CLI or its provider does not know the model (HTTP 404, model not found; the fix names the model and where the agent lists its models), or the agent CLI is missing or exits with an error on every attempt. The run stops at the first such call.
- **Provider usage limit (exit `75`):** provider refuses a call for quota/usage limits.

Each stop prints `[error]` lines on stderr: the cause and where it happened (call, dataset, iteration), the provider's or evaluator's message, and the fix. `metrics.json` records the same as `error`. On exits `25`, `26`, and `75`, the final log line prints the command to type next: the continuation with `--previous-kb` when the run recorded a version, else the same command with a new `--kb` ([continuing a run](#continuing-a-run), [steps.md](steps.md)).

## Environment variables (settings)

All variables are optional.

| Variable | Default | Effect |
|---|---|---|
| `AUTOSIM_EVAL_PYTHON` | interpreter recorded by `autosim setup` | Custom Python interpreter for the data plane |
| `AUTOSIM_EVAL_PYDIR` | `py/` of the installed package | Path to AutoSim's Python sources (`autosim setup --show` prints both) |
| `AUTOSIM_APP_DIR` | none | Colon-separated application directories (equivalent to repeatable `--app`) |
| `AUTOSIM_AGENT_SANDBOX` | on | Set to `none` to disable the Linux `bubblewrap` agent sandbox (macOS has no agent sandbox) |
| `AUTOSIM_SANDBOX_HIDE` | none | Colon-separated extra directories to hide from the agent sandbox (the agent only; [Sandbox](sandbox.md)) |
| `AUTOSIM_HEADLESS_BIN` | bundled headless CLI | Path to an alternate headless CLI binary ([coding agents](coding-agents.md)) |
| `AUTOSIM_AGENT_BUDGET_SECONDS` | `900` | Per-call adapter time budget in seconds (720 s per attempt, 420 s idle cap; AutoSim enforces budget + 60 s) |
| `AUTOSIM_EVAL_WALL_SECONDS` | `3600` | Wall-clock limit per candidate evaluation (seconds) |
| `AUTOSIM_EVAL_CPU_SECONDS` | `3600` | CPU time limit per candidate evaluation (seconds, summed across threads; multi-threaded CPU solvers such as JAX or OpenBLAS may need a higher cap or explicit thread limits) |
| `AUTOSIM_EVAL_CONCURRENCY` | `4` | Maximum concurrent evaluations |
| `AUTOSIM_EVAL_SCRATCH_DIR` | run dir under `$TMPDIR` | Directory for temporary evaluation arrays (point at fast storage with free space for 3D data) |
| `AUTOSIM_JULIA_DEPOT` | `~/.julia` | Precompiled Julia depot for Julia candidates |

Variables prefixed with `AUTOSIM_INTERNAL_` (parent-to-child channels) and `AUTOSIM_TEST_` (test harness) are not user settings.

See [glossary.md](glossary.md) for the three meanings of **seed** (seed JSON, evaluation seed, and sample seed).
