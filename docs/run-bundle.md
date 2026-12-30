# Run bundle: files written beside `kb.sqlite`

Running `autosim run --kb <dir>/kb.sqlite` creates a run bundle in `<dir>`. Always use a fresh directory: AutoSim refuses a directory that already holds a run and never overwrites prior evidence. To continue a finished run, also after editing the application files, pass `--previous-kb <old-dir>/kb.sqlite` with a new `--kb` ([continuing a run](run-options.md#continuing-a-run)).

## Key files to read first

Held-out rollout scores require every test case to reach the requested horizon. A partial rollout can still produce a diagnostic curve over the cases available at each lead. If only the longer terminal pass fails, the ordinary test score remains available and `terminalFailed` is 1. For the built-in scorer, `testTerminalNScoredIc` and `testTerminalNTotalIc` record how many cases completed that pass.

| Path | What it contains |
|---|---|
| `summary.md` | Human-readable result (also printed at the end of `autosim run`): completion/stop status, iterations used per dataset, reported version ID, validation RMSE and explicit held-out test status (`scored_fitted`, `scored_unfitted` with fallback flag, `failed`, or `not_run` with reason) beside the protocol control (`persistence` for `rollout`, `train_mean` for `predict`, plus per-channel RMSE for multi-channel data), fitted values (`parameters()` or `fit()` return, up to 800 chars), links to `candidate.py` and `reply_summary.md`, write-up excerpt, latest dataset description excerpt, token counts, and any skipped lower-scoring versions |
| `analysis-content/` | Math-to-code mappings (`mappings/<id>.json`), parameter tracking (`parameters.json`), run summary (`discoveries.md`), plain-language summary of the search (`plain-summary.md`), and provenance (`provenance.json`) read by `autosim viz ui` ([analysis-content.md](analysis-content.md)) |
| `metrics.json` | Machine-readable run summary, including `headline` and `perDataset.<id>` (with `val*` and `train*` metrics, explicit `testStatus`, `testReason`, `testFitFallback`, and `skippedVersions`), `tokensByCall`, `tokensByAgent`, `toolUsage.byCall`, `analysisContentUsage`, `exploration`, and `explorationMeasures` |
| `attempts/<uuid>/candidate.py` | Candidate source code (`.py` or `.jl`) for each attempt |
| `attempts/<uuid>/reply_summary.md` | Full write-up explaining what the attempt tried and what evaluation showed |
| `status.json` | Live status while the run works: status, dataset, iteration, current step and its start, agent and evaluation time, tokens, last error verbatim, recent progress lines ([run-status.md](run-status.md)) |
| `kb.sqlite` | Durable SQLite knowledge base (inspect with `autosim simulation best`, `simulation show`, `analysis ls`, `kb status`, or `viz` commands) |

## Viewing a run

`autosim viz export <dir> --out <viewer-dir>` reads the bundle and writes the data of the results page into `<viewer-dir>`: `runs.json` and one directory per dataset. The bundle is only read (the KB through a temporary copy, so a running run can be exported), and the written files hold only relative paths. [viewer-data.md](protocols/viewer-data.md) lists every field and the bundle file it comes from.

## Full bundle layout

| Path | Purpose |
|---|---|
| `run.json` | Immutable run contract: parsed spec (including `analysisMedia`, `analysisMediaFps`, `analysisMediaCases`, and `metricsFeedback`), package commit/dirty status (`git`), bundle repo state (`bundleGit`), seed and dataset access hashes, application provenance, library probes, agent resolution, and isolation details. For viewers: `defaultMetrics` (the metric shown first per dataset, [applications.md](applications.md#default-metric-for-viewers)) and, in a continuation, `continuation` (where the current definition starts and what changed, [run-options.md](run-options.md#continuing-a-run)) |
| `attempts/<uuid>/` | Authoritative per-attempt record (both admitted and rejected attempts; details below) |
| `trace.jsonl` | One JSON line per attempt, rebuilt from committed `attempts/<uuid>/event.json` files (includes `reportedVersion` and `context.computed`/`surfaced`) |
| `call_usage.jsonl` | One JSON line per agent call: kind (`generation`, `selection`, `summary`, `content`), agent, provider model, effort, input/cached/output tokens, turns, tool calls, timing, and any `limitRefusal` |
| `agent_call_failures.jsonl` | One line per failed agent or metric-worker call ([steps.md](steps.md)) |
| `tool_calls.log` | Tab-separated log of every `autosim` shim command run by agents (including refused commands): epoch, agent, iteration, args, call kind |
| `rollouts/` | Retained validation rollouts (`rollout`, with staged training rollouts for candidate residual cards) or input-target-prediction archives (`predict`) of admitted candidates and a bounded ring of rejected ones |
| `views/` | Plots, animations and data series of each admitted version from the application's views, and `views/manifest.json` ([views.md](views.md)) |
| `analysis-content/` | Generated math-to-code mappings, parameter tracking, run summary and plain-language summary (omitted when `--no-analysis-content` is passed; backfilled with `autosim analyze`) |
| `skill/` | Content-addressed copy of the reference tree given to the agent |
| `problem/<datasetId>/` | Copied scientific goal (`goal.json`, `metrics/goal.json`, `metrics/goal.py`, `setup/check.json`) when the application defines one |
| `application-seed.json` | Seed JSON generated from `--app` directories at run start |

## Inside `attempts/<uuid>/`

Each generation attempt receives a UUID before the agent starts, independent of admission or its later `<dataset>-v<n>` simulation ID:

- `manifest.json`: prompt hashes (`prompt.sha256`, `prompt.providerPrefixSha256`), executable hash, launch timing, isolation status, retry metadata, and provider cache-token totals (`cachedInputTokens` reflects provider prefix caching; no response is ever reused across iterations).
- `prompt.md`, `prompt_selection.md`, `prompt_summary.md`: exact prompt bytes sent to each call.
- `candidate.py` (or `candidate.jl`): candidate source (empty if no runnable program was produced).
- `reply_selection.md`, `reply_summary.md`: raw replies from the selection and write-up calls.
- `observations/dataset_observation.png`, `observations/candidate_residual.png`: workbench images shown to the modification call (plus `dataset_observation.mp4`, `candidate_rollout.mp4`, and write-up `media/` clips when opt-in `--analysis-media video` is set).
- `event.json`: committed trace event (including full `eval.fitParameters` and `eval.fitReturn`).
- `transcript.log` (when adapter wrote stdout), `provider/retry-NNN.{log,rollout.jsonl}` (last framework round), and `provider_generation/round-<R>.retry-<NNN>.{log,rollout.jsonl}` (every round, including preflight repair).
- Selection and write-up logs: `agent_log_<call>.log`, `agent_rollout_<call>.jsonl`, `provider_<call>/round-<R>.retry-<NNN>.{log,rollout.jsonl}`, and (on failure) `agent_call_<call>.json`.

Log size caps: generation provider logs cap at 4,000,000 characters per file (keeping the first 64,000 characters plus the tail); selection and write-up logs cap at 64,000,000 characters (head + tail).

## Durability and sandbox rules (internals)

- **Atomic writes:** Each attempt is staged in a temporary directory on the same filesystem, fsynced, and atomically renamed into `attempts/<uuid>/`. `trace.jsonl` is rebuilt from all committed `event.json` files and atomically replaced, so crashes cannot corrupt committed attempts.
- **Reduced agent environment (`agent-v1`):** Agent subprocesses inherit only basic process/network/locale variables, `AUTOSIM_*` settings, required provider credentials, and names listed in `agent.yaml` `secret_env`. Provenance records variable names only; secret values are redacted from logs, and candidates containing credentials are rejected.
- **Hidden bundle paths under `bubblewrap`:** Inside the Linux agent sandbox, `attempts/`, `rollouts/`, `views/`, `analysis-content/`, `trace.jsonl`, `run.json`, `metrics.json`, `summary.md`, `application-seed.json` (or `seed.json`), `problem/`, and `kb.sqlite*` are blanked (empty tmpfs mounts or `/dev/null` binds; `tool_calls.log` remains writable for the shim). Agents read a per-call filtered copy of the KB (`AUTOSIM_INTERNAL_KB`) created with `VACUUM INTO` and `secure_delete` with `test*`/`ood*` metrics stripped; only `simulation note` writes are merged back.
