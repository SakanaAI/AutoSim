# Agent prompts and their context

Reference of every agent call in a run, the exact prompt sections in order, where each section comes from, how it scales with archive size, and what tools the agent can access beyond the prompt. `src/analysis/promptsDoc.test.ts` checks that every quoted heading below matches the prompt builders.

Every prompt is saved in the run bundle (paths relative to the run directory):

| Call | Runs on | Prompt file | Builder | Expected reply |
|---|---|---|---|---|
| Selection | Iterations `2..N` per dataset | `attempts/<id>/prompt_selection.md` | `src/analysis/selectionPrompt.ts` | `### DESCRIPTION`, `### SELECTION`, `### PARENT` |
| Modification | Every iteration | `attempts/<id>/prompt.md` | `src/analysis/prompt.ts` | Program file + `proposal.json` |
| Modification repair | At most once after preflight refusal or missing program | `PROMPT_REPAIR.md` in working dir (logs under `attempts/<id>/provider_generation/`) | `src/analysis/agent.ts` | Same as modification |
| Evaluation write-up | Every iteration (admitted or rejected) | `attempts/<id>/prompt_summary.md` | `src/analysis/summaryPrompt.ts` | Plain text write-up (plus optional `### MATH-TO-CODE MAPPING`, `### DISCOVERIES OF THE RUN` and `### PLAIN SUMMARY OF THE SEARCH` sections unless `--no-analysis-content` is set) |

Each call runs in a fresh provider session; repair rounds resend the full prompt with repair instructions prepended (selection, write-up) or appended (modification).

## Modification call

Assembled by `buildAgentPromptDetailed` (`src/analysis/prompt.ts`) from context built in `runIteration` (`src/loop/discovery.ts`).

| Order | Section | Content | Source | Present when | Growth |
|---|---|---|---|---|---|
| 1 | `# Task: build a simulation for the dataset` | Title with dataset ID | | always | fixed |
| 2 | `## LANGUAGE: JULIA` | Julia rules and loadable packages | `src/analysis/languages/julia.ts`, package probe | `--simulation-lang julia` | fixed |
| 3 | `## STEP 1 — inspect the train-only visual dataset observation` | Instruction to inspect `dataset_observation.png` | Framework render of training frames | always | fixed |
| 4 | `## STEP` ... `inspect the exact candidate residual` | Instruction to inspect residual card of last admitted candidate | Replay of retained selection rollout | after first admission | fixed |
| 5 | `## Dataset description` | Problem statement | KB `datasets.description` (updated by selection unless goal is active) | always | replaced, not appended |
| 6 | `## The scientific goal of this search` | Question, hypothesis, criteria, goal metrics | `problem/<dataset>/goal.json` | dataset has a goal | fixed |
| 7 | `## Training data workspace (inspect, analyze, and test locally)` | Read-only `./train_data/` inventory and local `eval_train.py` command | `src/analysis/trainWorkspace.ts` | subprocess eval stages train workspace | fixed |
| 8 | Dataset's own heading | Dataset interface contract (for example spatial axis layout) | KB `datasets.promptContract` (`ProblemSpec.prompt_contract`) | dataset declares one | fixed |
| 9 | `## What a faithful simulator of this data must contain (rubric)` | Required components and known shortcuts | Seed rubric | dataset has a rubric | fixed |
| 10 | `## Reference implementation(s)` | Reference solver source to adapt | Seed references | dataset has references | fixed |
| 11 | `## Reference files in your working directory (optional reading)` | Pointer to `autosim/` skill tree | | always | fixed |
| 12 | `## rollout contract` | Signature, time semantics, `fit(train)` hook (for `predict` problems, replaced by paired-example `fit` / `predict` contract and library menu) | `src/analysis/promptCommon.ts`, `src/analysis/predictContract.ts`, `languages/*.ts` | always | fixed |
| 13 | `## Solver choice` | Solver guidance (available libraries in `environment.md`) | `prompt.ts` | always | fixed |
| 14 | `## Knowledge base tools` | Permitted `autosim` shim commands | `prompt.ts` | always | fixed |
| 15 | `## Observation workbench` | Train-only profile JSON, observe commands (omitted under agent sandbox), durable observations, `proposal.json` contract | `observe profile`; KB `observations` (last 12) | always | capped at 12 observations |
| 16 | `## First step — build the SIMPLEST base, not the whole simulator` | Root baseline instruction | `prompt.ts` | first iteration of dataset | fixed |
| 17 | `## Make ONE incremental change` | Incremental rule and library adoption exception | `prompt.ts` | building on a parent | lineages adopting a library |
| 18 | `## Trivial-baseline reference points` | Persistence and homogenizer train/validation RMSE | Controls scored at run start | always | fixed |
| 19 | `## Best-so-far per metric` | Best value and version ID per displayed metric | KB simulations | always | 1 line per metric |
| 20 | `## Error growth over the rollout horizon` | Per-step error curve of last scored attempt | Run state | after first scored attempt | fixed |
| 21 | `## Your last admitted increment did not change the computed trajectory` | Inert-increment warning | Run state | child matched parent output | fixed |
| 22 | `## Parent simulation for this iteration (improve on it)` | Parent metrics (train, validation, generalization gap), per-channel RMSE, diagnostics, and full source | KB simulation chosen by selection | building on a parent | parent source length |
| 23 | `## Related simulations in the KB` | Up to 5 related version IDs and tags | KB (lexical match + recent) | always | capped at 5 |
| 24 | `## Prior art from other datasets (techniques you may transfer)` | Up to 3 versions from other datasets | KB lexical match | always | capped at 3 |
| 25 | `## Optional simulator-capability implementation` | Up to 8 reusable capability entries | KB capabilities | always | capped at 8 |
| 26 | `## Reusable calibrations (fit code)` | Up to 3 harvested `fit()` implementations | KB `calibrations` | always | capped at 3 |
| 27 | `## Analyses — why prior simulations on this dataset erred` | Last 3 attempt analyses | KB `analyses` | always | capped at 3 |
| 28 | `## Development log for this problem` | Development journal | KB journal (last 8,000 chars) | always | capped at 8,000 chars |
| 29 | `## What we've discovered about this dataset (from the data)` | Recorded data facts | KB `datasets.discovered` (last 12) | always | capped at 12 |
| 30 | `## Known dead-ends (do not repeat)` | Recorded dead ends | KB `datasets.deadEnds` (last 24) | always | capped at 24 |
| 31 | `## Consult the KB before you write` | Reminder to use prior KB context | | always | fixed |
| 32 | `## Output` | Output files, `proposal.json`, root requirements | | always | fixed |

**Repair round:** On a preflight refusal (malformed code or `proposal.json`, or source > 128 KiB), AutoSim appends `## Workbench preflight correction (one bounded retry)` naming the refusal and file status. For `proposal.json` errors, it appends ``### `proposal.json` `` listing each failing field, stripped keys, and a minimal valid example from `src/protocol/proposalProtocol.ts`.

## Selection call

Built by `buildSelectionPrompt` (`src/analysis/selectionPrompt.ts`).

| Order | Section | Content | Source | Present when | Growth |
|---|---|---|---|---|---|
| 1 | `# Review the work so far on` | Title and tool-use instruction | | always | fixed |
| 2 | `## The problem, as currently understood` | Problem statement and channels | KB `datasets.description` (fixed when a goal is set) | always | replaced |
| 3 | `## The scientific goal of this search` | Goal text and metrics | Goal record | dataset has a goal | fixed |
| 4 | `## The development journal so far` | Selection and tried entries | KB journal (last 8,000 chars) | always | capped at 8,000 chars |
| 5 | `## What the search has established about the data` | Data facts | KB (last 12) | when any | capped at 12 |
| 6 | `## Directions already recorded as exhausted` | Dead ends | KB (last 24) | when any | capped at 24 |
| 7 | `## Recent diagnoses` | Last 3 analyses | KB `analyses` | when any | capped at 3 |
| 8 | `## Every simulation built for this problem so far` | One line per version (parents, tags, failure mode, metrics) | KB simulations | always | 1 line per version |
| 9 | ``### Read before you choose — the `autosim` tools are available to you now`` | Shim commands | | always | fixed |
| 10 | `## Measurements, as reference points` | Per-metric bests and trivial controls | KB, run start | when any | 1 line per metric |
| 11 | `## Fits on the declared training subsets` | Fitted parameters and validation/held-out RMSE per declared training subset | `src/analysis/refitSelection.ts`, `src/analysis/predictContract.ts` | `predict` dataset with `refitSplits` | up to 4 versions |
| 12 | `## Training data workspace` | Notice of read-only `./train_data/` mount for inspection | `src/analysis/trainWorkspace.ts` | train workspace mounted | fixed |
| 13 | `## What to produce` | Required reply sections | | always | fixed |

## Evaluation write-up call

Built by `buildSummaryPrompt` (`src/analysis/summaryPrompt.ts`).

| Order | Section | Content | Source | Present when | Growth |
|---|---|---|---|---|---|
| 1 | `# Write the summary for` or `# Record what was tried on` | Title (admitted or rejected) | | always | fixed |
| 2 | `## The scientific goal of this search` | Goal text and metrics | Goal record | dataset has a goal | fixed |
| 3 | `## The candidate` | Parent ID, stated intent, full candidate source | This attempt | always | candidate source length |
| 4 | `## How it scored` | Metrics vs parent (train and validation), diagnostics, rejection message | This evaluation | always | fixed |
| 5 | `## Video comparison of original data vs simulation` | Staged side-by-side `Data` / `Simulation` / `\|error\|` MP4 paths and inspection instructions | Rendered rollout replay | when `--analysis-media video` | 1 line per clip |
| 6 | `## Training data workspace` | Notice of read-only `./train_data/` mount for inspection | `src/analysis/trainWorkspace.ts` | train workspace mounted | fixed |
| 7 | `## What to produce` | Reply instructions | | always | fixed |
| 8 | `## Math-to-code mapping of this version` | Problem, parent mapping, fit record, and `### MATH-TO-CODE MAPPING` JSON schema | `src/analysisContent/prompts.ts` | admitted attempts unless `--no-analysis-content` | fixed + parent terms |
| 9 | `## Discoveries of the run so far` | Run version table, best version equations, limits, and the `### DISCOVERIES OF THE RUN` and `### PLAIN SUMMARY OF THE SEARCH` instructions | `src/analysisContent/prompts.ts` | when discoveries rewrite is due unless `--no-analysis-content` | 1 line per version |

## What the agent can access beyond the prompt

- **Working directory files:** `PROMPT.md` (and `PROMPT_REPAIR.md` on repair). When subprocess evaluation stages the training split, selection, modification, and write-up working directories also contain a read-only `./train_data/` workspace (`train_samples.npz`, `metadata.json`, `load_train.py`, `eval_train.py`). Modification calls also get workbench images (`dataset_observation.png`, residual image), `available_capabilities/`, and the reference tree (`AGENTS.md`, `autosim/SKILL.md`, `autosim/references/{contract,environment,evaluation,kb,observation,capabilities}.md`, mirrored in `skill/autosim/`). When `--analysis-media video` is set, modification calls also receive `dataset_observation.mp4` and `candidate_rollout.mp4`, and write-up calls receive `media/` and `media.txt` (path exported in `AUTOSIM_INTERNAL_AGENT_MEDIA`).
- **Metrics feedback (`--metrics-feedback minimal`):** Withholds specialized dynamics, spectral, correlation, variance, and domain forecast-skill metrics from prompts and the filtered agent KB view, leaving `valRmse` and `trainRmse` (plus rendered comparison videos when `--analysis-media video` is set) while full metrics continue to be stored in the primary `kb.sqlite` and `trace.jsonl`.
- **The `autosim` shim (`src/analysis/shimGuard.ts`):** Exposes only read-only KB/workbench commands (`kb status`, `kb query`, `dataset ls`, `simulation ls|show|best`, `analysis ls`, `calibration ls|show`, `observation ls|show`, `observe profile|operator|binned|residual`, `kb capability ls`), plus `simulation note` in modification calls. Under the Linux agent sandbox, data directories are hidden so `observe` commands are omitted from prompts. All shim calls are logged to `tool_calls.log`.
- **Filtered KB copy:** The shim reads a per-call copy (`AUTOSIM_INTERNAL_KB`) with `test*` and `ood*` metrics stripped; under `bubblewrap`, the real `kb.sqlite*` files are blanked. On macOS without `bubblewrap`, local KB files remain accessible by path.
- **Network access:** Agents keep network access (required for their model provider, and allowing literature lookup). Candidate programs run without network under `bubblewrap`. Held-out targets and dataset files stay hidden under the sandbox.
