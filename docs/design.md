# Design of AutoSim

Architecture overview of the search loop, reported-version selection, admission tiers, trust boundaries, and knowledge base (KB). For installation and daily use, start with [README.md](../README.md) and [glossary.md](glossary.md).

![System overview: the TypeScript control plane and the Python data plane, joined by JSON](diagrams/system-overview.svg)

## The search loop

Each admitted simulation is an executable program version for one dataset. Parent-child lineage edges form a tree (or forest) in the KB; every admitted version remains available, so the search can branch from or return to any earlier version.

```mermaid
flowchart LR
  tree["Current simulation tree"] --> choose["Select parent and direction"]
  choose --> propose["Agent proposes one candidate"]
  observations["Staged ./train_data/ and trusted observations"] --> propose
  propose --> preflight["Validate source and declarations"]
  preflight --> eval["Trusted evaluation against train and hidden val"]
  eval --> gate{"Admission gate"}
  gate -- admit --> add["Add Simulation, Analysis, and Lineage"]
  gate -- reject --> reject["Record attempt and dead-end evidence"]
  add --> tree
  reject --> tree
```

Each iteration runs these steps (prompt details in [docs/prompts.md](prompts.md)):

1. **Selection (from iteration 2 onward):** A separate agent call reads the version tree (and read-only `./train_data/` when staged), picks the parent version, writes a `selection` entry (up to 400 chars) to the append-only `journal` table, and updates the dataset description (stored in the journal only when a scientific goal is active).
2. **Context and generation:** AutoSim builds context from the dataset, parent, active simulations, recent analyses, calibrations, observations, dead ends, and the last 8,000 characters of the journal, and mounts `./train_data/` read-only into the working directory when staged. Iteration 0 asks for the simplest baseline; later iterations make one incremental change.
3. **Preflight validation:** Checks the candidate contract, source size (<= 128 KiB), and `proposal.json` (stripping unknown keys and normalizing direction spellings, logged in `proposalNormalization`). One bounded repair round is allowed. If only `proposal.json` still fails after repair, evaluation proceeds with `proposalWaived`.
4. **Trusted evaluation:** Runs the candidate in an isolated child process and scores predictions against both `train` and hidden `val` targets every iteration (`train*` and `val*` metrics), staging train and validation rollouts for residual cards under `rollout`.
5. **Admission and recording:** TypeScript applies the admission gate on validation metrics, runs the write-up call (with read-only `./train_data/` available, adding a `tried` journal entry if rejected), and atomically commits the attempt, lineage, analysis, and exploration marks (`changeKind`, `fitEffect`, and `lostCause` for failed attempts; defined in [exploration-measures.md](exploration-measures.md)).

## Selection and the reported version

**Admission** decides whether a version enters the KB; **selection** chooses which admitted version is reported and evaluated on held-out test data.

The selection score is the dataset metric hook's `objective(values)` if defined, else validation RMSE (lower is better). One shared rule chooses the reported version across run end, held-out test, `summary.md`, `metrics.json`, `simulation best`, `kb status`, and `viz graph`:

1. Take admitted versions whose validation rollout stayed finite, whose `valDynamicsPenalty < 0.7` (rollout temporal variance tracks the data), and whose code is not labelled a persistence copy (`codeGenuine != 0`).
2. Pick the lowest selection score among them. If none qualify, fall back to the lowest score among all admitted versions.

Notes on this rule:
- The evaluator labels a program `persistence` only when it has no time-stepping loop and every predicted step matches an input frame within relative RMS `1e-6`. Closed-form analytical solvers are labelled `genuine`.
- Setting `penalties.dynamics: false` in the application's metric file disables the dynamics and code-copy conditions.
- The rule is stored in the KB so later inspection commands agree. Lower-scoring versions skipped by the gate are listed with reasons in `summary.md`, `metrics.json` (`skippedVersions`), `trace.jsonl`, and stderr (`[select]`).

## Admission tiers

AutoSim admits any candidate that reaches tier `execution`. All four stored `mcTier` levels:

| Tier | Meaning |
|---|---|
| `none` | Failed to execute or returned the wrong shape (rejected) |
| `execution` | Executed and returned the expected shape (admitted) |
| `mc1_finite` | Finite rollout with temporal amplitude within `0.5` to `2.5` times the target over the selection horizon |
| `error` | Meets `mc1_finite`, validation RMSE <= `1e5`, stability ratio <= `1000`, and conservation drifts <= `1e5` (printed as `error_bounded` in run logs; this is the highest passing tier) |

## Architecture and trust boundaries

AutoSim owns dataset access, scoring, admission, durable state, and provenance. The trusted evaluator withholds validation and test targets from candidate programs and agent prompts. Preventing the coding agent process itself from reading held-out data files requires the Linux `bubblewrap` sandbox with data stored inside hidden application roots (or listed in `AUTOSIM_SANDBOX_HIDE`).

```mermaid
flowchart LR
  operator["Human / operator"] --> cli["autosim CLI"]
  agent["Headless coding agent"] <--> analysis["Analysis dispatcher"]

  subgraph control["TypeScript control plane · Node 22+"]
    cli --> loop["Discovery loop"]
    loop <--> analysis
    loop <--> kb[("SQLite KB\nsingle writer")]
    loop --> bundle["Auditable run bundle"]
  end

  subgraph data["Python data plane"]
    parent["Trusted evaluator parent\nloads data and scores"]
    child["Untrusted Python/Julia child\nrollout or predict + optional fit"]
    observe["Trusted observation tools"]
    parent <--> child
  end

  loop -- "typed JSON" --> parent
  parent -- "metrics + diagnostics" --> loop
  loop -. "bounded requests" .-> observe
  observe -. "structured evidence" .-> loop
```

## Problem protocols (`rollout` and `predict`)

AutoSim supports two evaluation protocols declared on `ProblemSpec` / `datasets.protocol`:

- **`rollout` (default):** Autoregressive trajectory simulation (`rollout(initial_window, scalars, dt, n_steps)` with optional `fit(train)` and `static_fields`). Scored against persistence and homogenizer reference controls with temporal dynamics, variance, and horizon diagnostics.
- **`predict`:** Non-autoregressive paired input-output regression (`predict(x)` / `predict(inputs)` with optional `fit(train)`). Has no time axis or rollout horizon, uses a `train_mean` reference control instead of persistence/homogenizer, reports `valNormalizedRmse` alongside `valRmse` and custom problem metrics, supports `observe binned` and `observe residual` in place of operator/image cards, and skips rollout-only temporal gates (`dynamicsGate`, `terminalHorizon`).

- **Control plane (`src/`):** CLI, Zod schemas, `node:sqlite` KB (single writer), retrieval, selection, agent dispatch, bundles, and `viz` export.
- **Data plane (`py/`):** Dataset registry, seed generation, trusted evaluator and observation tools, sandboxed candidate runner, scorer, and rollout renderer (never open the KB), plus the viewer data of `autosim viz ui` (`py/autosim_render/viewer_data.py`, which reads a read-only copy of the KB).
- **Agent (`adapters/headless.sh` or custom executable):** Receives prompts and writes candidate files.
- **Viewer export:** `autosim viz export <run-dir> --out <dir>` reads a run directory and writes the data of the results page ([viewer-data.md](protocols/viewer-data.md)).

## Isolation: candidates, agents, and the KB

![Evaluation isolation: the trusted parent holds the targets, the sandboxed child gets inputs only](diagrams/eval-isolation.svg)

### Candidate evaluation sandbox

- **Linux (`bubblewrap`):** The untrusted child runs with no network and dataset roots replaced by empty mounts. CPU and wall limits default to 1 hour (`AUTOSIM_EVAL_CPU_SECONDS`, `AUTOSIM_EVAL_WALL_SECONDS`).
- **macOS (no `bubblewrap`):** Python candidates run under a weaker CPython audit-hook guard with a warning (useful for local checks, not kernel isolation). Julia candidates (`juliacall`) are refused without `bubblewrap`.
- **Julia environment:** Runs in `<venv>/julia_env` (or `PYTHON_JULIAPKG_PROJECT`) with precompiled depot `AUTOSIM_JULIA_DEPOT` (default `~/.julia`) bound read-write. Per-run library probes (`autosim_eval libraries` and `julia-libraries`) record available solvers and optimizers in `run.json` (`env.libraryProbes`).

### Agent sandbox and filtered KB copy

- **Linux (`bubblewrap`):** Every agent call runs in a mount namespace that blanks application directories, their Git repositories, seed data roots, `AUTOSIM_SANDBOX_HIDE` paths, scratch/split caches, other run bundles, and the current bundle's `attempts/`, `rollouts/`, `views/`, `analysis-content/`, `problem/`, `trace.jsonl`, `run.json`, `metrics.json`, `summary.md`, `application-seed.json`, and `kb.sqlite*` (`tool_calls.log` stays writable for the shim). When subprocess evaluation stages the training split (`python -m autosim_eval stage-train`, setting `AUTOSIM_INTERNAL_EVAL_SPLITS=train`), AutoSim hardens that staged directory (`0555`/`0444`) and binds it read-only (`--ro-bind`) at `./train_data/` inside each selection, modification, and write-up working directory (`train_samples.npz`, `metadata.json`, `load_train.py`, `eval_train.py`) for both `rollout` and `predict` problems. The agent keeps network access to reach its model provider and normal host read/write outside the hidden paths and `./train_data/`.
- **Unsandboxed fallback (`macOS` / no `bubblewrap`):** When `bubblewrap` is off, AutoSim attaches `./train_data/` as a symlink to the hardened (`0555`/`0444`) staged training directory while the agent keeps normal user filesystem permissions.
- **Per-call KB copy:** The `autosim` shim reads a filtered copy (`AUTOSIM_INTERNAL_KB`) with all `test*` and `ood*` values stripped. In modification calls, `simulation note` writes are merged back to the real KB after the call; all other edits are discarded. Selection and write-up calls get a read-only shim. If the copy fails, the call runs without KB reads (`kbCopyFailure`).
- **macOS:** Without `bubblewrap`, the filtered copy is the only guard; the agent runs with your account permissions and can access local paths directly.
- **Read-only inspection:** CLI inspection commands open SQLite read-only without creating `-wal` or `-shm` files, so they are safe on live runs.

## Core KB records

| Record | Purpose |
|---|---|
| `Dataset` | Access code, dynamic/static field contracts, description, rubric, metric registry, discovered facts, dead ends |
| `Simulation` | Candidate source, framework scores and metrics, `mcTier`, capability links, provenance (belongs to one Dataset) |
| `Analysis` | Findings, diagnostics, parent comparison, proposed change, cited observations, produced Simulation (if admitted) |
| `Observation` | Bounded train-only or sanitized validation evidence produced by the observation workbench |
| `Calibration` | Reusable train-only `fit()` code harvested from admitted simulations |
| `Lineage` | Directed parent-to-child edges between Simulations |
| `Capability` | Optional content-addressed reusable source module plus typed configuration (`candidate.json`); standard runs default to inline programs |

Records are never deleted. The only in-place updates are `datasets.description` rewritten by selection calls (disabled when a scientific goal is active) and optional `simulation note` annotations.

## Precision and scratch space

- **Comparable measurements:** Scored fields, selection horizon, candidate language, and metric battery are recorded in `run.json`.
- **Precision:** Decoded field tensors are `float32`; scalars, `dt`, scorer arithmetic, and candidate working precision may use `float64`.
- **Scratch space:** Split caches (capped at 64 GiB) and per-eval arrays use `$TMPDIR` by default (override per-eval scratch with `AUTOSIM_EVAL_SCRATCH_DIR`; concurrency via `AUTOSIM_EVAL_CONCURRENCY`, default `4`). AutoSim cleans up its own temp directories on normal or catchable-signal exits.
