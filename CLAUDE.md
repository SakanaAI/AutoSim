# CLAUDE.md

Guidance for coding agents and contributors working in this repository.

AutoSim discovers simulation code from trajectory data. A coding agent proposes `rollout()` programs
in Python or Julia, the framework evaluates and admits them, and admitted simulations accumulate in a
SQLite knowledge base (KB) that is shared across the datasets of a run. The command is `autosim`.
`README.md` covers installation and use; `docs/design.md` describes the loop, admission, trust
boundaries, and records; `docs/run-bundle.md` documents the files a run writes; `docs/` also holds
the guides (installation, coding agents, applications, glossary, run options, prompts, run steps,
the viewer) and the viewer data protocol.

## Commands

```sh
npm install && npm run build      # tsc -p . → dist/ (gitignored; build before using the CLI)
npm test                          # vitest run (all src/**/*.test.ts)
npm test -- src/loop/discovery.test.ts        # one test file
npx vitest run -t "admits the rotation"       # one test by name substring
npm run typecheck                 # tsc --noEmit
npx tsx src/cli/index.ts <args>   # run the CLI from source without building
node dist/cli/main.js <args>      # run the built CLI (what `autosim` resolves to: the Node check, then index.js)
```

The Python data plane runs with the interpreter named in `AUTOSIM_EVAL_PYTHON`. `autosim setup --extras
test` creates one with the test dependencies (`py/requirements-test.txt`):

```sh
( cd py && "$AUTOSIM_EVAL_PYTHON" -m pytest autosim_eval/tests autosim_render/tests tests -q )   # the Python suite
( cd py && "$AUTOSIM_EVAL_PYTHON" -m pytest autosim_eval/tests/test_runner.py -k sandbox )   # one test
( cd py && "$AUTOSIM_EVAL_PYTHON" -m autosim_eval libraries )   # which optional libraries import
```

Several vitest suites start the evaluator and the built CLI, so export `AUTOSIM_EVAL_PYTHON` and run
`npm run build` before `npm test`. Run one suite at a time on a laptop: `npm test` uses 4 workers by
default (`AUTOSIM_TEST_WORKERS=<n>` changes it). A vitest run in which no test ran exits 1; check the
"Tests N passed" line.

There is no linter. Strict TypeScript with `noUncheckedIndexedAccess` is the static check; test files
are excluded from `npm run typecheck`. Node 22.13 or newer is required (the KB uses the built-in
`node:sqlite`).

## Local development

- The hermetic `rotation` dataset (built into `py/seed_kb.py`, no data files) is the fastest case for
  loop, gate and agent-wiring changes. `examples/damped-wave/` is a small starter application (a
  damped travelling wave) with data, loaded with `--app`; its exact program
  `autosim/tools/reference_damped_wave.py` is never given to the agent and serves the install
  check. `examples/plankton-patches/` generates a synthetic
  two-field dataset at staging time; its generating model `autosim/tools/reference_plankton.py` is
  never given to the agent. `examples/driven-oscillator/` is a minimal `predict`-protocol starter application
  (`fit` + `predict`, no autoregressive rollout). `examples/turbulent-radiative-layer-2d/` is a paper dataset of The Well
  (needs `autosim setup --extras well` and a download).
- Without bubblewrap (always on macOS), Python candidates run under a weaker in-process guard with a
  warning, and Julia candidates are refused. `AUTOSIM_AGENT_SANDBOX=none` turns off the agent sandbox
  without a warning.
- `py/seed_kb.py` writes each dataset's data location into its access code. `autosim run --app`
  generates the seed at the start of each run; a seed file passed with `--seed` must be generated
  again after a data root moves.
- A test agent is any executable given to `--agent`: AutoSim runs it with no arguments, the prompt
  on stdin, and reads the solution file it writes (`docs/coding-agents.md`, "Writing your own
  adapter"; examples in `src/fixtures/workbenchRun.ts`).

## Architecture invariants

Preserve these when changing code.

- **Two planes across a JSON boundary.** The TypeScript control plane (`src/`) owns all state and
  orchestration. Stateless Python evaluator, observation, and render subprocesses
  (`py/autosim_eval/`, `py/autosim_render/`) do the numerical work and never open the KB; the viewer
  data (`py/autosim_render/viewer_data.py`) reads a read-only copy of it. They communicate across the
  eval boundary through JSON validated by the Zod schemas in `src/protocol/` (`evalProtocol`,
  `records`, `seed`, `runspec`). The evaluator (`src/eval/`) and the analysis method (`src/analysis/`)
  are injected into the loop, so tests replace both with stubs.
- **TypeScript is the only KB writer** (`src/kb/store.ts`). An agent call reads a per-call copy of the
  KB through the `autosim` shim on `PATH` (`src/analysis/shimGuard.ts`, `src/analysis/agentKbView.ts`);
  its one write verb, `simulation note`, is copied back by the framework. No agent can write a score.
- **The framework owns scoring and admission.** Scores are computed by the trusted evaluator on both
  `train` and held-out `val` splits every iteration (`train*` and `val*` metrics); agents read
  only `./train_data/` when subprocess evaluation is active. The gate (`src/selection/criterion.ts`)
  admits a candidate that reaches the tier `execution` (tiers `none < execution < mc1_finite < error`).
- **Evaluation isolation is parent and child** (`src/eval/subprocess.ts`, `py/autosim_eval/`). The parent
  runs the dataset access code, holds the validation and test targets and scores; the child
  (`python -m autosim_eval simulation-run` for `rollout`, or `predict-run` for `predict`) runs the candidate's
  `rollout` or `predict` entry function and optional `fit(train)`.
  Under bubblewrap the child sees empty dataset roots.
- **Agents run through one adapter.** `adapters/headless.sh` starts every coding agent through the
  headless CLI; an agent spec is `<harness>[:<model>][@<effort>]` (`docs/coding-agents.md`). Any other
  executable given to `--agent` is the user's own adapter. The candidate is `simulation.py` (default)
  or `simulation.jl` under `--simulation-lang julia` (`src/analysis/languages/`).
- **The candidate owns the time loop.** It defines `rollout(initial_window, scalars, dt, n_steps[,
  static_fields])` returning `[n_steps, *spatial, fields]` (`docs/design.md`).
  Static fields are inputs, never scored channels.
- **The KB starts without simulations.** It holds datasets with their descriptions, rubrics and
  reference sources (shown to the agent when the dataset has them); reference sources are context, never
  seed simulations. Record types: dataset, simulation, analysis, observation, calibration, lineage,
  capability (`docs/design.md`, "Core records").

## Repository map

```text
src/
  cli/           autosim command tree (src/cli/index.ts)
  protocol/      Zod schemas for specs, records, eval, proposals, and exports
  kb/            SQLite persistence (the only KB writer)
  retrieval/     lexical retrieval over KB text
  analysis/      agent calls, prompts, train workspace staging, sandbox, the autosim shim, the observation workbench
  analysisContent/ math-to-code mapping, parameter tracking, and discoveries generation
  agents/        agent specs, launching-agent detection, and resolution
  config/        agent.yaml and run spec loading
  selection/     admission criteria, the dynamics gate, the reported version
  eval/          TypeScript clients for the stub and the Python evaluator
  observation/   trusted observation orchestration
  explore/       change kinds and run-end exploration measures
  goal/          scientific goals and goal metrics
  loop/          discovery loop, run bundle, artifact retention
  viz/           graph report, rollout adapters, viewer data export, the viewer server of `viz ui`
  util/          Python plane location and small helpers
  fixtures/      test fixtures (release prompt snapshot, capability bundles, run specs)
py/
  dataset_registry.py   problem specifications of the application directories
  seed_kb.py            emits the seed JSON; never writes SQLite
  autosim_eval/         trusted evaluator, stage-train workspace builder, observations, scorer, and sandbox child
  autosim_render/       rollout replay and rendering for the viz commands
  tests/                tests of the registry, the seed and the application loader
viewer/                 the viewer page of `autosim viz ui` (static HTML, CSS and JavaScript modules)
adapters/headless.sh    the agent adapter (every agent through the headless CLI)
examples/               the example applications (damped-wave starter, plankton patches, turbulent
                        radiative layer) and local-LLM setup recipes
fixtures/               fit-detection fixtures shared by both planes
skills/                 bundled Agent Skills installed via `autosim skills install`
plugins/                Claude (`plugins/claude/`) and Codex (`plugins/codex/`) desktop plugin bundles
docs/                   guides, design, run bundle, viewer data protocol
```

## The discovery loop

A run is a `RunSpec` (`src/protocol/runspec.ts`): an ordered list of datasets, each searched with the
same `--iterations` budget on one shared KB. Each iteration (`src/loop/discovery.ts`) evaluates
candidates on `["val", "train"]` and makes three agent calls (with read-only `./train_data/`
mounted under subprocess evaluation): a selection call reads the dataset's simulation tree,
chooses the parent and rewrites the dataset description and development log (skipped on a dataset's
first iteration); a modification call receives the parent, related simulations, prior work on other
datasets and the dead ends, and writes one candidate; after evaluation and the gate, a write-up
call describes the attempt. The loop then stores the simulation, its calibration, analysis and
lineage; every admitted simulation stays active.
`autosim run --kb <dir>/kb.sqlite` writes the run bundle beside the KB (`src/loop/bundle.ts`):
`run.json`, `attempts/`, `trace.jsonl`, `metrics.json` and `summary.md`. Opt-in video mode (`--analysis-media video`, off by default due to higher token usage, optionally paired with `--metrics-feedback minimal`) stages observation/rollout MP4s for video-capable agents and is recorded in `run.json`, `summary.md`, and the viewer. The prompts are listed in
`docs/prompts.md`; the run in steps (`autosim init`, `autosim iter`) in `docs/steps.md`.

## Applications

Datasets come from application directories loaded with `--app` (`docs/applications.md`):
`py/dataset_registry.py` reads their problem specifications, and `py/seed_kb.py` turns them into the
seed JSON that `autosim run --seed` loads. Problem-specific code belongs in the application
directory, never in `src/` or `py/`.

## Repository rules

- No heavy binaries in Git: no rendered media, result plots, KB files or run bundles.
- No internal work records: no design-decision logs, agent notes, experiment findings or roadmaps.
  Documentation describes the software as it ships, and comments carry the reasoning they need.
- When the documentation and the code disagree, follow the conventions of the existing code and
  report the disagreement.
- Commit messages are one line, `type(scope): <short description under 50 characters>`, with no body
  and no trailers.
