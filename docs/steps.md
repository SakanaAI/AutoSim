# Running a search in steps

`autosim run` executes an entire search in one process. Use `autosim init` and `autosim iter` when you want to drive a search one iteration per process (for example from a notebook or a job script), keeping all state in `kb.sqlite`.

```sh
# Copy and stage the damped-wave example
autosim example copy template --stage

# Prepare once, then step one iteration at a time
mkdir -p runs/r1
autosim init --kb runs/r1/kb.sqlite --app template/autosim --datasets damped_wave --iterations 3
autosim iter --kb runs/r1/kb.sqlite     # iteration 1
autosim iter --kb runs/r1/kb.sqlite     # iteration 2
autosim iter --kb runs/r1/kb.sqlite     # iteration 3 + held-out test
autosim iter --kb runs/r1/kb.sqlite     # exit 3: run is already complete
```

To run a prepared search to completion in a shell loop:

```sh
while autosim iter --kb runs/r1/kb.sqlite --quiet > /dev/null; do :; done
```

Each `iter` call uses the run's coding agent ([coding-agents.md](coding-agents.md)) and needs the same environment (`PATH`, `AUTOSIM_EVAL_PYTHON`, and any data-root variables) as `autosim run`. Application directories (`--app`) are stored as absolute paths in the KB and re-exported on every step.

## Commands

### `autosim init`

`autosim init --kb <dir>/kb.sqlite [options]` accepts every option of `autosim run` ([run-options.md](run-options.md)):

1. Refuses a directory that already holds a run, or a KB without `run.json` left by a start that did not finish. A start that fails before `run.json` removes the files it wrote.
2. Creates and seeds `kb.sqlite`, writes `run.json`, and checks scientific goal metrics if present.
3. Evaluates the first dataset's two baseline controls (persistence and homogenizer) as a startup health check.
4. Saves the run configuration and cursor into `kb_meta` without running any iterations.

Outputs one JSON object on stdout: `{kb, runId, step: "init", iterations: [], cursor}`.

### `autosim iter`

`autosim iter --kb <dir>/kb.sqlite [--quiet] [--verbose]` executes the next iteration using the same loop as `autosim run`:

- Appends the attempt to `attempts/` and `trace.jsonl`, and rewrites `metrics.json` and `summary.md`.
- Scores the held-out test split on the final iteration of each dataset.
- Verifies SHA-256 hashes of the application's `metrics/*.json` and `metrics/*.py` (and `problem/<id>/` goal directory if present) against `init`; refuses to continue if metric definitions changed.

Outputs one JSON object on stdout: `{kb, runId, step: "iter", iterations: [<log>], cursor}`.

### `autosim evaluate`

Score a single standalone program on the validation split without modifying any KB or run bundle:

```sh
autosim evaluate --kb runs/r1/kb.sqlite --program simulation.py
autosim evaluate --app template/autosim --datasets damped_wave --program template/autosim/tools/reference_damped_wave.py
```

- Reads the problem from `--kb` (including goal metrics if the run has a goal) or from `--app`/`--datasets`/`--seed` (selecting `--dataset <id>`, default first).
- Infers language from `.py` or `.jl`, runs `fit(train)` if defined, and computes `objectiveScore` using the problem's objective.
- Prints `{program, datasetId, language, fit, scored, evaluation}` as JSON. Exits `0` if scored with a finite validation RMSE, `4` otherwise.

## Exit codes

| Code | `init` | `iter` |
|---|---|---|
| `0` | Run prepared | One iteration completed |
| `1` | Application code failed its check (nothing written) | |
| `3` | | Run already complete; nothing written |
| `23` | Baseline controls or metric worker preflight failed | Infrastructure failure |
| `24` | | Stalled search (5 consecutive identical rejections) |
| `25` | | Two consecutive iterations with a failed agent or metric-worker call |
| `26` | | Agent failure: authentication refused, unknown model, or agent CLI missing or crashing |
| `75` | | Provider usage-limit refusal |

Any other non-zero exit code indicates a CLI or state error (message on stderr). `autosim evaluate` exits `0` (scored) or `4` (not scored).

## Interruption, equivalence, and stored state

- **Crash safety:** `init` writes no iterations (delete the directory and re-run if interrupted). `iter` advances `autosim.run.cursor` only after finishing an iteration, so a killed `iter` re-runs that iteration on retry (any attempt already committed stays in `attempts/`). Repeating `iter` after completion always exits `3`.
- **Equivalence with `autosim run`:** Running `init` + `iter` produces the same simulations, trace events, baseline checks, and stall detection as `autosim run` (`src/cli/commands/steps.test.ts`), except timing and token totals in `metrics.json` reflect the last step.
- **State in `kb_meta`:** `init` and `iter` store `autosim.run.spec`, `autosim.run.options` (with metric-file hashes; never secret values), `autosim.run.cursor`, `autosim.run.iterations`, `autosim.run.carry` (last admitted rollout, horizon profile, inert-increment marker, counters, controls), `autosim.run.environment` (library probes and skill tree), and `autosim.goal.<datasetId>`.

## Automatic stops: usage limits and failed calls

### Provider usage limit (exit `75`)

Detected when the adapter exits `75` with `AUTOSIM_INTERNAL_AGENT_USAGE_LIMIT <UTC> <message>` or when the provider log contains a usage-limit refusal (`src/analysis/usageLimit.ts`).

- The interrupted iteration is rolled back (no attempt, simulation, or journal entry recorded).
- `metrics.json` records `status: "providerUsageLimit"` and `stopped` metadata; `call_usage.jsonl` records `limitRefusal`.
- The log ends with the command to type next: `autosim iter --kb <kb>` for step runs. For `autosim run`, the same command with `--previous-kb <kb>` and a new `--kb` when the run recorded a version of its datasets, else the same command with a new `--kb` (a continuation from a KB without a version is refused).

### Agent failure (exit `26`)

Detected when the adapter exits `77` with `AUTOSIM_INTERNAL_AGENT_AUTH_FAILED <UTC> <message>` (the provider refused the agent's credentials) or `78` with `AUTOSIM_INTERNAL_AGENT_MODEL_NOT_FOUND <UTC> <message>` (the agent CLI or its provider does not know the model), when the agent CLI cannot be executed, or when it exits with an error on every attempt of a call (`src/agents/failure.ts`).

- The run stops at that call: no repair round, no write-up call, no next iteration. The interrupted iteration is rolled back, as for a usage limit.
- stderr names the call, the provider's message and the fix (for example `claude auth login`); `metrics.json` records `status: "agentFailure"` and `error`.
- The log ends with the command to type next, as for a usage limit.

### Consecutive failed calls (exit `25`)

Triggers when two consecutive iterations have a failed generation, selection, or sandboxed metric-worker call (an evaluated candidate that fails admission is a valid result and resets the counter). A write-up failure alone on an iteration that produced and evaluated a candidate is non-fatal and stays recorded in `trace.jsonl` without stopping the run.

- Failed iterations remain recorded in `trace.jsonl` (`failedCalls`), `agent_call_failures.jsonl`, and (for selection/write-up) `attempts/<id>/agent_call_<call>.json` (exit status, duration, redacted 8,000-character stdout/stderr tails).
- `metrics.json` records `status: "failedAgentCalls"` and `stopped`; the final log line prints the command to type next, as for a usage limit.
