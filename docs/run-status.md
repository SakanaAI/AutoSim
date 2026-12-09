# Run progress and `status.json`

While a run works, AutoSim prints its progress on stderr and keeps a live status file, `status.json`,
in the run directory beside `kb.sqlite`. A person reads the terminal; a viewer or a script polls
`status.json`. Both report the same facts.

## Terminal progress

Before the steps, the run prints the `[agent]` line (the agent, model and effort it calls) and the
`[check]` lines of the application check. It then seeds the KB, probes the environment, checks the
goal metrics and writes `run.json`; `status.json` names this time `preparing the run` (phase key
`preparing`), and the terminal prints no line for it. Each step prints one line when it starts and
one when it ends. The steps are:

| Step | What happens | Agent call |
|---|---|---|
| scoring the reference controls | the persistence and homogenizer controls are evaluated once per dataset | none |
| selecting a parent | the agent reads the simulation tree and chooses the version to modify (skipped on a dataset's first iteration) | selection call |
| writing the candidate model | the agent writes one new program from the parent | generation call |
| evaluating the simulation | the evaluator runs the candidate on the validation windows and scores it | none |
| confirming on a second seed | each admitted candidate is re-scored on a fresh validation seed | none |
| writing the analysis | the agent writes what the attempt changed and what the evaluation showed | write-up call |
| scoring the held-out test | the reported version is evaluated on the test split, at the end of each dataset | none |

The end line gives the step's wall time and, for an agent call, its tokens. A step that failed prints
its cause instead, as the agent, the provider or the evaluator produced it:

```text
[2/3] plankton: writing the candidate model (generation call, claude:claude-opus-5-5@high)
[2/3] plankton: writing the candidate model: running for 2m 00s
[2/3] plankton: writing the candidate model: done in 5m 03s; 489k input tokens (87% cached), 28.6k output
[2/3] plankton: evaluating the simulation
[2/3] plankton: evaluating the simulation: failed after 4s: Traceback (most recent call last): ...
```

While a step runs, a heartbeat line says how long it has been running: every 30 seconds when stderr
is a terminal, every 120 seconds when stderr is a file or a pipe (a job log), counted from the start
of the step. A step of 66 seconds on a terminal prints two heartbeat lines, at 30 and 60 seconds.

After each iteration come two lines. The first is its outcome:

- the version by its display name (`V2`), or `-` when the generation call produced no candidate;
- the evaluation message;
- the validation RMSE beside persistence;
- the problem's own metrics with their labels, units, better directions and persistence values;
- the selection score, when the metric hook's `objective` sets it.

The second gives the time spent in agent calls and in evaluation and the tokens, for the iteration
and for the run so far:

```text
[2/3] plankton <claude:claude-opus-5-5@high> V2 admitted (execution); val RMSE 0.0412 (persistence 0.193); metrics: patch count error 1.5 patches (lower is better; persistence 6 patches)
[2/3] plankton: iteration took 9m 12s (agent calls 8m 31s, evaluation 41s), 1.21M input tokens (88% cached), 43.2k output; run so far 18m 40s (agent calls 17m 02s, evaluation 1m 22s), 2.40M input tokens (87% cached), 85.0k output
```

`--quiet` drops the progress lines and the heartbeat. Failure lines are printed with or without
`--quiet`.

## `status.json`

The file is rewritten at the start of the run, at the start and end of each step, every 30 seconds
from the start of a step while it runs, at the end of each iteration, on an error and when the
command ends. Each write goes to a temporary file in the same directory, which is then renamed
over `status.json`, so a reader never sees a partial file. A run executed in steps (`autosim init`,
then `autosim iter`) keeps one status file across its steps: each `autosim iter` continues the
clock, the counters and the recent lines of the previous step. A start that fails before it writes
`run.json` (a failed application check, a refused `--previous-kb`) removes the files it wrote,
`status.json` included; its error is in the `[error]` lines on stderr.

```json
{
  "schema": "autosim-run-status/1",
  "status": "running",
  "runId": "inline-plankton",
  "command": "run",
  "pid": 41377,
  "startedAt": "2026-12-04T03:10:00.000Z",
  "updatedAt": "2026-12-04T03:28:40.000Z",
  "refreshSeconds": 30,
  "datasets": ["plankton"],
  "datasetId": "plankton",
  "iteration": 3,
  "totalIterations": 3,
  "phase": "writing the candidate model",
  "phaseKey": "generation",
  "phaseStartedAt": "2026-12-04T03:26:12.000Z",
  "elapsedSeconds": 1120,
  "agentSeconds": 1022.4,
  "evalSeconds": 82.1,
  "tokens": { "input": 2400000, "cachedInput": 2090000, "output": 85000, "callsWithTokens": 5, "calls": 5 },
  "lastIteration": {
    "datasetId": "plankton", "iteration": 2, "simulationId": "plankton-v2", "admitted": true,
    "message": "admitted (execution)", "seconds": 552, "agentSeconds": 511, "evalSeconds": 41,
    "tokens": { "input": 1210000, "cachedInput": 1065000, "output": 43200, "callsWithTokens": 3, "calls": 3 }
  },
  "lastError": null,
  "lastFailure": {
    "where": { "step": "evaluation", "datasetId": "plankton", "iteration": 1 },
    "message": "rejected before evaluation: inline candidate defines no simulation source",
    "at": "2026-12-04T03:14:31.000Z"
  },
  "recentLines": ["[2/3] plankton: evaluating the simulation", "..."]
}
```

| Field | Meaning |
|---|---|
| `schema` | `autosim-run-status/1`. A reader should ignore a file with another value. |
| `status` | `running`: the process is working on the run. `waiting`: a run executed in steps between two steps; the next `autosim iter` continues it. `complete`: every dataset spent its iteration budget or was solved. `usage_limit`: a provider usage limit stopped the run; `lastError.fix` says how to continue. `error`: the run stopped on an error (`lastError`): the evaluator failed, agent calls failed in consecutive iterations, the agent could not run (authentication or agent CLI; `lastError.resumable` is true and `lastError.fix` says how to continue), or the command failed. `stopped`: a guard (the stalled-search stop) or a signal (`SIGINT`, `SIGTERM`, `SIGHUP`) ended the run before its budget was spent. |
| `runId`, `command` | The run's id and the command that wrote the file last (`run`, `init` or `iter`). |
| `pid` | The process that wrote the file last. |
| `startedAt`, `updatedAt` | Start of the run and time of this write (ISO 8601, UTC). |
| `refreshSeconds` | While `status` is `running`, the file is rewritten at least this often. An `updatedAt` much older than this means the process ended without writing its stop (for example a `SIGKILL`). |
| `datasets` | The run's datasets in search order. |
| `datasetId`, `iteration`, `totalIterations` | The dataset and its iteration in progress, or the last one finished, counted from 1 as on the terminal; the iteration budget of each dataset. |
| `phase`, `phaseKey`, `phaseStartedAt` | The step in progress in plain words, its key (`preparing`, `controls`, `selection`, `generation`, `evaluation`, `write-up`, `test`) and its start; all null between steps. |
| `elapsedSeconds` | Wall time since `startedAt`. For a run executed in steps it includes the time between steps. |
| `agentSeconds` | Wall time of the agent calls (selection, generation and write-up calls) so far. |
| `evalSeconds` | Wall time of the evaluations (reference controls, candidate evaluations, held-out tests) so far. |
| `tokens` | Tokens of the agent calls so far: `input` (the cached part included), `cachedInput`, `output`, and how many calls reported tokens (`callsWithTokens`) of all calls (`calls`). An adapter that prints no token line leaves its calls without tokens ([coding agents](coding-agents.md)). |
| `lastIteration` | The last finished iteration: dataset, iteration, version id (`<dataset>-v<n>`, null when the generation call produced no candidate), whether it was admitted, the evaluation message, and its wall time, agent time, evaluation time and tokens. |
| `lastError` | The error that ended the run, null while it runs and after an end on its own terms. Fields: `kind`, `message` (verbatim, as the provider, the evaluator or the adapter produced it), `fix` (what to do, ending with the command to type next for a resumable stop: the continuation with `--previous-kb` when the run recorded a version, else the same command with a new `--kb`), `where` (`step`, and `datasetId`, `iteration` and `agent` when known), `at`, `resumable` (the run goes on with the command of `fix` once the cause is fixed: from its knowledge base, or again in a new directory when it recorded no version) and `exitCode` (the exit code of `autosim`). The kinds of a stop: `agentAuthentication`, `agentCli`, `usageLimit`, `evaluator`, `failedCalls`, `stalledSearch`, `applicationCode` (a startup check failure before `run.json` removes `status.json` and reports on stderr only). The kinds of other ends: `exception` (the command failed with an error message, for example an unknown dataset), `signal` (`SIGINT`, `SIGTERM` or `SIGHUP`) and `exit` (the process exited before the command ended); their `fix` is null. |
| `lastFailure` | The last step that failed, whether or not it ended the run (a failed agent call, a candidate that did not run, a candidate rejected before evaluation): `where`, `message` (verbatim) and `at`. Null until a step failed. |
| `recentLines` | The last 40 lines the run printed on stderr (the progress lines, the failure lines and the other diagnostic lines), without the heartbeat lines. They begin with the lines printed before the steps (`[agent]`, `[check]`, `previous_kb:`), so a short run keeps them. |

The per-attempt details stay in the run bundle: `trace.jsonl`, `call_usage.jsonl` and `attempts/`
([run bundle](run-bundle.md)).
