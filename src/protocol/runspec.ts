// The run spec consumed by `autosim run`, `autosim init` and `autosim iter`, built from the flags of
// `autosim run` (`buildRunSpec` in `src/cli/commands/run.ts`) and stored in `run.json` and, for a run
// executed in steps, in the KB.

import { z } from "zod";

import { DEFAULT_SIMULATION_LANG, SUPPORTED_SIMULATION_LANGS, isSupportedSimulationLang } from "./simulationLang.js";

/** One entry of a run's ordered dataset list. Datasets are modelled in order, on one shared KB,
 *  and every one of them is measured. */
export const RunDataset = z.object({
  id: z.string().min(1),
});
export type RunDataset = z.infer<typeof RunDataset>;

const RunSpecObject = z.object({
  id: z.string().min(1),

  /** The run's datasets, modelled in the order given, on one shared KB. */
  datasets: z.array(RunDataset).default([]),

  /** The run's agent spec (`src/agents/spec.ts`): every call of the run uses it. */
  agent: z.string().min(1),

  /** The simulation language the agent writes. Refused unless the data plane has a verified path for
   *  it, so an unsupported value fails at parse time and never renders a prompt for a language the
   *  evaluator cannot run. `protocol/simulationLang.ts` holds the list and the default (`python`). */
  modelLang: z.string().default(DEFAULT_SIMULATION_LANG).refine(isSupportedSimulationLang, {
    message: `simulation language must be one of: ${SUPPORTED_SIMULATION_LANGS.join(", ")}`,
  }),

  /** The scored channels per dataset, from the problem definition (`ProblemSpec.n_scored_fields`,
   *  carried by the seed): every metric scores only the first N positional channels [0:N] of
   *  preds+targets, so a +p (u,v,p) sim is selected and gated on velocity (u,v) with p fed as input
   *  and autoregressed but never scored. Threaded to the eval's `nScoredFields`. Absent when no
   *  dataset of the run declares it; a dataset absent from the map scores every channel. */
  nScoredFieldsBy: z.record(z.string(), z.number().int().positive()).optional(),

  /** The solved stop: a dataset's iterations end once its reported version is solved, and the run
   *  moves on to the next dataset. Applies uniformly to every dataset of the run.
   *
   *  The bar is per channel, not the field average. See `isSolved` in `loop/solved.ts`: one very
   *  wrong channel means unsolved, however good the pooled number looks. A field-averaged bar can be
   *  cleared by a candidate that models two channels well and one badly, and the stop is terminal:
   *  the run spends no further iteration on the dataset. Saved iterations are not rolled over to the
   *  next dataset. `0` never stops (no channel scores below zero).
   *
   *  Default 1e-4, calibrated on one 3-channel dataset. The two genuine solves there scored
   *  2.40e-07 and 1.23e-05 (8x or more under this bar), the best non-solving plateau scored 0.0294
   *  (300x above it), and a candidate with the correct governing equations under a different
   *  discretization scored 4.7e-03, close enough to 1e-3 to risk an "excellent but wrong" stop at
   *  that bar. The value is absolute, so it is only meaningful against the target's own scale: check
   *  it against each dataset's control values before a run.
   *
   *  It is stamped into `run.json` and `metrics.json` as a `solvedCriterion` block, with the
   *  criterion that was actually applied. */
  solvedRmse: z.number().nonnegative().default(1e-4),

  /** Dataset ids whose problem metrics file (`<app dir>/metrics/<kind>.json`, recorded in the seed's
   *  `applications[].metricDefinitions`) sets `penalties.dynamics: false`. The evaluator reports no
   *  dynamics penalty for those datasets, so the run turns the dynamics gate of the reported version
   *  off (`dynamicsGate` false). Absent when no dataset switches the penalty off. */
  dynamicsGateOffBy: z.array(z.string()).optional(),
  /** Dynamics-gate selection of the reported best version. The selector (`kb.bestSimulation`)
   *  pre-filters to moving carriers (`valDynamicsPenalty < 0.7`, `DYNAMICS_GATE_DEFAULT_TAU` in
   *  `src/selection/dynamicsGate.ts`) and then ranks by the objective score, so a moving carrier is
   *  preferred over a lower-RMSE frozen persistence carrier. If no active sim passes the gate (all
   *  frozen or null-penalty) the selector falls back to the ungated argmin, surfaced via
   *  `bestSimulationGate`. False only when a problem definition switches the dynamics penalty off
   *  (`dynamicsGateOffBy`). */
  dynamicsGate: z.boolean().default(true),

  /** Iterations spent on EACH dataset in `datasets` (the per-dataset budget, not a run total). */
  iterations: z.number().int().nonnegative().default(0),

  /** The SELECTION horizon every iteration's eval requests, for every dataset in the run.
   *
   *  Unset (default): no `rolloutHorizon` is sent at all, so each dataset's seed-baked registry
   *  horizon applies, and a per-dataset horizon cap that an access code bakes is honoured. Setting it
   *  pins the horizon and bypasses that override, which is why "unset" has to stay expressible.
   *
   *  A pin is clamped only by the dataset's own feasibility (`Dataset.maxHorizon`); see
   *  `selectionHorizonFor`. */
  windowHorizon: z.number().int().positive().optional(),

  /** The kb.sqlite of a completed run, or its run directory, that this run continues. Null for a new
   *  run, whose KB is seeded with each dataset's description, rubric and reference sources. */
  previousKb: z.string().nullable().default(null),

  /** Application directories given as `autosim run --app <dir>` (docs/applications.md), resolved.
   *  The CLI exports them as `AUTOSIM_APP_DIR` for the run and its subprocesses. Absent when the flag is
   *  not given, so a run without an application has an unchanged spec. */
  applications: z.array(z.string()).optional(),

  /** Generate `analysis-content/` (math-to-code mappings, parameter tracking, and discoveries
   *  narrative) during the run via the write-up call. On by default; `--no-analysis-content`
   *  disables it to save tokens (can still be generated later with `autosim analyze`). */
  analysisContent: z.boolean().default(true),

  /** Stage rendered original-vs-simulation rollout videos for visual inspection (`none` | `video`). */
  analysisMedia: z.enum(["none", "video"]).default("none"),
  /** Frame rate used when rendering rollout comparison and observation videos. */
  analysisMediaFps: z.number().positive().default(4),
  /** Maximum number of validation trajectories rendered into videos per evaluation call. */
  analysisMediaCases: z.number().int().positive().default(2),
  /** Metric detail surfaced to agent prompts (`full` | `minimal`). `minimal` withholds specialized
   *  fluid-dynamics/spectral/variance/correlation diagnostics while still recording them in the KB. */
  metricsFeedback: z.enum(["full", "minimal"]).default("full"),
});
export const RunSpec = RunSpecObject;
export type RunSpec = z.infer<typeof RunSpec>;
