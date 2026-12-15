// Zod schemas for the knowledge-base records: dataset, simulation, calibration,
// analysis, lineage, and dead-ends. These are the single source of truth for the
// KB row shapes; the store (kb/store.ts) persists them and the loop operates on
// them. docs/design.md, "Core records", describes each record.

import { z } from "zod";
import {
  ExpectedChangeDirection,
  PredictionAssessment,
} from "./proposalProtocol.js";
import { PackedCapabilityBundle } from "./capabilityProtocol.js";
import { ProblemProtocol } from "./problemProtocol.js";

/** A simulation's minimal-condition tier once evaluated. Ordered weakest → strongest:
 *
 *   `none`        admitted with no gate at all
 *   `execution`   ran and produced comparable output
 *   `mc1_finite`  …and its rollout stayed finite
 *   `error`       …and `valRmse <= 1e5` with bounded stability and drift  ← **ERROR-BOUNDED, i.e.
 *                 PASSING. Not "errored".**
 *
 * `error` names the BOUND the candidate satisfied, not a failure — `admitted (error)` reads as a
 * contradiction. Use `tierLabel()` (selection/criterion.ts) for anything a human reads; the enum VALUE
 * stays `error` because it is persisted in `simulations.mcTier` and in every written bundle's trace.
 * Renaming it would silently reinterpret old records.
 */
export const McTier = z.enum(["none", "execution", "mc1_finite", "error"]);
export type McTier = z.infer<typeof McTier>;

export const ObservationStatus = z.enum(["complete", "failed"]);
export type ObservationStatus = z.infer<typeof ObservationStatus>;

const ObservationScope = z.enum(["train", "val_sanitized"]);
export type ObservationScope = z.infer<typeof ObservationScope>;

const ObservationApplicability = z.object({
  status: z.enum(["valid", "invalid", "conditional"]),
  reason: z.string().default(""),
});
export type ObservationApplicability = z.infer<typeof ObservationApplicability>;

const ObservationArtifactRef = z.object({
  path: z.string().min(1),
  sha256: z.string().regex(/^[0-9a-f]{64}$/),
  mediaType: z.string().default("application/octet-stream"),
  bytes: z.number().int().nonnegative(),
});

/** Durable evidence. Executable tools stay in source; compact results live in the KB. */
export const Observation = z.object({
  id: z.string().min(1),
  datasetId: z.string().min(1),
  simulationId: z.string().nullable().default(null),
  toolName: z.string().min(1),
  toolVersion: z.string().min(1),
  scope: ObservationScope,
  parameters: z.record(z.string(), z.unknown()).default({}),
  measurements: z.record(z.string(), z.unknown()).default({}),
  summary: z.string().default(""),
  applicability: ObservationApplicability,
  artifactRefs: z.array(ObservationArtifactRef).default([]),
  provenance: z.record(z.string(), z.unknown()).default({}),
  status: ObservationStatus.default("complete"),
  createdAt: z.string().default(() => new Date().toISOString()),
});
export type Observation = z.infer<typeof Observation>;

/** Direction judgment: is this simulation code a good BASE to develop from, and
 *  what kind of change does it want next. `frozen`/`blowup`/`on_track` are set by the
 *  heuristic from stored facets; `wrong_bc`/`cheat_signature`/`recipe_gap` are judgment modes
 *  (rubric/LLM); `unknown` = not yet diagnosed. */
export const FailureMode = z.enum([
  "frozen",
  "blowup",
  "wrong_bc",
  "cheat_signature",
  "recipe_gap",
  "on_track",
  "unknown",
]);
export type FailureMode = z.infer<typeof FailureMode>;

/** Change-level operator the analysis recommends for the next iteration built on
 *  this node: start a NEW_BRANCH, REWRITE from scratch, ADD_COMPONENT to complexify, or
 *  TUNE existing coefficients/solver settings. `unknown` = no recommendation yet. */
export const RecommendedOperator = z.enum([
  "new_branch",
  "rewrite",
  "add_component",
  "remove_component",
  "tune",
  "unknown",
]);
export type RecommendedOperator = z.infer<typeof RecommendedOperator>;

/** Per-dataset rubric — a component CHECKLIST + known cheat-signatures carried on the
 *  dataset like the `references` channel (seed content, not framework code). The framework ships
 *  a generic checklist mechanism; each problem supplies its list. Surfaced in the prompt so the
 *  agent (and the future diagnosis step) can check code against it. */
const DatasetRubric = z.object({
  /** Physics/code components a faithful simulator of this problem must contain. */
  components: z.array(z.string()).default([]),
  /** Known degenerate shortcuts to flag as cheats (e.g. whole-frame translation, frozen field). */
  cheatSignatures: z.array(z.string()).default([]),
  /** Free-text guidance on how to read the checklist / what "on-track" looks like. */
  notes: z.string().default(""),
});
export type DatasetRubric = z.infer<typeof DatasetRubric>;

/** A reference implementation attached to a dataset: existing source —
 *  usually a data GENERATOR (e.g. the_well's solver) — the agent ADAPTS into a rollout.
 *  Surfaced as prompt context only; never executed or scored. */
const DatasetReference = z.object({
  code: z.string(),
  source: z.string().default(""), // provenance: repo URL @ commit / file
  notes: z.string().default(""),  // how to adapt the generator into rollout(...)
});
export type DatasetReference = z.infer<typeof DatasetReference>;

// ── metric profile ───────────────────────────────────────────────────────────────────────────────
//
// The scorer computes ~63 metric-bearing fields per eval (evalProtocol.ts), the vast majority
// LOG-ONLY. The profile registers them per-dataset (the `dataset.metrics` battery) and stores their
// values per-simulation (`simulation.metricValues`); `autosim simulation show` returns them. No gate
// or selection step reads the profile.

/** Whether a lower or higher value of a metric is "better", or whether it is a pure DIAGNOSTIC that
 *  should never be optimized toward (no imposed objective — most facets are `neutral`). */
const MetricDirection = z.enum(["lower", "higher", "neutral"]);
export type MetricDirection = z.infer<typeof MetricDirection>;

/** How often a metric is cheap enough to compute: every val eval, only on admission, or only on the
 *  held-out/certify pass (expensive per-frame FFTs ride here). */
const MetricCost = z.enum(["every-iter", "on-admit", "on-certify"]);
export type MetricCost = z.infer<typeof MetricCost>;

/** A METRIC DESCRIPTOR — one entry in a dataset's battery registry (`dataset.metrics`). Declares what a
 *  metric MEANS so the profile renderer + trust-gating are data-driven, not hard-coded. Content per
 *  dataset type is seeded when the KB is seeded. */
export const MetricDescriptor = z.object({
  /** Stable key, matches the EvalResponse field family it derives from (e.g. `tvarRatio`). */
  name: z.string().min(1),
  /** Unit / kind label for rendering (e.g. "ratio", "cells", "1/step", "dimensionless"). */
  kind: z.string().default(""),
  /** Optimization direction, or `neutral` for a pure diagnostic (the default — no imposed objective). */
  direction: MetricDirection.default("neutral"),
  /** Applicability / trust gate: a human- and machine-legible condition under which the value is
   *  meaningful (e.g. "truth peak_ratio>=0.5"; "n_scored_ic>=4"). Empty = always valid.
   *  The value's own `valid` flag (MetricValue) records the RESULT of evaluating this gate at eval time. */
  applicability: z.string().default(""),
  /** Compute cadence — gates every-iteration vs held-out-only exposure. */
  cost: MetricCost.default("on-certify"),
  /** One-line interpretation: what a good/bad value means, for the rendered panel. */
  interpretation: z.string().default(""),
});
export type MetricDescriptor = z.infer<typeof MetricDescriptor>;

/** A METRIC VALUE — a scored value for one (metric × split × eval), with its TRUST METADATA carried AS
 *  FIELDS on the value (validity travels with the value, so a null/low-trust number is never
 *  silently presented as fact). Written framework-side at eval time; the agent never sets these. */
export const MetricValue = z.object({
  /** The scalar value; null when not computed / not applicable this eval. */
  value: z.number().nullable().default(null),
  /** Did this metric's applicability gate pass for THIS eval (was the number trustworthy)? */
  valid: z.boolean().default(true),
  /** Optional signed ratio vs truth (e.g. pred/true for tvar), when meaningful. */
  ratioVsTruth: z.number().nullable().default(null),
  /** Optional free-form trust/provenance note (e.g. "peak_ratio 0.21 < 0.5 → regime-gated off"). */
  note: z.string().default(""),
});
export type MetricValue = z.infer<typeof MetricValue>;

/** Composite key for `simulation.metricValues`: metric × split × eval-pass. Kept as a flat string map so
 *  it round-trips as one JSON column and merges patch-wise, mirroring the existing `metrics` dict. */
export const metricValueKey = (metric: string, split: string, evalPass: string): string =>
  `${metric}::${split}::${evalPass}`;

/**
 * DATASET — information about a dataset + the code to access its splits.
 * `description` is null for a placeholder dataset that no seed defined. CLI-managed.
 */
export const Dataset = z.object({
  id: z.string().min(1),
  /** Code/path to load train/val/test splits. */
  accessCode: z.string().default(""),
  /** Natural-language description; null for a placeholder dataset. */
  description: z.string().nullable().default(null),
  /** Open, multi-valued physics tags. */
  tags: z.array(z.string()).default([]),
  /** Physics field names (e.g. density, velocity_x), used to name per-field diagnostics. */
  fieldNames: z.array(z.string()).default([]),
  /** Ordered time-independent spatial inputs (e.g. material coefficients). Kept separate from
   *  dynamic/scored `fieldNames` so they can never enter prediction shape or metrics by accident. */
  staticFieldNames: z.array(z.string()).default([]),
  /** Concise notes on exhausted modeling directions, appended on prune. */
  deadEnds: z.array(z.string()).default([]),
  /** Growing facts discovered about the dataset from the data (findings channel). */
  discovered: z.array(z.string()).default([]),
  /** Reference implementations: existing source the agent ADAPTS into a
   *  rollout. Present when the dataset has reference sources. Surfaced as context; never scored. */
  references: z.array(DatasetReference).default([]),
  /** Per-dataset component checklist + cheat-signatures (seed content). Null when
   *  the dataset has no rubric (generic checklist mechanism is a no-op then). */
  rubric: DatasetRubric.nullable().default(null),
  /** Interface contract the modification prompt states verbatim (seed `promptContract`): facts about
   *  the data layout every program must respect. Never withheld, since it describes the data, not
   *  the task. Null = none. */
  promptContract: z.string().nullable().default(null),
  /** Per-dataset feasibility ceiling: the longest rollout this dataset's trajectories can
   *  actually supply (`T - n_steps_input`). Sourced from `py/dataset_registry.py` via the seed — the
   *  SAME single source the access codes bake from. Null = no known bound. Clamps BOTH the horizon
   *  curriculum and the terminal pass; without it a 256-step request on a 101-frame the_well dataset
   *  fails inside WellDataset. */
  maxHorizon: z.number().int().positive().nullable().default(null),
  /** Evaluation protocol declared at problem setup (`problemProtocol.ts`). Null = `rollout`, the
   *  protocol of every dataset seeded before protocols existed. */
  protocol: ProblemProtocol.nullable().default(null),
  /** Metric battery: the ordered list of metrics meaningful for THIS dataset (its registry).
   *  Seeded by dataset type when the KB is seeded; distinct from `Simulation.metrics` (a flat scored-value dict).
   *  Default empty = no profile registered (behavior-inert until a run opts in). */
  metrics: z.array(MetricDescriptor).default([]),
  createdAt: z.string().default(() => new Date().toISOString()),
});
export type Dataset = z.infer<typeof Dataset>;

/**
 * MODEL — any code that produces data comparable to a dataset's ground truth.
 * Belongs to exactly one dataset. Minimal condition: must execute.
 */
export const Simulation = z.object({
  id: z.string().min(1),
  datasetId: z.string().min(1),
  /** Open, multi-valued tags describing the simulation type (e.g. numerical, fno). */
  tags: z.array(z.string()).default([]),
  /** The code that runs the simulation to produce comparable data. */
  runCode: z.string().default(""),
  language: z.string().default("python"),
  /** Solver-neutral immutable capability + typed instance. Null preserves the legacy single-file
   *  simulation contract; bundle source remains untrusted and executes in the ordinary child. */
  capabilityBundle: PackedCapabilityBundle.nullable().default(null),
  /** Immutable capabilities this simulation IMPORTS (the `uses` mode). Stored as definitions in the
   *  capability tables and referenced by hash on the row, so a later re-evaluation ships the exact
   *  same import path. Empty = the ordinary self-contained candidate. */
  capabilityUses: z.array(PackedCapabilityBundle).default([]),
  /** Agent-declared implementation operation. Inline is the default/control; capability operations
   *  are available only in an explicitly enabled experimental run. */
  implementationKind: z.enum(["inline", "configure", "fork", "author"]).default("inline"),
  /** Immutable capability definition selected as the configure/fork base, when applicable. */
  baseCapabilityHash: z.string().regex(/^[0-9a-f]{64}$/).nullable().default(null),
  /** The analysis that produced this simulation (null for seeded / manual). */
  createdByAnalysisId: z.string().nullable().default(null),
  mcTier: McTier.default("none"),
  metrics: z.record(z.string(), z.number()).default({}),
  /** Rich profile: per (metric × split × eval-pass) values with trust-metadata as fields
   *  (keyed via `metricValueKey`). Framework-written at eval time; superset of the flat `metrics` dict
   *  above (which stays the source for selection). Default empty = no profile (behavior-inert). */
  metricValues: z.record(z.string(), MetricValue).default({}),
  notes: z.string().default(""),
  createdAt: z.string().default(() => new Date().toISOString()),
});
export type Simulation = z.infer<typeof Simulation>;

/**
 * ANALYSIS — a DIAGNOSIS record: why a simulation is (still) wrong + how it was
 * produced. It is not a producer itself (the agent / a generator tool produces the
 * simulation; lineage records the parentage). `diagnostics` is the failure report
 * for an admitted simulation (per-field / spectral / stability error structure).
 * Evidence-bearing analyses are also retained for rejected candidates, with
 * `producedSimulationId=null`; other rejected attempts accrue only a dataset dead-end.
 */
export const Analysis = z.object({
  id: z.string().min(1),
  datasetId: z.string().min(1),
  /** Simulations compared by this analysis. */
  comparedSimulationIds: z.array(z.string()).default([]),
  /** The producing method's name/recipe (e.g. agent / reference; a generator tool). */
  code: z.string().default(""),
  findings: z.string().default(""),
  /** Physics-aware diagnosis of why the produced simulation errs (the failure report). */
  diagnostics: z.string().default(""),
  /** Direction judgment: the dominant failure mode of the produced simulation as a
   *  base to develop from (heuristic for the mechanical modes; unknown until diagnosed). */
  failureMode: FailureMode.default("unknown"),
  /** Direction judgment: the change-level operator recommended for the next iteration
   *  built on this node. */
  recommendedOperator: RecommendedOperator.default("unknown"),
  /** Structured numeric diagnostics from eval (per-field / spectral / conservation /
   *  stability), captured for charting; `diagnostics` is its human-readable summary. */
  errorTrace: z.record(z.string(), z.unknown()).default({}),
  /** Evidence-bearing proposal. Every id was exposed to this exact generation call. */
  observationIds: z.array(z.string()).default([]),
  hypothesis: z.string().default(""),
  proposedChange: z.string().default(""),
  expectedChanges: z.record(z.string(), ExpectedChangeDirection).default({}),
  /** Framework-computed parent→child check; descriptive only and never a selection scalar. */
  predictionResults: z.record(z.string(), PredictionAssessment).default({}),
  /** The single simulation this analysis is about (its provenance link). */
  producedSimulationId: z.string().nullable().default(null),
  createdAt: z.string().default(() => new Date().toISOString()),
});
export type Analysis = z.infer<typeof Analysis>;

/**
 * CALIBRATION — reusable, train-data-only code that fits a simulation's parameters
 * (coefficients or NN weights): the `fit()` generalization and the most transferable
 * artifact across datasets. Relates to one or more simulations whose parameters it
 * fits.
 */
export const Calibration = z.object({
  id: z.string().min(1),
  datasetId: z.string().min(1),
  /** The reusable fitting code (today: harvested from the simulation's fit()). */
  code: z.string().default(""),
  /** The simulation(s) whose parameters this calibration fits. */
  simulationIds: z.array(z.string()).default([]),
  findings: z.string().default(""),
  createdAt: z.string().default(() => new Date().toISOString()),
});
export type Calibration = z.infer<typeof Calibration>;

/** A directed parent→child edge between simulations (lineage is first-class). */
export const Lineage = z.object({
  childId: z.string().min(1),
  parentId: z.string().min(1),
});
export type Lineage = z.infer<typeof Lineage>;
