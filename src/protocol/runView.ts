import { z } from "zod";

const RelativeMediaPath = z.string().min(1).refine((value) => {
  if (value.includes("\\") || value.startsWith("/") || /^[A-Za-z]:/.test(value)) return false;
  const parts = value.split("/");
  return parts.every((part) => part !== "" && part !== "." && part !== "..");
}, "media path must be a normalized relative POSIX path");

const StringCounts = z.record(z.string(), z.number().int().nonnegative());

const RunMetaV1 = z.object({
  iterations: z.number().int().nonnegative(),
  agentMs: z.number().nonnegative(),
  evalMs: z.number().nonnegative(),
  agents: z.array(z.string()),
  tokens: z.object({
    inputTokens: z.number().nonnegative(),
    outputTokens: z.number().nonnegative(),
    totalTokens: z.number().nonnegative(),
    samples: z.number().int().nonnegative(),
  }),
  toolUsage: z.object({
    totalCalls: z.number().int().nonnegative(),
    byTool: StringCounts,
    byAgent: StringCounts,
    entityAccess: StringCounts,
    byIteration: StringCounts,
  }),
  agentToolUsage: z.object({
    totalToolCalls: z.number().int().nonnegative(),
    byKind: StringCounts,
    shellCommands: z.number().int().nonnegative(),
    autosimShellCommands: z.number().int().nonnegative(),
    nonAutosimShellCommands: z.number().int().nonnegative(),
    fileChanges: z.number().int().nonnegative(),
    agentMessages: z.number().int().nonnegative(),
    tokens: z.object({
      inputTokens: z.number().nonnegative(),
      cachedInputTokens: z.number().nonnegative(),
      outputTokens: z.number().nonnegative(),
      reasoningOutputTokens: z.number().nonnegative(),
      totalTokens: z.number().nonnegative(),
    }).nullable(),
  }),
});

const SimulationSeriesV1 = z.object({
  id: z.string().min(1),
  mcTier: z.string(),
  valRmse: z.number().nullable(),
  objectiveScore: z.number().nullable(),
  valDynamicsPenalty: z.number().nullable(),
  tags: z.array(z.string()),
  implementationKind: z.enum(["inline", "configure", "fork", "author"]).default("inline"),
  capabilityHash: z.string().nullable().default(null),
  capabilityInstanceHash: z.string().nullable().default(null),
  analysisId: z.string().nullable(),
  parents: z.array(z.string()),
  hasAnimation: z.boolean(),
  val: z.number().nullable(),
  train: z.number().nullable(),
  test: z.number().nullable(),
  ood: z.number().nullable(),
  varPen: z.number().nullable(),
  dynPen: z.number().nullable(),
  specPen: z.number().nullable(),
});

const DatasetViewV1 = z.object({
  id: z.string().min(1),
  /** Human title for the dataset, e.g. "Shear flow". Readers fall back to `id`. */
  displayName: z.string().optional(),
  description: z.string().nullable(),
  /** The dataset's curated development log, written by the per-iteration SELECTION call. Optional
   *  because bundles predating that call carry no such field, and `null` (never written) has to stay
   *  distinguishable from absent (this bundle's producer had no concept of it). */
  notes: z.string().nullable().optional(),
  tags: z.array(z.string()),
  fieldNames: z.array(z.string()),
  staticFieldNames: z.array(z.string()).default([]),
  deadEnds: z.array(z.string()),
  discovered: z.array(z.string()),
  simulationCount: z.number().int().nonnegative(),
  hasDescription: z.boolean(),
  simulations: z.array(SimulationSeriesV1),
  analysisCount: z.number().int().nonnegative(),
  /** The reported version of the dataset (the run's selector, stored in the KB). */
  bestId: z.string().nullable(),
  bestValRmse: z.number().nullable(),
  /** False when the dynamics gate is on and no version passes it. */
  dynamicsGateBound: z.boolean(),
});

/** The evaluation-call write-up for an admitted simulation, read from the run's `trace.jsonl`. Present
 *  only when that call wrote it; a `notes` string of unknown origin is never promoted into it. */
const SimulationEvaluationV1 = z.object({
  text: z.string(),
  format: z.enum(["markdown", "text"]).optional(),
  author: z.string().nullable().optional(),
  createdAt: z.string().nullable().optional(),
  source: z.string().nullable().optional(),
});

/** A labelled validation metric in display order. `key` names the entry in `metrics`; `field` names
 *  the channel of a per-field metric. */
export const ValidationMetricV1 = z.object({
  key: z.string().min(1),
  label: z.string().min(1),
  value: z.number().nullable(),
  better: z.enum(["lower", "higher"]).optional(),
  description: z.string().optional(),
  field: z.string().optional(),
});

const SimulationViewV1 = z.object({
  id: z.string().min(1),
  datasetId: z.string().min(1),
  mcTier: z.string(),
  metrics: z.record(z.string(), z.number()),
  tags: z.array(z.string()),
  notes: z.string(),
  language: z.string(),
  implementationKind: z.enum(["inline", "configure", "fork", "author"]).default("inline"),
  capabilityHash: z.string().nullable().default(null),
  capabilityInstanceHash: z.string().nullable().default(null),
  capabilityBaseHash: z.string().nullable().default(null),
  analysisId: z.string().nullable(),
  findings: z.string(),
  diagnostics: z.string(),
  errorTrace: z.record(z.string(), z.unknown()),
  runCode: z.string().optional(),
  parents: z.array(z.string()),
  mediaIds: z.array(z.string()),
  summary: z.string().optional(),
  evaluation: SimulationEvaluationV1.optional(),
  validationMetrics: z.array(ValidationMetricV1).optional(),
});

const AnalysisViewV1 = z.object({
  id: z.string().min(1),
  datasetId: z.string().min(1),
  producedSimulationId: z.string().nullable(),
  comparedSimulationIds: z.array(z.string()),
  findings: z.string(),
  diagnostics: z.string(),
  errorTrace: z.record(z.string(), z.unknown()),
  failureMode: z.string(),
  recommendedOperator: z.string(),
});

const CalibrationViewV1 = z.object({
  id: z.string().min(1),
  datasetId: z.string().min(1),
  simulationIds: z.array(z.string()),
  findings: z.string(),
  code: z.string(),
});

export const MediaViewV1 = z.object({
  id: z.string().min(1),
  kind: z.enum(["animation", "image"]),
  path: RelativeMediaPath,
  mime: z.enum(["video/mp4", "video/webm", "image/gif", "image/png", "image/jpeg"]),
  simulationId: z.string().min(1),
  /** Short caption for the clip, e.g. "Validation trajectory 1 of 3". */
  caption: z.string().optional(),
});
export type MediaViewV1 = z.infer<typeof MediaViewV1>;

const RunViewV1Schema = z.object({
  schema: z.literal("autosim.run-view/v1"),
  generatedAt: z.string().datetime(),
  producer: z.object({
    version: z.string(),
    gitSha: z.string().optional(),
    experimentId: z.string().min(1),
    /** Additive presentation-contract revision. Missing means the original v1 shape; 3 adds
     *  `evaluation`, `validationMetrics`, `displayName` and media `caption`. */
    contractRevision: z.number().int().positive().optional(),
  }),
  experiment: z.object({ name: z.string().min(1) }),
  run: z.object({
    status: z.string().optional(),
    startedAt: z.string().optional(),
    completedAt: z.string().optional(),
    framework: z.string(),
    datasetCount: z.number().int().nonnegative(),
    simulationCount: z.number().int().nonnegative(),
    meta: RunMetaV1,
  }),
  datasets: z.array(DatasetViewV1),
  simulations: z.array(SimulationViewV1),
  analyses: z.array(AnalysisViewV1),
  calibrations: z.array(CalibrationViewV1),
  facts: z.array(z.object({ datasetId: z.string(), value: z.string() })),
  media: z.array(MediaViewV1),
});

export type RunViewV1 = z.infer<typeof RunViewV1Schema>;

export function parseRunViewV1(input: unknown): RunViewV1 {
  const schema = input && typeof input === "object" ? (input as { schema?: unknown }).schema : undefined;
  if (schema !== "autosim.run-view/v1") {
    throw new Error(`unsupported run-view schema '${String(schema ?? "missing")}' (supported: autosim.run-view/v1)`);
  }
  return RunViewV1Schema.parse(input);
}
