// Trusted observation data-plane contract. Arrays stay in Python; only bounded,
// structured measurements cross to the TypeScript control plane / agent CLI.

import { z } from "zod";
import { ProblemProtocol } from "./problemProtocol.js";

/** The trusted observation tools. `profile` characterises the fields; `operator` returns the
 *  per-mode linear symbol the data's own dt-derivatives imply under a DECLARED nonlinearity. */
export const ObservationToolName = z.enum(["profile", "operator", "binned", "residual"]);
export type ObservationToolName = z.infer<typeof ObservationToolName>;

/** How the `operator` tool reduces the k-space symbol before returning it.
 *
 *  There is deliberately no reduction that is silently applied: `radial` averages over the DIRECTION
 *  of k, which is right for an isotropic medium and destroys an angular signature exactly, so a
 *  caller that needs the angular axis asks for `map2d` (or `both`) and gets the (kx, ky) plane. A
 *  radially-reduced-only tool would be blind to a direction-dependent transport by construction. */
export const OperatorReduction = z.enum(["radial", "map2d", "both"]);
export type OperatorReduction = z.infer<typeof OperatorReduction>;

/** The candidate's DECLARED nonlinearity, as data rather than as code.
 *
 *  The observation plane is trusted — it executes the framework's dataset access snippet and holds
 *  train arrays — so it must not `exec` a caller-supplied expression. A term list covers polynomial
 *  kinetics and, through the optional denominator, saturating rational ones; the data plane
 *  validates it and returns a `failed` response naming the offending field rather than a traceback.
 *  Left absent, the tool measures the EFFECTIVE symbol and says so in its caveats. */
export const NonlinearitySpec = z.object({
  /** Two real channels to combine into one complex channel `A` (e.g. a Re/Im pair). */
  complexPair: z.array(z.union([z.string(), z.number().int()])).length(2).optional(),
  terms: z.array(z.record(z.string(), z.unknown())).max(16).default([]),
}).passthrough();
export type NonlinearitySpec = z.infer<typeof NonlinearitySpec>;

/** Ask the tool to FIT the reaction from a pointwise polynomial basis instead of being told it, at
 *  several basis richnesses.
 *
 *  Why the sweep is the unit rather than a single degree: a polynomial basis is a deliberate
 *  misspecification of any non-polynomial reaction, and that misspecification is measured to produce
 *  a CONFIDENT WRONG SIGN of the decisive transport coefficient — on 6 of 6 trajectories of a world
 *  whose answer is known — with nothing but a worse R² to warn of it. Reporting several richnesses
 *  makes a verdict that depends on the basis visible in the output instead of quotable from it.
 *
 *  `nullControl` (default true) additionally re-runs the IDENTICAL pipeline on an isotropic
 *  surrogate, so an angular reading has the estimator's own floor beside it. */
export const ReactionBasisSpec = z.object({
  degrees: z.array(z.number().int().min(0).max(5)).min(1).optional(),
  nullControl: z.boolean().optional(),
}).passthrough();
export type ReactionBasisSpec = z.infer<typeof ReactionBasisSpec>;

export const ObservationRequest = z.object({
  datasetId: z.string().min(1),
  accessCode: z.string().min(1),
  fieldNames: z.array(z.string()).default([]),
  scalarNames: z.array(z.string()).default([]),
  toolName: ObservationToolName.default("profile"),
  maxSamples: z.number().int().min(1).max(16).default(4),
  maxFrames: z.number().int().min(2).max(64).default(32),
  /** Framework-owned destination for the optional train-only visual card. Not exposed by the CLI. */
  visualOutPath: z.string().min(1).optional(),
  /** `operator` only. */
  reduction: OperatorReduction.optional(),
  nonlinearity: NonlinearitySpec.optional(),
  reactionBasis: ReactionBasisSpec.optional(),
  /** A `predict` problem: its protocol record selects the predict tools (`profile`, `binned`, `residual`,
   *  `py/autosim_eval/predict_observe.py`). Absent for a rollout dataset. */
  protocol: ProblemProtocol.nullable().optional(),
  /** `binned` and `residual`: the input array, its flat component and the number of quantile bins. */
  input: z.string().optional(),
  component: z.number().int().nonnegative().optional(),
  bins: z.number().int().min(2).max(16).optional(),
  /** `residual`: the stored program fitted and run on the training examples in the sandboxed child. */
  simulationId: z.string().optional(),
  runCode: z.string().optional(),
  language: z.string().optional(),
});
export type ObservationRequest = z.infer<typeof ObservationRequest>;

export const VisualObservation = z.object({
  artifact: z.literal("dataset_observation.png"),
  mediaType: z.literal("image/png"),
  toolVersion: z.string().min(1),
  sha256: z.string().regex(/^[0-9a-f]{64}$/),
  bytes: z.number().int().positive().max(2 * 1024 * 1024),
  width: z.number().int().positive().max(1600),
  height: z.number().int().positive().max(1200),
  fields: z.array(z.string().min(1)).min(1).max(3),
  fieldIndices: z.array(z.number().int().nonnegative()).min(1).max(3),
  frameIndices: z.array(z.number().int().nonnegative()).min(1).max(4),
  sampleIndex: z.number().int().nonnegative(),
  inputFrameCount: z.number().int().positive(),
  outputFrameCount: z.number().int().nonnegative(),
  selection: z.string().min(1),
  normalization: z.array(z.object({
    field: z.string().min(1),
    kind: z.literal("per-field robust p02-p98"),
    min: z.number(), max: z.number(), differenceMin: z.number(), differenceMax: z.number(),
  })).min(1).max(3),
  differencePanel: z.string().min(1),
}).superRefine((visual, ctx) => {
  if (visual.fields.length !== visual.fieldIndices.length || visual.fields.length !== visual.normalization.length) {
    ctx.addIssue({ code: z.ZodIssueCode.custom, message: "visual field metadata lengths differ" });
  }
  if (visual.normalization.some((entry, index) => entry.field !== visual.fields[index])) {
    ctx.addIssue({ code: z.ZodIssueCode.custom, message: "visual normalization field order differs" });
  }
  if (new Set(visual.fieldIndices).size !== visual.fieldIndices.length) {
    ctx.addIssue({ code: z.ZodIssueCode.custom, message: "visual field indices are not unique" });
  }
  if (
    new Set(visual.frameIndices).size !== visual.frameIndices.length ||
    visual.frameIndices.some((value, index, values) => index > 0 && value <= values[index - 1]!)
  ) {
    ctx.addIssue({ code: z.ZodIssueCode.custom, message: "visual frame indices are not strictly increasing" });
  }
  const frameCount = visual.inputFrameCount + visual.outputFrameCount;
  if (visual.frameIndices.some((value) => value >= frameCount)) {
    ctx.addIssue({ code: z.ZodIssueCode.custom, message: "visual frame index exceeds trajectory bounds" });
  }
  if (visual.normalization.some((entry) => !(entry.min < entry.max) || !(entry.differenceMin < entry.differenceMax))) {
    ctx.addIssue({ code: z.ZodIssueCode.custom, message: "visual normalization bounds are not ordered" });
  }
});
export type VisualObservation = z.infer<typeof VisualObservation>;

export const ObservationResponse = z.object({
  protocol: z.literal("autosim.observation/v1"),
  status: z.enum(["complete", "failed"]),
  datasetId: z.string(),
  toolName: ObservationToolName,
  toolVersion: z.string().min(1),
  scope: z.literal("train"),
  parameters: z.record(z.string(), z.unknown()),
  measurements: z.record(z.string(), z.unknown()),
  summary: z.string(),
  applicability: z.object({
    status: z.enum(["valid", "invalid", "conditional"]),
    reason: z.string(),
  }),
  artifactRefs: z.array(z.string()),
  provenance: z.record(z.string(), z.unknown()),
}).superRefine((response, ctx) => {
  if (response.status !== "complete" || !response.artifactRefs.includes("dataset_observation.png")) return;
  const parsed = VisualObservation.safeParse(response.measurements.visual);
  if (!parsed.success) {
    ctx.addIssue({
      code: z.ZodIssueCode.custom,
      path: ["measurements", "visual"],
      message: "dataset observation visual metadata is invalid",
    });
  }
});
export type ObservationResponse = z.infer<typeof ObservationResponse>;
