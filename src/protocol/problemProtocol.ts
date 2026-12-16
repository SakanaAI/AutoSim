// The evaluation protocol of a problem, declared when the problem is set up (`py/dataset_registry.py`
// `ProblemSpec.protocol`) and carried by the seed, the KB dataset record and every eval request.
//
//   rollout  The candidate continues a trajectory: `rollout(initial_window, scalars, dt, n_steps)`.
//            The default, and the protocol of every dataset whose record carries no `protocol`.
//   predict    Examples of input and target arrays without a time axis, `dt`, initial window or step
//            count. The candidate defines the declared entry function (default `predict`), called with
//            the inputs of a batch and returning the outputs; `fit(train)` stays optional.
//
// An unknown kind fails to parse, so a problem never runs under a protocol it did not declare.

import { z } from "zod";

const Identifier = z.string().regex(/^[A-Za-z_][A-Za-z0-9_]*$/);

export const RolloutProtocol = z.object({ kind: z.literal("rollout") });

export const PredictProtocol = z.object({
  kind: z.literal("predict"),
  /** The candidate's entry function. Never `fit`, `parameters` or `rollout`. */
  entry: Identifier.refine((n) => !["fit", "parameters", "rollout"].includes(n), {
    message: "the entry function cannot be named fit, parameters or rollout",
  }).default("predict"),
  /** Names of the input arrays of every example, in order. */
  inputs: z.array(Identifier).min(1),
  /** Names of the target arrays of every example, in order; the scored outputs. */
  outputs: z.array(Identifier).min(1),
  /** Extra training splits (for example two periods) on which an admitted program is fitted once
   *  each, so its fitted parameters can be compared (`refit` requests). Absent: no refits. */
  refitSplits: z.array(Identifier.refine((n) => !["train", "val", "test", "ood"].includes(n))).min(1).optional(),
  /** Unscored outputs the entry function also returns, each with the per-example shape of a declared
   *  output (e.g. `{ y_sd: "y" }`, a predictive standard deviation). Read by metrics, never by RMSE. */
  extraOutputs: z.record(Identifier, Identifier).optional(),
  /** Held-out splits on which a refit is also scored, per refit split (cross-period scoring), e.g.
   *  `{ train_p1: ["val_p2"], train_p2: ["val_p1"] }`. The refit child receives their inputs only. */
  refitScoring: z.record(Identifier, z.array(
    Identifier.refine((n) => !["train", "test", "ood", "param", "on"].includes(n)),
  ).min(1)).optional(),
});
export type PredictProtocol = z.infer<typeof PredictProtocol>;

export const ProblemProtocol = z.discriminatedUnion("kind", [RolloutProtocol, PredictProtocol]);
export type ProblemProtocol = z.infer<typeof ProblemProtocol>;

export type ProtocolKind = ProblemProtocol["kind"];

/** The protocol kind of a dataset record; a missing record means `rollout`. */
export function protocolKind(protocol: ProblemProtocol | null | undefined): ProtocolKind {
  return protocol?.kind ?? "rollout";
}

/** The predict declaration of a dataset, or null for a rollout dataset. */
export function predictProtocol(protocol: ProblemProtocol | null | undefined): PredictProtocol | null {
  return protocol?.kind === "predict" ? protocol : null;
}

/** Checks of the rollout protocol that do not apply to a `predict` problem. The evaluator and the loop
 *  record them as not applicable (never as failed) on every `predict` evaluation. */
export const PREDICT_NOT_APPLICABLE = [
  "amplitude band",
  "dynamics gate",
  "variance penalty",
  "spectral penalty",
  "in-band rollout controls (persistence, homogenizer)",
  "gate horizon",
  "terminal horizon",
  "code genuineness gate",
] as const;
