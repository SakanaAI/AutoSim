import { z } from "zod";

const Sha256 = z.string().regex(/^[0-9a-f]{64}$/);

export const CANDIDATE_CHOICE_SCHEMA = "autosim.candidate-choice/v1" as const;

/** Import-mode ceiling. Matches the surfaced-inventory cap: nothing beyond it can be declared. */
const MAX_CANDIDATE_USES = 8;

/**
 * Agent-declared implementation operation for a simulation candidate.
 *
 * Storage remains framework-owned. This declaration tells the framework whether the candidate is
 * one-off inline code or creates/reuses a portable capability definition.
 *
 * `uses` is ORTHOGONAL to `kind`: it names immutable capability definitions whose source root the
 * framework puts on the child's import path (the utils/-shelf model), instead of the whole-bundle
 * operations that REPLACE the candidate program. An `inline` candidate with `uses` still writes its
 * own simulation file and imports from the materialized roots.
 */
export const CandidateArtifactChoice = z.object({
  schema: z.literal(CANDIDATE_CHOICE_SCHEMA),
  kind: z.enum(["inline", "configure", "fork", "author"]),
  baseCapabilityHash: Sha256.optional(),
  uses: z.array(Sha256).max(MAX_CANDIDATE_USES)
    .refine((xs) => new Set(xs).size === xs.length, "duplicate used capability")
    .optional(),
}).strict().superRefine((choice, ctx) => {
  const needsBase = choice.kind === "configure" || choice.kind === "fork";
  if (needsBase && choice.baseCapabilityHash === undefined) {
    ctx.addIssue({
      code: z.ZodIssueCode.custom,
      path: ["baseCapabilityHash"],
      message: `${choice.kind} requires baseCapabilityHash`,
    });
  }
  if (!needsBase && choice.baseCapabilityHash !== undefined) {
    ctx.addIssue({
      code: z.ZodIssueCode.custom,
      path: ["baseCapabilityHash"],
      message: `${choice.kind} must not declare baseCapabilityHash`,
    });
  }
});
export type CandidateArtifactChoice = z.infer<typeof CandidateArtifactChoice>;
