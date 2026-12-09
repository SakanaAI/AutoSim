import { z } from "zod";

export const ExpectedChangeDirection = z.enum([
  "increase",
  "decrease",
  "toward_1",
  "unchanged",
]);
export type ExpectedChangeDirection = z.infer<typeof ExpectedChangeDirection>;

const metricName = z.string()
  .min(1)
  .max(96)
  .regex(/^[A-Za-z][A-Za-z0-9_.:-]*$/)
  .refine((name) => !/^(test|ood)(?:$|[A-Z_.:-])/i.test(name), {
    message: "held-out test/OOD metrics cannot be proposed or exposed",
  });

/** How many signed metric changes one proposal declares (checked in the refinement below). */
const EXPECTED_CHANGES_RANGE = { min: 1, max: 12 } as const;

/** The fields of `proposal.json`. The repair message and its example are read from this shape. */
const ProposalFields = z.object({
  parentSimulationIds: z.array(z.string().min(1).max(160)).max(1),
  observationIds: z.array(z.string().min(1).max(160)).min(1).max(12),
  hypothesis: z.string().trim().min(12).max(1_200),
  change: z.string().trim().min(8).max(1_200),
  expectedChanges: z.record(metricName, ExpectedChangeDirection),
});
type ProposalField = keyof typeof ProposalFields.shape;
export const PROPOSAL_FIELDS = Object.keys(ProposalFields.shape) as ProposalField[];

export const EvidenceProposal = ProposalFields.strict().superRefine((proposal, ctx) => {
  const entries = Object.entries(proposal.expectedChanges);
  if (entries.length < EXPECTED_CHANGES_RANGE.min) {
    ctx.addIssue({
      code: z.ZodIssueCode.custom,
      path: ["expectedChanges"],
      message: "at least one signed expected metric change is required",
    });
  }
  if (entries.length > EXPECTED_CHANGES_RANGE.max) {
    ctx.addIssue({
      code: z.ZodIssueCode.custom,
      path: ["expectedChanges"],
      message: "at most 12 expected metric changes may be declared",
    });
  }
  if (new Set(proposal.observationIds).size !== proposal.observationIds.length) {
    ctx.addIssue({
      code: z.ZodIssueCode.custom,
      path: ["observationIds"],
      message: "observation ids must be unique",
    });
  }
});
export type EvidenceProposal = z.infer<typeof EvidenceProposal>;

interface ProposalEvidence {
  exposedObservationIds: Iterable<string>;
  selectedParentIds: Iterable<string>;
}

/** A schema-valid proposal whose evidence does not match the attempt; `field` names the field. */
class ProposalEvidenceError extends Error {
  readonly field: ProposalField;
  constructor(field: ProposalField, message: string) {
    super(message);
    this.name = "ProposalEvidenceError";
    this.field = field;
  }
}

/** Parse the artifact and prove that every cited fact was exposed to this exact generation call. */
export function validateProposalEvidence(input: unknown, evidence: ProposalEvidence): EvidenceProposal {
  const proposal = EvidenceProposal.parse(input);
  const exposed = new Set(evidence.exposedObservationIds);
  const selectedParents = [...evidence.selectedParentIds];
  const missing = proposal.observationIds.filter((id) => !exposed.has(id));
  if (missing.length > 0) {
    throw new ProposalEvidenceError("observationIds",
      `proposal cites observation(s) not exposed to this attempt: ${missing.join(", ")}`);
  }
  if (
    proposal.parentSimulationIds.length !== selectedParents.length ||
    proposal.parentSimulationIds.some((id, index) => id !== selectedParents[index])
  ) {
    throw new ProposalEvidenceError("parentSimulationIds",
      `proposal parentSimulationIds must exactly match the candidate declaration ` +
      `(${selectedParents.join(", ") || "no parent"})`,
    );
  }
  return proposal;
}

/** A rejection of `proposal.json` as text for the attempt record and as fields for the repair
 *  message. A schema error becomes one line per failing field; an evidence error keeps its message. */
export function describeProposalRejection(error: unknown): { message: string; problems: ProposalProblem[] } {
  if (error instanceof z.ZodError) {
    const problems = proposalProblems(error);
    return {
      message: `invalid proposal.json: ${problems.map((p) => `\`${p.field}\` ${p.problem}`).join("; ")}`,
      problems,
    };
  }
  const message = error instanceof Error ? error.message : String(error);
  if (error instanceof ProposalEvidenceError) {
    return { message, problems: [{ field: error.field, problem: message, expected: proposalFieldForm(error.field) }] };
  }
  return { message, problems: [] };
}

/** The `proposal.json` part of the workbench repair message: each failing field with its expected
 *  form, the keys the framework removed, and a minimal valid example built from the schema. */
export function proposalRepairText(p: {
  problems: readonly ProposalProblem[];
  droppedKeys: readonly string[];
  example: Record<string, unknown> | null;
}): string {
  const lines: string[] = ["", "### `proposal.json`", ""];
  if (p.problems.length) {
    lines.push("Each failing field, with the form the framework expects:", "");
    for (const problem of p.problems) {
      lines.push(`- \`${problem.field}\` ${problem.problem}. Expected: ${problem.expected}.`);
    }
    lines.push("");
  }
  if (p.droppedKeys.length) {
    lines.push(
      `The framework removed the keys the contract does not define (${p.droppedKeys.map((k) => `\`${k}\``).join(", ")}) ` +
      "before this check. Write only the fields of the contract.",
      "",
    );
  }
  if (p.example) {
    lines.push(
      "A minimal valid `proposal.json` for this attempt. Keep every key, replace each text in angle " +
        "brackets with your own, and add the metrics you predict:",
      "",
      "```json",
      JSON.stringify(p.example, null, 2),
      "```",
    );
  }
  return `${lines.join("\n")}\n`;
}

/** What the preflight changed in a `proposal.json` before validating it. Both lists are empty for a
 *  file that already matches the schema, which is then validated exactly as written. */
export interface ProposalNormalization {
  /** Top-level keys the schema does not define, removed before validation. */
  droppedKeys: string[];
  /** `expectedChanges` values that name one direction in another spelling (`matchDirection`). */
  directions: Array<{ metric: string; from: string; to: ExpectedChangeDirection }>;
}

const isPlainObject = (v: unknown): v is Record<string, unknown> =>
  typeof v === "object" && v !== null && !Array.isArray(v);

/** The word stem of a direction, so an inflected form names it: `increas` matches `increases`,
 *  `increased`, `increasing`; `unchang` matches `unchanging`. */
const directionStem = (direction: string): string => direction.replace(/ed$|e$/, "");

/** The directions one word names: the direction itself or an inflected form of it. */
function directionsNamedBy(word: string): ExpectedChangeDirection[] {
  return ExpectedChangeDirection.options.filter((d) => word === d || word.startsWith(directionStem(d)));
}

/** Read a non-conforming `expectedChanges` value as the one direction it names, or null.
 *
 *  Accepted spellings, each only when exactly one direction matches: a different case or
 *  surrounding whitespace (`Decrease `); a space or `-` for `_` and `towards` for `toward`
 *  (`toward 1`); an inflected form (`decreases`); a prefix of at least three letters (`dec`); and
 *  one direction word followed by an explanation in which no other direction word appears
 *  (`decrease: the wavelength error falls`). Prose that starts with any other word
 *  (`Should remain small`) names no direction and stays invalid. */
export function matchDirection(value: string): ExpectedChangeDirection | null {
  const text = value.trim().toLowerCase().replace(/\btowards\b/g, "toward").replace(/\btoward[\s-]+1\b/g, "toward_1");
  const joined = text.replace(/[\s-]+/g, "_");
  const exact = ExpectedChangeDirection.safeParse(joined);
  if (exact.success) return exact.data;
  const words = text.split(/[^a-z0-9_]+/).filter(Boolean);
  const first = words[0];
  if (first === undefined) return null;
  if (words.length === 1) {
    const named = ExpectedChangeDirection.options.filter((d) =>
      directionsNamedBy(first).includes(d) || (first.length >= 3 && d.startsWith(first)));
    return named.length === 1 ? named[0]! : null;
  }
  const named = directionsNamedBy(first);
  if (named.length !== 1) return null;
  const others = words.slice(1).flatMap(directionsNamedBy).filter((d) => d !== named[0]);
  return others.length === 0 ? named[0]! : null;
}

/** Remove top-level keys the schema does not define and read `expectedChanges` values that name one
 *  direction (`matchDirection`). Nothing is added: a missing field stays missing. A file that already
 *  matches the schema comes back with the same keys, values and key order. */
export function normalizeProposal(input: unknown): { value: unknown; normalization: ProposalNormalization } {
  const normalization: ProposalNormalization = { droppedKeys: [], directions: [] };
  if (!isPlainObject(input)) return { value: input, normalization };
  const known = new Set<string>(PROPOSAL_FIELDS);
  const kept = Object.entries(input).filter(([key]) => {
    if (!known.has(key)) normalization.droppedKeys.push(key);
    return known.has(key);
  }).map(([key, field]): [string, unknown] => {
    if (key !== "expectedChanges" || !isPlainObject(field)) return [key, field];
    // `Object.fromEntries` keeps a `__proto__` metric as an own key, as `JSON.parse` wrote it.
    return [key, Object.fromEntries(Object.entries(field).map(([metric, direction]): [string, unknown] => {
      if (typeof direction !== "string" || ExpectedChangeDirection.safeParse(direction).success) return [metric, direction];
      const matched = matchDirection(direction);
      if (matched) normalization.directions.push({ metric, from: direction, to: matched });
      return [metric, matched ?? direction];
    }))];
  });
  return { value: Object.fromEntries(kept), normalization };
}

export const proposalNormalized = (n: ProposalNormalization): boolean =>
  n.droppedKeys.length > 0 || n.directions.length > 0;

/** One failing field of a `proposal.json`, for the repair message. */
export interface ProposalProblem {
  /** Dotted path of the field (`expectedChanges.valRmse`), or `(file)` for the file as a whole. */
  field: string;
  /** What is wrong with the value as written. */
  problem: string;
  /** The form the schema expects for the field. */
  expected: string;
}

/** What each field is for. The type requires one entry per schema field and no other. */
const FIELD_PURPOSE: Record<ProposalField, string> = {
  parentSimulationIds: "the id of the parent you build on, as in your `# PARENT:` header; empty for a first version",
  observationIds: "observation ids exposed in this prompt",
  hypothesis: "one falsifiable sentence about the data",
  change: "the one change this candidate makes",
  expectedChanges: "the metric changes you predict (no test or OOD metric)",
};

const countText = (min: number, max: number | undefined): string =>
  max === undefined ? `at least ${min}` : min === max ? `${min}` : max - min === 1 ? `${min} or ${max}` : `${min} to ${max}`;

/** The form of one schema field, read from the zod definition. */
function schemaForm(schema: z.ZodTypeAny): string {
  if (schema instanceof z.ZodArray) {
    const def = schema._def as { minLength: { value: number } | null; maxLength: { value: number } | null };
    return `a list of ${countText(def.minLength?.value ?? 0, def.maxLength?.value)} id strings`;
  }
  if (schema instanceof z.ZodString) {
    return `a string of ${countText(schema.minLength ?? 0, schema.maxLength ?? undefined)} characters`;
  }
  if (schema instanceof z.ZodRecord && schema.valueSchema instanceof z.ZodEnum) {
    const options = (schema.valueSchema.options as string[]).map((o) => `"${o}"`).join(", ");
    return `an object of ${countText(EXPECTED_CHANGES_RANGE.min, EXPECTED_CHANGES_RANGE.max)} entries, ` +
      `each a metric name mapped to one of ${options}`;
  }
  return "a JSON value";
}

/** The expected form of a top-level field: its zod form and what it is for. */
export function proposalFieldForm(field: string): string {
  if (!(PROPOSAL_FIELDS as string[]).includes(field)) {
    return `a JSON object with exactly the keys ${PROPOSAL_FIELDS.map((f) => `\`${f}\``).join(", ")}`;
  }
  const key = field as ProposalField;
  return `${schemaForm(ProposalFields.shape[key])}: ${FIELD_PURPOSE[key]}`;
}

const clip = (text: string, n: number): string => (text.length > n ? `${text.slice(0, n - 1)}…` : text);

/** The failing fields of a schema error, one entry per field and problem. */
export function proposalProblems(error: z.ZodError): ProposalProblem[] {
  const out: ProposalProblem[] = [];
  const seen = new Set<string>();
  for (const issue of error.issues) {
    const field = issue.path.length ? issue.path.join(".") : "(file)";
    const problem = issue.code === z.ZodIssueCode.invalid_type
      ? (issue.received === "undefined" ? "missing" : `is a ${issue.received}, not a ${issue.expected}`)
      : issue.code === z.ZodIssueCode.invalid_enum_value
        ? `is ${JSON.stringify(clip(String(issue.received), 120))}`
        : issue.message;
    const key = `${field}\0${problem}`;
    if (seen.has(key)) continue;
    seen.add(key);
    const top = issue.path.length ? String(issue.path[0]) : "(file)";
    // An entry of a list or map: the form of one value, where the schema names its options.
    const expected = issue.path.length > 1 && issue.code === z.ZodIssueCode.invalid_enum_value
      ? `one of ${issue.options.map((o) => `"${String(o)}"`).join(", ")}`
      : proposalFieldForm(top);
    out.push({ field, problem, expected });
  }
  return out;
}

/** The facts of one attempt that a valid example proposal has to cite. */
interface ProposalExampleContext {
  /** Observation ids exposed to this attempt, most relevant first. */
  observationIds: readonly string[];
  /** The parent the source declares (empty for a first version). */
  parentIds: readonly string[];
}

/** A minimal `proposal.json` built from the schema shape: every field, the smallest valid count of
 *  ids and entries, and a placeholder text in angle brackets for each text field. Returns null when
 *  the result does not pass the schema, so the repair message never shows an invalid example. */
export function exampleProposal(ctx: ProposalExampleContext): Record<string, unknown> | null {
  const example: Record<string, unknown> = {};
  for (const field of PROPOSAL_FIELDS) {
    const schema: z.ZodTypeAny = ProposalFields.shape[field];
    if (schema instanceof z.ZodArray) {
      const def = schema._def as { minLength: { value: number } | null; maxLength: { value: number } | null };
      const min = def.minLength?.value ?? 0;
      const pool = field === "parentSimulationIds" ? ctx.parentIds : field === "observationIds" ? ctx.observationIds : [];
      const items = pool.slice(0, Math.max(min, Math.min(pool.length, 1)));
      while (items.length < min) items.push("<id>");
      example[field] = items.slice(0, def.maxLength?.value ?? items.length);
    } else if (schema instanceof z.ZodString) {
      const text = `<${FIELD_PURPOSE[field]}>`;
      example[field] = text.padEnd(schema.minLength ?? 0, ".").slice(0, schema.maxLength ?? text.length);
    } else if (schema instanceof z.ZodRecord && schema.valueSchema instanceof z.ZodEnum) {
      const options = schema.valueSchema.options as string[];
      example[field] = { valRmse: options.includes("decrease") ? "decrease" : options[0] };
    }
  }
  return EvidenceProposal.safeParse(example).success ? example : null;
}

export const PredictionAssessment = z.object({
  expected: ExpectedChangeDirection,
  parent: z.number().nullable(),
  child: z.number().nullable(),
  delta: z.number().nullable(),
  status: z.enum(["supported", "contradicted", "unmeasured"]),
  reason: z.string(),
});
export type PredictionAssessment = z.infer<typeof PredictionAssessment>;

const EPS_ABS = 1e-12;
const EPS_REL = 0.01;

/** Check declared signed changes without turning them into a framework objective. */
export function assessExpectedChanges(
  expected: Record<string, ExpectedChangeDirection>,
  parentMetrics: Record<string, number> | null,
  childMetrics: Record<string, number>,
): Record<string, PredictionAssessment> {
  const out: Record<string, PredictionAssessment> = {};
  for (const [metric, direction] of Object.entries(expected)) {
    const rawParent = parentMetrics?.[metric];
    const rawChild = childMetrics[metric];
    const parent = typeof rawParent === "number" && Number.isFinite(rawParent) ? rawParent : null;
    const child = typeof rawChild === "number" && Number.isFinite(rawChild) ? rawChild : null;
    if (parent === null || child === null) {
      out[metric] = {
        expected: direction,
        parent,
        child,
        delta: null,
        status: "unmeasured",
        reason: parentMetrics === null
          ? "root proposal has no parent measurement"
          : "metric was not measured on both parent and child",
      };
      continue;
    }
    const delta = child - parent;
    const tolerance = Math.max(EPS_ABS, Math.abs(parent) * EPS_REL);
    let supported: boolean;
    if (direction === "increase") supported = delta > tolerance;
    else if (direction === "decrease") supported = delta < -tolerance;
    else if (direction === "toward_1") {
      supported = Math.abs(child - 1) + tolerance < Math.abs(parent - 1);
    } else {
      supported = Math.abs(delta) <= tolerance;
    }
    out[metric] = {
      expected: direction,
      parent,
      child,
      delta,
      status: supported ? "supported" : "contradicted",
      reason: supported
        ? `observed change matched '${direction}' within a 1% relative tolerance`
        : `observed change did not match '${direction}' within a 1% relative tolerance`,
    };
  }
  return out;
}
