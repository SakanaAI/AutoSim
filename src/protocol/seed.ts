// Schema for the seed file emitted by py/seed_kb.py and ingested by
// `autosim run --seed` (and the seed `autosim run --app` writes). The seed creates the first KB instances: datasets +
// (optional) descriptions + the comparison harness. It carries NO warm-start
// simulations: experiment KBs start description-only so seeded
// code can't bias discovery. `references` is a separate channel — the
// reference solver per dataset, shown to the agent as dataset documentation, never
// seeded into the KB as a simulation.

import { z } from "zod";
import { ProblemProtocol } from "./problemProtocol.js";

export const SeedReference = z.object({
  tags: z.array(z.string()).default([]),
  runCode: z.string(),
  notes: z.string().default(""),
  /** Provenance for a referenced-KB generator: repo URL @ commit / file. */
  source: z.string().default(""),
});
export type SeedReference = z.infer<typeof SeedReference>;

export const SeedDataset = z.object({
  id: z.string().min(1),
  accessCode: z.string().default(""),
  description: z.string().nullable().default(null),
  tags: z.array(z.string()).default([]),
  fieldNames: z.array(z.string()).default([]),
  /** Ordered time-independent spatial context channels; never prediction/scoring channels. */
  staticFieldNames: z.array(z.string()).default([]),
  /** The scored channels, from `ProblemSpec.n_scored_fields`: every metric scores only the first N
   *  channels of `fieldNames`. Absent = every channel. */
  nScoredFields: z.number().int().positive().optional(),
  /** Feasibility ceiling (`T - n_steps_input`), from `dataset_registry`. Null = unbounded. */
  maxHorizon: z.number().int().positive().nullable().default(null),
  /** Evaluation protocol declared at problem setup (`problemProtocol.ts`). Absent = `rollout`. */
  protocol: ProblemProtocol.nullable().default(null),
  /** Interface contract the modification prompt states verbatim (Markdown with its own heading),
   *  from `ProblemSpec.prompt_contract`: facts about the data layout every program must respect.
   *  Null = none. */
  promptContract: z.string().nullable().default(null),
  /** Reference solver(s), shown to the agent as documentation; never a warm-start simulation. */
  references: z.array(SeedReference).default([]),
  /** Per-dataset rubric: component checklist + cheat-signatures (semantic info,
   *  like the description). Null = no rubric. */
  rubric: z
    .object({
      components: z.array(z.string()).default([]),
      cheatSignatures: z.array(z.string()).default([]),
      notes: z.string().default(""),
    })
    .nullable()
    .default(null),
});
export type SeedDataset = z.infer<typeof SeedDataset>;

/** The metric definitions of one problem (a dataset whose display file `metrics/<kind>.json`
 *  defines `metrics` or `penalties`), as `py/seed_kb.py` records them: what a reader of the run
 *  needs to know each metric's unit and better direction. No code. */
export const SeedMetricDefinitions = z.object({
  kind: z.string(),
  metrics: z.array(z.object({
    name: z.string(),
    title: z.string().default(""),
    description: z.string().default(""),
    unit: z.string().default(""),
    direction: z.enum(["lower", "higher"]),
    aggregate: z.string().default("mean"),
    builtin: z.boolean().default(false),
    function: z.string().default(""),
  })).default([]),
  penalties: z.object({ dynamics: z.boolean(), variance: z.boolean() }),
});
export type SeedMetricDefinitions = z.infer<typeof SeedMetricDefinitions>;

/** Provenance of one application directory (`AUTOSIM_APP_DIR`) whose datasets the seed carries,
 *  written by `py/seed_kb.py` (`Application.provenance` in `py/dataset_registry.py`). */
export const SeedApplication = z.object({
  name: z.string(),
  dir: z.string(),
  datasets: z.array(z.string()).default([]),
  /** Declared data roots of its datasets, hidden from the agent like the directory itself. */
  dataRoots: z.array(z.string()).default([]),
  /** Resolved data location of each dataset (`<data root>/<name>`). */
  datasetRoots: z.record(z.string(), z.string()).default({}),
  /** Reader's names of its datasets in run views (`ProblemSpec.display_name`). */
  displayNames: z.record(z.string(), z.string()).default({}),
  /** Problem-defined metrics of its datasets, by dataset id. Absent when none defines any. */
  metricDefinitions: z.record(z.string(), SeedMetricDefinitions).optional(),
  /** The metric a viewer shows by default, by dataset id (`src/config/defaultMetric.ts`): present for a
   *  dataset whose metric display file declares `defaultMetric` or whose metric module defines
   *  `objective(values)`; a dataset without an entry shows `valRmse`. No prompt reads it. */
  defaultMetrics: z.record(z.string(), z.object({
    metric: z.string(),
    source: z.enum(["declared", "objective", "valRmse"]),
  })).optional(),
});
export type SeedApplication = z.infer<typeof SeedApplication>;

export const SeedFile = z.object({
  comparisonCode: z.string().default(""),
  datasets: z.array(SeedDataset).default([]),
  /** ERA WITNESS — the dtype this seed's access codes decode stored fields into ("float32").
   *  Stored as `kb_meta.decodeDtype` and surfaced in `run.json`'s `dataDecode` block.
   *  EMPTY means the seed predates the float32 era, i.e. it decodes at float64. Recordings either
   *  side of that boundary are not digit-exact reproducible against each other; see README
   *  "Data decode precision". Never default this to "float32" — an unstamped old seed would then
   *  claim an era it was not generated in. */
  decodeDtype: z.string().default(""),
  /** The application directories the seed's application datasets came from. Absent (empty) when
   *  the seed was generated without `AUTOSIM_APP_DIR`. */
  applications: z.array(SeedApplication).optional(),
});
export type SeedFile = z.infer<typeof SeedFile>;
