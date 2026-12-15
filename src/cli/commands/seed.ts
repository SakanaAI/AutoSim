// Seed a KB from a seed JSON (datasets + comparison harness, written by py/seed_kb.py). TypeScript is
// the single writer; the Python seeder only emits JSON. Idempotent: existing datasets are skipped.
// The KB starts with no simulations: each dataset carries its access code, description, rubric and
// reference sources, and the agent discovers every simulation from scratch.

import { KB } from "../../kb/store.js";
import type { SeedFile } from "../../protocol/seed.js";

export interface SeedResult {
  seeded: string[];
  skipped: string[];
}

/** Seed datasets into an OPEN KB. */
export function seedInto(
  kb: KB,
  seed: SeedFile,
  opts: {
    only?: Set<string>;
    /** Refuse a dataset whose description is missing. */
    requireDescription?: boolean;
  } = {},
): SeedResult {
  const { only } = opts;
  const seeded: string[] = [];
  const skipped: string[] = [];

  if (seed.comparisonCode) kb.setMeta("comparisonCode", seed.comparisonCode);
  // ERA WITNESS: record the dtype this seed's access codes decode at, so the KB itself says which
  // decode era its baked accessCode belongs to. Unstamped (pre-float32) seeds write nothing, and
  // the ABSENCE of `kb_meta.decodeDtype` is the float64-era marker — never backfill a default here.
  if (seed.decodeDtype) kb.setMeta("decodeDtype", seed.decodeDtype);

  for (const d of seed.datasets) {
    if (only && !only.has(d.id)) continue;
    if (kb.getDataset(d.id)) {
      skipped.push(d.id);
      continue;
    }
    // A missing description is an accident; it fails at seed time rather than many iterations later.
    if (opts.requireDescription && !d.description) {
      throw new Error(`dataset '${d.id}' has no description. Add its description and regenerate the seed.`);
    }
    kb.addDataset({
      id: d.id,
      accessCode: d.accessCode,
      description: d.description,
      tags: d.tags,
      fieldNames: d.fieldNames,
      // Static material/geometry context is a physical data role, kept separate from the scored
      // fieldNames.
      staticFieldNames: d.staticFieldNames,
      // The reference sources reach the agent as dataset documentation, never as a simulation of the KB.
      references: d.references.map((r) => ({ code: r.runCode, source: r.source, notes: r.notes })),
      rubric: d.rubric ?? null,
      // The feasibility ceiling is a physical property of the data (trajectory length). The agent
      // never sees it; only the framework's horizon clamp reads it.
      maxHorizon: d.maxHorizon ?? null,
      // The interface contract describes the data layout, not the task.
      promptContract: d.promptContract ?? null,
      // The evaluation protocol is part of the problem definition, kept under every kb-init regime.
      protocol: d.protocol ?? null,
    });
    seeded.push(d.id);
  }
  return { seeded, skipped };
}
