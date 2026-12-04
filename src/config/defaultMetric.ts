// The metric a viewer shows by default for a dataset (`defaultMetric`). It is metadata for people
// reading a run: no prompt and no selection reads it, and it is separate from the selection score.
//
// An application declares it in the metric display file of the dataset (`metrics/<kind>.json`,
// top-level `defaultMetric`; `autosim problem new` writes it from the draft key of the same name).
// `py/seed_kb.py` resolves it for each dataset of an application into the seed
// (`applications[].defaultMetrics`, refusing a name that is not a metric of the dataset), and the
// run records the value of every dataset in `run.json` (`defaultMetrics`). The fallback, in order:
// the declared metric, `objectiveScore` when the dataset's metric module defines `objective(values)`
// (the selection score), `valRmse`.

import type { RunSpec } from "../protocol/runspec.js";
import type { SeedFile } from "../protocol/seed.js";

export type DefaultMetricSource = "declared" | "objective" | "valRmse";
export interface DefaultMetric { metric: string; source: DefaultMetricSource }

/** The fallback of a dataset without an application or without a resolved value in the seed. */
const FALLBACK: DefaultMetric = { metric: "valRmse", source: "valRmse" };

/** The default metric of one dataset from the seed (the fallback without one). */
export function datasetDefaultMetric(seed: SeedFile | null, datasetId: string): DefaultMetric {
  for (const app of seed?.applications ?? []) {
    const d = app.defaultMetrics?.[datasetId];
    if (d) return d;
  }
  return FALLBACK;
}

/** The default metric of every dataset of a run, by dataset id (`run.json` `defaultMetrics`). */
export function runDefaultMetrics(seed: SeedFile | null, spec: RunSpec): Record<string, DefaultMetric> {
  return Object.fromEntries(spec.datasets.map(({ id }) => [id, datasetDefaultMetric(seed, id)]));
}
