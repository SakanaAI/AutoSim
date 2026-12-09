// The exploration measures of a finished run, for `metrics.json` (key `explorationMeasures`) and
// `summary.md`, read from the bundle on disk at the end of the run. Best-effort: a failure is logged and the run's other outputs are written.

import { loadRunInputs } from "./readers.js";
import { computeExploreStats, EXPLORE_STATS_SCHEMA, type ExploreStats } from "./stats.js";

interface ExplorationMeasuresBlock {
  schema: string;
  datasets: ExploreStats[];
}

export function explorationMeasuresAtRunEnd(kbPath: string, bundleDir: string): ExplorationMeasuresBlock | null {
  try {
    const datasets = loadRunInputs({ kb: kbPath, bundle: bundleDir }).map((r) => computeExploreStats(r));
    return { schema: EXPLORE_STATS_SCHEMA, datasets };
  } catch (cause) {
    process.stderr.write(`[bundle] exploration measures not computed: ${cause instanceof Error ? cause.message : String(cause)}\n`);
    return null;
  }
}

const f2 = (x: number | null | undefined): string => (x === null || x === undefined ? "—" : x.toFixed(2));

/** The `summary.md` section: one row per dataset. */
export function explorationMeasuresMarkdown(block: ExplorationMeasuresBlock): string[] {
  const lines = [
    "## Exploration",
    "",
    "Definitions: docs/exploration-measures.md in the AutoSim repository.",
    "",
    "| dataset | attempts | roots | max depth | branch points | identical / parameter-only / structural | median structural tokens | within 1% of parent | improves >1% | repeated outcomes |",
    "|---|---|---|---|---|---|---|---|---|---|",
  ];
  for (const s of block.datasets) {
    const ck = s.changeKinds.all ?? s.changeKinds.admitted;
    const objective = s.metricMovement.primary.find((m) => m.key === s.objectiveKey) ?? s.metricMovement.primary[0];
    const rep = s.repeats.byMetricVector;
    lines.push(
      `| ${s.datasetId} | ${s.attempts} | ${s.lineage.roots} | ${s.lineage.maxDepth ?? "—"} | ${s.lineage.branchPoints} | ` +
      `${ck.identical} / ${ck.parameterOnly} / ${ck.structural} | ${ck.structuralMedianTokens ?? "—"} | ` +
      `${f2(objective?.withinBand)} (${objective?.key ?? "—"}) | ${f2(objective?.improves)} | ${rep ? `${rep.repeats} of ${rep.n}` : "—"} |`,
    );
  }
  lines.push("");
  return lines;
}
