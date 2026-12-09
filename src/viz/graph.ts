// Text visualization of an experiment KB: per dataset, the simulations and the
// analyses that produced them, laid out as an ASCII lineage forest. Pure with
// respect to a KB handle (read-only); the rendering helpers take plain data so
// they are unit-testable without a database.

import type { KB } from "../kb/store.js";
import type { Simulation } from "../protocol/records.js";

interface GraphSimulationNode {
  id: string;
  mcTier: string;
  // valRmse is the SELECTION OBJECTIVE, NOT a quality score — it flatters frozen persistence. The
  // main inline indicator is `valDynamicsPenalty` (the metric that separates frozen from moving:
  // 1.0 = frozen).
  valRmse: number | null;
  objectiveScore: number | null;
  valDynamicsPenalty: number | null;
  tags: string[];
  analysisId: string | null;
  parents: string[];
}

export interface GraphDataset {
  id: string;
  hasDescription: boolean;
  simulations: GraphSimulationNode[];
  analysisCount: number;
  /** The reported version (`KB.bestSimulationGate`, the run's selector stored in the KB). */
  bestId: string | null;
  bestValRmse: number | null;
  /** False when the run's dynamics gate is on and no version passes it: the reported version is
   *  then the lowest score among all versions. True otherwise. */
  dynamicsGateBound: boolean;
}

interface ExperimentGraph {
  datasets: GraphDataset[];
}

const fmt = (v: number | null): string =>
  v === null || v === undefined ? "—" : Math.abs(v) >= 1e-3 && Math.abs(v) < 1e6 ? v.toFixed(4) : v.toExponential(2);

/** Human motion descriptor from `valDynamicsPenalty`, a PHYSICAL scale decoupled from the gate
 *  threshold. dp = mean per-field |1 − tvar_pred/tvar_true|, so motion fraction ≈ 1 − dp (fraction of
 *  truth's temporal variance the prediction reproduces). FIXED bands (NOT tied to τ, so a change of τ
 *  leaves the bands in place): moves <0.70 (≥30%) / barely 0.70–0.95 (5–30%) / frozen
 *  ≥0.95 (<5%) / diverging >1.1 (over-energetic blow-up). A dp of 0.93 is "barely-moves (7%)", NOT
 *  "moving". Whether a node PASSES the gate is a separate question (dp < τ). */
export function motionOf(dp: number | null | undefined): { pct: number; state: "unknown" | "diverging" | "frozen" | "barely" | "moving"; label: string } {
  if (typeof dp !== "number" || !Number.isFinite(dp)) return { pct: NaN, state: "unknown", label: "dp=—" };
  if (dp > 1.1) return { pct: 0, state: "diverging", label: `dp=${fmt(dp)} DIVERGING` };
  const pct = Math.max(0, Math.round((1 - dp) * 100));
  if (dp >= 0.95) return { pct, state: "frozen", label: `dp=${fmt(dp)} FROZEN(${pct}% motion)` };
  if (dp >= 0.7) return { pct, state: "barely", label: `dp=${fmt(dp)} barely-moves(${pct}%)` };
  return { pct, state: "moving", label: `dp=${fmt(dp)} moves(${pct}%)` };
}

function simulationNode(kb: KB, m: Simulation): GraphSimulationNode {
  return {
    id: m.id,
    mcTier: m.mcTier,
    valRmse: m.metrics.valRmse ?? null,
    objectiveScore: m.metrics.objectiveScore ?? null,
    valDynamicsPenalty: m.metrics.valDynamicsPenalty ?? null,
    tags: m.tags,
    analysisId: m.createdByAnalysisId ?? null,
    parents: kb.parentsOf(m.id),
  };
}

/** Build the read-only graph structure from a KB. */
export function buildExperimentGraph(kb: KB): ExperimentGraph {
  const datasets: GraphDataset[] = [];
  for (const d of kb.listDatasets()) {
    const simulations = kb.listSimulations({ datasetId: d.id }).map((m) => simulationNode(kb, m));
    const gated = kb.bestSimulationGate(d.id);
    const best = gated?.simulation ?? null;
    datasets.push({
      id: d.id,
      hasDescription: Boolean(d.description),
      simulations,
      analysisCount: kb.listAnalyses({ datasetId: d.id }).length,
      bestId: best?.id ?? null,
      bestValRmse: best?.metrics.valRmse ?? null,
      dynamicsGateBound: gated?.gateBound ?? true,
    });
  }
  return { datasets };
}

/** Render one dataset's simulations as an ASCII lineage forest. Pure. */
export function renderDataset(d: GraphDataset): string {
  const lines: string[] = [];
  lines.push(`═══ DATASET ${d.id} ═══`);
  lines.push(
    `    ${d.simulations.length} simulations · ` +
      `${d.analysisCount} analyses · description ${d.hasDescription ? "yes" : "no"}`,
  );
  if (d.bestId) lines.push(`    reported version: ${d.bestId} (val_rmse=${fmt(d.bestValRmse)})`);
  // The frozen-carrier case: the gate is on and no version moves, so the report is the lowest score.
  if (d.bestId && !d.dynamicsGateBound) {
    lines.push("    ⚠ no version passes the dynamics gate; the reported version is the lowest score among all versions");
  }

  const byId = new Map(d.simulations.map((m) => [m.id, m]));
  const within = (ids: string[]) => ids.filter((id) => byId.has(id));
  // children = simulations whose parent is this simulation (lineage childId -> parentId)
  const children = new Map<string, string[]>();
  for (const m of d.simulations) for (const p of within(m.parents)) {
    if (!children.has(p)) children.set(p, []);
    children.get(p)!.push(m.id);
  }
  const roots = d.simulations.filter((m) => within(m.parents).length === 0).map((m) => m.id);

  const seen = new Set<string>();
  const renderNode = (id: string, prefix: string, isLast: boolean, isRoot: boolean) => {
    const m = byId.get(id)!;
    const branch = isRoot ? "" : isLast ? "└─ " : "├─ ";
    const mark = "●";
    const an = m.analysisId ? ` <${m.analysisId}>` : "";
    const tag = m.tags.length ? ` {${m.tags.join(",")}}` : "";
    // Main indicator = valDynamicsPenalty as a GRADUATED motion descriptor (dp 0.93 = "barely-moves
    // 7%", not "moving"); valRmse demoted to a labeled trailer.
    const motion = motionOf(m.valDynamicsPenalty);
    const pickMark = m.id === d.bestId ? " ◀reported" : "";
    lines.push(
      `    ${prefix}${branch}${mark} ${id}${an} mc=${m.mcTier} ${motion.label}` +
        ` [sel-obj val=${fmt(m.valRmse)}]${tag}${pickMark}`,
    );
    if (seen.has(id)) return;
    seen.add(id);
    const kids = (children.get(id) ?? []).filter((c) => !seen.has(c));
    const childPrefix = prefix + (isRoot ? "" : isLast ? "   " : "│  ");
    kids.forEach((c, i) => renderNode(c, childPrefix, i === kids.length - 1, false));
  };
  roots.forEach((r, i) => renderNode(r, "", i === roots.length - 1, true));
  // Any simulations not reached (shouldn't happen, but be safe).
  for (const m of d.simulations) if (!seen.has(m.id)) renderNode(m.id, "", true, true);
  return lines.join("\n");
}

/** Render the whole experiment graph as ASCII text. Pure. */
export function renderAscii(graph: ExperimentGraph): string {
  if (graph.datasets.length === 0) return "(empty experiment: no datasets)";
  return graph.datasets.map(renderDataset).join("\n\n");
}
