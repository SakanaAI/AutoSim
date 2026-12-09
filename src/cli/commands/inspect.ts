// Read-only inspection of a KB, plus the agent's annotation verb `simulation note`. Every command
// writes JSON to stdout (logs to stderr), so humans and agents share the same surface.
// `simulation best`, `simulation show` and `analysis ls` print text for a person and JSON with
// `--json` or inside an agent call (`inspectText.ts`).

import { KB } from "../../kb/store.js";
import { query as lexicalQuery } from "../../retrieval/lexical.js";
import { agentVisibleMetricValues } from "../../kb/metricProjection.js";
import { analysesText, noBestText, simulationText, wantsJson } from "./inspectText.js";

const out = (v: unknown) => process.stdout.write(JSON.stringify(v, null, 2) + "\n");

/** Hard invariant — test/ood NEVER agent-visible. In AGENT-SHIM context
 *  (`AUTOSIM_INTERNAL_AGENT_SHIM=1`, set in the environment of every agent call; the injected `autosim` shim runs
 *  there) strip held-out splits from a simulation record before it reaches the agent: `test`/`ood`-prefixed
 *  FLAT metric keys + test/ood metricValue splits. The KB the shim reads is the call's copy
 *  (`analysis/agentKbView.ts`), which holds no held-out values either, so this filter is the second of
 *  two. The HUMAN/reporting path (no marker) returns the record UNFILTERED — byte-identical (the parity gate). */
export function agentSafeSim<T extends { metrics?: Record<string, number>; metricValues?: Record<string, unknown> } | null>(m: T): T {
  if (process.env.AUTOSIM_INTERNAL_AGENT_SHIM !== "1" || m == null) return m;
  const metrics: Record<string, number> = {};
  for (const [k, v] of Object.entries(m.metrics ?? {})) {
    if (!/^(test|ood)/i.test(k)) metrics[k] = v;
  }
  return {
    ...m,
    metrics,
    ...(m.metricValues ? { metricValues: agentVisibleMetricValues(m.metricValues) } : {}),
  };
}
const withKb = <T>(path: string, fn: (kb: KB) => T): T => {
  const kb = new KB(path);
  try {
    return fn(kb);
  } finally {
    kb.close();
  }
};

/** The read commands open the KB read-only (`KB.openReadOnly`): no journal change, nothing
 *  written, so they are safe on the KB of a running job. An agent's shim runs them on the call's KB
 *  copy. The one write command, `simulation note` (`withKb`), is permitted by the shim's allowlist
 *  (`analysis/shimGuard.ts`) in the modification call only, where it writes the copy. */
const withReadKb = <T>(path: string, fn: (kb: KB) => T): T => {
  const kb = KB.openReadOnly(path);
  try {
    return fn(kb);
  } finally {
    kb.close();
  }
};

/** Every capability definition with its shelf state — the catalogue behind the capped, ranked shelf
 *  an iteration actually sees, so a hidden-but-present utility is inspectable. */
export function capabilityLs(kbPath: string, opts: { dataset?: string } = {}): void {
  withReadKb(kbPath, (kb) => {
    const shelved = new Map(
      kb.listCapabilityShelf({ datasetId: opts.dataset, limit: Number.MAX_SAFE_INTEGER })
        .map((entry, rank) => [entry.bundle.capabilityHash, { rank, entry }]),
    );
    out({
      kb: kbPath,
      dataset: opts.dataset ?? null,
      capabilities: kb.listCapabilityDefinitions().map((definition) => {
        const shelf = shelved.get(definition.capabilityHash);
        return {
          ...definition,
          // `shelfRank` is the position in the RANKED order; only the first CAPABILITY_SHELF_LIMIT
          // of them are ever surfaced to an agent. Null = not on this shelf (the dataset filter
          // excludes it, or the definition has no instance).
          shelfRank: shelf?.rank ?? null,
          useCount: shelf?.entry.useCount ?? null,
          originDatasetId: shelf?.entry.originDatasetId ?? null,
          lastUsedAt: shelf?.entry.lastUsedAt ?? null,
        };
      }),
    });
  });
}

export function kbStatus(kbPath: string): void {
  withReadKb(kbPath, (kb) => {
    const datasets = kb.listDatasets();
    out({
      datasets: datasets.length,
      simulations: kb.listSimulations().length,
      calibrations: kb.listCalibrations().length,
      analyses: kb.listAnalyses().length,
      observations: kb.listObservations({ status: "complete" }).length,
      perDataset: datasets.map((d) => ({
        id: d.id,
        hasDescription: d.description !== null,
        simulations: kb.listSimulations({ datasetId: d.id }).length,
        best: kb.bestSimulation(d.id)?.id ?? null,
        bestValRmse: kb.bestSimulation(d.id)?.metrics.valRmse ?? null,
        deadEnds: d.deadEnds.length,
      })),
    });
  });
}

export function kbQuery(kbPath: string, text: string, k: number): void {
  withReadKb(kbPath, (kb) => {
    const items = [
      ...kb.listDatasets().map((d) => ({ id: d.id, kind: "dataset" as const, text: `${d.id} ${d.description ?? ""} ${d.tags.join(" ")}` })),
      ...kb.listSimulations().map((m) => ({ id: m.id, kind: "simulation" as const, text: `${m.tags.join(" ")} ${m.notes}` })),
      ...kb.listCalibrations().map((c) => ({ id: c.id, kind: "calibration" as const, text: `${c.findings} ${c.code}` })),
      ...kb.listAnalyses().map((a) => ({ id: a.id, kind: "analysis" as const, text: a.findings })),
      ...kb.listObservations({ status: "complete" }).map((observation) => ({
        id: observation.id,
        kind: "observation" as const,
        text: `${observation.toolName} ${observation.summary}`,
      })),
    ];
    const byId = new Map(items.map((i) => [i.id, i.kind]));
    const hits = lexicalQuery(text, items, k).map((h) => ({ id: h.id, kind: byId.get(h.id), score: Number(h.score.toFixed(4)) }));
    out({ query: text, hits });
  });
}

export function datasetLs(kbPath: string): void {
  withReadKb(kbPath, (kb) => out(kb.listDatasets()));
}

export function simulationLs(kbPath: string, o: { dataset?: string; status?: "active" }): void {
  if (o.status !== undefined && o.status !== "active") throw new Error(`--status must be active, got '${o.status}'`);
  withReadKb(kbPath, (kb) => out(kb.listSimulations({ datasetId: o.dataset })));
}

export function analysisLs(kbPath: string, o: { dataset?: string; json?: boolean }): void {
  withReadKb(kbPath, (kb) => {
    const analyses = kb.listAnalyses({ datasetId: o.dataset });
    if (wantsJson(o.json)) out(analyses);
    else process.stdout.write(analysesText(analyses));
  });
}

export function observationLs(
  kbPath: string,
  o: { dataset?: string; simulation?: string; status?: "complete" | "failed" },
): void {
  withReadKb(kbPath, (kb) => out(kb.listObservations({
    datasetId: o.dataset,
    simulationId: o.simulation,
    status: o.status,
  })));
}

export function observationShow(kbPath: string, id: string): void {
  withReadKb(kbPath, (kb) => {
    const observation = kb.getObservation(id);
    if (!observation) throw new Error(`observation '${id}' not found`);
    out(observation);
  });
}

export function calibrationLs(kbPath: string, o: { dataset?: string }): void {
  withReadKb(kbPath, (kb) => out(kb.listCalibrations({ datasetId: o.dataset })));
}

/** `autosim kb journal`: the development journal (one row per entry) as JSON. Read-only. */
export function journalLs(kbPath: string, o: { dataset?: string }): void {
  if (process.env.AUTOSIM_INTERNAL_AGENT_SHIM === "1") {
    throw new Error("autosim kb journal is not available to the agent");
  }
  withReadKb(kbPath, (kb) => out(kb.listJournal({ datasetId: o.dataset })));
}

export function calibrationShow(kbPath: string, id: string): void {
  withReadKb(kbPath, (kb) => {
    const c = kb.getCalibration(id);
    if (!c) throw new Error(`calibration '${id}' not found`);
    out(c);
  });
}

export function simulationShow(kbPath: string, id: string, o: { json?: boolean } = {}): void {
  withReadKb(kbPath, (kb) => {
    const m = kb.getSimulation(id);
    if (!m) throw new Error(`simulation '${id}' not found`);
    const parents = kb.parentsOf(id);
    const children = kb.childrenOf(id);
    if (wantsJson(o.json)) out(agentSafeSim({ ...m, parents, children }));
    else process.stdout.write(simulationText(kbPath, m, { parents, children, code: true }));
  });
}

export function simulationBest(kbPath: string, o: { dataset: string; json?: boolean }): void {
  withReadKb(kbPath, (kb) => {
    const best = kb.bestSimulation(o.dataset);
    if (wantsJson(o.json)) out(agentSafeSim(best));
    else process.stdout.write(best ? simulationText(kbPath, best, { code: true }) : noBestText(o.dataset));
  });
}

/** The agent's annotation verb: metrics and evaluation stay framework-owned. */
export function simulationNote(kbPath: string, id: string, o: { text: string }): void {
  withKb(kbPath, (kb) => {
    if (!kb.getSimulation(id)) throw new Error(`simulation '${id}' not found`);
    kb.setSimulationNotes(id, o.text);
    out({ ok: true, simulation: id, notes: o.text });
  });
}
