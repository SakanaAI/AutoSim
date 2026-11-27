// Cross-dataset retrieval. This ranks active simulations from OTHER datasets by physics similarity
// (shared tags / description terms) to the current dataset, so the agent can
// reuse techniques across problems. Logged into trace.jsonl.

import type { KB } from "../kb/store.js";
import { query as lexicalQuery, tokenize } from "./lexical.js";

interface CrossDatasetHit {
  id: string;
  datasetId: string;
  tags: string[];
  valRmse: number | null;
  matchedTerms: string[];
  /** A short, prompt-friendly gist of the simulation's source. */
  summary: string;
}

const GENERIC_TERMS = new Set(["nonlinear"]);

function informativeOverlap(a: string, b: string): string[] {
  const qa = new Set(tokenize(a).filter((t) => !GENERIC_TERMS.has(t)));
  const qb = new Set(tokenize(b).filter((t) => !GENERIC_TERMS.has(t)));
  return [...qa].filter((t) => qb.has(t)).sort();
}

/** First few non-comment code lines, trimmed to one short line. */
export function codeSummary(runCode: string, maxLen = 160): string {
  const lines = runCode
    .split("\n")
    .map((l) => l.trim())
    .filter((l) => l && !l.startsWith("#") && !l.startsWith('"""') && !l.startsWith("'''"));
  const head = lines.slice(0, 3).join(" ");
  return head.length > maxLen ? head.slice(0, maxLen) + "…" : head;
}

/**
 * Top-k active simulations from datasets OTHER than `datasetId`, ranked by physics
 * similarity (lexical overlap of the current dataset's tags/description against
 * each candidate's dataset tags/description + simulation tags). If nothing shares
 * terms, fall back to the best-scoring cross-dataset simulations so the agent always
 * sees some prior art to consider transferring.
 */
export function crossDatasetSimulations(kb: KB, datasetId: string, k = 3): CrossDatasetHit[] {
  const cur = kb.getDataset(datasetId);
  const queryText = `${(cur?.tags ?? []).join(" ")} ${cur?.description ?? ""} ${datasetId}`;
  const others = kb.listSimulations().filter((m) => m.datasetId !== datasetId);
  if (others.length === 0) return [];

  const items = others.map((m) => {
    const ds = kb.getDataset(m.datasetId);
    return {
      id: m.id,
      text: `${(ds?.tags ?? []).join(" ")} ${ds?.description ?? ""} ${m.datasetId} ${m.tags.join(" ")}`,
    };
  });
  const ranked = lexicalQuery(queryText, items, Math.max(k * 4, k));
  const byId = new Map(others.map((m) => [m.id, m]));

  const textById = new Map(items.map((i) => [i.id, i.text]));
  const chosen = ranked
    .map((r) => byId.get(r.id)!)
    .filter(Boolean)
    // Do not fall back to unrelated best-by-RMSE prior art. In recent runs,
    // tensor_ds only matched pattern through the generic term
    // "nonlinear", which made transfer worse. Require at least one informative
    // shared term and otherwise show no cross-dataset simulations.
    .filter((m) => informativeOverlap(queryText, textById.get(m.id) ?? "").length > 0)
    .slice(0, k);

  return chosen.map((m) => ({
    id: m.id,
    datasetId: m.datasetId,
    tags: m.tags,
    valRmse: m.metrics.valRmse ?? null,
    matchedTerms: informativeOverlap(queryText, textById.get(m.id) ?? ""),
    summary: codeSummary(m.runCode),
  }));
}
