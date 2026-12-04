// Lexical retrieval over KB text (dataset descriptions, simulation notes, analysis
// findings). Pure token-overlap scoring — the cheap, deterministic baseline
// behind `autosim kb query`.

import { compareVersionIds } from "../util/versionIds.js";

const STOPWORDS = new Set([
  "the", "a", "an", "of", "to", "and", "or", "in", "on", "for", "with", "is",
  "are", "be", "by", "as", "at", "this", "that", "it", "its",
]);

export function tokenize(text: string): string[] {
  return text
    .toLowerCase()
    .split(/[^a-z0-9]+/)
    .filter((t) => t.length > 1 && !STOPWORDS.has(t));
}

interface RetrievalItem {
  id: string;
  text: string;
}

interface ScoredItem {
  id: string;
  score: number;
}

/**
 * Rank items by how many distinct query tokens they contain (coverage), with a
 * small term-frequency bonus. Deterministic: ties break by id. Zero-score
 * items are dropped.
 */
export function query(queryText: string, items: RetrievalItem[], k = 10): ScoredItem[] {
  const qTokens = new Set(tokenize(queryText));
  if (qTokens.size === 0) return [];

  const scored: ScoredItem[] = [];
  for (const item of items) {
    const docTokens = tokenize(item.text);
    if (docTokens.length === 0) continue;
    const counts = new Map<string, number>();
    for (const t of docTokens) counts.set(t, (counts.get(t) ?? 0) + 1);

    let coverage = 0;
    let tf = 0;
    for (const q of qTokens) {
      const c = counts.get(q);
      if (c) {
        coverage += 1;
        tf += c;
      }
    }
    if (coverage === 0) continue;
    // Coverage dominates; tf only nudges within equal coverage.
    const score = coverage + tf / (tf + docTokens.length);
    scored.push({ id: item.id, score });
  }

  scored.sort((a, b) => b.score - a.score || compareVersionIds(a.id, b.id, (x, y) => x.localeCompare(y)));
  return scored.slice(0, k);
}
