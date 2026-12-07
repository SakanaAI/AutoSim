// Totals of the analysis-content calls of a bundle, read from `analysis-content/calls.jsonl`. A
// leaf module (no agent or prompt imports), so the run bundle can report the totals in
// `metrics.json`.

import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";

import { CALLS_FILE, CONTENT_DIR, type MappingMeasures } from "./format.js";

/** One line of `calls.jsonl`. */
export interface ContentCallRecord {
  seq: number;
  date: string;
  kind: "mapping" | "discoveries";
  versionId?: string;
  iteration?: number;
  ok: boolean;
  failure: string | null;
  problems: string[];
  attempts: number;
  replySource: string;
  inputTokens: number | null;
  outputTokens: number | null;
  totalTokens: number | null;
  durationMs: number;
  /** `writeup`: no separate call was made; the content came from the write-up reply of attempt
   *  `attemptId`, and its tokens are counted under the write-up call.
   *  Absent on a line of a standalone generation call. */
  origin?: "writeup";
  attemptId?: string;
  /** On a discoveries line: the outcome of the plain summary taken from the same reply. */
  plainSummary?: { ok: boolean; problems: string[] };
  /** On a mapping line: the measures of the reply's entries (length, line ranges, prose, numbers
   *  outside the mapped lines). Absent when the reply held no JSON object. */
  measures?: MappingMeasures;
}

/** Totals of the generation calls recorded in a bundle, for `metrics.json`. Null when the run made
 *  none. The mappings taken from write-up replies are no calls: they are counted apart, under
 *  `fromWriteup` (`mapped`: stored, `failed`: missing or failed a check, so the separate call ran),
 *  present only when there is one. */
export function analysisContentUsage(bundleDir: string): {
  calls: number; mappingCalls: number; discoveriesCalls: number; failedCalls: number;
  inputTokens: number; outputTokens: number; totalTokens: number; durationMs: number;
  fromWriteup?: { mapped: number; failed: number; discoveriesWritten?: number; discoveriesFailed?: number };
} | null {
  const path = join(bundleDir, CONTENT_DIR, CALLS_FILE);
  if (!existsSync(path)) return null;
  const totals = { calls: 0, mappingCalls: 0, discoveriesCalls: 0, failedCalls: 0, inputTokens: 0, outputTokens: 0, totalTokens: 0, durationMs: 0 };
  const fromWriteup = { mapped: 0, failed: 0 };
  const discoveries = { written: 0, failed: 0 };
  for (const line of readFileSync(path, "utf8").split("\n")) {
    if (!line.trim()) continue;
    let r: ContentCallRecord;
    try { r = JSON.parse(line) as ContentCallRecord; } catch { continue; }
    if (r.origin === "writeup") {
      if (r.kind === "discoveries") {
        if (r.ok) discoveries.written += 1; else discoveries.failed += 1;
      } else if (r.ok) fromWriteup.mapped += 1; else fromWriteup.failed += 1;
      continue;
    }
    totals.calls += 1;
    if (r.kind === "mapping") totals.mappingCalls += 1; else totals.discoveriesCalls += 1;
    if (!r.ok) totals.failedCalls += 1;
    totals.inputTokens += r.inputTokens ?? 0;
    totals.outputTokens += r.outputTokens ?? 0;
    totals.totalTokens += r.totalTokens ?? ((r.inputTokens ?? 0) + (r.outputTokens ?? 0));
    totals.durationMs += r.durationMs;
  }
  const discoveriesSeen = discoveries.written + discoveries.failed > 0;
  if (fromWriteup.mapped + fromWriteup.failed === 0 && !discoveriesSeen) return totals;
  return {
    ...totals,
    fromWriteup: discoveriesSeen
      ? { ...fromWriteup, discoveriesWritten: discoveries.written, discoveriesFailed: discoveries.failed }
      : fromWriteup,
  };
}

