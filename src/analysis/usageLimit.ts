// A provider's usage-limit refusal stops the run (every call kind, every agent).
//
// Retrying a call the provider refused for a usage limit cannot succeed inside the call, and a run that
// goes on after one spends its remaining iterations collecting refusals. Contract with the adapters
// (`adapters/headless.sh`, docs/coding-agents.md): on a refusal the adapter does not retry, prints the line
// `AUTOSIM_INTERNAL_AGENT_USAGE_LIMIT <ISO 8601 UTC time> <message>` as its last stdout line and exits with status
// 75 (EX_TEMPFAIL). The framework also reads the refusal from the harvested provider logs
// (`limitRefusalOf`), for a wrapper that predates the contract. A call that ends refused throws
// `ProviderUsageLimitError`; the loop undoes the writes of the unfinished iteration and the run stops with
// status `providerUsageLimit` and exit code 75, resumable from its knowledge base.

import { limitRefusalOf, type CallUsage } from "./callUsage.js";
import type { ProviderAttemptArtifact } from "./method.js";

export const USAGE_LIMIT_EXIT_CODE = 75;
const USAGE_LIMIT_MARKER = "AUTOSIM_INTERNAL_AGENT_USAGE_LIMIT";
export const PROVIDER_USAGE_LIMIT_STATUS = "providerUsageLimit" as const;

interface UsageLimitRefusal {
  text: string;
  at: string | null;
}

/** Where and why a usage limit stopped a run (`DiscoveryResult.stopped`, `metrics.json` `stopped`). */
export interface UsageLimitStop extends UsageLimitRefusal {
  callKind: string;
  agent: string;
  datasetId?: string;
  /** The dataset iteration that runs again on continuation. */
  datasetIteration?: number;
  usage?: CallUsage;
}

export class ProviderUsageLimitError extends Error {
  constructor(
    readonly callKind: string,
    readonly agent: string,
    readonly refusal: UsageLimitRefusal,
    /** The refused call's usage record, for `call_usage.jsonl` when the caller writes it. */
    readonly usage?: CallUsage,
  ) {
    super(`provider usage limit at the ${callKind} call of ${agent}${refusal.at ? ` (${refusal.at})` : ""}: ${refusal.text}`);
    this.name = "ProviderUsageLimitError";
  }
}

/** The wrapper's marker line (`AUTOSIM_INTERNAL_AGENT_USAGE_LIMIT <time> <message>`), the last one in `stdout`. */
export function usageLimitMarker(stdout: string | null | undefined): UsageLimitRefusal | null {
  const lines = (stdout ?? "").split("\n").filter((l) => l.startsWith(USAGE_LIMIT_MARKER));
  const line = lines[lines.length - 1];
  if (!line) return null;
  const rest = line.slice(USAGE_LIMIT_MARKER.length).trim();
  const m = /^(\d{4}-\d{2}-\d{2}T\S+)\s+([\s\S]*)$/.exec(rest);
  return m ? { at: m[1]!, text: m[2]!.trim() || "usage limit" } : { at: null, text: rest || "usage limit" };
}

/** Whether a call ended refused for a usage limit: the wrapper's marker, a refusal in the harvested
 *  provider logs, or the wrapper's exit status 75. */
export function usageLimitOf(o: {
  stdout?: string | null; exitCode?: number | null;
  rounds?: readonly { attempts: readonly ProviderAttemptArtifact[] }[];
}): UsageLimitRefusal | null {
  const marker = usageLimitMarker(o.stdout);
  if (marker) return marker;
  const harvested = limitRefusalOf((o.rounds ?? []).flatMap((r) => r.attempts));
  if (harvested) return harvested;
  if (o.exitCode === USAGE_LIMIT_EXIT_CODE) return { text: `the agent wrapper exited ${USAGE_LIMIT_EXIT_CODE} (usage limit)`, at: null };
  return null;
}

/** Undo actions for the knowledge-base writes of an iteration that a usage limit stops before it is
 *  recorded, run in reverse order. */
export class IterationUndo {
  private readonly actions: Array<() => void> = [];
  push(action: () => void): void { this.actions.push(action); }
  run(): number {
    let n = 0;
    for (const a of this.actions.splice(0).reverse()) {
      try { a(); n += 1; } catch { /* an undo that fails leaves that one record */ }
    }
    return n;
  }
}

/** The log line that says how to continue a run stopped by a usage limit. */
export function continuationLine(kbPath: string, stepped: boolean, tag = "limit"): string {
  return stepped
    ? `[${tag}] continue with: autosim iter --kb ${kbPath} (the run goes on from its stored cursor)\n`
    : `[${tag}] continue with the same options plus --previous-kb ${kbPath} ` +
      "and a new --kb (the archive carries over)\n";
}
