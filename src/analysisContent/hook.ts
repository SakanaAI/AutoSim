// The two entries of analysis-content generation: the run loop's hooks (on by default unless
// `--no-analysis-content` is passed) and the caller choice shared with `autosim analyze`.
// During a run, the write-up call (call 3 of each iteration) writes the mapping and, when due, the
// discoveries section; the post-iteration hook validates and stores those sections with zero extra
// agent calls.

import { basename, dirname, resolve } from "node:path";

import type { KB } from "../kb/store.js";
import type { RunSpec } from "../protocol/runspec.js";
import { AgentContentCaller, StubContentCaller, type ContentCaller } from "./caller.js";
import {
  DISCOVERIES_EVERY_ADMITTED, discoveriesLimits, generateAnalysisContent, readContentState, type ContentReport,
} from "./generate.js";
import { WriteupMappings } from "./writeup.js";

export type ContentAnalysisKind = "agent" | "stub";

/** The caller of a run: the run's own agent under `--analysis agent`, the stub under `stub`. */
export function contentCallerFor(
  kind: ContentAnalysisKind, spec: Pick<RunSpec, "agent">, bundleDir: string,
  o: { secretEnv?: NodeJS.ProcessEnv; agent?: string; env?: NodeJS.ProcessEnv } = {},
): ContentCaller | null {
  if (kind === "stub") return new StubContentCaller();
  const agent = o.agent ?? spec.agent;
  if (!agent) return null;
  return new AgentContentCaller({
    agent, secretEnv: o.secretEnv, bundleDir, ...(o.env ? { env: o.env } : {}),
  });
}

export function describeReport(r: ContentReport): string {
  const parts = [
    r.mapped.length ? `mapped ${r.mapped.length}${r.fromWriteup?.length ? ` (${r.fromWriteup.length} from the write-up)` : ""}` : "",
    r.failed.length ? `failed ${r.failed.map((f) => f.versionId).join(", ")}` : "",
    `discoveries ${r.discoveries}`,
    ...(r.plainSummary !== "skipped" ? [`plain summary ${r.plainSummary}`] : []),
    `${r.calls} call${r.calls === 1 ? "" : "s"}, ${Math.round(r.durationMs / 1000)} s`,
  ].filter(Boolean);
  return parts.join("; ");
}

/** The hooks of a run with analysis-content generation enabled (the default). */
export interface AnalysisContentHooks {
  /** Awaited after each iteration: validates and stores the write-up call's mapping and discoveries
   *  sections under `analysis-content/`. `log.iteration` counts from 0 over the run (as the trace);
   *  `at.iteration` from 1 within the dataset, as the progress lines print it. */
  afterIteration: (log: { iteration: number; datasetId?: string }, at?: { iteration: number; of: number }) => Promise<void>;
  /** The store that supplies mapping/discoveries tasks to the write-up call and collects its sections. */
  writeupMapping: WriteupMappings;
}

/** The hooks of a run with analysis-content enabled; undefined when disabled or when no caller exists.
 *  They never throw: a failure is written to stderr and the run continues. */
export function analysisContentHooks(o: {
  kb: KB; kbPath: string; spec: RunSpec; analysis: ContentAnalysisKind; secretEnv?: NodeJS.ProcessEnv;
  write?: (line: string) => void;
}): AnalysisContentHooks | undefined {
  if (o.spec.analysisContent === false) return undefined;
  const bundleDir = dirname(resolve(o.kbPath));
  const caller = contentCallerFor(o.analysis, o.spec, bundleDir, { secretEnv: o.secretEnv });
  if (!caller) return undefined;
  const write = o.write ?? ((line: string) => { try { process.stderr.write(line); } catch { /* full disk */ } });
  // Write discoveries on the first admitted version, every new best, every 3rd admitted version,
  // and the last iteration of each dataset so non-improving iterations stay token-efficient.
  const discoveriesWhen = "best-change" as const;
  const writeupMapping = new WriteupMappings(o.kb, bundleDir, o.spec.datasets.length <= 1, {
    runKey: basename(bundleDir), discoveriesWhen, readState: () => readContentState(bundleDir),
    limits: discoveriesLimits, everyAdmitted: DISCOVERIES_EVERY_ADMITTED,
  });
  const pass = async (label: string, extra: { iteration?: number; final?: boolean }): Promise<void> => {
    try {
      const report = await generateAnalysisContent({
        kb: o.kb, bundleDir, runKey: basename(bundleDir), caller, ...extra,
        fromWriteup: writeupMapping.take(),
        calls: false,
        discoveriesFromWriteup: writeupMapping.takeDiscoveries(),
        discoveriesWhen,
        log: (line) => write(`${line}\n`),
      });
      write(`[content] ${label}: ${describeReport(report)}\n`);
    } catch (error) {
      write(`[content] ${label}: generation failed: ${(error as Error).message}\n`);
    }
  };
  return {
    afterIteration: async (log, at) => {
      const label = at ? `[${at.iteration}/${at.of}]${log.datasetId ? ` ${log.datasetId}` : ""}` : `iteration ${log.iteration + 1}`;
      await pass(label, { iteration: log.iteration });
    },
    writeupMapping,
  };
}
