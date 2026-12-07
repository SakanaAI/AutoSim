// `autosim analyze --kb <path>`: write the analysis content (math-to-code mappings, parameter and
// term tracking, discoveries text and plain summary) for every admitted version of a knowledge base
// that lacks it.
// Serves runs made with `--no-analysis-content`, finished runs, and versions whose write-up
// mapping failed validation (`--retry-failed`).

import { existsSync, readFileSync, statSync } from "node:fs";
import { basename, delimiter, dirname, join, resolve } from "node:path";

import { resolveRunAgents } from "../../agents/resolve.js";
import { applicationAgentConfig } from "../../config/agent.js";
import { APP_DIR_ENV, applicationDirs } from "../../config/application.js";
import { KB } from "../../kb/store.js";
import type { RunSpec } from "../../protocol/runspec.js";
import { DYNAMICS_GATE_DEFAULT_TAU } from "../../selection/dynamicsGate.js";
import { generateAnalysisContent } from "../../analysisContent/generate.js";
import { contentCallerFor, describeReport } from "../../analysisContent/hook.js";
import { AGENT_FAILURE_EXIT_CODE, AgentFailureError } from "../../agents/failure.js";
import { ProviderUsageLimitError, USAGE_LIMIT_EXIT_CODE } from "../../analysis/usageLimit.js";
import { formatRunError, runError, withContinuation, type RunError } from "../../loop/runError.js";
import { namedSecretEnv, STEP_META } from "./run.js";

/** Exit code when a mapping, the discoveries text or the plain summary could not be written. */
export const ANALYZE_INCOMPLETE_EXIT_CODE = 4;

export interface AnalyzeOptions {
  kb: string;
  /** Agent spec; default: the run's agent (KB step state or `run.json`), else resolved via `resolveRunAgents`. */
  agent?: string;
  analysis?: "agent" | "stub";
  /** Comma-separated version ids to map (default: all without a valid mapping). */
  versions?: string;
  retryFailed?: boolean;
  discoveries?: boolean;
  quiet?: boolean;
}

type SpecPart = Partial<Pick<RunSpec, "agent" | "applications" | "datasets" | "dynamicsGate">>;

/** Resolve `<dir>` or `<dir>/kb.sqlite` to the KB file path. */
function resolveKbPath(input: string): string {
  const abs = resolve(input);
  if (existsSync(abs) && statSync(abs).isDirectory()) return join(abs, "kb.sqlite");
  return abs;
}

/** The run spec of a bundle: the step state of `autosim init` when present, else `run.json`. */
function readSpec(kbPath: string): SpecPart | null {
  const runJson = join(dirname(resolve(kbPath)), "run.json");
  let spec: SpecPart | null = null;
  if (existsSync(runJson)) {
    try { spec = (JSON.parse(readFileSync(runJson, "utf8")) as { spec?: SpecPart }).spec ?? null; } catch { spec = null; }
  }
  const probe = KB.openReadOnly(kbPath);
  try {
    const stored = probe.getMeta(STEP_META.spec);
    if (stored) spec = JSON.parse(stored) as SpecPart;
    return spec;
  } finally {
    probe.close();
  }
}

function appEnvForSpec(spec: SpecPart | null): NodeJS.ProcessEnv {
  if (applicationDirs().length > 0 || !spec?.applications?.length) return process.env;
  const present = spec.applications.filter((dir) => existsSync(join(dir, "__init__.py")));
  if (present.length === 0) return process.env;
  return { ...process.env, [APP_DIR_ENV]: present.join(delimiter) };
}

/** The `autosim analyze` command line that repeats `o` on `kbPath`. */
function analyzeCommandLine(o: AnalyzeOptions, kbPath: string): string {
  return [
    "autosim analyze --kb", kbPath,
    ...(o.agent ? ["--agent", o.agent] : []),
    ...(o.versions ? ["--versions", o.versions] : []),
    ...(o.retryFailed ? ["--retry-failed"] : []),
    ...(o.discoveries === false ? ["--no-discoveries"] : []),
  ].join(" ");
}

/**
 * The stop of `autosim analyze` on an agent failure (authentication, the agent CLI) or a usage limit:
 * the `[error]` report of a run error and the exit code of the run commands (26, 75). Every later
 * content call would fail the same way, so the command ends at the first one. Mapping files written
 * before the stop stay on disk and pass the check of the next pass, which writes the rest. Null for
 * any other error.
 */
export function analyzeStop(error: unknown, command: string): { text: string; exitCode: number } | null {
  let stop: RunError;
  if (error instanceof AgentFailureError) {
    stop = runError({
      kind: error.failure.kind, message: error.failure.message, fix: error.failure.fix,
      where: { step: "content", agent: error.agent }, resumable: true, exitCode: AGENT_FAILURE_EXIT_CODE,
    });
  } else if (error instanceof ProviderUsageLimitError) {
    stop = runError({
      kind: "usageLimit", message: error.refusal.text,
      fix: `wait until the provider's limit resets${error.refusal.at ? ` (refused at ${error.refusal.at})` : ""}, then continue the run`,
      where: { step: "content", agent: error.agent }, resumable: true, exitCode: USAGE_LIMIT_EXIT_CODE,
    });
  } else {
    return null;
  }
  stop = withContinuation(stop, `run again: ${command}`);
  // The report of a run error ends with the run's exit sentence; analyze states its own.
  const lines = formatRunError(stop).trimEnd().split("\n");
  lines.pop();
  lines.push(`[error] autosim analyze stopped with exit code ${stop.exitCode}; the mappings written before the stop ` +
    "are kept, and the command of the fix writes the rest");
  return { text: lines.join("\n") + "\n", exitCode: stop.exitCode };
}

export async function analyzeCommand(o: AnalyzeOptions): Promise<void> {
  const kbPath = resolveKbPath(o.kb);
  if (!existsSync(kbPath)) throw new Error(`no knowledge base at ${kbPath}`);
  const spec = readSpec(kbPath);
  const analysis = o.analysis ?? "agent";
  const agent = analysis === "stub"
    ? "stub"
    : o.agent
      ? resolveRunAgents({ agent: o.agent, needAgent: true }).main.spec
      : spec?.agent || resolveRunAgents({ needAgent: true }).main.spec;
  const bundleDir = dirname(kbPath);
  const caller = contentCallerFor(analysis, { agent }, bundleDir, {
    secretEnv: namedSecretEnv(applicationAgentConfig(appEnvForSpec(spec))?.secretEnv),
  });
  if (!caller) throw new Error("analyze: no caller for this analysis kind");
  const kb = KB.openReadOnly(kbPath);
  try {
    // The best version is the run's own selector's choice.
    kb.setSelectionGate(spec?.dynamicsGate === false ? null : { tau: DYNAMICS_GATE_DEFAULT_TAU });
    let report: Awaited<ReturnType<typeof generateAnalysisContent>>;
    try {
      report = await generateAnalysisContent({
        kb, bundleDir, runKey: basename(bundleDir), caller,
        ...(o.versions ? { versions: o.versions.split(",").map((s) => s.trim()).filter(Boolean) } : {}),
        retryFailed: o.retryFailed === true,
        discoveries: o.discoveries !== false,
        log: o.quiet ? undefined : (line) => process.stderr.write(`${line}\n`),
      });
    } catch (error) {
      const stop = analyzeStop(error, analyzeCommandLine(o, kbPath));
      if (!stop) throw error;
      process.stderr.write(stop.text);
      process.exitCode = stop.exitCode;
      return;
    }
    if (!o.quiet) process.stderr.write(`[content] ${describeReport(report)}\n`);
    process.stdout.write(JSON.stringify({ kb: kbPath, contentDir: join(bundleDir, "analysis-content"), ...report }, null, 2) + "\n");
    if (report.failed.length > 0 || report.discoveries === "failed" || report.plainSummary === "failed") {
      process.exitCode = ANALYZE_INCOMPLETE_EXIT_CODE;
    }
  } finally {
    kb.close();
  }
}
