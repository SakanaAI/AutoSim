// How an analysis-content prompt reaches an agent. The agent caller sends it through the same
// auxiliary-call plumbing as the selection and write-up calls (`runAuxCall`: the run's wrapper, the
// same sandbox and bundle masking, the train and validation split filter, credential redaction, and
// one bounded repair round). The stub caller answers from the structured inputs, so a stub run and
// tests exercise validation and file writing without a model.

import { ProviderUsageLimitError } from "../analysis/usageLimit.js";
import { AgentFailureError } from "../agents/failure.js";
import { runAuxCall, type AuxReplySource } from "../analysis/auxCall.js";
import type { TokenUsage } from "../analysis/tokens.js";
import { lineCount } from "./format.js";
import type { FitValue, RunFacts, VersionFacts } from "./facts.js";
import { PLAIN_SUMMARY_HEADING } from "./prompts.js";

export type ContentKind = "mapping" | "discoveries";

export interface ContentRequest {
  kind: ContentKind;
  prompt: string;
  /** Is a reply usable? A false answer triggers the one repair round with `repairPrompt(text)`. */
  usable: (text: string) => boolean;
  repairPrompt: (text: string) => string;
  /** Structured inputs, read by the stub caller only. */
  context: { facts: RunFacts; version?: VersionFacts; bestIds?: string[] };
  iteration?: number;
}

export interface ContentReply {
  text: string;
  replySource: AuxReplySource;
  prompt: string;
  repairPrompt: string | null;
  attempts: number;
  tokens: TokenUsage | null;
  durationMs: number;
  failure: string | null;
}

export interface ContentCaller {
  /** The producer named in `provenance.json`. */
  readonly generatedBy: string;
  /** The agent command or model named in `provenance.json`. */
  readonly model: string;
  call(request: ContentRequest): Promise<ContentReply>;
}

export interface AgentContentCallerOptions {
  agent: string;
  secretEnv?: NodeJS.ProcessEnv;
  bundleDir?: string;
  env?: NodeJS.ProcessEnv;
  sandbox?: boolean;
  timeoutMs?: number;
}

export class AgentContentCaller implements ContentCaller {
  readonly generatedBy = "agent";
  readonly model: string;
  constructor(private readonly opts: AgentContentCallerOptions) { this.model = opts.agent; }

  async call(request: ContentRequest): Promise<ContentReply> {
    const started = Date.now();
    // The repair prompt names the problems of the first reply, which `runAuxCall` does not pass
    // back; the first reply is kept here to build it.
    let firstReply = "";
    const usable = (text: string): boolean => {
      if (!firstReply) firstReply = text;
      return request.usable(text);
    };
    try {
      const result = await runAuxCall({
        agent: this.opts.agent,
        prompt: request.prompt,
        label: "content",
        usable,
        // Built lazily: the repair prompt depends on the first reply's problems.
        get repairPrompt() { return request.repairPrompt(firstReply); },
        agentName: this.opts.agent,
        ...(request.iteration !== undefined ? { iteration: request.iteration } : {}),
        env: this.opts.env, secretEnv: this.opts.secretEnv, bundleDir: this.opts.bundleDir,
        sandbox: this.opts.sandbox, timeoutMs: this.opts.timeoutMs,
      });
      return {
        text: result.text, replySource: result.replySource, prompt: result.prompt,
        repairPrompt: result.repairPrompt, attempts: result.attempts, tokens: result.tokens,
        durationMs: result.durationMs, failure: result.failure,
      };
    } catch (error) {
      if (error instanceof ProviderUsageLimitError || error instanceof AgentFailureError) throw error;
      return {
        text: "", replySource: "none", prompt: request.prompt, repairPrompt: null, attempts: 0,
        tokens: null, durationMs: Date.now() - started, failure: `content call failed: ${(error as Error).message}`,
      };
    }
  }
}

/** Deterministic answers built from the structured inputs: one entry for the `rollout` function,
 *  the recorded fit values as fitted parameters, and a fixed discoveries text naming the best
 *  version. For `--analysis stub` runs and tests. */
export class StubContentCaller implements ContentCaller {
  readonly generatedBy = "stub";
  readonly model = "none";

  async call(request: ContentRequest): Promise<ContentReply> {
    const text = request.kind === "mapping" ? stubMapping(request.context.version!) : stubDiscoveries(request);
    return {
      text, replySource: "file", prompt: request.prompt, repairPrompt: null, attempts: 1,
      tokens: null, durationMs: 0, failure: null,
    };
  }
}

function stubMapping(v: VersionFacts): string {
  return stubMappingText(v.label, v.source, v.fit.parameters);
}

/** The stub's mapping of one version: one entry for the `rollout` function and the recorded fit
 *  values as fitted parameters. Shared with the stub write-up so a stub run stores the same
 *  mapping whichever call writes it. */
export function stubMappingText(label: string, source: string, fitParameters: Record<string, FitValue>): string {
  const lines = source.split(/\r\n|\r|\n/).slice(0, lineCount(source));
  const start = Math.max(1, lines.findIndex((l) => /\b(function|def)\s+rollout\b/.test(l)) + 1);
  const n = Math.max(start, lines.length);
  const parameters = Object.entries(fitParameters).map(([name, p]) => ({
    name, value: p.value, unit: p.unit ?? "1", fitted: true, description: p.description ?? "fitted coefficient",
  }));
  return JSON.stringify({
    overview: `The program ${label} advances the state with one update per step.`,
    entries: [{
      term: "state update", category: "numerical scheme", equation: "u_{n+1} = R(u_n)",
      description: "Each step computes the next state from the current one.", lines: [[start, n]],
    }],
    parameters,
  });
}

function stubDiscoveries(request: ContentRequest): string {
  const { facts, bestIds = [] } = request.context;
  return `${stubDiscoveriesBody(facts, bestIds)}\n\n${PLAIN_SUMMARY_HEADING}\n\n${STUB_PLAIN_SUMMARY}\n`;
}

/** The stub plain summary: the separate stub call and the stub write-up write the same words. */
export const STUB_PLAIN_SUMMARY = "This summary was written by the stub producer of the software tests, in place of the plain " +
  "description of the search that a coding agent writes. It states no scientific result about the problem or its programs.";

/** List lines of the stub run summary: one per version, the last line covering the remaining ones. */
const STUB_LINES = 10;

/** The stub run summary (the discoveries text): one sentence on the best version, then one list
 *  line per version. The separate stub call and the stub write-up write the same words. */
export function stubDiscoveriesBody(facts: RunFacts, bestIds: readonly string[]): string {
  const best = facts.versions.find((v) => v.id === bestIds[0]);
  const opening = best
    ? `The best version so far is ${best.label}; this text was written by the stub producer of the software tests and states no scientific result.`
    : "The run has no admitted version yet; this text was written by the stub producer of the software tests and states no scientific result.";
  const line = (v: { label: string; parentLabel: string | null }): string =>
    `- ${v.label}${v.parentLabel ? ` (from ${v.parentLabel})` : ""}: **stub program** recorded by the test run.`;
  const versions = facts.versions;
  const lines = versions.length > STUB_LINES
    ? [...versions.slice(0, STUB_LINES - 1).map(line), `- ${versions[STUB_LINES - 1]!.label} to ${versions.at(-1)!.label}: **stub programs** recorded by the test run.`]
    : versions.map(line);
  return [opening, "", ...(lines.length ? lines : ["- **No version** has been admitted yet."])].join("\n");
}
