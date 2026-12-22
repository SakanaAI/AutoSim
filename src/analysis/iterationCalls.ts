// The two AUXILIARY iteration steps as injectable dependencies, mirroring `AnalysisMethod`.
//
// `LoopDeps` is `{kb, evalClient, method}` precisely so the loop is testable with fakes and no
// subprocess. The selection and evaluation calls are LLM calls too, so they get the same treatment:
// an interface here, an agent implementation, and a stub. A loop that reached for `spawn` directly
// in two more places would stop being unit-testable at exactly the point it got more complex.
//
// Both are BEST-EFFORT by contract: an implementation returns nulls rather than throwing, and the
// loop degrades (framework-picked parent, no summary) instead of losing an evaluated candidate.

import {
  runAuxCall, type AuxCallResult, type AuxProviderRound, type AuxReplySource, type AuxWrapperAttempts,
} from "./auxCall.js";
import {
  buildSelectionPrompt, buildSelectionRepairPrompt, countSelectionSections, parseSelection,
  type SelectionPromptContext,
} from "./selectionPrompt.js";
import {
  buildSummaryPrompt, buildSummaryPromptDetailed, buildSummaryRepairPrompt, cleanSummary,
  replyIsProgramNotProse, SUMMARY_MAX_CHARS, SUMMARY_MEDIA_MAX_CHARS, type SummaryPromptContext,
} from "./summaryPrompt.js";
import type { ImageFeedback } from "./imageFeedback.js";
import type { TokenUsage } from "./tokens.js";
import type { CallUsage } from "./callUsage.js";
import { ProviderUsageLimitError } from "./usageLimit.js";
import { AgentFailureError } from "../agents/failure.js";
import {
  WRITEUP_DISCOVERIES_HEADING, WRITEUP_MAPPING_HEADING, splitContentSections,
} from "../analysisContent/writeup.js";
import { PLAIN_SUMMARY_HEADING } from "../analysisContent/prompts.js";
import { STUB_PLAIN_SUMMARY, stubDiscoveriesBody, stubMappingText } from "../analysisContent/caller.js";
import type { TrainWorkspace } from "./trainWorkspace.js";

/** What every auxiliary call reports back about itself, for the trace and the bundle. */
export interface AuxCallRecord {
  /** The prompt bytes actually sent. Persisted per attempt. */
  prompt: string;
  /** The REPLY bytes, verbatim and redacted, as they came back.
   *
   *  ⚠️ This is the whole audit surface for a call whose output is otherwise reduced to booleans. Without it,
   *  a selection call can be characterised only as "empty" or "no sections", because the reply is
   *  persisted nowhere else: the aux workdir is an `mkdtemp` that is deleted on exit,
   *  and the trace keeps metadata alone. Null when nothing came back at all, which is itself the
   *  finding. */
  reply: string | null;
  /** Which channel the reply arrived on. `stdout` on a call that ignored the file contract. */
  replySource: AuxReplySource;
  /** The agent's own working log, redacted and capped. Null when the wrapper wrote none. */
  agentLog: string | null;
  /** The provider's session rollout (`codex.rollout.jsonl`), redacted and capped. Absent when the
   *  wrapper wrote none. Kept because the sandbox hides the shared session store from the agent, so
   *  the copy the wrapper makes into the workdir is the only one that survives the call. */
  rolloutLog?: string | null;
  /** Every provider session of the call, per framework round and wrapper attempt, redacted. The
   *  bundle writes each to `attempts/<uuid>/provider_<call>/round-<R>.retry-<NNN>.{log,rollout.jsonl}`
   *  and keeps the metadata in the trace. Absent on records written before rounds were harvested. */
  providerRounds?: AuxProviderRound[];
  /** Wrapper attempt counts over `providerRounds` (rounds, attempts, served, stalled, rejected). */
  wrapperAttempts?: AuxWrapperAttempts;
  /** Exit status and the wrapper's stdout and stderr tails per framework round. The bundle writes them
   *  to `attempts/<uuid>/agent_call_<call>.json` when the call failed and keeps them out of the trace. */
  callRounds?: import("./auxCall.js").AuxCallRoundLog[];
  /** The call budget the user set (`AUTOSIM_AGENT_BUDGET_SECONDS`), kept with `callRounds`. */
  callLimits?: Record<string, string>;
  /** Provider attempts: 1, or 2 when the bounded repair round fired. */
  attempts: number;
  /** The repair prompt actually sent, when the repair round fired. */
  repairPrompt: string | null;
  provenance: Record<string, unknown>;
  tokens: TokenUsage | null;
  /** Tokens (new and cached input, output), turns, tool calls, agent and model of the call
   *  (`callUsage.ts`). Absent on a call that never happened and on older records. */
  usage?: CallUsage;
  durationMs: number;
  /** Set when the call did not produce usable output. Never fatal. */
  failure: string | null;
  mediaFeedback?: ImageFeedback;
}

// ── call 1: SELECTION ────────────────────────────────────────────────────────────────────────────

export interface SelectionInput extends SelectionPromptContext {
  /** Bare command on PATH — the same agent the generation call uses. */
  agent: string;
  /** Stable attempt identity, shared across the iteration's three calls. */
  attemptId: string;
}

export interface SelectionOutput {
  /** The chosen parent, as the agent wrote it.
   *  Null = no choice made. */
  parentId: string | null;
  /** The rewritten description, null when the call did not write one. */
  description: string | null;
  /** This iteration's journal entry (why this parent, what to test next), null when
   *  the call did not write one. */
  selection: string | null;
  call: AuxCallRecord;
}

export interface SelectionMethod {
  readonly name: string;
  select(input: SelectionInput): Promise<SelectionOutput>;
}

// ── call 3: EVALUATION ───────────────────────────────────────────────────────────────────────────

export interface SummaryInput extends SummaryPromptContext {
  agent: string;
  attemptId: string;
}

export interface SummaryOutput {
  /** The write-up, capped. Null when the call produced nothing usable. */
  summary: string | null;
  /** Admitted attempt with analysis content on: the body of the reply's `### MATH-TO-CODE MAPPING`
   *  section (unchecked), null when the reply had none. Absent when not requested or the call failed. */
  mapping?: string | null;
  /** When the call was given the discoveries task: the body of the reply's `### DISCOVERIES OF THE
   *  RUN` section (unchecked), null when the reply had none. Absent when not requested. */
  discoveries?: string | null;
  /** With the discoveries task: the body of the reply's `### PLAIN SUMMARY OF THE SEARCH` section
   *  (unchecked), null when the reply had none. Absent when not requested. */
  plainSummary?: string | null;
  call: AuxCallRecord;
}

export interface SummaryMethod {
  readonly name: string;
  summarize(input: SummaryInput): Promise<SummaryOutput>;
}

// ── shared plumbing ──────────────────────────────────────────────────────────────────────────────

interface AuxAgentOptions {
  env?: NodeJS.ProcessEnv;
  secretEnv?: NodeJS.ProcessEnv;
  /** Give the auxiliary calls the READ-ONLY `autosim` shim against this KB. */
  kbPath?: string;
  /** The run bundle directory (restored over the blanked results tree in the sandbox). */
  bundleDir?: string;
  cliEntry?: string;
  timeoutMs?: number;
  sandbox?: boolean;
  /** Answers these calls in place of the run's agent (`input.agent`); used by tests. */
  agent?: string;
  /** Optional loader for the read-only training-data workspace mounted at `./train_data/`. */
  loadTrainWorkspace?: (datasetId: string) => Promise<TrainWorkspace | null>;
  /** Strip specialized fluid-dynamics/spectral/dynamics metrics from the per-call filtered KB copy. */
  minimalMetrics?: boolean;
}

const record = (r: AuxCallResult): AuxCallRecord => ({
  prompt: r.prompt,
  reply: r.text.length > 0 ? r.text : null,
  replySource: r.replySource,
  agentLog: r.agentLog,
  ...(r.rolloutLog ? { rolloutLog: r.rolloutLog } : {}),
  providerRounds: r.providerRounds,
  callRounds: r.callRounds,
  callLimits: r.callLimits,
  wrapperAttempts: r.wrapperAttempts,
  attempts: r.attempts,
  repairPrompt: r.repairPrompt,
  provenance: r.provenance as unknown as Record<string, unknown>,
  tokens: r.tokens,
  usage: r.usage,
  durationMs: r.durationMs,
  failure: r.failure,
  ...(r.mediaFeedback ? { mediaFeedback: r.mediaFeedback } : {}),
});

/** An auxiliary record for a call that never happened (the implementation threw, or was skipped). */
const emptyRecord = (prompt: string, failure: string): AuxCallRecord => ({
  prompt, reply: null, replySource: "none", agentLog: null, attempts: 0, repairPrompt: null,
  provenance: {}, tokens: null, durationMs: 0, failure,
});

// ── agent implementations ────────────────────────────────────────────────────────────────────────

export class AgentSelection implements SelectionMethod {
  readonly name = "agent-selection";
  constructor(private readonly opts: AuxAgentOptions = {}) {}

  async select(input: SelectionInput): Promise<SelectionOutput> {
    const trainWorkspace = this.opts.loadTrainWorkspace
      ? await this.opts.loadTrainWorkspace(input.datasetId)
      : null;
    const prompt = buildSelectionPrompt(input, { trainDataAvailable: Boolean(trainWorkspace) });
    let result: AuxCallResult;
    try {
      result = await runAuxCall({
        agent: this.opts.agent ?? input.agent, prompt, label: "selection",
        attemptId: input.attemptId, agentName: this.opts.agent ?? input.agent, iteration: input.iteration,
        env: this.opts.env, secretEnv: this.opts.secretEnv, kbPath: this.opts.kbPath,
        bundleDir: this.opts.bundleDir,
        cliEntry: this.opts.cliEntry, timeoutMs: this.opts.timeoutMs, sandbox: this.opts.sandbox,
        trainWorkspace,
        minimalMetrics: this.opts.minimalMetrics,
        // A reply with none of the three headings is a spent turn with nothing in it — ask once
        // more. A reply with ONE of them is partial and is kept: the parser is per-field, so a good
        // log and a missing parent is a better outcome than re-rolling the whole turn for it.
        usable: (text) => countSelectionSections(text) > 0,
        repairPrompt: buildSelectionRepairPrompt(prompt, "no DESCRIPTION / SELECTION / PARENT section"),
      });
    } catch (error) {
      if (error instanceof ProviderUsageLimitError || error instanceof AgentFailureError) throw error;
      // A control-plane refusal (a credential in the prompt) must not take the iteration with it —
      // the generation call is next and is the one that matters.
      return {
        parentId: null, description: null, selection: null,
        call: emptyRecord(prompt, `selection call failed: ${(error as Error).message}`),
      };
    }
    if (result.failure) {
      return { parentId: null, description: null, selection: null, call: record(result) };
    }
    const selectableIds = input.tree.filter((n) => !n.isCheat).map((n) => n.id);
    const parsed = parseSelection(result.text, selectableIds);
    return { ...parsed, call: record(result) };
  }
}

export class AgentSummary implements SummaryMethod {
  readonly name = "agent-summary";
  constructor(private readonly opts: AuxAgentOptions = {}) {}

  async summarize(input: SummaryInput): Promise<SummaryOutput> {
    const trainWorkspace = this.opts.loadTrainWorkspace
      ? await this.opts.loadTrainWorkspace(input.datasetId)
      : null;
    const built = buildSummaryPromptDetailed(input, { trainDataAvailable: Boolean(trainWorkspace) });
    const prompt = built.text;
    // Strip the analysis-content sections before checking the write-up so a missing or malformed
    // mapping/discoveries section never discards the write-up summary.
    const withMapping = input.admitted && input.mapping !== undefined;
    const withDiscoveries = input.discoveries !== undefined;
    const withContent = withMapping || withDiscoveries;
    const writeupOf = (text: string): string => (withContent ? splitContentSections(text).rest : text);
    const hasMedia = Boolean(input.analysisMedia?.files.length);
    const admitCap = hasMedia ? SUMMARY_MEDIA_MAX_CHARS : SUMMARY_MAX_CHARS;
    const rejectCap = hasMedia ? 600 : 400;
    let result: AuxCallResult;
    try {
      result = await runAuxCall({
        agent: this.opts.agent ?? input.agent, prompt, label: "summary",
        attemptId: input.attemptId, agentName: this.opts.agent ?? input.agent,
        env: this.opts.env, secretEnv: this.opts.secretEnv, kbPath: this.opts.kbPath,
        bundleDir: this.opts.bundleDir,
        cliEntry: this.opts.cliEntry, timeoutMs: this.opts.timeoutMs, sandbox: this.opts.sandbox,
        trainWorkspace,
        analysisMedia: input.analysisMedia,
        minimalMetrics: this.opts.minimalMetrics ?? input.metricsFeedback === "minimal",
        // A reply that is ONE code block is the candidate's own source coming back, not a write-up
        // of it — `cleanSummary` would strip the fence and store the program as its own write-up.
        usable: (reply) => {
          const rest = writeupOf(reply);
          return !replyIsProgramNotProse(rest, input.entryFunction) && cleanSummary(rest).length > 0;
        },
        repairPrompt: buildSummaryRepairPrompt(prompt, "the reply was a program, not a write-up"),
      });
    } catch (error) {
      if (error instanceof ProviderUsageLimitError || error instanceof AgentFailureError) throw error;
      return { summary: null, call: emptyRecord(prompt, `summary call failed: ${(error as Error).message}`) };
    }
    if (result.failure) return { summary: null, call: record(result) };
    const split = withContent
      ? splitContentSections(result.text) : { rest: result.text, mapping: null, discoveries: null, plainSummary: null };
    const body = split.rest;
    // Refuse a reply that is nothing but a fenced program even after the repair round. Storing it
    // would put a copy of the candidate's source in `simulations.notes` and every later prompt that
    // renders it — a populated field that is worse than an empty one, because it reads as a summary.
    if (replyIsProgramNotProse(body, input.entryFunction)) {
      return {
        summary: null,
        call: { ...record(result), failure: "summary call returned a program, not a write-up" },
      };
    }
    // The reject entry is held to a tighter cap than the admitted summary: it lands in a log that
    // every later prompt renders, so it competes for the same budget thirty times over.
    const cap = input.admitted ? admitCap : rejectCap;
    const summary = cleanSummary(body, cap);
    return {
      summary: summary.length > 0 ? summary : null,
      ...(withMapping ? { mapping: split.mapping } : {}),
      ...(withDiscoveries ? { discoveries: split.discoveries, plainSummary: split.plainSummary } : {}),
      call: record(result),
    };
  }
}

// ── stubs (no subprocess, for unit tests and `--analysis=stub` runs) ─────────────────────────────

/** Picks the FIRST selectable node and writes fixed text. Deterministic on purpose: a stub that
 *  picked "the best" would make the loop's tests pass for the selector's reasons instead of the
 *  loop's. */
const stubRecord = (prompt: string, reply: string): AuxCallRecord => ({
  prompt, reply, replySource: "file", agentLog: null, attempts: 1, repairPrompt: null,
  provenance: {}, tokens: null, durationMs: 0, failure: null,
});

export class StubSelection implements SelectionMethod {
  readonly name = "stub-selection";
  async select(input: SelectionInput): Promise<SelectionOutput> {
    const selectable = input.tree.filter((n) => !n.isCheat);
    const description = `stub description for ${input.datasetId}`;
    const selection = `stub selection for ${input.datasetId} (iteration ${input.iteration})`;
    const parentId = selectable[0]?.id ?? null;
    const reply = `### DESCRIPTION\n${description}\n\n### SELECTION\n${selection}\n\n` +
      `### PARENT\n${parentId ?? "none"}\n`;
    return {
      parentId,
      description,
      selection,
      // The stub's reply is the SHAPE a real reply has, so a stub run exercises the persistence path
      // (and the readers of `reply_selection.md`) rather than only the loop's booleans.
      call: stubRecord(buildSelectionPrompt(input), reply),
    };
  }
}

export class StubSummary implements SummaryMethod {
  readonly name = "stub-summary";
  async summarize(input: SummaryInput): Promise<SummaryOutput> {
    const summary = input.admitted
      ? `stub summary for ${input.simulationId ?? "candidate"}`
      : `tried: stub rejection entry (tier ${input.tier})`;
    const mapping = input.admitted && input.mapping
      ? stubMappingText(input.mapping.versionLabel, input.runCode, input.mapping.fit.parameters)
      : undefined;
    const discoveries = input.discoveries
      ? stubDiscoveriesBody(input.discoveries.facts, input.discoveries.bestIds)
      : undefined;
    const plainSummary = discoveries !== undefined ? STUB_PLAIN_SUMMARY : undefined;
    const reply = [
      summary,
      ...(mapping ? ["", WRITEUP_MAPPING_HEADING, "```json", mapping, "```"] : []),
      ...(discoveries ? ["", WRITEUP_DISCOVERIES_HEADING, "", discoveries] : []),
      ...(plainSummary ? ["", PLAIN_SUMMARY_HEADING, "", plainSummary] : []),
    ].join("\n");
    return {
      summary,
      ...(mapping !== undefined ? { mapping } : {}),
      ...(discoveries !== undefined ? { discoveries, plainSummary } : {}),
      call: stubRecord(buildSummaryPrompt(input), reply),
    };
  }
}
