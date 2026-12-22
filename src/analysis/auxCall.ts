// The shared plumbing for the iteration's two AUXILIARY agent calls — SELECTION (call 1) and
// EVALUATION (call 3) — around the same single spawn primitive the candidate-generation call uses
// (`spawnProvenancedCommand`). One place, so the three calls cannot drift on the things that must
// never differ between them:
//
//   * the SPLIT FILTER. `AUTOSIM_INTERNAL_AGENT_SHIM=1` marks agent context, and every `autosim` read a shimmed
//     process makes is filtered to train+val. Test and OOD are never agent-visible, and adding a
//     call that forgot this marker would leak them through the new call's tool surface rather than
//     through the prompt, where no prompt check would find it.
//   * the CREDENTIAL REFUSAL. A prompt containing an injected secret is never sent.
//
// These calls do NOT get a KB shim of their own by default: they are given everything they need in
// the prompt and their output is parsed control-plane-side, which is what keeps the framework the
// single KB writer. A call given `kbPath` (in `autosim run`: selection and write-up) gets the
// read-only allowlist shim of `shimGuard.ts`: the read verbs, no
// write verb, an audit line per call in the bundle's `tool_calls.log` with the call's label as its
// call kind, and `AUTOSIM_INTERNAL_KB` naming a per-call copy of the KB (`agentKbView.ts`), so nothing the
// agent does through the shim, or to the file `AUTOSIM_INTERNAL_KB` names, reaches the run's KB.
//
// ── WHY THE REPLY IS A FILE AND NOT STDOUT ──────────────────────────────────────────────────────
//
// These calls do not read the agent's reply off STDOUT, which cannot work with the wrappers the
// framework invokes. The adapter (`adapters/headless.sh`) has one stdout contract, written for the
// generation call:
//
//   * the harness's own output is redirected to the attempt log, never to stdout;
//   * the wrapper loops until `simulation.py`/`simulation.jl` exists, re-prompting on each empty
//     emission with a nudge that demands "ONLY a single fenced code block that defines the rollout
//     function";
//   * at the end it prints the SOLUTION FILE, fenced, and a token-usage line. Nothing else.
//
// So an auxiliary turn's stdout is a program it was never asked to write, a bare token line, or
// nothing: a selection call returns empty or the token line alone, and a summary call stores a
// fenced Julia `rollout` as a candidate's write-up.
//
// The fix reuses the delivery channel the generation call has always used: the WORKING DIRECTORY.
// The prompt asks for the answer in `reply.md`, this module reads that file, and stdout stays as the
// fallback for an agent that only spoke. That makes the calls correct against the wrappers as they
// are DEPLOYED today — the file lands on the first attempt and the wrapper's code-demanding retries
// have no reason to touch it. `AUTOSIM_INTERNAL_AGENT_REPLY_FILE` additionally lets a wrapper stop as soon as
// the reply exists instead of burning its whole budget; a wrapper that ignores it is merely wasteful,
// never wrong.

import { callTimeoutMs, wrapperStopReason } from "../agents/budget.js";
import { AgentFailureError, agentFailureOf } from "../agents/failure.js";
import { appendFileSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { bwrapAvailable } from "./agentSandbox.js";
import { attachTrainWorkspace, type TrainWorkspace } from "./trainWorkspace.js";
import { chmodSync, existsSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import {
  buildAgentEnv, buildSecretInventory, clearProviderFiles, containsSecret,
  harvestProviderRound, makeAgentKbView, redactSecrets, spawnProvenancedCommand,
  STDERR_TAIL_CHARS, summarizeProviderRounds, type SpawnResult,
} from "./agent.js";
import type { ProviderAttemptArtifact, ProviderRound, WrapperAttemptCounts } from "./method.js";
import { agentScratchDir } from "./agentSandbox.js";
import { MEDIA_ENV, stageAnalysisMedia, type AnalysisMediaInput } from "./analysisMedia.js";
import { collectImageFeedback, type ImageFeedback } from "./imageFeedback.js";
import { shimScript, TOOL_CALLS_LOG } from "./shimGuard.js";
import { parseAgentUsage, type TokenUsage } from "./tokens.js";
import { appendCallUsage, callUsage, type CallUsage } from "./callUsage.js";
import { ProviderUsageLimitError, usageLimitOf } from "./usageLimit.js";

/** The file an auxiliary call's prompt tells the agent to write its answer into, relative to the
 *  working directory. Named in the prompt AND exported to the wrapper as `AUTOSIM_INTERNAL_AGENT_REPLY_FILE`,
 *  so the two can never disagree about which artifact ends the turn. */
export const AUX_REPLY_FILE = "reply.md";

/** The repair prompt's filename. The codex/claude wrappers already PREFER this file over `PROMPT.md`
 *  when it exists (it is how the workbench preflight repair round re-asks), so the bounded repair
 *  round below needs no wrapper change to be delivered. */
const REPAIR_PROMPT_FILE = "PROMPT_REPAIR.md";

/** Head+tail cap, in JavaScript string characters, on each retained auxiliary record: the agent's
 *  working log (`codex.log`/`claude.log`) and the provider session rollout. These copies are the
 *  only record of the call's tool use: the workdir is deleted when the call returns, and the
 *  provider's own session store is hidden inside the agent sandbox, so nothing outside the bundle
 *  keeps the session. An integrity scan of a selection or summary call therefore needs every
 *  command in these files.
 *
 *  The cap is a guard against a runaway log, sized so that no ordinary call reaches it. Selection
 *  calls with 2500 s max-effort budgets reach about 2 MB of session rollout and about 1.6 MB of
 *  working log; summary calls stay under 1 MB. 64,000,000 characters is more than 30 times the
 *  largest of those rollouts. Caps of 1,000,000 characters for the rollout and 256,000 for the log
 *  drop the middle of most selection sessions. The trace records
 *  `agentLogBytes` and `rolloutLogBytes` per call, and a capped record carries the marker below. */
export const AUX_RECORD_CAP = 64_000_000;
const AUX_RECORD_HEAD = 64_000;
const AUX_RECORD_MARKER = "\n... [aux log cap: middle omitted] ...\n";

/** Keep the first `AUX_RECORD_HEAD` characters and the tail of a record longer than `cap`. */
export function capAuxRecord(text: string, cap = AUX_RECORD_CAP): string {
  if (text.length <= cap) return text;
  const tail = cap - AUX_RECORD_HEAD - AUX_RECORD_MARKER.length;
  return text.slice(0, AUX_RECORD_HEAD) + AUX_RECORD_MARKER + text.slice(-tail);
}

/** One framework round of an auxiliary call: the first send (round 1) or the bounded repair round
 *  (round 2). The type is shared with the generation call (`ProviderRound`); every round is
 *  harvested with every wrapper attempt in it, and its provider files are removed before the next
 *  round starts. */
export type AuxProviderRound = ProviderRound;

/** Wrapper attempt counts over every round of one auxiliary call (`WrapperAttemptCounts`). */
export type AuxWrapperAttempts = WrapperAttemptCounts;

/** Count the wrapper attempts of every round. */
const summarizeAuxRounds = summarizeProviderRounds;

/** The tokens of an auxiliary call: the sum of the session totals of every provider attempt of
 *  every round that left a session rollout (its `token_count` events are written while the turn
 *  runs, so a turn the wrapper stopped on the settle rule, a stall or a cap still has them), with the
 *  cached-input and reasoning-output parts; otherwise the usage line the wrapper printed on stdout
 *  (or in its reply), which a stopped turn never prints. */
export function auxCallTokens(
  rounds: readonly AuxProviderRound[], stdout: string, text: string,
): TokenUsage | null {
  let attempts = 0;
  const sum = { inputTokens: 0, outputTokens: 0, totalTokens: 0, cachedInputTokens: 0, reasoningOutputTokens: 0 };
  for (const round of rounds) {
    for (const a of round.attempts) {
      if (!a.tokens) continue;
      attempts += 1;
      sum.inputTokens += a.tokens.inputTokens;
      sum.outputTokens += a.tokens.outputTokens;
      sum.totalTokens += a.tokens.totalTokens;
      sum.cachedInputTokens += a.tokens.cachedInputTokens;
      sum.reasoningOutputTokens += a.tokens.reasoningOutputTokens;
    }
  }
  if (attempts > 0) return sum;
  return parseAgentUsage(stdout) ?? parseAgentUsage(text);
}

export { wrapperStopReason };

/** Default wall cap for an auxiliary call. Deliberately the SAME time-out the generation call gets
 *  (`callTimeoutMs`: the call's budget plus a margin): a shorter cap
 *  would make the auxiliary calls fail under load in a way that looks like the agent declining to
 *  answer, and their failure modes are already soft (a null result degrades the iteration rather
 *  than aborting it). */
function auxTimeoutMs(env: NodeJS.ProcessEnv, override?: number): number {
  if (override && override > 0) return override;
  return callTimeoutMs(env);
}

interface AuxCallOptions {
  /** Bare command on PATH — the SAME agent the generation call uses. */
  agent: string;
  /** Rendered prompt. Already built; this module only sends and reads. */
  prompt: string;
  /** Names this call for the workdir and the persisted prompt file. */
  label: "selection" | "summary" | "content";
  /** Extra environment (tests override PATH here). */
  env?: NodeJS.ProcessEnv;
  secretEnv?: NodeJS.ProcessEnv;
  /** Give this call the `autosim` READ shim against this KB. Off by default. */
  kbPath?: string;
  /** The run bundle directory, so the sandbox can restore it over the blanked results tree. Falls
   *  back to the KB's directory. */
  bundleDir?: string;
  cliEntry?: string;
  timeoutMs?: number;
  sandbox?: boolean;
  /** Stable attempt identity, shared with the iteration's other two calls. */
  attemptId?: string;
  agentName?: string;
  iteration?: number;
  /** Is this reply usable as it stands? Returning false triggers ONE bounded repair round with
   *  `repairPrompt`. Default: any non-blank reply is usable.
   *
   *  This is the observe/repair pattern, not a retry-until-success loop. Skip-and-continue remains
   *  the final fallback — it is the right LAST behaviour and was the wrong ONLY behaviour, because a
   *  reply that misses the required shape costs the same wall as one that has it. */
  usable?: (text: string) => boolean;
  /** The self-contained prompt for the repair round. Must restate the whole task: the wrapper starts
   *  a FRESH provider session, so nothing from the first attempt is in its context. Omit to disable
   *  the repair round entirely (one attempt, exactly as before). */
  repairPrompt?: string;
  /** Optional staged training workspace to mount read-only at `./train_data/`. */
  trainWorkspace?: TrainWorkspace | null;
  /** Rendered comparison videos to stage into `<workdir>/media/` and export via `AUTOSIM_INTERNAL_AGENT_MEDIA`. */
  analysisMedia?: AnalysisMediaInput;
  /** Strip specialized fluid-dynamics/spectral/dynamics metrics from the per-call filtered KB copy. */
  minimalMetrics?: boolean;
}

/** What one framework round of an auxiliary call left: written to `attempts/<id>/agent_call_<call>.json`
 *  when the call failed, so a call that ended without output keeps its exit status and the wrapper's
 *  own messages (the provider's session files exist only when a provider session started). */
export interface AuxCallRoundLog {
  round: number;
  exitCode: number | null;
  signal: string | null;
  timedOut: boolean;
  durationMs: number;
  failure: string | null;
  /** Provider attempt records the wrapper left (`codex.retry-NNN.*`); 0 when it started none. */
  providerAttempts: number;
  /** The tails of the wrapper's stdout and stderr, redacted, at most `STDERR_TAIL_CHARS` each. */
  stdoutTail: string;
  stderrTail: string;
}

/** The bundle file with one line per failed auxiliary call of any kind (setup and content calls
 *  included, which have no attempt directory of their own). */
const AUX_CALL_FAILURES_FILE = "agent_call_failures.jsonl";


/** The call budget the user set (`AUTOSIM_AGENT_BUDGET_SECONDS`), when it was set. */
function callLimits(env: NodeJS.ProcessEnv): Record<string, string> {
  const v = env.AUTOSIM_AGENT_BUDGET_SECONDS;
  return v !== undefined && v !== "" ? { AUTOSIM_AGENT_BUDGET_SECONDS: v } : {};
}

/** Where an auxiliary reply was read from. `file` is the contract; `stdout` is the fallback for an
 *  agent that answered without writing the file; `none` means neither produced anything. */
export type AuxReplySource = "file" | "stdout" | "none";

export interface AuxCallResult {
  /** The reply, redacted. */
  text: string;
  /** Which channel `text` came from. A run where every reply arrives on `stdout` is a run whose
   *  agent is ignoring the file contract; a run of `none` is the pre-fix failure. */
  replySource: AuxReplySource;
  /** The exact prompt bytes sent. Persisted per attempt by the bundle. */
  prompt: string;
  /** The repair prompt actually sent, when the repair round fired. Null otherwise. */
  repairPrompt: string | null;
  /** Provider attempts this call made: 1, or 2 when the repair round fired. */
  attempts: number;
  /** The agent's own working log (`codex.log`/`claude.log`), redacted, under `AUX_RECORD_CAP`.
   *  Null when the wrapper wrote none. THE audit surface: without it an auxiliary call that returns
   *  nothing is indistinguishable from one that was never made. */
  agentLog: string | null;
  /** The provider's session rollout the wrapper copied into the workdir, redacted, under
   *  `AUX_RECORD_CAP`. Like `agentLog`, the LAST session of the call; `providerRounds` holds all. */
  rolloutLog: string | null;
  /** Every provider session of the call, per framework round and wrapper attempt. */
  providerRounds: AuxProviderRound[];
  /** Exit status, time-out and the wrapper's stdout and stderr tails per framework round. */
  callRounds: AuxCallRoundLog[];
  /** The call budget the user set (`AUTOSIM_AGENT_BUDGET_SECONDS`), when it was set. */
  callLimits: Record<string, string>;
  /** Wrapper attempt counts over `providerRounds`. */
  wrapperAttempts: AuxWrapperAttempts;
  provenance: SpawnResult["provenance"];
  tokens: TokenUsage | null;
  /** Tokens (new and cached input, output), turns and tool calls of the call by kind and agent
   *  (`callUsage.ts`); also appended to the bundle's `call_usage.jsonl`. */
  usage: CallUsage;
  /** Non-null when the call did not produce usable output (timeout, non-zero exit, empty reply).
   *  An auxiliary call NEVER aborts the iteration — the caller degrades instead. */
  failure: string | null;
  durationMs: number;
  mediaFeedback?: ImageFeedback;
}

const CLI_ENTRY = fileURLToPath(new URL("../cli/index.js", import.meta.url));

/** Send one auxiliary prompt to the run's agent and return what came back, with provenance.
 *
 *  Never throws for an agent-side problem: a failed auxiliary call degrades the iteration (no
 *  parent choice, no summary) rather than losing the candidate that was already generated and
 *  evaluated. It DOES throw for a control-plane problem — a prompt carrying an injected credential
 *  — because sending it is not a degraded outcome, it is a leak. */
export async function runAuxCall(opts: AuxCallOptions): Promise<AuxCallResult> {
  const started = Date.now();
  const workdir = mkdtempSync(join(agentScratchDir(), `autosim-${opts.label}-`));
  let binDir: string | undefined;
  try {
    const prompt = opts.prompt;
    const sandboxEnabled = opts.sandbox ?? process.env.AUTOSIM_AGENT_SANDBOX !== "none";
    const readOnlyMounts = attachTrainWorkspace(workdir, opts.trainWorkspace, sandboxEnabled && bwrapAvailable());
    const env = buildAgentEnv({ ...opts.env, ...opts.secretEnv });
    const explicitSecretNames = buildSecretInventory(env, opts.secretEnv);
    if (opts.attemptId) env.AUTOSIM_INTERNAL_ATTEMPT_ID = opts.attemptId;
    const leaked = containsSecret(prompt, env, explicitSecretNames);
    if (leaked) {
      throw new Error(`refusing to send a ${opts.label} prompt containing injected credential '${leaked}'`);
    }
    writeFileSync(join(workdir, "PROMPT.md"), prompt);

    // The shim reads a per-call copy of the KB (held-out values removed when the KB holds any), and
    // the sandbox blanks the bundle's KB files in the namespace (`agentKbView.ts`, `AGENT_KB_FILES`).
    // These calls' shim is read-only, so nothing is copied back.
    const bundleDir = opts.bundleDir ?? (opts.kbPath ? dirname(opts.kbPath) : undefined);
    let kbCopyFailure: string | null = null;
    if (opts.kbPath) {
      binDir = mkdtempSync(join(agentScratchDir(), "autosim-bin-"));
      const copy = makeAgentKbView(opts.kbPath, binDir, opts.label, { minimalMetrics: opts.minimalMetrics });
      kbCopyFailure = copy.failure;
      const shim = join(binDir, "autosim");
      // READ-ONLY by construction. The framework is the single KB writer, and these calls' whole
      // contract is that their output is parsed control-plane-side; handing them a curation verb
      // would create a second writer with no record of what it changed. The allowlist, its help
      // text and the audit line are the modification call's (`shimScript`).
      writeFileSync(shim, shimScript({
        mode: "read_only", callKind: opts.label, cliEntry: opts.cliEntry ?? CLI_ENTRY,
        toolLog: join(bundleDir ?? dirname(opts.kbPath), TOOL_CALLS_LOG),
      }));
      chmodSync(shim, 0o755);
      // Without a copy (no KB yet, or the copy failed) `AUTOSIM_INTERNAL_KB` names a file that does not exist,
      // so the shim's reads fail and the run's KB is never handed over.
      env.AUTOSIM_INTERNAL_KB = copy.view?.path ?? join(binDir, "kb", "kb.sqlite");
      env.PATH = `${binDir}:${env.PATH ?? ""}`;
    }
    if (opts.agentName) env.AUTOSIM_INTERNAL_AGENT_NAME = opts.agentName;
    if (opts.iteration !== undefined) env.AUTOSIM_INTERNAL_ITER = String(opts.iteration);
    // What this turn is, and what artifact ends it. The wrapper knows how to drive its own provider;
    // only the framework knows what it wants back. A wrapper that reads neither behaves exactly as
    // it did before — it just spends its full budget looking for a rollout that is not coming.
    let stagedMediaNames: string[] = [];
    if (opts.analysisMedia?.files.length) {
      const staged = stageAnalysisMedia(workdir, opts.analysisMedia.files);
      stagedMediaNames = staged.names;
      env[MEDIA_ENV] = staged.listPath;
    }
    env.AUTOSIM_INTERNAL_AGENT_CALL = opts.label;
    env.AUTOSIM_INTERNAL_AGENT_REPLY_FILE = AUX_REPLY_FILE;
    const limits = callLimits(env);
    // ⚠️ UNCONDITIONAL, and the reason this module exists. Everything an `autosim` read returns in a
    // shimmed process is filtered to train+val; an auxiliary call without this marker would answer
    // with held-out splits. It is set even when no shim is installed, so a later change that adds
    // one cannot forget it.
    env.AUTOSIM_INTERNAL_AGENT_SHIM = "1";

    // ⚠️ REDACT BEFORE ANYTHING READS THIS. An auxiliary call's reply is not a transcript that gets
    // filed away — it becomes a stored dataset description, a development-log entry, or a
    // simulation's summary, i.e. text that is rendered into every later prompt and read by humans.
    // A wrapper that echoes its provider credential (they do) would otherwise write that credential
    // into the KB permanently. The generation call has always redacted its transcript at this seam;
    // these two calls need it more, because their output is DURABLE rather than archival. Every
    // durable byte below — the reply file, stdout, the retained working log — passes through here.
    const clean = (text: string | undefined): string =>
      redactSecrets(text, env, explicitSecretNames) ?? "";
    const replyPath = join(workdir, AUX_REPLY_FILE);
    const readReply = (): string => {
      try { return existsSync(replyPath) ? clean(readFileSync(replyPath, "utf8")) : ""; }
      catch { return ""; }
    };

    interface Attempt {
      spawned: SpawnResult; text: string; source: AuxReplySource; stdout: string;
    }
    const attempt = async (send: string): Promise<Attempt> => {
      // Never read a stale reply: the repair round reuses the workdir (that is what lets the wrapper
      // find PROMPT_REPAIR.md), so a first attempt's file would otherwise be returned as the
      // second's answer and the repair would look like it worked.
      rmSync(replyPath, { force: true });
      const spawned = await spawnProvenancedCommand({
        agent: opts.agent,
        cwd: workdir,
        prompt: send,
        env,
        explicitSecretNames,
        timeoutMs: auxTimeoutMs(env, opts.timeoutMs),
        sandbox: sandboxEnabled,
        bundleDir,
        readOnlyMounts,
      });
      const file = readReply();
      const stdout = clean(spawned.stdout);
      return file.trim().length > 0
        ? { spawned, text: file, source: "file", stdout }
        : { spawned, text: stdout, source: stdout.trim().length > 0 ? "stdout" : "none", stdout };
    };

    // Harvest a round's provider files before anything else can touch the workdir: the repair
    // round's wrapper restarts at `retry-001` and would overwrite them.
    const rounds: AuxProviderRound[] = [];
    const callRounds: AuxCallRoundLog[] = [];
    let mediaFeedback: ImageFeedback | undefined;
    const harvestRound = (a: Attempt): void => {
      if (stagedMediaNames.length > 0) {
        mediaFeedback = collectImageFeedback(workdir, stagedMediaNames, stagedMediaNames, clean, AUX_RECORD_CAP);
      }
      const attempts = harvestProviderRound(workdir, opts.attemptId, clean, capAuxRecord, env, explicitSecretNames);
      rounds.push({ round: rounds.length + 1, attempts });
      const p = a.spawned.provenance;
      callRounds.push({
        round: rounds.length, exitCode: p.exitCode, signal: p.signal, timedOut: p.timedOut,
        durationMs: p.durationMs, failure: p.failure, providerAttempts: attempts.length,
        stdoutTail: a.stdout.slice(-STDERR_TAIL_CHARS), stderrTail: clean(a.spawned.stderrTail ?? ""),
      });
      clearProviderFiles(workdir);
    };

    const usable = opts.usable ?? ((text: string) => text.trim().length > 0);
    // An agent failure (authentication refused, the agent CLI missing or crashing) ends the call and
    // the run: no repair round (`agents/failure.ts`).
    const stopOnAgentFailure = (a: Attempt): void => {
      const f = agentFailureOf({
        agent: opts.agent, stdout: a.stdout, exitCode: a.spawned.provenance.exitCode,
        failure: a.spawned.provenance.failure, stderrTail: clean(a.spawned.stderrTail ?? ""),
      });
      if (f) throw new AgentFailureError(opts.label, opts.agent, { ...f, message: clean(f.message) });
    };
    let best = await attempt(prompt);
    harvestRound(best);
    stopOnAgentFailure(best);
    // A usage-limit refusal ends the call and the run: no repair round (`usageLimit.ts`).
    const limit = usageLimitOf({ stdout: best.stdout, exitCode: best.spawned.provenance.exitCode, rounds });
    if (limit) {
      const tokens = auxCallTokens(rounds, best.stdout, best.text);
      const refused = { ...callUsage(opts.label, opts.agent, rounds, tokens, Date.now() - started, {
        startedAt: new Date(started).toISOString(), endedAt: new Date().toISOString(),
      }), limitRefusal: limit };
      appendCallUsage(bundleDir, refused, {
        ...(opts.iteration !== undefined ? { iteration: opts.iteration } : {}),
        ...(opts.attemptId ? { attemptId: opts.attemptId } : {}),
      });
      throw new ProviderUsageLimitError(opts.label, opts.agent, limit, refused);
    }
    let attempts = 1;
    let repairPrompt: string | null = null;
    // Skip the repair round when round 1 timed out or the wrapper stopped it for a stall or cap.
    const round1Stopped = best.spawned.provenance.timedOut || wrapperStopReason(rounds, env) !== null;
    if (opts.repairPrompt && !round1Stopped && (best.spawned.provenance.failure !== null || !usable(best.text))) {
      repairPrompt = opts.repairPrompt;
      const repairLeak = containsSecret(repairPrompt, env, explicitSecretNames);
      if (repairLeak) {
        throw new Error(
          `refusing to send a ${opts.label} repair prompt containing injected credential '${repairLeak}'`);
      }
      writeFileSync(join(workdir, REPAIR_PROMPT_FILE), repairPrompt);
      const repaired = await attempt(repairPrompt);
      harvestRound(repaired);
      stopOnAgentFailure(repaired);
      attempts = 2;
      // Keep the repair ONLY when it is an improvement. A repair round that comes back empty must
      // not destroy a first reply that was merely off-shape — the caller can still salvage a
      // partially-parseable answer, and losing it would make the repair strictly harmful.
      if (usable(repaired.text) || best.text.trim().length === 0) best = repaired;
    }

    // The last session of the call, for the `agent_log_<call>.log` and `agent_rollout_<call>.jsonl`
    // files: the latest attempt that left each record, searched from the last round back. Every
    // record was read under `AUX_RECORD_CAP` in place of the generation call's 4,000,000-character
    // `capRetainedText`, so neither cap drops the middle of an ordinary session.
    const latest = (pick: (a: ProviderAttemptArtifact) => string | undefined): string | null => {
      for (const r of [...rounds].reverse()) {
        for (const a of [...r.attempts].reverse()) {
          const v = pick(a);
          if (v !== undefined) return v;
        }
      }
      return null;
    };
    const auxLog = latest((a) => a.log);
    const rolloutLog = latest((a) => a.rolloutLog);
    // A call the wrapper stopped (stall or cap) and that returned no reply names that cause.
    const stopped = wrapperStopReason(rounds, env);
    const empty = best.text.trim().length === 0;
    const base = best.spawned.provenance.failure
      ?? (stopped && empty ? `${opts.label} call failed: ${stopped}` : null)
      ?? (empty ? `${opts.label} call produced no output` : null);
    // A failed call whose wrapper started no provider session names the limits the call passed. The cause reaches the trace's `failedCalls` and a `--stop-after-failed-calls` stop.
    const noAttempt = callRounds.every((r) => r.providerAttempts === 0);
    const failure = base === null ? null : !noAttempt ? base : `${base} (the agent wrapper left no provider attempt ` +
      `record; exit ${callRounds.map((r) => r.exitCode ?? r.signal).join(", ")}; ` +
      `limits passed: ${Object.entries(limits).map(([k, v]) => `${k}=${v}`).join(" ") || "none"}` + ")";
    if (failure && bundleDir) {
      try {
        appendFileSync(join(bundleDir, AUX_CALL_FAILURES_FILE), JSON.stringify({
          callKind: opts.label, agent: opts.agent,
          ...(opts.iteration !== undefined ? { iteration: opts.iteration } : {}),
          ...(opts.attemptId ? { attemptId: opts.attemptId } : {}),
          failure, limits, rounds: callRounds,
        }) + "\n");
      } catch { /* a missing or read-only bundle directory loses this line only */ }
    }
    const tokens = auxCallTokens(rounds, best.stdout, best.text);
    const usage = callUsage(opts.label, opts.agent, rounds, tokens, Date.now() - started, {
      startedAt: new Date(started).toISOString(), endedAt: new Date().toISOString(),
    });
    appendCallUsage(bundleDir, usage, {
      ...(opts.iteration !== undefined ? { iteration: opts.iteration } : {}),
      ...(opts.attemptId ? { attemptId: opts.attemptId } : {}),
    });
    return {
      text: best.text,
      replySource: best.source,
      prompt,
      repairPrompt,
      attempts,
      // Harvested from the LAST attempt's workdir, under `AUX_RECORD_CAP`. Best-effort by design:
      // a wrapper that writes no log leaves this null rather than failing the call.
      agentLog: auxLog,
      rolloutLog,
      providerRounds: rounds,
      callRounds,
      callLimits: limits,
      wrapperAttempts: summarizeAuxRounds(rounds),
      // A call whose KB copy failed ran without KB reads; the cause is on its record.
      provenance: kbCopyFailure ? { ...best.spawned.provenance, kbCopyFailure } : best.spawned.provenance,
      // The wrapper prints its token-usage line on STDOUT, not into the reply file, so usage has to
      // be parsed from stdout even when the reply came from the file. Falling back to the reply text
      // keeps a wrapper that only ever speaks working.
      tokens,
      usage,
      failure,
      durationMs: Date.now() - started,
      ...(mediaFeedback ? { mediaFeedback } : {}),
    };
  } finally {
    if (existsSync(workdir)) rmSync(workdir, { recursive: true, force: true });
    if (binDir && existsSync(binDir)) rmSync(binDir, { recursive: true, force: true });
  }
}
