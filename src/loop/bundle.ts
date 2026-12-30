// Auditable, replayable run bundle. Writes a standard set of artifacts
// next to the run's kb.sqlite so any run can be inspected/replayed from disk:
//
//   run.json        immutable run contract: spec, git SHA/status, seed checksum,
//                   dataset ids + access-code hashes, env summary, start time
//   trace.jsonl     one rich event per iteration (incl. rejected) — see TraceEvent
//   attempts/<uuid>/  every attempt (even rejected): candidate.{py,jl} (the extension follows the
//                   candidate's language), the prompts and replies of its calls, logs, manifest
//   metrics.json    end-of-run summary (per-dataset best, counts, duration)
//   summary.md      the result per dataset (reported version, its program and write-up, why the
//                   dataset ended), then the run's counts
//
// Required audit writes are durable and fail loudly. Optional rollout retention stays best-effort.

import { goalNoteLines, goalNotesOf, goalReport, goalSummaryLines } from "../goal/report.js";
import { mkdirSync, readFileSync, readdirSync, rmSync, existsSync, openSync, writeSync, fsyncSync, closeSync, renameSync, statSync } from "node:fs";
import { join, dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { createHash, randomUUID } from "node:crypto";
import { execFileSync } from "node:child_process";
import { readToolUsage, topN } from "./toolUsage.js";
import { datasetHeads, headMarkdown, type DatasetHead } from "./runSummary.js";
import { readHeldOutTest, type HeldOutTestReport, type HeldOutTestStatus } from "./heldOutTest.js";

import type { KB, SkippedVersion } from "../kb/store.js";
import type { RunSpec } from "../protocol/runspec.js";
import type { TraceEvent, DiscoveryResult } from "./types.js";
import type { SkillBundle } from "../analysis/skill.js";
import { TRANSPORT_DTYPE } from "../protocol/decode.js";
import { describeSolved, type SolvedVerdict } from "./solved.js";
import { applicationProvenance } from "../config/application.js";
import { analysisContentUsage } from "../analysisContent/usage.js";
import { CALL_USAGE_FILE, aggregateUsage, appendCallUsage, callUsage, readCallUsage } from "../analysis/callUsage.js";
import type { RunAgents } from "../agents/resolve.js";
import type { DefaultMetric } from "../config/defaultMetric.js";

import { explorationMetrics } from "../analysis/exploration/record.js";
import { predictProtocol, protocolKind } from "../protocol/problemProtocol.js";
import { PREDICT_SWITCHED_OFF } from "./predictProtocol.js";
import { explorationMeasuresAtRunEnd, explorationMeasuresMarkdown } from "../explore/runEnd.js";
import { runGitFields } from "./codeProvenance.js";
import { versionLabel } from "../util/versionIds.js";

export const sha256 = (s: string | Uint8Array): string => createHash("sha256").update(s).digest("hex");
function pngDimensions(bytes: Buffer): { width: number; height: number } | null {
  if (
    bytes.length < 24 || !bytes.subarray(0, 8).equals(Buffer.from("89504e470d0a1a0a", "hex")) ||
    bytes.readUInt32BE(8) !== 13 || bytes.subarray(12, 16).toString("ascii") !== "IHDR"
  ) return null;
  const width = bytes.readUInt32BE(16);
  const height = bytes.readUInt32BE(20);
  return width > 0 && height > 0 ? { width, height } : null;
}
const ATTEMPT_UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i;

export class BundleWriteError extends Error {
  constructor(readonly operation: string, readonly path: string, cause: unknown) {
    super(`bundle ${operation} failed at ${path}: ${cause instanceof Error ? cause.message : String(cause)}`, { cause });
    this.name = "BundleWriteError";
  }
}

export class BundleReuseError extends Error {
  constructor(readonly path: string) {
    super(`bundle destination contains prior run evidence: ${path}`);
    this.name = "BundleReuseError";
  }
}

function fsyncDir(path: string): void {
  let fd: number | undefined;
  try {
    fd = openSync(path, "r");
    fsyncSync(fd);
    closeSync(fd); fd = undefined;
  } catch (cause) {
    if (fd !== undefined) try { closeSync(fd); } catch { /* retain original error */ }
    throw new BundleWriteError("fsync directory", path, cause);
  }
}

function writeAll(fd: number, data: string | Buffer): void {
  const bytes = typeof data === "string" ? Buffer.from(data)
    : Buffer.isBuffer(data) ? data
    : (() => { throw new TypeError("bundle write data must be a string or Buffer"); })();
  let offset = 0;
  while (offset < bytes.length) {
    const written = writeSync(fd, bytes, offset, bytes.length - offset);
    if (written <= 0) throw new Error("write made no progress");
    offset += written;
  }
}

function durableWrite(path: string, data: string | Buffer): void {
  const tmp = `${path}.tmp-${process.pid}-${Date.now()}`;
  let fd: number | undefined;
  try {
    fd = openSync(tmp, "wx", 0o600);
    writeAll(fd, data);
    fsyncSync(fd);
    closeSync(fd); fd = undefined;
    renameSync(tmp, path);
    fsyncDir(dirname(path));
  } catch (cause) {
    if (fd !== undefined) try { closeSync(fd); } catch { /* retain original error */ }
    try { rmSync(tmp, { force: true }); } catch { /* retain original error */ }
    throw new BundleWriteError("write", path, cause);
  }
}

function nonEmptyDirectory(path: string): boolean {
  try { return readdirSync(path).length > 0; } catch { return false; }
}

/** Refuse an existing directory passed as --kb or a target containing evidence from an earlier run. */
export function assertFreshBundleDestination(kbPath: string): void {
  if (existsSync(kbPath) && statSync(kbPath).isDirectory()) {
    throw new Error(`--kb must name a KB file path (for example ${join(kbPath, "kb.sqlite")}), not an existing directory '${kbPath}'`);
  }
  const dir = dirname(kbPath);
  const staleFile = ["run.json", "trace.jsonl", "tool_calls.log", "metrics.json", "summary.md"]
    .map((name) => join(dir, name)).find(existsSync);
  const staleDir = ["attempts", "rollouts"]
    .map((name) => join(dir, name)).find(nonEmptyDirectory);
  if (staleFile || staleDir) throw new BundleReuseError(staleFile ?? staleDir!);
}

export interface RunBundleOptions {
  /** Test-only crash injection at durability boundaries. */
  faultInjection?: (point: "after_attempt_commit" | "before_trace_replace") => void;
  /** Reopen the bundle of a run executed in steps (`autosim iter`): the bundle must already hold the
   *  `run.json` written by `autosim init`; trace.jsonl and tool_calls.log are appended, never
   *  truncated, and attempts already committed stay. */
  resume?: boolean;
}

function commitDirectory(parent: string, name: string, populate: (temp: string) => void): string {
  const finalPath = join(parent, name);
  if (existsSync(finalPath)) throw new BundleWriteError("commit attempt", finalPath, new Error("already exists"));
  const temp = join(parent, `.${name}.tmp-${process.pid}-${randomUUID()}`);
  try {
    mkdirSync(temp, { mode: 0o700 });
    populate(temp);
    fsyncDir(temp);
    renameSync(temp, finalPath);
    fsyncDir(parent);
    return finalPath;
  } catch (cause) {
    try { rmSync(temp, { recursive: true, force: true }); } catch { /* retain original error */ }
    throw cause instanceof BundleWriteError ? cause : new BundleWriteError("commit attempt", finalPath, cause);
  }
}

/** GPU model for the immutable run contract; null off-GPU (e.g. local). */
function gpuName(): string | null {
  try {
    const out = execFileSync("nvidia-smi", ["--query-gpu=name", "--format=csv,noheader"],
      { encoding: "utf8", stdio: ["ignore", "pipe", "ignore"] }).trim();
    return out.split("\n")[0]?.trim() || null;
  } catch {
    return null;
  }
}

/** Hash of the npm lockfile, pinning the TS-plane dependency set. */
function packageLockHash(): string | null {
  try {
    const root = resolve(dirname(fileURLToPath(import.meta.url)), "..", "..");
    return sha256(readFileSync(join(root, "package-lock.json"), "utf8"));
  } catch {
    return null;
  }
}

/** An auxiliary call's trace form: everything except the bulk bytes — the prompt, the reply and the
 *  working log — each of which is written to its own file under the attempt. Mirrors what
 *  `appendTrace` does with call 2's prompt and transcript.
 *
 *  The byte counts stay in the trace on purpose: they are what makes "the call returned nothing"
 *  greppable across runs without opening every attempt directory. */
function stripAuxPrompt(
  call: NonNullable<TraceEvent["auxCalls"]>["selection"],
): Record<string, unknown> | undefined {
  if (!call) return undefined;
  const {
    prompt: _prompt, reply: _reply, agentLog: _log, repairPrompt: _repair, rolloutLog: _rollout,
    providerRounds, callRounds: _callRounds, callLimits: _callLimits, ...rest
  } = call;
  return {
    ...rest,
    // Round and attempt metadata stay in the trace; the session bytes go to `provider_<call>/`.
    ...(providerRounds ? {
      providerRounds: providerRounds.map((r) => ({
        round: r.round,
        attempts: r.attempts.map(({ log, rolloutLog, ...meta }) => ({
          ...meta,
          logBytes: log === undefined ? 0 : Buffer.byteLength(log),
          rolloutLogBytes: rolloutLog === undefined ? 0 : Buffer.byteLength(rolloutLog),
        })),
      })),
    } : {}),
    promptBytes: Buffer.byteLength(call.prompt),
    replyBytes: call.reply === null ? 0 : Buffer.byteLength(call.reply),
    repairPromptBytes: call.repairPrompt === null ? 0 : Buffer.byteLength(call.repairPrompt),
    agentLogBytes: call.agentLog === null ? 0 : Buffer.byteLength(call.agentLog),
    ...(call.rolloutLog ? { rolloutLogBytes: Buffer.byteLength(call.rolloutLog) } : {}),
  };
}

export class RunBundle {
  readonly dir: string;
  private readonly tracePath: string;
  private readonly toolLogPath: string;
  private readonly attemptDir: string;
  private readonly startMs = Date.now();
  private focusId: string | undefined; // the run's LAST dataset, for the authoritative headline number
  private iterationBudget = 0; // the spec's per-dataset iteration budget
  private analysisMedia: "none" | "video" = "none";
  private analysisMediaFps = 4;
  private analysisMediaCases = 2;
  private metricsFeedback: "full" | "minimal" = "full";
  // Every solved-stop firing, in order, with the criterion that ACTUALLY decided it. Published in
  // metrics.json: a dataset that stopped early must say on what bar and under which rule, and a
  // `pooled-fallback` entry is the visible admission that the record carried no per-channel readouts.
  private solvedStops: Array<{ datasetId: string } & SolvedVerdict> = [];
  // Timing decomposition: per-iteration agent-gen + SELECTION-eval wall,
  // summed from each trace event's timingMs. These are the two clocks the walltime profile tracks;
  // the untracked remainder (confirm-seeds / rescore / terminal passes + overhead) is derived in
  // finalize() as durationMs minus measured agent and selection-eval time.
  private timing = { agentMs: 0, evalMs: 0, confirmMs: 0, timedIters: 0 };

  constructor(private readonly kbPath: string, private readonly options: RunBundleOptions = {}) {
    this.dir = dirname(kbPath);
    this.tracePath = join(this.dir, "trace.jsonl");
    this.toolLogPath = join(this.dir, "tool_calls.log"); // appended by the agent shim
    this.attemptDir = join(this.dir, "attempts");
    if (options.resume) {
      const runPath = join(this.dir, "run.json");
      if (!existsSync(runPath)) {
        throw new BundleWriteError("resume", runPath, new Error("run.json is required; prepare the run with `autosim init`"));
      }
    } else {
      assertFreshBundleDestination(kbPath);
    }
    try {
      mkdirSync(this.attemptDir, { recursive: true, mode: 0o700 });
      if (!options.resume) {
        durableWrite(this.tracePath, ""); // truncate any stale trace
        durableWrite(this.toolLogPath, ""); // truncate any stale tool-call log
      } else {
        if (!existsSync(this.tracePath)) durableWrite(this.tracePath, "");
        if (!existsSync(this.toolLogPath)) durableWrite(this.toolLogPath, "");
      }
    } catch (cause) {
      const error = cause instanceof BundleWriteError ? cause : new BundleWriteError("initialize", this.dir, cause);
      process.stderr.write(`[bundle] FATAL: ${error.message}\n`);
      throw error;
    }
  }

  /** Rebuild the compatible JSONL view from authoritative, atomically committed attempt events. */
  static reconcileTrace(kbPath: string, beforeReplace?: () => void): number {
    const dir = dirname(kbPath);
    const attempts = join(dir, "attempts");
    const records: Array<Record<string, unknown>> = [];
    const entries = existsSync(attempts) ? readdirSync(attempts, { withFileTypes: true })
      .sort((a, b) => a.name.localeCompare(b.name)) : [];
    for (const entry of entries) {
      const attemptId = entry.name;
      const eventPath = join(attempts, attemptId, "event.json");
      if (!existsSync(eventPath)) continue;
      try {
        const record = JSON.parse(readFileSync(eventPath, "utf8")) as Record<string, unknown>;
        if (record.attemptId !== attemptId) throw new Error("event attemptId does not match directory");
        records.push(record);
      } catch (cause) {
        throw new BundleWriteError("reconcile trace event", eventPath, cause);
      }
    }
    records.sort((a, b) =>
      Number(a.iteration ?? 0) - Number(b.iteration ?? 0) ||
      String(a.attemptId).localeCompare(String(b.attemptId)));
    beforeReplace?.();
    durableWrite(join(dir, "trace.jsonl"), records.map((r) => JSON.stringify(r)).join("\n") + (records.length ? "\n" : ""));
    return records.length;
  }

  /** The `rollouts/` dir (gitignored bundle content, like kb.sqlite), created on demand.
   *  Admitted candidates' scored rollouts are staged here for replay-rendering. */
  rolloutDir(): string {
    const d = join(this.dir, "rollouts");
    try {
      mkdirSync(d, { recursive: true });
    } catch (cause) {
      const error = new BundleWriteError("mkdir", d, cause);
      process.stderr.write(`[bundle] FATAL: ${error.message}\n`);
      throw error;
    }
    return d;
  }

  /** Record a solved-stop firing. Called from the loop's `onSolved` hook, once per dataset that
   *  stopped early. Also writes the one auditable line to stderr, so the effective threshold and the
   *  per-channel numbers behind a terminal stop are in the job log — the place a reader looks first
   *  and the one artifact every run keeps. */
  recordSolved(datasetId: string, verdict: SolvedVerdict, at?: { iteration: number; of: number }): void {
    this.solvedStops.push({ datasetId, ...verdict });
    try {
      if (at) {
        process.stderr.write(`[solved] ${datasetId}: stopped early: solved at iteration ${at.iteration} of ${at.of} ` +
          `(every scored channel at or below val RMSE ${verdict.threshold})\n`);
      }
      process.stderr.write(`${describeSolved(datasetId, verdict)}\n`);
    } catch { /* a full disk must not fail the run for a log line */ }
  }

  /** Write the immutable run contract at run start (after seeding). */
  writeRunJson(
    spec: RunSpec, kb: KB,
    opts: {
      seedPath?: string; seedSha?: string; skill?: SkillBundle;
      /** Probed Julia environment identity (julia runs only). `packageLockHash` pins the Python
       *  side; without this a bundle cannot say which side of a Julia environment change it ran
       *  on — and the package inventory the agent was shown depends entirely on that. */
      julia?: { project?: string | null; version?: string | null; projectSha256?: string | null; manifestSha256?: string | null };
      /** The scientific goal of each dataset (`src/goal/run.ts` `goalRunRecords`). */
      goals?: Record<string, unknown>[];
      /** Datasets that have a goal and run without it, and user metrics kept despite their check. */
      goalNotes?: { datasetId: string; note: string }[];
      /** Where the metric functions ran (`src/goal/metricSandbox.ts`). */
      metricSandbox?: { requested: string; isolation: string };
      /** Where each library probe answer came from (`src/analysis/libraries.ts`). */
      probes?: { command: string; cache: string; probedAt: string; probeSeconds: number; key?: string; file?: string }[];
      /** How the run's agents were chosen (`src/agents/resolve.ts`). */
      agentResolution?: RunAgents;
      /** The metric a viewer shows by default for each dataset (`src/config/defaultMetric.ts`). */
      defaultMetrics?: Record<string, DefaultMetric>;
      /** The continuation event of a run started with `--previous-kb` (`ContinuationEvent` in
       *  `src/cli/commands/continuation.ts`). */
      continuation?: Record<string, unknown>;
    },
  ): void {
    this.adoptSpec(spec);
    try {
      // Canonical dataset list = the spec's declared datasets, in order, enriched with
      // access-code hashes for any already seeded into the KB.
      const datasets = spec.datasets.map(({ id }) => {
        const d = kb.getDataset(id);
        return {
          id,
          seeded: Boolean(d),
          hasDescription: Boolean(d?.description),
          accessCodeHash: d ? sha256(d.accessCode) : null,
          staticFieldNames: d?.staticFieldNames ?? [],
          // The evaluation protocol of the dataset (`rollout` when its record declares none), and
          // the predict declaration (entry function, input and output names) when it has one.
          protocol: protocolKind(d?.protocol),
          ...(predictProtocol(d?.protocol)
            ? { predict: predictProtocol(d?.protocol), switchedOff: PREDICT_SWITCHED_OFF.map((s) => ({ ...s })) }
            : {}),
        };
      });
      // The skill tree is RUN-CONSTANT, so the bytes are written once here rather than per attempt.
      // Each attempt's trace carries only the content hash, and a hash that ever differs from this
      // one is a real mid-run divergence.
      if (opts.skill) {
        for (const file of opts.skill.files) {
          const path = join(this.dir, "skill", file.name);
          mkdirSync(dirname(path), { recursive: true });
          durableWrite(path, file.content);
        }
      }
      const applications = applicationProvenance();
      const runJson = {
        runId: spec.id,
        startedAt: new Date(this.startMs).toISOString(),
        spec,
        // The run's agent: the spec, the source of the choice (option, run spec, configuration,
        // detected), harness, model and its source, effort, the adapter or command with its sha256,
        // and the headless CLI and the harness binary with their versions. The provider model of
        // each call is in `call_usage.jsonl` and `metrics.json` `tokensByAgent`.
        ...(opts.agentResolution ? { agentResolution: opts.agentResolution } : {}),
        skill: opts.skill
          ? {
              contentSha256: opts.skill.contentSha256,
              bytes: opts.skill.bytes,
              files: opts.skill.files.map((f) => ({ name: f.name, bytes: Buffer.byteLength(f.content) })),
            }
          : null,
        // The commit of the code that runs (the package root of this module) and, when the bundle
        // directory lies in a repository, that repository's state as `bundleGit`.
        ...runGitFields(this.dir),
        seed: opts.seedPath ? { path: opts.seedPath, sha256: opts.seedSha ?? null } : null,
        // Application directories of this run (docs/applications.md): directory, repository, remote,
        // commit, uncommitted changes and content digest. Absent when none is loaded, so the
        // contract of every other run is unchanged.
        ...(applications.length ? { applications } : {}),
        // The goal of each dataset and the content digest of its problem directory. Absent without
        // a goal, so the contract of every other run is unchanged.
        ...(opts.goals?.length ? { goals: opts.goals } : {}),
        ...(opts.goalNotes?.length ? { goalNotes: opts.goalNotes } : {}),
        ...(opts.metricSandbox ? { metricSandbox: opts.metricSandbox } : {}),
        datasets,
        // Metadata for viewers; no prompt reads it.
        ...(opts.defaultMetrics ? { defaultMetrics: opts.defaultMetrics } : {}),
        ...(opts.continuation ? { continuation: opts.continuation } : {}),
        /** ERA WITNESS (float32 decode era). Two fields because they can legitimately DISAGREE, and
         *  that disagreement is exactly what a diagnostician needs to see: `seedDtype` is what the
         *  KB's baked accessCode decodes at, `transportDtype` is what this build's eval npz ships
         *  at. A new build run against a KB seeded at an old pin is a MIXED run and says so here.
         *  `seedDtype: null` (or an absent `dataDecode` block, in a pre-era bundle) means float64
         *  decode. A gate miss between recordings whose eras differ is CLASSIFIABLE from these
         *  fields rather than inferred — cross-era digit-exact reproduction is expected to fail. */
        dataDecode: { seedDtype: kb.getMeta("decodeDtype"), transportDtype: TRANSPORT_DTYPE },
        /** THE EARLY-STOP CONTRACT, RESOLVED. `spec` above already carries the same two values, but a
         *  number reachable only by knowing it came from a schema default is not a configured state:
         *  the stop is terminal (the dataset is abandoned and reported `Done`), so the bar it fires on
         *  and the RULE it applies are named here, at the top level, in the run's own contract.
         *  `criterion` is what the code will do; `metrics.json` records what it actually did, which is
         *  the honest pair — a record with no per-channel readouts falls back to the pooled value and
         *  says so there. */
        solvedCriterion: {
          solvedRmse: spec.solvedRmse,
          criterion: "per-channel",
          note: "every scored channel must be at or below solvedRmse; the pooled val RMSE alone "
            + "cannot fire the stop. A record carrying no per-channel readouts falls back to the "
            + "pooled value and metrics.json records `pooled-fallback` for that dataset.",
        },
        comparisonCodeHash: kb.getMeta("comparisonCode") ? sha256(kb.getMeta("comparisonCode")!) : null,
        env: {
          node: process.version,
          platform: process.platform,
          arch: process.arch,
          gpu: gpuName(),
          packageLockHash: packageLockHash(),
          juliaProject: opts.julia?.project ?? null,
          juliaVersion: opts.julia?.version ?? null,
          juliaProjectHash: opts.julia?.projectSha256 ?? null,
          juliaManifestHash: opts.julia?.manifestSha256 ?? null,
          ...(opts.probes?.length ? { libraryProbes: opts.probes } : {}),
          evalPython: process.env.AUTOSIM_EVAL_PYTHON ?? null,
          agentBudgetSeconds: process.env.AUTOSIM_AGENT_BUDGET_SECONDS ?? null,
        },
      };
      durableWrite(join(this.dir, "run.json"), JSON.stringify(runJson, null, 2) + "\n");
    } catch (cause) {
      const error = cause instanceof BundleWriteError ? cause : new BundleWriteError("write run contract", join(this.dir, "run.json"), cause);
      process.stderr.write(`[bundle] FATAL: ${error.message}\n`);
      throw error;
    }
  }

  /** Append one iteration's trace line + persist its candidate source. */
  /** Take the run-constant facts `finalize` reports on from the spec. `writeRunJson` calls this; a
   *  resumed bundle (`autosim iter`), whose run.json already exists, calls it directly. */
  adoptSpec(spec: RunSpec): void {
    // The HEADLINE dataset is the LAST one in the run's ordered list — the problem the run
    // finishes on.
    this.focusId = spec.datasets.at(-1)?.id;
    this.iterationBudget = spec.iterations;
    this.analysisMedia = spec.analysisMedia ?? "none";
    this.analysisMediaFps = spec.analysisMediaFps ?? 4;
    this.analysisMediaCases = spec.analysisMediaCases ?? 2;
    this.metricsFeedback = spec.metricsFeedback ?? "full";
  }

  appendTrace(ev: TraceEvent): void {
    try {
      if (!ATTEMPT_UUID.test(ev.attemptId)) {
        throw new BundleWriteError("validate attempt id", String(ev.attemptId), new Error("expected UUID"));
      }
      const {
        candidateCode, transcript, agentLog, agentRolloutLog, prompt, providerAttempts, providerRounds,
        observationArtifact, residualArtifact, capabilityBundle, auxCalls, ...rest
      } = ev;
      // The iteration's three agent calls each persist their exact prompt bytes under the attempt,
      // as three separate files, so a reviewer can read what each turn was actually asked. The trace
      // line keeps each call's provenance and token count but not its prompt — same treatment call 2
      // has always had, for the same reason (a trace line is a record, not an archive).
      const auxTrace = auxCalls
        ? {
            ...(auxCalls.selection ? { selection: stripAuxPrompt(auxCalls.selection) } : {}),
            ...(auxCalls.summary ? { summary: stripAuxPrompt(auxCalls.summary) } : {}),
          }
        : undefined;
      const ext = ev.language === "julia" ? "jl" : "py";
      const providerMetadata = providerAttempts?.map(({ log, rolloutLog, ...metadata }) => metadata) ?? [];
      // Every round of the generation call: metadata and byte counts in the trace and manifest, the
      // session bytes under `provider_generation/`. `providerAttempts` above stays the last round.
      const providerRoundsMetadata = providerRounds?.map((r) => ({
        round: r.round,
        attempts: r.attempts.map(({ log, rolloutLog, ...meta }) => ({
          ...meta,
          logBytes: log === undefined ? 0 : Buffer.byteLength(log),
          rolloutLogBytes: rolloutLog === undefined ? 0 : Buffer.byteLength(rolloutLog),
        })),
      }));
      const cacheInput = providerMetadata.reduce((n, a) => n + (a.tokens?.inputTokens ?? 0), 0);
      const cacheHit = providerMetadata.reduce((n, a) => n + (a.tokens?.cachedInputTokens ?? 0), 0);
      const providerCache = {
        attempts: providerMetadata.length,
        inputTokens: cacheInput,
        cachedInputTokens: cacheHit,
        cachedFraction: cacheInput > 0 ? cacheHit / cacheInput : null,
      };
      const providerTokens = providerMetadata.filter((a) => a.tokens).reduce((sum, a) => ({
        inputTokens: sum.inputTokens + (a.tokens?.inputTokens ?? 0),
        outputTokens: sum.outputTokens + (a.tokens?.outputTokens ?? 0),
        totalTokens: sum.totalTokens + (a.tokens?.totalTokens ?? 0),
      }), { inputTokens: 0, outputTokens: 0, totalTokens: 0 });
      const effectiveTokens = providerMetadata.some((a) => a.tokens) ? providerTokens : ev.tokens;
      // Usage of every call of this attempt by call kind and agent (`callUsage.ts`). The generation
      // call's line is appended to `call_usage.jsonl` here; the auxiliary calls appended theirs.
      const generationUsage = callUsage(
        "generation", ev.agent,
        providerRounds ?? (providerAttempts ? [{ round: 1, attempts: providerAttempts }] : []),
        ev.tokens ?? null, ev.timingMs?.agent ?? null,
      );
      appendCallUsage(this.dir, generationUsage, { iteration: ev.iteration, attemptId: ev.attemptId, datasetId: ev.datasetId });
      const callUsageRecord = {
        generation: generationUsage,
        ...(auxCalls?.selection?.usage ? { selection: auxCalls.selection.usage } : {}),
        ...(auxCalls?.summary?.usage ? { summary: auxCalls.summary.usage } : {}),
      };
      let observationMetadata: Omit<NonNullable<TraceEvent["observationArtifact"]>, "dataBase64"> | undefined;
      let observationBytes: Buffer | undefined;
      if (observationArtifact) {
        const { dataBase64, ...metadata } = observationArtifact;
        observationBytes = Buffer.from(dataBase64, "base64");
        const dimensions = pngDimensions(observationBytes);
        if (
          observationBytes.length !== metadata.bytes || sha256(observationBytes) !== metadata.sha256 ||
          observationBytes.length > 2 * 1024 * 1024 || !dimensions ||
          metadata.width !== dimensions.width || metadata.height !== dimensions.height ||
          dimensions.width > 1600 || dimensions.height > 1200 ||
          metadata.name !== "dataset_observation.png" || metadata.mediaType !== "image/png"
        ) {
          throw new Error("observation artifact payload does not match its metadata");
        }
        observationMetadata = metadata;
      }
      let residualMetadata: Omit<NonNullable<TraceEvent["residualArtifact"]>, "dataBase64"> | undefined;
      let residualBytes: Buffer | undefined;
      if (residualArtifact) {
        const { dataBase64, ...metadata } = residualArtifact;
        residualBytes = Buffer.from(dataBase64, "base64");
        const dimensions = pngDimensions(residualBytes);
        if (
          residualBytes.length !== metadata.bytes || sha256(residualBytes) !== metadata.sha256 ||
          residualBytes.length > 2 * 1024 * 1024 || !dimensions ||
          metadata.width !== dimensions.width || metadata.height !== dimensions.height ||
          dimensions.width > 1600 || dimensions.height > 1200 ||
          metadata.name !== "candidate_residual.png" || metadata.mediaType !== "image/png" ||
          metadata.toolVersion !== "candidate-residual-visual/2" || !metadata.sourceSimulationId
        ) {
          throw new Error("candidate residual artifact payload does not match its metadata");
        }
        residualMetadata = metadata;
      }
      // The skill tree is run-constant and its bytes live once at `skill/`, so the per-attempt trace
      // carries only the content hash — enough to detect a divergence, not enough to bloat the line.
      // The attempt manifest below keeps the full per-file list.
      const tracePrompt = rest.promptProvenance?.skill
        ? {
            ...rest.promptProvenance,
            skill: {
              contentSha256: rest.promptProvenance.skill.contentSha256,
              bytes: rest.promptProvenance.skill.bytes,
            },
          }
        : rest.promptProvenance;
      const traceRecord = {
        ...rest, promptProvenance: tracePrompt,
        ...(auxTrace ? { auxCalls: auxTrace } : {}),
        tokens: effectiveTokens, providerAttempts: providerMetadata, providerCache, callUsage: callUsageRecord,
        ...(providerRoundsMetadata ? { providerRounds: providerRoundsMetadata } : {}),
        observationArtifact: observationMetadata, residualArtifact: residualMetadata,
      };
      const manifest = JSON.stringify({
        schemaVersion: 2,
        attemptId: ev.attemptId,
        simulationId: ev.simulationId,
        iteration: ev.iteration,
        admitted: ev.decision?.admitted ?? false,
        prompt: ev.promptProvenance ?? null,
        execution: ev.executionProvenance ?? null,
        providerAttempts: providerMetadata,
        providerCache,
        ...(providerRoundsMetadata ? { providerRounds: providerRoundsMetadata } : {}),
        ...(ev.wrapperAttempts ? { wrapperAttempts: ev.wrapperAttempts } : {}),
        observationArtifact: observationMetadata ?? null,
        residualArtifact: residualMetadata ?? null,
        capability: capabilityBundle ? {
          capabilityHash: capabilityBundle.capabilityHash,
          instanceHash: capabilityBundle.instanceHash,
          operation: ev.candidate.implementationKind ?? "inline",
          baseCapabilityHash: ev.candidate.capabilityBaseHash ?? null,
        } : null,
        // Imported capabilities are orthogonal to the whole-bundle operation, so they are recorded
        // at attempt level rather than inside `capability` — an inline candidate has them too. Hashes
        // only: their immutable bytes already live in the KB that surfaced them.
        capabilityUses: ev.candidate?.capabilityUses ?? [],
      }, null, 2) + "\n";
      // The directory rename is the authoritative commit point. A reader sees either no attempt or
      // the complete attempt; never a half-written prompt/provider/manifest set.
      commitDirectory(this.attemptDir, ev.attemptId, (temp) => {
        durableWrite(join(temp, `candidate.${ext}`), candidateCode ?? "");
        if (capabilityBundle) {
          durableWrite(
            join(temp, "capability_bundle.json"),
            JSON.stringify(capabilityBundle, null, 2) + "\n",
          );
        }
        // Three prompts, three files, named for their call. `prompt.md` is the name for call 2, so
        // every existing reader and every archived bundle stay valid.
        //
        // Each auxiliary call ALSO persists what came back — `reply_<call>.md`, the repair prompt if
        // a repair round fired, and the agent's own working log. Without these an auxiliary call is
        // unfalsifiable from the bundle: its workdir is an `mkdtemp` deleted on exit, so a call that
        // produced nothing and a call that was never made leave identical artifacts. The bytes are
        // already redacted at the `runAuxCall` seam, which is where every DURABLE aux byte passes.
        for (const [label, call] of [
          ["selection", auxCalls?.selection], ["summary", auxCalls?.summary],
        ] as const) {
          if (!call) continue;
          if (call.prompt !== undefined) durableWrite(join(temp, `prompt_${label}.md`), call.prompt);
          if (call.reply) durableWrite(join(temp, `reply_${label}.md`), call.reply);
          if (call.repairPrompt) {
            durableWrite(join(temp, `prompt_${label}_repair.md`), call.repairPrompt);
          }
          if (call.agentLog) durableWrite(join(temp, `agent_log_${label}.log`), call.agentLog);
          if (call.rolloutLog) durableWrite(join(temp, `agent_rollout_${label}.jsonl`), call.rolloutLog);
          // A failed call keeps its exit status and the wrapper's stdout and stderr tails per round:
          // a wrapper that started no provider session leaves no provider files to harvest.
          if (call.failure && call.callRounds && call.callRounds.length > 0) {
            durableWrite(join(temp, `agent_call_${label}.json`),
              JSON.stringify({ call: label, failure: call.failure, limits: call.callLimits ?? {}, rounds: call.callRounds }, null, 2) + "\n");
          }
          // Every provider session of the call, one pair per framework round and wrapper attempt.
          // `agent_log_<call>.log` and `agent_rollout_<call>.jsonl` above are the last session only.
          const sessions = (call.providerRounds ?? []).flatMap((r) => r.attempts.map((a) => ({ r, a })))
            .filter(({ a }) => a.log !== undefined || a.rolloutLog !== undefined);
          if (sessions.length > 0) {
            const pd = join(temp, `provider_${label}`);
            mkdirSync(pd, { mode: 0o700 });
            for (const { r, a } of sessions) {
              const stem = `round-${r.round}.retry-${String(a.retry).padStart(3, "0")}`;
              if (a.log !== undefined) durableWrite(join(pd, `${stem}.log`), a.log);
              if (a.rolloutLog !== undefined) durableWrite(join(pd, `${stem}.rollout.jsonl`), a.rolloutLog);
            }
            fsyncDir(pd);
          }
        }
        if (prompt !== undefined) durableWrite(join(temp, "prompt.md"), prompt);
        if (transcript !== undefined) durableWrite(join(temp, "transcript.log"), transcript);
        if ((observationBytes && observationMetadata) || (residualBytes && residualMetadata)) {
          const observations = join(temp, "observations");
          mkdirSync(observations, { mode: 0o700 });
          if (observationBytes && observationMetadata) {
            durableWrite(join(observations, observationMetadata.name), observationBytes);
          }
          if (residualBytes && residualMetadata) {
            durableWrite(join(observations, residualMetadata.name), residualBytes);
          }
          fsyncDir(observations);
        }
        if (providerAttempts?.length) {
          const pd = join(temp, "provider");
          mkdirSync(pd, { mode: 0o700 });
          for (const a of providerAttempts) {
            const stem = `retry-${String(a.retry).padStart(3, "0")}`;
            if (a.log !== undefined) durableWrite(join(pd, `${stem}.log`), a.log);
            if (a.rolloutLog !== undefined) durableWrite(join(pd, `${stem}.rollout.jsonl`), a.rolloutLog);
          }
          fsyncDir(pd);
        }
        // Every provider session of the generation call, one pair per framework round and wrapper
        // attempt. `provider/` above holds the last round only, as it always has.
        const generationSessions = (providerRounds ?? []).flatMap((r) => r.attempts.map((a) => ({ r, a })))
          .filter(({ a }) => a.log !== undefined || a.rolloutLog !== undefined);
        if (generationSessions.length > 0) {
          const pd = join(temp, "provider_generation");
          mkdirSync(pd, { mode: 0o700 });
          for (const { r, a } of generationSessions) {
            const stem = `round-${r.round}.retry-${String(a.retry).padStart(3, "0")}`;
            if (a.log !== undefined) durableWrite(join(pd, `${stem}.log`), a.log);
            if (a.rolloutLog !== undefined) durableWrite(join(pd, `${stem}.rollout.jsonl`), a.rolloutLog);
          }
          fsyncDir(pd);
        }
        durableWrite(join(temp, "manifest.json"), manifest);
        durableWrite(join(temp, "event.json"), JSON.stringify(traceRecord) + "\n");
      });
      this.options.faultInjection?.("after_attempt_commit");
      RunBundle.reconcileTrace(join(this.dir, "kb.sqlite"), () => this.options.faultInjection?.("before_trace_replace"));

      // Only account for an iteration after both authoritative surfaces are durable.
      // Accumulate the per-iteration agent-gen + selection-eval wall for the timing decomposition.
      if (ev.timingMs) {
        this.timing.agentMs += ev.timingMs.agent ?? 0;
        this.timing.evalMs += ev.timingMs.eval ?? 0;
        this.timing.confirmMs += ev.timingMs.confirm ?? 0;
        this.timing.timedIters += 1;
      }

    } catch (cause) {
      const error = cause instanceof BundleWriteError ? cause : new BundleWriteError("persist attempt", join(this.attemptDir, ev.attemptId), cause);
      process.stderr.write(`[bundle] FATAL: ${error.message}\n`);
      throw error;
    }
  }

  /** Write the end-of-run metrics + human summary. */
  finalize(result: DiscoveryResult, kb: KB): DatasetHead[] {
    try {
      const perDataset: Record<string, {
        simulations: number; bestValRmse: number | null; bestSimulationId: string | null;
        scoredHorizon: number | null; admissionHorizon: number | null; bestTestRmse: number | null;
        testStatus: HeldOutTestStatus; testReason: string | null; testFitFallback: boolean;
        testFrameOverlap?: HeldOutTestReport["testFrameOverlap"];
        skippedVersions: SkippedVersion[];
      }> = {};
      const notRunReason = result.status && result.status !== "ok"
        ? `run stopped (${result.status}) before held-out test`
        : "held-out test not run";
      for (const d of kb.listDatasets()) {
        const reported = kb.bestSimulationGate(d.id);
        const best = reported?.simulation ?? null;
        const heldOut = readHeldOutTest(best, { notRunReason });
        perDataset[d.id] = {
          simulations: kb.listSimulations({ datasetId: d.id }).length,
          bestValRmse: best?.metrics.valRmse ?? null,
          // The horizon `bestValRmse` is measured AT, and the depth this node was admitted at.
          // Without these a reader cannot tell whether two valRmse values are comparable.
          bestSimulationId: best?.id ?? null,
          scoredHorizon: (best?.metrics.scoredHorizon as number | undefined) ?? null,
          admissionHorizon: (best?.metrics.admissionHorizon as number | undefined) ?? null,
          bestTestRmse: heldOut.testRmse,
          testStatus: heldOut.status,
          testReason: heldOut.reason,
          testFitFallback: heldOut.fitFallback,
          testFrameOverlap: heldOut.testFrameOverlap,
          // The active versions with a lower selection score than the reported one, each with the
          // reason the selector skipped it (`KB.bestSimulationGate`).
          skippedVersions: reported?.skipped ?? [],
        };
        for (const skip of reported?.skipped ?? []) {
          process.stderr.write(`[select] ${d.id}: reported ${best!.id}; skipped ${skip.simulationId}: ${skip.reason}\n`);
        }
      }
      // THE AUTHORITATIVE HEADLINE NUMBER, for the run's LAST dataset: `kb.bestSimulation`, the
      // re-scored value at the current window over ACTIVE sims only, so a gate-rejected candidate can
      // never be reported. A minimum over the iterations of result.json would range over numbers
      // measured at different horizons.
      // Emitted here, once, so no consumer re-derives it. Call the selector; never re-implement it.
      const headlineBest = this.focusId ? kb.bestSimulation(this.focusId) : null;
      const headlineHeldOut = this.focusId ? readHeldOutTest(headlineBest, { notRunReason }) : null;
      const headline = this.focusId
        ? {
            datasetId: this.focusId,
            simulationId: headlineBest?.id ?? null,
            valRmse: headlineBest?.metrics.valRmse ?? null,
            scoredHorizon: (headlineBest?.metrics.scoredHorizon as number | undefined) ?? null,
            admissionHorizon: (headlineBest?.metrics.admissionHorizon as number | undefined) ?? null,
            testRmse: headlineHeldOut!.testRmse,
            testStatus: headlineHeldOut!.status,
            testReason: headlineHeldOut!.reason,
            testFitFallback: headlineHeldOut!.fitFallback,
          }
        : null;
      const endMs = Date.now();
      const durationMs = endMs - this.startMs;
      // Timing decomposition, matching the walltime profile's clocks. Wall time splits into agent
      // generation, selection eval, and an UNTRACKED remainder (confirm-seeds / rescore / terminal re-score passes + KB/persist/context
      // overhead) that per-iteration `timingMs` does NOT capture. Definitions, recorded so no consumer
      // re-derives them:
      //   - avgEvalSeconds  = mean SELECTION-eval wall PER timed candidate. Does NOT include the
      //                       confirm-seeds/rescore/terminal passes — those are not per-iteration-timed;
      //                       they live in `untrackedSeconds` (a run-level aggregate, not a per-candidate
      //                       mean, because they fire per-admission / per-window, not per-iteration).
      //   - avgAgentSeconds = mean agent-generation wall per timed candidate.
      //   - untrackedSeconds = durationSeconds − agentSecondsTotal − evalSecondsTotal (the extra eval
      //                       passes + overhead; ~35% of wall corpus-wide, 53–84% of the multi-day runs).
      const td = this.timing.timedIters;
      const agentSecondsTotal = this.timing.agentMs / 1000;
      const evalSecondsTotal = this.timing.evalMs / 1000;
      const confirmSecondsTotal = this.timing.confirmMs / 1000;
      const durationSeconds = durationMs / 1000;
      const timing = {
        runStartIso: new Date(this.startMs).toISOString(),
        runEndIso: new Date(endMs).toISOString(),
        durationSeconds,
        timedIterations: td,
        avgEvalSeconds: td > 0 ? evalSecondsTotal / td : null,
        avgAgentSeconds: td > 0 ? agentSecondsTotal / td : null,
        agentSecondsTotal,
        evalSecondsTotal,
        confirmSecondsTotal,
        // Never negative — clamp the tiny case where finalize's own end-timestamp trails the last
        // trace's (sub-ms) so a rounding wobble can't emit a spurious −0.001.
        untrackedSeconds: Math.max(0, durationSeconds - agentSecondsTotal - evalSecondsTotal - confirmSecondsTotal),
      };
      // Executing rate: fraction of candidates that actually ran (produced comparable
      // output). Surfaces empties/broken code that would otherwise masquerade as
      // results — esp. at mc=none, which admits non-runners.
      const n = result.iterations.length;
      const ranCount = result.iterations.filter((l) => l.ran).length;
      const executingRate = n > 0 ? ranCount / n : 0;
      // Treatment-delivery accounting. A bounded output-contract repair is part of the
      // attempted treatment, not invisible controller work: publish both corrected artifacts and
      // affected attempts so attrition can be separated from numerical execution failures.
      const preflightRepairCount = result.iterations.reduce(
        (sum, iteration) => sum + iteration.preflightRepairs,
        0,
      );
      const preflightRepairedAttempts = result.iterations.filter(
        (iteration) => iteration.preflightRepairs > 0,
      ).length;
      const preflightRepairRate = n > 0 ? preflightRepairedAttempts / n : 0;
      // Agent tool-use meta-analysis: aggregate the shim's tool_calls.log.
      const tools = readToolUsage(this.dir);
      const toolUsage = {
        totalCalls: tools.totalCalls,
        callsPerIteration: n > 0 ? tools.totalCalls / n : 0,
        byTool: tools.byTool,
        byAgent: tools.byAgent,
        entitiesAccessed: Object.keys(tools.entityAccess).length,
        topEntities: topN(tools.entityAccess, 10),
        byCall: tools.byCall,
      };
      // THE FIT LIFECYCLE, aggregated. Published unconditionally — a run where fit never executed
      // must be distinguishable from one where it did WITHOUT joining trace lines to candidate
      // source. `defined` counts candidates that wrote a hook; `executed` counts the ones the child
      // actually called. Any gap between them is the defect class this block exists to expose:
      //   requested & defined & !staged  → the parent never asked for the train split (a detector
      //                                    blind spot, e.g. a Python-only pattern on a Julia
      //                                    candidate) — those attempts are scored on their
      //                                    UNFITTED FALLBACK.
      const fitLifecycle = {
        requested: result.iterations.filter((l) => l.fitRequested).length,
        defined: result.iterations.filter((l) => l.fitDefined).length,
        staged: result.iterations.filter((l) => l.fitStaged).length,
        executed: result.iterations.filter((l) => l.fitExecuted).length,
        definedNotStaged: result.iterations.filter((l) => l.fitRequested && l.fitDefined && !l.fitStaged).length,
        // THE FIT EFFECT, aggregated. `executed` counts hooks that RAN; these three split that count
        // by whether running them changed anything `rollout` can read. `stateInert` is the number a
        // reader wants; a static dataflow analysis of candidate source can only give an upper bound
        // for it. `stateUnknown` is deliberately NOT folded into either side — it is the
        // count of attempts where the witness could not digest some binding by value.
        stateMutated: result.iterations.filter((l) => l.fitMutatedState === true).length,
        stateInert: result.iterations.filter((l) => l.fitMutatedState === false).length,
        stateUnknown: result.iterations.filter((l) => l.fitExecuted && l.fitMutatedState == null).length,
      };
      const analysisContent = analysisContentUsage(this.dir);
      // Tokens, turns and tool calls by call kind and by agent, over every call of the run
      // (`call_usage.jsonl`, written per call; the content calls included).
      const usageLines = existsSync(join(this.dir, CALL_USAGE_FILE))
        ? readCallUsage(readFileSync(join(this.dir, CALL_USAGE_FILE), "utf8")) : [];
      const usageByCall = usageLines.length > 0 ? aggregateUsage(usageLines) : null;
      const explorationAggregate = explorationMetrics(result.iterations);
      // Lineage, change kinds, metric movement, repeats (src/explore, docs/exploration-measures.md).
      const explorationMeasures = explorationMeasuresAtRunEnd(this.kbPath, this.dir);
      // The scientific goal of each dataset and the goal metric values of the reported
      // version. Null without a goal, so the files of every other run are unchanged.
      const goals = goalReport(kb, perDataset);
      const goalNotes = goalNotesOf(kb);
      durableWrite(
        join(this.dir, "metrics.json"),
        JSON.stringify(
          { runId: result.runId, iterations: n, admitted: result.admitted, rejected: result.rejected,
            executed: ranCount, executionRate: executingRate,
            // THE RUN'S TERMINAL STATUS, as a distinct machine-readable string. `ok` covers every
            // ordinary outcome (solved, plateaued, budget-exhausted). `infrastructureFailure` says
            // the FRAMEWORK could not evaluate anything — not that the agent failed — and exists
            // because a run in that state is otherwise indistinguishable from a completed one that
            // simply admitted nothing (for example, every iteration ran but no candidate executed
            // because the temporary directory was full).
            status: result.status ?? "ok",
            ...(result.statusDetail ? { statusDetail: result.statusDetail } : {}),
            // `providerUsageLimit`: the refused call and where the run stopped (`usageLimit.ts`).
            ...(result.stopped ? { stopped: { ...result.stopped, usage: undefined } } : {}),
            // The error that ended the run: kind, verbatim message, fix, where (`runError.ts`).
            ...(result.error ? { error: result.error } : {}),
            // Every solved-stop firing with the criterion that actually decided it (see solved.ts).
            // Empty on a run where nothing stopped early.
            solvedStops: this.solvedStops,
            preflightRepairCount, preflightRepairedAttempts, preflightRepairRate,
            durationMs, timing, headline, perDataset, fitLifecycle,
            // Change kinds, fit effects and lost causes (src/analysis/exploration/record.ts).
            ...(explorationAggregate ? { exploration: explorationAggregate } : {}),
            ...(explorationMeasures ? { explorationMeasures } : {}),
            toolUsage,
            ...(usageByCall ? { tokensByCall: usageByCall.tokensByCall, tokensByAgent: usageByCall.tokensByAgent } : {}),
            ...(analysisContent ? { analysisContentUsage: analysisContent } : {}),
            ...(goals ? { goals } : {}),
            ...(goalNotes ? { goalNotes } : {}),
          },
          null,
          2,
        ) + "\n",
      );


      const heads = datasetHeads(this.dir, kb, result, new Set(this.solvedStops.map((x) => x.datasetId)), this.iterationBudget);
      const lines = headMarkdown(result.runId, result, heads);
      lines.push("## Run", "");
      lines.push(`- iterations: ${result.iterations.length} (admitted ${result.admitted}, rejected ${result.rejected})`);
      lines.push(`- executing rate: ${ranCount}/${n} (${(executingRate * 100).toFixed(0)}% produced comparable output)`);
      if (this.analysisMedia === "video") {
        lines.push(`- analysis-media: video (${this.analysisMediaFps} fps, ${this.analysisMediaCases} cases)`);
      }
      if (this.metricsFeedback === "minimal") {
        lines.push(`- metrics-feedback: minimal`);
      }
      // Tokens per call kind, over every call of the run (`call_usage.jsonl`).
      for (const [kind, t] of Object.entries(usageByCall?.tokensByCall ?? {})) {
        if (t.callsWithTokens === 0) continue;
        lines.push(`- ${kind} (${t.agents.join(", ")}): ${t.calls} calls, input ${t.inputTokens.toLocaleString()} ` +
          `(cached ${t.cachedInputTokens.toLocaleString()}), output ${t.outputTokens.toLocaleString()}` +
          (t.callsWithTurns > 0 ? `, ${t.turns} turns, ${t.toolCalls} tool calls` : ""));
      }
      if (analysisContent) {
        const wu = analysisContent.fromWriteup;
        const wuNote = wu
          ? `, write-up sections: ${wu.mapped} mapped${wu.failed ? `, ${wu.failed} failed` : ""}` +
            (wu.discoveriesWritten !== undefined ? `, ${wu.discoveriesWritten} discoveries` : "")
          : "";
        lines.push(`- analysis-content: ${analysisContent.calls} separate call(s)${wuNote}`);
      }
      lines.push(`- duration: ${(durationMs / 1000).toFixed(1)}s`);
      lines.push("");
      lines.push("## Best simulation per dataset");
      lines.push("");
      lines.push("| dataset | active simulations | best val_rmse |");
      lines.push("|---|---|---|");
      for (const [id, m] of Object.entries(perDataset)) {
        lines.push(`| ${id} | ${m.simulations} | ${m.bestValRmse ?? "—"} |`);
      }
      lines.push("", ...reportedVersionLines(kb.selectionRule(), perDataset));
      if (explorationMeasures) lines.push("", ...explorationMeasuresMarkdown(explorationMeasures));
      lines.push(...goalSummaryLines(goals));
      lines.push(...goalNoteLines(goalNotes));
      durableWrite(join(this.dir, "summary.md"), lines.join("\n") + "\n");
      return heads;
    } catch (cause) {
      const error = cause instanceof BundleWriteError ? cause : new BundleWriteError("finalize", this.dir, cause);
      process.stderr.write(`[bundle] FATAL: ${error.message}\n`);
      throw error;
    }
  }
}

/** The `summary.md` lines that say how the reported version was chosen and which versions with a
 *  lower selection score were skipped, with the reason for each. */
function reportedVersionLines(
  rule: string,
  perDataset: Record<string, { bestSimulationId: string | null; skippedVersions: SkippedVersion[] }>,
): string[] {
  const lines = ["## Reported version per dataset", "", `Selection: ${rule}.`, ""];
  const skipped = Object.entries(perDataset).flatMap(([id, m]) =>
    m.skippedVersions.map((skip) => ({ id, reported: m.bestSimulationId, skip })));
  lines.push("| dataset | reported version |", "|---|---|");
  for (const [id, m] of Object.entries(perDataset)) lines.push(`| ${id} | ${m.bestSimulationId ? versionLabel(m.bestSimulationId) : "—"} |`);
  lines.push("");
  if (skipped.length === 0) {
    lines.push("No version with a lower selection score was skipped.");
    return lines;
  }
  lines.push("Versions with a lower selection score than the reported version:", "");
  lines.push("| dataset | skipped version | selection score | reason |", "|---|---|---|---|");
  for (const { id, skip } of skipped) {
    lines.push(`| ${id} | ${versionLabel(skip.simulationId)} | ${skip.score} | ${skip.reason} |`);
  }
  return lines;
}
