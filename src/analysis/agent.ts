// Agent analysis: spawn the run's agent (a shipped adapter or the user's own command, resolved from
// the agent spec by `src/agents/spec.ts`) with NO arguments. The framework prepares a working
// directory with the prompt, pipes the prompt on stdin, and reads back the candidate simulation
// file; the adapter receives the model and effort in its environment, never as flags.

import { timeOutAgent, trackAgent } from "./agentProcess.js";
import { verboseLog } from "../util/verbose.js";
import { DEFAULT_OBSERVE_PROXY, OBSERVE_PROXY_DIR, OBSERVE_PROXY_ENV, startObserveProxy } from "../observation/proxy.js";
import { spawn, execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync, writeFileSync, existsSync, rmSync, chmodSync, readdirSync, accessSync, constants, realpathSync, renameSync } from "node:fs";
import { basename, dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { createHash, randomUUID } from "node:crypto";

import type {
  AnalysisContext, AnalysisMethod, AnalysisResult, ExecutionProvenance, ObservationArtifact,
  ProviderAttemptArtifact, ProviderRound, ResidualArtifact, WrapperAttemptCounts,
} from "./method.js";
import { buildAgentPromptDetailed, SOLUTION_FILE } from "./prompt.js";
import type { JuliaLibraryReport } from "./libraries.js";
import { renderAgentSkill, writeAgentSkill, skillContentSha256, type SkillBundle, type WrittenSkillFile } from "./skill.js";
import { extractRollout, parseParentDeclarations } from "./extract.js";
import { parseAgentUsage } from "./tokens.js";
import { agentScratchDir, bwrapAvailable, wrapAgentCommand, agentObserveReadsData, type ReadOnlyMount } from "./agentSandbox.js";
import { attachTrainWorkspace, type TrainWorkspace } from "./trainWorkspace.js";
import { agentTarget, harnessBinary, targetEnv, type AgentTarget } from "../agents/spec.js";
import { BUDGET_VARIABLE, CALL_TIMEOUT_MARGIN_S, callTimeoutMs, wrapperStopReason } from "../agents/budget.js";
import { AgentFailureError, agentFailureOf } from "../agents/failure.js";
import { shimScript, TOOL_CALLS_LOG } from "./shimGuard.js";
import { renderCandidatePanel } from "../viz/errorPanel.js";
import { renderAnimation } from "../viz/animate.js";
import { collectImageFeedback } from "./imageFeedback.js";
import { createAgentKbView, mergeAgentKbNotes, type AgentKbView } from "./agentKbView.js";
import { parseAgentToolLog, parseRolloutTokens } from "../loop/agentToolLog.js";
import { VisualObservation, type ObservationResponse } from "../protocol/observationProtocol.js";
import type { Observation } from "../protocol/records.js";
import {
  describeProposalRejection,
  type EvidenceProposal,
  exampleProposal,
  normalizeProposal,
  proposalFieldForm,
  proposalNormalized,
  type ProposalNormalization,
  type ProposalProblem,
  proposalRepairText,
  validateProposalEvidence,
} from "../protocol/proposalProtocol.js";
import type { PackedCapabilityBundle } from "../protocol/capabilityProtocol.js";
import { DEFAULT_SIMULATION_LANG } from "../protocol/simulationLang.js";
import {
  ADOPTION_SOURCE_BYTES, adoptionVerdict, parseAdoptDeclaration, type AdoptionHatch,
} from "./libraryAdoption.js";
import type { CandidateArtifactChoice } from "../protocol/candidateArtifactProtocol.js";
import {
  readCandidateChoice,
  resolveCandidateArtifact,
  writeCapabilityInventory,
} from "./capabilityBundle.js";

const HERE = dirname(fileURLToPath(import.meta.url));
// src/analysis or dist/analysis → repo root is two up; the built CLI is in dist/.
const CLI_ENTRY = resolve(HERE, "..", "..", "dist", "cli", "index.js");

interface AgentOptions {
  timeoutMs?: number;
  /** Extra environment for the agent process (e.g. PATH overrides in tests). */
  env?: NodeJS.ProcessEnv;
  /** Explicit secret injection. Names and redacted placeholders are recorded; values never are. */
  secretEnv?: NodeJS.ProcessEnv;
  /** Keep the working directory after the run (debugging). */
  keepWorkdir?: boolean;
  /** If set, give the agent the `autosim` KB tools (read + curate) against this KB. */
  kbPath?: string;
  /** The observation workbench: trusted `autosim observe` tools, the automatic profile and the
   *  `proposal.json` contract. Always on in a run (`buildMethod` sets it); no option turns it off.
   *  It stays a constructor switch as a test seam, like the stub analysis: unit tests of the agent
   *  run without a data plane, which the observation profile needs. */
  observationTools?: boolean;
  /** Trusted control-plane provider. AgentAnalysis caches one result + visual per real dataset id. */
  loadObservationProfile?: (datasetId: string, visualOutPath?: string) => Promise<ObservationResponse>;
  /** The scored channels of a dataset (its problem definition), for the prompt's list of scored
   *  field names. Undefined = every channel. */
  nScoredFieldsFor?: (datasetId: string) => number | undefined;
  /** Override the `autosim` CLI entry the agent shim invokes (tests). */
  cliEntry?: string;
  /** Libraries verified importable in the data-plane env (advertise-from-reality). */
  availableLibs?: string[];
  /** Julia packages probed in the eval sandbox (only on a julia run; undefined = unprobed). */
  juliaLibs?: JuliaLibraryReport;
  /** The rendered skill tree (`renderAgentSkill`), written into every fresh workdir. Unset: the
   *  tree of an unprobed environment for the attempt's language (a run passes the probed one). */
  agentSkill?: SkillBundle;
  /**
   * Least-privilege sandbox for the generation step: hide the dataset
   * dirs from the agent. Default: auto (on when bwrap is available and
   * AUTOSIM_AGENT_SANDBOX !== "none"). Tests pass `false` to stay bwrap-independent.
   */
  sandbox?: boolean;
  /** The observation proxy (`src/observation/proxy.ts`): the agent's own `autosim observe` calls are
   *  answered by the control plane outside the agent namespace. `auto`: when the spawn is sandboxed
   *  (where the tools could not read the data); `on`: always (tests); `off`: never. Default
   *  `DEFAULT_OBSERVE_PROXY` (off). */
  observeProxy?: "auto" | "on" | "off";
  /** The run bundle directory, restored over the blanked results tree in the sandbox. Falls back to
   *  the KB's directory when unset. */
  bundleDir?: string;
  /** Stages and returns the read-only training-data workspace for a dataset. */
  loadTrainWorkspace?: (datasetId: string) => Promise<TrainWorkspace | null>;
  /** Video analysis mode (`none` | `video`). */
  analysisMedia?: "none" | "video";
  /** Frame rate used for observation and rollout comparison videos. */
  analysisMediaFps?: number;
  /** Metric detail surfaced to the agent (`full` | `minimal`). */
  metricsFeedback?: "full" | "minimal";
  /** Trusted control-plane provider for train-only dataset observation videos. */
  loadObservationVideo?: (datasetId: string, outPath: string, fps: number) => Promise<string | null>;
}

// Agent working-log filenames the wrappers write into the workdir (codex/claude). The
// framework owns the workdir, so it can harvest these without knowing which agent ran.
const AGENT_LOG_NAMES = ["codex.log", "claude.log"];
// Full token usage: the codex wrapper writes the rollout (token_count events) to this fixed name
// in the workdir; we harvest it to the bundle as <simId>.rollout.jsonl (the parser's primary source).
const ROLLOUT_LOG_NAME = "codex.rollout.jsonl";
export const RETAINED_TEXT_CAP = 4_000_000;
const RETAINED_TEXT_HEAD = 64_000;
const RETAINED_TEXT_MARKER = "\n... [bundle log cap: middle omitted] ...\n";

/** The channel names named in the prompt's scoring contract: the first `nScored` channels, or every
 *  channel except the masks when the run scores all of them. */
function scoredFieldNames(real: readonly string[], nScored: number | undefined): string[] {
  if (nScored === undefined) {
    return real.filter((name) => !["mask", "obstacle_mask", "solid_mask"].includes(name.toLowerCase()));
  }
  return real.slice(0, nScored);
}

// XDG_CACHE_HOME, XDG_CONFIG_HOME and PYTHONPYCACHEPREFIX keep the agent's `autosim` tools on the
// user's cache and configuration directories (src/util/pythonPlane.ts), as the run itself uses.
const ENV_ALLOW = new Set<string>([
  "PATH", "HOME", "USER", "LOGNAME", "SHELL", "TMPDIR", "LANG", "TERM",
  "XDG_CACHE_HOME", "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME", "PYTHONPYCACHEPREFIX",
  "SSL_CERT_FILE", "SSL_CERT_DIR", "NODE_EXTRA_CA_CERTS", "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY",
  "http_proxy", "https_proxy", "no_proxy", "CODEX_HOME", "CLAUDE_CONFIG_DIR", "PI_CODING_AGENT_DIR",
  "SAKANA_HOME", "SAKANA_BASE_URL", "SAKANA_CLI_BIN", "SAKANA_BIN",
  "OPENAI_BASE_URL", "ANTHROPIC_BASE_URL", "OLLAMA_HOST",
  "GOOGLE_APPLICATION_CREDENTIALS", "GOOGLE_CLOUD_PROJECT", "GOOGLE_CLOUD_LOCATION", "GOOGLE_GENAI_USE_VERTEXAI",
  "CLAUDE_CODE_USE_VERTEX", "CLAUDE_CODE_USE_BEDROCK", "ANTHROPIC_VERTEX_PROJECT_ID", "CLOUD_ML_REGION",
  "AWS_REGION", "AWS_DEFAULT_REGION", "AWS_PROFILE",
]);
// Named backend credentials the parent forwards to the agent child. Membership is also what
// `secretNames()` inventories, so every name here is redacted out of transcripts/logs and stripped
// before the provider `--version` probe. A credential under another name is forwarded only when the
// application names it (`secret_env` in agent.yaml); the adapters never read a credential file themselves.
const SECRET_ENV = new Set([
  "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CODEX_API_KEY",
  "GOOGLE_API_KEY", "GEMINI_API_KEY", "CURSOR_API_KEY", "OPENROUTER_API_KEY", "SAKANA_API_KEY",
  "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN",
]);
const SECRET_NAME = /(?:secret|token|password|credential|authorization|private[_-]?key|api[_-]?key|access[_-]?key)/i;

/** `AUTOSIM_*` variables that never reach an agent process, from the control plane or from an override.
 *
 *  The first two locate the run's evaluation scratch: the split-decode cache (decoded train and val
 *  windows with their targets) and the per-eval scratch root. `AUTOSIM_APP_DIR` names the application directories (docs/applications.md), whose
 *  repositories can hold raw data with held-out periods. Their readers are the evaluator and the
 *  other data-plane processes (`py/autosim_eval/runner.py`, `py/autosim_eval/scratch.py`,
 *  `py/dataset_registry.py`), which the control plane spawns with its own full environment outside
 *  the agent namespace. No `autosim` shim verb reads them. The agent sandbox also blanks the
 *  directories themselves (`hostIsolationPlan`), so this removes the pointer to paths the agent
 *  cannot open anyway. */
export const AGENT_ENV_WITHHELD = [
  "AUTOSIM_INTERNAL_EVAL_SPLIT_CACHE", "AUTOSIM_EVAL_SCRATCH_DIR", "AUTOSIM_APP_DIR",
  "AUTOSIM_INTERNAL_PROBLEM_ROOT",
] as const;
const AGENT_ENV_WITHHELD_SET: ReadonlySet<string> = new Set(AGENT_ENV_WITHHELD);

/** Least-surprise agent environment: runtime basics + explicit provider credentials + SIMU controls.
 * AgentOptions.env is an explicit caller override and therefore forwarded by name; callers should
 * put non-standard credentials in AgentOptions.secretEnv so their arbitrary names are inventoried.
 * The names in `AGENT_ENV_WITHHELD` are dropped from both sources. */
export function buildAgentEnv(overrides: NodeJS.ProcessEnv = {}): NodeJS.ProcessEnv {
  const env: NodeJS.ProcessEnv = {};
  for (const [name, value] of Object.entries(process.env)) {
    if (ENV_ALLOW.has(name) || SECRET_ENV.has(name) || name.startsWith("LC_") || name.startsWith("AUTOSIM_")) {
      env[name] = value;
    }
  }
  const merged = { ...env, ...overrides };
  for (const name of AGENT_ENV_WITHHELD_SET) delete merged[name];
  return merged;
}

/** The wrapper-side credential precheck (a wrapper of the user's own) reports, on its
 *  first line of stdout, that its provider names a credential variable this environment does not
 *  carry. That split is deliberate: only the wrapper knows which provider/profile it runs (the
 *  framework invokes a bare command and holds no provider config), and only the framework owns the
 *  run — so the wrapper detects and the framework enforces, coupled by this one line and nothing
 *  else. A wrapper that never prints it (for example every non-codex agent) leaves
 *  behaviour unchanged. The line carries the variable NAME only; no value is ever read or printed. */
export const PRECHECK_MARKER = "AUTOSIM_INTERNAL_AGENT_PRECHECK_FAILED";
const PRECHECK_LINE = new RegExp(
  `^${PRECHECK_MARKER} missing_env=([A-Za-z_][A-Za-z0-9_]*)(?: provider=(\\S+))?(?: profile=(\\S+))?`, "m");

interface CredentialPrecheckFailure { variable: string; provider?: string; profile?: string }

export function parseCredentialPrecheck(stdout: string): CredentialPrecheckFailure | null {
  const m = PRECHECK_LINE.exec(stdout);
  return m ? { variable: m[1]!, provider: m[2], profile: m[3] } : null;
}

/** The wrapper reports, on stdout, that a provider spawn died before its log file existed: the
 *  provider CLI was never executed (for example, a prompt over Linux's 131,072-byte per-argument
 *  exec limit makes every spawn fail instantly, and the empty workbench would otherwise be reported
 *  as an ordinary candidate rejection on every iteration). Same detect-in-wrapper/surface-in-framework split as
 *  PRECHECK_MARKER. A wrapper that never prints it leaves behaviour unchanged. */
export const EXEC_FAILED_MARKER = "AUTOSIM_INTERNAL_AGENT_EXEC_FAILED";
const EXEC_FAILED_LINE = new RegExp(`^${EXEC_FAILED_MARKER} provider=(\\S+)(?: attempt=(\\d+))?`, "m");

export function parseExecFailed(stdout: string): { provider: string } | null {
  const m = EXEC_FAILED_LINE.exec(stdout);
  return m ? { provider: m[1]! } : null;
}

/** Whether the harvested attempts show the provider CLI was never executed: a verified manifest
 *  with the wrapper's `exec_failed` outcome, or (from a wrapper predating that outcome) attempts
 *  that are all manifest-missing with zero log bytes. Framework-observable, and impossible for candidate code to cause during a
 *  generation turn, so it must never be reported as the agent producing nothing. */
function providerNeverReached(attempts: ProviderAttemptArtifact[]): boolean {
  if (attempts.some((a) => a.manifestStatus === "verified" && a.wrapper?.outcome === "exec_failed")) {
    return true;
  }
  return attempts.length > 0 &&
    attempts.every((a) => a.manifestStatus === "missing" && !a.log && !a.rolloutLog);
}

function secretNames(env: NodeJS.ProcessEnv, explicit: ReadonlySet<string> = new Set()): string[] {
  return [...new Set([...SECRET_ENV, ...explicit])].filter((name) => Boolean(env[name])).sort();
}

export function redactSecrets(text: string | undefined, env: NodeJS.ProcessEnv, explicit: ReadonlySet<string>): string | undefined {
  if (text === undefined) return undefined;
  let redacted = text;
  for (const name of secretNames(env, explicit)) {
    const value = env[name];
    if (value) redacted = redacted.split(value).join(`[REDACTED:${name}]`);
  }
  return redacted
    .replace(/\bBearer\s+[A-Za-z0-9._~+/=-]{16,}/gi, "Bearer [REDACTED:UNKNOWN_TOKEN]")
    .replace(/\bsk-[A-Za-z0-9_-]{16,}/g, "[REDACTED:UNKNOWN_TOKEN]")
    .replace(/(["']?(?:api[_-]?key|access[_-]?token|refresh[_-]?token|password|secret)["']?\s*[:=]\s*["'])([^"'\r\n]{8,})(["'])/gi,
      "$1[REDACTED:UNKNOWN_SECRET]$3")
    .replace(/\b((?:api[_-]?key|access[_-]?token|refresh[_-]?token|password|secret)\s*[:=]\s*)([A-Za-z0-9._~+/=-]{8,})/gi,
      "$1[REDACTED:UNKNOWN_SECRET]");
}

export function containsSecret(text: string, env: NodeJS.ProcessEnv, explicit: ReadonlySet<string>): string | null {
  for (const name of secretNames(env, explicit)) {
    const value = env[name];
    if (value && text.includes(value)) return name;
  }
  if (redactSecrets(text, {}, new Set()) !== text) return "unknown-pattern";
  return null;
}

/** Read a workdir file, best-effort + capped. Keep the metadata-bearing head and cumulative-token
 *  tail so session identity and final provider cache metrics both survive a runaway log. */
export function capRetainedText(text: string): string {
  if (text.length <= RETAINED_TEXT_CAP) return text;
  const tailCharacters = RETAINED_TEXT_CAP - RETAINED_TEXT_HEAD - RETAINED_TEXT_MARKER.length;
  return text.slice(0, RETAINED_TEXT_HEAD) + RETAINED_TEXT_MARKER + text.slice(-tailCharacters);
}

function readCapped(
  path: string,
  transform: (text: string) => string = (text) => text,
  cap: (text: string) => string = capRetainedText,
): string | undefined {
  if (!existsSync(path)) return undefined;
  try {
    // Transform (notably secret redaction) the complete text before any truncation. Otherwise a
    // credential spanning the cap boundary can survive as a durable unmatched prefix.
    return cap(transform(readFileSync(path, "utf8")));
  } catch {
    return undefined;
  }
}

/** Read the agent's own working log from its workdir (best-effort; head+tail-capped). Returns the
 *  first matching log's contents, or undefined if none / unreadable. `cap` defaults to the
 *  generation call's `capRetainedText`; the auxiliary calls pass their own. */
function readAgentLog(
  workdir: string, transform?: (text: string) => string, cap?: (text: string) => string,
): string | undefined {
  for (const name of AGENT_LOG_NAMES) {
    const r = readCapped(join(workdir, name), transform, cap);
    if (r !== undefined) return r;
  }
  return undefined;
}

/** Read the codex rollout (token_count) the wrapper wrote to the workdir, for the bundle's
 *  <simId>.rollout.jsonl (best-effort; missing → undefined, parser falls back to codex.log).
 *  `cap` as for `readAgentLog`. */
function readAgentRolloutLog(
  workdir: string, transform?: (text: string) => string, cap?: (text: string) => string,
): string | undefined {
  return readCapped(join(workdir, ROLLOUT_LOG_NAME), transform, cap);
}

export const digest = (text: string | Uint8Array): string => createHash("sha256").update(text).digest("hex");

const PROPOSAL_FILE = "proposal.json";
/** The largest program source that preflight passes to evaluation. The cap bounds the prompts: the
 *  parent's source is inlined in the next generation prompt, and the write-up prompt holds the
 *  candidate and its diff against the parent, two to three times the program size, so 128 KiB keeps
 *  a write-up prompt near 100k tokens. Application programs reach 65 KB in ten iterations; with a
 *  64 KiB cap every child of such a parent was refused, and two refusals in a row stop a run. */
export const WORKBENCH_SOURCE_BYTES = 128 * 1024;

/** The workbench output artifacts the repair round removes. `source` is the solution file
 *  (`simulation.py`/`simulation.jl`); under capability search the implementation lives in the
 *  declared artifact (`candidateJson` + `capability`). */
const PREFLIGHT_ARTIFACTS = ["source", "proposal", "candidateJson", "capability"] as const;
type PreflightArtifact = (typeof PREFLIGHT_ARTIFACTS)[number];

/** A preflight rejection. `proposalDetail` is set when `proposal.json` is the artifact at fault: its
 *  failing fields, what the framework normalized before the check, and the parent the source
 *  declares, for the repair message. */
class PreflightRejection extends Error {
  readonly proposalDetail?: ProposalRejectionDetail;
  constructor(message: string, proposalDetail?: ProposalRejectionDetail) {
    super(message);
    this.name = "PreflightRejection";
    if (proposalDetail) this.proposalDetail = proposalDetail;
  }
}

interface ProposalRejectionDetail {
  problems: ProposalProblem[];
  normalization: ProposalNormalization;
  expectedParents: string[];
}

const NO_NORMALIZATION: ProposalNormalization = { droppedKeys: [], directions: [] };

function readProposal(path: string, expectedParents: string[]): unknown {
  const detail = (problem: string): ProposalRejectionDetail => ({
    problems: [{ field: "(file)", problem, expected: proposalFieldForm("(file)") }],
    normalization: NO_NORMALIZATION, expectedParents,
  });
  if (!existsSync(path)) throw new PreflightRejection(`missing ${PROPOSAL_FILE}`, detail("is missing"));
  try {
    return JSON.parse(readFileSync(path, "utf8"));
  } catch (error) {
    const reason = error instanceof Error ? error.message : String(error);
    throw new PreflightRejection(`invalid ${PROPOSAL_FILE}: ${reason}`, detail(`is not valid JSON (${reason})`));
  }
}

/** What the proposal has to agree with. The loop already holds the parent and reads neither the
 *  source header nor `proposal.json` to choose it, so requiring them to agree byte-for-byte would
 *  relocate the rejection the parent-count waiver exists to remove: an agent that
 *  cites its parent in `proposal.json` and forgets the source header would fail here instead. A
 *  SILENT side therefore agrees with anything; only two sides that both speak and name DIFFERENT
 *  nodes are a genuine contradiction, and that still rejects. */
function reconcileParentDeclaration(declared: readonly string[], raw: unknown): string[] {
  const proposedRaw = (raw as { parentSimulationIds?: unknown } | null)?.parentSimulationIds;
  const proposed = Array.isArray(proposedRaw)
    ? proposedRaw.filter((id): id is string => typeof id === "string") : [];
  if (declared.length === 0 || proposed.length === 0) return proposed;
  return declared.includes(proposed[0]!) ? proposed : [...declared];
}

/** `waiveProposal` (the check after the repair round): when `proposal.json` is the only artifact
 *  that fails, return the source without a proposal and the reason in `proposalWaived`, so the
 *  candidate is evaluated. Every check of the source runs first and still throws. */
function validateWorkbenchOutput(
  source: string | null,
  proposalPath: string,
  exposedObservationIds: Iterable<string>,
  stepMode: AnalysisContext["stepMode"],
  hatch: AdoptionHatch,
  waiveProposal = false,
): {
  source: string; proposal?: EvidenceProposal; adopted?: string;
  parentWaived?: { expected: "none" | "one"; received: number };
  proposalWaived?: { reason: string };
  normalization?: ProposalNormalization;
} {
  if (!source) throw new PreflightRejection("missing executable rollout source");
  // Read the header BEFORE the cap so the adoption verdict can see the declared parent. Pure
  // parsing; the checks below keep their order, so the same rejections fire.
  const declaredParents = parseParentDeclarations(source).ids;
  const adoption = adoptionVerdict(source, declaredParents, hatch);
  const bytes = Buffer.byteLength(source);
  if (bytes > WORKBENCH_SOURCE_BYTES && !adoption.exempt) {
    // With no `# ADOPT:` declaration, `reason` is `not_declared` and the message names only the cap.
    // The suffixes below only ever appear when
    // the candidate itself asked for the exemption and did not qualify — saying WHY is what stops a
    // refused hatch from reading as an ordinary over-length rejection.
    const why = adoption.reason === "not_loaded"
      ? ` — the declared \`# ADOPT: ${adoption.pkg}\` is not loaded by this source, so the ` +
        "library-adoption exemption does not apply"
      : adoption.reason === "spent"
        ? ` — this lineage has already spent its library-adoption increment, so \`# ADOPT: ` +
          `${adoption.pkg}\` earns no exemption here`
        : adoption.reason === "over_ceiling"
          ? ` — an adopting candidate is exempt only up to ${ADOPTION_SOURCE_BYTES} bytes`
          : "";
    throw new PreflightRejection(
      `candidate source is ${bytes} bytes; workbench preflight cap is ${WORKBENCH_SOURCE_BYTES} ` +
      "bytes because this iteration must make one bounded change" + why,
    );
  }
  // The `# PARENT:` contract is one comment line in the leading header of an otherwise complete
  // program (`extract.ts` parseParentDeclarations). Nothing about the implementation is at fault.
  //
  // The loop already holds the iteration's parent (the selection call's pick) and does not read the
  // header to choose one, so rejecting here would throw away a complete, executable program over a
  // header line — and the repair round's default is destructive, so re-asking deletes that program
  // too. A wrong count is waived and recorded, and the iteration reaches evaluation: an iteration is
  // wasted only when no new simulation was created, which is not this.
  const wants: "none" | "one" | null =
    stepMode === "v0" ? "none" : stepMode === "build" ? "one" : null;
  const declaredAsAsked = wants === null
    || (wants === "none" ? declaredParents.length === 0 : declaredParents.length === 1);
  const parentWaived = declaredAsAsked
    ? undefined
    : { expected: wants!, received: declaredParents.length };
  // `adopted` is set only when the exemption ACTUALLY FIRED — i.e. the source was over the cap and
  // the hatch carried it through. A declaration on a candidate that was under the cap anyway is a
  // legitimate adoption that needed no exemption, and must not be recorded as one.
  const exemptionFired = adoption.exempt && bytes > WORKBENCH_SOURCE_BYTES;
  const sourceFacts = {
    source,
    ...(exemptionFired ? { adopted: adoption.pkg } : {}),
    ...(parentWaived ? { parentWaived } : {}),
  };
  let normalization: ProposalNormalization | undefined;
  let proposal: EvidenceProposal;
  try {
    // Keys outside the contract are removed and an `expectedChanges` value that names one direction
    // is read as it; a file that already matches the schema is validated exactly as written.
    const normalized = normalizeProposal(readProposal(proposalPath, declaredParents));
    if (proposalNormalized(normalized.normalization)) normalization = normalized.normalization;
    const expectedParents = reconcileParentDeclaration(declaredParents, normalized.value);
    try {
      proposal = validateProposalEvidence(normalized.value, { exposedObservationIds, selectedParentIds: expectedParents });
    } catch (error) {
      // Parseable JSON that does not satisfy the contract (schema, an unexposed observation id, a
      // `parentSimulationIds` that disagrees with the source header).
      const described = describeProposalRejection(error);
      throw new PreflightRejection(described.message, {
        problems: described.problems, normalization: normalized.normalization, expectedParents,
      });
    }
  } catch (error) {
    if (!waiveProposal || !(error instanceof PreflightRejection)) throw error;
    return { ...sourceFacts, proposalWaived: { reason: error.message }, ...(normalization ? { normalization } : {}) };
  }
  return { ...sourceFacts, proposal, ...(normalization ? { normalization } : {}) };
}

/** Workdir paths for each rejectable artifact, in the fixed order the repair round removes them. */
function preflightArtifactPaths(workdir: string, solFile: string):
Record<PreflightArtifact, { path: string; label: string; recursive: boolean }> {
  return {
    source: { path: join(workdir, solFile), label: solFile, recursive: false },
    proposal: { path: join(workdir, PROPOSAL_FILE), label: PROPOSAL_FILE, recursive: false },
    candidateJson: { path: join(workdir, "candidate.json"), label: "candidate.json", recursive: false },
    capability: { path: join(workdir, "capability"), label: "capability/", recursive: true },
  };
}

function pngDimensions(bytes: Buffer): { width: number; height: number } | null {
  const signature = Buffer.from("89504e470d0a1a0a", "hex");
  if (
    bytes.length < 24 || !bytes.subarray(0, 8).equals(signature) ||
    bytes.readUInt32BE(8) !== 13 || bytes.subarray(12, 16).toString("ascii") !== "IHDR"
  ) return null;
  const width = bytes.readUInt32BE(16);
  const height = bytes.readUInt32BE(20);
  return width > 0 && height > 0 ? { width, height } : null;
}

export function buildSecretInventory(env: NodeJS.ProcessEnv, secretEnv: NodeJS.ProcessEnv = {}): Set<string> {
  return new Set([
    ...Object.keys(secretEnv),
    ...Object.keys(env).filter((name) => SECRET_NAME.test(name)),
  ]);
}

function resolveCommand(command: string, env: NodeJS.ProcessEnv): string | null {
  if (command.includes("/")) return existsSync(command) ? resolve(command) : null;
  for (const dir of (env.PATH ?? "").split(":")) {
    const path = join(dir || ".", command);
    try { accessSync(path, constants.X_OK); return resolve(path); } catch { /* keep looking */ }
  }
  return null;
}

function realpathOr(path: string): string {
  try { return realpathSync(path); } catch { return path; }
}

function fileDigest(path: string | null): string | null {
  if (!path) return null;
  try { return digest(readFileSync(path)); } catch { return null; }
}

function commandVersion(path: string, env: NodeJS.ProcessEnv,
  explicitSecretNames: ReadonlySet<string>): string | undefined {
  try {
    const probeEnv = { ...env };
    for (const name of new Set([...SECRET_ENV, ...explicitSecretNames])) delete probeEnv[name];
    const raw = execFileSync(path, ["--version"], {
      encoding: "utf8", timeout: 5_000, stdio: ["ignore", "pipe", "ignore"], env: probeEnv,
    });
    // Redact the complete output first. Capping first can retain a credential prefix that no longer
    // equals the inventoried value and therefore cannot be redacted.
    return (redactSecrets(raw, env, explicitSecretNames) ?? "").trim().slice(0, 300) || undefined;
  } catch { return undefined; }
}

/** The files a call runs, with digests: the adapter or command, the headless CLI the adapter runs
 *  (with the real path behind its `.bin` link), and the harness binary the headless CLI starts (with
 *  its version), plus the harness's configuration file. A custom command contributes only itself;
 *  the runtime manifest of its attempts can name more (`reconcileExecutionRuntime`). */
function executionComponents(resolvedCommand: string | null, target: AgentTarget, env: NodeJS.ProcessEnv,
  explicitSecretNames: ReadonlySet<string>): {
  components: ExecutionProvenance["components"];
  configFingerprints: ExecutionProvenance["configFingerprints"];
} {
  const components: ExecutionProvenance["components"] = [];
  const configFingerprints: ExecutionProvenance["configFingerprints"] = [];
  if (!resolvedCommand) return { components, configFingerprints };
  const wrapperHash = fileDigest(resolvedCommand);
  if (wrapperHash) components.push({ kind: "wrapper", path: resolvedCommand, sha256: wrapperHash });
  if (!target.harness) return { components, configFingerprints };
  if (target.headless) {
    const real = realpathOr(target.headless);
    const hash = fileDigest(real);
    if (hash) components.push({ kind: "wrapper_dependency", path: real, sha256: hash,
      version: commandVersion(target.headless, env, explicitSecretNames) });
  }
  const providerPath = harnessBinary(target.harness, env);
  if (providerPath && providerPath !== resolvedCommand) {
    const hash = fileDigest(providerPath);
    if (hash) components.push({ kind: "provider_cli", path: providerPath, sha256: hash,
      version: commandVersion(providerPath, env, explicitSecretNames) });
  }
  const configCandidates = target.harness === "codex"
    ? [{ kind: "codex", path: join(env.CODEX_HOME ?? join(env.HOME ?? "", ".codex"), "config.toml") }]
    : target.harness === "claude"
      ? [{ kind: "claude", path: join(env.CLAUDE_CONFIG_DIR ?? join(env.HOME ?? "", ".claude"), "settings.json") }]
      : target.harness === "sakana"
        ? [{ kind: "sakana", path: join(env.SAKANA_HOME ?? join(env.HOME ?? "", ".sakana"), "config.toml") }]
        : [];
  for (const c of configCandidates) {
    const hash = fileDigest(c.path);
    if (hash) configFingerprints.push({ ...c, sha256: hash });
  }
  return { components, configFingerprints };
}

const optionalString = (value: unknown): string | undefined =>
  typeof value === "string" && value.length > 0 ? value : undefined;

/** Harvest every wrapper retry. Fixed legacy names are used only when retry-numbered files are absent.
 * Wrapper facts are authoritative only when both framework-attempt and retry identities match.
 * `cap` defaults to the generation call's `capRetainedText`; the auxiliary calls pass their own. */
function readProviderAttempts(workdir: string, expectedAttemptId?: string,
  transform: (text: string) => string = (text) => text,
  cap: (text: string) => string = capRetainedText): ProviderAttemptArtifact[] {
  const files = readdirSync(workdir);
  const retryLogs = files.filter((f) => /^(codex|claude|headless)\.retry-\d{3}\.log$/.test(f)).sort();
  const logs = retryLogs.length > 0 ? retryLogs : files.filter((f) => /^(codex|claude|headless)\.log$/.test(f)).sort();
  return logs.map((name, index) => {
    const m = /^(codex|claude|headless)(?:\.retry-(\d{3}))?\.log$/.exec(name)!;
    const provider = m[1] as "codex" | "claude" | "headless";
    const retry = m[2] ? Number(m[2]) : index + 1;
    const log = readCapped(join(workdir, name), transform, cap);
    const stem = name.slice(0, -4);
    const rolloutName = `${stem}.rollout.jsonl`;
    const rolloutLog = readCapped(join(workdir, rolloutName), transform, cap) ??
      (retryLogs.length === 0 && provider === "codex" ? readCapped(join(workdir, ROLLOUT_LOG_NAME), transform, cap) : undefined);
    let wrapper: ProviderAttemptArtifact["wrapper"];
    let runtime: ProviderAttemptArtifact["runtime"];
    let resumeRequested: boolean | undefined;
    let resumed: boolean | undefined;
    let accountNamespace = "unknown";
    let manifestStatus: ProviderAttemptArtifact["manifestStatus"] = "missing";
    let manifestError: string | undefined;
    try {
      const raw = JSON.parse(readFileSync(join(workdir, `${stem}.meta.json`), "utf8")) as Record<string, unknown>;
      const identityValid = (!expectedAttemptId || raw.attemptId === expectedAttemptId) &&
        typeof raw.retry === "number" && Number.isInteger(raw.retry) && raw.retry === retry;
      const started = raw.startedAtEpoch;
      const ended = raw.endedAtEpoch;
      const duration = raw.durationSeconds;
      const timeout = raw.timeoutSeconds;
      const exitCode = raw.exitCode;
      const fieldsValid = [started, ended, duration, timeout, exitCode]
        .every((value) => typeof value === "number" && Number.isFinite(value)) &&
        Number(started) >= 0 && Number(ended) >= Number(started) && Number(duration) >= 0 &&
        Number(timeout) > 0 && Number.isInteger(exitCode) &&
        typeof raw.timedOut === "boolean" && typeof raw.stalled === "boolean" &&
        typeof raw.outcome === "string" && raw.outcome.length > 0 && raw.outcome.length <= 64;
      if (identityValid && fieldsValid) {
        manifestStatus = "verified";
        wrapper = {
          startedAtEpoch: Number(raw.startedAtEpoch), endedAtEpoch: Number(raw.endedAtEpoch),
          durationSeconds: Number(raw.durationSeconds), timeoutSeconds: Number(raw.timeoutSeconds),
          timedOut: Boolean(raw.timedOut), stalled: Boolean(raw.stalled), exitCode: Number(raw.exitCode),
          outcome: typeof raw.outcome === "string" ? raw.outcome : "unknown",
        };
        resumeRequested = typeof raw.resumeRequested === "boolean" ? raw.resumeRequested : undefined;
        resumed = typeof raw.resumed === "boolean" ? raw.resumed : undefined;
        accountNamespace = optionalString(raw.accountNamespace) ?? "unknown";
        const rr = raw.runtime && typeof raw.runtime === "object" && !Array.isArray(raw.runtime)
          ? raw.runtime as Record<string, unknown> : null;
        if (rr) runtime = {
          providerBinary: optionalString(rr.providerBinary), providerHome: optionalString(rr.providerHome),
          configPath: optionalString(rr.configPath), profileConfigPath: optionalString(rr.profileConfigPath),
          commonScriptPath: optionalString(rr.commonScriptPath), profile: optionalString(rr.profile),
          model: optionalString(rr.model),
        };
      } else {
        manifestStatus = "invalid";
        manifestError = identityValid ? "invalid bounded outcome fields" : "attemptId/retry mismatch";
      }
    } catch (cause) {
      if (existsSync(join(workdir, `${stem}.meta.json`))) {
        manifestStatus = "invalid";
        manifestError = cause instanceof Error ? cause.message : "invalid manifest";
      }
    }
    const metadata = `${log ?? ""}\n${rolloutLog ?? ""}`;
    const sessionId = /"(?:thread_id|session_id)"\s*:\s*"([0-9a-f-]{16,})"/i.exec(metadata)?.[1];
    const model = /"model"\s*:\s*"([^"]+)"/i.exec(metadata)?.[1];
    const reasoningEffort = /"(?:reasoning_effort|model_reasoning_effort)"\s*:\s*"([^"]+)"/i.exec(metadata)?.[1];
    const modelRevision = /"model_revision"\s*:\s*"([^"]+)"/i.exec(metadata)?.[1];
    const cliVersion = /"(?:cli_version|client_version)"\s*:\s*"([^"]+)"/i.exec(metadata)?.[1];
    const providerName = /"(?:provider|provider_name)"\s*:\s*"([^"]+)"/i.exec(metadata)?.[1];
    return { retry, provider, sessionId, model, reasoningEffort, modelRevision, cliVersion,
      providerName, resumeRequested, resumed, accountNamespace, manifestStatus, manifestError,
      runtime, wrapper, log, rolloutLog,
      tokens: rolloutLog ? parseRolloutTokens(rolloutLog) : (log ? parseAgentToolLog(log).tokens : null) };
  });
}

function reconcileExecutionRuntime(provenance: ExecutionProvenance, attempts: ProviderAttemptArtifact[],
  env: NodeJS.ProcessEnv, explicitSecretNames: ReadonlySet<string>): ExecutionProvenance {
  const runtime = attempts.find((a) => a.manifestStatus === "verified" && a.runtime)?.runtime;
  if (!runtime) return provenance;
  const components = provenance.components.filter((c) => c.kind === "wrapper");
  if (runtime.commonScriptPath) {
    const hash = fileDigest(runtime.commonScriptPath);
    if (hash) components.push({ kind: "wrapper_dependency", path: resolve(runtime.commonScriptPath), sha256: hash });
  }
  if (runtime.providerBinary) {
    const path = resolve(runtime.providerBinary);
    const hash = fileDigest(path);
    if (hash) components.push({ kind: "provider_cli", path, sha256: hash,
      version: commandVersion(path, env, explicitSecretNames) });
  }
  const configFingerprints: ExecutionProvenance["configFingerprints"] = [];
  for (const [kind, path] of [["provider", runtime.configPath], ["provider-profile", runtime.profileConfigPath]] as const) {
    if (!path) continue;
    const hash = fileDigest(path);
    if (hash) configFingerprints.push({ kind, path: resolve(path), sha256: hash });
  }
  return { ...provenance, components, configFingerprints };
}

function sanitizeProviderAttempts(attempts: ProviderAttemptArtifact[], env: NodeJS.ProcessEnv,
  explicitSecretNames: ReadonlySet<string>, surface: (text: string) => string = (text) => text): ProviderAttemptArtifact[] {
  const clean = (text: string | undefined): string | undefined => {
    const redacted = redactSecrets(text, env, explicitSecretNames);
    return redacted === undefined ? undefined : surface(redacted);
  };
  return attempts.map((a) => ({
    ...a,
    sessionId: clean(a.sessionId), model: clean(a.model), reasoningEffort: clean(a.reasoningEffort),
    modelRevision: clean(a.modelRevision), cliVersion: clean(a.cliVersion), providerName: clean(a.providerName),
    accountNamespace: clean(a.accountNamespace) ?? "unknown", manifestError: clean(a.manifestError),
    runtime: a.runtime ? Object.fromEntries(Object.entries(a.runtime).map(([key, value]) =>
      [key, clean(value)])) as ProviderAttemptArtifact["runtime"] : undefined,
    log: clean(a.log), rolloutLog: clean(a.rolloutLog),
  }));
}

/** Read every wrapper attempt one framework round left in the workdir, sanitized, each record
 *  through `transform` and `cap`. A wrapper that leaves a session copy without any log
 *  (`readProviderAttempts` enumerates attempts by their log) still has its session recorded, as one
 *  attempt with no manifest. Never throws: an unreadable workdir is a round with no attempts. */
export function harvestProviderRound(workdir: string, expectedAttemptId: string | undefined,
  transform: (text: string) => string, cap: (text: string) => string, env: NodeJS.ProcessEnv,
  explicitSecretNames: ReadonlySet<string>): ProviderAttemptArtifact[] {
  let found: ProviderAttemptArtifact[] = [];
  try {
    found = sanitizeProviderAttempts(
      readProviderAttempts(workdir, expectedAttemptId, transform, cap), env, explicitSecretNames);
  } catch { found = []; }
  if (found.length === 0) {
    const log = readAgentLog(workdir, transform, cap);
    const rolloutLog = readAgentRolloutLog(workdir, transform, cap);
    if (log !== undefined || rolloutLog !== undefined) {
      found = [{ retry: 1, provider: "codex", accountNamespace: "unknown", manifestStatus: "missing",
        ...(log !== undefined ? { log } : {}), ...(rolloutLog !== undefined ? { rolloutLog } : {}) }];
    }
  }
  return found;
}

/** Write the call's KB copy into `<binDir>/kb/` (removed with the shim's directory). Every call with
 *  the shim reads such a copy (`agentKbView.ts`). On failure (no KB file, or the copy could not be
 *  written) the run log gets a line naming the call kind and the cause, and the cause is returned
 *  for the attempt record (`ExecutionProvenance.kbCopyFailure`); the KB stays hidden and the call's
 *  `autosim` reads fail, so nothing is exposed. */
export function makeAgentKbView(
  kbPath: string,
  binDir: string,
  call: string,
  opts: { minimalMetrics?: boolean } = {},
):
  { view: AgentKbView; failure: null } | { view: null; failure: string } {
  let failure: string;
  if (!existsSync(kbPath)) {
    failure = `no KB file at ${kbPath}`;
  } else {
    try {
      const view = createAgentKbView(kbPath, join(binDir, "kb"), { minimalMetrics: opts.minimalMetrics });
      if (view.filtered > 0) {
        process.stderr.write(`[kb-view] ${call}: the KB holds held-out values; the call's copy omits them ` +
          `(${view.filtered} simulation row(s) filtered)\n`);
      }
      return { view, failure: null };
    } catch (error) {
      failure = `could not write the KB copy: ${error instanceof Error ? error.message : String(error)}`;
    }
  }
  process.stderr.write(`[kb-view] ${call}: 🔴 ${failure}; this call runs without KB reads ` +
    "(AUTOSIM_INTERNAL_KB names no file, and the run's KB stays hidden from it)\n");
  return { view: null, failure };
}

/** Copy the notes a call wrote into its filtered KB copy back to the run's KB. Best effort. */
function mergeViewNotes(view: AgentKbView, kbPath: string, call: string): void {
  try {
    const ids = mergeAgentKbNotes(view, kbPath);
    if (ids.length > 0) process.stderr.write(`[kb-view] ${call}: applied notes for ${ids.join(", ")}\n`);
  } catch (error) {
    process.stderr.write(`[kb-view] ${call}: 🔴 could not apply the call's notes to the KB ` +
      `(${error instanceof Error ? error.message : String(error)})\n`);
  }
}

/** The provider files a wrapper leaves in the workdir: numbered attempt files and the fixed-name
 *  compatibility copies (`codex.log` symlink, `codex.rollout.jsonl`). */
const PROVIDER_FILE = /^(codex|claude|headless)\.(retry-\d{3}\..+|log|rollout\.jsonl)$/;

/** Remove a harvested round's provider files, so the next round's wrapper (which numbers its
 *  attempts from `retry-001` again) cannot leave an earlier round's higher-numbered attempts beside
 *  its own. The wrappers never read these files back; nothing else in the workdir is touched. */
export function clearProviderFiles(workdir: string): void {
  let names: string[] = [];
  try { names = readdirSync(workdir); } catch { return; }
  for (const name of names) {
    if (PROVIDER_FILE.test(name)) rmSync(join(workdir, name), { force: true });
  }
}

/** Count the wrapper attempts of every round. */
export function summarizeProviderRounds(rounds: readonly ProviderRound[]): WrapperAttemptCounts {
  const out: WrapperAttemptCounts = {
    rounds: rounds.length, attempts: 0, served: 0, stalled: 0, timedOut: 0, rejected: 0,
    unverified: 0, outcomes: {},
  };
  for (const r of rounds) {
    for (const a of r.attempts) {
      out.attempts += 1;
      const w = a.manifestStatus === "verified" ? a.wrapper : undefined;
      if (!w) { out.unverified += 1; continue; }
      out.outcomes[w.outcome] = (out.outcomes[w.outcome] ?? 0) + 1;
      if (w.outcome === "solution") out.served += 1;
      else if (w.stalled) out.stalled += 1;
      else if (w.timedOut) out.timedOut += 1;
      else out.rejected += 1;
    }
  }
  return out;
}

function providerTokenUsage(attempts: ProviderAttemptArtifact[]): import("./tokens.js").TokenUsage | null {
  const withTokens = attempts.filter((a) => a.tokens);
  if (withTokens.length === 0) return null;
  return withTokens.reduce((sum, a) => ({
    inputTokens: (sum.inputTokens ?? 0) + (a.tokens?.inputTokens ?? 0),
    outputTokens: (sum.outputTokens ?? 0) + (a.tokens?.outputTokens ?? 0),
    totalTokens: (sum.totalTokens ?? 0) + (a.tokens?.totalTokens ?? 0),
  }), { inputTokens: 0, outputTokens: 0, totalTokens: 0 } as import("./tokens.js").TokenUsage);
}

/** Characters of the wrapper's stderr kept (the tail), for the record of a failed auxiliary call. */
export const STDERR_TAIL_CHARS = 8000;

export interface SpawnResult {
  stdout: string;
  provenance: ExecutionProvenance;
  /** The last `STDERR_TAIL_CHARS` characters of the wrapper's stderr, unredacted: the caller redacts it
   *  and writes it only for a failed call. Never part of the provenance or the trace. */
  stderrTail?: string;
}

/** Print the provider command line each wrapper attempt recorded (`<stem>.retry-NNN.argv`) into the
 *  log under `--verbose`, one line per attempt, so what every call ran with is readable from the log
 *  alone. The record carries no prompt and no credential: the wrapper writes flags and the profile
 *  name. */
function logProviderArgv(workdir: string, call: string): void {
  let names: string[];
  try { names = readdirSync(workdir).filter((n) => /\.retry-\d{3}\.argv$/.test(n)).sort(); } catch { return; }
  for (const name of names) {
    try {
      const line = readFileSync(join(workdir, name), "utf8").trim().split("\n")[0] ?? "";
      verboseLog(`[provider-argv] call=${call} ${name.replace(/\.argv$/, "")}: ${line}\n`);
    } catch { /* best effort */ }
  }
}

export function spawnProvenancedCommand(opts: {
  agent: string;
  cwd: string;
  prompt: string;
  env: NodeJS.ProcessEnv;
  explicitSecretNames: ReadonlySet<string>;
  timeoutMs: number;
  sandbox: boolean;
  /** The run bundle directory, so the spawn can blank its per-attempt artifacts and its KB files. */
  bundleDir?: string;
  readOnlyMounts?: readonly ReadOnlyMount[];
}): Promise<SpawnResult> {
  const { agent, cwd, prompt, explicitSecretNames, timeoutMs } = opts;
  // The agent spec names a shipped adapter (with the model and effort it is given in its
  // environment) or the user's own command (`src/agents/spec.ts`).
  const target = agentTarget(agent, opts.env);
  const env = targetEnv(target, opts.env);
  const resolvedCommand = resolveCommand(target.command, env);
  const wrapped = wrapAgentCommand(target.command, cwd, opts.sandbox, opts.bundleDir,
    // The wrapper's real location must stay reachable when it lives in a blanked tree (an install's
    // own bin directory, or a symlink into one).
    env, resolvedCommand ? dirname(realpathOr(resolvedCommand)) : undefined, opts.readOnlyMounts ?? []);
  const resolved = executionComponents(resolvedCommand, target, env, explicitSecretNames);
  const startedMs = Date.now();
  const startedAt = new Date(startedMs).toISOString();
  return new Promise((resolveP) => {
    let settled = false;
    let stderrTail = "";
    const finish = (stdout: string, exitCode: number | null, signal: NodeJS.Signals | null,
      timedOut: boolean, failure: string | null) => {
      if (settled) return;
      settled = true;
      const endedMs = Date.now();
      resolveP({ stdout, stderrTail, provenance: {
        schemaVersion: 2, logicalCommand: agent, resolvedCommand,
        resolvedCommandSha256: fileDigest(resolvedCommand), launchedCommand: wrapped.command,
        sandbox: {
          requested: opts.sandbox, actual: wrapped.sandboxed, reason: wrapped.reason,
          ...(wrapped.isolation ? { isolation: {
            mode: wrapped.isolation.mode, hidden: wrapped.isolation.hidden,
            restored: wrapped.isolation.restored,
          } } : {}),
        },
        timeoutMs, startedAt, endedAt: new Date(endedMs).toISOString(), durationMs: endedMs - startedMs,
        exitCode, signal, timedOut, failure, ...resolved,
        environment: {
          policy: "agent-v1", forwardedNames: Object.keys(env).sort(),
          secretNames: secretNames(env, explicitSecretNames),
        },
      } });
    };
    // Its own process group, so the time-out ends the wrapper's children too (`agentProcess.ts`).
    const child = spawn(wrapped.command, wrapped.args, { cwd, stdio: ["pipe", "pipe", "pipe"], env, detached: true });
    trackAgent(child);
    let stdout = "";
    let didTimeout = false;
    const timer = setTimeout(() => { didTimeout = true; timeOutAgent(child); }, timeoutMs);
    child.stdout.on("data", (d) => (stdout += d.toString()));
    // Only a bounded tail, returned to the caller, which redacts it and keeps it for a failed call only.
    child.stderr.on("data", (d) => { stderrTail = (stderrTail + d.toString()).slice(-STDERR_TAIL_CHARS); });
    child.on("error", (err) => {
      clearTimeout(timer);
      finish(stdout, null, null, false, `agent '${agent}' spawn failed: ${err.message}`);
    });
    child.on("close", (code, signal) => {
      clearTimeout(timer);
      logProviderArgv(cwd, env.AUTOSIM_INTERNAL_AGENT_CALL ?? "generation");
      const failure = didTimeout ? `agent '${agent}' timed out after ${timeoutMs}ms (the call budget ` +
        `${BUDGET_VARIABLE}${env.AUTOSIM_AGENT_BUDGET_SECONDS ? `=${env.AUTOSIM_AGENT_BUDGET_SECONDS}` : " (default)"} plus ` +
        `${CALL_TIMEOUT_MARGIN_S} s; raise ${BUDGET_VARIABLE} to give each agent call more time)`
        : code === 0 ? null : `agent '${agent}' exited ${code}`;
      finish(stdout, code, signal, didTimeout, failure);
    });
    child.stdin.on("error", () => {});
    try { child.stdin.write(prompt); child.stdin.end(); } catch { /* close/error reports failure */ }
  });
}

/** Strip fluid-dynamics, spectral, temporal-variation, and correlation diagnostics from an
 *  automatic observation profile when `--metrics-feedback minimal` is active. Basic shape,
 *  field names/ranges/scales, dt, and scalar counts remain so the program contract is clear. */
export function sanitizeObservationProfileForMinimal(profile: ObservationResponse): ObservationResponse {
  const m = (profile.measurements ?? {}) as Record<string, unknown>;
  const rawFields = Array.isArray(m.fields) ? m.fields : [];
  const fields = rawFields.map((entry) => {
    if (!entry || typeof entry !== "object") return entry;
    const f = entry as Record<string, unknown>;
    return {
      ...(f.index !== undefined ? { index: f.index } : {}),
      ...(f.name !== undefined ? { name: f.name } : {}),
      ...(f.role !== undefined ? { role: f.role } : {}),
      ...(f.range !== undefined ? { range: f.range } : {}),
      ...(f.scale !== undefined ? { scale: f.scale } : {}),
    };
  });
  const kept: Record<string, unknown> = {};
  for (const key of ["dimensions", "dt", "scalars", "visual"]) {
    if (m[key] !== undefined) kept[key] = m[key];
  }
  kept.fields = fields;
  const dims = (m.dimensions ?? {}) as { spatialShape?: unknown; fieldCount?: unknown };
  const shapeText = Array.isArray(dims.spatialShape) ? `[${dims.spatialShape.join(", ")}]` : "unknown shape";
  const countText = typeof dims.fieldCount === "number" ? `${dims.fieldCount} fields` : `${fields.length} fields`;
  return {
    ...profile,
    summary: `Minimal profile: ${countText} on grid ${shapeText} (specialized diagnostics withheld).`,
    measurements: kept,
  };
}

export class AgentAnalysis implements AnalysisMethod {
  readonly name = "agent";
  /** The call the observation proxy serves (set per run, read by `spawnAgent`). */
  private observeProxyTarget: { datasetId: string; kbPath: string } | undefined;
  private readonly observationProfiles = new Map<string, Promise<ObservationResponse>>();
  private readonly observationVisuals = new Map<string, Buffer>();
  private readonly observationVideos = new Map<string, { name: string; bytes: Buffer }>();
  constructor(private readonly opts: AgentOptions = {}) {}

  get workbench(): boolean {
    return this.opts.observationTools === true;
  }

  async run(ctx: AnalysisContext): Promise<AnalysisResult> {
    const observationTools = this.opts.observationTools === true;
    const attemptId = ctx.attemptId ?? randomUUID();
    const realDatasetId = ctx.visionDatasetId ?? ctx.datasetId;
    // The agent spec may hold `/`, `:` and `@` (a command path, a model and an effort), which a
    // directory name must not carry: the name keeps the spec's letters, digits, `.`, `_` and `-`.
    const workdir = mkdtempSync(join(agentScratchDir(), `autosim-${ctx.agent.replace(/[^A-Za-z0-9._-]+/g, "_").slice(-60)}-`));
    // The observation proxy answers the agent's own observe calls outside its namespace (a call with
    // the KB shim only).
    const proxyMode = this.opts.observeProxy ?? DEFAULT_OBSERVE_PROXY;
    const observeProxy = observationTools && Boolean(this.opts.kbPath)
      && (proxyMode === "on" || (proxyMode === "auto" && !agentObserveReadsData(this.opts.sandbox)));
    this.observeProxyTarget = observeProxy ? { datasetId: realDatasetId, kbPath: this.opts.kbPath! } : undefined;
    writeCapabilityInventory(
      workdir, (ctx.availableCapabilities ?? []).map((entry) => entry.bundle),
    );
    // The skill tree is delivered the same way the capability inventory is: 0444 files in the fresh
    // per-iteration workdir, which is the agent's cwd. Provenance records what actually landed, so a
    // partial write shows up as a changed hash instead of being papered over by the intent.
    // A `predict` problem gets no skill tree: its chapters describe the rollout contract, and the
    // prompt states the predict contract in full (`predictContract.ts`).
    const skillFiles: WrittenSkillFile[] | undefined = !ctx.predict
      ? writeAgentSkill(workdir, this.opts.agentSkill ?? renderAgentSkill({
        language: ctx.language ?? DEFAULT_SIMULATION_LANG, staticFields: ctx.staticFieldsEnabled === true, observe: observationTools,
        mc: "execution", pythonLibs: this.opts.availableLibs ?? [],
      }))
      : undefined;
    let observationProfile: ObservationResponse | undefined;
    let observationImage: string | undefined;
    let observationArtifact: ObservationArtifact | undefined;
    let candidateResidualImage: string | undefined;
    let residualArtifact: ResidualArtifact | undefined;
    let observationVideo: string | undefined;
    let candidateRolloutVideo: string | undefined;
    const exposedObservations: Observation[] = [];
    const minimalMetrics = this.opts.metricsFeedback === "minimal";
    const videoMedia = this.opts.analysisMedia === "video";
    const videoFps = this.opts.analysisMediaFps ?? 4;
    if (observationTools) {
      if (!this.opts.loadObservationProfile) {
        rmSync(workdir, { recursive: true, force: true });
        throw new Error("observe=on requires an observation profile provider");
      }
      let pending = this.observationProfiles.get(realDatasetId);
      if (!pending) {
        pending = this.opts.loadObservationProfile(realDatasetId, join(workdir, "dataset_observation.png"));
        this.observationProfiles.set(realDatasetId, pending);
      }
      try {
        observationProfile = await pending;
      } catch (error) {
        // A rejected promise must not poison a long-lived method instance; a later iteration may retry
        // after a transient data-plane failure. Successful/structured-failed responses remain cached.
        this.observationProfiles.delete(realDatasetId);
        rmSync(workdir, { recursive: true, force: true });
        throw error;
      }
      // The profile reads every layout the evaluator scores ([time, *spatial, field] with zero or
      // more spatial axes). A failed profile means the training data cannot be loaded or have another
      // layout, so the candidates could not be evaluated either; the run stops here, before the
      // first agent call spends tokens.
      if (observationProfile.status !== "complete" || observationProfile.applicability.status !== "valid") {
        rmSync(workdir, { recursive: true, force: true });
        throw new Error(
          `refused agent call for '${realDatasetId}': the automatic training-data profile is ` +
          `${observationProfile.status}/${observationProfile.applicability.status}: ` +
          `${observationProfile.summary || observationProfile.applicability.reason}`,
        );
      }
      const outName = "dataset_observation.png";
      const outPath = join(workdir, outName);
      if (ctx.predict) {
        // No visual card for paired examples: the profile JSON is the automatic observation.
      } else {
      if (existsSync(outPath)) {
        this.observationVisuals.set(realDatasetId, readFileSync(outPath));
      } else {
        const cached = this.observationVisuals.get(realDatasetId);
        if (cached) writeFileSync(outPath, cached);
      }
      if (!existsSync(outPath) || !observationProfile.artifactRefs.includes(outName)) {
        rmSync(workdir, { recursive: true, force: true });
        throw new Error(
          `refused agent call for '${realDatasetId}': automatic train-only visual artifact was not produced`,
        );
      }
      const bytes = readFileSync(outPath);
      const parsedVisual = VisualObservation.safeParse(observationProfile.measurements.visual);
      if (!parsedVisual.success) {
        rmSync(workdir, { recursive: true, force: true });
        throw new Error(
          `refused agent call for '${realDatasetId}': invalid visual observation schema`,
        );
      }
      const visual = parsedVisual.data;
      const dimensions = pngDimensions(bytes);
      if (
        bytes.length > 2 * 1024 * 1024 || !dimensions ||
        visual.mediaType !== "image/png" || visual.sha256 !== digest(bytes) || visual.bytes !== bytes.length ||
        !Number.isInteger(visual.width) || !Number.isInteger(visual.height) ||
        visual.width !== dimensions?.width || visual.height !== dimensions?.height ||
        dimensions.width > 1600 || dimensions.height > 1200
      ) {
        rmSync(workdir, { recursive: true, force: true });
        throw new Error(`refused agent call for '${realDatasetId}': invalid visual artifact metadata or bounds`);
      }
      observationImage = outName;
      observationArtifact = {
        name: outName, mediaType: "image/png", sha256: visual.sha256, bytes: bytes.length,
        width: dimensions.width, height: dimensions.height, dataBase64: bytes.toString("base64"),
      };
      if (ctx.candidateResidualTarget) {
        const rendered = await this.renderCandidateResidual(ctx, workdir);
        candidateResidualImage = rendered?.image;
        residualArtifact = rendered?.artifact;
        if (videoMedia) {
          candidateRolloutVideo = await this.renderCandidateRolloutVideo(ctx, workdir, videoFps, minimalMetrics);
        }
      }
      if (videoMedia && this.opts.loadObservationVideo) {
        observationVideo = await this.stageObservationVideo(realDatasetId, workdir, videoFps);
      }
      }
    }

    if (observationProfile && (observationArtifact || ctx.predict)) {
      const storedProfile = minimalMetrics
        ? sanitizeObservationProfileForMinimal(observationProfile)
        : observationProfile;
      const id = `${ctx.datasetId}-o-${digest(
        `${storedProfile.toolName}\0${storedProfile.toolVersion}\0${
          observationArtifact?.sha256 ?? digest(JSON.stringify(storedProfile.measurements))}`,
      ).slice(0, 16)}`;
      exposedObservations.push({
        id,
        datasetId: realDatasetId,
        simulationId: null,
        toolName: storedProfile.toolName,
        toolVersion: storedProfile.toolVersion,
        scope: "train",
        parameters: {},
        measurements: storedProfile.measurements,
        summary: storedProfile.summary,
        applicability: storedProfile.applicability,
        artifactRefs: observationArtifact ? [{
          path: `attempts/${attemptId}/observations/${observationArtifact.name}`,
          sha256: observationArtifact.sha256,
          mediaType: observationArtifact.mediaType,
          bytes: observationArtifact.bytes,
        }] : [],
        provenance: { ...storedProfile.provenance, attemptId },
        status: "complete",
        createdAt: new Date().toISOString(),
      });
    }
    if (residualArtifact) {
      const id = `${ctx.datasetId}-o-${digest(
        `${residualArtifact.toolVersion}\0${residualArtifact.sourceSimulationId}\0${residualArtifact.sha256}`,
      ).slice(0, 16)}`;
      exposedObservations.push({
        id,
        datasetId: realDatasetId,
        simulationId: residualArtifact.sourceSimulationId,
        toolName: "candidate_residual",
        toolVersion: residualArtifact.toolVersion,
        scope: "val_sanitized",
        parameters: {},
        measurements: {
          artifact: residualArtifact.name,
          sourceSimulationId: residualArtifact.sourceSimulationId,
        },
        summary: `Sanitized retained-rollout residual for ${residualArtifact.sourceSimulationId}.`,
        applicability: { status: "valid", reason: "exact evaluator-retained selection rollout" },
        artifactRefs: [{
          path: `attempts/${attemptId}/observations/${residualArtifact.name}`,
          sha256: residualArtifact.sha256,
          mediaType: residualArtifact.mediaType,
          bytes: residualArtifact.bytes,
        }],
        provenance: { attemptId, split: "val_sanitized" },
        status: "complete",
        createdAt: new Date().toISOString(),
      });
    }
    const exposedObservationIds = new Set([
      ...(ctx.observations ?? []).map((observation) => observation.id),
      ...exposedObservations.map((observation) => observation.id),
    ]);
    const trainWorkspace = this.opts.loadTrainWorkspace
      ? await this.opts.loadTrainWorkspace(realDatasetId)
      : null;
    const sandboxEnabled = this.opts.sandbox ?? process.env.AUTOSIM_AGENT_SANDBOX !== "none";
    const readOnlyMounts = attachTrainWorkspace(workdir, trainWorkspace, sandboxEnabled && bwrapAvailable());
    const candidateResidualSplit = ctx.candidateResidualTarget
      && basename(ctx.candidateResidualTarget.rolloutPath).startsWith("train-")
      ? "train" as const
      : "val" as const;
    const promptObservationProfile = observationProfile && minimalMetrics
      ? sanitizeObservationProfileForMinimal(observationProfile)
      : observationProfile;
    const builtPrompt = buildAgentPromptDetailed(ctx, {
      kbTools: Boolean(this.opts.kbPath),
      observationTools: observationTools,
      // Inside the agent sandbox the data roots are hidden, so the agent's own observe calls cannot
      // read the dataset; the prompt then lists no observe command (the framework profile stays).
      ...(observationTools && !observeProxy && !agentObserveReadsData(this.opts.sandbox) ? { agentObserve: false } : {}),
      observationProfile: promptObservationProfile,
      observationImage,
      candidateResidualImage,
      candidateResidualSplit,
      trainWorkspace,
      observationVideo,
      candidateRolloutVideo,
      minimalMetrics,
      includeParentNotes: videoMedia,
      automaticObservationIds: exposedObservations.map((observation) => observation.id),
      scoredFieldNames: scoredFieldNames(ctx.visionFieldNames ?? [], this.opts.nScoredFieldsFor?.(ctx.datasetId)),
      availableLibs: this.opts.availableLibs,
      juliaLibs: this.opts.juliaLibs,
    });
    let prompt = builtPrompt.text;
    const providerPrefix = builtPrompt.providerPrefix;
    // Variables named `AUTOSIM_INTERNAL_*` are set by AutoSim for its own child processes (the agent
    // call, its shim, the adapter); they are not user settings.
    // Give the agent the `autosim` KB tools: a shim on PATH and AUTOSIM_INTERNAL_KB naming a per-call copy of
    // the run's KB. In read_only mode the shim refuses the one curation verb, so the
    // agent can read but not annotate the KB.
    const env = buildAgentEnv({ ...this.opts.env, ...this.opts.secretEnv });
    const explicitSecretNames = buildSecretInventory(env, this.opts.secretEnv);
    env.AUTOSIM_INTERNAL_ATTEMPT_ID = attemptId;
    if (ctx.predict) env.AUTOSIM_INTERNAL_ENTRY_FUNCTION = ctx.predict.entry;
    const promptSecret = containsSecret(prompt, env, explicitSecretNames);
    if (promptSecret) {
      rmSync(workdir, { recursive: true, force: true });
      throw new Error(`refusing to send a prompt containing injected credential '${promptSecret}'`);
    }
    writeFileSync(join(workdir, "PROMPT.md"), prompt);
    let binDir: string | undefined;
    // The shim reads a per-call copy of the KB, with the held-out values removed when the KB holds
    // any (a later dataset of a multi-dataset run, a repeated dataset, `--previous-kb`). The
    // sandbox blanks the bundle's KB files in every agent namespace (`AGENT_KB_FILES`), so the agent
    // can neither read the unfiltered rows nor write the run's KB.
    let kbView: AgentKbView | undefined;
    let kbCopyFailure: string | null = null;
    if (this.opts.kbPath) {
      binDir = mkdtempSync(join(agentScratchDir(), "autosim-bin-"));
      const copy = makeAgentKbView(this.opts.kbPath, binDir, "generation", { minimalMetrics });
      kbView = copy.view ?? undefined;
      kbCopyFailure = copy.failure;
      const shim = join(binDir, "autosim");
      // ALLOWLIST, not a denylist — see analysis/shimGuard.ts for why. Observation is an
      // explicit run option: only observe=on
      // runs reach the execution or stored-observation verbs. Every call appends one TSV line
      // (epoch, agent, iteration, argv, call kind) to the bundle's tool_calls.log BEFORE the guard,
      // so refused calls are recorded too (`shimAuditLine`); the bundle aggregates them into per-run,
      // per-iteration and per-call-kind tool-call metrics (`src/loop/toolUsage.ts`).
      writeFileSync(shim, shimScript({
        mode: "read_write", callKind: "generation", observationTools,
        cliEntry: this.opts.cliEntry ?? CLI_ENTRY, toolLog: join(dirname(this.opts.kbPath), TOOL_CALLS_LOG),
      }));
      chmodSync(shim, 0o755);
      // Without a copy (no KB yet, or the copy failed) `AUTOSIM_INTERNAL_KB` names a file that does not exist,
      // so the shim's reads fail and the run's KB is never handed over.
      env.AUTOSIM_INTERNAL_KB = kbView?.path ?? join(binDir, "kb", "kb.sqlite");
      env.AUTOSIM_INTERNAL_AGENT_NAME = ctx.agent;
      env.AUTOSIM_INTERNAL_ITER = String(ctx.iteration);
      // `AUTOSIM_INTERNAL_DATASET_ID` is the workbench default `--dataset` of the observe commands.
      if (observationTools) env.AUTOSIM_INTERNAL_DATASET_ID = realDatasetId;
      if (observeProxy) env[OBSERVE_PROXY_ENV] = join(workdir, OBSERVE_PROXY_DIR);
      // Hard invariant: the shim runs in AGENT context, so any `autosim`
      // read it invokes (simulation show/best) must be filtered to train+val — test/ood NEVER agent-
      // visible. This marker flags that context; the human/reporting path (no marker) stays unfiltered.
      env.AUTOSIM_INTERNAL_AGENT_SHIM = "1";
      env.PATH = `${binDir}:${env.PATH ?? ""}`;
    }

    let spawned = await this.spawnAgent(ctx.agent, workdir, prompt, env, explicitSecretNames, readOnlyMounts);
    // Fail the RUN, not this turn: a missing provider credential is a configuration error that every
    // remaining iteration would repeat, producing a full run of empty candidates and wasted
    // compute time. Throwing here propagates out of runIteration — the loop
    // deliberately does not catch around the analysis call — so the first affected iteration is the
    // last. Names the variable; never its value.
    const precheck = parseCredentialPrecheck(spawned.stdout);
    if (precheck) {
      rmSync(workdir, { recursive: true, force: true });
      if (binDir) rmSync(binDir, { recursive: true, force: true });
      throw new AgentFailureError("generation", ctx.agent, {
        kind: "agentAuthentication",
        message: `its provider${precheck.provider ? ` '${precheck.provider}'` : ""}` +
          `${precheck.profile && precheck.profile !== "none" ? ` (profile '${precheck.profile}')` : ""}` +
          ` reads credentials from the environment variable ${precheck.variable}, which is not set in ` +
          "the agent environment; no prompt was answered",
        fix: `export ${precheck.variable} in the environment that starts autosim (list a name that is not a ` +
          "standard provider variable under secret_env in the application's agent.yaml), then continue the run",
      });
    }
    // An agent failure (authentication refused, the agent CLI missing or crashing) ends the call and
    // the run before a repair round: every later call would fail the same way (`agents/failure.ts`).
    const stopOnAgentFailure = (s: SpawnResult): void => {
      const redactText = (text: string): string => redactSecrets(text, env, explicitSecretNames) ?? "";
      const f = agentFailureOf({
        agent: ctx.agent, stdout: s.stdout, exitCode: s.provenance.exitCode,
        failure: s.provenance.failure, stderrTail: redactText(s.stderrTail ?? ""),
      });
      if (!f) return;
      if (!this.opts.keepWorkdir) {
        rmSync(workdir, { recursive: true, force: true });
        if (binDir) rmSync(binDir, { recursive: true, force: true });
      }
      throw new AgentFailureError("generation", ctx.agent, { ...f, message: redactText(f.message) });
    };
    stopOnAgentFailure(spawned);
    let rawStdout = spawned.stdout;
    let failure = spawned.provenance.failure ?? "";
    // Every framework round of this call is harvested on its own. The preflight repair round below
    // starts a new wrapper process in the same workdir, which numbers its attempts from `retry-001`
    // again and would overwrite this round's log and session copy.
    const providerRounds: ProviderRound[] = [];
    let currentRoundHarvested = false;
    const collectProviderRound = (): void => {
      providerRounds.push({
        round: providerRounds.length + 1,
        attempts: harvestProviderRound(workdir, attemptId,
          (text) => redactSecrets(text, env, explicitSecretNames) ?? "", capRetainedText, env,
          explicitSecretNames),
      });
      currentRoundHarvested = true;
    };

    // Prefer the solution file; fall back to a fenced block in stdout. The file name
    // + the fence/def token are language-specific (simulation.py/`def rollout` vs simulation.jl/
    // `function rollout`), sourced from the run's modelLang via ctx.language (absent: the run default).
    const lang = (ctx.language ?? DEFAULT_SIMULATION_LANG) === "julia" ? "julia" : "python";
    const solFile = lang === "julia" ? "simulation.jl" : SOLUTION_FILE;
    let source: string | null = null;
    const solPath = join(workdir, solFile);
    const proposalPath = join(workdir, PROPOSAL_FILE);
    let proposal: EvidenceProposal | undefined;
    let capabilityBundle: PackedCapabilityBundle | undefined;
    let usedCapabilities: PackedCapabilityBundle[] | undefined;
    let artifactChoice: CandidateArtifactChoice | undefined;
    let artifactChoiceInferred: boolean | undefined;
    const preflightRepairs: Array<{
      reason: string; originalCodeSha256: string | null; removed: string[];
    }> = [];
    const extractSource = (stdout: string): string | null => {
      // The entry function: `rollout`, or the one a `predict` problem declares (`predict` by default).
      const entry = ctx.predict?.entry ?? "rollout";
      const fileSource = !failure && existsSync(solPath)
        ? extractRollout(readFileSync(solPath, "utf8"), lang, entry)
        : null;
      return fileSource ?? (!failure ? extractRollout(stdout, lang, entry) : null);
    };
    const resolveAttemptArtifact = (stdout: string): void => {
      capabilityBundle = undefined;
      usedCapabilities = undefined;
      artifactChoice = undefined;
      artifactChoiceInferred = undefined;
      source = extractSource(stdout);
      // Preserve the pre-provenance semantics: a failed process can leave partial files/stdout, but
      // neither is eligible to become a candidate.
      if (failure) return;
      try {
        const resolved = resolveCandidateArtifact(workdir, {
          language: lang,
          hasInlineSource: source !== null,
          availableCapabilities: (ctx.availableCapabilities ?? []).map((entry) => entry.bundle),
        });
        artifactChoice = resolved.choice ?? undefined;
        artifactChoiceInferred = resolved.choiceInferred ? true : undefined;
        capabilityBundle = resolved.capabilityBundle ?? undefined;
        usedCapabilities = resolved.usedCapabilities.length ? resolved.usedCapabilities : undefined;
        if (resolved.entrypointSource !== null) source = resolved.entrypointSource;
        const candidateText = capabilityBundle
          ? `${JSON.stringify({
              manifest: capabilityBundle.manifest,
              instance: capabilityBundle.instance,
            })}\n${capabilityBundle.files
              .map((file) => Buffer.from(file.content, "base64").toString("utf8"))
              .join("\n")}`
          : source ?? "";
        const leakedSecret = containsSecret(candidateText, env, explicitSecretNames);
        if (leakedSecret) {
          source = null;
          capabilityBundle = undefined;
          usedCapabilities = undefined;
          failure = `${resolved.capabilityBundle ? "capability bundle" : "candidate"} contained ` +
            `injected credential '${leakedSecret}' and was rejected`;
        }
      } catch (error) {
        source = null;
        capabilityBundle = undefined;
        usedCapabilities = undefined;
        // Preserve a syntactically valid declared operation even when its artifact fails validation.
        // This lets experiment analysis distinguish e.g. a failed fork from an inline failure without
        // allowing the invalid implementation to reach numerical evaluation.
        {
          try {
            artifactChoice = readCandidateChoice(workdir);
          } catch {
            artifactChoice = undefined;
          }
        }
        failure = `candidate artifact preflight failed: ${
          error instanceof Error ? error.message : String(error)
        }`;
      }
    };
    resolveAttemptArtifact(rawStdout);
    // The library-adoption hatch: a once-per-lineage `# ADOPT: <Package>` increment is exempt from
    // the byte cap.
    const hatch: AdoptionHatch = { spentParents: ctx.adoptionSpentParents ?? new Set() };
    /** Set when the byte-cap exemption actually FIRED for this attempt (not merely declared). */
    let adoptedPackage: string | undefined;
    /** Set when preflight let a wrong parent count through instead of rejecting the candidate. */
    let parentDeclarationWaived: { expected: "none" | "one"; received: number } | undefined;
    /** Set when the repair round's `proposal.json` still failed and the candidate goes to evaluation
     *  without a proposal (every other check passed). */
    let proposalWaived: { reason: string } | undefined;
    /** What the last check of `proposal.json` removed or re-read before validating it. */
    let proposalNormalization: ProposalNormalization | undefined;
    if (observationTools) {
      let proposalDetail: ProposalRejectionDetail | undefined;
      let preflightError: string | null = failure || null;
      if (!preflightError) {
        try {
          const checked = validateWorkbenchOutput(
            source, proposalPath, exposedObservationIds, ctx.stepMode, hatch,
          );
          source = checked.source;
          proposal = checked.proposal;
          proposalNormalization = checked.normalization;
          if (checked.adopted) adoptedPackage = checked.adopted;
          parentDeclarationWaived = checked.parentWaived;
        } catch (error) {
          preflightError = error instanceof Error ? error.message : String(error);
          proposalDetail = error instanceof PreflightRejection ? error.proposalDetail : undefined;
          if (proposalDetail && proposalNormalized(proposalDetail.normalization)) {
            proposalNormalization = proposalDetail.normalization;
          }
        }
      }
      if (preflightError) {
        collectProviderRound();
        const round1Stopped = wrapperStopReason(providerRounds, env, "a program");
        const skipRepair = spawned.provenance.timedOut || (!source && round1Stopped !== null);
        if (skipRepair) {
          // A round that hit its timeout or wrapper stall without writing a program does not launch
          // a second full repair turn; keep the timeout or wrapper stop reason intact.
          source = null;
          capabilityBundle = undefined;
          usedCapabilities = undefined;
          failure = spawned.provenance.failure ?? "";
        } else {
          // Repair round: the whole artifact set is removed whatever the rejection was, and
          // the agent writes the program and its declaration again in one bounded turn.
          const artifacts = preflightArtifactPaths(workdir, solFile);
          const removed = PREFLIGHT_ARTIFACTS.filter((a) => existsSync(artifacts[a].path)).map((a) => artifacts[a].label);
          preflightRepairs.push({
            reason: preflightError,
            originalCodeSha256: source ? digest(source) : null,
            removed,
          });
          const artifactInstruction =
            "Rewrite `candidate.json`, its one matching implementation artifact, and `proposal.json` now.";
          const correctionPrompt = `${prompt}\n\n## Workbench preflight correction (one bounded retry)\n` +
            `The framework has NOT run numerical evaluation. Preflight rejected the first output: ` +
            `${preflightError}\n${artifactInstruction} Preserve the ` +
            `scientific hypothesis, make one bounded executable change, cite only observation ids exposed ` +
            `above, and stop. Do not merely explain the correction.\n` +
            // A rejected `proposal.json`: its failing fields, the keys removed, and a valid example.
            (proposalDetail ? proposalRepairText({
              problems: proposalDetail.problems,
              droppedKeys: proposalDetail.normalization.droppedKeys,
              example: exampleProposal({
                observationIds: [...new Set([
                  ...exposedObservations.map((observation) => observation.id),
                  ...(ctx.observations ?? []).map((observation) => observation.id),
                ])],
                parentIds: proposalDetail.expectedParents,
              }),
            }) : "");
          for (const artifact of PREFLIGHT_ARTIFACTS) {
            const { path, recursive } = artifacts[artifact];
            rmSync(path, recursive ? { recursive: true, force: true } : { force: true });
          }
          writeFileSync(join(workdir, "PROMPT_REPAIR.md"), correctionPrompt);
          env.AUTOSIM_INTERNAL_PREFLIGHT_REPAIR = "1";
          // Round 1's sessions were kept above; clear its provider files: the repair wrapper restarts
          // at `retry-001`, and the single-session fields below then describe the repair round alone.
          clearProviderFiles(workdir);
          currentRoundHarvested = false;
          const repaired = await this.spawnAgent(
            ctx.agent, workdir, correctionPrompt, env, explicitSecretNames, readOnlyMounts,
          );
          stopOnAgentFailure(repaired);
          rawStdout = `${rawStdout}\n\n--- PREFLIGHT REPAIR ---\n${repaired.stdout}`;
          spawned = repaired;
          failure = repaired.provenance.failure ?? "";
          prompt = correctionPrompt;
          resolveAttemptArtifact(repaired.stdout);
          proposalNormalization = undefined;
          try {
            if (failure) throw new Error(failure);
            // After the repair round a `proposal.json` that still fails is waived when it is the only
            // artifact at fault: the program passed every check, so the candidate is evaluated
            // without a proposal, and the iteration is not a failed call.
            const checked = validateWorkbenchOutput(
              source, proposalPath, exposedObservationIds, ctx.stepMode, hatch, true,
            );
            source = checked.source;
            proposal = checked.proposal;
            proposalWaived = checked.proposalWaived;
            proposalNormalization = checked.normalization;
            adoptedPackage = checked.adopted;
            parentDeclarationWaived = checked.parentWaived;
          } catch (error) {
            proposalWaived = undefined;
            source = null;
            capabilityBundle = undefined;
            usedCapabilities = undefined;
            const finalError = error instanceof Error ? error.message : String(error);
            failure = `workbench preflight failed after one repair: ${finalError}`;
          }
        }
      }
    }

    // Harvest the agent's own working log (the wrapper runs e.g. `codex exec … > codex.log`).
    // It holds the agent's non-autosim tool calls (shell/exec/file ops) — the transcript
    // (just the final code echoed on stdout) does not. The workdir is deleted next, so read
    // it now. Best-effort + size-capped (metadata head + cumulative-token tail; middle omitted).
    const redact = (text: string): string => redactSecrets(text, env, explicitSecretNames) ?? "";
    const stdout = redact(rawStdout);
    const agentLog = readAgentLog(workdir, redact);
    const agentRolloutLog = readAgentRolloutLog(workdir, redact);
    // What image feedback this attempt staged, and whether the agent's log names it. MUST run here:
    // the workdir is deleted a few lines below, and every image the prompt pointed at lives in it.
    //
    // Both staged images are also INSTRUCTED today — the prompt orders each to be opened "NOW,
    // before proposing code" (`prompt.ts` observationImage / candidateResidualImage) — so the two
    // lists currently coincide. `instructed` is recorded separately anyway, because
    // "staged and never named in the prompt" and "named and ignored" are different findings, and a
    // future artifact staged without an instruction must not pool silently into the second.
    const stagedImages = [observationImage, candidateResidualImage, observationVideo, candidateRolloutVideo]
      .filter((name): name is string => typeof name === "string" && name.length > 0);
    const imageFeedback = stagedImages.length
      ? collectImageFeedback(workdir, stagedImages, stagedImages, redact, RETAINED_TEXT_CAP)
      : undefined;
    if (!currentRoundHarvested) collectProviderRound();
    // The shim's `simulation note` (read_write only) wrote into the call's copy.
    if (kbView && this.opts.kbPath) mergeViewNotes(kbView, this.opts.kbPath, "generation");
    const rawProviderAttempts = readProviderAttempts(workdir, attemptId, redact);
    const providerAttempts = sanitizeProviderAttempts(rawProviderAttempts, env, explicitSecretNames);
    const reconciled = reconcileExecutionRuntime(
      spawned.provenance, providerAttempts, env, explicitSecretNames,
    );
    const executionProvenance = kbCopyFailure ? { ...reconciled, kbCopyFailure } : reconciled;

    if (!this.opts.keepWorkdir) {
      rmSync(workdir, { recursive: true, force: true });
      if (binDir) rmSync(binDir, { recursive: true, force: true });
    }

    const ok = source !== null && source.length > 0;
    // A call that ended without a program because the wrapper stopped its last attempt (stall or
    // attempt cap) names that cause and the budget variable first.
    const stopped = ok ? null : wrapperStopReason(providerRounds, env, "a program");
    if (stopped) failure = failure ? `${stopped}; ${failure}` : stopped;
    // "The provider was never reached" is a different fact from "the agent produced nothing", and
    // conflating them makes a run retry a deterministic exec failure on every iteration: name it
    // in the failure that reaches the trace, the dead-end record, and the job log. The wording is
    // deliberately stable — the loop's stall guard keys on message equality.
    if (!ok && (parseExecFailed(rawStdout) !== null || providerNeverReached(providerAttempts))) {
      const neverReached = "provider CLI was never executed (the wrapper's spawn failed before " +
        "any provider process started; not a statement about the agent or its candidate)";
      failure = failure ? `${failure}; ${neverReached}` : neverReached;
    }
    // Recover only what the agent DECLARED. The loop owns the parent choice and its fallback, which
    // also keeps the trace's `declaredParents` truthful.
    const declared = ok ? parseParentDeclarations(source!).ids : [];
    const parentIds = declared;
    // The declaration as the candidate actually carries it — read back from the surviving source, so
    // a repaired attempt reports its FINAL header rather than the rejected one.
    const adoptionDeclared = ok ? parseAdoptDeclaration(source!).pkg : null;
    return {
      candidate: {
        attemptId,
        // A bare runCode of "" makes the data plane report ran=false → rejected.
        tags: ["agent", ctx.agent],
        runCode: ok ? source! : "",
        language: lang, // reflects the run's modelLang (python default / julia)
        capabilityBundle,
        usedCapabilities,
        artifactChoice,
        artifactChoiceInferred,
        notes: ok
          ? `${ctx.agent} wrote a candidate${
            artifactChoiceInferred ? " (inline operation inferred; no candidate.json)" : ""}`
          : `${ctx.agent} produced no candidate${failure ? `: ${failure}` : ""}`,
        // Agentic trace: the raw transcript (for detailed analysis) + parsed token usage.
        transcript: stdout || undefined,
        agentLog,
        agentRolloutLog,
        imageFeedback,
        prompt,
        promptProvenance: {
          sha256: digest(prompt),
          bytes: Buffer.byteLength(prompt),
          providerPrefixSha256: digest(providerPrefix),
          providerPrefixBytes: Buffer.byteLength(providerPrefix),
          ...(skillFiles ? { skill: {
            contentSha256: skillContentSha256(skillFiles),
            bytes: skillFiles.reduce((n, f) => n + f.bytes, 0),
            files: skillFiles,
          } } : {}),
          ...(observationArtifact ? { observationArtifacts: [{
            name: observationArtifact.name, sha256: observationArtifact.sha256, bytes: observationArtifact.bytes,
          }] } : {}),
          ...(residualArtifact ? { residualArtifacts: [{
            name: residualArtifact.name, sha256: residualArtifact.sha256, bytes: residualArtifact.bytes,
            sourceSimulationId: residualArtifact.sourceSimulationId,
          }] } : {}),
        },
        executionProvenance,
        providerAttempts,
        providerRounds,
        wrapperAttempts: summarizeProviderRounds(providerRounds),
        tokens: providerTokenUsage(providerAttempts) ?? parseAgentUsage(stdout),
        observationArtifact,
        residualArtifact,
        proposal,
        exposedObservations,
        preflightRepairs,
        ...(parentDeclarationWaived ? { parentDeclarationWaived } : {}),
        ...(proposalWaived ? { proposalWaived } : {}),
        ...(proposalNormalization ? { proposalNormalization } : {}),
        // Library adoption. Recorded on the ATTEMPT (and thence in `trace.jsonl`) whenever the
        // candidate declared `# ADOPT:`, with `capExempt` saying whether the byte-cap exemption
        // actually fired — a declaration under the cap is a legitimate adoption that simply needed
        // no exemption. Undefined when the candidate declared no package.
        ...(adoptionDeclared ? { libraryAdoption: {
          package: adoptionDeclared, capExempt: adoptedPackage !== undefined,
        } } : {}),
      },
      comparedSimulationIds: parentIds,
      findings: ok
        ? `${ctx.agent} proposed a simulation${parentIds.length ? ` built on ${parentIds.join(", ")}` : ""}`
        : `${ctx.agent} failed to produce a simulation${failure ? `: ${failure}` : ""}`,
      parents: parentIds.map((id) => ({ id })),
    };
  }

  /** Render exact evaluator-retained candidate feedback. Returns the PNG basename + artifact, or
   * undefined (no target / render failed or unverifiable → degrade to text). Best-effort: a render
   * failure must never abort the iteration — a candidate that goes non-finite at step 0 is a scored
   * outcome whose retained artifact simply has no two aligned frames to draw. A panel that cannot be
   * verified is still withheld, and DELETED rather than left unreferenced, because the workdir is the
   * agent's cwd; the degrade is logged, never silent. */
  private async renderCandidateResidual(
    ctx: AnalysisContext, workdir: string,
  ): Promise<{ image: string; artifact: ResidualArtifact } | undefined> {
    const target = ctx.candidateResidualTarget;
    if (!target) return undefined;
    const outName = "candidate_residual.png";
    const outPath = join(workdir, outName);
    try {
      const result = await renderCandidatePanel({
        artifactPath: target.rolloutPath,
        outPath,
        datasetLabel: ctx.datasetId,
        simulationLabel: target.id,
        fieldNames: ctx.visionFieldNames,
      });
      if (!result.ok || !existsSync(outPath)) {
        throw new Error(`exact candidate residual failed for '${target.id}': ${result.message}`);
      }
      const bytes = readFileSync(outPath);
      const dimensions = pngDimensions(bytes);
      if (
        !dimensions || bytes.length > 2 * 1024 * 1024 || dimensions.width > 1600 || dimensions.height > 1200 ||
        result.mediaType !== "image/png" || result.sha256 !== digest(bytes) || result.bytes !== bytes.length ||
        result.width !== dimensions.width || result.height !== dimensions.height ||
        result.toolVersion !== "candidate-residual-visual/2" ||
        result.source !== "exact scored selection-rollout replay" || result.simulationId !== target.id
      ) {
        throw new Error(`exact candidate residual metadata mismatch for '${target.id}'`);
      }
      console.error(`[observe] rendered exact candidate residual for ${target.id} → ${outName}`);
      return {
        image: outName,
        artifact: {
          name: outName, mediaType: "image/png", sha256: result.sha256, bytes: bytes.length,
          width: dimensions.width, height: dimensions.height, sourceSimulationId: target.id,
          toolVersion: result.toolVersion, dataBase64: bytes.toString("base64"),
        },
      };
    } catch (e) {
      rmSync(outPath, { force: true });
      console.error(`[observe] candidate residual render failed (degrading to text): ${(e as Error).message}`);
      return undefined;
    }
  }

  /** Stage train-only dataset observation video (cached across iterations). Best-effort. */
  private async stageObservationVideo(datasetId: string, workdir: string, fps: number): Promise<string | undefined> {
    try {
      const cached = this.observationVideos.get(datasetId);
      if (cached) {
        writeFileSync(join(workdir, cached.name), cached.bytes);
        return cached.name;
      }
      const target = join(workdir, "dataset_observation.mp4");
      const produced = await this.opts.loadObservationVideo!(datasetId, target, fps);
      if (!produced || !existsSync(produced)) return undefined;
      const name = basename(produced);
      this.observationVideos.set(datasetId, { name, bytes: readFileSync(produced) });
      return name;
    } catch (e) {
      console.error(`[observe] dataset video render failed (continuing without video): ${(e as Error).message}`);
      return undefined;
    }
  }

  /** Replay the last admitted candidate's scored rollout as a comparison video. Best-effort. */
  private async renderCandidateRolloutVideo(
    ctx: AnalysisContext,
    workdir: string,
    fps: number,
    hideRmseCurve: boolean,
  ): Promise<string | undefined> {
    const target = ctx.candidateResidualTarget;
    if (!target || !existsSync(target.rolloutPath)) return undefined;
    const requested = join(workdir, "candidate_rollout.mp4");
    try {
      const res = await renderAnimation({
        datasetId: ctx.datasetId,
        runCode: "",
        simulationId: target.id,
        replayArtifact: target.rolloutPath,
        outPath: requested,
        fps,
        maxSamples: 1,
        fieldNames: ctx.visionFieldNames,
        hideRmseCurve,
      });
      const first = res.paths?.[0] ?? res.path;
      if (!res.ok || !first || !existsSync(first)) return undefined;
      const ext = first.endsWith(".gif") ? ".gif" : ".mp4";
      const finalName = `candidate_rollout${ext}`;
      const finalPath = join(workdir, finalName);
      if (first !== finalPath) renameSync(first, finalPath);
      return finalName;
    } catch (e) {
      console.error(`[observe] candidate rollout video failed (continuing without video): ${(e as Error).message}`);
      return undefined;
    }
  }

  /** The bundle directory the agent's sandbox restores: the directory the KB sits in. */
  private callBundleDir(): string | undefined {
    return this.opts.bundleDir ?? (this.opts.kbPath ? dirname(this.opts.kbPath) : undefined);
  }

  private async spawnAgent(agent: string, cwd: string, prompt: string, env: NodeJS.ProcessEnv,
    explicitSecretNames: ReadonlySet<string>, readOnlyMounts: readonly ReadOnlyMount[] = []): Promise<SpawnResult> {
    // The adapter may retry internally (its per-attempt cap and salvage); the time-out exceeds the
    // call's budget so the framework does not stop it mid-retry.
    const timeoutMs = this.opts.timeoutMs ?? callTimeoutMs(env);
    // The observation proxy runs for the duration of the spawn (the agent's own observe calls).
    const proxyDir = env[OBSERVE_PROXY_ENV];
    const proxy = proxyDir && this.observeProxyTarget
      ? startObserveProxy({ dir: proxyDir, ...this.observeProxyTarget }) : undefined;
    try {
      return await spawnProvenancedCommand({
        agent, cwd, prompt, env, explicitSecretNames, timeoutMs,
        // The bundle IS the directory the KB sits in; `AUTOSIM_INTERNAL_KB` names the call's copy elsewhere.
        bundleDir: this.callBundleDir(),
        sandbox: this.opts.sandbox ?? env.AUTOSIM_AGENT_SANDBOX !== "none",
        readOnlyMounts,
      });
    } finally {
      await proxy?.stop();
    }
  }
}
