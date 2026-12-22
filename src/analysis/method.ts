// An AnalysisMethod is how a candidate simulation gets produced: it compares simulations
// on a dataset and emits exactly one new simulation (docs/design.md, "The search loop"). The
// coding-agent method (`agent.ts`) implements this; the loop depends only on the interface, so it
// tests with a fake. Named *Method* to distinguish it from the stored `Analysis` record.

import type { GoalPromptView } from "../goal/prompt.js";
import type { Observation, Simulation } from "../protocol/records.js";
import type { EvidenceProposal } from "../protocol/proposalProtocol.js";
import type {
  CapabilityShelfEntry,
  PackedCapabilityBundle,
} from "../protocol/capabilityProtocol.js";
import type { CandidateArtifactChoice } from "../protocol/candidateArtifactProtocol.js";
import type { PredictProtocol } from "../protocol/problemProtocol.js";
import type { BandProfile, HorizonProfile } from "./horizonProfile.js";

/** A concise per-node view of the active tree for the selection call's parent choice. */
export interface TreeNode {
  id: string;
  parents: string[];
  tags: string[];
  failureMode: string;
  recommendedOperator: string;
  /** True = an identified cheat (failureMode cheat_signature): shown, but NOT a selectable parent. */
  isCheat: boolean;
  trainRmse?: number;
  valRmse?: number;
  dyn?: number;
  spectral?: number;
  // ── DEPTH + COLLAPSE (this node's own evaluation horizon) ───────────────────────────────────
  /** Terminal-window variance penalty: →1 means the last window has collapsed. A node whose RMSE is
   *  low BECAUSE it died reads well on every other field here, so the archive line must carry it. */
  termVar?: number;
  /** Terminal state correlation with the truth (worst channel). 1 = still tracking, 0 = decorrelated.
   *  Amplitude-invariant, so it is the one reading a phase-scrambling propagator cannot pass. */
  stateCorr?: number;
  /** Structural amplification: the node's growth of spatial structure divided by the truth's.
   *  1 = reproduces it; << 1 = cannot amplify (and so cannot represent an instability). */
  amp?: number;
  /** Application metrics on validation (a dataset's metric hook), flat metric keys. */
  forecastSkill?: Record<string, number>;
  /** Goal metrics on validation (`src/goal/`), flat metric keys. Absent without a goal. */
  goalMetrics?: Record<string, number>;
  /** Short write-up summary from the evaluation call (surfaced when video analysis is enabled). */
  summary?: string;
}

export interface AnalysisContext {
  /** The run's scientific goal and its enabled metrics (`src/goal/prompt.ts`). Absent
   *  without a goal, which renders the prompt as before. */
  goal?: GoalPromptView;
  /** Immutable identity for this generation attempt. Assigned before any agent work starts. */
  attemptId?: string;
  /** The dataset's `predict` protocol declaration (entry function, input and output names), or absent
   *  for a rollout dataset. Selects the program contract the prompts state (`predictContract.ts`). */
  predict?: PredictProtocol;
  datasetId: string;
  description: string | null;
  /** Ordered time-independent spatial inputs declared by the dataset. */
  staticFieldNames?: string[];
  /** Whether this run exposes declared static fields through the fifth rollout argument. */
  staticFieldsEnabled?: boolean;
  /** The capability shelf for this iteration: immutable definitions available to configure/fork or
   *  to import via `uses`, each with the reuse evidence its prompt line reports. The agent receives
   *  read-only materializations; framework validation retains the authoritative copies. */
  availableCapabilities?: CapabilityShelfEntry[];
  /** The single agent command selected for this iteration (bare, on PATH). */
  agent: string;
  /** The simulation LANGUAGE the agent must write (`julia` default, or `python`),
   *  sourced from `RunSpec.modelLang`. Drives the prompt's output instruction + fence tag and the
   *  solution filename; the candidate is labelled with it and the eval dispatches on it (julia is
   *  bwrap-gated). */
  language?: string;
  /** Current best active simulation for the dataset, if any. */
  bestSimulation: Simulation | null;
  /** Stored physics diagnostics for `bestSimulation` from its creating Analysis record, so
   *  call 3 overwriting `simulations.notes` with a narrative summary does not hide diagnostics. */
  parentDiagnostics?: string | null;
  /** Other active simulations retrieved as related context. */
  relatedSimulations: Simulation[];
  /** Prior art from OTHER datasets, ranked by physics similarity. */
  crossDatasetSimulations?: {
    id: string;
    datasetId: string;
    tags: string[];
    valRmse: number | null;
    matchedTerms?: string[];
    summary: string;
  }[];
  /** Known exhausted directions for this dataset. */
  deadEnds: string[];
  /** Facts discovered about this dataset so far (grows via the findings channel). */
  discovered?: string[];
  /** The dataset's curated DEVELOPMENT LOG — what has been tried on this problem, what each attempt
   *  did, and where the work should go next. Written by the SELECTION call (call 1) and read here so
   *  the log informs the actual code edit, not only the parent choice. */
  datasetNotes?: string | null;
  iteration: number;
  /** The dataset id for the vision render's data load. */
  visionDatasetId?: string;
  /** The RUN's channel layout (dataset.fieldNames) for the renders. agent.ts has no KB handle,
   *  so discovery threads it here. */
  visionFieldNames?: string[];
  /** Exact evaluator-retained selection rollout from the last admitted workbench candidate.
   *  The trusted renderer receives this path; the agent receives only a bounded residual PNG. */
  candidateResidualTarget?: { id: string; rolloutPath: string };
  /** Reference implementations to ADAPT into a rollout (the dataset's reference sources).
   *  Existing source — usually a data generator. Context, never executed/scored. */
  references?: { code: string; source?: string; notes?: string }[];
  /** Reusable calibrations surfaced IN-CONTEXT: verbatim `fit()` copies to
   *  ADAPT (often coupled to a sim's module globals — transfer by adaptation, not copy-paste). */
  calibrations?: { id: string; code: string; findings?: string }[];
  /** Analyses surfaced IN-CONTEXT: diagnoses of why prior sims on this
   *  dataset erred — the findings to learn from before refining, with the
   *  direction-judgment (failureMode / recommendedOperator). */
  analyses?: {
    id: string;
    findings: string;
    diagnostics?: string;
    failureMode?: string;
    recommendedOperator?: string;
  }[];
  /** Durable train/sanitized-val evidence already available for this dataset. */
  observations?: Observation[];
  /** In-band trivial controls: the persistence + homogenizer readings for this dataset, scored
   *  through the identical eval path. Surfaced as REFERENCE POINTS so the agent can read its own
   *  `valRmse` against a constant field and a spatial-mean field — a candidate that does not beat
   *  both is not resolving the dynamics. Never a target; there is no scalar objective here. */
  referenceControls?: {
    persistence: { trainRmse?: number | null; valRmse: number | null; valVariancePenalty: number | null };
    homogenizer: { trainRmse?: number | null; valRmse: number | null; valVariancePenalty: number | null };
  };
  /** Per-metric BESTS-SO-FAR: for each key metric, the sim id + value that scores best on it
   *  alone. REFERENCE POINTS, never a scalar objective — surfaced so the agent can return to a better
   *  ancestor without a single "best" being named.
   *  Empty when none apply. */
  metricBests?: { metric: string; label: string; simulationId: string; value: number }[];
  /** Per-dataset rubric: the component checklist + cheat-signatures for this problem,
   *  surfaced so the agent can build toward completeness and avoid known cheats. Null = none. */
  rubric?: { components: string[]; cheatSignatures: string[]; notes: string } | null;
  /** HORIZON-RESOLVED reading of the agent's OWN LAST scored attempt this run (admitted or rejected —
   *  decoupled from admission exactly like `visionTarget`, so it reaches a run that admits nothing).
   *  The per-step error curve + the per-step state correlation + the shape scalars derived from them.
   *  Surfaced because the RMSE the agent sees is this curve AVERAGED, and the average is dominated by
   *  a tail in which the metric rewards a dying prediction over a live one. Reference context only —
   *  never a target, never an objective, never read by the gate. Undefined on the first iteration and
   *  whenever feedback is off. */
  horizonProfile?: { simulationId: string; profile: HorizonProfile; band?: BandProfile | null };
  /** The last ADMITTED increment on this dataset reproduced its parent's scored numbers — a new
   *  program that computes the same trajectory. Surfaced because nothing else in the loop says so:
   *  the candidate is admitted, its code hash is new, its source can be twice the size, and the
   *  metric it is judged on has not moved. Reported, never scored: no gate, objective, admission or
   *  parent-choice path reads it. Undefined when the last increment moved something, on a root, and
   *  whenever feedback is off. */
  inertIncrement?: import("../loop/inertIncrement.js").InertIncrementFeedback;
  /** `v0` = write the SIMPLEST base (first version, no parent); `build` = make ONE incremental change
   *  on the parent the selection call chose. */
  stepMode?: "v0" | "build";
  /** The library-adoption hatch: the selectable ids whose lineage has ALREADY spent its one
   *  library-adoption increment (an ancestor, or the node itself, declared `# ADOPT:`). */
  adoptionSpentParents?: ReadonlySet<string>;
  /** The dataset's interface contract (KB `datasets.promptContract`, from the application's
   *  `ProblemSpec.prompt_contract`), stated verbatim after the goal and directives. */
  promptContract?: string;
}

interface CandidateSimulation {
  /** Immutable generation-attempt identity; independent of admission and simulation sequence ids. */
  attemptId?: string;
  tags: string[];
  runCode: string;
  language: string;
  /** Solver-neutral, content-addressed candidate bundle. `runCode` mirrors the declared entrypoint
   *  for existing audit/lineage surfaces; the evaluator executes this exact bundle when present. */
  capabilityBundle?: PackedCapabilityBundle;
  /** Immutable capabilities this candidate IMPORTS (`candidate.json` `uses`), resolved against the
   *  surfaced inventory. Their roots go on the child's import path; the candidate's own code (inline
   *  or bundled) still owns `rollout`. */
  usedCapabilities?: PackedCapabilityBundle[];
  /** Explicit implementation operation, read from `candidate.json`. */
  artifactChoice?: CandidateArtifactChoice;
  /** Set when `artifactChoice` was implied by the emitted artifacts (an inline program with no
   *  `capability/`) instead of read from `candidate.json`. Keeps the declaration rate
   *  measurable now that a missing declaration no longer discards the candidate. */
  artifactChoiceInferred?: boolean;
  notes?: string;
  /** The agent's raw transcript (stdout), saved to the bundle for analysis. */
  transcript?: string;
  /** The agent's own working log (codex.log / claude.log) — holds its non-autosim tool
   *  calls (shell/exec/file ops), which the transcript (just the final code) lacks. Saved
   *  to the bundle before the workdir is deleted; parsed for tool-use analysis. */
  agentLog?: string;
  /** The codex rollout (token_count events) the wrapper wrote to the workdir — the primary
   *  full-token-usage source. Saved to the bundle as <simId>.rollout.jsonl. */
  agentRolloutLog?: string;
  /** What image feedback was STAGED for this attempt, and whether the agent's own log shows any
   *  sign of reading it. Observability only — the staging half is exact, the mention half is a
   *  weak witness with explicit unknowable/lower-bound flags. See `imageFeedback.ts`. */
  imageFeedback?: import("./imageFeedback.js").ImageFeedback;
  /** Exact prompt bytes and hashes used for this attempt. The bundle stores the text separately. */
  prompt?: string;
  promptProvenance?: PromptProvenance;
  /** Resolved launch/session/retry/sandbox facts, with secrets and environment values excluded. */
  executionProvenance?: ExecutionProvenance;
  /** Every provider invocation made by a retrying wrapper, in invocation order. When the preflight
   *  repair round fired, these are the repair round's attempts (the last round); `providerRounds`
   *  holds every round. */
  providerAttempts?: ProviderAttemptArtifact[];
  /** Every provider session of the generation call, per framework round and wrapper attempt:
   *  one round, or two when the preflight repair round fired. */
  providerRounds?: ProviderRound[];
  /** Wrapper attempt counts over `providerRounds`. */
  wrapperAttempts?: WrapperAttemptCounts;
  /** Token usage parsed from the transcript (best-effort; null if not found). */
  tokens?: import("./tokens.js").TokenUsage | null;
  /** Train-only visual evidence delivered with the prompt; bundle writer removes the payload. */
  observationArtifact?: ObservationArtifact;
  /** Sanitized candidate-feedback visual replayed from an exact retained val rollout. */
  residualArtifact?: ResidualArtifact;
  /** Validated before evaluation; every cited observation was exposed in this attempt. */
  proposal?: EvidenceProposal;
  /** New automatic observations delivered by this attempt and ready for controller persistence. */
  exposedObservations?: Observation[];
  /** Bounded pre-evaluation corrections used to recover missing code/proposal output. `removed` is
   *  the artifacts this repair deleted from the agent's workdir. */
  preflightRepairs?: Array<{
    reason: string; originalCodeSha256: string | null; removed?: string[];
  }>;
  /** Set when preflight WAIVED the parent-count contract instead of rejecting the candidate for it
   *  (the loop owns the parent). `expected` is what the step mode asks for and `received` what the
   *  source declared, so an iteration that proceeded on a degraded declaration is greppable from the
   *  attempt's own record. Absent whenever the declaration was as asked. */
  parentDeclarationWaived?: { expected: "none" | "one"; received: number };
  /** Set when the `proposal.json` of the preflight repair round still failed its check while the
   *  program passed every other check: the candidate is evaluated without a proposal and the
   *  iteration does not count as a failed call. `reason` is the last rejection. Absent otherwise. */
  proposalWaived?: { reason: string };
  /** What the preflight removed (`droppedKeys`) or read as a direction (`directions`) in the last
   *  `proposal.json` it checked. Absent when the file matched the schema as written. */
  proposalNormalization?: import("../protocol/proposalProtocol.js").ProposalNormalization;
  /** The `# ADOPT: <Package>` this candidate declared (the library-adoption hatch), and whether the
   *  byte-cap exemption actually fired for it. Absent when nothing was declared. */
  libraryAdoption?: { package: string; capExempt: boolean };
}

export interface ObservationArtifact {
  name: "dataset_observation.png";
  mediaType: "image/png";
  sha256: string;
  bytes: number;
  width: number;
  height: number;
  dataBase64: string;
}

export interface ResidualArtifact {
  name: "candidate_residual.png";
  mediaType: "image/png";
  sha256: string;
  bytes: number;
  width: number;
  height: number;
  sourceSimulationId: string;
  toolVersion: string;
  dataBase64: string;
}

export interface PromptProvenance {
  sha256: string;
  bytes: number;
  providerPrefixSha256: string;
  providerPrefixBytes: number;
  observationArtifacts?: Array<{ name: string; sha256: string; bytes: number }>;
  /** The in-run skill tree written into this attempt's workdir, addressed
   *  by the bytes that actually landed on disk. The tree is run-constant, so a per-attempt hash that
   *  ever differs from the run's is a real divergence, not noise. */
  skill?: {
    contentSha256: string;
    bytes: number;
    files: Array<{ name: string; sha256: string; bytes: number }>;
  };
}

export interface ProviderAttemptArtifact {
  retry: number;
  provider: "codex" | "claude" | "headless" | "unknown";
  sessionId?: string;
  model?: string;
  reasoningEffort?: string;
  modelRevision?: string;
  cliVersion?: string;
  providerName?: string;
  resumeRequested?: boolean;
  resumed?: boolean;
  /** Account/tenant namespace is never guessed from paths or provider names. */
  accountNamespace: string;
  manifestStatus: "verified" | "missing" | "invalid";
  manifestError?: string;
  runtime?: {
    providerBinary?: string;
    providerHome?: string;
    configPath?: string;
    profileConfigPath?: string;
    commonScriptPath?: string;
    profile?: string;
    model?: string;
  };
  wrapper?: {
    startedAtEpoch: number;
    endedAtEpoch: number;
    durationSeconds: number;
    timeoutSeconds: number;
    timedOut: boolean;
    stalled: boolean;
    exitCode: number;
    outcome: string;
  };
  log?: string;
  rolloutLog?: string;
  tokens?: {
    inputTokens: number;
    cachedInputTokens: number;
    outputTokens: number;
    reasoningOutputTokens: number;
    totalTokens: number;
  } | null;
}

/** One framework round of an agent call: the first send (round 1) or the one bounded repair round
 *  (round 2: the generation call's preflight repair, or an auxiliary call's repair). Each round is a
 *  new wrapper process in the same workdir, and a wrapper numbers its provider attempts from
 *  `retry-001` (`<provider>.retry-NNN.{log,rollout.jsonl,meta.json}`), so a later round would
 *  overwrite the earlier round's files. Every round is therefore harvested on its own, with every
 *  wrapper attempt in it (stall and rejection retries included), before the next round starts. */
export interface ProviderRound {
  round: number;
  /** The wrapper attempts of this round, redacted, each log and rollout under the call's cap. */
  attempts: ProviderAttemptArtifact[];
}

/** Wrapper attempt counts over every round of one agent call, from the wrappers' manifests. */
export interface WrapperAttemptCounts {
  /** Framework rounds: 1, or 2 when the repair round fired. */
  rounds: number;
  /** Wrapper attempts over all rounds (one per provider session started). */
  attempts: number;
  /** Attempts whose wrapper saw its output land (`outcome` `solution`). */
  served: number;
  /** Attempts stopped by the wrapper's idle watchdog. */
  stalled: number;
  /** Attempts stopped by the wrapper's per-attempt wall cap. */
  timedOut: number;
  /** Attempts that ended without output and without a stall or timeout (`no_candidate`,
   *  `exit_nonzero`, `exec_failed`): a backend rejection or a turn that ended empty. */
  rejected: number;
  /** Attempts with no verified wrapper manifest, whose outcome is unknown. */
  unverified: number;
  /** Count per wrapper `outcome` value, verified manifests only. */
  outcomes: Record<string, number>;
}

export interface ExecutionProvenance {
  schemaVersion: 2;
  logicalCommand: string;
  resolvedCommand: string | null;
  resolvedCommandSha256: string | null;
  launchedCommand: string;
  /** `isolation` is the isolation plan of a sandboxed spawn: the paths blanked (including the own-bundle
   *  artifacts) and the paths restored over a blank. Absent when the spawn was not sandboxed. */
  sandbox: {
    requested: boolean; actual: boolean; reason: string;
    isolation?: { mode: "shadow" | "enumerated"; hidden: string[]; restored: string[] };
  };
  timeoutMs: number;
  startedAt: string;
  endedAt: string;
  durationMs: number;
  exitCode: number | null;
  signal: NodeJS.Signals | null;
  timedOut: boolean;
  failure: string | null;
  components: {
    kind: "wrapper" | "wrapper_dependency" | "provider_cli";
    path: string;
    sha256: string;
    version?: string;
  }[];
  configFingerprints: { kind: string; path: string; sha256: string }[];
  environment: {
    policy: "agent-v1";
    forwardedNames: string[];
    secretNames: string[];
  };
  /** Set when the call had the `autosim` shim but its per-call KB copy could not be written (the
   *  cause): the call ran without KB reads. Absent otherwise. */
  kbCopyFailure?: string;
}

export interface AnalysisResult {
  /** The one new simulation this analysis produced. */
  candidate: CandidateSimulation;
  /** Simulations this analysis compared. */
  comparedSimulationIds: string[];
  findings: string;
  /** Parent simulations the candidate was built from (lineage edges). */
  parents: { id: string }[];
}

export interface AnalysisMethod {
  readonly name: string;
  /** The method runs the observation workbench: every candidate it returns carries a validated
   *  proposal (`proposal.json`), and the loop refuses one that does not. True for the agent method of
   *  a run; the stub method writes no proposal. */
  readonly workbench?: boolean;
  run(ctx: AnalysisContext): Promise<AnalysisResult>;
}
