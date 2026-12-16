import type { UsageLimitStop } from "../analysis/usageLimit.js";
import type { RunError } from "./runError.js";
import type { AttemptExploration } from "../analysis/exploration/record.js";
import type { McTier } from "../protocol/records.js";
import type { EvalResponse } from "../protocol/evalProtocol.js";

export interface IterationLog {
  iteration: number;
  datasetId: string;
  agent: string;
  simulationId: string;
  admitted: boolean;
  /** Whether the candidate produced executable, comparable output (ev.ran). Lets
   *  reporting flag empties that masquerade as results, esp. at mc=none. */
  ran: boolean;
  tier: McTier;
  valRmse: number | null;
  /** The validation RMSE per scored channel, keyed by field name, and the persistence control's
   *  pooled and per-channel values, for the progress line. Absent when the eval did not report them. */
  valRmsePerChannel?: Record<string, number> | null;
  persistenceValRmse?: number | null;
  persistenceValRmsePerChannel?: Record<string, number> | null;
  /** The problem's own metrics on validation (flat `val*` keys, `metrics/<kind>.json`), the
   *  persistence control's values of them, and the selection score (`objectiveScore`: the metric
   *  hook's `objective`, else the validation RMSE), for the progress line. Absent when the eval
   *  reported none. */
  valMetrics?: Record<string, number>;
  persistenceValMetrics?: Record<string, number | null>;
  objectiveScore?: number | null;
  /** Active simulations this candidate soft-superseded (replacement). */
  superseded: string[];
  /** The stored analysis record id (admitted candidates and rejected evidence-bearing proposals). */
  analysisId: string | null;
  /** Number of bounded output-contract corrections before numerical evaluation (0 or 1). */
  preflightRepairs: number;
  /** The fit lifecycle for this attempt (see `TraceEvent.eval.fit*`). Carried on the iteration log so
   *  `metrics.json` can publish the run-level aggregate. */
  fitRequested?: boolean;
  fitDefined?: boolean;
  fitStaged?: boolean;
  fitExecuted?: boolean;
  /** Did the hook CHANGE anything `rollout` can read? Tri-state — `true`/`false`/`null` for not
   *  established — and undefined on a run written before it existed. See `TraceEvent.eval`. */
  fitMutatedState?: boolean | null;
  /** Change kind against the parent and fit effect of this attempt (both search styles). */
  exploration?: AttemptExploration;
  /** Set when this iteration's eval failed for FRAMEWORK/ENVIRONMENT reasons rather than because the
   *  candidate's own code failed (see `infraFailure.ts` for the classification boundary). Absent —
   *  not `false` — on every other iteration, so a run written before this existed is never read as
   *  "classified and found clean". A run of these is what trips the in-run abort guard. */
  evalFailureClass?: "infrastructure";
  /** The agent calls of the iteration that failed, with their kinds and causes; an iteration with any
   *  counts toward `--stop-after-failed-calls`. Empty when every call succeeded. */
  failedCalls?: FailedCall[];
  message: string;
}

/** How a run ended, as a distinct machine-readable token.
 *   - `ok`                    — the loop ran to its own conclusion (solved, plateaued, or budget spent);
 *   - `infrastructureFailure` — THE FRAMEWORK could not evaluate, so the run says nothing about the
 *                               agent. Separate from `ok` because a run in this state otherwise looks
 *                               exactly like a completed one that admitted nothing;
 *   - `stalledSearch`         — the search repeated the identical never-evaluated rejection of the
 *                               same target until the guard stopped it (see `stallGuard.ts`).
 *                               Separate from `infrastructureFailure` because the eval environment
 *                               may be healthy while candidate delivery is deterministically broken,
 *                               and a reconciler must be able to tell the two apart;
 *   - `agentFailure`          — the agent could not run: its provider refused its credentials, or
 *                               the agent CLI is missing or crashed on every attempt
 *                               (`agents/failure.ts`). Resumable, like `providerUsageLimit`. */
export type RunStatus = "ok" | "infrastructureFailure" | "stalledSearch" | "providerUsageLimit" | "failedAgentCalls"
  | "agentFailure";

export interface DiscoveryResult {
  runId: string;
  iterations: IterationLog[];
  admitted: number;
  rejected: number;
  attempted: number;
  executed: number;
  executionRate: number;
  preflightRepairs: number;
  /** Terminal status. Absent on a result produced before this field existed; readers should treat an
   *  absent value as `ok` and a present `infrastructureFailure` as authoritative. */
  status?: RunStatus;
  /** Why, when `status` is not `ok`. One sentence naming the signature that fired. */
  statusDetail?: string;
  /** The error that ended the run, when a stop fired (`runError.ts`): its kind, the verbatim
   *  message, the fix, and where it happened. */
  error?: RunError;
  /** `providerUsageLimit`: the refused call, its agent, the provider's text and time, and where the
   *  run stopped (the iteration that runs again on continuation). `failedAgentCalls`: the iterations in
   *  a row whose agent calls failed, with each call's kind and cause, and the next iteration. */
  stopped?: ({ reason: "provider usage limit" } & UsageLimitStop)
    | { reason: "failed agent calls"; datasetId: string; datasetIteration: number;
        iterations: { datasetIteration: number; calls: FailedCall[] }[] };
  /** Where the next iteration of this spec starts. `done` once every dataset's budget is spent or a
   *  guard ended the run. Written by every call, so a run executed in steps (`autosim iter`) can
   *  resume from the knowledge base alone. */
  cursor?: RunCursor;
  /** The loop state the next step needs (see `LoopCarry`). Reported with `cursor`. */
  carry?: LoopCarry;
}

/** Loop state that `runDiscovery` carries from one iteration to the next in memory: the per-dataset
 *  feedback holders (vision target, horizon profile, inert-increment verdict) and the per-dataset
 *  guard counters. A run executed in steps stores it in the KB after each step and passes it back to
 *  the next, so the steps see the same state as one unlimited call. Plain JSON data. */
export interface LoopCarry {
  vision: Record<string, unknown>;
  horizon: Record<string, unknown>;
  inert: Record<string, unknown>;
  guards: Record<string, {
    consecutiveInfra: number; stall: { key: string | null; streak: number };
    /** The iterations in a row whose agent calls failed (`--stop-after-failed-calls`). */
    failedCalls?: { datasetIteration: number; calls: FailedCall[] }[];
  }>;
  /** In-band control readings per dataset, evaluated once per dataset (absent in older states). */
  controls?: Record<string, unknown>;
}

/** Position of a run in its spec: the next dataset (index into `RunSpec.datasets`), that dataset's
 *  next own iteration, and the next run-global iteration index. */
export interface RunCursor {
  datasetIndex: number;
  datasetIteration: number;
  globalIteration: number;
  done: boolean;
}

/**
 * A rich, per-iteration audit record. Emitted for EVERY iteration —
 * including rejected ones — so a run is replayable from artifacts. The full
 * candidate source travels in `candidateCode`; the bundle writer persists it to
 * `attempts/<attemptId>/candidate.<ext>` and strips it from the `trace.jsonl` line.
 */
/** One failed agent call of an iteration (`--stop-after-failed-calls`). */
export interface FailedCall {
  /** An agent call, or `metric worker`: the framework's sandboxed metric worker failed on the
   *  candidate (`EvalResponse.metricWorkerFailure`), a framework failure counted by the same stop. */
  kind: "selection" | "generation" | "summary" | "content" | "metric worker";
  cause: string;
}

export interface TraceEvent {
  /** The agent calls of this attempt that failed (see `FailedCall`). */
  failedCalls?: FailedCall[];
  /** Immutable attempt identity, assigned before generation; authoritative artifact key. */
  attemptId: string;
  iteration: number;
  ts: string;
  datasetId: string;
  agent: string;
  simulationId: string;
  /** The version the run reports for this dataset after this attempt (`KB.bestSimulationGate`, the
   *  one selector), and each active version with a lower selection score that it skipped, with the
   *  reason. Null while the dataset has no active version. */
  reportedVersion?: {
    simulationId: string;
    gateBound: boolean;
    skipped: import("../kb/store.js").SkippedVersion[];
  } | null;
  /** Lineage audit: RAW structured parent declarations, before the loop resolves the parent. Recorded for audit; the parent is the selection call's pick. */
  declaredParents?: string[];
  /** Exact leading comment-header lines shaped like parent declarations but failing the canonical
   *  syntax/id contract. Developmental candidates containing any such line reject before evaluation. */
  malformedParentDeclarations?: string[];
  /** Exactly what context the agent was shown (the retrieved prior art). */
  context: {
    bestSimulationId: string | null;
    relatedSimulationIds: string[];
    /** Cross-dataset prior art injected into the prompt. */
    crossDatasetSimulationIds: string[];
    deadEndCount: number;
    /** Everything the framework computed before prompt gating. */
    computed: ContextSnapshot;
    /** The context actually surfaced to the agent. */
    surfaced: ContextSnapshot;
  };
  candidate: {
    codeHash: string;
    codeBytes: number;
    tags: string[];
    notes: string;
    capabilityHash?: string;
    capabilityInstanceHash?: string;
    implementationKind?: "inline" | "configure" | "fork" | "author";
    /** Present only when the agent emitted no `candidate.json` and the framework read the artifacts
     *  as the one operation they can be. Distinguishes a declared inline from a recovered one. */
    implementationKindInferred?: boolean;
    capabilityBaseHash?: string;
    /** Immutable capability definitions the candidate IMPORTED (`candidate.json` `uses`), in
     *  declaration order. Orthogonal to `implementationKind` — an inline candidate may have them. */
    capabilityUses?: string[];
  };
  eval: {
    ran: boolean;
    shapeOk: boolean;
    finite: boolean;
    trainRmse: number | null;
    valRmse: number | null;
    /** The selection score (= valRmse for `rmse`) + the facet penalties it summed. */
    objectiveScore: number | null;
    valVariancePenalty: number | null;
    valSpectralPenalty: number | null;
    /** The unnormalized/unclipped spectral value (the earlier form of the penalty), retained so
     *  traces written with either form stay comparable. Never a selection or gate input. */
    valSpectralPenaltyUnbounded?: number | null;
    /** REPORTED-ONLY amplitude facet: pred/true FLUCTUATION energy over the scored window
     *  (1 = matches truth, < 1 = under-energized). `Mean` over channels, `Min` = worst channel,
     *  `PerField` = per channel. Never folded into a scalar objective. */
    valEnergyFraction?: number | null;
    valEnergyFractionMin?: number | null;
    valEnergyFractionPerField?: number[] | null;
    /** Application metrics on validation (a dataset's metric hook). Present only for datasets that
     *  declare a hook. */
    valForecastSkill?: Record<string, number | null> | null;
    /** REPORTED-ONLY per-channel readouts, keyed by scored FIELD NAME (never index).
     *  `scoredFieldNames` is the naming source. Default on every run; no gate, selection, or
     *  objective reads them. */
    scoredFieldNames?: string[] | null;
    valRmsePerChannel?: Record<string, number> | null;
    trainRmsePerChannel?: Record<string, number> | null;
    testRmsePerChannel?: Record<string, number> | null;
    oodRmsePerChannel?: Record<string, number> | null;
    valEnergyFractionPerChannel?: Record<string, number> | null;
    /** REPORTED-ONLY target-difficulty context: the TRUTH's terminal/initial spatial std over the
     *  scored window (<< 1 = the target flattens), and the RMSE of predicting each truth frame's own
     *  spatial mean on the same steps — a no-structure control to read `valRmse` against. */
    valTargetHomogenization?: number | null;
    valHomogenizedBaselineRmse?: number | null;
    valDynamicsPenalty: number | null;
    /** Static AST code-genuineness (genuine | persistence | replay | unknown-julia). */
    codeGenuineness: string | null;
    /** Domain-informed facets — LOG-ONLY (never a selection input).
     *  `valMeanFieldControl` is a NEGATIVE control (frozen ⇒ 0); `valEkDist`/`valGradPdfW1` are
     *  translation-flattered diagnostics; `valJointW1` is the one alignment-breaking member. The
     *  `*PerStep` arrays are the primary per-lead-time diagnostic; the scalars are a rank mean. */
    valMeanFieldControl?: number | null;
    valEkDist?: number | null;
    valGradPdfW1?: number | null;
    valJointW1?: number | null;
    valEkDistPerStep?: number[] | null;
    valGradPdfW1PerStep?: number[] | null;
    valJointW1PerStep?: number[] | null;
    testRmse: number | null;
    oodRmse: number | null;
    /** Per-step rollout RMSE profiles (length = horizon) for val/test/ood — rollout
     *  quality at each step (t+1 … T); advisory/logging, not a gate or selection input. */
    valPerStepRmse?: number[] | null;
    testPerStepRmse?: number[] | null;
    oodPerStepRmse?: number[] | null;
    /** The per-step STATE CORRELATION on the same val steps (null element = unmeasurable there).
     *  Amplitude-invariant where the RMSE curve is amplitude-sensitive, so the pair says whether
     *  error growth is a loss of tracking or a loss of amplitude. Log-only. */
    valPerStepStateCorrelation?: (number | null)[] | null;
    /** SHAPE of those curves, as recorded scalars, so the horizon reading is queryable without
     *  re-deriving it from the arrays: one-step and final-step error, the step at which the error
     *  curve reaches the spatial-mean control, the step at which correlation reaches 0, and the
     *  log-log growth exponent `p` in `rmse_s = A·s^p` with its R² and the number of pre-saturation
     *  steps fitted. Derived parent-side from `valPerStepRmse` + the in-band controls; LOG-ONLY —
     *  no gate, admission, objective or selection path reads any of them. */
    valFirstStepRmse?: number | null;
    valLastStepRmse?: number | null;
    valControlCrossoverStep?: number | null;
    valDecorrelationStep?: number | null;
    valErrorGrowthExponent?: number | null;
    valErrorGrowthR2?: number | null;
    valErrorGrowthFitSteps?: number | null;
    /** The SAME power-law reading on the WAVENUMBER axis: `relative band error ∝ |k|^exponent`, from
     *  the band arrays `errorTrace.spectral` already carries. Recorded beside the time-axis exponent
     *  on purpose — they are two readings of one attempt, and a scale-dependent model error lives on
     *  this axis. Exposure only; no gate, objective or selection path reads it. */
    valErrorBandExponent?: number | null;
    valErrorBandR2?: number | null;
    valErrorBandFitBands?: number | null;
    rolloutHorizon: number;
    /** The horizon this iteration's curriculum REQUESTED (undefined under the default
     *  fixed/baked schedule, where nothing is requested). `rolloutHorizon` above is what the access
     *  code actually DELIVERED. Both are recorded so an onset-vs-window plot is derivable
     *  per-iteration from the trace alone, and so a requested≠achieved divergence is auditable. */
    selectionHorizon?: number;
    /** DEPTH + COLLAPSE facets at THIS iteration's own evaluation horizon. The scorer always computed
     *  them on the selection split; without these fields only the end-of-run held-out pass records
     *  them, and an in-loop trace cannot distinguish a solver whose error grows honestly (amplitude kept, error
     *  rising) from a prediction that is dying (error FALLING while the terminal variance penalty
     *  climbs toward 1). `terminalStateCorrelation*` and `valStructuralAmplification*` add the two
     *  readings a phase-scrambling amplitude-preserving propagator cannot pass. All LOG-ONLY.
     *  `valStructuralRatio{Pred,Truth}` are the raw ratios behind the quotient — read them together
     *  ("pred 0.913 vs truth 19.19" is the fact; 0.048 is the summary). */
    terminalRmse?: number | null;
    terminalVariancePenalty?: number | null;
    terminalSpectralPenalty?: number | null;
    terminalDynamicsPenalty?: number | null;
    terminalDivergedFrac?: number | null;
    terminalSigmaClim?: number | null;
    terminalStateCorrelation?: number | null;
    terminalStateCorrelationMin?: number | null;
    terminalStateCorrelationPerField?: number[] | null;
    valStructuralAmplification?: number | null;
    valStructuralAmplificationMin?: number | null;
    valStructuralAmplificationPerField?: number[] | null;
    valStructuralRatioPred?: number | null;
    valStructuralRatioTruth?: number | null;
    valStructuralRatioPredPerField?: number[] | null;
    valStructuralRatioTruthPerField?: number[] | null;
    /** DATASET-DECLARED constraint identities (B5/B6): the emitted state's per-identity relative
     *  residual, the SAME residual on the truth (the floor — the truth is not exactly on the
     *  manifold either), and the worst pred/floor ratio. Null unless the dataset declares a set. */
    valConstraintResiduals?: Record<string, number> | null;
    valConstraintResidualsTruth?: Record<string, number> | null;
    valConstraintResidualMaxRatio?: number | null;
    /** Dataset-declared static zero-region exclusion, recorded because it MOVES `valRmse` — a trace
     *  read without it cannot tell which scorer behavior produced the number. */
    valZeroRegionFrac?: number | null;
    valZeroRegionLeakRms?: number | null;
    valZeroRegionSource?: string | null;
    /** In-band trivial controls: the persistence + homogenizer `valRmse` for THIS dataset,
     *  scored through the identical eval path once per run and recorded on every iteration so
     *  `valRmse / homogenizerRmse` — the ratio that flags a constant field winning — is derivable from the trace alone. Null when controls are off. */
    controlPersistenceValRmse?: number | null;
    /** The persistence control's validation RMSE per scored channel, keyed by field name. */
    controlPersistenceValRmsePerChannel?: Record<string, number> | null;
    /** The persistence control's values of the problem's own metrics (`valForecastSkill`). Absent
     *  when the dataset defines none. */
    controlPersistenceValMetrics?: Record<string, number | null>;
    controlHomogenizerValRmse?: number | null;
    /** `predict` datasets: protocol markers, the rollout checks that did not apply, the training/validation
     *  example counts, scale-free normalized RMSE, the train-mean control RMSE, and any refits. */
    protocol?: "rollout" | "predict";
    notApplicable?: string[];
    predictExamples?: Record<string, number> | null;
    valNormalizedRmse?: number | null;
    trainNormalizedRmse?: number | null;
    controlTrainMeanValRmse?: number | null;
    refits?: EvalResponse["refits"];
    refitMetrics?: Record<string, number | null>;
    refitMessage?: string;
    /** THE FIT LIFECYCLE. `fitRequested` = the request asked for the fit; `fitDefined` = the parent's
     *  detector saw a hook in the candidate source; `fitStaged` = `train_fit.npz` reached the child;
     *  `fitExecuted` = the child called it. `fitContractViolation` is the child's message when it
     *  found a callable `fit` with no staged train split — the candidate was scored on its UNFITTED
     *  FALLBACK. Recorded on EVERY attempt so a run where fit never ran is distinguishable from one
     *  where it did; before these existed the only witness was a non-null `trainRmse`, and 1,330
     *  Julia candidates over 98 runs had their hooks silently discarded. LOG-ONLY. */
    fitRequested?: boolean;
    fitDefined?: boolean;
    fitStaged?: boolean;
    fitExecuted?: boolean;
    fitContractViolation?: string | null;
    /** THE FIT EFFECT. `fitReturn` is the hook's own return string (already computed for the KB's
     *  discovery channel). `fitMutatedState` is whether calling it changed
     *  any module-level state — the only channel from `fit` to `rollout`, since the return value is
     *  stringified into findings and discarded — so `false` is a SOUND "this fit cannot have moved
     *  the rollout" and `null` means the question was not settled, never "no". The digests are the
     *  before/after hashes the verdict came from, so a single verdict can be audited rather than
     *  trusted. LOG-ONLY. */
    fitReturn?: string;
    fitMutatedState?: boolean | null;
    fitStateDigestBefore?: string | null;
    fitStateDigestAfter?: string | null;
    /** The candidate's `parameters()` result (bounded JSON), its call status, and the identity of
     *  the fit it describes (see `EvalResponse.fitParameters`). LOG-ONLY. */
    fitParameters?: unknown;
    fitParametersStatus?: EvalResponse["fitParametersStatus"];
    fitIdentity?: EvalResponse["fitIdentity"];
    message: string;
    /** THE SELECTION-HORIZON AMPLITUDE BAND: the gate input, and the bounds it was read against.
     *
     *  `tempVarRatioMin` is per scored field the predicted/true temporal-std ratio sample-meaned over
     *  ICs, then MINned over fields — the quantity the band at `criterion.ts` actually tests. It is a
     *  DIFFERENT aggregation from the KB's `tvrMinObs` (= `tempVarRatioMinIcObs`, min over ICs); the
     *  two disagree, so they must never be read as each other.
     *
     *  Recorded per attempt because without it a rejection cannot be attributed: with no record of
     *  its input a `rejected (execution)` from the band is indistinguishable from
     *  a shape/finite failure.
     *
     *  `ampBand` is the EFFECTIVE band this attempt was gated against (`"off"` = no band), so a
     *  widened-band run is self-describing in its own trace. */
    tempVarRatioMin?: number | null;
    tempVarRatioMean?: number | null;
    ampBand?: { lo: number; hi: number } | "off";
    /** The per-IC OBSERVATION facets (`*IcObs`) of the selection eval, log-only: `tempVarRatioMinIcObs`
     *  is the min over ICs (the KB's `tvrMinObs`), a different aggregation from the band input
     *  `tempVarRatioMin` (min over scored fields, sample-meaned over ICs). They disagree when one IC
     *  is frozen among healthy ones, so they are recorded side by side under distinct names. */
    tempVarRatioMinIcObs?: number | null;
    tempVarRatioMaxIcObs?: number | null;
    phaseTrackMinIcObs?: number | null;
    spectralMaxIcObs?: number | null;
    /** Structured numeric diagnostics (per-field / spectral / conservation / stability). */
    errorTrace?: Record<string, unknown>;
  };
  decision: { admitted: boolean; tier: McTier; superseded: string[]; analysisId: string | null };
  /** Set when an ADMITTED candidate's scored metrics were numerically indistinguishable from its
   *  parent's — a new program (new code hash, often much larger) that computes the same trajectory.
   *  Names the parent, which rule fired, exactly which metric keys were compared and the largest
   *  relative difference among them, so the verdict is auditable from the record alone.
   *
   *  Absent on rejections, on roots, and on every increment that moved a number — the field
   *  appearing at all IS the signal, like `parentDeclarationWaived`. EXPOSURE ONLY: recorded and
   *  shown to the next iteration; no gate, objective, admission or parent-choice path reads it. */
  inertIncrement?: import("./inertIncrement.js").InertIncrement;
  /** The staged rollout this record's evaluation RETAINED, relative to `rollouts/`, or null
   *  (no rollout directory, an eval that never dumped, or a rejection the ring did not keep). A
   *  simulation id is allocated from the admitted count, so several records share one — this names
   *  the artifact belonging to THIS evaluation, which is otherwise only recoverable by matching the
   *  npz's carried `val_rmse` against the trace.
   *
   *  An ADMITTED artifact is a bare basename in `rollouts/`; a RETAINED REJECTION is
   *  `rejected/<basename>`. Rejections live in a bounded per-dataset ring, and trace lines are never
   *  rewritten, so a `rejected/...` name in an older record may have since been evicted — readers
   *  must existence-check the path rather than assume it resolves. */
  rolloutArtifact?: string | null;
  /** Validated generation hypothesis and the evidence actually delivered. */
  proposal?: import("../protocol/proposalProtocol.js").EvidenceProposal;
  exposedObservationIds?: string[];
  /** Per-repair record: the rejection, the pre-repair code digest and the artifacts that repair
   *  removed. */
  preflightRepairs?: Array<{
    reason: string; originalCodeSha256: string | null; removed?: string[];
  }>;
  /** Set when preflight WAIVED the parent-count contract rather than rejecting the candidate — the
   *  modes where the loop, not the `# PARENT:` header, owns the parent. Absent on every attempt that
   *  declared as asked and on every mode where the declaration is binding, so this field appearing
   *  at all is the signal that an iteration proceeded on a degraded declaration. */
  parentDeclarationWaived?: { expected: "none" | "one"; received: number };
  /** Set when the repair round's `proposal.json` still failed and the candidate was evaluated
   *  without a proposal; `reason` is the last rejection. Absent on every other attempt. */
  proposalWaived?: { reason: string };
  /** Keys the preflight removed from `proposal.json` and `expectedChanges` values it read as a
   *  direction. Absent when the file matched the schema as written. */
  proposalNormalization?: import("../protocol/proposalProtocol.js").ProposalNormalization;
  /** The `# ADOPT: <Package>` this attempt declared (the library-adoption hatch) and whether the
   *  byte-cap exemption fired. Absent when nothing was declared. */
  libraryAdoption?: { package: string; capExempt: boolean };
  /** Change kind against the parent, fit effect, and change-kind refusals of this attempt. */
  exploration?: AttemptExploration;
  /** Image feedback staged for this attempt + whether the agent's own log shows any sign of reading
   *  it. Present whenever any image was staged; absent when none was, so a text-only attempt is
   *  unchanged. The framework renders per-channel PNGs and the prompt tells the agent to open them,
   *  but delivery is by REFERENCE — a file plus an instruction — so completion depends on the
   *  provider. Until this rode the trace, a run's artifacts could not answer "was it ever opened?"
   *  in EITHER direction, which made every claim about vision feedback unfalsifiable. Observability
   *  only: never a metric, never read by the gate, selection, or any objective. */
  imageFeedback?: import("../analysis/imageFeedback.js").ImageFeedback;
  timingMs: { agent: number; eval: number; confirm?: number; selection?: number; summary?: number };
  /** Token usage parsed from the agent transcript (best-effort; kept in the trace line).
   *
   *  ⚠️ This is call 2's usage ONLY. An iteration makes up to THREE framework agent calls, and
   *  summing them into one number would make the per-iteration token series unattributable — the
   *  selection and summary calls have their own slots in `auxCalls` below. Anything reporting a
   *  per-iteration total has to add them up explicitly, which is the point. */
  tokens?: import("../analysis/tokens.js").TokenUsage | null;
  /** The iteration's AUXILIARY agent calls — selection (call 1) and summary (call 3) — each with its
   *  own prompt, provenance and token count.
   *
   *  Kept per call rather than merged because they answer different questions and fail
   *  independently: a run where the summary call times out every iteration and the selection call
   *  never does is a completely different diagnosis from one where the reverse is true, and a merged
   *  record cannot tell them apart. `prompt` is stripped from `trace.jsonl` into
   *  `attempts/<uuid>/prompt_selection.md` / `prompt_summary.md`, exactly as call 2's is, and so are
   *  the REPLY (`reply_<call>.md`), the repair prompt (`prompt_<call>_repair.md`) and the agent's
   *  working log (`agent_log_<call>.log`). The trace keeps their byte counts, so "the call returned
   *  nothing" stays greppable across runs without opening every attempt directory. */
  auxCalls?: {
    selection?: import("../analysis/iterationCalls.js").AuxCallRecord;
    summary?: import("../analysis/iterationCalls.js").AuxCallRecord;
  };
  /** What the SELECTION call decided, when it ran. Recorded so a parent choice is attributable to
   *  the turn that made it rather than inferred from the lineage afterwards. */
  selection?: {
    /** The parent it chose, real id, after de-aliasing and validation against the offered tree. */
    parentId: string | null;
    /** Did it rewrite the dataset description this turn? */
    wroteDescription: boolean;
    /** Did it add this iteration's `selection` entry to the development journal? */
    wroteJournal: boolean;
    /** Present ONLY when the call ran and produced no usable parent, naming why and what the loop
     *  built on instead. Selection is advisory: a failed, empty or un-offered answer degrades the
     *  iteration to the `latestAdmitted` parent rather than costing it its generation call, and this
     *  is where that degradation is visible. `parentId` null = there was nothing admitted to fall
     *  back to either, so the iteration legitimately started a root. */
    fallback?: {
      reason: "call_failed" | "no_parent_proposed" | "parent_not_selectable";
      parentId: string | null;
    };
  };
  /** What the EVALUATION call wrote, when it ran: the stored summary (admitted) or the `tried`
   *  journal entry (rejected). Verbatim, in REAL-id space, as stored. */
  summary?: { text: string; target: "simulation" | "journal" };
  candidateCode: string;
  /** Full packed bundle is stripped from trace.jsonl and retained under the immutable attempt. */
  capabilityBundle?: import("../protocol/capabilityProtocol.js").PackedCapabilityBundle;
  /** The candidate's language (`python` default | `julia`), so the
   *  bundle persists the source under the CORRECT extension (`candidate.jl` for julia, not a
   *  mislabelled `.py`). Sourced from `result.candidate.language`. */
  language?: string;
  /** Agent transcript (stdout); stripped from the trace line + saved to the attempt's transcript.log. */
  transcript?: string;
  /** Agent working log (codex.log/claude.log); stripped + saved under the attempt directory. */
  agentLog?: string;
  /** Codex rollout (token_count); stripped + saved under the attempt directory. */
  agentRolloutLog?: string;
  /** Exact rendered prompt, stripped from trace.jsonl and stored under attempts/<uuid>/prompt.md. */
  prompt?: string;
  promptProvenance?: import("../analysis/method.js").PromptProvenance;
  executionProvenance?: import("../analysis/method.js").ExecutionProvenance;
  providerAttempts?: import("../analysis/method.js").ProviderAttemptArtifact[];
  /** Every provider session of the generation call, per framework round and wrapper attempt. The
   *  bundle writes each to `attempts/<uuid>/provider_generation/round-<R>.retry-<NNN>.{log,rollout.jsonl}`
   *  and keeps the metadata in the trace. Absent on records written before rounds were harvested. */
  providerRounds?: import("../analysis/method.js").ProviderRound[];
  /** Wrapper attempt counts over `providerRounds`. */
  wrapperAttempts?: import("../analysis/method.js").WrapperAttemptCounts;
  /** Binary payload is stripped into attempts/<uuid>/observations; trace keeps metadata only. */
  observationArtifact?: import("../analysis/method.js").ObservationArtifact;
  residualArtifact?: import("../analysis/method.js").ResidualArtifact;
  providerCache?: {
    attempts: number;
    inputTokens: number;
    cachedInputTokens: number;
    cachedFraction: number | null;
  };
}

export interface ContextSnapshot {
  datasetId: string;
  descriptionPresent: boolean;
  referenceCount: number;
  rubricPresent: boolean;
  bestSimulationId: string | null;
  relatedSimulationIds: string[];
  crossDatasetSimulationIds: string[];
  deadEndCount: number;
  discoveredCount: number;
  calibrationIds: string[];
  analysisIds: string[];
  treeSimulationIds: string[];
  /** Immutable capability definitions available at context construction / actually surfaced. */
  capabilityHashes?: string[];
  /** Per-metric bests-so-far: the sim id holding the reference value for each key metric.
   *  Reference points, never a scalar objective. Empty when none apply. */
  metricBests?: { metric: string; simulationId: string; value: number }[];
}
