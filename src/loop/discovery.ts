// The discovery loop: SELECT a parent → PRODUCE a candidate → EVALUATE → GATE → RECORD
// (docs/design.md, "The search loop"). Each dependency (KB, eval client, analysis method) is
// injected, so this is testable with fakes and no subprocess.

import type { KB } from "../kb/store.js";
import { defaultBattery } from "../kb/metricRegistry.js";
import type { EvalClient } from "../eval/client.js";
import { EvalResponse } from "../protocol/evalProtocol.js";
import type { AnalysisMethod, TreeNode } from "../analysis/method.js";
import { parseAdoptDeclaration } from "../analysis/libraryAdoption.js";
import { extractFit, parseDeclaredOperator, parseParentDeclarations } from "../analysis/extract.js";
import { attemptChangeKind } from "../analysis/exploration/changeGate.js";
import { attemptExploration, lostCause } from "../analysis/exploration/record.js";
import {
  computeBandProfile, bandProfileMetrics, computeHorizonProfile, horizonProfileMetrics,
  horizonProfileNote, type BandProfile, type HorizonProfile,
} from "../analysis/horizonProfile.js";
import { diagnoseDirection } from "../analysis/diagnose.js";
import type { AuxCallRecord, SelectionMethod, SummaryMethod } from "../analysis/iterationCalls.js";
import { replyIsProgramNotProse } from "../analysis/summaryPrompt.js";
import {
  evaluateMc, tierLabel, ADMISSION_TIER, AMP_BAND,
} from "../selection/criterion.js";
import { selectionHorizonFor, TERMINAL_HORIZON, terminalHorizonFor } from "../selection/windowSchedule.js";
import { query as lexicalQuery } from "../retrieval/lexical.js";
import { crossDatasetSimulations } from "../retrieval/crossDataset.js";
import { deliversStaticFields } from "./staticFields.js";
import { verboseLog } from "../util/verbose.js";
import { DEFAULT_SIMULATION_LANG } from "../protocol/simulationLang.js";
import type { RunSpec } from "../protocol/runspec.js";
import { assessExpectedChanges, type EvidenceProposal } from "../protocol/proposalProtocol.js";
import type { IterationLog, DiscoveryResult, TraceEvent, RunStatus, RunCursor, LoopCarry } from "./types.js";
import { isSolved, type SolvedVerdict } from "./solved.js";
import { formatHeldOutTest, recordHeldOutTest, type HeldOutTestReport } from "./heldOutTest.js";
import {
  forecastSkillBests, forecastSkillMetrics, forecastSkillRows, pickForecastSkill,
} from "../analysis/forecastSkill.js";
import { activeGoal } from "../goal/goal.js";
import { goalMetricRows, goalPromptView, pickGoalMetrics } from "../goal/prompt.js";
import { INFRA_FAILURE_ABORT_AFTER, INFRASTRUCTURE_FAILURE_STATUS, isInfrastructureFailure } from "./infraFailure.js";
import { STALL_ABORT_AFTER, STALLED_SEARCH_STATUS, StallGuard } from "./stallGuard.js";
import {
  detectInertIncrement, type InertIncrement, type InertIncrementFeedback,
} from "./inertIncrement.js";
import { IterationUndo, PROVIDER_USAGE_LIMIT_STATUS, ProviderUsageLimitError, usageLimitOf, type UsageLimitStop } from "../analysis/usageLimit.js";
import { callUsage } from "../analysis/callUsage.js";
import type { PhaseContext, PhaseEvent } from "./progress.js";
import { AGENT_FAILURE_STATUS, AgentFailureError } from "../agents/failure.js";
import {
  afterIterationError, agentFailureRunError, evaluatorRunError, failedCallsRunError, formatRunError, stalledSearchRunError,
  usageLimitRunError,
  withContinuation,
  type RunError,
} from "./runError.js";
import type { FailedCall } from "./types.js";
import { flattenFitParameters } from "../analysisContent/facts.js";
import type { WriteupMappingTask } from "../analysisContent/prompts.js";
import type { WriteupDiscoveriesTask, WriteupMappingPort } from "../analysisContent/writeup.js";
import { nextVersionNumber, versionId, versionLabel } from "../util/versionIds.js";

/** Iterations in a row that end with a failed agent call before the run stops. */
const STOP_AFTER_FAILED_CALLS = 2;
export const FAILED_AGENT_CALLS_STATUS = "failedAgentCalls" as const;
/** Exit code of a run stopped by the failed-call stop (23 and 24 are the infrastructure and stall stops). */
export const FAILED_AGENT_CALLS_EXIT_CODE = 25;
/** Stops after which the run can continue from its knowledge base (the cursor is not done). */
const RESUMABLE_STOPS: ReadonlySet<string> = new Set([PROVIDER_USAGE_LIMIT_STATUS, FAILED_AGENT_CALLS_STATUS, AGENT_FAILURE_STATUS]);
import { controlsInfrastructureFailure, controlsMetricWorkerFailure, evaluateInBandControls, type InBandControls } from "./inBandControls.js";
import { REJECTED_ROLLOUT_RETENTION, retainRejectedRollout, stagedRolloutPath } from "./rolloutStaging.js";
import { renderAnimation } from "../viz/animate.js";
import { createHash, randomUUID } from "node:crypto";
import { basename, dirname, join } from "node:path";
import { existsSync, rmSync } from "node:fs";
import { withProblemProtocol } from "../eval/protocolClient.js";
import { predictProtocol } from "../protocol/problemProtocol.js";
import { refitTableLines } from "../analysis/predictContract.js";
import { refitVersions } from "../analysis/refitSelection.js";
import { evaluatePredictControl, evaluatePredictRefits, isPredictDataset, PREDICT_SWITCHED_OFF, protocolIterationOverrides,
  type PredictRefitReading } from "./predictProtocol.js";

export interface LoopDeps {
  kb: KB;
  evalClient: EvalClient;
  /** Call 2 of 3 — candidate generation. */
  method: AnalysisMethod;
  /** Call 1 of 3 — parent selection + KB curation. Absent (unit tests): no selection call runs and an
   *  iteration builds on nothing. */
  selector?: SelectionMethod;
  /** Call 3 of 3 — the per-candidate write-up. Absent ⇒ no summaries are written, and the loop is
   *  byte-identical to the two-call shape. */
  summarizer?: SummaryMethod;
}

export interface IterationParams {
  /** `predict` datasets: the validation RMSE of the train-mean control (`loop/predictProtocol.ts`). */
  predictControlValRmse?: number | null;
  datasetId: string;
  /** This dataset's OWN iteration index (0-based), as distinct from the run-global `iteration`.
   *  The selection call is skipped at 0 — there is no tree to choose from — and a global index
   *  would make that skip land on the wrong dataset in a multi-dataset run. */
  datasetIteration?: number;
  /** The run continues a previous KB (`--previous-kb`): a dataset's first iteration then
   *  runs the selection call when the archive already holds versions of it. */
  continuation?: boolean;
  agent: string;
  /** Global iteration index, for logging. */
  iteration: number;
  /** Per-dataset mutable holder of the last ADMITTED attempt's retained selection rollout, carried
   *  across iterations by runDiscovery: the workbench renders the candidate residual card from it. */
  visionState?: {
    lastAdmitted?: { id: string; rolloutPath: string };
    lastAdmittedTrain?: { id: string; rolloutPath: string };
  };
  /** Per-dataset mutable holder of the HORIZON-RESOLVED reading of the agent's own last SCORED
   *  attempt, carried across iterations by runDiscovery — the same pattern as `visionState` and for
   *  the same reason: a rejected candidate is not in the KB, and on a strictly-gated run (the
   *  zero-admission tensor_ds arms) that is every candidate, so a KB-sourced curve would show the
   *  agent nothing. `runIteration` reads `.last` for this iteration's prompt, then overwrites it with
   *  this iteration's own curve. Undefined = the exposure is off (byte-identical prompts). */
  horizonState?: { last?: { simulationId: string; profile: HorizonProfile; band?: BandProfile | null } };
  /** Per-dataset mutable holder of the last ADMITTED candidate's inert-increment verdict, carried
   *  across iterations by runDiscovery like `horizonState`. Set (or cleared) on every admission, so
   *  it describes the most recent admitted increment and nothing older; a rejection in between
   *  leaves it standing, which is correct — the statement is about the last increment that entered
   *  the tree. Undefined = the exposure is off (byte-identical prompts). */
  inertState?: { last?: InertIncrementFeedback };
  /** The analysis method runs the observation workbench (`AnalysisMethod.workbench`): a candidate
   *  needs a validated proposal. */
  workbenchMode?: boolean;
  /** Undo of this iteration's knowledge-base writes when a usage limit stops it (`usageLimit.ts`). */
  undo?: IterationUndo;
  /** Velocity-only scoring: slice preds+targets to the first N channels before EVERY metric
   *  (selection/gate/facets) — velocity-only selection for +p sims. Undefined = full-field. */
  nScoredFields?: number;
  /** The simulation language the agent writes (`julia` default, `python`). Threaded
   *  to the AnalysisContext (prompt + solution file + candidate label) and the eval (julia is
   *  bwrap-gated). */
  modelLang?: string;
  /** The run bundle's `rollouts/` dir. When set, the selection eval STAGES its scored rollout to
   *  `<rolloutDir>/<simId>@<attempt>.npz`; on rejection the loop moves it into the last-K ring at
   *  `<rolloutDir>/rejected/` (admission is decided here, after the eval). Undefined = no artifacts. */
  rolloutDir?: string;
  /** The run's `solvedRmse`, forwarded to the eval so a SOLVING candidate's staged frames are stored
   *  at float32 rather than float16 (see `EvalRequest.dumpRolloutFp32Rmse`). Undefined = fp16 always. */
  solvedRmse?: number;
  /** Ring size for REJECTED candidates' staged rollouts, per dataset (default
   *  `REJECTED_ROLLOUT_RETENTION` = 3; 0 = unlink on rejection). A rejected candidate's rollout
   *  cannot be recovered after the fact, so the most recent few are kept; admitted artifacts are
   *  never touched by the ring. */
  rejectedRetention?: number;
  /** Horizon curriculum: the SELECTION horizon for this iteration, already resolved against
   *  the schedule and the dataset's feasibility cap by runDiscovery. `undefined` ⇒ omit
   *  `rolloutHorizon` from the eval request so the seed-baked horizon applies (the default, and the
   *  only value that preserves an application's per-dataset horizon caps). */
  selectionHorizon?: number;
  /** Optional per-iteration audit sink. Called for every iteration. */
  emitTrace?: (e: TraceEvent) => void;
  /** Called when each agent call of the iteration starts (progress output). */
  onCall?: (kind: AgentCallKind) => void;
  /** Called when each step of the iteration (selection, generation, evaluation, write-up) starts and
   *  ends, with its wall time, its cause when it failed, and an agent call's usage (`progress.ts`). */
  onPhase?: (e: PhaseEvent) => void;
  /** In-band trivial controls: the persistence + homogenizer readings for THIS dataset,
   *  evaluated once per run and passed in so every iteration surfaces them as reference points in the
   *  prompt and trace. Undefined = controls off (byte-identical to before). */
  referenceControls?: InBandControls;
  /** Analysis-content port (on by default unless `--no-analysis-content`): supplies mapping and
   *  discoveries tasks to the write-up call and collects its sections. */
  writeupMapping?: WriteupMappingPort;
  /** True on the last iteration of a dataset's budget, so the write-up call updates `discoveries.md`. */
  lastOfDataset?: boolean;
  /** Video or static media mode for agent analysis (`"none"` by default). */
  analysisMedia?: "none" | "video";
  /** Target frame rate (fps) for analysis video media. */
  analysisMediaFps?: number;
  /** Number of validation initial conditions rendered into the analysis video. */
  analysisMediaCases?: number;
  /** Which validation metrics are surfaced back to the agent (`"full"` by default, or `"minimal"`). */
  metricsFeedback?: "full" | "minimal";
}

/** A candidate defines a `fit()` → its train RMSE is meaningful (post-fit, in-sample) and worth
 *  scoring + feeding back; otherwise the train rollout is skipped (selection is val; an unfitted
 *  scheme's train RMSE just duplicates val). Regex is enough — a stray "def fit(" in a comment only
 *  costs one extra train rollout, never a wrong score.
 *
 *  The patterns are language-aware. A Julia candidate writes `function fit(train)`, which a
 *  Python-only `/\bdef\s+fit\s*\(/` cannot match; `reEvalSplits` would then return `["val"]`,
 *  `runner.py` would not write `train_fit.npz`, and the child's
 *  `callable(fit) and exists(train_fit.npz)` gate would fail on the FILE with no log line. The
 *  candidate would be scored on its UNFITTED FALLBACK: a different program from the one its author
 *  wrote.
 *
 *  Both Julia definition forms are matched. The long form shares the `\b…\s+fit\s*\(` shape with
 *  Python. The SHORT form (`fit(train) = …`) needs its own anchored pattern, because a bare
 *  `fit\s*\(` would also match every CALL to a function named `fit` — so it is pinned to the start
 *  of a line and required to be an ASSIGNMENT, which no call site is. `bestfit(x) = x` is rejected
 *  by the leading `\b`; `p = fit(w)` is rejected by the line anchor. */
const FIT_DEFINITION = [
  /\b(?:def|function)\s+fit\s*\(/,                       // python `def fit(`, julia `function fit(`
  /^[ \t]*fit\s*\([^)\n]*\)\s*(?:::[^\n=]*)?=(?!=)/m,    // julia short form `fit(train) = …`
];

export function definesFit(runCode: string): boolean {
  return FIT_DEFINITION.some((re) => re.test(runCode));
}

/** The capability twin of `definesFit`: a manifest-declared `fit` symbol means the bundle fits, even
 *  though the mirrored entrypoint `runCode` may carry no `def fit(`. Exported for the KB-curation
 *  re-eval path, which must decide `train`-split inclusion the same way the loop does. */
function definesCapabilityFit(
  capabilityBundle: import("../protocol/capabilityProtocol.js").PackedCapabilityBundle | null | undefined,
): boolean {
  return capabilityBundle?.manifest.runtime.fit !== null
    && capabilityBundle?.manifest.runtime.fit !== undefined;
}

/** Splits for a RE-EVALUATION of an already-admitted candidate (confirm-seeds, KB curation).
 *
 *  `fit()` runs ONLY when `train` is among the requested splits — `runner.py` writes `train_fit.npz`
 *  only then, and `simulation_runner.py` gates `fit()` on that file. A `fit: true` flag without
 *  `train` is therefore a SILENT NO-OP, and the re-eval grades the candidate's unfitted fallback: a
 *  different program than the one admitted. Every re-evaluation path (gate, held-out test,
 *  confirm-seeds, KB curation) needs this rule, so it lives here once.
 *
 *  `val` stays FIRST: selection is `val > test > first`, and both `rollout_horizon` and the
 *  `val*Penalty` facets are computed on the SELECTION split — which is the split these paths score.
 */
export function reEvalSplits(
  _runCode: string,
  _capabilityBundle?: import("../protocol/capabilityProtocol.js").PackedCapabilityBundle | null,
): string[] {
  return ["val", "train"];
}

/** The eval `objective` of a candidate evaluation. The problem definition decides: the runner sets
 *  objectiveScore from the `objective` function of the dataset's metric hook when the hook defines
 *  one, else objectiveScore is the validation RMSE, so the single selector (`kb.bestSimulation`)
 *  reports the best candidate on the problem's objective. */
export function evalObjective(): "application" {
  return "application";
}

/** Resolve only the metrics a workbench proposal declared from the sanitized selection response.
 * Rejected candidates never receive confirmation or held-out scoring, but their measured val facets
 * still have to close the hypothesis loop. Boolean facets use the same 1/0 representation as the KB. */
function proposalMetricSnapshot(
  ev: EvalResponse,
  expectedChanges: EvidenceProposal["expectedChanges"],
): Record<string, number> {
  const out: Record<string, number> = {};
  const response = ev as unknown as Record<string, unknown>;
  for (const metric of Object.keys(expectedChanges)) {
    const value = response[metric];
    if (typeof value === "number" && Number.isFinite(value)) out[metric] = value;
    else if (typeof value === "boolean") out[metric] = value ? 1 : 0;
    else if (metric === "codeGenuine") {
      if (ev.codeGenuineness === "genuine") out[metric] = 1;
      else if (ev.codeGenuineness === "persistence" || ev.codeGenuineness === "replay"
               || ev.codeGenuineness === "julia-decoupled") out[metric] = 0;
    }
  }
  return out;
}

/** The most-recently-admitted active node (by createdAt, id as tiebreak): the parent of an iteration
 *  whose selection call gave none. Null when the tree is empty (iter 0). */
function latestAdmitted(kb: KB, datasetId: string) {
  const active = kb.listSimulations({ datasetId });
  if (active.length === 0) return null;
  return active.reduce((a, b) =>
    (b.createdAt > a.createdAt || (b.createdAt === a.createdAt && b.id > a.id)) ? b : a);
}

/** `--library-adoption=hatch`: has this node, or any ancestor, already declared `# ADOPT:`? Derived
 *  from the stored candidate SOURCE rather than a separate flag column, so the witness for "this
 *  lineage spent its adoption increment" is the same header the agent wrote and the bundle keeps in
 *  `attempts/<id>/candidate.jl`. Cycle-safe + memoised. */
function lineageAdopted(
  kb: KB, id: string, memo = new Map<string, boolean>(), seen = new Set<string>(),
): boolean {
  const cached = memo.get(id);
  if (cached !== undefined) return cached;
  if (seen.has(id)) return false; // cycle guard (lineage should be acyclic; never loop)
  seen.add(id);
  const self = parseAdoptDeclaration(kb.getSimulation(id)?.runCode ?? "").pkg !== null;
  const adopted = self || kb.parentsOf(id).some((p) => lineageAdopted(kb, p, memo, seen));
  seen.delete(id);
  memo.set(id, adopted);
  return adopted;
}

/** The ids whose lineage has spent the adoption increment — the ids a `# PARENT:` declaration
 *  names, which is what preflight compares against. */
function adoptionSpentParents(kb: KB, datasetId: string): Set<string> {
  const memo = new Map<string, boolean>();
  const spent = new Set<string>();
  for (const sim of kb.listSimulations({ datasetId })) {
    if (lineageAdopted(kb, sim.id, memo)) spent.add(sim.id);
  }
  return spent;
}

/** A concise view of the whole ACTIVE tree for the selection call. Each node carries its lineage,
 *  the direction judgment of its analysis and its structure facets; `isCheat` (analysis
 *  failureMode = cheat_signature) marks nodes held out of the selectable pool. */
function buildTree(kb: KB, datasetId: string, o?: { includeSummary?: boolean; minimalMetrics?: boolean }): TreeNode[] {
  const active = kb.listSimulations({ datasetId });
  const goalView = goalPromptView(activeGoal(datasetId));
  const minimal = o?.minimalMetrics === true;
  return active.map((m) => {
    const a = m.createdByAnalysisId ? kb.getAnalysis(m.createdByAnalysisId) : null;
    const failureMode = a?.failureMode ?? "unknown";
    const node: TreeNode = {
      id: m.id,
      parents: kb.parentsOf(m.id),
      tags: m.tags,
      failureMode,
      recommendedOperator: a?.recommendedOperator ?? "unknown",
      isCheat: failureMode === "cheat_signature",
    };
    // Goal metrics and training RMSE are shown on every row.
    const goalMetrics = pickGoalMetrics(goalView, m.metrics);
    if (goalMetrics) node.goalMetrics = goalMetrics;
    if (typeof m.metrics.trainRmse === "number") node.trainRmse = m.metrics.trainRmse;
    if (o?.includeSummary && m.notes?.trim()) {
      node.summary = m.notes.trim();
    }
    if (typeof m.metrics.valRmse === "number") node.valRmse = m.metrics.valRmse;
    if (!minimal) {
      // Goal metrics are shown on every row.
      const goalMetrics = pickGoalMetrics(goalView, m.metrics);
      if (goalMetrics) node.goalMetrics = goalMetrics;
      if (typeof m.metrics.valDynamicsPenalty === "number") node.dyn = m.metrics.valDynamicsPenalty;
      if (typeof m.metrics.valSpectralPenalty === "number") node.spectral = m.metrics.valSpectralPenalty;
      // DEPTH + COLLAPSE. Surfaced with the other per-node facets because the archive view is where
      // a parent is chosen, and "low RMSE" and "still tracking the truth at depth" are different
      // facts: a low-RMSE node can be numerically indistinguishable from a constant field at depth.
      if (typeof m.metrics.terminalVariancePenalty === "number") node.termVar = m.metrics.terminalVariancePenalty;
      if (typeof m.metrics.terminalStateCorrelationMin === "number") node.stateCorr = m.metrics.terminalStateCorrelationMin;
      if (typeof m.metrics.valStructuralAmplification === "number") node.amp = m.metrics.valStructuralAmplification;
      // Application metrics (a dataset's metric hook), validation only. Absent on other datasets.
      const skill = pickForecastSkill(m.metrics);
      if (skill) node.forecastSkill = skill;
    }
    return node;
  });
}

/** Pick related active simulations for context. Lexical overlap on notes/tags surfaces the
 *  topically-nearest nodes, but that query is the (static) dataset description, so on its own it
 *  returns the same first admitted sims at every iteration and never shows newer nodes. Blend in the
 *  most RECENT admitted nodes so the surfaced set refreshes every iteration. */
function relatedSimulations(kb: KB, datasetId: string, queryText: string, k = 5) {
  const active = kb.listSimulations({ datasetId });
  const byId = new Map(active.map((m) => [m.id, m]));
  const ranked = lexicalQuery(
    queryText, active.map((m) => ({ id: m.id, text: `${m.tags.join(" ")} ${m.notes}` })), k,
  ).map((r) => r.id);
  // createdAt-ascending → the tail is the freshest. Half the slots go to lexical relevance, the rest
  // to recency, deduped in that priority order; this keeps the topical anchors while never letting the
  // list ossify. Order preserved so the prompt reads relevance-first, then new arrivals.
  const recent = active.slice(-k).map((m) => m.id).reverse();
  const chosen: string[] = [];
  for (const id of [...ranked.slice(0, Math.ceil(k / 2)), ...recent, ...ranked]) {
    if (!chosen.includes(id)) chosen.push(id);
    if (chosen.length >= k) break;
  }
  return chosen.map((id) => byId.get(id)!).filter(Boolean);
}

/** The per-metric reference bests. For a curated set of key metrics, the active node that scores
 *  best on THAT metric alone, with its id and value — surfaced as REFERENCE POINTS, never a scalar
 *  objective. Without a single "best", a run can end worse than its own best with no signal that it
 *  regressed. This gives the signal WITHOUT a scalar to optimize: it says "the lowest val RMSE so far was on <dataset>-v<n>", per metric,
 *  so the agent can choose to return to a better ancestor — a decision, not a target. */
const METRIC_BESTS: { metric: string; label: string; kind: "min" | "max" | "toward1" }[] = [
  { metric: "trainRmse", label: "lowest train RMSE", kind: "min" },
  { metric: "valRmse", label: "lowest val RMSE", kind: "min" },
  { metric: "terminalStateCorrelation", label: "best terminal state correlation (→1)", kind: "toward1" },
  { metric: "valStructuralAmplification", label: "closest structural amplification (→1)", kind: "toward1" },
  { metric: "terminalVariancePenalty", label: "lowest terminal variance penalty", kind: "min" },
  { metric: "valDynamicsPenalty", label: "lowest dynamics penalty", kind: "min" },
];

export interface MetricBest {
  metric: string;
  label: string;
  simulationId: string;
  value: number;
}

function metricBests(kb: KB, datasetId: string, o?: { minimalMetrics?: boolean }): MetricBest[] {
  const active = kb.listSimulations({ datasetId });
  const out: MetricBest[] = [];
  const specs = o?.minimalMetrics
    ? METRIC_BESTS.filter((m) => m.metric === "valRmse")
    : [...METRIC_BESTS, ...forecastSkillBests()];
  // Application display files add their own best-so-far lines; a key no simulation carries adds none.
  for (const { metric, label, kind } of specs) {
    let best: { id: string; value: number; score: number } | null = null;
    for (const m of active) {
      const v = m.metrics[metric];
      if (typeof v !== "number" || !Number.isFinite(v)) continue;
      const score = kind === "min" ? v : kind === "max" ? -v : Math.abs(v - 1);  // lower = better
      if (best === null || score < best.score) best = { id: m.id, value: v, score };
    }
    if (best) out.push({ metric, label, simulationId: best.id, value: best.value });
  }
  return out;
}

export async function runIteration(deps: LoopDeps, p: IterationParams): Promise<IterationLog> {
  const { kb, method } = deps;
  // Every request carries its dataset's protocol (`eval/protocolClient.ts`).
  const evalClient = withProblemProtocol(deps.evalClient, kb);
  const dataset = kb.getDataset(p.datasetId);
  if (!dataset) throw new Error(`runIteration: unknown dataset '${p.datasetId}'`);
  // Identity exists before generation, evaluation, admission, or simulation-id allocation. It never
  // changes when the same simulation sequence is retried or rejected.
  const attemptId = randomUUID();
  // The run's simulation language. `runDiscovery` passes the spec's value; a caller that omits it gets
  // the run default, the value `RunSpec.modelLang` falls back to.
  const modelLang = p.modelLang ?? DEFAULT_SIMULATION_LANG;
  const minimal = p.metricsFeedback === "minimal";
  const videoMedia = p.analysisMedia === "video" && !isPredictDataset(dataset);

  // 1. CONTEXT. The parent the modification call builds on is chosen by the selection call at the top
  // of the iteration (call 1), from the whole active tree of the dataset. Every admitted version stays
  // active, so the search can return to an ancestor a later branch abandoned. Cheat-flagged nodes
  // (analysis failureMode = cheat_signature) are shown but held out of the selectable pool.
  const tree = buildTree(kb, p.datasetId, { includeSummary: videoMedia, minimalMetrics: minimal });
  const related = relatedSimulations(kb, p.datasetId, dataset.description ?? dataset.id);
  const crossSimulations = crossDatasetSimulations(kb, p.datasetId, 3);

  // The run's scientific goal: fixed for the run, shown in all three calls. Undefined without one,
  // which leaves every prompt as before.
  const goalView = goalPromptView(activeGoal(p.datasetId), p.referenceControls?.persistence.forecastSkill);

  // Surface the dataset's reusable calibrations + prior analyses IN-CONTEXT, so the agent adapts
  // them directly instead of a multi-step CLI search.
  const calibrations = kb.listCalibrations({ datasetId: p.datasetId }).slice(0, 3)
    .map((c) => ({ id: c.id, code: c.code, findings: c.findings }));
  const analyses = kb.listAnalyses({ datasetId: p.datasetId }).slice(-3)
    .map((a) => ({
      id: a.id,
      findings: a.findings,
      diagnostics: a.diagnostics,
      failureMode: a.failureMode,
      recommendedOperator: a.recommendedOperator,
    }));

  // 2-3. ANALYSIS (produces one candidate simulation)
  // Per-metric bests-so-far: reference points, never a scalar objective.
  const perMetricBests = metricBests(kb, p.datasetId, { minimalMetrics: minimal });
  // The capability SHELF, scoped to this dataset; each entry reports the dataset it originated on.
  //
  // The RUN's language also scopes it. A capability whose
  // `manifest.runtime.language` differs from the request is a HARD PREFLIGHT FAILURE in the child
  // (`simulation_runner.py`: `capability runtime language 'python' != request language 'julia'`;
  // `capability_bundle.py` likewise for `uses`), so an off-language definition is not a worse option
  // on the shelf — it is an attempt destroyed before any numerical work happens. The shelf is capped
  // at 8 and ranked purely by reuse evidence, and the KB is carried across runs BY DESIGN, so a
  // shelf without the language filter on a julia run in a python-majority KB could be 8/8 unusable.
  // Ranking cannot fix that; only scoping can.
  const capabilityInventory = kb.listCapabilityShelf({ datasetId: p.datasetId, language: modelLang });
  const storedObservations = p.workbenchMode
    ? kb.listObservations({ datasetId: p.datasetId, status: "complete" }).slice(-12)
        
    : [];
  // ═══ CALL 1 of 3 — SELECTION ══════════════════════════════════════════════════════════════════
  // Never runs on a dataset's FIRST iteration: there is no tree
  // to choose from and nothing has been tried yet, so the call would have no input and no output.
  //
  // It reads the whole KB for this dataset and returns three things: a rewritten description, a
  // rewritten development log, and the parent for call 2.
  //
  // The framework remains the single KB writer: the call's stdout is parsed control-plane-side and
  // written through `kb.*`. It is never handed a curation verb.
  //
  // Best-effort: if the call fails, the iteration proceeds with no agent-chosen parent (a root) and
  // the KB text unchanged. A failed review must not cost the run its generation call.
  const selectionT0 = Date.now();
  let selectionCall: AuxCallRecord | undefined;
  let selectedParentFromCall: ReturnType<KB["getSimulation"]> = null;
  let selectionWroteDescription = false;
  let selectionWroteJournal = false;
  /** Why the selection call produced no usable parent, when it ran and did not. */
  let selectionUnusable: "call_failed" | "no_parent_proposed" | "parent_not_selectable" | null = null;
  // A dataset's first iteration and any iteration while the KB holds no admitted simulation for
  // this dataset have no tree to choose from. In a run that continues a previous KB
  // (`--previous-kb`), the archive already holds versions and the first iteration selects a parent
  // like any other. Every other run, including one that lists a dataset twice, keeps the earlier
  // rule.
  const hasAdmitted = deps.kb.listSimulations({ datasetId: p.datasetId }).length > 0;
  const runSelection = hasAdmitted
    && ((p.datasetIteration ?? p.iteration) > 0 || p.continuation === true)
    && deps.selector !== undefined;
  if (runSelection) {
    p.onCall?.("selection");
    p.onPhase?.({ phase: "selection", state: "start" });
    const out = await deps.selector!.select({
      agent: p.agent,
      attemptId,
      datasetId: p.datasetId,
      description: dataset.description,
      // The journal is AGENT-AUTHORED: what the search itself worked out is evidence.
      journal: (kb.journalText(p.datasetId) || null),
      tree,
      deadEnds: dataset.deadEnds,
      discovered: dataset.discovered,
      ...(predictProtocol(dataset.protocol)?.refitSplits?.length
        ? { refitTables: ((): string[] => {
            // The parent, the best and the newest versions in full; one line for every other one.
            const active = kb.listSimulations({ datasetId: p.datasetId });
            const parents = new Map((tree ?? []).map((n) => [n.id, n.parents]));
            const { full, others } = refitVersions(active.map((s) => ({ ...s, parents: parents.get(s.id) ?? [] })));
            return [
              ...full.flatMap((s) => refitTableLines({ id: s.id, metrics: s.metrics },
                predictProtocol(dataset.protocol)!.refitSplits!, `### ${s.id}`)),
              ...(others.length ? ["", `Tables of the other ${others.length} versions: \`autosim simulation show <id>\` ` +
                `(${others.map((s) => s.id).join(", ")}).`] : []),
            ];
          })() }
        : {}),
      metricBests: perMetricBests,
      analyses: analyses.map((a) => ({
        id: a.id, findings: a.findings, diagnostics: minimal ? "" : a.diagnostics, failureMode: a.failureMode,
      })),
      referenceControls: !p.referenceControls ? undefined : {
        persistence: {
          trainRmse: p.referenceControls.persistence.trainRmse ?? null,
          valRmse: p.referenceControls.persistence.valRmse,
        },
        homogenizer: {
          trainRmse: p.referenceControls.homogenizer.trainRmse ?? null,
          valRmse: p.referenceControls.homogenizer.valRmse,
        },
      },
      language: modelLang,
      iteration: p.datasetIteration ?? p.iteration,
      fieldNames: dataset.fieldNames,
      ...(goalView ? { goal: goalView } : {}),
      ...(p.metricsFeedback !== undefined ? { metricsFeedback: p.metricsFeedback } : {}),
      ...(p.analysisMedia !== undefined ? { analysisMedia: p.analysisMedia } : {}),
    });
    selectionCall = out.call;
    // With a goal the problem statement is fixed for the run: the rewritten description is kept in
    // the journal entry below and does not replace the dataset description.
    if (out.description && !goalView) {
      const previous = kb.getDataset(p.datasetId)?.description ?? null;
      kb.setDatasetDescription(p.datasetId, out.description);
      p.undo?.push(() => kb.undoIterationWrites(p.datasetId, { description: { previous } }));
      selectionWroteDescription = true;
    }
    if (out.parentId) {
      const realParentId = out.parentId;
      // Honour the choice only if it names a node that was actually OFFERED and is selectable. A
      // free-invented id would otherwise become a dangling lineage edge.
      const offered = (tree ?? []).find((n) => n.id === realParentId && !n.isCheat);
      selectedParentFromCall = offered ? kb.getSimulation(realParentId) : null;
      if (!selectedParentFromCall) selectionUnusable = "parent_not_selectable";
    } else {
      selectionUnusable = out.call.failure ? "call_failed" : "no_parent_proposed";
    }
    // One `selection` journal entry per iteration; earlier entries are never rewritten. It carries
    // the parent the call chose (when that choice was usable) and the description written with it.
    if (out.selection) {
      const written = kb.addJournalEntry({
        datasetId: p.datasetId, iteration: p.iteration, datasetIteration: p.datasetIteration ?? p.iteration,
        kind: "selection", attemptId, parentId: selectedParentFromCall?.id ?? null,
        text: out.selection, description: out.description ? out.description : null,
      });
      if (written) p.undo?.push(() => kb.undoIterationWrites(p.datasetId, { journalIds: [written.entry.id] }));
      selectionWroteJournal = true;
    }
  }
  const selectionMs = runSelection ? Date.now() - selectionT0 : 0;
  if (runSelection) {
    p.onPhase?.({ phase: "selection", state: "end", ms: selectionMs, failure: selectionCall?.failure ?? null, usage: selectionCall?.usage ?? null });
  }
  // A selection call that returned nothing usable must not cost the iteration its lineage.
  //
  // The call exists to LIGHTEN call 2 — an analysis of the whole KB done up front, so the turn that
  // writes code does not also have to read the tree. It is advisory context, not a gate: when it
  // fails, returns no parent, or names a node that was never offered, the iteration still has a
  // perfectly good parent available and should build on it. Falling through to `null` instead makes
  // `stepMode` collapse to `v0` and asks a mid-run iteration for a from-scratch base simulation —
  // the search discards its whole lineage because an ANALYSIS step misfired.
  //
  // The fallback is `latestAdmitted`, the most recent admitted version, so a degraded iteration
  // continues the newest line of work.
  //
  // Scoped to calls that actually RAN. Iteration 0 skips selection deliberately (there is nothing to
  // analyse yet), and a root v0 is the right candidate there — that path keeps its exact semantics.
  const selectionFallbackParent = runSelection && !selectedParentFromCall
    ? latestAdmitted(kb, p.datasetId) : null;
  // The parent call 2 builds on: whatever call 1 chose, else the fallback above; null only when there
  // is genuinely nothing yet to build on (a root).
  const bestSimulation = selectedParentFromCall ?? selectionFallbackParent;
  // ═══ CALL 2 of 3 — MODIFICATION ═══════════════════════════════════════════════════════════════
  const agentT0 = Date.now();
  p.onCall?.("generation");
  p.onPhase?.({ phase: "generation", state: "start" });
  const result = await method.run({
    attemptId,
    ...(predictProtocol(dataset.protocol) ? { predict: predictProtocol(dataset.protocol)! } : {}),
    datasetId: p.datasetId,
    description: dataset.description,
    ...(goalView ? { goal: goalView } : {}),
    staticFieldNames: dataset.staticFieldNames,
    staticFieldsEnabled: deliversStaticFields(dataset),
    availableCapabilities: capabilityInventory,
    agent: p.agent,
    language: modelLang, // python (default) or julia — drives prompt + solution file

    // SEARCH STATE: the parent. The generation turn gets no "best so far" readout: the parent
    // choice was made by the selection call, which saw the whole tree with its metrics as reference
    // points, and a single winner here would impose a scalar objective on the turn that writes code.
    bestSimulation: bestSimulation ? bestSimulation : bestSimulation,
    parentDiagnostics: minimal ? null : (bestSimulation?.createdByAnalysisId
      ? kb.getAnalysis(bestSimulation.createdByAnalysisId)?.diagnostics?.trim() || null
      : null),
    relatedSimulations: related,
    crossDatasetSimulations: crossSimulations,
    deadEnds: dataset.deadEnds,
    discovered: dataset.discovered,
    // The development journal. Re-read from the KB rather than reused from the selection call's
    // return value, so what call 2 sees is what was actually STORED — a cut entry is
    // then visible to it, and a failed selection call leaves the earlier entries in place. Surfaced
    // through the same alias substitution as every other stored text.
    datasetNotes: (kb.journalText(p.datasetId) || null),
    iteration: p.iteration,
    visionDatasetId: p.datasetId, // the dataset id for the renders' data load
    visionFieldNames: dataset.fieldNames, // feed the renders the channels the eval scored
    candidateResidualTarget: p.visionState?.lastAdmittedTrain ?? p.visionState?.lastAdmitted,
    // The horizon-resolved reading of the agent's OWN last scored attempt (search state).
    horizonProfile: minimal ? undefined : p.horizonState?.last,
    // The verdict on the agent's own last ADMITTED increment: did it change the computed
    // trajectory at all? Same class as the horizon reading above — search/measurement state about
    // this run's own work rather than discovered KB content — so it is withheld with the rest of the
    // feedback under `--feedback off` at the point it is SET.
    inertIncrement: p.inertState?.last,
    references: dataset.references, // seeded reference solver = dataset docs
    rubric: dataset.rubric, // component checklist

    // v0 (simplest base) when there's no node to build on yet, else build (one incremental change).
    stepMode: bestSimulation ? "build" : "v0",
    // The `# PARENT:` header restates the parent the loop already holds (call 1's pick), so the loop
    // never needs the header to record lineage and a wrong count is advisory: preflight waives it and
    // the candidate is evaluated rather than thrown away.

    // Which lineages have already spent the library-adoption increment.
    adoptionSpentParents: adoptionSpentParents(kb, p.datasetId),
    calibrations: calibrations, // Track C: in-context reusable fit() code to adapt
    analyses: minimal ? analyses.map((a) => ({ ...a, diagnostics: "" })) : analyses, // in-context diagnoses of why prior sims erred
    observations: storedObservations,
    // In-band trivial controls (P1d): persistence + homogenizer, scored the same way. Surfaced as
    // reference points (never a target).
    referenceControls: !p.referenceControls ? undefined : {
      persistence: {
        trainRmse: p.referenceControls.persistence.trainRmse ?? null,
        valRmse: p.referenceControls.persistence.valRmse,
        valVariancePenalty: minimal ? null : p.referenceControls.persistence.valVariancePenalty,
      },
      homogenizer: {
        trainRmse: p.referenceControls.homogenizer.trainRmse ?? null,
        valRmse: p.referenceControls.homogenizer.valRmse,
        valVariancePenalty: minimal ? null : p.referenceControls.homogenizer.valVariancePenalty,
      },
    },
    // Per-metric bests-so-far.
    metricBests: perMetricBests,
    ...(dataset.promptContract ? { promptContract: dataset.promptContract } : {}),
    ...(p.analysisMedia !== undefined ? { analysisMedia: p.analysisMedia } : {}),
    ...(p.analysisMediaFps !== undefined ? { analysisMediaFps: p.analysisMediaFps } : {}),
    ...(p.metricsFeedback !== undefined ? { metricsFeedback: p.metricsFeedback } : {}),
  });
  const agentMs = Date.now() - agentT0;
  p.onPhase?.({
    phase: "generation", state: "end", ms: agentMs,
    failure: result.candidate.runCode.trim() ? null : (result.candidate.notes ?? "the agent produced no candidate"),
    usage: callUsage("generation", p.agent, result.candidate.providerRounds ?? [], result.candidate.tokens ?? null, agentMs),
  });
  // A usage-limit refusal of the generation call stops the run before anything of it is recorded.
  const generationLimit = usageLimitOf({
    stdout: result.candidate.transcript ?? null,
    exitCode: result.candidate.executionProvenance?.exitCode ?? null, rounds: result.candidate.providerRounds ?? [],
  });
  if (generationLimit) {
    throw new ProviderUsageLimitError("generation", p.agent, generationLimit,
      { ...callUsage("generation", p.agent, result.candidate.providerRounds ?? [], null, agentMs), limitRefusal: generationLimit });
  }
  for (const observation of result.candidate.exposedObservations ?? []) {
    // The analysis layer may use an opaque prompt alias in the record id, but trusted linkage always
    // uses the real dataset id. `Observation` rejects held-out scopes at the schema boundary.
    const added = kb.addObservation({ ...observation, datasetId: p.datasetId });
    p.undo?.push(() => kb.undoIterationWrites(p.datasetId, { observationIds: [added.id] }));
  }

  // Parent choice belongs to the selection call, not to arbitrary source text: a PARENT header can
  // only name a node of the tree offered this iteration, so a header copied verbatim with the parent's
  // code cannot jump a child back to an ancestor.
  const parsedParents = parseParentDeclarations(result.candidate.runCode);
  // Fall back to proposal.json parentSimulationIds when `# PARENT:` is omitted in source so
  // lineage and trace.jsonl keep the agent's declared parent while parentDeclarationWaived still
  // records the source-header omission.
  const proposalParents = (result.candidate.proposal?.parentSimulationIds ?? []).map((id) => ({ id }));
  const declaredParents = parsedParents.ids.length > 0
    ? parsedParents.ids.map((id) => ({ id }))
    : proposalParents;
  let selectedParents: typeof result.parents = [];
  let lineageError: string | null = null;
  // The library seed is framework-written, so there is no agent proposal to be evidence-bearing.
  // Narrow by design: this exempts the SEED ITERATION from the proposal contract and nothing else —
  // every agent candidate in a seeded run, including the one at iteration 1, is held to it. A
  // candidate whose repair-round proposal was waived (`proposalWaived`) passed every other preflight
  // check and is evaluated without a proposal.
  if (p.workbenchMode && !result.candidate.proposal && !result.candidate.proposalWaived) {
    lineageError = result.candidate.notes?.includes("preflight")
      ? result.candidate.notes
      : "workbench candidate missing a validated evidence-bearing proposal";
  }
  if (!lineageError) {
    // Call 1's pick is CONTEXT for call 2, not a binding order. The analysis turn reads the whole KB
    // and recommends a parent so the generation turn does not have to; the generation turn is still
    // the one writing the program, and if it built on a different node the lineage has to record the
    // node it actually built on. The id must name a non-cheat node of the tree offered THIS
    // iteration, so a header
    // copied verbatim out of a parent's source cannot invent an edge. Anything else (no
    // declaration, several, an id that was never offered) falls back to the parent the loop already
    // holds: call 1's pick, or `latestAdmitted` behind it.
    const raw = declaredParents.length === 1 ? declaredParents[0]! : null;
    const offered = raw ? tree.find((node) => node.id === raw.id && !node.isCheat) : undefined;
    if (offered && raw) selectedParents = [{ id: offered.id }];
    else if (bestSimulation) selectedParents = [{ id: bestSimulation.id }];
  } else if (bestSimulation) {
    selectedParents = [{ id: bestSimulation.id }];
  }

  const simulationId = versionId(p.datasetId,
    nextVersionNumber(kb.listSimulations({ datasetId: p.datasetId }).map((s) => s.id)));

  // Change kind against the parent (a measurement, never a refusal).
  const change = attemptChangeKind(bestSimulation?.runCode, result.candidate.runCode,
    result.candidate.language ?? modelLang, predictProtocol(dataset.protocol)?.entry);

  // 4. EVALUATE — access code (dataset KB instance) + comparison harness (seed
  //    KB instance) are supplied to the data plane; the stub eval ignores them.
  //    An eval failure (timeout on a pathological simulation, crashed subprocess,
  //    non-JSON output) must NOT abort the whole run — record a non-runnable
  //    verdict so the minimal condition handles it and the loop continues.
  let ev: EvalResponse;
  const evalT0 = Date.now();
  // STAGE the scored rollout to the bundle for replay-rendering when requested. Staged
  // during the selection eval; the loop keeps it in place iff admitted (below), else moves it into
  // the per-dataset rejected ring. Keyed by ATTEMPT, not by simulation id: `simulationId` is
  // allocated from the ADMITTED count above, so every candidate evaluated between two admissions
  // claims the same id — a shared write path, and a staged npz that cannot be attributed to an
  // iteration. `undefined` => no artifact (no rollout directory).
  const rolloutStage = p.rolloutDir ? stagedRolloutPath(p.rolloutDir, simulationId, attemptId) : undefined;
  const trainRolloutStage = rolloutStage
    ? join(dirname(rolloutStage), `train-${basename(rolloutStage)}`)
    : undefined;
  // Set by the rejection branch: the ring-relative path of the retained artifact, or null. Read by
  // `emitTrace`, which runs after the keep/retain decision.
  let retainedRejected: string | null = null;
  if (!lineageError) p.onPhase?.({ phase: "evaluation", state: "start" });
  if (lineageError) {
    process.stderr.write(`[lineage] ${attemptId}: ${lineageError} — rejected before evaluation\n`);
    ev = EvalResponse.parse({ ran: false, shapeOk: false, finite: false, message: lineageError });
  } else try {
    ev = await evalClient.evaluate({
      simulationId,
      datasetId: p.datasetId,
      runCode: result.candidate.runCode,
      language: result.candidate.language,
      capabilityBundle: result.candidate.capabilityBundle,
      usedCapabilities: result.candidate.usedCapabilities ?? [],
      accessCode: dataset.accessCode,
      comparisonCode: kb.getMeta("comparisonCode") ?? "",
      fieldNames: dataset.fieldNames,
      staticFieldNames: dataset.staticFieldNames,
      exposeStaticFields: deliversStaticFields(dataset),
      dumpRollout: rolloutStage,
      dumpTrainRollout: trainRolloutStage,
      // Store this candidate's viewer frames at float32 if it SOLVES (the bar of the solved stop), so
      // the artifacts worth rendering closely are precisely the ones a claim would be quoted from.
      // Everything else stays fp16; bundles are pulled cross-continent and an unconditional 2x on
      // every candidate buys precision nobody looks at.
      dumpRolloutFp32Rmse: p.solvedRmse,
      // Conditional split scoring (eval cost): score VAL always (selection + gate). Score TRAIN
      // only when the candidate defines fit() — else train RMSE is redundant with val (no fitting)
      // and just costs a rollout. TEST is NOT scored per-candidate; it's scored at run-end on the
      // reported elites (scoreHeldOutTest). OOD is unused by the grid (capability kept in score_splits).
      splits: reEvalSplits(
        result.candidate.runCode, result.candidate.capabilityBundle,
      ),
      fit: true,
      feedback: true,
      objective: evalObjective(),
      nScoredFields: p.nScoredFields,
      // Horizon curriculum: request this iteration's window. Undefined ⇒ key omitted (Zod
      // `.optional()`) ⇒ the runner never sets $AUTOSIM_INTERNAL_RP_HORIZON ⇒ seed-baked horizon, byte-identical.
      rolloutHorizon: p.selectionHorizon,
    });
  } catch (err) {
    ev = {
      ran: false,
      shapeOk: false,
      finite: false,
      staticContextDelivery: "absent",
      trainRmse: null,
      valRmse: null,
      testRmse: null,
      oodRmse: null,
      valPerStepRmse: null,
      trainPerStepRmse: null,
      testPerStepRmse: null,
      oodPerStepRmse: null,
      valPerStepStateCorrelation: null,
      testFrmseLowPerStep: null,
      testFrmseMidPerStep: null,
      testFrmseHighPerStep: null,
      testFrmseLow: null,
      testFrmseMid: null,
      testFrmseHigh: null,
      oodFrmseLowPerStep: null,
      oodFrmseMidPerStep: null,
      oodFrmseHighPerStep: null,
      oodFrmseLow: null,
      oodFrmseMid: null,
      oodFrmseHigh: null,
      objectiveScore: null,
      valVariancePenalty: null,
      valSpectralPenalty: null,
      valSpectralPenaltyUnbounded: null,
      valEnergyFraction: null,
      valEnergyFractionMin: null,
      valEnergyFractionPerField: null,
      scoredFieldNames: null,
      valRmsePerChannel: null,
      trainRmsePerChannel: null,
      testRmsePerChannel: null,
      oodRmsePerChannel: null,
      valEnergyFractionPerChannel: null,
      valTargetHomogenization: null,
      valHomogenizedBaselineRmse: null,
      valDynamicsPenalty: null,
      trainTerminalRmse: null,
      trainVariancePenalty: null,
      trainSpectralPenalty: null,
      trainDynamicsPenalty: null,
      trainEnergyFraction: null,
      trainTerminalStateCorrelation: null,
      codeGenuineness: null,
      tempVarRatioMean: null,
      tempVarRatioMin: null,
      valMeanFieldControl: null,
      valEkDist: null,
      valGradPdfW1: null,
      valJointW1: null,
      valEkDistPerStep: null,
      valGradPdfW1PerStep: null,
      valJointW1PerStep: null,
      tempVarRatioMinIcObs: null,
      tempVarRatioMaxIcObs: null,
      phaseTrackMinIcObs: null,
      spectralMaxIcObs: null,
      valObjectLeakFrac: null,
      valDivergenceResidual: null,
      valPressureGaugeOffsetRms: null,
      valPressureCenteredRmse: null,
      valPressureGradientRelativeError: null,
      valZeroRegionFrac: null,
      valZeroRegionLeakRms: null,
      valZeroRegionSource: null,
      valNScoredIc: null,
      valNTotalIc: null,
      terminalRmse: null,
      testTerminalRmse: null,
      oodTerminalRmse: null,
      terminalVariancePenalty: null,
      terminalSpectralPenalty: null,
      terminalDynamicsPenalty: null,
      terminalStateCorrelation: null,
      terminalStateCorrelationMin: null,
      terminalStateCorrelationPerField: null,
      valStructuralAmplification: null,
      valStructuralAmplificationMin: null,
      valStructuralAmplificationPerField: null,
      valStructuralRatioPredPerField: null,
      valStructuralRatioTruthPerField: null,
      valStructuralRatioPred: null,
      valStructuralRatioTruth: null,
      valConstraintResiduals: null,
      valConstraintResidualsTruth: null,
      valConstraintResidualMaxRatio: null,
      terminalDivergedFrac: null,
      terminalSigmaClim: null,
      rolloutHorizon: 0,
      errorTrace: { summary: "", localization: {}, spectral: {}, perField: {}, conservation: {}, stability: null, worstStep0Rmse: null },
      findings: "",
      findingsTruncated: false,
      // The eval never reached the child, so nothing about fit is OBSERVED here — only the flag is
      // known. Reporting `fitDefined` from the parent-side detector would claim a reading the child
      // never took.
      fitRequested: true,
      fitDefined: false,
      fitStaged: false,
      fitExecuted: false,
      fitContractViolation: null,
      // Same reason as the lifecycle above: the child never ran, so the fit EFFECT is unobserved.
      // `null`, not `false` — "we did not look" must never read as "we looked and it was inert".
      fitReturn: "",
      fitMutatedState: null,
      fitStateDigestBefore: null,
      fitStateDigestAfter: null,
      fitParameters: null,
      fitParametersStatus: null,
      fitIdentity: null,
      message: `eval failed: ${err instanceof Error ? err.message : String(err)}`,
    };
  }
  const evalMs = Date.now() - evalT0;
  // No candidate: the generation call's end already printed the cause.
  if (result.candidate.runCode.trim() || !lineageError) p.onPhase?.({
    phase: "evaluation", state: "end", ms: evalMs,
    failure: lineageError ? `rejected before evaluation: ${lineageError}` : ev.ran ? null : (ev.message || "the simulation did not run"),
  });

  // Discovery channel: grow what's known about this (cold) dataset from
  // whatever the simulation's fit() reported about the data — available to next iters.
  if (ev.findings) kb.appendDiscovered(p.datasetId, ev.findings);

  // 5. MINIMAL CONDITION
  const evaluatedMc = evaluateMc(ev);
  // A malformed lineage declaration is an integrity failure, independent of the configured numerical
  // minimal condition (including `mc=none`). It was rejected before evaluation above and cannot admit.
  // The metric worker failed and the objective is computed from a metric it left without a value: the
  // objective would be a sentinel, so the candidate is not admitted. The failure is a framework
  // failure (`failedCalls`, kind `metric worker`), counted by the failed-call stop.
  const workerRefused = ev.metricWorkerFailure?.primaryAffected === true && evaluatedMc.admit;
  if (ev.metricWorkerFailure) {
    const f = ev.metricWorkerFailure;
    process.stderr.write(`[metrics] ${p.datasetId} ${versionLabel(simulationId)}: the metric worker failed (${f.metrics.join(", ") || "no metric"} without a value`
      + `${f.primaryAffected ? "; the objective depends on them, not admitted" : ""}): ${f.error.slice(0, 300)}\n`);
    if (workerRefused) ev = { ...ev, message: `not admitted: the metric worker failed, so the objective has no value (${f.error.slice(0, 300)}); ${ev.message ?? ""}`.trim() };
  }
  const mc = (lineageError || workerRefused) ? { ...evaluatedMc, admit: false } : evaluatedMc;

  // Physics-aware diagnosis (the failure report): WHY the simulation errs. Used as
  // the admitted analysis's diagnostics, and to enrich a rejection's dataset note.
  const diagSummary = (ev.errorTrace.summary ?? "").trim();

  // Horizon-resolved reading of this attempt. The per-step curves already exist in the response;
  // surfacing early/late error growth lets the agent distinguish stable dynamics from mean-shrinkage
  // models that score lower on horizon-pooled RMSE alone. Derived parent-side (zero new eval compute)
  // from data already on the wire, recorded below, and surfaced to the next iteration through
  // `horizonState`. Exposure only: no gate, minimal condition, objective, parent choice, or
  // replacement reads it.
  const horizon = computeHorizonProfile({
    perStepRmse: ev.valPerStepRmse,
    perStepCorrelation: ev.valPerStepStateCorrelation,
    referenceCurve: p.referenceControls?.homogenizer.valPerStepRmse,
    referenceRmse: p.referenceControls?.homogenizer.valRmse ?? null,
  });
  const horizonMetrics = horizonProfileMetrics(horizon);
  // The SAME power-law reading on the WAVENUMBER axis, from the band arrays `errorTrace.spectral`
  // already carries. Zero new eval compute, and the same standing rule: exposure only — no gate,
  // minimal condition, objective, parent choice or replacement reads it.
  const bandProfile = computeBandProfile(ev.errorTrace?.spectral);
  const bandMetrics = bandProfileMetrics(bandProfile);
  // Feedback off withholds the physics diagnosis; the horizon reading is the same
  // kind of per-attempt feedback, so it is withheld by the same flag rather than leaking around it.
  if (p.horizonState && horizon) {
    p.horizonState.last = { simulationId, profile: horizon, band: bandProfile };
  }
  // The durable one-liner: it rides the analysis diagnostics and the dead-end note, which are the two
  // records later prompts read back — so the curve's SHAPE survives even for a rejected attempt whose
  // simulation is never stored.
  const horizonNote = horizonProfileNote(horizon);
  const diag = [diagSummary, horizonNote].filter(Boolean).join("; ");

  const explorationRec = attemptExploration({
    parentId: bestSimulation?.id, change,
    fit: {
      fitDefined: ev.fitDefined || definesFit(result.candidate.runCode),
      fitExecuted: ev.fitExecuted, fitMutatedState: ev.fitMutatedState,
    },
    lostCause: lostCause({
      evaluated: !lineageError && Boolean(result.candidate.runCode),
      message: lineageError ?? result.findings ?? ev.message,
      wrapper: result.candidate.wrapperAttempts ?? null,
      sessions: (result.candidate.providerRounds ?? []).flatMap((r) => r.attempts.map((a) => a.wrapper)),
    }),
  });

  const base: IterationLog = {
    iteration: p.iteration,
    datasetId: p.datasetId,
    agent: p.agent,
    simulationId,
    admitted: mc.admit,
    ran: ev.ran,
    tier: mc.tier,
    valRmse: ev.valRmse,
    valRmsePerChannel: ev.valRmsePerChannel ?? null,
    persistenceValRmse: p.referenceControls?.persistence.valRmse ?? null,
    persistenceValRmsePerChannel: p.referenceControls?.persistence.valRmsePerChannel ?? null,
    ...(ev.valForecastSkill ? { valMetrics: forecastSkillMetrics(ev.valForecastSkill) } : {}),
    ...(p.referenceControls?.persistence.forecastSkill ? { persistenceValMetrics: p.referenceControls.persistence.forecastSkill } : {}),
    objectiveScore: ev.objectiveScore ?? null,
    superseded: [],
    analysisId: null,
    preflightRepairs: result.candidate.preflightRepairs?.length ?? 0,
    // Framework-vs-candidate attribution for a FAILED eval, classified from the message the eval
    // path produced (`infraFailure.ts`). Only set when the eval did NOT run: a candidate that
    // executed and scored badly is never an infrastructure failure however the message reads, and
    // gating on `!ev.ran` is what keeps the classifier from ever reaching a run that worked.
    ...(!ev.ran && isInfrastructureFailure(ev.message)
      ? { evalFailureClass: "infrastructure" as const } : {}),
    // The fit lifecycle rides the iteration log so `metrics.json` can publish the run-level
    // aggregate. `fitDefined` prefers the CHILD's reading (it inspected the loaded namespace) and
    // falls back to the parent detector when the eval never reached the child.
    fitRequested: true,
    fitDefined: ev.fitDefined
      || definesFit(result.candidate.runCode)
      || definesCapabilityFit(result.candidate.capabilityBundle),
    fitStaged: ev.fitStaged,
    fitExecuted: ev.fitExecuted,
    // The fit EFFECT rides the iteration log too, so `metrics.json` can publish "of the hooks that
    // ran, how many provably changed nothing" as a run-level count instead of leaving it to a
    // post-hoc static analysis of candidate source.
    fitMutatedState: ev.fitMutatedState,
    exploration: explorationRec,
    message: ev.message,
  };

  // Per-iteration audit record: emitted for both admit and reject.
  // ═══ CALL 3 of 3 — EVALUATION ═════════════════════════════════════════════════════════════════
  // Runs after the gate, before the trace line closes the attempt, so the write-up rides the same
  // record as everything else about this candidate. Its FORM is conditional on the verdict:
  //
  //   admitted → a ≤600-char markdown summary, stored on `simulations.notes`;
  //   rejected → a what-was-tried entry APPENDED to the dataset's development log, because a
  //              rejected candidate has no Simulation row to hang anything on and the log is
  //              otherwise the only trace of the attempt.
  //
  // Best-effort like call 1: a failed write-up costs the run a paragraph, never a candidate.
  let summaryCall: AuxCallRecord | undefined;
  let summaryRecord: { text: string; target: "simulation" | "journal" } | undefined;
  let summaryMs = 0;
  const runSummaryCall = async (
    admitted: boolean, storedSimulationId: string | null, admittedMetrics?: Record<string, number>,
  ): Promise<string | null> => {
    if (!deps.summarizer) return null;
    const t0 = Date.now();
    p.onCall?.("write-up");
    p.onPhase?.({ phase: "write-up", state: "start" });
    let mappingTask: WriteupMappingTask | undefined;
    if (admitted && storedSimulationId && p.writeupMapping) {
      const parentId = parentEdges[0]?.id ?? null;
      const inp = p.writeupMapping.inputs({ simulationId: storedSimulationId, datasetId: p.datasetId, parentId });
      mappingTask = {
        versionLabel: inp.versionLabel,
        language: result.candidate.language ?? modelLang,
        dataset: inp.dataset,
        parent: parentId ? { label: parentId, mapping: inp.parentMapping } : null,
        change: proposal?.change ?? "",
        fit: { parameters: flattenFitParameters(ev.fitParameters), text: ev.fitReturn ?? "" },
      };
    }
    let discoveriesTask: WriteupDiscoveriesTask | undefined;
    if (p.writeupMapping?.discoveriesTask) {
      const task = p.writeupMapping.discoveriesTask({
        simulationId: storedSimulationId ?? simulationId,
        attemptId,
        datasetId: p.datasetId,
        iteration: p.iteration,
        admitted,
        tier: tierLabel(mc.tier),
        message: ev.message ?? "",
        parentId: parentEdges[0]?.id ?? declaredParents[0]?.id ?? null,
        language: result.candidate.language ?? modelLang,
        source: result.candidate.runCode,
        metrics: admittedMetrics ?? {},
        finite: ev.finite,
        change: proposal?.change ?? "",
        hypothesis: proposal?.hypothesis ?? "",
        fitParameters: ev.fitParameters,
        fitText: ev.fitReturn ?? "",
      }, { final: p.lastOfDataset === true });
      if (task) discoveriesTask = task;
    }
    let summaryMedia: import("../analysis/analysisMedia.js").AnalysisMediaInput | undefined;
    if (videoMedia && p.rolloutDir) {
      const stagedReplayPath = trainRolloutStage && existsSync(trainRolloutStage)
        ? trainRolloutStage
        : (admitted
            ? (rolloutStage && existsSync(rolloutStage) ? rolloutStage : null)
            : (retainedRejected ? join(p.rolloutDir, retainedRejected) : null));
      if (stagedReplayPath && existsSync(stagedReplayPath)) {
        const fps = p.analysisMediaFps ?? 4;
        const maxSamples = p.analysisMediaCases ?? 2;
        const labelId = admitted && storedSimulationId ? storedSimulationId : simulationId;
        const outPath = join(dirname(p.rolloutDir), "analysis_media", attemptId, "candidate_comparison.mp4");
        try {
          const rendered = await renderAnimation({
            datasetId: p.datasetId,
            runCode: result.candidate.runCode,
            simulationId: labelId,
            replayArtifact: stagedReplayPath,
            outPath,
            fps,
            maxSamples,
            fieldNames: dataset.fieldNames,
            hideRmseCurve: minimal,
          });
          const files = (rendered.paths?.length ? rendered.paths : (rendered.path ? [rendered.path] : []))
            .filter((filePath) => existsSync(filePath));
          if (rendered.ok && files.length > 0) {
            summaryMedia = {
              kind: "video",
              fps,
              files,
            };
          }
        } catch {
          // Best-effort: a video rendering failure must not cost the write-up.
        }
      }
    }
    const out = await deps.summarizer.summarize({
      agent: p.agent,
      attemptId,
      ...(predictProtocol(dataset.protocol) ? { entryFunction: predictProtocol(dataset.protocol)!.entry } : {}),
      datasetId: p.datasetId,
      simulationId: storedSimulationId ? storedSimulationId : undefined,
      admitted,
      tier: tierLabel(mc.tier),
      runCode: result.candidate.runCode,
      language: result.candidate.language ?? modelLang,
      parentId: bestSimulation ? bestSimulation.id : null,
      intent: (result.findings ?? ""),
      diagnostics: minimal ? "" : (diag ?? ""),
      metrics: minimal
        ? [
            { label: "val RMSE", value: ev.valRmse ?? null },
            ...(ev.trainRmse !== null && ev.trainRmse !== undefined ? [{ label: "train RMSE", value: ev.trainRmse }] : []),
          ]
        : [
            { label: "train RMSE", value: ev.trainRmse ?? null },
            { label: "val RMSE", value: ev.valRmse ?? null },
            { label: "temporal amplitude ratio (1.0 = matches the truth)", value: ev.tempVarRatioMin ?? null },
            { label: "phase tracking (worst initial condition)", value: ev.phaseTrackMinIcObs ?? null },
            // Application metrics (validation); no rows on other datasets.
            ...forecastSkillRows(ev.valForecastSkill),
            ...goalMetricRows(goalView, ev.valForecastSkill),
          ],
      // The PARENT's same readings, so the write-up can diff against what it was built on
      // rather than describe this candidate in isolation. Absent on a root — there is nothing to
      // diff against, and an all-"—" column would imply a comparison that was not made.
      parentMetrics: bestSimulation
        ? (minimal
          ? [
              { label: "val RMSE", value: (bestSimulation.metrics.valRmse as number | undefined) ?? null },
              ...(typeof bestSimulation.metrics.trainRmse === "number"
                ? [{ label: "train RMSE", value: bestSimulation.metrics.trainRmse }]
                : []),
            ]
          : [
              { label: "train RMSE", value: (bestSimulation.metrics.trainRmse as number | undefined) ?? null },
              { label: "val RMSE", value: (bestSimulation.metrics.valRmse as number | undefined) ?? null },
              {
                label: "temporal amplitude ratio (1.0 = matches the truth)",
                value: (bestSimulation.metrics.tempVarRatioMin as number | undefined) ?? null,
              },
              {
                label: "phase tracking (worst initial condition)",
                value: (bestSimulation.metrics.phaseTrackMinIcObs as number | undefined) ?? null,
              },
              ...forecastSkillRows(bestSimulation.metrics),
              ...goalMetricRows(goalView, bestSimulation.metrics),
            ])
        : undefined,
      rejectionMessage: admitted ? undefined : (ev.message ?? ""),
      // Only on the reject branch — see `SummaryPromptContext.datasetNotes`. Re-read from the KB so
      // it reflects what was actually stored this iteration.
      datasetNotes: admitted ? null : (kb.journalText(p.datasetId) ?? ""),
      ...(goalView ? { goal: goalView } : {}),
      ...(mappingTask ? { mapping: mappingTask } : {}),
      ...(discoveriesTask ? { discoveries: discoveriesTask } : {}),
      ...(summaryMedia ? { analysisMedia: summaryMedia } : {}),
      ...(p.metricsFeedback !== undefined ? { metricsFeedback: p.metricsFeedback } : {}),
    });
    summaryMs = Date.now() - t0;
    summaryCall = out.call;
    p.onPhase?.({ phase: "write-up", state: "end", ms: summaryMs, failure: out.call.failure, usage: out.call.usage ?? null });
    if (mappingTask && storedSimulationId && p.writeupMapping) {
      p.writeupMapping.accept({
        simulationId: storedSimulationId,
        attemptId,
        iteration: p.iteration,
        text: out.mapping ?? null,
        ...(out.call.failure ? { failure: out.call.failure } : {}),
        prompt: out.call.prompt,
        attempts: out.call.attempts,
      });
    }
    if (discoveriesTask && p.writeupMapping?.acceptDiscoveries) {
      p.writeupMapping.acceptDiscoveries({
        attemptId,
        iteration: p.iteration,
        text: out.discoveries ?? null,
        plainSummary: out.plainSummary ?? null,
        ...(out.call.failure ? { failure: out.call.failure } : {}),
        prompt: out.call.prompt,
        attempts: out.call.attempts,
      });
    }
    if (!out.summary) return null;
    // ⚠️ THE SINGLE-WRITER GUARD. `AgentSummary` already refuses a program and re-asks once; this is
    // the same check at the seam where the text actually becomes DURABLE, so it holds for any
    // `SummaryMethod` — a future one, a stub, or a wrapper that starts echoing solution files again.
    // The framework is the single KB writer, and this is the last point at which it can decline to
    // write. A `simulations.notes` holding the source it was supposed to explain is worse than an
    // empty one: it reads as a summary everywhere downstream and is rendered into every later prompt.
    if (replyIsProgramNotProse(out.summary, predictProtocol(dataset.protocol)?.entry)) return null;
    // De-alias before storage, same contract as the selection call's prose.
    return out.summary;
  };

  // Set on the admit path once this candidate's metrics can be compared against its parent's; read
  // by the trace emit below, which runs after. Null on every rejection and on every root.
  let inertIncrement: InertIncrement | null = null;

  // `predict` datasets with refit splits: the fits of the admitted program, set at 6. EMIT.
  let predictRefits: PredictRefitReading | null = null;

  // The agent calls of this iteration that failed (no candidate, or an auxiliary call whose record
  // carries a failure): all are recorded in `trace.jsonl`; fatal failures (`generation`,
  // `selection`, `metric worker`) count toward `STOP_AFTER_FAILED_CALLS`, while a `summary`
  // (write-up) failure alone is non-fatal when a candidate was produced and evaluated. A candidate
  // that was produced and evaluated is never a failed call, whatever its score.
  const failedCalls = (): FailedCall[] => {
    const calls: FailedCall[] = [];
    if (selectionCall?.failure) calls.push({ kind: "selection", cause: selectionCall.failure });
    if (!result.candidate.runCode.trim() && /produced no candidate/.test(result.candidate.notes ?? "")) {
      calls.push({ kind: "generation", cause: result.candidate.notes ?? "no candidate" });
    }
    if (summaryCall?.failure) calls.push({ kind: "summary", cause: summaryCall.failure });
    if (ev.metricWorkerFailure) calls.push({ kind: "metric worker", cause: ev.metricWorkerFailure.error });
    return calls;
  };
  const emitTrace = (superseded: string[], analysisId: string | null): void => {
    kb.upsertExplorationMark({
      attemptId, datasetId: p.datasetId, simulationId: mc.admit ? simulationId : null,
      parentId: explorationRec.parentId, iteration: p.iteration,
      changeKind: explorationRec.changeKind, fitEffect: explorationRec.fitEffect,
      lostCause: explorationRec.lostCause ?? "",
    });
    const reported = kb.bestSimulationGate(p.datasetId);
    p.emitTrace?.({
      failedCalls: failedCalls(),
      iteration: p.iteration,
      attemptId,
      ts: new Date().toISOString(),
      datasetId: p.datasetId,
      agent: p.agent,
      simulationId,
      reportedVersion: reported
        ? { simulationId: reported.simulation.id, gateBound: reported.gateBound, skipped: reported.skipped }
        : null,
      // RAW ids from the structured declaration, before the parent resolution above. On a lineage rejection, `eval.message` records why and
      // `decision.admitted=false`; the declarations are retained as audit input.
      declaredParents: declaredParents.map((pr) => pr.id),
      malformedParentDeclarations: parsedParents.malformed,
      context: {
        bestSimulationId: bestSimulation ? bestSimulation.id : null,
        // These ids are the simulations surfaced in the prompt.
        relatedSimulationIds: related.map((m) => m.id),
        crossDatasetSimulationIds: crossSimulations.map((m) => m.id),
        deadEndCount: dataset.deadEnds.length,
        computed: {
          datasetId: p.datasetId,
          descriptionPresent: Boolean(dataset.description),
          referenceCount: dataset.references.length,
          rubricPresent: Boolean(dataset.rubric),
          bestSimulationId: bestSimulation?.id ?? null,
          relatedSimulationIds: related.map((m) => m.id),
          crossDatasetSimulationIds: crossSimulations.map((m) => m.id),
          deadEndCount: dataset.deadEnds.length,
          discoveredCount: dataset.discovered.length,
          calibrationIds: calibrations.map((c) => c.id),
          analysisIds: analyses.map((a) => a.id),
          treeSimulationIds: (tree ?? []).map((n) => n.id),
          capabilityHashes: capabilityInventory.map((entry) => entry.bundle.capabilityHash),
          metricBests: perMetricBests.map((b) => ({ metric: b.metric, simulationId: b.simulationId, value: b.value })),
        },
        surfaced: {
          datasetId: p.datasetId,
          descriptionPresent: Boolean(dataset.description),
          referenceCount: dataset.references.length,
          rubricPresent: Boolean(dataset.rubric),
          bestSimulationId: bestSimulation ? bestSimulation.id : null,
          relatedSimulationIds: related.map((m) => m.id),
          crossDatasetSimulationIds: crossSimulations.map((m) => m.id),
          deadEndCount: dataset.deadEnds.length,
          discoveredCount: dataset.discovered.length,
          calibrationIds: calibrations.map((c) => c.id),
          analysisIds: analyses.map((a) => a.id),
          treeSimulationIds: (tree ?? []).map((n) => n.id),
          capabilityHashes: capabilityInventory.map((entry) => entry.bundle.capabilityHash),
          metricBests: perMetricBests.map(
            (b) => ({ metric: b.metric, simulationId: b.simulationId, value: b.value })),
        },
      },
      candidate: {
        codeHash: createHash("sha256").update(result.candidate.runCode).digest("hex"),
        codeBytes: Buffer.byteLength(result.candidate.runCode),
        tags: result.candidate.tags,
        notes: result.candidate.notes ?? "",
        ...(result.candidate.capabilityBundle ? {
          capabilityHash: result.candidate.capabilityBundle.capabilityHash,
          capabilityInstanceHash: result.candidate.capabilityBundle.instanceHash,
        } : {}),
        implementationKind: result.candidate.artifactChoice?.kind ?? "inline",
        ...(result.candidate.artifactChoiceInferred ? { implementationKindInferred: true } : {}),
        capabilityBaseHash: result.candidate.artifactChoice?.baseCapabilityHash,
        ...(result.candidate.usedCapabilities?.length ? {
          capabilityUses: result.candidate.usedCapabilities.map((used) => used.capabilityHash),
        } : {}),
      },
      eval: {
        ran: ev.ran,
        shapeOk: ev.shapeOk,
        finite: ev.finite,
        trainRmse: ev.trainRmse,
        valRmse: ev.valRmse,
        objectiveScore: ev.objectiveScore ?? null,
        valVariancePenalty: ev.valVariancePenalty ?? null,
        valSpectralPenalty: ev.valSpectralPenalty ?? null,
        // The unbounded spectral value (the earlier form of the penalty), so a trace is comparable
        // against one that carries only the unbounded form.
        valSpectralPenaltyUnbounded: ev.valSpectralPenaltyUnbounded ?? null,
        // Reported-only amplitude + target-difficulty facets (never selection or gate inputs).
        valEnergyFraction: ev.valEnergyFraction ?? null,
        valEnergyFractionMin: ev.valEnergyFractionMin ?? null,
        valEnergyFractionPerField: ev.valEnergyFractionPerField ?? null,
        // Application metrics on validation (a dataset's metric hook). Only when the response
        // carries them, so the trace of every other run is unchanged.
        ...(ev.valForecastSkill !== undefined ? { valForecastSkill: ev.valForecastSkill } : {}),
        // Name-keyed per-channel readouts, in the trace beside the pooled scalars they decompose.
        scoredFieldNames: ev.scoredFieldNames ?? null,
        valRmsePerChannel: ev.valRmsePerChannel ?? null,
        trainRmsePerChannel: ev.trainRmsePerChannel ?? null,
        testRmsePerChannel: ev.testRmsePerChannel ?? null,
        oodRmsePerChannel: ev.oodRmsePerChannel ?? null,
        valEnergyFractionPerChannel: ev.valEnergyFractionPerChannel ?? null,
        valTargetHomogenization: ev.valTargetHomogenization ?? null,
        valHomogenizedBaselineRmse: ev.valHomogenizedBaselineRmse ?? null,
        valDynamicsPenalty: ev.valDynamicsPenalty ?? null,
        codeGenuineness: ev.codeGenuineness ?? null, // static AST facet (complements the runtime dp)
        // Domain-informed facets — LOG-ONLY (never selected on). Per-step arrays are the primary
        // diagnostic; scalars are a derived rank convenience.
        valMeanFieldControl: ev.valMeanFieldControl ?? null,
        valEkDist: ev.valEkDist ?? null,
        valGradPdfW1: ev.valGradPdfW1 ?? null,
        valJointW1: ev.valJointW1 ?? null,
        valEkDistPerStep: ev.valEkDistPerStep ?? null,
        valGradPdfW1PerStep: ev.valGradPdfW1PerStep ?? null,
        valJointW1PerStep: ev.valJointW1PerStep ?? null,
        testRmse: ev.testRmse ?? null,
        oodRmse: ev.oodRmse ?? null,
        valPerStepRmse: ev.valPerStepRmse ?? null,
        testPerStepRmse: ev.testPerStepRmse ?? null,
        oodPerStepRmse: ev.oodPerStepRmse ?? null,
        // The phase-sensitive partner of the RMSE curve, and the SHAPE scalars derived from both.
        // Recorded on EVERY iteration (admitted or not) so "where did this rollout stop being
        // predictive" is answerable from the trace alone — the pooled scalar cannot answer it, and a
        // reader who only has the pooled scalar ranks a frozen candidate above a live one.
        valPerStepStateCorrelation: ev.valPerStepStateCorrelation ?? null,
        valFirstStepRmse: horizonMetrics.valFirstStepRmse ?? null,
        valLastStepRmse: horizonMetrics.valLastStepRmse ?? null,
        valControlCrossoverStep: horizonMetrics.valControlCrossoverStep ?? null,
        valDecorrelationStep: horizonMetrics.valDecorrelationStep ?? null,
        valErrorGrowthExponent: horizonMetrics.valErrorGrowthExponent ?? null,
        valErrorGrowthR2: horizonMetrics.valErrorGrowthR2 ?? null,
        valErrorGrowthFitSteps: horizonMetrics.valErrorGrowthFitSteps ?? null,
        // The wavenumber-axis siblings, recorded beside the time-axis ones so a reader meets both
        // readings of the same attempt in one place rather than in two.
        valErrorBandExponent: bandMetrics.valErrorBandExponent ?? null,
        valErrorBandR2: bandMetrics.valErrorBandR2 ?? null,
        valErrorBandFitBands: bandMetrics.valErrorBandFitBands ?? null,
        rolloutHorizon: ev.rolloutHorizon,
        selectionHorizon: p.selectionHorizon, // requested (undefined = baked); above = delivered
        // DEPTH + COLLAPSE facets, on EVERY iteration's own evaluation horizon. The scorer has always
        // computed these on the selection split; without them only the end-of-run held-out test pass
        // records them (`testTerminal*`), and an in-loop trace cannot tell a solver whose error
        // grows honestly from a prediction that is dying. Log-only: no gate or selection path reads
        // them here.
        terminalRmse: ev.terminalRmse ?? null,
        terminalVariancePenalty: ev.terminalVariancePenalty ?? null,
        terminalSpectralPenalty: ev.terminalSpectralPenalty ?? null,
        terminalDynamicsPenalty: ev.terminalDynamicsPenalty ?? null,
        terminalDivergedFrac: ev.terminalDivergedFrac ?? null,
        terminalSigmaClim: ev.terminalSigmaClim ?? null,
        terminalStateCorrelation: ev.terminalStateCorrelation ?? null,
        terminalStateCorrelationMin: ev.terminalStateCorrelationMin ?? null,
        terminalStateCorrelationPerField: ev.terminalStateCorrelationPerField ?? null,
        valStructuralAmplification: ev.valStructuralAmplification ?? null,
        valStructuralAmplificationMin: ev.valStructuralAmplificationMin ?? null,
        valStructuralAmplificationPerField: ev.valStructuralAmplificationPerField ?? null,
        valStructuralRatioPred: ev.valStructuralRatioPred ?? null,
        valStructuralRatioTruth: ev.valStructuralRatioTruth ?? null,
        valStructuralRatioPredPerField: ev.valStructuralRatioPredPerField ?? null,
        valStructuralRatioTruthPerField: ev.valStructuralRatioTruthPerField ?? null,
        // Dataset-declared constraint identities (B5/B6), each beside the truth's own floor.
        valConstraintResiduals: ev.valConstraintResiduals ?? null,
        valConstraintResidualsTruth: ev.valConstraintResidualsTruth ?? null,
        valConstraintResidualMaxRatio: ev.valConstraintResidualMaxRatio ?? null,
        // Dataset-declared static zero-region exclusion — recorded because it MOVES valRmse, so a
        // trace read without it cannot tell which scorer behavior produced the number.
        valZeroRegionFrac: ev.valZeroRegionFrac ?? null,
        valZeroRegionLeakRms: ev.valZeroRegionLeakRms ?? null,
        valZeroRegionSource: ev.valZeroRegionSource ?? null,
        // In-band trivial controls: the persistence + homogenizer valRmse for this dataset,
        // recorded on every iteration so `valRmse / homogenizerRmse` is derivable from the trace
        // alone (a constant field that wins is then visible).
        controlPersistenceValRmse: p.referenceControls?.persistence.valRmse ?? null,
        controlPersistenceValRmsePerChannel: p.referenceControls?.persistence.valRmsePerChannel ?? null,
        ...(p.referenceControls?.persistence.forecastSkill
          ? { controlPersistenceValMetrics: p.referenceControls.persistence.forecastSkill } : {}),
        controlHomogenizerValRmse: p.referenceControls?.homogenizer.valRmse ?? null,
        // `predict` datasets: the protocol, the rollout checks that did not apply (never failed), and
        // the train-mean control that replaces the two rollout controls.
        ...(ev.protocol === "predict"
          ? { protocol: "predict" as const, notApplicable: ev.notApplicable ?? [], predictExamples: ev.predictExamples ?? null,
              valNormalizedRmse: ev.valNormalizedRmse ?? null, trainNormalizedRmse: ev.trainNormalizedRmse ?? null,
              controlTrainMeanValRmse: p.predictControlValRmse ?? null,
              ...(predictRefits ? { refits: predictRefits.refits, refitMetrics: predictRefits.refitMetrics,
                refitMessage: predictRefits.message } : {}) }
          : {}),
        // THE FIT LIFECYCLE, per attempt. `fitDefined` ORs the child's namespace reading with the
        // parent's source detector so the two disagreeing is itself visible: child-yes/parent-no is
        // a detector blind spot, parent-yes/child-no is a candidate that failed to load its hook.
        // A run where fit never executed is now a direct read of `fitExecuted`, not an inference
        // from `trainRmse` being incidentally non-null.
        fitRequested: true,
        fitDefined: ev.fitDefined
          || definesFit(result.candidate.runCode)
          || definesCapabilityFit(result.candidate.capabilityBundle),
        fitStaged: ev.fitStaged,
        fitExecuted: ev.fitExecuted,
        fitContractViolation: ev.fitContractViolation ?? null,
        // THE FIT EFFECT, per attempt: what the hook reported, and whether it changed any state
        // `rollout` can read. Before these, `fitExecuted: true` was the strongest statement the
        // record could make and it means only "the callable was invoked".
        fitReturn: ev.fitReturn,
        fitMutatedState: ev.fitMutatedState,
        fitStateDigestBefore: ev.fitStateDigestBefore,
        fitStateDigestAfter: ev.fitStateDigestAfter,
        fitParameters: ev.fitParameters ?? null,
        fitParametersStatus: ev.fitParametersStatus ?? null,
        fitIdentity: ev.fitIdentity ?? null,
        message: ev.message,
        // THE SELECTION-HORIZON AMPLITUDE BAND, per attempt — the gate INPUT and the bounds it was
        // read against. Without it a gate-off run's `rejected (execution)` cannot be told apart from
        // a shape/finite failure, because `tempVarRatioMin` is in no other trace field, metrics.json
        // key or KB metric.
        tempVarRatioMin: ev.tempVarRatioMin ?? null,
        tempVarRatioMean: ev.tempVarRatioMean ?? null,
        ampBand: AMP_BAND,
        // The per-IC observation facets of the selection eval (log-only; the KB's `tvrMinObs`,
        // `phaseTrackObs`, `spectralObs`), beside the band input above under distinct names: the
        // per-IC minimum and the sample-meaned field minimum disagree when one IC is frozen.
        tempVarRatioMinIcObs: ev.tempVarRatioMinIcObs ?? null,
        tempVarRatioMaxIcObs: ev.tempVarRatioMaxIcObs ?? null,
        phaseTrackMinIcObs: ev.phaseTrackMinIcObs ?? null,
        spectralMaxIcObs: ev.spectralMaxIcObs ?? null,
        errorTrace: (ev.errorTrace ?? {}) as Record<string, unknown>,
      },
      decision: { admitted: mc.admit, tier: mc.tier, superseded, analysisId },
      // Present ONLY when this admitted candidate reproduced its parent's numbers, so the field
      // appearing at all IS the signal — same convention as `parentDeclarationWaived` and
      // `selection.fallback`. Absent on rejections, roots, and every increment that moved anything.
      ...(inertIncrement ? { inertIncrement } : {}),
      // Named AFTER the keep/retain decision, so `null` truthfully means "this evaluation left no
      // artifact" rather than "one was staged at some point". An admitted candidate's artifact is a
      // bare basename in `rollouts/`; a retained rejection is `rejected/<basename>`. CAVEAT: the ring
      // evicts, and a trace line already written is never rewritten — so a `rejected/...` name in an
      // OLD record may no longer exist. Readers must existence-check rather than assume.
      rolloutArtifact: rolloutStage && existsSync(rolloutStage)
        ? basename(rolloutStage) : retainedRejected,
      proposal: result.candidate.proposal,
      exposedObservationIds: result.candidate.exposedObservations?.map((observation) => observation.id),
      preflightRepairs: result.candidate.preflightRepairs,
      parentDeclarationWaived: result.candidate.parentDeclarationWaived,
      proposalWaived: result.candidate.proposalWaived,
      proposalNormalization: result.candidate.proposalNormalization,
      libraryAdoption: result.candidate.libraryAdoption,
      exploration: explorationRec,
      imageFeedback: result.candidate.imageFeedback,
      timingMs: {
        agent: agentMs, eval: evalMs,
        ...(runSelection ? { selection: selectionMs } : {}),
        ...(summaryCall ? { summary: summaryMs } : {}),
      },
      // Call 2's tokens ONLY — calls 1 and 3 keep their own counts under `auxCalls`, so a
      // per-iteration total is something a reader adds up rather than something that was silently
      // added up for them.
      tokens: result.candidate.tokens ?? null,
      ...((selectionCall || summaryCall)
        ? { auxCalls: { ...(selectionCall ? { selection: selectionCall } : {}),
                        ...(summaryCall ? { summary: summaryCall } : {}) } }
        : {}),
      ...(runSelection
        ? { selection: {
            parentId: selectedParentFromCall?.id ?? null,
            wroteDescription: selectionWroteDescription,
            wroteJournal: selectionWroteJournal,
            // Present ONLY when the call ran and gave nothing usable, so a degraded iteration is
            // greppable across runs rather than inferred from a null parentId (which iteration 0
            // also has, for an entirely different reason).
            ...(selectionUnusable
              ? { fallback: {
                  reason: selectionUnusable,
                  parentId: selectionFallbackParent?.id ?? null,
                } }
              : {}),
          } }
        : {}),
      ...(summaryRecord ? { summary: summaryRecord } : {}),
      candidateCode: result.candidate.runCode,
      capabilityBundle: result.candidate.capabilityBundle,
      language: result.candidate.language, // julia hygiene: the bundle picks .jl vs .py from this
      transcript: result.candidate.transcript,
      agentLog: result.candidate.agentLog,
      agentRolloutLog: result.candidate.agentRolloutLog,
      prompt: result.candidate.prompt,
      promptProvenance: result.candidate.promptProvenance,
      executionProvenance: result.candidate.executionProvenance,
      providerAttempts: result.candidate.providerAttempts,
      ...(result.candidate.providerRounds ? { providerRounds: result.candidate.providerRounds } : {}),
      ...(result.candidate.wrapperAttempts ? { wrapperAttempts: result.candidate.wrapperAttempts } : {}),
      observationArtifact: result.candidate.observationArtifact,
      residualArtifact: result.candidate.residualArtifact,
    });
  };

  // Resolve the candidate's captured lineage before either outcome. A rejected proposal is stored
  // as an Analysis too, so its parent→candidate prediction check cannot depend on admission.
  const seenParent = new Set<string>();
  const parentEdges = selectedParents
    .filter((pr) => pr.id !== simulationId && !seenParent.has(pr.id) && !!seenParent.add(pr.id));
  const comparedIds = parentEdges.map((pr) => pr.id);
  const proposal = result.candidate.proposal;
  const parentMetrics = parentEdges[0] ? kb.getSimulation(parentEdges[0].id)?.metrics ?? null : null;

  if (!mc.admit) {
    // A rejected candidate's artifact leaves the admitted namespace (stage-then-promote:
    // admission is decided HERE, in TS, after the eval). The last K rejections per dataset are
    // retained in `rollouts/rejected/`, because a rejected rollout cannot be recovered once the
    // gate has spoken. Handles the
    // never-written case (eval crashed / non-finite / no rollout directory) itself.
    if (rolloutStage && p.rolloutDir) {
      retainedRejected = retainRejectedRollout(
        p.rolloutDir, rolloutStage, p.datasetId, p.rejectedRetention ?? REJECTED_ROLLOUT_RETENTION,
      );
    }
    // A validated hypothesis remains useful when its candidate fails the gate. Persist the
    // proposal and any measurable signed deltas without creating a Simulation or lineage edge. The
    // next workbench turn can therefore learn from contradicted hypotheses instead of losing them to
    // selection attrition. Rejections outside the workbench are stored as before.
    let rejectedAnalysisId: string | null = null;
    if (p.workbenchMode && proposal) {
      const analysisSeq = kb.listAnalyses({ datasetId: p.datasetId }).length + 1;
      rejectedAnalysisId = `${p.datasetId}-a${String(analysisSeq).padStart(3, "0")}`;
      const candidateMetrics = proposalMetricSnapshot(ev, proposal.expectedChanges);
      const predictionResults = assessExpectedChanges(
        proposal.expectedChanges,
        parentMetrics,
        candidateMetrics,
      );
      const deltaId = `${p.datasetId}-o-${createHash("sha256").update(
        `${attemptId}\0${JSON.stringify(proposal.expectedChanges)}\0${JSON.stringify(predictionResults)}`,
      ).digest("hex").slice(0, 16)}`;
      const statuses = Object.values(predictionResults).map((prediction) => prediction.status);
      const supported = statuses.filter((status) => status === "supported").length;
      const contradicted = statuses.filter((status) => status === "contradicted").length;
      const unmeasured = statuses.filter((status) => status === "unmeasured").length;
      const measurementComplete = ev.ran && ev.shapeOk && ev.finite;
      kb.addObservation({
        id: deltaId,
        datasetId: p.datasetId,
        simulationId: null,
        toolName: "parent_delta",
        toolVersion: "parent-delta/1",
        scope: "val_sanitized",
        parameters: {
          parentSimulationId: parentEdges[0]?.id ?? null,
          candidateSimulationId: simulationId,
          expectedChanges: proposal.expectedChanges,
        },
        measurements: {
          predictions: predictionResults,
          coverage: {
            rolloutHorizon: ev.rolloutHorizon,
            scoredInitialConditions: ev.valNScoredIc ?? null,
            totalInitialConditions: ev.valNTotalIc ?? null,
            finite: ev.finite,
            shapeOk: ev.shapeOk,
          },
        },
        summary:
          `Rejected candidate prediction check: ${supported} supported, ` +
          `${contradicted} contradicted, ${unmeasured} unmeasured.`,
        applicability: {
          status: measurementComplete && unmeasured < statuses.length ? "valid" : "conditional",
          reason: measurementComplete
            ? (unmeasured > 0
              ? `${unmeasured} declared metrics lacked parent/candidate coverage`
              : "all declared metrics measured before rejection")
            : "candidate did not produce complete comparable output",
        },
        artifactRefs: [],
        provenance: {
          attemptId,
          analysisId: rejectedAnalysisId,
          split: "val_sanitized",
          candidateSimulationId: simulationId,
          parentSimulationId: parentEdges[0]?.id ?? null,
          horizon: ev.rolloutHorizon,
          admitted: false,
        },
        status: measurementComplete ? "complete" : "failed",
      });

      const dir = diagnoseDirection(ev, result.candidate.runCode);
      const declaredOp = parseDeclaredOperator(result.candidate.runCode);
      kb.addAnalysis({
        id: rejectedAnalysisId,
        datasetId: p.datasetId,
        comparedSimulationIds: comparedIds,
        code: method.name,
        findings: result.findings,
        diagnostics: diag,
        errorTrace: (ev.errorTrace ?? {}) as Record<string, unknown>,
        failureMode: dir.failureMode,
        recommendedOperator: declaredOp ?? dir.recommendedOperator,
        observationIds: proposal.observationIds,
        hypothesis: proposal.hypothesis,
        proposedChange: proposal.change,
        expectedChanges: proposal.expectedChanges,
        predictionResults,
        producedSimulationId: null,
      });
    }

    // Failed the gate: no simulation is stored, but the dataset gets a concise dead-end note so the
    // next prompt avoids re-exploring the same failure mode. Full source/eval details remain in the
    // bundle, while workbench proposal/delta records above remain queryable in the KB.
    const rmse = ev.valRmse === null ? "no val_rmse" : `val_rmse=${ev.valRmse}`;
    const reason = ev.message ? `; ${ev.message}` : "";
    const why = !minimal && diag ? `; ${diag}` : ""; // failure report: the physics diagnosis, when the candidate ran
    kb.appendDeadEnd(p.datasetId, `rejected ${simulationId} by ${p.agent}: satisfied ${tierLabel(mc.tier)}, needed ${tierLabel(ADMISSION_TIER)}; ${rmse}${reason}${why}`);
    // CALL 3 on the reject path. The entry becomes one `tried` row of the dataset's journal — there
    // is no Simulation row for a rejected candidate, and the schema is right about that: an attempt
    // that failed the minimum criteria is not a simulation. Journal rows are never rewritten, so the
    // record that this was tried cannot be erased by a later call.
    let rejectEntry: string | null = null;
    try {
      rejectEntry = await runSummaryCall(false, null);
    } finally {
      if (trainRolloutStage && existsSync(trainRolloutStage)) {
        rmSync(trainRolloutStage, { force: true });
      }
    }
    if (rejectEntry) {
      const written = kb.addJournalEntry({
        datasetId: p.datasetId, iteration: p.iteration, datasetIteration: p.datasetIteration ?? p.iteration,
        kind: "tried", attemptId, parentId: parentEdges[0]?.id ?? null, text: rejectEntry,
      });
      summaryRecord = { text: written?.entry.text ?? rejectEntry, target: "journal" };
    }
    emitTrace([], rejectedAnalysisId);
    const calls = failedCalls();
    // A failed modification call produced no program: there is no tier to name.
    const noCandidate = calls.some((c) => c.kind === "generation");
    return {
      ...base,
      failedCalls: calls,
      analysisId: rejectedAnalysisId,
      message: noCandidate ? `no candidate; ${ev.message}` : `rejected (${tierLabel(mc.tier)}); ${ev.message}`,
    };
  }

  // `predict` with refit splits: fit the admitted program once per declared split (`predictProtocol.ts`).
  predictRefits = await evaluatePredictRefits(evalClient, dataset, {
    simulationId, runCode: result.candidate.runCode, language: result.candidate.language ?? modelLang,
    usedCapabilities: result.candidate.usedCapabilities ?? [], comparisonCode: kb.getMeta("comparisonCode") ?? "",
    fit: true, objective: evalObjective(),
  });

  // 6. EMIT — store simulation + analysis + lineage
  const metrics: Record<string, number> = {};
  if (ev.trainRmse !== null) metrics.trainRmse = ev.trainRmse;
  if (ev.valRmse !== null) metrics.valRmse = ev.valRmse;
  // The selection score (composite or = valRmse) + the facet penalties it used.
  if (ev.objectiveScore !== null && ev.objectiveScore !== undefined) metrics.objectiveScore = ev.objectiveScore;
  if (ev.valVariancePenalty !== null && ev.valVariancePenalty !== undefined) metrics.valVariancePenalty = ev.valVariancePenalty;
  if (ev.valSpectralPenalty !== null && ev.valSpectralPenalty !== undefined) metrics.valSpectralPenalty = ev.valSpectralPenalty;
  if (ev.valDynamicsPenalty !== null && ev.valDynamicsPenalty !== undefined) metrics.valDynamicsPenalty = ev.valDynamicsPenalty;
  // The unbounded spectral value (the earlier form of the penalty) + the reported-only amplitude/target-difficulty facets.
  // Persisted so they reach the prompt's parent block and `viz`/export; none is read by selection.
  if (ev.valSpectralPenaltyUnbounded !== null && ev.valSpectralPenaltyUnbounded !== undefined) metrics.valSpectralPenaltyUnbounded = ev.valSpectralPenaltyUnbounded;
  if (ev.valEnergyFraction !== null && ev.valEnergyFraction !== undefined) metrics.valEnergyFraction = ev.valEnergyFraction;
  if (ev.valEnergyFractionMin !== null && ev.valEnergyFractionMin !== undefined) metrics.valEnergyFractionMin = ev.valEnergyFractionMin;
  if (ev.valTargetHomogenization !== null && ev.valTargetHomogenization !== undefined) metrics.valTargetHomogenization = ev.valTargetHomogenization;
  if (ev.valHomogenizedBaselineRmse !== null && ev.valHomogenizedBaselineRmse !== undefined) metrics.valHomogenizedBaselineRmse = ev.valHomogenizedBaselineRmse;
  if (predictRefits) Object.assign(metrics, predictRefits.metrics);
  // `predict`: the scale-free RMSE (per-output RMSE over the training standard deviation, averaged).
  if (ev.valNormalizedRmse != null) metrics.valNormalizedRmse = ev.valNormalizedRmse;
  if (ev.trainNormalizedRmse != null) metrics.trainNormalizedRmse = ev.trainNormalizedRmse;
  // Application metrics, flat `val*` keys: shown to the agent in every prompt and by `simulation
  // show`. Read by no gate; the `application` objective reaches selection through objectiveScore.
  Object.assign(metrics, forecastSkillMetrics(ev.valForecastSkill));
  // Per-channel readouts, flattened into the same flat numeric dict as `metricKey::fieldName` — the
  // ONLY numeric surface `simulation show` emits, so this is what puts a per-channel number in front
  // of an agent inspecting a record. Keyed by the SCORED FIELD NAME the data plane resolved, never by
  // index. Emitted by DEFAULT on every run, with no flag.
  //
  // Additive and non-scoring. `metrics.valRmse` and every other pooled key beside these are
  // untouched; nothing folds an unknown metrics key into a score (`kb.selectionScore` reads
  // `objectiveScore ?? valRmse`, the gate reads EvalResponse fields directly, and
  // `kb/metricProjection.ts` projects by battery-descriptor NAME, so a key with no projector is
  // inert). The `test`/`ood` families stay agent-invisible through the existing `agentSafeSim`
  // prefix filter, exactly as `testRmse` does.
  for (const [family, map] of [
    ["valRmsePerChannel", ev.valRmsePerChannel],
    ["trainRmsePerChannel", ev.trainRmsePerChannel],
    ["testRmsePerChannel", ev.testRmsePerChannel],
    ["oodRmsePerChannel", ev.oodRmsePerChannel],
    ["valEnergyFractionPerChannel", ev.valEnergyFractionPerChannel],
  ] as const) {
    for (const [field, value] of Object.entries(map ?? {})) {
      if (typeof value === "number" && Number.isFinite(value)) metrics[`${family}::${field}`] = value;
    }
  }
  // The static code-genuineness as a numeric, selector-ready facet — 1 genuine, 0
  // persistence/replay AND `julia-decoupled` (a per-cell julia recurrence with no spatial coupling,
  // such as a per-cell AR(2)); UNSET for `unknown-julia`/null so "undecidable" is never
  // misread as "not genuine". The full category string rides the trace (below).
  if (ev.codeGenuineness === "genuine") metrics.codeGenuine = 1;
  else if (ev.codeGenuineness === "persistence" || ev.codeGenuineness === "replay"
           || ev.codeGenuineness === "julia-decoupled") metrics.codeGenuine = 0;
  // Domain-informed facets — persisted LOG-ONLY. Never read by selection/gate here.
  if (ev.valMeanFieldControl !== null && ev.valMeanFieldControl !== undefined) metrics.valMeanFieldControl = ev.valMeanFieldControl;
  if (ev.valEkDist !== null && ev.valEkDist !== undefined) metrics.valEkDist = ev.valEkDist;
  if (ev.valGradPdfW1 !== null && ev.valGradPdfW1 !== undefined) metrics.valGradPdfW1 = ev.valGradPdfW1;
  if (ev.valJointW1 !== null && ev.valJointW1 !== undefined) metrics.valJointW1 = ev.valJointW1;
  // Always-on per-IC OBSERVATION facets (log-only). Persisted for the objective=profile
  // deep panel (projected by metricProjection); never read by selection/gate/diagnose here.
  if (ev.tempVarRatioMinIcObs !== null && ev.tempVarRatioMinIcObs !== undefined) metrics.tempVarRatioMinIcObs = ev.tempVarRatioMinIcObs;
  if (ev.tempVarRatioMaxIcObs !== null && ev.tempVarRatioMaxIcObs !== undefined) metrics.tempVarRatioMaxIcObs = ev.tempVarRatioMaxIcObs;
  if (ev.phaseTrackMinIcObs !== null && ev.phaseTrackMinIcObs !== undefined) metrics.phaseTrackMinIcObs = ev.phaseTrackMinIcObs;
  if (ev.spectralMaxIcObs !== null && ev.spectralMaxIcObs !== undefined) metrics.spectralMaxIcObs = ev.spectralMaxIcObs;
  // `stabilityFinite` is in EVERY dataset's advertised battery ("did the rollout stay finite over the
  // horizon"); the value rides in `errorTrace.stability` and is copied to the flat key here, so the
  // facet projects a value. An advertised facet that is always absent reads as "measured, nothing
  // there", which is worse than not advertising it. Log-only: the gate
  // and diagnose keep reading `ev.errorTrace.stability` directly and are unaffected.
  if (ev.errorTrace?.stability !== null && ev.errorTrace?.stability !== undefined) {
    metrics.stability = ev.errorTrace.stability;
  }
  // The SELECTION-horizon amplitude band's input, persisted on every admitted simulation so a KB row
  // states the amplitude it was admitted at, not only that it cleared some band. Distinct from
  // `tempVarRatioMinIcObs` above (min over ICs) — see the trace-field note in loop/types.ts.
  if (ev.tempVarRatioMin !== null && ev.tempVarRatioMin !== undefined) metrics.tempVarRatioMin = ev.tempVarRatioMin;
  // …and its MEAN-over-fields sibling, which two consumers read:
  //   · `buildTree` (below) sets `node.tvarRatio` from it under objective=profile, and the profile
  //     panel leads every node line with `var=<ratio>`, buckets its VALIDITY-FIRST slice on
  //     [0.5, 2.0], ranks its MOST-DYNAMIC slice by |ratio − 1|, and falls back to it for the
  //     frozen/blown/dynamic regime label;
  //   · `metricProjection`'s `tvarRatio` projector reads it for the deep panel.
  // Unwritten, `node.tvarRatio` is undefined, the panel prints `var=—`, BOTH dynamics-aware slices
  // degenerate to id order (one bucket / an Infinity key), and the regime label can only come from a
  // prior diagnosis. This write is what makes "admitted but LABELLED frozen" possible at all.
  if (ev.tempVarRatioMean !== null && ev.tempVarRatioMean !== undefined) metrics.tempVarRatioMean = ev.tempVarRatioMean;
  // Object-leak + incompressibility residual (log-only).
  if (ev.valObjectLeakFrac !== null && ev.valObjectLeakFrac !== undefined) metrics.valObjectLeakFrac = ev.valObjectLeakFrac;
  if (ev.valDivergenceResidual !== null && ev.valDivergenceResidual !== undefined) metrics.valDivergenceResidual = ev.valDivergenceResidual;
  if (ev.valPressureGaugeOffsetRms !== null && ev.valPressureGaugeOffsetRms !== undefined) metrics.valPressureGaugeOffsetRms = ev.valPressureGaugeOffsetRms;
  if (ev.valPressureCenteredRmse !== null && ev.valPressureCenteredRmse !== undefined) metrics.valPressureCenteredRmse = ev.valPressureCenteredRmse;
  if (ev.valPressureGradientRelativeError !== null && ev.valPressureGradientRelativeError !== undefined) metrics.valPressureGradientRelativeError = ev.valPressureGradientRelativeError;
  // DEPTH + COLLAPSE facets from THIS iteration's own evaluation horizon (log-only; no gate or
  // selection path reads them). Persisted on the node so the tree/profile view and the parent prompt
  // block can show what `valRmse` cannot: whether the prediction is tracking or dying. Only the
  // scalars land here — `metrics` is a numeric blob, and the per-channel arrays ride the trace.
  for (const key of [
    "trainTerminalRmse", "trainVariancePenalty", "trainSpectralPenalty",
    "trainDynamicsPenalty", "trainEnergyFraction", "trainTerminalStateCorrelation",
    "terminalRmse", "terminalVariancePenalty", "terminalSpectralPenalty", "terminalDynamicsPenalty",
    "terminalDivergedFrac", "terminalSigmaClim",
    "terminalStateCorrelation", "terminalStateCorrelationMin",
    "valStructuralAmplification", "valStructuralAmplificationMin",
    "valStructuralRatioPred", "valStructuralRatioTruth",
    "valZeroRegionFrac", "valZeroRegionLeakRms", "valConstraintResidualMaxRatio",
  ] as const) {
    const v = ev[key];
    if (typeof v === "number" && Number.isFinite(v)) metrics[key] = v;
  }
  // HORIZON SHAPE (log-only): one-step / final-step error, the step the error curve reaches the
  // spatial-mean control, the step correlation reaches 0, and the log-log growth exponent. Persisted
  // on the node so a KB row states WHERE its error came from, not only how much of it there was —
  // `valRmse` is this curve's mean and two nodes with the same mean can have opposite shapes. Nothing
  // in selection, admission, the gate, or `METRIC_BESTS` reads any of these keys.
  Object.assign(metrics, horizonMetrics);
  Object.assign(metrics, bandMetrics);
  // The scored-IC denominator for every facet mean.
  if (ev.valNScoredIc !== null && ev.valNScoredIc !== undefined) metrics.valNScoredIc = ev.valNScoredIc;
  if (ev.valNTotalIc !== null && ev.valNTotalIc !== undefined) metrics.valNTotalIc = ev.valNTotalIc;
  if (ev.testRmse !== null && ev.testRmse !== undefined) metrics.testRmse = ev.testRmse;
  if (ev.oodRmse !== null && ev.oodRmse !== undefined) metrics.oodRmse = ev.oodRmse;
  // Horizon provenance. `admissionHorizon` is the horizon this node was ADMITTED at and is
  // written ONCE — re-scoring on window-advance never overwrites it, because the onset-vs-admission
  // facet needs the per-node admission horizon, not the current window.
  // Sourced from the eval's ACHIEVED horizon (`ev.rolloutHorizon`), not the requested one, so it is
  // truthful even under a fixed/baked schedule where nothing was requested.
  if (ev.rolloutHorizon > 0) {
    metrics.admissionHorizon = ev.rolloutHorizon;
    metrics.scoredHorizon = ev.rolloutHorizon; // horizon that the CURRENT valRmse reflects
    if (ev.valRmse !== null) {
      metrics.admissionValRmse = ev.valRmse;
      metrics[`valRmseAtH${ev.rolloutHorizon}`] = ev.valRmse; // horizon-tagged history
    }
  } else if (ev.shapeOk && ev.finite && ev.valRmse !== null && ev.protocol !== "predict") {
    // A `predict` evaluation has no horizon by definition; the flag below is for rollout responses.
    // Invariant flag (belt-and-braces to the py `_require_rollout_horizon` raise): a scorable admit
    // (shapeOk + finite + a real valRmse) with rolloutHorizon===0 is impossible on the normal path —
    // `score_splits` always reports >=1. If it happens, `admissionHorizon` silently stays unset on an
    // ADMITTED sim (the onset-vs-admission facet then reads a false absence). Never silent: name it.
    process.stderr.write(
      `[horizon] ${p.datasetId} ${versionLabel(simulationId)}: scorable admit (shapeOk+finite, valRmse=${ev.valRmse}) but ` +
      `rolloutHorizon===0 — admissionHorizon left UNSET (the evaluator did not report rollout_horizon).\n`,
    );
  }

  // DID THIS INCREMENT MOVE ANYTHING? Compared on the METRICS — the candidate's scored numbers
  // against the stored numbers of the node it was built on — because a different program that
  // computes the parent's trajectory is invisible in the source, in the code hash and in the
  // admission decision alike. See `inertIncrement.ts` for an example.
  // Recorded in the trace below and surfaced to the next iteration through `inertState`; nothing
  // reads it as a gate, an objective or a parent-choice input.
  inertIncrement = detectInertIncrement({
    parentId: parentEdges[0]?.id ?? null,
    parentMetrics,
    metrics,
  });
  // Withheld under `--feedback off` for the same reason the physics diagnosis and the horizon
  // reading are: it is per-attempt feedback about the agent's own last work, and a run with feedback
  // off must not receive it through a side door. The trace records it either way.
  if (p.inertState) {
    p.inertState.last = inertIncrement
      ? { simulationId, parentId: inertIncrement.parentId, reason: inertIncrement.reason,
          comparedMetrics: inertIncrement.comparedMetrics }
      : undefined;
  }

  const analysisSeq = kb.listAnalyses({ datasetId: p.datasetId }).length + 1;
  const analysisId = `${p.datasetId}-a${String(analysisSeq).padStart(3, "0")}`;

  // What lands on `simulations.notes`.
  //
  // When the EVALUATION call wrote a summary, that summary IS the notes field — it is the readable
  // explanation the field exists to carry, and prepending the generation call's own notes and the
  // raw diagnostics in front of it would bury it. The diagnostics are not lost: they are on the
  // Analysis record (`diagnostics`) and in the trace, which is where a reader looking for numbers
  // goes. When no summary was written (no summarizer, or the call failed) the
  // `notes | diagnostics: …` composition stands, so a run without call 3 is unchanged.
  const composedNotes = [result.candidate.notes ?? "", diag && `diagnostics: ${diag}`]
    .filter(Boolean)
    .join(" | ");
  // CALL 3 on the admit path. Runs BEFORE `addSimulation` so the write-up lands with the row rather
  // than as a follow-up UPDATE — a summary written by a second statement is a summary that is
  // missing whenever the process dies between the two.
  const admittedSummary = await runSummaryCall(true, simulationId, metrics);
  if (admittedSummary) summaryRecord = { text: admittedSummary, target: "simulation" };
  kb.addSimulation({
    id: simulationId,
    datasetId: p.datasetId,
    tags: result.candidate.tags,
    runCode: result.candidate.runCode,
    language: result.candidate.language,
    capabilityBundle: result.candidate.capabilityBundle ?? null,
    capabilityUses: result.candidate.usedCapabilities ?? [],
    implementationKind: result.candidate.artifactChoice?.kind ?? "inline",
    baseCapabilityHash: result.candidate.artifactChoice?.baseCapabilityHash ?? null,
    createdByAnalysisId: analysisId,
    mcTier: mc.tier,
    metrics,
    notes: admittedSummary ?? composedNotes,
  });
  // Parent ids were decided before the admission branch and resolved against the captured, active,
  // same-dataset, non-cheat tree. Admission never re-resolves or falls to root.
  const predictionResults = proposal
    ? assessExpectedChanges(proposal.expectedChanges, parentMetrics, metrics)
    : {};
  if (proposal) {
    const deltaId = `${p.datasetId}-o-${createHash("sha256").update(
      `${simulationId}\0${JSON.stringify(proposal.expectedChanges)}\0${JSON.stringify(predictionResults)}`,
    ).digest("hex").slice(0, 16)}`;
    const statuses = Object.values(predictionResults).map((result) => result.status);
    const supported = statuses.filter((status) => status === "supported").length;
    const contradicted = statuses.filter((status) => status === "contradicted").length;
    const unmeasured = statuses.filter((status) => status === "unmeasured").length;
    kb.addObservation({
      id: deltaId,
      datasetId: p.datasetId,
      simulationId,
      toolName: "parent_delta",
      toolVersion: "parent-delta/1",
      scope: "val_sanitized",
      parameters: {
        parentSimulationId: parentEdges[0]?.id ?? null,
        expectedChanges: proposal.expectedChanges,
      },
      measurements: {
        predictions: predictionResults,
        coverage: {
          rolloutHorizon: ev.rolloutHorizon,
          scoredInitialConditions: ev.valNScoredIc ?? null,
          totalInitialConditions: ev.valNTotalIc ?? null,
          finite: ev.finite,
          shapeOk: ev.shapeOk,
        },
      },
      summary: `Prediction check: ${supported} supported, ${contradicted} contradicted, ${unmeasured} unmeasured.`,
      applicability: {
        status: unmeasured === statuses.length ? "conditional" : "valid",
        reason: unmeasured > 0 ? `${unmeasured} declared metrics lacked parent/child coverage` : "all declared metrics measured",
      },
      artifactRefs: [],
      provenance: {
        attemptId,
        split: "val_sanitized",
        simulationId,
        parentSimulationId: parentEdges[0]?.id ?? null,
        horizon: ev.rolloutHorizon,
      },
      status: "complete",
    });
  }

  // Direction judgment from stored facets (frozen / blowup / on_track + operator, incl. the
  // blowup→tune guard). The agent's DECLARED operator ("# OPERATOR: <enum>") wins over the heuristic
  // when present (it's the agent's actual change intent); the heuristic is the fallback.
  const dir = diagnoseDirection(ev, result.candidate.runCode);
  const declaredOp = parseDeclaredOperator(result.candidate.runCode);
  kb.addAnalysis({
    id: analysisId,
    datasetId: p.datasetId,
    comparedSimulationIds: comparedIds,
    code: method.name,
    findings: result.findings,
    diagnostics: diag,
    errorTrace: (ev.errorTrace ?? {}) as Record<string, unknown>,
    failureMode: dir.failureMode,
    // The agent's declaration wins over the direction heuristic. The profile objective strips the
    // prescriptive operator (a frozen node does not always need a component added or removed):
    // no directive verb reaches the agent; the descriptive failureMode above still records WHAT erred.
    recommendedOperator: declaredOp ?? dir.recommendedOperator,
    // The separate diagnosis call is retired: its duty moved into the per-iteration selection and
    // evaluation calls. The record's columns are retained so older KBs and bundles still parse, and
    // are left at their defaults — nothing writes them now.
    observationIds: proposal?.observationIds ?? [],
    hypothesis: proposal?.hypothesis ?? "",
    proposedChange: proposal?.change ?? "",
    expectedChanges: proposal?.expectedChanges ?? {},
    predictionResults,
    producedSimulationId: simulationId,
  });
  for (const parent of parentEdges) {
    kb.addLineage({ childId: simulationId, parentId: parent.id });
  }

  // Harvest the simulation's fit() as a first-class, queryable CALIBRATION (the
  // transferable artifact), linked to this simulation. Only when
  // fitting actually ran this iteration; the fit hook stays the authoring mechanism.
  const fitCode = extractFit(result.candidate.runCode);
  if (fitCode) {
    const calSeq = kb.listCalibrations({ datasetId: p.datasetId }).length + 1;
    kb.addCalibration({
      id: `${p.datasetId}-c${String(calSeq).padStart(3, "0")}`,
      datasetId: p.datasetId,
      code: fitCode,
      simulationIds: [simulationId],
      findings: ev.findings ?? "",
    });
  }

  // Every admitted version stays active as a stepping stone: nothing is superseded.

  // Only an admitted evaluator artifact becomes automatic feedback. Rejected staging files
  // were deleted above; this state points the NEXT iteration at the exact retained selection rollout.
  if (p.visionState && rolloutStage && existsSync(rolloutStage)) {
    p.visionState.lastAdmitted = { id: simulationId, rolloutPath: rolloutStage };
  }
  if (p.visionState && trainRolloutStage && existsSync(trainRolloutStage)) {
    p.visionState.lastAdmittedTrain = { id: simulationId, rolloutPath: trainRolloutStage };
  }

  emitTrace([], analysisId);
  return {
    ...base,
    failedCalls: failedCalls(),
    superseded: [],
    analysisId,
    message: `admitted (${tierLabel(mc.tier)})`,
  };
}

export interface DiscoveryOptions {
  /** Hook for progress logging (stderr). `at` is the dataset's iteration counted from 1, of its
   *  budget: the form the progress lines and `summary.md` print (the trace counts from 0). */
  onIteration?: (log: IterationLog, at: { iteration: number; of: number }) => void;
  /** Awaited after each iteration, after its trace line and before the run's guards: validates and
   *  stores `analysis-content/` written by the write-up call. Must not throw. `at` as for `onIteration`. */
  afterIteration?: (log: IterationLog, at: { iteration: number; of: number }) => Promise<void>;
  /** Analysis-content port passed to each iteration's write-up call (on by default unless
   *  `--no-analysis-content`). */
  writeupMapping?: WriteupMappingPort;
  /** Hook for progress logging (stderr): an agent call of an iteration starts. `iteration` counts
   *  from 1 within the dataset, as `onIteration`'s `at`. */
  onCall?: (call: { datasetId: string; iteration: number; of: number; kind: AgentCallKind; agent: string }) => void;
  /** Hook for progress output and the run's status file: a step starts or ends. The iteration steps
   *  carry the dataset iteration counted from 1; the dataset steps (reference controls, held-out
   *  test) carry null. */
  onPhase?: (at: PhaseContext, e: PhaseEvent) => void;
  /** Per-iteration audit sink; receives every iteration's TraceEvent. */
  onTrace?: (e: TraceEvent) => void;
  /** Fired once per dataset, at the moment the solved stop fires, with the verdict that fired it. The
   *  verdict carries the EFFECTIVE threshold, the criterion actually applied and every channel's own
   *  number — a terminal stop must be readable from the run's own output, not from a schema default. */
  onSolved?: (datasetId: string, verdict: SolvedVerdict, at: { iteration: number; of: number }) => void;
  /** The run bundle's `rollouts/` dir; when set, admitted candidates' scored rollouts are staged
   *  there for replay-rendering. */
  rolloutDir?: string;
  /** Per-dataset ring size for REJECTED candidates' staged rollouts (default 3; 0 = unlink). No CLI
   *  flag: the default is the policy, and an embedder that needs a different disk budget sets it. */
  rejectedRetention?: number;
  /** Start position for a run executed in steps (`autosim init` and `autosim iter`). Absent = the
   *  start of the spec, which is what `autosim run` uses. */
  cursor?: RunCursor;
  /** A failure found before the loop (the metric worker's start-up check): the run stops with the
   *  infrastructure status before the first dataset's iteration 0, as for a failed framework control. */
  startupFailure?: string;
  /** Loop state returned by the previous step (`DiscoveryResult.carry`), restored before the first
   *  iteration of this call. */
  carry?: LoopCarry;
  /** Number of iterations this call may execute. Absent = no limit (the whole spec). `0` prepares
   *  the dataset at the cursor (metric battery, in-band controls, startup health check) and runs no
   *  iteration. The end-of-dataset steps (held-out test, curation) run in the call that spends the
   *  dataset's last iteration, so `init` followed by N single-iteration calls performs the same
   *  operations in the same order as one unlimited call. */
  maxIterations?: number;
  /** How the run continues from its KB after the resumable stop `error` (`continuationCommand` in
   *  `runError.ts`, `stoppedRunCommand` in `cli/runDirCollision.ts`): the end of its fix, read when the
   *  run stops. Absent: the fix says "continue the run". */
  continueWith?: (error: RunError) => string;
}

/**
 * Run a full RunSpec: seed datasets, then spend the per-dataset iteration budget on each declared
 * dataset in order, on one shared KB. A run uses one agent, with no per-iteration round-robin.
 */
const HORIZON_SLICES = [1, 4, 8, 16] as const;

// On a test (+ optional train) pass, the evaluator's selection split is test.
// Older comparison code can return numeric errors from a finite prefix.
function incompleteTest(ev: EvalResponse, horizon?: number): string | null {
  const { valNScoredIc: scored, valNTotalIc: total } = ev;
  if (total != null && scored != null && (total === 0 || scored !== total)) {
    return `incomplete test rollout (${scored}/${total} cases completed)`;
  }
  if (!ev.ran || !ev.shapeOk || !ev.finite) return ev.message || "incomplete test rollout";
  if (horizon && ev.rolloutHorizon && ev.rolloutHorizon !== horizon) {
    return `expected horizon ${horizon}, evaluated ${ev.rolloutHorizon}`;
  }
  const steps = ev.testPerStepRmse?.length;
  const expected = horizon || ev.rolloutHorizon;
  if (steps != null && expected && steps !== expected) return `incomplete test curve (${steps}/${expected} leads)`;
  return null;
}

/** The three agent calls of an iteration, as the progress lines name them. */
export type AgentCallKind = "selection" | "generation" | "write-up";


/** End-of-run held-out TEST scoring (conditional split scoring): roll out + score
 *  TEST ONLY for the run's REPORTED sim (the single best active sim) and persist testRmse + the
 *  {t+1,t+4,t+8,t+16} horizon slices onto each
 *  sim's KB metrics. Test is skipped per-candidate during the loop (the cost win); selection / gate /
 *  facets stay on val and are untouched. Best-effort: a failed test eval just leaves testRmse unset.
 *
 *  "Best" here MUST be `kb.bestSimulation` — the same selector `bundle.ts` reports and the loop
 *  ranks on. A plain `argmin(valRmse)` ignores `objectiveScore`: whenever objectiveScore is not the
 *  validation RMSE (a hook's `objective`) the two argmins diverge, and the run would test-score a sim
 *  that is NOT the one it selected and reported. One selector, one source of truth: never re-derive
 *  it here. */
export async function scoreHeldOutTest(
  kb: KB, evalClient: EvalClient, datasetId: string,
  terminalHorizon = 0, nScoredFields?: number,
): Promise<void> {
  const dataset = kb.getDataset(datasetId);
  if (!dataset) return;
  const staticFields = deliversStaticFields(dataset);
  const active = kb.listSimulations({ datasetId });
  if (active.length === 0) return;
  // The terminal report pass stays a FIXED horizon so runs are comparable — but a
  // dataset that cannot REACH it must be rolled to its feasible ceiling instead, or the request dies
  // (the_well: ~101 frames, so @256 raises inside WellDataset) and testTerminalRmse silently lands
  // unset. Clamp + say so; `terminalHorizon` is persisted per sim, so a clamped run is never mistaken
  // for a @256 run when the numbers are compared across families.
  const clamped = terminalHorizonFor(terminalHorizon, dataset.maxHorizon);
  if (clamped !== terminalHorizon) {
    verboseLog(
      `[terminal] ${datasetId}: terminalHorizon ${terminalHorizon} exceeds the dataset's feasible ` +
      `maxHorizon ${dataset.maxHorizon} — rolling to ${clamped} (stepped down the doubling ladder; the ` +
      `raw ceiling starves the train/val/test draw). Terminal metrics for this dataset are @${clamped}, ` +
      `NOT @${terminalHorizon}: do not compare them across families.\n`,
    );
    terminalHorizon = clamped;
  }
  // The run's single declared best (objectiveScore ?? valRmse).
  const elites = [kb.bestSimulation(datasetId)]
    .filter((s): s is (typeof active)[number] => s != null);
  const comparisonCode = kb.getMeta("comparisonCode") ?? "";
  for (const sim of elites) {
    // Fit at admission depth on the held-out pass. `splits:["test"]` + `fit:true` is a SILENT NO-OP:
    // `runner.py` writes `train_fit.npz` only when `train` is requested, and `simulation_runner.py`
    // gates `fit()` on that file — so `testRmse`/`testTerminalRmse` would grade the candidate's
    // UNFITTED FALLBACK.
    //
    // `train` is therefore requested whenever the candidate defines `fit()` (the admission path's
    // idiom). The scorer prefers `val` > `test` > first, so `sel` stays TEST and the facets +
    // `rollout_horizon` still describe the test rollout (see rollout_rmse.py `sel_name`).
    //
    // The fit is pinned at the ADMISSION depth, never at the roll depth: a candidate whose `fit()`
    // reads `data_out` re-sizes itself from its supervision, so fitting at T would report a DIFFERENT
    // PROGRAM than the one the run admitted (the fit-horizon freeze artifact). `fitHorizon >
    // rolloutHorizon` is a hard runner error, so only pin it when it fits under the roll depth.
    const admissionHorizon = sim.metrics?.admissionHorizon;
    // A `predict` program has no horizon: `fit()` on the training examples is the admitted program.
    const predictDs = isPredictDataset(dataset);
    const pinnable = predictDs || (typeof admissionHorizon === "number" && admissionHorizon > 0);
    // 🔴 Omitting `fitHorizon` does NOT mean "fit, unpinned" — it means `fit()` runs at the ROLL
    // depth, i.e. T=256 on the terminal pass. That IS the fit-horizon freeze artifact: a `fit()` that
    // reads `data_out` is re-fitted into a different program than the run admitted, silently and with
    // plausible numbers. `admissionHorizon` is absent on nodes recorded before the admission horizon
    // existed, so any backfill over an older KB would hit it.
    // Never fall through to fit-at-roll-depth: SKIP the fit and record that we did.
    const wantFit = definesFit(sim.runCode) || definesCapabilityFit(sim.capabilityBundle);
    /** Can we fit at the ADMISSION depth for a roll of this depth? If not, we must not fit at all.
     *  `fitHorizon > rolloutHorizon` is a hard runner error, so an admission deeper than the roll is
     *  equally unpinnable — and equally must not fall through. Order is irrelevant to the scorer
     *  (it selects by NAME: val > test > first) and to the access codes (fixed build order). */
    const canFit = (rollDepth?: number): boolean =>
      wantFit && pinnable && (predictDs || rollDepth === undefined || (admissionHorizon as number) <= rollDepth);
    const reqFor = (rollDepth?: number) => {
      const ok = canFit(rollDepth);
      if (wantFit && !ok) {
        verboseLog(
          `[terminal] ${datasetId}/${sim.id}: candidate defines fit() but its admission depth is ` +
          `${pinnable ? `${admissionHorizon}, deeper than the roll depth ${rollDepth}` : "UNKNOWN (no " +
          "admissionHorizon — a node recorded before the admission horizon existed?)"} — REFUSING to fit, because omitting fitHorizon ` +
          `would fit at the ROLL depth and re-fit this candidate into a different program than the run ` +
          `admitted (the fit-horizon freeze artifact). Scoring the UNFITTED program: testTerminal* for ` +
          `this sim describe its fallback constants. Re-score with a measured K (the trace's non-zero ` +
          `eval.rolloutHorizon) to fix.\n`,
        );
      }
      return {
        splits: ok ? ["test", "train"] : ["test"],
        fitHorizon: ok && !predictDs ? (admissionHorizon as number) : undefined,
      };
    };
    // Persisted so a downstream rollup can tell "unfitted because we REFUSED" from "unfitted because
    // the candidate has no fit()".
    const requestedFit = canFit(undefined);
    if (wantFit && !pinnable) kb.updateSimulationMetrics(sim.id, { terminalFitSkipped: 1 });
    let testScored = false;
    try {
      const ev = await evalClient.evaluate({
        simulationId: sim.id, datasetId, runCode: sim.runCode, language: sim.language,
        capabilityBundle: sim.capabilityBundle ?? undefined,
        usedCapabilities: sim.capabilityUses ?? [],
        accessCode: dataset.accessCode, comparisonCode, fieldNames: dataset.fieldNames,
        staticFieldNames: dataset.staticFieldNames, exposeStaticFields: staticFields,
        ...reqFor(undefined), fit: true, feedback: false, objective: "rmse", nScoredFields,
      });
      const incomplete = predictDs ? null : incompleteTest(ev);
      if (incomplete || ev.testRmse == null || !Number.isFinite(ev.testRmse)) {
        const msg = (incomplete || ev.message || "").trim();
        let report: HeldOutTestReport;
        if (/no test split/i.test(msg)) {
          report = { status: "not_run", testRmse: null, fitFallback: false, reason: msg };
          verboseLog(`[test] ${datasetId}/${sim.id}: held-out test not run (${msg})\n`);
        } else if (/^stub verdict\b/i.test(msg)) {
          report = { status: "not_run", testRmse: null, fitFallback: false, reason: "stub evaluator (no test split)" };
        } else {
          const reason = msg
            || (!ev.ran ? "candidate failed to run on test split"
              : !ev.finite ? "candidate produced non-finite output on test split"
              : !ev.shapeOk ? "candidate output shape mismatch on test split"
              : "evaluator returned no testRmse");
          report = { status: "failed", testRmse: null, fitFallback: false, reason };
          process.stderr.write(`[test] ${datasetId} ${versionLabel(sim.id)}: held-out test failed — ${reason}\n`);
        }
        recordHeldOutTest(kb, sim.id, report);
        continue;
      }
      testScored = true;
      const patch: Record<string, number> = { testRmse: ev.testRmse };
      const curve = ev.testPerStepRmse;
      if (curve) for (const k of HORIZON_SLICES) if (curve.length >= k) patch[`testRmseT${k}`] = curve[k - 1]!;
      if (ev.testFrmseLow != null) patch.testFrmseLow = ev.testFrmseLow;
      if (ev.testFrmseMid != null) patch.testFrmseMid = ev.testFrmseMid;
      if (ev.testFrmseHigh != null) patch.testFrmseHigh = ev.testFrmseHigh;
      for (const [band, arr] of [["Low", ev.testFrmseLowPerStep], ["Mid", ev.testFrmseMidPerStep],
        ["High", ev.testFrmseHighPerStep]] as const) {
        if (arr) for (const k of HORIZON_SLICES) if (arr.length >= k) patch[`testFrmse${band}T${k}`] = arr[k - 1]!;
      }
      if (ev.valDynamicsPenalty != null) patch.testDyn = ev.valDynamicsPenalty;
      if (ev.valSpectralPenalty != null) patch.testSpectral = ev.valSpectralPenalty;
      if (ev.valVariancePenalty != null) patch.testVar = ev.valVariancePenalty;
      kb.updateSimulationMetrics(sim.id, patch);

      let report: HeldOutTestReport;
      if (wantFit && !requestedFit) {
        report = {
          status: "scored_unfitted",
          testRmse: ev.testRmse,
          fitFallback: true,
          reason: "admissionHorizon missing; fit() skipped",
        };
      } else if (!wantFit && !ev.fitDefined) {
        report = {
          status: "scored_unfitted",
          testRmse: ev.testRmse,
          fitFallback: false,
          reason: "candidate defines no fit()",
        };
      } else if (ev.fitContractViolation) {
        report = {
          status: "scored_unfitted",
          testRmse: ev.testRmse,
          fitFallback: true,
          reason: ev.fitContractViolation,
        };
      } else if (ev.fitExecuted) {
        report = {
          status: "scored_fitted",
          testRmse: ev.testRmse,
          fitFallback: false,
          reason: null,
        };
      } else {
        const reason = ev.fitDefined
          ? (ev.fitStaged ? "fit() staged but did not execute" : "fit() defined but train split was not staged")
          : "fit() requested but evaluator did not report fit execution";
        report = {
          status: "scored_unfitted",
          testRmse: ev.testRmse,
          fitFallback: true,
          reason,
        };
      }
      recordHeldOutTest(kb, sim.id, report);
      if (report.fitFallback) {
        process.stderr.write(
          `[test] ${datasetId}/${sim.id}: held-out test ${formatHeldOutTest(report, (v) => String(v))}\n`,
        );
      }
    } catch (err) {
      const reason = err instanceof Error ? err.message : String(err);
      process.stderr.write(`[test] ${datasetId} ${versionLabel(sim.id)}: held-out test threw — ${reason}\n`);
      try {
        recordHeldOutTest(kb, sim.id, { status: "failed", testRmse: null, fitFallback: false, reason });
      } catch { /* KB write itself is best-effort */ }
    }
    if (!testScored) continue;
    // rmse@T terminal pass: a SECOND TEST eval at the long horizon T. Kept
    // separate so the horizon-averaged testRmse + {t+1..16} slices above stay at the
    // baked horizon (additive). Persists the terminal metrics (T-agnostic key + the T).
    // The terminal pass stays BEST-EFFORT (a failure must not abort the run) but is never SILENT.
    // Two quiet paths existed: the eval throwing, and the eval returning no terminal metric (e.g.
    // `access code failed: AssertionError` when the requested horizon exceeds the trajectory). Both
    // left the sim with `terminalHorizon` set and no `testTerminalRmse` — indistinguishable from a
    // pass that was never attempted. Now: a loud stderr line naming the reason, plus a PERSISTED
    // `terminalFailed` marker (metrics are numeric, so 1/0 rather than a message) so a downstream
    // rollup can tell "no terminal metric because it FAILED" from "no terminal metric requested".
    // A long terminal replay of every profile node can multiply an already expensive run by the
    // archive size. The unbiased held-out set above is automatic; terminal evaluation is
    // deferred until explicit post-hoc candidates are named.
    // A `predict` dataset has no horizon: the test score above is its whole held-out report.
    if (terminalHorizon > 0 && !predictDs) {
      // A terminal roll shallower than the admission depth cannot pin the fit (for example a
      // clamped horizon of 16 under an admission depth of 24): its testTerminal* describe the
      // unfitted program, and the marker says so.
      const tp: Record<string, number> = { terminalHorizon, ...(wantFit && !canFit(terminalHorizon) ? { terminalFitSkipped: 1 } : {}) };
      try {
        const evT = await evalClient.evaluate({
          simulationId: sim.id, datasetId, runCode: sim.runCode, language: sim.language,
          capabilityBundle: sim.capabilityBundle ?? undefined,
          usedCapabilities: sim.capabilityUses ?? [],
          accessCode: dataset.accessCode, comparisonCode, fieldNames: dataset.fieldNames,
          staticFieldNames: dataset.staticFieldNames, exposeStaticFields: staticFields,
          ...reqFor(terminalHorizon), fit: true, feedback: false, objective: "rmse", nScoredFields,
          rolloutHorizon: terminalHorizon,
        });
        const rt = evT.testTerminalRmse ?? evT.terminalRmse;
        const incomplete = incompleteTest(evT, terminalHorizon);
        if (evT.valNTotalIc != null) tp.testTerminalNTotalIc = evT.valNTotalIc;
        if (evT.valNScoredIc != null) tp.testTerminalNScoredIc = evT.valNScoredIc;
        if (incomplete || rt == null || !Number.isFinite(rt)) {
          tp.terminalFailed = 1;
          process.stderr.write(
            `[terminal] ${datasetId}/${sim.id}: terminal eval @${terminalHorizon} returned NO terminal ` +
            `metric — ${incomplete || evT.message || "(no message)"}. Persisting terminalFailed=1; this sim has NO ` +
            `@${terminalHorizon} number. Do NOT read its absence as a passing or missing-by-design result.\n`,
          );
        } else {
          tp.terminalFailed = 0;
          tp.testTerminalRmse = rt;
          if (evT.terminalVariancePenalty != null) tp.testTerminalVariancePenalty = evT.terminalVariancePenalty;
          if (evT.terminalSpectralPenalty != null) tp.testTerminalSpectralPenalty = evT.terminalSpectralPenalty;
          if (evT.terminalDynamicsPenalty != null) tp.testTerminalDynamicsPenalty = evT.terminalDynamicsPenalty;
          if (evT.terminalDivergedFrac != null) tp.testTerminalDivergedFrac = evT.terminalDivergedFrac;
          if (evT.terminalSigmaClim != null) tp.testTerminalSigmaClim = evT.terminalSigmaClim;
        }
        const stale = Object.keys(sim.metrics).filter(k => k.startsWith("testTerminal") && !(k in tp));
        kb.updateSimulationMetrics(sim.id, tp, stale);
      } catch (err) {
        tp.terminalFailed = 1;
        process.stderr.write(
          `[terminal] ${datasetId}/${sim.id}: terminal eval @${terminalHorizon} THREW — ` +
          `${err instanceof Error ? err.message : String(err)}. Persisting terminalFailed=1.\n`,
        );
        const stale = Object.keys(sim.metrics).filter(k => k.startsWith("testTerminal"));
        try { kb.updateSimulationMetrics(sim.id, tp, stale); } catch { /* KB write itself is best-effort */ }
      }
    }
  }
}

export async function runDiscovery(
  deps: LoopDeps,
  run: RunSpec,
  opts: DiscoveryOptions = {},
): Promise<DiscoveryResult> {
  const { kb } = deps;
  // Every request carries its dataset's protocol (`eval/protocolClient.ts`).
  const protocolEvalClient = withProblemProtocol(deps.evalClient, kb);
  const logs: IterationLog[] = [];
  let globalIter = 0;

  if (run.windowHorizon !== undefined) {
    process.stderr.write(
      `[window] selection horizon PINNED at ${run.windowHorizon} for every dataset — this sets ` +
      "$AUTOSIM_INTERNAL_RP_HORIZON and therefore BYPASSES any per-dataset horizon cap the access code bakes. " +
      "Leave the horizon blank to use each dataset's seed-baked horizon.\n",
    );
  }

  /** This dataset's selection horizon, clamped by its feasibility ceiling. Constant across the
   *  dataset's iterations: there is no expanding curriculum, so there is no advance and therefore
   *  no incumbent re-scoring (`rescoreAtWindow` fires only on an advance, which the `fixed` path
   *  never produces). */
  const windowFor = (datasetId: string): number | undefined =>
    selectionHorizonFor(run.windowHorizon, kb.getDataset(datasetId)?.maxHorizon ?? null);

  // Per-dataset holder of the agent's own last attempt, carried across iterations for the vision
  // render (rejected sims aren't in the KB, so the render target lives here, not in kb.bestSimulation).
  const visionStates = new Map<string, {
    last?: { id: string; runCode: string };
    lastAdmitted?: { id: string; rolloutPath: string };
    lastAdmittedTrain?: { id: string; rolloutPath: string };
  }>();
  const visionStateFor = (id: string) => {
    let s = visionStates.get(id);
    if (!s) visionStates.set(id, (s = {}));
    return s;
  };
  // …and the same carrier for the horizon-resolved reading of that attempt (the per-step curves are
  // not in the KB either, and on a strictly-gated run no candidate ever reaches the KB at all).
  const horizonStates = new Map<string,
    { last?: { simulationId: string; profile: HorizonProfile; band?: BandProfile | null } }>();
  const horizonStateFor = (id: string) => {
    let s = horizonStates.get(id);
    if (!s) horizonStates.set(id, (s = {}));
    return s;
  };
  // …and for the inert-increment verdict on the last admitted candidate. Per dataset, like the two
  // above: a run models several datasets in order and the statement is about THIS one's lineage.
  const inertStates = new Map<string, { last?: InertIncrementFeedback }>();
  // A run executed in steps hands the previous step's holders back (plain JSON, see LoopCarry).
  for (const [id, s] of Object.entries(opts.carry?.vision ?? {})) visionStates.set(id, s as never);
  for (const [id, s] of Object.entries(opts.carry?.horizon ?? {})) horizonStates.set(id, s as never);
  for (const [id, s] of Object.entries(opts.carry?.inert ?? {})) inertStates.set(id, s as never);
  const guards: LoopCarry["guards"] = { ...(opts.carry?.guards ?? {}) };
  const inertStateFor = (id: string) => {
    let s = inertStates.get(id);
    if (!s) inertStates.set(id, (s = {}));
    return s;
  };

  // In-band trivial controls: persistence + homogenizer, scored ONCE per dataset and cached for
  // every iteration of that dataset. Evaluated at the dataset's FIRST-iteration selection horizon and
  // the run's treatment (scored channels, spatial scale, static fields), so the reference is
  // comparable to what a candidate sees.
  const controlCache = new Map<string, InBandControls>();
  // A run executed in steps evaluates the controls once, in the step that starts the dataset.
  for (const [id, c] of Object.entries(opts.carry?.controls ?? {})) controlCache.set(id, c as InBandControls);
  const controlsFor = async (datasetId: string, selectionHorizon: number | undefined) => {
    const cached = controlCache.get(datasetId);
    if (cached) return cached;
    const dataset = kb.getDataset(datasetId);
    if (!dataset) return undefined;
    // The persistence and homogenizer controls are rollouts; a `predict` dataset has the train-mean
    // control instead (below, at the startup check).
    if (isPredictDataset(dataset)) return undefined;
    const controls = await evaluateInBandControls(
      deps.evalClient, dataset, kb.getMeta("comparisonCode") ?? "",
      { selectionHorizon, nScoredFields: run.nScoredFieldsBy?.[datasetId] },
    );
    controlCache.set(datasetId, controls);
    return controls;
  };

  const ensureDataset = (id: string) => {
    if (!kb.getDataset(id)) {
      kb.addDataset({
        id,
        accessCode: `# access code for ${id} (warm-start KB placeholder)`,
        description: null,
      });
    }
    // Seed the dataset's metric BATTERY by type (the registry). Log-only — it only populates the
    // `dataset.metrics` column that the profile renderer reads; it changes no prompt/selection
    // behavior, so non-profile runs stay behaviourally identical and simply carry richer log-only
    // records.
    //
    // ⚠️ THIS MUST RUN OUTSIDE THE addDataset GUARD. Inside the early-return it would fire only for
    // datasets created HERE — but `seedForRun` (cli/commands/run.ts) creates every dataset from
    // seed.json BEFORE this loop starts, so `kb.getDataset(id)` is always truthy and the battery would
    // never be written in a seeded run. Re-seeding an existing dataset is safe: setDatasetMetrics is
    // an idempotent overwrite of a log-only column.
    kb.setDatasetMetrics(id, defaultBattery());
  };

  // One agent per run: no round-robin.
  const agent = run.agent;

  // ONE loop over ONE ordered dataset list. There is no prior/probe split: prior→probe transfer was
  // the retired premise, so every dataset gets a full per-problem search on the shared KB and every
  // dataset is measured.
  // Set once, by whichever infrastructure guard fires first, and it ends the run: there is no useful
  // work left once the framework cannot evaluate. Recorded rather than thrown — a throw would lose
  // the bundle, and giving a reconciler something truthful to read is the entire point.
  let runStatus: RunStatus | undefined;
  let runStatusDetail: string | undefined;
  /** Set when a provider usage limit stopped the run (`usageLimit.ts`). */
  let usageLimitStop: UsageLimitStop | undefined;
  /** Set when the failed-call stop fired. */
  let failedCallsStopped: Extract<NonNullable<DiscoveryResult["stopped"]>, { reason: "failed agent calls" }> | undefined;
  /** The error that ended the run (`runError.ts`), printed on stderr when it is set. */
  let stopError: RunError | undefined;
  const halt = (e: RunError): void => {
    stopError = withContinuation(e, opts.continueWith?.(e));
    try { process.stderr.write(formatRunError(stopError)); } catch { /* a full disk loses the report line only */ }
  };

  const start = opts.cursor ?? { datasetIndex: 0, datasetIteration: 0, globalIteration: 0, done: false };
  globalIter = start.globalIteration;
  let budget = opts.maxIterations ?? Number.POSITIVE_INFINITY;
  // Where the next call starts. Advanced after every iteration and every finished dataset.
  let cursor: RunCursor = { ...start, done: start.done || start.datasetIndex >= run.datasets.length };

  for (let datasetIndex = start.datasetIndex; datasetIndex < run.datasets.length && !cursor.done; datasetIndex++) {
    // A limited call that has spent its budget stops before it touches the next dataset. The first
    // dataset of the call is always prepared, so `maxIterations: 0` (init) sets it up.
    if (budget <= 0 && datasetIndex > start.datasetIndex) break;
    const entry = run.datasets[datasetIndex]!;
    const datasetId = entry.id;
    ensureDataset(datasetId);
    const selectionHorizon = windowFor(datasetId);
    const datasetAt: PhaseContext = { datasetId, iteration: null, of: run.iterations, agent };
    const scoreControls = !controlCache.has(datasetId);
    const controlsT0 = Date.now();
    if (scoreControls) opts.onPhase?.(datasetAt, { phase: "controls", state: "start" });
    const datasetControls = await controlsFor(datasetId, selectionHorizon);
    if (scoreControls) {
      opts.onPhase?.(datasetAt, { phase: "controls", state: "end", ms: Date.now() - controlsT0,
        failure: controlsInfrastructureFailure(datasetControls) ?? controlsMetricWorkerFailure(datasetControls) });
    }
    // STARTUP HEALTH SIGNAL — before iteration 0, and before a single agent call is spent. The two
    // framework controls are parameter-free programs the framework itself wrote; if they cannot be
    // evaluated, no candidate can be either, and the condition demonstrably precedes anything the
    // agent does.
    // A failure found before the run (the metric worker's start-up check in `autosim run`), or the
    // metric worker failing on a framework control: the problem's and the goal's metrics cannot be
    // computed here, and an objective computed from them would be a sentinel.
    const controlFailure = opts.startupFailure ?? controlsInfrastructureFailure(datasetControls)
      ?? controlsMetricWorkerFailure(datasetControls);
    if (controlFailure) {
      runStatus = INFRASTRUCTURE_FAILURE_STATUS;
      runStatusDetail = `startup: ${controlFailure}`;
      process.stderr.write(`[infra] ${datasetId}: ${runStatusDetail}\n`);
      process.stderr.write(
        `[infra] aborting before the first iteration — status=${INFRASTRUCTURE_FAILURE_STATUS}. `
        + "This is an environment failure, NOT a statement about the agent.\n",
      );
      halt(evaluatorRunError(controlFailure, { step: "startup", datasetId }));
      break;
    }
    // A `predict` dataset: the train-mean control is its startup health check (`loop/predictProtocol.ts`).
    const predictControl = isPredictDataset(kb.getDataset(datasetId))
      ? await evaluatePredictControl(protocolEvalClient, kb.getDataset(datasetId)!, kb.getMeta("comparisonCode") ?? "")
      : undefined;
    if (predictControl?.failure) {
      runStatus = INFRASTRUCTURE_FAILURE_STATUS;
      runStatusDetail = `startup: ${predictControl.failure}`;
      process.stderr.write(`[infra] ${datasetId}: ${runStatusDetail}\n`);
      halt(evaluatorRunError(runStatusDetail, { step: "startup", datasetId }));
      break;
    }
    if (predictControl) {
      process.stderr.write(`[predict] ${datasetId}: train-mean control val_rmse=${predictControl.valRmse}; `
        + `switched off for this dataset: ${PREDICT_SWITCHED_OFF.map((s) => s.feature).join(", ")}\n`);
    }
    // In-run guard state. Per dataset: a fresh dataset may land on a different node-local condition,
    // and a streak carried across datasets would attribute one dataset's environment to another.
    // The stall guard is per dataset for the same reason: its target ids are dataset-scoped.
    let consecutiveInfra = 0;
    let failedStreak: { datasetIteration: number; calls: FailedCall[] }[] = [];
    const stallGuard = new StallGuard();
    const firstIteration = datasetIndex === start.datasetIndex ? start.datasetIteration : 0;
    // Inside a dataset, a step continues the guard counters of the previous step.
    const carried = firstIteration > 0 ? guards[datasetId] : undefined;
    if (carried) {
      consecutiveInfra = carried.consecutiveInfra;
      failedStreak = carried.failedCalls ?? [];
      stallGuard.restore(carried.stall);
    }
    // False when this call stopped inside the dataset's budget; the end-of-dataset steps then wait
    // for the call that spends the last iteration.
    let datasetFinished = true;
    for (let i = firstIteration; i < run.iterations; i++) {
      if (budget <= 0) {
        datasetFinished = false;
        cursor = { datasetIndex, datasetIteration: i, globalIteration: globalIter, done: false };
        break;
      }
      budget -= 1;
      // A provider usage-limit refusal inside the iteration (any call kind) stops the run: the
      // iteration's knowledge-base writes are undone, it is not counted, and the cursor stays on it.
      const undo = new IterationUndo();
      const globalAtStart = globalIter;
      let log: IterationLog;
      try {
      log = await runIteration(deps, {
        ...(opts.onCall ? { onCall: (kind: AgentCallKind) => opts.onCall!({ datasetId, iteration: i + 1, of: run.iterations, kind, agent }) } : {}),
        ...(opts.onPhase ? { onPhase: (e: PhaseEvent) => opts.onPhase!({ datasetId, iteration: i + 1, of: run.iterations, agent }, e) } : {}),
        undo,
        selectionHorizon,
        datasetId,
        // This dataset's OWN index — the selection call is skipped at 0, and a run-global index
        // would skip it only for the run's first dataset.
        datasetIteration: i,
        ...(run.previousKb ? { continuation: true } : {}),
        referenceControls: datasetControls,
        visionState: visionStateFor(datasetId),
        horizonState: horizonStateFor(datasetId),
        inertState: inertStateFor(datasetId),
        agent,
        iteration: globalIter++,
        workbenchMode: deps.method.workbench === true,
        nScoredFields: run.nScoredFieldsBy?.[datasetId],
        modelLang: run.modelLang,
        rolloutDir: opts.rolloutDir,
        rejectedRetention: opts.rejectedRetention,
        solvedRmse: run.solvedRmse, // fp32 staged frames for a solving candidate (see solved.ts)
        emitTrace: opts.onTrace,
        ...(opts.writeupMapping ? { writeupMapping: opts.writeupMapping, lastOfDataset: i === run.iterations - 1 } : {}),
        // A `predict` dataset switches off the features that read trajectories (`loop/predictProtocol.ts`).
        ...protocolIterationOverrides(kb.getDataset(datasetId)),
        ...(predictControl ? { predictControlValRmse: predictControl.valRmse } : {}),
        ...(run.analysisMedia !== undefined ? { analysisMedia: run.analysisMedia } : {}),
        ...(run.analysisMediaFps !== undefined ? { analysisMediaFps: run.analysisMediaFps } : {}),
        ...(run.analysisMediaCases !== undefined ? { analysisMediaCases: run.analysisMediaCases } : {}),
        ...(run.metricsFeedback !== undefined ? { metricsFeedback: run.metricsFeedback } : {}),
      });
      } catch (error) {
        if (!(error instanceof ProviderUsageLimitError) && !(error instanceof AgentFailureError)) throw error;
        const undone = undo.run();
        globalIter = globalAtStart;
        cursor = { datasetIndex, datasetIteration: i, globalIteration: globalIter, done: false };
        if (error instanceof AgentFailureError) {
          // Authentication refused, or the agent CLI missing or crashing: no later call can succeed.
          datasetFinished = false;
          runStatus = AGENT_FAILURE_STATUS;
          runStatusDetail = error.message;
          halt(agentFailureRunError(error, { datasetId, iteration: i + 1 }));
          process.stderr.write(`[agent] run stopped at iteration ${i + 1} of ${datasetId}; ${undone} knowledge-base write(s) undone\n`);
          break;
        }
        halt(usageLimitRunError(error, { datasetId, iteration: i + 1 }));
        runStatus = PROVIDER_USAGE_LIMIT_STATUS;
        runStatusDetail = error.message;
        usageLimitStop = { callKind: error.callKind, agent: error.agent, ...error.refusal, datasetId, datasetIteration: i,
          ...(error.usage ? { usage: error.usage } : {}) };
        process.stderr.write(`[limit] ${error.message}\n`);
        process.stderr.write(`[limit] run stopped at iteration ${i + 1} of ${datasetId}; the unfinished iteration is not ` +
          `recorded (${undone} knowledge-base write(s) undone)\n`);
        datasetFinished = false;
        break;
      }
      logs.push(log);
      opts.onIteration?.(log, { iteration: i + 1, of: run.iterations });
      cursor = { datasetIndex, datasetIteration: i + 1, globalIteration: globalIter, done: false };
      if (opts.afterIteration) {
        try {
          await opts.afterIteration(log, { iteration: i + 1, of: run.iterations });
        } catch (error) {
          if (!(error instanceof ProviderUsageLimitError) && !(error instanceof AgentFailureError)) throw error;
          // The iteration is recorded: the error is the content step's, after it (`afterIterationError`).
          if (error instanceof AgentFailureError) {
            datasetFinished = false;
            runStatus = AGENT_FAILURE_STATUS;
            runStatusDetail = error.message;
            halt(afterIterationError(agentFailureRunError(error, { datasetId, iteration: i + 1 })));
            break;
          }
          halt(afterIterationError(usageLimitRunError(error, { datasetId, iteration: i + 1 })));
          runStatus = PROVIDER_USAGE_LIMIT_STATUS;
          runStatusDetail = error.message;
          usageLimitStop = { callKind: error.callKind, agent: error.agent, ...error.refusal, datasetId, datasetIteration: i + 1,
            ...(error.usage ? { usage: error.usage } : {}) };
          process.stderr.write(`[limit] ${error.message}\n[limit] run stopped after iteration ${i + 1} of ${datasetId} (recorded)\n`);
          datasetFinished = false;
          break;
        }
      }

      // IN-RUN INFRASTRUCTURE GUARD. A candidate failing on its OWN exception resets the streak —
      // that is ordinary search, and the whole point of the classification boundary in
      // `infraFailure.ts` is that only framework-side signatures count here.
      if (log.evalFailureClass === "infrastructure") {
        consecutiveInfra += 1;
        if (consecutiveInfra >= INFRA_FAILURE_ABORT_AFTER) {
          runStatus = INFRASTRUCTURE_FAILURE_STATUS;
          runStatusDetail = `${consecutiveInfra} consecutive iterations on ${datasetId} could not be `
            + `evaluated for infrastructure reasons: ${log.message}`;
          process.stderr.write(`[infra] ${runStatusDetail}\n`);
          process.stderr.write(
            `[infra] aborting at iteration ${i + 1} — status=${INFRASTRUCTURE_FAILURE_STATUS}. `
            + "This is an environment failure, NOT a statement about the agent.\n",
          );
          halt(evaluatorRunError(log.message, { step: "evaluation", datasetId, iteration: i + 1 }));
          break;
        }
      } else {
        consecutiveInfra = 0;
      }

      // IN-RUN STALLED-SEARCH GUARD (`stallGuard.ts`). The same target rejected, never evaluated,
      // iteration after iteration — whatever each rejection says — is a deterministic delivery
      // failure the search cannot route around. The dead-end record already names it, but the only
      // consumers of that record are LLM prompts, and in the observed failure (160561) the failing
      // call is exactly the one that cannot launch — so this consumer counts outcomes, not notes.
      const stallStreak = stallGuard.observe(log);
      // FAILED-CALL STOP (`STOP_AFTER_FAILED_CALLS` = 2): iterations in a row that ended with a
      // fatal failed call (no candidate, failed selection, or failed metric worker). A write-up
      // (`summary`) failure alone on an iteration that produced and evaluated a candidate is
      // non-fatal: it stays recorded in `trace.jsonl` and does not advance the stop streak.
      const fatalFailedCalls = (log.failedCalls ?? []).filter((c) => c.kind !== "summary");
      failedStreak = fatalFailedCalls.length ? [...failedStreak, { datasetIteration: i, calls: fatalFailedCalls }] : [];
      guards[datasetId] = { consecutiveInfra, stall: stallGuard.snapshot(), ...(failedStreak.length ? { failedCalls: failedStreak } : {}) };
      if (fatalFailedCalls.length) {
        process.stderr.write(`[calls] iteration ${i + 1} of ${datasetId}: failed ${fatalFailedCalls.map((c) => c.kind).join(", ")} ` +
          `(${failedStreak.length} of ${STOP_AFTER_FAILED_CALLS} in a row)\n`);
        // Each failed call with its cause, every time: the cause is otherwise only in the attempt record.
        for (const c of log.failedCalls!) process.stderr.write(`[calls]   ${c.kind}: ${c.cause.replace(/\s+/g, " ").slice(0, 500)}\n`);
      } else if (log.failedCalls?.length) {
        process.stderr.write(`[calls] iteration ${i + 1} of ${datasetId}: write-up failed (non-fatal, candidate kept)\n`);
        for (const c of log.failedCalls) process.stderr.write(`[calls]   ${c.kind}: ${c.cause.replace(/\s+/g, " ").slice(0, 500)}\n`);
      }
      if (failedStreak.length >= STOP_AFTER_FAILED_CALLS) {
        runStatus = FAILED_AGENT_CALLS_STATUS;
        runStatusDetail = `${failedStreak.length} consecutive iterations on ${datasetId} ended with failed agent calls: ` +
          failedStreak.map((f) => `iteration ${f.datasetIteration + 1}: ${f.calls.map((c) => `${c.kind} (${c.cause.slice(0, 160)})`).join("; ")}`).join(" | ");
        failedCallsStopped = { reason: "failed agent calls", datasetId, datasetIteration: i + 1, iterations: failedStreak };
        process.stderr.write(`[calls] ${runStatusDetail}\n[calls] run stopped after iteration ${i + 1} of ${datasetId}\n`);
        halt(failedCallsRunError(fatalFailedCalls, { datasetId, iteration: i + 1 }, FAILED_AGENT_CALLS_EXIT_CODE));
        break;
      }
      if (stallStreak >= STALL_ABORT_AFTER) {
        runStatus = STALLED_SEARCH_STATUS;
        runStatusDetail = `${stallStreak} consecutive iterations on ${datasetId} rejected `
          + `${versionLabel(log.simulationId)} without evaluation ever running; last message: ${log.message}`;
        process.stderr.write(`[stall] ${runStatusDetail}\n`);
        process.stderr.write(
          `[stall] aborting at iteration ${i + 1} — status=${STALLED_SEARCH_STATUS}. `
          + "Every remaining iteration would repeat this rejection; the row must not read as an "
          + "ordinary completed run.\n",
        );
        halt(stalledSearchRunError(log.message, { datasetId, iteration: i + 1 }));
        break;
      }

      // The solved stop, PER CHANNEL (see `solved.ts`). The stop is terminal, so a pooled average
      // that hides one very wrong channel must not fire it. The verdict names the criterion it applied.
      {
        const verdict = isSolved(kb.bestSimulation(datasetId)?.metrics, run.solvedRmse);
        if (verdict.solved) {
          // On the run's own log: the effective threshold and every channel's number, so the stop is
          // auditable without knowing the schema default that produced the threshold.
          opts.onSolved?.(datasetId, verdict, { iteration: i + 1, of: run.iterations });
          break; // solved → next dataset; no rollover (counts stay capped at the spec)
        }
        if (verdict.criterion === "per-channel" && verdict.pooledValRmse !== null && verdict.pooledValRmse <= verdict.threshold && verdict.breaching.length > 0) {
          const above = verdict.breaching.map((f) => `${f}=${verdict.perChannel[f]}`).join(", ");
          verboseLog(`[solved] ${datasetId} continuing: pooledValRmse=${verdict.pooledValRmse} <= ${verdict.threshold}, channel(s) above threshold: ${above}\n`);
        }
      }
    }
    // The in-run guard broke the iteration loop (or the startup check fired): the run is over. A
    // usage-limit stop is not over: its cursor stays on the iteration to run again.
    if (runStatus && !RESUMABLE_STOPS.has(runStatus)) { cursor = { ...cursor, done: true }; }
    if (runStatus && RESUMABLE_STOPS.has(runStatus)) break;
    if (!datasetFinished) break;
    // The in-run guard broke the iteration loop; do not start another dataset on the same node.
    if (runStatus) break;
    // Held-out test on this dataset's reported best version.
    const testT0 = Date.now();
    opts.onPhase?.(datasetAt, { phase: "test", state: "start" });
    await scoreHeldOutTest(
      kb, protocolEvalClient, datasetId, TERMINAL_HORIZON,
      run.nScoredFieldsBy?.[datasetId],
    );
    opts.onPhase?.(datasetAt, { phase: "test", state: "end", ms: Date.now() - testT0 });
    cursor = {
      datasetIndex: datasetIndex + 1, datasetIteration: 0, globalIteration: globalIter,
      done: datasetIndex + 1 >= run.datasets.length,
    };
  }

  // The cursor is reported only to a call executed in steps, so the result of an unlimited call
  // (`autosim run`) has no cursor field.
  const stepped = opts.cursor !== undefined || opts.maxIterations !== undefined;
  const result = summarizeIterations(
    run.id, logs, runStatus, runStatusDetail,
    stepped ? (runStatus && !RESUMABLE_STOPS.has(runStatus) ? { ...cursor, done: true } : cursor) : undefined,
  );
  if (usageLimitStop) {
    result.stopped = { reason: "provider usage limit", ...usageLimitStop };
    // The cursor of the stopped iteration, also for an unlimited call: a continuation reads it.
    result.cursor = cursor;
  } else if (failedCallsStopped) {
    result.stopped = failedCallsStopped;
    result.cursor = cursor;
  } else if (runStatus === AGENT_FAILURE_STATUS) {
    // The cursor of the stopped iteration, as for a usage limit.
    result.cursor = cursor;
  }
  if (stopError) result.error = stopError;
  if (stepped) {
    result.carry = {
      vision: Object.fromEntries(visionStates), horizon: Object.fromEntries(horizonStates),
      inert: Object.fromEntries(inertStates), guards, controls: Object.fromEntries(controlCache),
    };
  }
  return result;
}

/** The run result over a list of iteration logs. `runDiscovery` returns it for its own iterations;
 *  `autosim iter` builds it over every iteration of a run executed in steps, so metrics.json counts
 *  the whole run in both cases. */
export function summarizeIterations(
  runId: string,
  logs: IterationLog[],
  runStatus?: RunStatus,
  runStatusDetail?: string,
  cursor?: RunCursor,
): DiscoveryResult {
  const admitted = logs.filter((l) => l.admitted).length;
  const executed = logs.filter((log) => log.ran).length;
  const attempted = logs.length;
  return {
    runId,
    iterations: logs,
    admitted,
    rejected: attempted - admitted,
    attempted,
    executed,
    executionRate: attempted > 0 ? executed / attempted : 0,
    preflightRepairs: logs.reduce((sum, log) => sum + log.preflightRepairs, 0),
    // `ok` is written explicitly rather than omitted: an absent status is what a PRE-change bundle
    // has, and a reader must be able to tell "this run was classified and was fine" from "this run
    // predates classification". The two are not the same claim.
    status: runStatus ?? "ok",
    ...(runStatusDetail ? { statusDetail: runStatusDetail } : {}),
    ...(cursor ? { cursor } : {}),
  };
}
