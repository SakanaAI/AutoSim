// Shared, language-agnostic prompt material for the MODIFICATION call (`prompt.ts`).
//
// Everything here is mixed into every language profile: the rollout contract, the calibration
// guidance, the behavioural steers, the eval-budget notice, and the small context renderers that
// turn KB metrics into prompt lines. The per-language surfaces live in `languages/`; the assembler
// that orders these blocks lives in `prompt.ts`.

import type { AnalysisContext } from "./method.js";
import type { JuliaLibraryReport } from "./libraries.js";
import type { ObservationResponse } from "../protocol/observationProtocol.js";
import { FIT_FLAG_SEMANTICS, FIT_SCOPE_RULE } from "./fitExample.js";

/** The file a Python candidate writes. The Julia profile names `simulation.jl` itself. */
export const SOLUTION_FILE = "simulation.py";

import type { TrainWorkspace } from "./trainWorkspace.js";

export interface PromptOptions {
  /** Whether the agent has the `autosim` KB tools (read + curation) available. */
  kbTools?: boolean;
  /** Advertise the opt-in trusted observation workbench. */
  observationTools?: boolean;
  /** False when the agent's own `autosim observe` calls cannot read the dataset (agent sandbox):
   *  the workbench section lists no observe command. Absent = today's prompt. */
  agentObserve?: boolean;
  /** Automatically computed once per dataset before the first agent call. */
  observationProfile?: ObservationResponse;
  /** Train-only visual dataset card automatically produced by the observation workbench. */
  observationImage?: string;
  /** Exact run-resolved field subset evaluated by every metric. */
  scoredFieldNames?: string[];
  /** Libraries verified importable in THIS data-plane env (advertise-from-reality). */
  availableLibs?: string[];
  /** Julia packages probed in the eval sandbox's own project/depot — advertised positively AND
   *  negatively. Undefined / both-lists-empty ⇒ unprobed ⇒ the unverified fallback wording. */
  juliaLibs?: JuliaLibraryReport;
  /** Exact scored-rollout replay (distinct from a re-simulation of the candidate). */
  candidateResidualImage?: string;
  /** Which split `candidateResidualImage` was replayed from (`train` when available, else `val`). */
  candidateResidualSplit?: "train" | "val";
  /** Read-only staged training workspace mounted at `./train_data/`, when available. */
  trainWorkspace?: TrainWorkspace | null;
  /** Train-only animation of original dataset dynamics staged in the workdir. */
  observationVideo?: string;
  /** Exact scored-rollout comparison video of the last admitted candidate staged in the workdir. */
  candidateRolloutVideo?: string;
  /** Withhold specialized fluid-dynamics/spectral/variance/correlation diagnostics from the prompt. */
  minimalMetrics?: boolean;
  /** Include the parent simulation's write-up summary above its source code. */
  includeParentNotes?: boolean;
  /** Content-addressed identities for the automatic artifacts delivered in this exact prompt. */
  automaticObservationIds?: string[];
}

// ---------------------------------------------------------------------------
// Contract shapes by spatial rank
// ---------------------------------------------------------------------------

/** The number of spatial axes the automatic observation profile measured, or undefined without a
 *  profile. */
export function profileSpatialRank(profile: ObservationResponse | undefined): number | undefined {
  const rank = (profile?.measurements.dimensions as { spatialRank?: unknown } | undefined)?.spatialRank;
  return typeof rank === "number" && Number.isInteger(rank) && rank >= 0 ? rank : undefined;
}

/** The positional axes the contract writes between time and field: none for a time series, `LX`,
 *  `LX, LY` (also when the rank is unknown), `LX, LY, LZ`, and `L1 … Ln` above three axes. */
export function contractAxes(rank: number | undefined): string[] {
  const r = rank ?? 2;
  return r <= 3 ? ["LX", "LY", "LZ"].slice(0, r) : Array.from({ length: r }, (_, i) => `L${i + 1}`);
}

/** One sentence for a dataset whose rank differs from the two axes the skill tree's chapters write
 *  (`[T, LX, LY, F]`); empty for two axes or an unknown rank. */
export function contractRankNote(rank: number | undefined): string {
  if (rank === undefined || rank === 2) return "";
  const axes = contractAxes(rank);
  const count = rank === 0 ? "no spatial axes" : `${["one", "two", "three"][rank - 1] ?? rank} spatial ` +
    `ax${rank === 1 ? "is" : "es"} (${axes.join(", ")})`;
  return `This dataset has ${count}: every array has the shapes above, the \`fit\` records included. ` +
    "The chapters in `autosim/references/` write the two-axis shapes `[T, LX, LY, F]`.";
}

export interface BuiltAgentPrompt {
  text: string;
  /** Provider-cacheable prefix exactly as sent, ending before per-iteration context. */
  providerPrefix: string;
}

// ---------------------------------------------------------------------------
// Data-driven calibration
// ---------------------------------------------------------------------------
//
// The framework stages the train split and calls the `fit(train)` hook. Calibrating coefficients
// INSIDE `rollout` from the observed window is also legal: the child holds that window by contract.

/** The always-rendered calibration block: the train-split `fit(train)` hook (its use, its record
 *  shape, and a complete runnable example in the run's own language) and the rule that calibrating
 *  from the observed window inside `rollout` is legal. */
export function calibrationBlock(params: {
  fitSignature: string;
  languageName: string;
  workedExample: string;
  /** The spatial axes of the dataset (`contractAxes`); two axes when absent. */
  spatialAxes?: readonly string[];
}): string[] {
  const { fitSignature, languageName, workedExample } = params;
  const axes = params.spatialAxes ?? contractAxes(undefined);
  const record = (lead: string) => `[${[lead, ...axes, "F"].join(",")}]`;
  const out: string[] = [];
  out.push(`You MAY also define an optional, data-driven calibration hook, \`${fitSignature}\`.

WHY IT IS WORTH YOUR TOKENS. \`fit\` receives the TRAIN split *with* ground-truth targets — fitting on
it is the point, and it is the ONLY place you are handed labelled data. A scheme with the right form
and wrong constants scores worse than persistence, and you cannot read those constants off the input
window alone, because the window has no targets. Two further returns: the string \`fit\` returns is
carried forward as dataset knowledge to the NEXT iteration (so a measurement you make survives even
if this candidate is rejected), and an admitted \`fit\` is harvested as a reusable calibration another
candidate can adapt. The val / test / ood splits stay hidden and are how you are scored, so a
simulation that merely memorises train will not generalise.

THE RULE, in one sentence: ${FIT_SCOPE_RULE}

${FIT_FLAG_SEMANTICS}

\`train\` is a list of {"data_in":${record("T")}, "data_out":${record("R")}, "scalars":[S], "dt":float}
records WITH targets. \`fit\` is called ONCE, before \`rollout\`; store what you learn in module-level
state and read it from \`rollout\`. PROBE the data here: measure spectra, dominant balances, which
operators explain dt-derivatives, conservation. RETURN a short string of findings (e.g.
"advection-dominated; C_xx slaved to grad(u); energy conserved").

A COMPLETE, RUNNABLE ONE in ${languageName} — copy the shape, not the physics:

${workedExample}

You do NOT need to look anything up first — that example is self-contained, and on a dataset nobody
has fitted yet there is no stored calibration to consult.`);
  return out;
}

// ---------------------------------------------------------------------------
// Context renderers — KB numbers into prompt lines
// ---------------------------------------------------------------------------

/** In-band trivial controls, rendered as REFERENCE POINTS above the parent block: what a
 *  constant field and a spatial-mean field score, so the agent can read its own error against them.
 *  A candidate that does not beat BOTH is not resolving the dynamics. Context, not an objective —
 *  there is no target here. Empty when controls are off. */
export function referenceControlLines(rc: AnalysisContext["referenceControls"]): string[] {
  if (!rc) return [];
  const cell = (c: { trainRmse?: number | null; valRmse: number | null; valVariancePenalty: number | null }) => {
    const parts: string[] = [];
    if (c.trainRmse !== undefined && c.trainRmse !== null) parts.push(`train RMSE=${c.trainRmse}`);
    if (c.valRmse !== null) parts.push(`val RMSE=${c.valRmse}`);
    if (parts.length === 0) return "n/a";
    return parts.join(", ") + (c.valVariancePenalty !== null ? ` (val variance penalty ${c.valVariancePenalty})` : "");
  };
  return [
    "## Trivial-baseline reference points (beat BOTH to be worth anything)",
    `persistence (repeat the last observed frame): ${cell(rc.persistence)}`,
    `homogenizer (that frame's per-channel spatial mean, constant): ${cell(rc.homogenizer)}`,
    "These are parameter-free controls scored the SAME way your candidate is. If your val RMSE is not " +
      "clearly below both, you are not resolving spatial structure — a lower number than the " +
      "homogenizer's is the floor for a real solution, not a success. They are reference points, not a " +
      "target to tune toward.",
    "",
  ];
}

/** Per-metric BESTS-SO-FAR, rendered as reference points: per metric, which node holds the
 *  reference value — signal, not a target. */
export function metricBestsLines(bests: AnalysisContext["metricBests"]): string[] {
  if (!bests || bests.length === 0) return [];
  const out = ["## Best-so-far per metric (reference points — NOT a target to optimize)"];
  for (const b of bests) out.push(`- ${b.label}: ${b.value} on ${b.simulationId}`);
  out.push(
    "These are separate leaders on different axes — no single node is 'the best'. Read them to " +
      "judge whether your recent direction is improving or regressing; do not optimize any one.",
  );
  out.push("");
  return out;
}

/** PER-CHANNEL reading of a node, for the parent block: the val RMSE the pooled scalar averages,
 *  broken out by scored field NAME, plus the per-channel amplitude facet when it is available.
 *
 *  The pooled val RMSE is blind to WHICH channel is failing: a candidate can beat a spatially-uniform
 *  predictor on one channel while running far worse than one on another and still read as
 *  unremarkable-but-fine in every pooled number, so an agent inspecting only the scalar cannot know
 *  where to aim. The keys are the dataset's own field names, so a value is never attached to a channel
 *  it was not measured on.
 *
 *  Val-split only, so the test/ood allow-list holds. Reported, never a target: selection
 *  still ranks on the pooled val RMSE. */
export function perChannelLines(m: Record<string, number | undefined>): string[] {
  const pick = (family: string): [string, number][] =>
    Object.entries(m)
      .filter(([k, v]) => k.startsWith(`${family}::`) && typeof v === "number")
      .map(([k, v]) => [k.slice(family.length + 2), v as number]);
  const out: string[] = [];
  const rmse = pick("valRmsePerChannel");
  if (rmse.length) {
    out.push(`per-channel val RMSE — ${rmse.map(([f, v]) => `${f}=${v}`).join(", ")}` +
      " (the pooled val RMSE above averages these; a large spread means one channel is carrying the error)");
  }
  const energy = pick("valEnergyFractionPerChannel");
  if (energy.length) {
    out.push(`per-channel energy fraction — ${energy.map(([f, v]) => `${f}=${v}`).join(", ")}` +
      " (1 = matches that channel's fluctuation energy, <1 = under-energized, >1 = over-energized)");
  }
  return out;
}

/** DEPTH + COLLAPSE reading of a node, for the parent block. Val-split only, so the
 *  test/ood allow-list holds.
 *
 *  A falling RMSE is not evidence of a better rollout: terminal RMSE can FALL while the terminal
 *  variance penalty rises toward 1 — the prediction is not tracking better, it is dying, and a dead
 *  prediction has low error against a fluctuating field. Amplitude and correlation are also
 *  independent (a phase-scrambling propagator holds the right variance and is statistically
 *  decorrelated from the truth), so the two collapse facets are shown TOGETHER and beside the terminal
 *  penalties.
 *
 *  Reported as reference points. No number here is a target and none is a selection objective. */
export function depthLines(m: Record<string, number | undefined>): string[] {
  const out: string[] = [];
  const term: string[] = [];
  if (m.terminalRmse !== undefined) term.push(`RMSE@T=${m.terminalRmse}`);
  if (m.terminalVariancePenalty !== undefined) {
    term.push(`variance penalty=${m.terminalVariancePenalty} (→1 = the last window has collapsed)`);
  }
  if (m.terminalDynamicsPenalty !== undefined) term.push(`dynamics penalty=${m.terminalDynamicsPenalty}`);
  if (m.terminalDivergedFrac !== undefined) term.push(`diverged fraction=${m.terminalDivergedFrac}`);
  if (term.length) out.push(`terminal-window depth — ${term.join(", ")}`);
  const collapse: string[] = [];
  if (m.terminalStateCorrelation !== undefined) {
    collapse.push(`terminal state correlation=${m.terminalStateCorrelation}` +
      (m.terminalStateCorrelationMin !== undefined ? ` (worst channel ${m.terminalStateCorrelationMin})` : "") +
      " — 1 = still tracking the truth, 0 = decorrelated");
  }
  if (m.valStructuralAmplification !== undefined) {
    const raw = m.valStructuralRatioPred !== undefined && m.valStructuralRatioTruth !== undefined
      ? ` (your last/first spatial std ${m.valStructuralRatioPred} vs the truth's ${m.valStructuralRatioTruth})`
      : "";
    collapse.push(`structural amplification=${m.valStructuralAmplification}${raw}` +
      " — 1 = reproduces the truth's growth of structure");
  }
  if (collapse.length) out.push(`collapse check — ${collapse.join("; ")}`);
  // Dataset-declared constraint identities (B5/B6): the worst pred/floor ratio across the identities
  // is the scalar the KB persists (the per-identity residuals + their floors ride the trace). 1 = on
  // the manifold the truth's own channels satisfy; >> 1 = the emitted state violates an identity the
  // truth keeps — a physics error no pointwise metric sees. Reference only, never a target.
  if (m.valConstraintResidualMaxRatio !== undefined) {
    out.push(`constraint-identity check — worst residual/floor ratio=${m.valConstraintResidualMaxRatio}` +
      " (1 = on the manifold; >>1 = the state breaks an identity the truth keeps)");
  }
  return out;
}
