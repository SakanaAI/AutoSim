// Agent/human observation surface. This reads dataset metadata from the KB and
// delegates all array access and measurement to the trusted Python data plane.

import { OBSERVE_PROXY_ENV, proxyObserve } from "../../observation/proxy.js";
import { readFileSync } from "node:fs";

import { KB } from "../../kb/store.js";
import type { ObservationClient } from "../../observation/client.js";
import { SubprocessObservationClient } from "../../observation/subprocess.js";
import {
  computeObservationProfile as computeProfile,
  computeOperatorSymbol as computeOperator,
  computePredictObservation,
} from "../../observation/profile.js";
import {
  NonlinearitySpec, OperatorReduction, ReactionBasisSpec,
  type ObservationResponse,
} from "../../protocol/observationProtocol.js";

interface ObserveProfileOptions {
  dataset: string;
  maxSamples?: number;
  maxFrames?: number;
  scalarNames?: string;
  /** Internal run-path destination; the public CLI does not expose a path flag. */
  visualOutPath?: string;
}

/** Reusable control-plane seam for both the CLI and automatic run injection.
 * Array access remains entirely in the Python ObservationClient. */
export async function computeObservationProfile(
  kbPath: string,
  options: ObserveProfileOptions,
  client: ObservationClient = new SubprocessObservationClient(),
): Promise<ObservationResponse> {
  const kb = new KB(kbPath);
  let dataset;
  try {
    dataset = kb.getDataset(options.dataset);
  } finally {
    kb.close();
  }
  if (!dataset) throw new Error(`dataset '${options.dataset}' not found`);
  if (!dataset.accessCode.trim()) throw new Error(`dataset '${options.dataset}' has no access code`);
  return computeProfile(client, dataset, {
    scalarNames: options.scalarNames?.split(",").map((name) => name.trim()).filter(Boolean),
    maxSamples: options.maxSamples ?? 4,
    maxFrames: options.maxFrames ?? 32,
    visualOutPath: options.visualOutPath,
  });
}

export async function observeProfile(
  kbPath: string,
  options: ObserveProfileOptions,
  client: ObservationClient = new SubprocessObservationClient(),
): Promise<ObservationResponse> {
  // Inside a sandboxed agent call the control plane answers through the observation proxy.
  const proxy = process.env[OBSERVE_PROXY_ENV];
  if (proxy) {
    const out = await proxyObserve(proxy, "profile", options.dataset, { maxSamples: options.maxSamples, maxFrames: options.maxFrames });
    process.stdout.write(JSON.stringify(out) + "\n");
    return out as ObservationResponse;
  }
  const response = await computeObservationProfile(kbPath, options, client);
  process.stdout.write(JSON.stringify(response) + "\n");
  return response;
}

interface ObserveOperatorOptions {
  dataset: string;
  maxSamples?: number;
  maxFrames?: number;
  reduction?: string;
  /** Inline JSON, or `@path` / a bare path to a JSON file the agent wrote beside its candidate. */
  nonlinearity?: string;
  /** Comma-separated polynomial degrees to fit the reaction at (e.g. `2,3,4`). */
  reactionBasis?: string;
  /** Set false to skip the isotropic null control. On by default: an angular reading without the
   *  estimator's own floor beside it is not a measurement. */
  nullControl?: boolean;
}

/** `--reaction-basis 2,3,4` -> the sweep. Parsed here so a malformed list is refused before a
 *  subprocess is spawned and before any array is touched. */
function parseReactionBasis(
  degrees: string | undefined, nullControl: boolean | undefined,
): ReactionBasisSpec | undefined {
  if (degrees === undefined) return undefined;
  const parsed = degrees.split(",").map((v) => v.trim()).filter(Boolean).map(Number);
  if (parsed.length === 0 || parsed.some((v) => !Number.isInteger(v))) {
    throw new Error("observe operator: --reaction-basis takes a comma-separated list of integers");
  }
  const result = ReactionBasisSpec.safeParse({
    degrees: parsed, ...(nullControl === undefined ? {} : { nullControl }),
  });
  if (!result.success) {
    throw new Error(`observe operator: --reaction-basis is malformed: ${result.error.message}`);
  }
  return result.data;
}

/** Read the declared nonlinearity from inline JSON or from a file.
 *
 *  A file is the ergonomic channel — an agent already writes `proposal.json` and its candidate, so
 *  writing `nonlinearity.json` beside them costs nothing and avoids shell-quoting a nested object.
 *  Parse failures are raised HERE, in the control plane, so the caller is told what is wrong with
 *  its declaration before a subprocess is spawned and before any array is touched. */
export function parseNonlinearity(raw: string | undefined): NonlinearitySpec | undefined {
  if (raw === undefined) return undefined;
  const text = raw.trim();
  if (!text) return undefined;
  const source = text.startsWith("{") ? text : readFileSync(text.replace(/^@/, ""), "utf8");
  let parsed: unknown;
  try {
    parsed = JSON.parse(source);
  } catch (error) {
    throw new Error(`observe operator: --nonlinearity is not valid JSON (${String(error)})`);
  }
  const result = NonlinearitySpec.safeParse(parsed);
  if (!result.success) {
    throw new Error(`observe operator: --nonlinearity is malformed: ${result.error.message}`);
  }
  return result.data;
}

export async function observeOperator(
  kbPath: string,
  options: ObserveOperatorOptions,
  client: ObservationClient = new SubprocessObservationClient(),
): Promise<ObservationResponse> {
  const proxy = process.env[OBSERVE_PROXY_ENV];
  if (proxy) {
    const out = await proxyObserve(proxy, "operator", options.dataset, {
      maxSamples: options.maxSamples, maxFrames: options.maxFrames, reduction: options.reduction ?? "radial",
      nonlinearity: parseNonlinearity(options.nonlinearity),
      reactionBasis: parseReactionBasis(options.reactionBasis, options.nullControl),
    });
    process.stdout.write(JSON.stringify(out) + "\n");
    return out as ObservationResponse;
  }
  const reduction = OperatorReduction.safeParse(options.reduction ?? "radial");
  if (!reduction.success) {
    throw new Error("observe operator: --reduction must be radial, map2d or both");
  }
  const kb = new KB(kbPath);
  let dataset;
  try {
    dataset = kb.getDataset(options.dataset);
  } finally {
    kb.close();
  }
  if (!dataset) throw new Error(`dataset '${options.dataset}' not found`);
  if (!dataset.accessCode.trim()) throw new Error(`dataset '${options.dataset}' has no access code`);
  const response = await computeOperator(client, dataset, {
    maxSamples: options.maxSamples,
    maxFrames: options.maxFrames,
    reduction: reduction.data,
    nonlinearity: parseNonlinearity(options.nonlinearity),
    reactionBasis: parseReactionBasis(options.reactionBasis, options.nullControl),
  });
  process.stdout.write(JSON.stringify(response) + "\n");
  return response;
}

export interface ObservePredictOptions {
  dataset: string;
  input?: string;
  component?: number;
  bins?: number;
  /** `residual`: the stored program whose training residuals are binned. */
  simulation?: string;
}

/** `autosim observe binned|residual` on a `predict` problem: training targets, or a stored program's
 *  training residuals (fitted and run in the sandboxed evaluator child), binned by one input component. */
export async function observePredict(
  kbPath: string,
  tool: "binned" | "residual",
  options: ObservePredictOptions,
  client: ObservationClient = new SubprocessObservationClient(),
): Promise<ObservationResponse> {
  const proxy = process.env[OBSERVE_PROXY_ENV];
  if (proxy) {
    const out = await proxyObserve(proxy, tool, options.dataset, {
      input: options.input, component: options.component, bins: options.bins, simulation: options.simulation,
    });
    process.stdout.write(JSON.stringify(out) + "\n");
    return out as ObservationResponse;
  }
  const kb = new KB(kbPath);
  let dataset;
  let program: { simulationId: string; runCode: string; language: string } | undefined;
  try {
    dataset = kb.getDataset(options.dataset);
    if (tool === "residual") {
      if (!options.simulation) throw new Error("observe residual: pass --simulation <id>");
      const sim = kb.getSimulation(options.simulation);
      if (!sim || sim.datasetId !== options.dataset) {
        throw new Error(`observe residual: simulation '${options.simulation}' is not a program of '${options.dataset}'`);
      }
      program = { simulationId: sim.id, runCode: sim.runCode, language: sim.language ?? "python" };
    }
  } finally {
    kb.close();
  }
  if (!dataset) throw new Error(`dataset '${options.dataset}' not found`);
  const response = await computePredictObservation(client, dataset, tool, {
    input: options.input, component: options.component, bins: options.bins, program,
  });
  process.stdout.write(JSON.stringify(response) + "\n");
  return response;
}
