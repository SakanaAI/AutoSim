import type { Dataset } from "../protocol/records.js";
import type { ObservationClient } from "./client.js";
import type {
  NonlinearitySpec, ObservationResponse, OperatorReduction, ReactionBasisSpec,
} from "../protocol/observationProtocol.js";

interface ProfileOptions {
  maxSamples?: number;
  maxFrames?: number;
  scalarNames?: string[];
  /** Framework-owned path for the train-only visual card placed in an agent workdir. */
  visualOutPath?: string;
}

/** Reusable control-plane entry point for CLI and automatic run-path callers. */
export function computeObservationProfile(
  client: ObservationClient,
  dataset: Pick<Dataset, "id" | "accessCode" | "fieldNames">,
  options: ProfileOptions = {},
): Promise<ObservationResponse> {
  return client.observe({
    datasetId: dataset.id,
    accessCode: dataset.accessCode,
    fieldNames: dataset.fieldNames,
    // Empty means "resolve names from the trusted Python dataset_registry".
    scalarNames: options.scalarNames ?? [],
    toolName: "profile",
    maxSamples: options.maxSamples ?? 4,
    maxFrames: options.maxFrames ?? 32,
    visualOutPath: options.visualOutPath,
  });
}

interface OperatorOptions {
  maxSamples?: number;
  maxFrames?: number;
  /** Defaults to `radial`. The tool states in its own caveats what a radial reduction costs. */
  reduction?: OperatorReduction;
  /** The candidate's declared nonlinearity. Absent = measure the EFFECTIVE symbol, with the
   *  accompanying caveat that it carries no operator-order information on a saturated state. */
  nonlinearity?: NonlinearitySpec;
  /** Fit the reaction from a polynomial basis instead of declaring it, at several richnesses. */
  reactionBasis?: ReactionBasisSpec;
}

/** The per-mode operator read. Same trusted seam as the profile: the arrays never leave Python. */
export function computeOperatorSymbol(
  client: ObservationClient,
  dataset: Pick<Dataset, "id" | "accessCode" | "fieldNames">,
  options: OperatorOptions = {},
): Promise<ObservationResponse> {
  return client.observe({
    datasetId: dataset.id,
    accessCode: dataset.accessCode,
    fieldNames: dataset.fieldNames,
    scalarNames: [],
    toolName: "operator",
    maxSamples: options.maxSamples ?? 2,
    maxFrames: options.maxFrames ?? 32,
    reduction: options.reduction ?? "radial",
    ...(options.nonlinearity ? { nonlinearity: options.nonlinearity } : {}),
    ...(options.reactionBasis ? { reactionBasis: options.reactionBasis } : {}),
  });
}

