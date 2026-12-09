// The per-language seam of the MODIFICATION prompt (`../prompt.ts`).
//
// One profile per simulation language. A profile owns every surface that differs by language —
// the fence tag, the emission signature, the solution filename, the language notes rendered at the
// top of the prompt and the solver inventory — and MIXES IN the shared blocks from
// `../promptCommon.ts`. The assembler orders the sections and knows nothing about any language.
//
// Adding a language means adding a module here, listing it in `LANGUAGE_PROFILES` and adding its id
// to `SUPPORTED_SIMULATION_LANGS` once the data plane can evaluate it.

import type { AnalysisContext } from "../method.js";
import type { PromptOptions } from "../promptCommon.js";
import { DEFAULT_SIMULATION_LANG, type SupportedSimulationLang } from "../../protocol/simulationLang.js";
import { pythonProfile } from "./python.js";
import { juliaProfile } from "./julia.js";

/** Everything a language block may need to render, computed once by the assembler. */
export interface LanguageRenderParams {
  ctx: AnalysisContext;
  opts: PromptOptions;
  /** The rollout argument list for this run (static-fields runs take a fifth argument). */
  rolloutArgs: string;
}

export interface LanguageProfile {
  readonly id: SupportedSimulationLang;
  /** How the language is named in prose ("Python", "Julia"). */
  readonly displayName: string;
  /** The tag on EVERY fenced block, output instruction and context block alike. A context block
   *  fenced in another language is an inducement the extractor then has to tolerate. */
  readonly fenceTag: string;
  /** The file a candidate writes for this language. */
  readonly solutionFile: string;
  /** The `fit` hook signature as this language spells it. */
  readonly fitSignature: string;
  /** How the skill-mode contract names what to write ("a Python function"). */
  readonly contractIntro: string;
  /** Where the evaluator puts a `uses`-imported capability's source root. */
  readonly capabilityImportPath: string;
  /** How a candidate imports from that root. */
  readonly capabilityImportPhrase: string;
  /** The `rollout` signature line for the skill-mode contract (no trailing colon in Julia). */
  rolloutSignature(rolloutArgs: string): string;
  /** A complete runnable `fit` example in this language. */
  fitWorkedExample(): string;
  /** Language notes rendered at the TOP of the prompt, inside the provider-cache prefix. */
  headerLines(p: LanguageRenderParams): string[];
  /** The probed PYTHON package inventory line, where this language renders it. */
  inventoryLines(p: LanguageRenderParams): string[];
}

const LANGUAGE_PROFILES: Record<SupportedSimulationLang, LanguageProfile> = {
  python: pythonProfile,
  julia: juliaProfile,
};

/** The profile for a run's `modelLang`.
 *
 *  An absent id resolves to the run default (`DEFAULT_SIMULATION_LANG`, the value `RunSpec.modelLang`
 *  falls back to). An unrecognised id resolves to Python; `RunSpec` refuses such an id at parse time,
 *  so only a caller that builds an `AnalysisContext` by hand reaches this fallback. */
export function languageProfile(language: string | undefined): LanguageProfile {
  const id = (language ?? DEFAULT_SIMULATION_LANG) as SupportedSimulationLang;
  return LANGUAGE_PROFILES[id] ?? pythonProfile;
}
