// The simulation languages the data plane can run.
//
// A leaf module: `RunSpec` (protocol) and the prompt's language registry (analysis) both need this
// list, and neither may import the other. `RunSpec.modelLang` is refused at parse time unless it is
// in this list, so a language without an evaluator path fails as a configuration error.

/** The ids a run may request: the data plane has a verified path for each of these. */
export const SUPPORTED_SIMULATION_LANGS = ["python", "julia"] as const;

export type SupportedSimulationLang = (typeof SUPPORTED_SIMULATION_LANGS)[number];

/** The language a run writes when its spec names none: `RunSpec.modelLang`'s default. The loop and
 *  the prompt registry fall back to this same value when a caller omits the language, so an absent
 *  language means one thing everywhere. A Julia run passes `--simulation-lang julia`; its evaluation
 *  requires bubblewrap. */
export const DEFAULT_SIMULATION_LANG: SupportedSimulationLang = "python";

export function isSupportedSimulationLang(lang: string): lang is SupportedSimulationLang {
  return (SUPPORTED_SIMULATION_LANGS as readonly string[]).includes(lang);
}
