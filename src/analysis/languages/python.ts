// The PYTHON prompt profile, the default language.
//
// It mixes in the shared blocks from `../promptCommon.ts` and adds the surfaces that are Python's
// own: the `def` signatures, the `simulation.py` filename and the probed-import inventory.

import { fitWorkedExample } from "../fitExample.js";
import { SOLUTION_FILE } from "../promptCommon.js";
import type { LanguageProfile, LanguageRenderParams } from "./profile.js";

/** The probed inventory of THIS data-plane env (advertise what is actually importable).
 *
 *  Rendered beside the solver steer rather than only behind the skill tree's `environment.md`
 *  pointer: the steer names families ("spectral or grid PDEs → dedalus") and the probe is the only
 *  thing that knows whether that name imports in this environment. */
function pythonInventory({ opts }: LanguageRenderParams): string[] {
  if (!opts.availableLibs || opts.availableLibs.length === 0) return [];
  return [
    "",
    `Verified importable in THIS env: ${opts.availableLibs.join(", ")}. Prefer these; ` +
      "treat any library NOT in this list as absent (it will fail to import).",
  ];
}

export const pythonProfile: LanguageProfile = {
  id: "python",
  displayName: "Python",
  fenceTag: "python",
  solutionFile: SOLUTION_FILE,
  fitSignature: "def fit(train)",
  contractIntro: "a Python function",
  capabilityImportPath: "`sys.path`",
  capabilityImportPhrase: "`import` its modules by file name",
  rolloutSignature: (rolloutArgs) => `def rollout(${rolloutArgs}):`,
  fitWorkedExample: () => fitWorkedExample(false),
  headerLines: () => [],
  inventoryLines: pythonInventory,
};
