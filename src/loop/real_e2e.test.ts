// Real end-to-end: the full loop with the REAL data-plane subprocess (no stub
// eval) on the synthetic rotation dataset. A fixed analysis method emits the
// rotation solver; the real rollout scores it at ~0 and it is admitted.
// Skipped when Python/numpy is unavailable.

import { describe, it, expect } from "vitest";
import { spawnSync } from "node:child_process";
import { readFileSync, existsSync } from "node:fs";
import { resolve } from "node:path";
import { KB } from "../kb/store.js";
import { SubprocessEvalClient } from "../eval/subprocess.js";
import type { AnalysisMethod } from "../analysis/method.js";
import { runDiscovery } from "./discovery.js";
import { RunSpec } from "../protocol/runspec.js";

const REPO = process.cwd();
const PY = process.env.AUTOSIM_EVAL_PYTHON ?? (existsSync(resolve(REPO, ".venv/bin/python")) ? resolve(REPO, ".venv/bin/python") : "python3");
const SEED = resolve(REPO, "py/autosim_eval/seed");

const available = (() => {
  try {
    return spawnSync(PY, ["-c", "import numpy"], { cwd: resolve(REPO, "py") }).status === 0;
  } catch {
    return false;
  }
})();

const ROTATION = `import numpy as np
def rollout(data, scalars, dt, n_steps):
    re = data[-1, :, :, 0]; im = data[-1, :, :, 1]
    th = scalars[0] * dt; c = np.cos(th); s = np.sin(th)
    out = []
    for _ in range(int(n_steps)):
        nxt = np.stack([c*re + s*im, -s*re + c*im], axis=-1)
        out.append(nxt); re = nxt[..., 0]; im = nxt[..., 1]
    return np.stack(out, axis=0)
`;

/** Emits the rotation solver on every call, with no agent. */
const FIXED: AnalysisMethod = {
  name: "fixed",
  run: async () => ({
    candidate: { tags: ["numerical"], runCode: ROTATION, language: "python", notes: "rotation solver" },
    comparedSimulationIds: [], findings: "fixed rotation solver", parents: [],
  }),
};

describe.skipIf(!available)("real end-to-end (fixed rotation solver + real data plane)", () => {
  it("admits the rotation reference at ~0 rollout error", async () => {
    const kb = new KB(":memory:");
    kb.addDataset({ id: "rotation", accessCode: readFileSync(resolve(SEED, "synthetic_rotation_access.py"), "utf8"), description: "rotation" });
    kb.setMeta("comparisonCode", readFileSync(resolve(SEED, "rollout_rmse.py"), "utf8"));
    // The method emits the rotation solver as the dataset's first version.
    const spec = RunSpec.parse({ id: "real", datasets: [{ id: "rotation" }], agent: "reference", iterations: 1 });
    const result = await runDiscovery(
      { kb, evalClient: new SubprocessEvalClient({ python: PY }), method: FIXED },
      spec,
    );

    expect(result.admitted).toBe(1);
    const best = kb.bestSimulation("rotation")!;
    expect(best.metrics.valRmse).toBeLessThan(1e-6);
    kb.close();
  }, 30_000);
});
