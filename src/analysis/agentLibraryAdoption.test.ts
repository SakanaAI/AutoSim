// The library-adoption hatch, the PREFLIGHT half: the workbench byte cap is what actually enforces
// "this iteration must make one bounded change", so the hatch is only real if the cap yields to a
// declared adoption — and only to that.
//
// Run against a REAL AgentAnalysis with fake agents on PATH (the framework's own agent contract). BOTH languages are exercised: the diagnosis this answers is a
// julia measurement, so the julia fixture is primary and a python-only one would not exercise the
// `.jl` solution path — but the hatch is language-agnostic by construction (`# ADOPT:` is a `#`
// comment either way, and `loadsPackage` reads `import`/`from` as well as `using`), and "by
// construction" is a claim until a real `.py` candidate proves it. Hence both.
//
// The claims that matter are the NEGATIVE ones — the exemption must not become a general cap bypass
// — so each is asserted by making the same oversized program fail.

import { describe, it, expect, beforeAll, afterAll } from "vitest";
import { mkdtempSync, writeFileSync, chmodSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createHash } from "node:crypto";

import { AgentAnalysis, WORKBENCH_SOURCE_BYTES } from "./agent.js";
import type { AnalysisContext } from "./method.js";

let binDir: string;

function installAgent(name: string, body: string): void {
  const p = join(binDir, name);
  writeFileSync(p, `#!/bin/sh\n${body}\n`);
  chmodSync(p, 0o755);
}

const FIXTURE_PNG = Buffer.from(
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=",
  "base64",
);

const observationProfile = async (datasetId: string, visualOutPath?: string) => {
  writeFileSync(visualOutPath!, FIXTURE_PNG);
  return {
    protocol: "autosim.observation/v1" as const,
    status: "complete" as const,
    datasetId,
    toolName: "profile",
    toolVersion: "observation-profile/2",
    scope: "train" as const,
    parameters: {},
    measurements: {
      marker: "adoption-fixture",
      visual: {
        artifact: "dataset_observation.png" as const,
        mediaType: "image/png" as const,
        toolVersion: "observation-visual/1",
        sha256: createHash("sha256").update(FIXTURE_PNG).digest("hex"),
        bytes: FIXTURE_PNG.length,
        width: 1, height: 1,
        fields: ["velocity_x"], fieldIndices: [1], frameIndices: [0, 1],
        sampleIndex: 0, inputFrameCount: 1, outputFrameCount: 1,
        selection: "fixture",
        normalization: [{
          field: "velocity_x", kind: "per-field robust p02-p98" as const,
          min: -1, max: 1, differenceMin: -1, differenceMax: 1,
        }],
        differencePanel: "fixture",
      },
    },
    summary: "adoption-fixture",
    applicability: { status: "valid" as const, reason: "fixture" },
    artifactRefs: ["dataset_observation.png"],
    provenance: { split: "train" as const },
  };
};

const PROPOSAL =
  "obs=$(grep -o 'rotation-o-[0-9a-f]*' prompt.txt | head -1)\n" +
  "test -n \"$obs\" || exit 11\n" +
  'printf \'{"parentSimulationIds":["rotation-s001"],"observationIds":["%s"],' +
  '"hypothesis":"The hand-rolled core should become a library solver.",' +
  '"change":"Replace the explicit stepper with a library solver.",' +
  "\"expectedChanges\":{\"valRmse\":\"decrease\"}}' \"$obs\" > proposal.json\n";

/** Padding lines of 45 to 67 bytes: over `WORKBENCH_SOURCE_BYTES` in both languages, under the
 *  256 KiB adoption ceiling. */
const OVER_CAP_LINES = Math.ceil(WORKBENCH_SOURCE_BYTES / 40);

/** A julia candidate that wraps a real solver, optionally declaring the adoption, padded to `pad`
 *  comment lines (`OVER_CAP_LINES` clears the byte cap and stays under the adoption ceiling; 4 stays
 *  far under the cap). */
const juliaAgent = (declare: boolean, pad: number): string =>
  "cat > prompt.txt\n" +
  "{ echo '# PARENT: rotation-s001'\n" +
  (declare ? "  echo '# ADOPT: OrdinaryDiffEq'\n" : "") +
  "  echo 'using OrdinaryDiffEq'\n" +
  "  echo 'function rollout(w, scalars, dt, n_steps)'\n" +
  "  echo '    return solve(ODEProblem((du,u,p,t) -> (du .= 0), w[end], (0.0, dt*n_steps)), Tsit5())'\n" +
  "  echo 'end'\n" +
  `  i=0; while [ $i -lt ${pad} ]; do echo '# padding to exercise the workbench byte cap'; i=$((i+1)); done\n` +
  "} > simulation.jl\n" +
  PROPOSAL;

/** The PYTHON twin of `juliaAgent`. The hatch is language-agnostic by construction — the `# ADOPT:`
 *  header is a `#` comment in both languages and `loadsPackage` understands `import`/`from` as well
 *  as `using` — but "by construction" is a claim, not a test. This fixture is what makes it one: a
 *  real `simulation.py` through the real AgentAnalysis, over the same byte cap. */
const pythonAgent = (declare: boolean, pad: number): string =>
  "cat > prompt.txt\n" +
  "{ echo '# PARENT: rotation-s001'\n" +
  (declare ? "  echo '# ADOPT: scipy'\n" : "") +
  "  echo 'import numpy as np'\n" +
  "  echo 'from scipy.integrate import solve_ivp'\n" +
  "  echo 'def rollout(w, scalars, dt, n_steps):'\n" +
  "  echo '    u0 = np.asarray(w)[-1]'\n" +
  "  echo '    sol = solve_ivp(lambda t, y: np.zeros_like(y), (0.0, dt * n_steps), u0.reshape(-1),'\n" +
  "  echo '                    t_eval=np.arange(1, n_steps + 1) * dt)'\n" +
  "  echo '    return sol.y.T.reshape((n_steps,) + u0.shape)'\n" +
  `  i=0; while [ $i -lt ${pad} ]; do echo '# padding line to push this candidate over the workbench byte cap'; i=$((i+1)); done\n` +
  "} > simulation.py\n" +
  PROPOSAL;

const ctx = (over: Partial<AnalysisContext> = {}): AnalysisContext => ({
  datasetId: "rotation",
  description: "synthetic rotation",
  agent: "x",
  language: "julia",
  stepMode: "build",
  bestSimulation: null,
  relatedSimulations: [],
  deadEnds: [],
  iteration: 3,
  ...over,
});

const run = (agent: string, spent: string[] = []) =>
  new AgentAnalysis({
    env: { PATH: `${binDir}:${process.env.PATH ?? ""}` },
    sandbox: false,
    observationTools: true,
    loadObservationProfile: observationProfile,
  }).run(ctx({ agent, adoptionSpentParents: new Set(spent) }));

/** Same, on the python path: `language: "python"`, so the workbench looks for `simulation.py` and
 *  the candidate is labelled python. */
const runPy = (agent: string, spent: string[] = []) =>
  new AgentAnalysis({
    env: { PATH: `${binDir}:${process.env.PATH ?? ""}` },
    sandbox: false,
    observationTools: true,
    loadObservationProfile: observationProfile,
  }).run(ctx({ agent, language: "python", adoptionSpentParents: new Set(spent) }));

describe.skipIf(process.platform === "win32")("library-adoption preflight (julia + python workbench)", () => {
  beforeAll(() => {
    binDir = mkdtempSync(join(tmpdir(), "autosim-adoptbin-"));
    installAgent("adopt-big", juliaAgent(true, OVER_CAP_LINES));     // declares, over the cap
    installAgent("noadopt-big", juliaAgent(false, OVER_CAP_LINES));  // no declaration, over the cap
    installAgent("adopt-small", juliaAgent(true, 4));      // declares, under the cap
    installAgent("py-adopt-big", pythonAgent(true, OVER_CAP_LINES));    // python: declares, over the cap
    installAgent("py-noadopt-big", pythonAgent(false, OVER_CAP_LINES)); // python: no declaration, over the cap
  });
  afterAll(() => rmSync(binDir, { recursive: true, force: true }));

  it("an oversized DECLARED adoption survives the byte cap and is recorded as one", async () => {
    const r = await run("adopt-big");
    expect(r.candidate.runCode).toContain("# ADOPT: OrdinaryDiffEq");
    expect(r.candidate.runCode).toContain("using OrdinaryDiffEq");
    expect(Buffer.byteLength(r.candidate.runCode)).toBeGreaterThan(WORKBENCH_SOURCE_BYTES);
    expect(r.candidate.proposal).toBeDefined();
    expect(r.candidate.libraryAdoption).toEqual({ package: "OrdinaryDiffEq", capExempt: true });
    expect(r.candidate.preflightRepairs ?? []).toEqual([]);   // it was never rejected
  }, 30_000);

  it("a lineage that already spent its increment gets no exemption, and is told why", async () => {
    const r = await run("adopt-big", ["rotation-s001"]);
    expect(r.candidate.runCode).toBe("");
    expect(r.candidate.notes).toContain("already spent its library-adoption increment");
  }, 30_000);

  it("an oversized candidate that declares NOTHING fails on the cap, without an adoption clause", async () => {
    const r = await run("noadopt-big");
    expect(r.candidate.runCode).toBe("");
    expect(r.candidate.notes).toContain(`workbench preflight cap is ${WORKBENCH_SOURCE_BYTES}`);
    expect(r.candidate.notes).not.toContain("library-adoption");
  }, 30_000);

  // ── PYTHON PARITY ──────────────────────────────────────────────────────────────────────────────
  // The same three claims, on a `.py` candidate declaring `# ADOPT: scipy` and importing it through
  // `from scipy.integrate import solve_ivp` — the import form a real python candidate uses, which is
  // NOT the form the julia fixture exercises.
  it("python: an oversized DECLARED adoption survives the byte cap and is recorded as one", async () => {
    const r = await runPy("py-adopt-big");
    expect(r.candidate.runCode).toContain("# ADOPT: scipy");
    expect(r.candidate.runCode).toContain("from scipy.integrate import solve_ivp");
    expect(Buffer.byteLength(r.candidate.runCode)).toBeGreaterThan(WORKBENCH_SOURCE_BYTES);
    expect(r.candidate.libraryAdoption).toEqual({ package: "scipy", capExempt: true });
    expect(r.candidate.preflightRepairs ?? []).toEqual([]);
  }, 30_000);

  it("python: a lineage that already spent its increment gets no exemption", async () => {
    const r = await runPy("py-adopt-big", ["rotation-s001"]);
    expect(r.candidate.runCode).toBe("");
    expect(r.candidate.notes).toContain("already spent its library-adoption increment");
  }, 30_000);

  it("python: an oversized candidate declaring NOTHING fails on the cap", async () => {
    const r = await runPy("py-noadopt-big");
    expect(r.candidate.runCode).toBe("");
    expect(r.candidate.notes).toContain(`workbench preflight cap is ${WORKBENCH_SOURCE_BYTES}`);
  }, 30_000);

  it("a declaration UNDER the cap is recorded but needed no exemption", async () => {
    const r = await run("adopt-small");
    expect(r.candidate.runCode).toContain("# ADOPT: OrdinaryDiffEq");
    expect(r.candidate.libraryAdoption).toEqual({ package: "OrdinaryDiffEq", capExempt: false });
  }, 30_000);
});
