/**
 * A CANDIDATE-RESIDUAL RENDER FAILURE MUST NOT KILL THE RUN.
 *
 * The observe=on residual card replays the evaluator's retained selection rollout. A candidate that
 * blew up to non-finite at step 0 is scored correctly (the 1e6 sentinel) but retains ZERO aligned
 * finite frames, and `py/autosim_render/candidate_panel.py` refuses to draw fewer than two — a legitimate
 * refusal on a legitimate merit outcome. If that refusal unwound through `run()` and out of the
 * discovery loop, one numerically dead candidate at iteration 1 would take a whole run with it
 * (exit 1, no result written). The sentinel score is already recorded without the panel, so
 * the only thing a failed render may cost is the optional PNG.
 *
 * The panel is still withheld rather than half-trusted: the workdir IS the agent's cwd, so a render
 * whose metadata cannot be verified must leave nothing behind for the agent to read. Degrading is
 * about the RUN surviving, not about relaxing what reaches the agent.
 */
import { describe, expect, it, vi, beforeEach, afterEach } from "vitest";
import { chmodSync, existsSync, mkdirSync, mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

/** A 1×1 PNG — enough for the framework's existence/hash/dimension checks. */
const PNG = Buffer.from(
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=",
  "base64",
);

const DATASET = "tensor_ds";
const SIM = `${DATASET}-s001`;
/** The refusal case: a candidate non-finite from step 0 retains no drawable frames. */
const DEAD_ARTIFACT =
  "rollout artifact rejected (ValueError: artifact has fewer than two aligned finite frames)";

/** How the mocked candidate renderer behaves for the case under test. */
type Mode = "refuses" | "throws" | "mismatched-metadata" | "ok";
let mode: Mode = "refuses";

vi.mock("../viz/errorPanel.js", () => ({
  renderCandidatePanel: async (req: Record<string, unknown>) => {
    const { createHash } = await import("node:crypto");
    const sha = createHash("sha256").update(PNG).digest("hex");
    const base = {
      ok: true, path: String(req.outPath), message: "", artifact: "candidate_residual.png",
      mediaType: "image/png", toolVersion: "candidate-residual-visual/2",
      sha256: sha, bytes: PNG.length, width: 1, height: 1, simulationId: SIM,
      source: "exact scored selection-rollout replay",
    };
    if (mode === "throws") throw new Error("autosim_render candidate spawn failed: ENOENT");
    if (mode === "refuses") {
      // The renderer refuses BEFORE writing anything, exactly as the dead-artifact path does.
      return { ...base, ok: false, message: DEAD_ARTIFACT };
    }
    writeFileSync(String(req.outPath), PNG);
    if (mode === "mismatched-metadata") return { ...base, sha256: "0".repeat(64) };
    return base;
  },
}));

const { AgentAnalysis, digest } = await import("./agent.js");

/** The observe=on train card the residual render is gated behind; verified hard, so it must be honest. */
function observationProfile(visualOutPath?: string) {
  if (visualOutPath) writeFileSync(visualOutPath, PNG);
  return {
    protocol: "autosim.observation/v1" as const,
    status: "complete" as const,
    datasetId: DATASET,
    toolName: "profile" as const,
    toolVersion: "test/1",
    scope: "train" as const,
    parameters: {},
    measurements: {
      visual: {
        artifact: "dataset_observation.png" as const,
        mediaType: "image/png" as const,
        toolVersion: "test/1",
        sha256: digest(PNG),
        bytes: PNG.length,
        width: 1,
        height: 1,
        fields: ["re"],
        fieldIndices: [0],
        frameIndices: [0],
        sampleIndex: 0,
        inputFrameCount: 4,
        outputFrameCount: 4,
        selection: "test",
        normalization: [{
          field: "re", kind: "per-field robust p02-p98" as const,
          min: -1, max: 1, differenceMin: -1, differenceMax: 1,
        }],
        differencePanel: "last - first",
      },
    },
    summary: "test profile",
    applicability: { status: "valid" as const, reason: "" },
    artifactRefs: ["dataset_observation.png"],
    provenance: {},
  };
}

/** A fake agent that records the filenames it can actually see in its cwd, then emits a candidate.
 *  observe=on is workbench mode, so a complete iteration also needs a `proposal.json` citing an
 *  observation this attempt was actually handed — it reads that id back out of its own prompt. */
function fakeAgent(listingPath: string): { binDir: string; name: string } {
  const binDir = mkdtempSync(join(tmpdir(), "autosim-degrade-bin-"));
  const name = "render-degrade-probe";
  const path = join(binDir, name);
  writeFileSync(path, [
    "#!/bin/sh",
    "cat > /dev/null",
    `ls > '${listingPath}'`,
    "obs=$(grep -o '[A-Za-z0-9_]*-o-[0-9a-f]\\{16\\}' PROMPT.md | head -1)",
    "printf 'def rollout(w, s, dt, n):\\n    return w[-1][None].repeat(n, 0)\\n' > simulation.py",
    'printf \'{"parentSimulationIds":[],"observationIds":["%s"],\' "$obs" > proposal.json',
    "printf '\"hypothesis\":\"the field decays faster than a hold predicts\",' >> proposal.json",
    "printf '\"change\":\"hold the last frame\",\"expectedChanges\":{\"valRmse\":\"decrease\"}}' >> proposal.json",
    "",
  ].join("\n"));
  chmodSync(path, 0o755);
  return { binDir, name };
}

/** Drive one full observe=on iteration with a candidate-residual target present. */
async function runOnce() {
  const listingPath = join(mkdtempSync(join(tmpdir(), "autosim-degrade-ls-")), "cwd.txt");
  const { binDir, name } = fakeAgent(listingPath);
  const rollouts = mkdtempSync(join(tmpdir(), "autosim-degrade-art-"));
  mkdirSync(rollouts, { recursive: true });
  const rolloutPath = join(rollouts, `${SIM}@efb2b72e.npz`);
  writeFileSync(rolloutPath, Buffer.alloc(8));

  const method = new AgentAnalysis({
    sandbox: false,
    env: { PATH: `${binDir}:${process.env.PATH ?? ""}` },
    observationTools: true,
    loadObservationProfile: async (_id, visualOutPath) => observationProfile(visualOutPath),
  });
  const result = await method.run({
    datasetId: DATASET,
    description: null,
    agent: name,
    bestSimulation: null,
    relatedSimulations: [],
    deadEnds: [],
    iteration: 1,
    language: "python",
    visionDatasetId: DATASET,
    visionFieldNames: ["re", "im"],
    candidateResidualTarget: { id: SIM, rolloutPath },
  });
  const agentSawInCwd = existsSync(listingPath)
    ? readFileSync(listingPath, "utf8").split("\n").filter(Boolean)
    : [];
  return { result, agentSawInCwd };
}

describe.skipIf(process.platform === "win32")("observe=on candidate-residual render failure", () => {
  let errors: string[] = [];
  let spy: ReturnType<typeof vi.spyOn>;

  beforeEach(() => {
    errors = [];
    spy = vi.spyOn(console, "error").mockImplementation((...args: unknown[]) => {
      errors.push(args.map(String).join(" "));
    });
  });
  afterEach(() => spy.mockRestore());

  it("completes the iteration when the artifact has no drawable frames", async () => {
    mode = "refuses";
    const { result, agentSawInCwd } = await runOnce();

    // The iteration produced its candidate: the run goes on to score it and move to the next one.
    expect(result.candidate.runCode).toContain("def rollout");
    // The panel is simply absent — no half-rendered file reaches the agent.
    expect(agentSawInCwd).not.toContain("candidate_residual.png");
    // ...and the degrade is logged, never silent: a lost card must be readable in the run log.
    expect(errors.join("\n")).toContain("artifact has fewer than two aligned finite frames");
  });

  it("completes the iteration when the renderer subprocess fails outright", async () => {
    mode = "throws";
    const { result, agentSawInCwd } = await runOnce();

    expect(result.candidate.runCode).toContain("def rollout");
    expect(agentSawInCwd).not.toContain("candidate_residual.png");
  });

  it("withholds an unverifiable panel from the agent instead of aborting", async () => {
    mode = "mismatched-metadata";
    const { result, agentSawInCwd } = await runOnce();

    // Still fail-closed on the pixel path: the workdir is the agent's cwd, and a panel whose
    // metadata does not verify may not sit there to be read. It is removed, not merely unreferenced.
    expect(agentSawInCwd).not.toContain("candidate_residual.png");
    expect(result.candidate.runCode).toContain("def rollout");
  });

  it("still stages the panel for the agent when the render verifies", async () => {
    mode = "ok";
    const { result, agentSawInCwd } = await runOnce();

    // The guard must not have turned the healthy path into a silent no-op.
    expect(agentSawInCwd).toContain("candidate_residual.png");
    expect(result.candidate.runCode).toContain("def rollout");
  });
});
