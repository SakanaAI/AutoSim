// The observation proxy: an agent's own `autosim observe` call answered outside its namespace, with
// the training split only, for the call's own dataset. Hermetic: the rotation problem, the real data
// plane (skipped without Python and NumPy), and a fake agent that calls the tool through the shim.

import { afterEach, describe, expect, it } from "vitest";
import { spawnSync } from "node:child_process";
import { chmodSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";

import { AgentAnalysis, digest } from "../analysis/agent.js";
import type { AnalysisContext } from "../analysis/method.js";
import { KB } from "../kb/store.js";
import { answerObserveRequest, proxyObserve, startObserveProxy } from "./proxy.js";

const REPO = process.cwd();
const PY = process.env.AUTOSIM_EVAL_PYTHON ?? "python3";
const available = spawnSync(PY, ["-c", "import numpy"], { cwd: resolve(REPO, "py") }).status === 0;
const ACCESS = available ? readFileSync(resolve(REPO, "py/autosim_eval/seed/synthetic_rotation_access.py"), "utf8") : "";

const roots: string[] = [];
const tmp = () => { const r = mkdtempSync(join(tmpdir(), "autosim-proxy-")); roots.push(r); return r; };
afterEach(() => { for (const r of roots.splice(0)) rmSync(r, { recursive: true, force: true }); });

function kbWithRotation(root: string): string {
  const kbPath = join(root, "kb.sqlite");
  const kb = new KB(kbPath);
  kb.addDataset({ id: "rotation", accessCode: ACCESS, description: "rotation", fieldNames: ["re", "im"] });
  kb.addDataset({ id: "other", accessCode: ACCESS, fieldNames: ["re", "im"] });
  kb.addSimulation({ id: "other-s001", datasetId: "other", mcTier: "execution", metrics: {} });
  kb.close();
  return kbPath;
}

const PNG = Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=", "base64");
const visual = (sha256: string, bytes: number) => ({
  artifact: "dataset_observation.png" as const, mediaType: "image/png" as const, toolVersion: "observation-visual/1",
  sha256, bytes, width: 1, height: 1, fields: ["re"], fieldIndices: [0], frameIndices: [0, 1],
  sampleIndex: 0, inputFrameCount: 1, outputFrameCount: 1, selection: "fixture",
  normalization: [{ field: "re", kind: "per-field robust p02-p98" as const, min: -1, max: 1, differenceMin: -1, differenceMax: 1 }],
  differencePanel: "fixture",
});

describe.skipIf(!available)("observation proxy", () => {
  it("answers the call's dataset on the training split and refuses everything else", async () => {
    const call = { datasetId: "rotation", kbPath: kbWithRotation(tmp()) };
    const profile = await answerObserveRequest({ tool: "profile", datasetId: "rotation", options: { maxSamples: 2 } }, call) as { status: string; scope: string };
    expect(profile).toMatchObject({ status: "complete", scope: "train" });
    const op = await answerObserveRequest({ tool: "operator", datasetId: "rotation", options: { reduction: "radial" } }, call) as { status: string };
    expect(op.status).toBe("complete");
    const refused = async (req: unknown) => ((await answerObserveRequest(req, call)) as { status: string; summary: string });
    expect((await refused({ tool: "profile", datasetId: "other", options: {} })).summary).toMatch(/only this call's dataset/);
    expect((await refused({ tool: "shell", datasetId: "rotation", options: {} })).summary).toMatch(/unknown tool/);
    expect((await refused({ tool: "operator", datasetId: "rotation", options: { reduction: "everything" } })).summary).toMatch(/reduction must be/);
    // The agent's request carries no access code that the proxy would run: one in the options is ignored.
    const forged = await answerObserveRequest({ tool: "profile", datasetId: "rotation", options: { accessCode: "raise SystemExit(3)" } }, call) as { status: string };
    expect(forged.status).toBe("complete");
  }, 60_000);

  it("every request the proxy issues carries the KB's access code and no agent option", async () => {
    const call = { datasetId: "rotation", kbPath: kbWithRotation(tmp()) };
    const seen: Record<string, unknown>[] = [];
    const client = { observe: async (req: Record<string, unknown>) => {
      seen.push(req);
      return { status: "complete", scope: "train" } as never;
    } };
    for (const tool of ["profile", "operator"]) {
      await answerObserveRequest({ tool, datasetId: "rotation", options: { accessCode: "print(1)", scope: "test" } }, call, client as never);
    }
    expect(seen).toHaveLength(2);
    for (const req of seen) {
      expect(req).not.toHaveProperty("scope");
      expect(req.accessCode).toBe(ACCESS);
      expect(req.datasetId).toBe("rotation");
    }
  });

  it("a request written into the directory is answered while the proxy runs", async () => {
    const root = tmp();
    const dir = join(root, ".observe");
    const proxy = startObserveProxy({ dir, datasetId: "rotation", kbPath: kbWithRotation(root), pollMs: 50 });
    try {
      const out = await proxyObserve(dir, "profile", "rotation", { maxSamples: 2 }, 30_000) as { status: string; toolName: string };
      expect(out).toMatchObject({ status: "complete", toolName: "profile" });
    } finally { await proxy.stop(); }
  }, 60_000);

  it("a fake agent's own `autosim observe profile` goes through the proxy and the prompt points to the workbench chapter", async () => {
    const root = tmp();
    const kbPath = kbWithRotation(root);
    const bin = join(root, "bin");
    mkdirSync(bin);
    const agent = join(bin, "observer");
    writeFileSync(agent, [
      "#!/bin/sh",
      "cat > prompt.txt",
      `cp prompt.txt ${JSON.stringify(join(root, "prompt-copy.txt"))}`,
      'autosim observe profile --max-samples 2 > obs.json 2> obs.err',
      `{ echo "proxy=$AUTOSIM_INTERNAL_OBSERVE_PROXY"; head -c 300 obs.json; head -c 600 obs.err; } > ${JSON.stringify(join(root, "agent-debug.txt"))}`,
      'test -n "$AUTOSIM_INTERNAL_OBSERVE_PROXY" || exit 12',
      "grep -q '\"status\":\"complete\"' obs.json || exit 13",
      "obs=$(grep -o 'rotation-o-[0-9a-f]*' prompt.txt | head -1)",
      "printf '{\"parentSimulationIds\":[],\"observationIds\":[\"%s\"],\"hypothesis\":\"Measured rotation.\",\"change\":\"One update.\",\"expectedChanges\":{\"valRmse\":\"decrease\"}}\\n' \"$obs\" > proposal.json",
      "printf 'def rollout(data, scalars, dt, n_steps):\\n    return data[-1:]\\n' > simulation.py",
    ].join("\n") + "\n");
    chmodSync(agent, 0o755);
    const ctx: AnalysisContext = {
      datasetId: "rotation", description: null, agent: "observer", bestSimulation: null, relatedSimulations: [],
      crossDatasetSimulations: [], deadEnds: [], iteration: 0, language: "python",
    };
    const analysis = new AgentAnalysis({
      kbPath, cliEntry: resolve(REPO, "dist", "cli", "index.js"), env: { PATH: `${bin}:${process.env.PATH ?? ""}` },
      sandbox: false, observationTools: true, observeProxy: "on",
      loadObservationProfile: async (datasetId, visualOutPath) => {
        writeFileSync(visualOutPath!, PNG);
        return {
          protocol: "autosim.observation/v1", status: "complete", datasetId, toolName: "profile", toolVersion: "fixture",
          scope: "train", parameters: {}, summary: "fixture",
          measurements: { dimensions: { fieldCount: 2 }, visual: visual(digest(PNG), PNG.length) },
          applicability: { status: "valid", reason: "fixture" }, artifactRefs: ["dataset_observation.png"], provenance: { split: "train" },
        };
      },
    });
    const r = await analysis.run(ctx);
    expect(r.candidate.runCode, existsSync(join(root, "agent-debug.txt")) ? readFileSync(join(root, "agent-debug.txt"), "utf8") : "no debug").toContain("def rollout");
    expect(readFileSync(join(root, "prompt-copy.txt"), "utf8")).toContain("`observation.md`");
    expect(existsSync(join(root, "tool_calls.log")) ? readFileSync(join(root, "tool_calls.log"), "utf8") : "").toContain("observe profile");
  }, 60_000);
});
