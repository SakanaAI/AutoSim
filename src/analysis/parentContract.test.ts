// The `# PARENT:` contract is ADVISORY: the loop already holds the iteration's parent (the
// selection call's pick) and records lineage from it, so a wrong count in the header is waived and
// recorded, never a rejection. The header is one comment line in the leading block of an otherwise
// complete program; rejecting over it would destroy a complete, executable candidate, and the
// repair round's default is destructive, which destroys it again.
//
// Tested against a real `AgentAnalysis` with fake agents on PATH. The fake agents are SINGLE-TURN —
// they write the same thing again on the repair turn — so "a repair round fired at all" is visible
// as the attempt dying rather than recovering. A rejection of `proposal.json` alone is the
// exception: after the repair round the program is evaluated without the proposal, and the attempt
// records the rejection in `proposalWaived`.

import { describe, it, expect, beforeAll, afterAll } from "vitest";
import { mkdtempSync, writeFileSync, chmodSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createHash } from "node:crypto";

import { AgentAnalysis } from "./agent.js";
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
      marker: "parent-contract-fixture",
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
    summary: "parent-contract-fixture",
    applicability: { status: "valid" as const, reason: "fixture" },
    artifactRefs: ["dataset_observation.png"],
    provenance: { split: "train" as const },
  };
};

/** A valid `proposal.json` citing an observation exposed to THIS attempt, which the fake agent
 *  recovers from the prompt exactly as a real one would. `parents` is the JSON array body. */
const proposal = (parents = ""): string =>
  "obs=$(grep -o 'rotation-o-[0-9a-f]*' prompt.txt | head -1)\n" +
  "test -n \"$obs\" || exit 11\n" +
  `printf '{"parentSimulationIds":[${parents}],"observationIds":["%s"],` +
  '"hypothesis":"The measured motion needs a dynamic update.",' +
  '"change":"Add one bounded dynamic update.",' +
  "\"expectedChanges\":{\"valRmse\":\"decrease\"}}' \"$obs\" > proposal.json\n";

/** A complete, executable candidate — the thing that must survive a header disagreement. */
const PROGRAM = "def rollout(data, scalars, dt, n_steps):\n    return data[-1:]\n";

/** `header` is the `# PARENT:` line(s) the source declares; `proposalParents` what the declaration
 *  claims. The two are separately controllable because their DISAGREEMENT is its own test. */
const candidateAgent = (header: string[], proposalParents = ""): string =>
  "cat > prompt.txt\n" +
  "{ " + header.map((h) => `echo '${h}'; `).join("") +
  `printf '%s' ${JSON.stringify(PROGRAM)}; } > simulation.py\n` +
  proposal(proposalParents);

const ctx = (over: Partial<AnalysisContext>): AnalysisContext => ({
  datasetId: "rotation",
  description: "synthetic rotation",
  agent: "x",
  language: "python",
  bestSimulation: null,
  relatedSimulations: [],
  deadEnds: [],
  iteration: 1,
  ...over,
});

const run = (agent: string, over: Partial<AnalysisContext>) =>
  new AgentAnalysis({
    env: { PATH: `${binDir}:${process.env.PATH ?? ""}` },
    sandbox: false,
    observationTools: true,
    loadObservationProfile: observationProfile,
  }).run(ctx({ agent, ...over }));

describe.skipIf(process.platform === "win32")("the parent declaration contract", () => {
  beforeAll(() => {
    binDir = mkdtempSync(join(tmpdir(), "autosim-parentbin-"));
    // The measured live failure: a complete program, a valid proposal, and no `# PARENT:` line —
    // the exact shape that produced "workbench build must declare exactly one parent; received 0".
    installAgent("no-header", candidateAgent([]));
    // The v0 twin: a header where the step mode asks for none.
    installAgent("stray-header", candidateAgent(["# PARENT: rotation-s001"], '"rotation-s001"'));
    // Source silent, declaration speaks. Two agent-authored artifacts, one of them forgetful.
    installAgent("proposal-only-parent", candidateAgent([], '"rotation-s001"'));
    // Both speak and name DIFFERENT nodes — a real contradiction, not a silence.
    installAgent("contradictory-parent", candidateAgent(["# PARENT: rotation-s001"], '"rotation-s002"'));
    // Both speak and AGREE — the declaration done exactly as asked, valid under every contract.
    installAgent("matching-parent", candidateAgent(["# PARENT: rotation-s001"], '"rotation-s001"'));
    // A complete program and NO proposal at all: the rejection the waiver must not swallow.
    installAgent("no-proposal", "cat > prompt.txt\n" +
      `printf '%s' ${JSON.stringify(PROGRAM)} > simulation.py\n`);
  });
  afterAll(() => rmSync(binDir, { recursive: true, force: true }));

  describe("build: the source declares no parent", () => {
    it("ADVISORY — the candidate survives, and the waiver is on the record", async () => {
      const r = await run("no-header", { stepMode: "build" });
      expect(r.candidate.runCode).toContain("def rollout");
      expect(r.candidate.proposal).toBeDefined();
      expect(r.candidate.parentDeclarationWaived).toEqual({ expected: "one", received: 0 });
      // No repair round fired: the waiver decides the attempt, it does not merely survive one.
      expect(r.candidate.preflightRepairs).toEqual([]);
    });

  });

  describe("v0: the source declares a parent that was not asked for", () => {
    it("ADVISORY — waived the other way, with the count it actually received", async () => {
      const r = await run("stray-header", { stepMode: "v0" });
      expect(r.candidate.runCode).toContain("def rollout");
      expect(r.candidate.parentDeclarationWaived).toEqual({ expected: "none", received: 1 });
    });

  });

  describe("a declaration PRESENT still enforces exact agreement", () => {
    it("header and proposal naming the SAME node pass", async () => {
      const r = await run("matching-parent", { stepMode: "build" });
      expect(r.candidate.runCode).toContain("def rollout");
      expect(r.candidate.proposal?.parentSimulationIds).toEqual(["rotation-s001"]);
      expect(r.candidate.parentDeclarationWaived).toBeUndefined();
    });

    it("header and proposal naming DIFFERENT nodes are rejected", async () => {
      const r = await run("contradictory-parent", { stepMode: "build" });
      expect(r.candidate.proposal).toBeUndefined();
      expect(r.candidate.preflightRepairs).toEqual([
        expect.objectContaining({ reason: expect.stringContaining("parentSimulationIds") }),
      ]);
      // The header keeps the parent; the contradicting proposal is waived after the repair round.
      expect(r.candidate.runCode).toContain("# PARENT: rotation-s001");
      expect(r.candidate.proposalWaived?.reason).toContain("parentSimulationIds");
    });
  });

  describe("the two artifacts only have to AGREE", () => {
    it("a SILENT source agrees with a proposal that names a parent", async () => {
      // Without this the waiver would only move the rejection one check down: the proposal's
      // `parentSimulationIds` must match the source header exactly, so an agent that cited its
      // parent in the declaration and forgot the comment line would still lose its candidate.
      const r = await run("proposal-only-parent", { stepMode: "build" });
      expect(r.candidate.runCode).toContain("def rollout");
      expect(r.candidate.proposal?.parentSimulationIds).toEqual(["rotation-s001"]);
      expect(r.candidate.parentDeclarationWaived).toEqual({ expected: "one", received: 0 });
    });

    it("but two artifacts that BOTH speak and disagree are still rejected", async () => {
      // The bound on the clause above: silence is not a disagreement, a different node is.
      const r = await run("contradictory-parent", { stepMode: "build" });
      expect(r.candidate.proposal).toBeUndefined();
      expect(r.candidate.preflightRepairs).toEqual([
        expect.objectContaining({ reason: expect.stringContaining("parentSimulationIds") }),
      ]);
      expect(r.candidate.proposalWaived?.reason).toContain("parentSimulationIds");
    });
  });

  it("waives the parent count and NOTHING else — a missing proposal still rejects", async () => {
    // The waiver is scoped to a contract the loop does not read. Evidence-bearing generation is a
    // different contract, and an advisory parent declaration must not become a general amnesty.
    const r = await run("no-proposal", { stepMode: "build" });
    expect(r.candidate.proposal).toBeUndefined();
    expect(r.candidate.preflightRepairs).toEqual([
      expect.objectContaining({ reason: expect.stringContaining("missing proposal.json") }),
    ]);
    // Rejected at the first check and again after the repair round; only then is the program
    // evaluated without a proposal, and the waiver names the rejection.
    expect(r.candidate.proposalWaived).toEqual({ reason: "missing proposal.json" });
  });
});
