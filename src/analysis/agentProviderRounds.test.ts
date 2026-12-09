// Every framework round of a generation call reaches the attempt record.
//
// The workbench preflight repair round runs a second wrapper process in the same workdir. A wrapper
// numbers its provider attempts from `retry-001` (`codex.retry-NNN.{log,rollout.jsonl,meta.json}`),
// so the repair round's first attempt overwrites the first round's `retry-001` files, and a
// first-round session that ran for most of the call budget would have no record once the workdir is
// deleted. These tests run a fake wrapper that writes numbered attempt files the way the shipped
// wrappers do, and check that each round's sessions are returned on their own.

import { describe, it, expect, beforeAll, afterAll } from "vitest";
import { mkdtempSync, writeFileSync, chmodSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createHash } from "node:crypto";
import { AgentAnalysis, summarizeProviderRounds } from "./agent.js";
import type { AnalysisContext } from "./method.js";

let binDir: string;

function installAgent(name: string, body: string): void {
  const p = join(binDir, name);
  writeFileSync(p, `#!/bin/sh\n${body}\n`);
  chmodSync(p, 0o755);
}

const PROGRAM = "def rollout(data, scalars, dt, n_steps):\n    return data[-1:]\n";

const ctx = (agent: string): AnalysisContext => ({
  datasetId: "rotation",
  description: "synthetic rotation",
  agent,
  bestSimulation: null,
  relatedSimulations: [],
  deadEnds: [],
  iteration: 0,
  language: "python",
});

// A 1×1 PNG: `observationTools` refuses the agent call unless the trusted profile produced a visual.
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
      marker: "provider-rounds-fixture",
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
    summary: "provider-rounds-fixture",
    applicability: { status: "valid" as const, reason: "fixture" },
    artifactRefs: ["dataset_observation.png"],
    provenance: { split: "train" as const },
  };
};

const run = (agent: string) =>
  new AgentAnalysis({
    env: { PATH: `${binDir}:${process.env.PATH ?? ""}` },
    sandbox: false,
    observationTools: true,
    loadObservationProfile: observationProfile,
  }).run(ctx(agent));

/** Shell that writes a valid `proposal.json` citing the observation id exposed in the prompt. */
const WRITE_PROPOSAL =
  "obs=$(grep -o 'rotation-o-[0-9a-f]*' prompt.txt | head -1)\n" +
  "test -n \"$obs\" || exit 11\n" +
  "printf '{\"parentSimulationIds\":[],\"observationIds\":[\"%s\"],' \"$obs\" > proposal.json\n" +
  "printf '\"hypothesis\":\"The measured motion needs a dynamic update.\",' >> proposal.json\n" +
  "printf '\"change\":\"Add one bounded dynamic update.\",' >> proposal.json\n" +
  "printf '\"expectedChanges\":{\"valRmse\":\"decrease\"}}' >> proposal.json\n";

/** A wrapper attempt as the shipped wrappers leave it: numbered log, session copy and manifest, the
 *  fixed-name `codex.log` symlink and `codex.rollout.jsonl` copy pointing at the latest attempt. */
const ATTEMPT_FN =
  "attempt() { s=codex.retry-$(printf '%03d' \"$1\");\n" +
  "  printf '{\"thread_id\":\"%s\"}\\n%s-log\\n' \"$4\" \"$4\" > $s.log;\n" +
  "  printf '%s-rollout\\n' \"$4\" > $s.rollout.jsonl;\n" +
  "  printf '{\"schemaVersion\":1,\"attemptId\":\"%s\",\"retry\":%s,\"startedAtEpoch\":100,' \"$AUTOSIM_INTERNAL_ATTEMPT_ID\" \"$1\" > $s.meta.json;\n" +
  "  printf '\"endedAtEpoch\":101,\"durationSeconds\":1,\"timeoutSeconds\":60,\"timedOut\":false,' >> $s.meta.json;\n" +
  "  printf '\"stalled\":%s,\"exitCode\":0,\"outcome\":\"%s\"}\\n' \"$3\" \"$2\" >> $s.meta.json;\n" +
  "  rm -f codex.log; ln -s $s.log codex.log; cp $s.rollout.jsonl codex.rollout.jsonl; }\n";

describe.skipIf(process.platform === "win32")("generation call provider rounds", () => {
  beforeAll(() => {
    binDir = mkdtempSync(join(tmpdir(), "autosim-genrounds-"));
    // Round 1: three wrapper attempts (an empty exit, a stall, a served turn that wrote the program
    // and no `proposal.json`), so preflight rejects it and the repair round fires. Round 2: one
    // attempt, numbered `retry-001` again, that writes both files.
    installAgent("gen-rounds",
      "cat > prompt.txt\n" + ATTEMPT_FN +
      'if [ "${AUTOSIM_INTERNAL_PREFLIGHT_REPAIR:-}" != 1 ]; then\n' +
      "  attempt 1 no_candidate false round1-attempt1\n" +
      "  attempt 2 stalled true round1-attempt2\n" +
      "  attempt 3 solution false round1-attempt3\n" +
      `  printf '%s' ${JSON.stringify(PROGRAM)} > simulation.py\n` +
      "  exit 0\n" +
      "fi\n" +
      "attempt 1 solution false round2-attempt1\n" +
      `printf '%s' ${JSON.stringify(PROGRAM)} > simulation.py\n` +
      WRITE_PROPOSAL);
    // One round: one served attempt with every file the workbench needs.
    installAgent("gen-oneround",
      "cat > prompt.txt\n" + ATTEMPT_FN +
      "attempt 1 solution false only-attempt\n" +
      `printf '%s' ${JSON.stringify(PROGRAM)} > simulation.py\n` +
      WRITE_PROPOSAL);
  });
  afterAll(() => {
    rmSync(binDir, { recursive: true, force: true });
  });

  it("keeps every wrapper attempt of both rounds when the preflight repair fires", async () => {
    const r = await run("gen-rounds");
    // Preconditions: the repair round fired and recovered the candidate.
    expect(r.candidate.preflightRepairs).toEqual([
      expect.objectContaining({ reason: expect.stringContaining("missing proposal.json") }),
    ]);
    expect(r.candidate.runCode).toContain("def rollout");

    const seen = (r.candidate.providerRounds ?? []).map((round) => ({
      round: round.round,
      attempts: round.attempts.map((a) => [
        a.retry, a.log?.trim().split("\n").pop(), a.rolloutLog?.trim(), a.manifestStatus, a.sessionId,
      ]),
    }));
    expect(seen).toEqual([
      { round: 1, attempts: [
        [1, "round1-attempt1-log", "round1-attempt1-rollout", "verified", undefined],
        [2, "round1-attempt2-log", "round1-attempt2-rollout", "verified", undefined],
        [3, "round1-attempt3-log", "round1-attempt3-rollout", "verified", undefined],
      ] },
      // Exactly one attempt: round 1's retry-002 and retry-003 were removed before round 2 ran.
      { round: 2, attempts: [[1, "round2-attempt1-log", "round2-attempt1-rollout", "verified", undefined]] },
    ]);
    expect(r.candidate.wrapperAttempts).toEqual({
      rounds: 2, attempts: 4, served: 2, stalled: 1, timedOut: 0, rejected: 1, unverified: 0,
      outcomes: { no_candidate: 1, stalled: 1, solution: 2 },
    });

    // The single-session fields describe the last round, as before.
    expect(r.candidate.providerAttempts?.map((a) => a.log?.trim().split("\n").pop()))
      .toEqual(["round2-attempt1-log"]);
    expect(r.candidate.agentLog?.trim().split("\n").pop()).toBe("round2-attempt1-log");
    expect(r.candidate.agentRolloutLog?.trim()).toBe("round2-attempt1-rollout");
  });

  it("records one round with its wrapper attempt when no repair is needed", async () => {
    const r = await run("gen-oneround");
    expect(r.candidate.preflightRepairs).toEqual([]);
    expect(r.candidate.runCode).toContain("def rollout");
    expect(r.candidate.providerRounds?.map((round) => ({
      round: round.round, logs: round.attempts.map((a) => a.log?.trim().split("\n").pop()),
    }))).toEqual([{ round: 1, logs: ["only-attempt-log"] }]);
    expect(r.candidate.wrapperAttempts).toEqual({
      rounds: 1, attempts: 1, served: 1, stalled: 0, timedOut: 0, rejected: 0, unverified: 0,
      outcomes: { solution: 1 },
    });
    // The round and the single-round record hold the same session.
    expect(r.candidate.providerRounds?.[0]?.attempts.map((a) => a.log))
      .toEqual(r.candidate.providerAttempts?.map((a) => a.log));
  });

  it("counts an attempt with no wrapper manifest as unverified", () => {
    expect(summarizeProviderRounds([
      { round: 1, attempts: [{ retry: 1, provider: "codex", accountNamespace: "unknown", manifestStatus: "missing" }] },
    ])).toEqual({
      rounds: 1, attempts: 1, served: 0, stalled: 0, timedOut: 0, rejected: 0, unverified: 1, outcomes: {},
    });
  });
});
