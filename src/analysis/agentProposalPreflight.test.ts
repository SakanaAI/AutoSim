// The workbench preflight of `proposal.json` under `--observe on`: keys outside the contract are
// removed and an `expectedChanges` value that names one direction is read as it before validation;
// the repair message lists each failing field with its expected form and a valid example built from
// the schema; and when after the repair round only `proposal.json` still fails, the candidate is
// evaluated without a proposal and the attempt records `proposalWaived`.
//
// The proposals below are the texts a small model wrote in two Gray-Scott runs (three kinds of
// failure: keys outside the contract, prose in `expectedChanges`, a missing `hypothesis`), with the
// observation and parent ids replaced by the ids of this test's attempt. The fake agent is a bare
// command on PATH that writes them; it copies the repair prompt outside the workdir, which the
// framework deletes before the test can look.

import { createHash } from "node:crypto";
import { chmodSync, existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, beforeAll, describe, expect, it } from "vitest";

import { EvidenceProposal } from "../protocol/proposalProtocol.js";
import { AgentAnalysis, WORKBENCH_SOURCE_BYTES } from "./agent.js";
import type { AnalysisContext } from "./method.js";

const RECORDED = {
  // Keys outside the contract (`schema`, `datasetId`, `findings`); every contract field valid.
  extraKeys: {"schema": "autosim.proposal/v1", "datasetId": "pattern_ds", "parentSimulationIds": ["pattern_ds-s002"], "observationIds": ["pattern_ds-o-311d47f57ba9adb1", "pattern_ds-o-4fb60ca20515b767", "pattern_ds-o-66f0860669cbc875"], "change": "Keep the validated periodic Gray-Scott equations and SciPy RK45 solver, but halve the maximum internal step and tighten tolerances to reduce accumulated small-scale rollout error.", "hypothesis": "The train fields retain a nearly fixed filament wavelength and strong A-B anticorrelation, while the retained rollout develops periodic residuals that grow toward the terminal frame; finer adaptive integration should reduce this accumulated error while preserving the scale and coupling.", "expectedChanges": {"valGoalWavelengthError": "unchanged", "valGoalCouplingError": "unchanged", "valRmse": "decrease"}, "findings": "Train observation: the same narrow filament network remains visible across sampled frames 0, 7, 14, and 21, with difference concentrated around filament tips and edges. Residual replay: the terminal A and B fields both show periodic-pattern error; B has the larger relative residual curve. The single increment refines adaptive RK45 step size and error control."},
  // Keys outside the contract (`fitFindings`, `rationale`).
  fitFindings: {"parentSimulationIds": ["pattern_ds-s002"], "observationIds": ["pattern_ds-o-311d47f57ba9adb1", "pattern_ds-o-bc53f02b4f5c9203"], "hypothesis": "The retained periodic Gray-Scott mechanism has the right spatial form, but its effective temporal rate is too fast; a train-fitted global rate multiplier should retain the observed bands over long rollouts.", "change": "Keep the parent's five-point periodic Laplacian, fitted Gray-Scott coefficients, and RK4 scheme; add one robust train-fitted global multiplier on the RHS cadence.", "expectedChanges": {"spatial_structure": "unchanged", "temporal_evolution": "decrease"}, "fitFindings": "Periodic bands persist in training frames. Fit estimates a robust global rate multiplier by projecting train transition derivatives onto the parent's Gray-Scott RHS.", "rationale": "The exact residual replay shows the A spot pattern nearly erased by step 32 and relative residual peaking mid-horizon. Training imagery shows slowly changing bands, motivating a measured temporal rate correction without changing the reference spatial scheme."},
  // Prose in every `expectedChanges` value.
  prose: {"parentSimulationIds": [], "observationIds": ["pattern_ds-o-311d47f57ba9adb1"], "hypothesis": "Gray–Scott patterns evolve slowly while preserving a dominant wavelength near 79 cells and strong A–B anticorrelation over a 32-frame forecast.", "change": "Create an inline baseline that advances the final observed state with the reference Gray–Scott equations, periodic five-point Laplacians, and ten RK4 substeps per stored frame.", "expectedChanges": {"valGoalWavelengthError": "Should remain small by preserving the observed periodic filament scale.", "valGoalCouplingError": "Should remain small by jointly evolving coupled A and B fields.", "valRmse": "May improve over persistence by representing the slow reaction-diffusion evolution."}},
  // No `hypothesis`.
  noHypothesis: {"parentSimulationIds": ["pattern_ds-s002"], "observationIds": ["pattern_ds-o-311d47f57ba9adb1", "pattern_ds-o-66f0860669cbc875"], "change": "Replace RK45 with SciPy DOP853 while retaining the same Gray-Scott RHS, periodic five-point Laplacian, frame substepping, and tolerances to reduce accumulated integration error in the fine-scale residual.", "expectedChanges": {"valGoalWavelengthError": "unchanged", "valGoalCouplingError": "unchanged", "valRmse": "decrease"}},
  // No `change`, and keys outside the contract (`schema`, `operation`).
  noChange: {"schema": "autosim.proposal/v1", "operation": "inline", "parentSimulationIds": ["pattern_ds-s001"], "observationIds": ["pattern_ds-o-311d47f57ba9adb1", "pattern_ds-o-99b141d240c619c3"], "hypothesis": "The admitted RK4 rollout collapses both patterned fields to near constants by step 32, while the train-only observation shows thin bands changing little across sampled frames. Capping train-fitted kinetic coefficients should reduce long-horizon collapse while retaining periodic Gray-Scott evolution.", "expectedChanges": {"spatial_structure": "increase", "temporal_evolution": "decrease"}},
} as const;
type Recorded = keyof typeof RECORDED;

/** The recorded text with this attempt's ids: the exposed observation (`@OBS@`) and no parent. */
const withAttemptIds = (name: Recorded): string => {
  const proposal: Record<string, unknown> = { ...RECORDED[name] };
  if ("observationIds" in proposal) proposal.observationIds = ["@OBS@"];
  if ("parentSimulationIds" in proposal) proposal.parentSimulationIds = [];
  return JSON.stringify(proposal, null, 2);
};

const PROGRAM = "def rollout(data, scalars, dt, n_steps):\n    return data[-1:]\n";
const OVERSIZED = `${PROGRAM}# ${"x".repeat(WORKBENCH_SOURCE_BYTES)}\n`;
/** The size of an application program that the earlier 64 KiB cap refused twice in a row, which
 *  stopped that run on the failed-call stop. */
const APPLICATION_SIZED = `${PROGRAM}# ${"x".repeat(80_889 - Buffer.byteLength(PROGRAM) - 3)}\n`;

let binDir: string;
let outDir: string;

/** Turn 1 and the repair turn each write a program (or none) and a proposal text (or none). */
function installAgent(name: string, turns: {
  first: { program?: string; proposal?: string };
  repair: { program?: string; proposal?: string };
}): void {
  const write = (turn: { program?: string; proposal?: string }, tag: string): string => {
    const lines: string[] = [];
    if (turn.program !== undefined) {
      writeFileSync(join(outDir, `${name}.${tag}.py`), turn.program);
      lines.push(`cp "${outDir}/${name}.${tag}.py" simulation.py`);
    }
    if (turn.proposal !== undefined) {
      writeFileSync(join(outDir, `${name}.${tag}.json`), turn.proposal);
      lines.push(`sed "s/@OBS@/$obs/g" "${outDir}/${name}.${tag}.json" > proposal.json`);
    }
    return lines.join("\n");
  };
  const body = "cat > prompt.txt\n" +
    "obs=$(grep -o 'rotation-o-[0-9a-f]*' prompt.txt | head -1)\n" +
    'if [ "${AUTOSIM_INTERNAL_PREFLIGHT_REPAIR:-}" != 1 ]; then\n' +
    `${write(turns.first, "first")}\n` +
    "  exit 0\n" +
    "fi\n" +
    `cp prompt.txt "${outDir}/${name}.repair-prompt"\n` +
    `${write(turns.repair, "repair")}\n`;
  const path = join(binDir, name);
  writeFileSync(path, `#!/bin/sh\n${body}\n`);
  chmodSync(path, 0o755);
}

const repairPrompt = (name: string): string => {
  const path = join(outDir, `${name}.repair-prompt`);
  return existsSync(path) ? readFileSync(path, "utf8") : "";
};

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
      marker: "proposal-preflight-fixture",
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
    summary: "proposal-preflight-fixture",
    applicability: { status: "valid" as const, reason: "fixture" },
    artifactRefs: ["dataset_observation.png"],
    provenance: { split: "train" as const },
  };
};

const run = (agent: string, extra: Partial<AnalysisContext> = {}) =>
  new AgentAnalysis({
    env: { PATH: `${binDir}:${process.env.PATH ?? ""}` },
    sandbox: false,
    observationTools: true,
    loadObservationProfile: observationProfile,
  }).run({
    datasetId: "rotation", description: "synthetic rotation", agent, bestSimulation: null,
    relatedSimulations: [], deadEnds: [], iteration: 0, language: "python", ...extra,
  });

describe.skipIf(process.platform === "win32")("workbench preflight of proposal.json", () => {
  beforeAll(() => {
    binDir = mkdtempSync(join(tmpdir(), "autosim-proposalbin-"));
    outDir = mkdtempSync(join(tmpdir(), "autosim-proposalout-"));
    for (const name of ["extraKeys", "fitFindings"] as const) {
      installAgent(`agent-${name}`, {
        first: { program: PROGRAM, proposal: withAttemptIds(name) },
        repair: { program: PROGRAM, proposal: withAttemptIds(name) },
      });
    }
    for (const name of ["prose", "noHypothesis", "noChange"] as const) {
      installAgent(`agent-${name}`, {
        first: { program: PROGRAM, proposal: withAttemptIds(name) },
        repair: { program: PROGRAM, proposal: withAttemptIds(name) },
      });
    }
    installAgent("prose-then-valid", {
      first: { program: PROGRAM, proposal: withAttemptIds("prose") },
      repair: { program: PROGRAM, proposal: withAttemptIds("extraKeys") },
    });
    installAgent("decrease-capitalized", {
      first: {
        program: PROGRAM,
        proposal: withAttemptIds("noHypothesis").replace('"change"',
          '"hypothesis": "The field rotates at a fixed rate per step.",\n  "change"').replace('"decrease"', '"Decrease "'),
      },
      repair: {},
    });
    // Rejections that are not about proposal.json keep their behavior: no waiver.
    installAgent("repair-without-program", {
      first: { program: PROGRAM, proposal: withAttemptIds("prose") },
      repair: { proposal: withAttemptIds("prose") },
    });
    installAgent("application-sized", {
      first: { program: APPLICATION_SIZED, proposal: withAttemptIds("extraKeys") },
      repair: {},
    });
    installAgent("repair-oversized", {
      first: { program: OVERSIZED, proposal: withAttemptIds("extraKeys") },
      repair: { program: OVERSIZED, proposal: withAttemptIds("prose") },
    });
  });
  afterAll(() => {
    rmSync(binDir, { recursive: true, force: true });
    rmSync(outDir, { recursive: true, force: true });
  });

  describe("keys outside the contract", () => {
    for (const [name, dropped] of [
      ["extraKeys", ["schema", "datasetId", "findings"]],
      ["fitFindings", ["fitFindings", "rationale"]],
    ] as const) {
      it(`pass after the keys are removed, with no repair round (${name})`, async () => {
        const r = await run(`agent-${name}`);
        expect(r.candidate.runCode.trimEnd()).toBe(PROGRAM.trimEnd());
        expect(r.candidate.preflightRepairs).toEqual([]);
        expect(r.candidate.proposal).toMatchObject({ hypothesis: RECORDED[name].hypothesis, parentSimulationIds: [] });
        expect(r.candidate.proposalNormalization).toEqual({ droppedKeys: dropped, directions: [] });
        expect(r.candidate.proposalWaived).toBeUndefined();
        expect(repairPrompt(`agent-${name}`)).toBe("");
      });
    }
  });

  it("reads a capitalized direction with surrounding whitespace and records it", async () => {
    const r = await run("decrease-capitalized");
    expect(r.candidate.preflightRepairs).toEqual([]);
    expect(r.candidate.proposal?.expectedChanges).toEqual({
      valGoalWavelengthError: "unchanged", valGoalCouplingError: "unchanged", valRmse: "decrease",
    });
    expect(r.candidate.proposalNormalization).toEqual({
      droppedKeys: [], directions: [{ metric: "valRmse", from: "Decrease ", to: "decrease" }],
    });
  });

  describe("prose in expectedChanges, a missing hypothesis, a missing change", () => {
    it("the repair message lists each failing field and a valid example built from the schema", async () => {
      await run("agent-prose");
      const text = repairPrompt("agent-prose");
      expect(text).toContain("## Workbench preflight correction (one bounded retry)");
      expect(text).toContain("Preflight rejected the first output: invalid proposal.json: " +
        "`expectedChanges.valGoalWavelengthError` is \"Should remain small by preserving the observed periodic filament scale.\"");
      expect(text).toContain("### `proposal.json`");
      expect(text).toContain("- `expectedChanges.valRmse` is \"May improve over persistence by representing the slow " +
        "reaction-diffusion evolution.\". Expected: one of \"increase\", \"decrease\", \"toward_1\", \"unchanged\".\n");
      const example = JSON.parse(text.slice(text.lastIndexOf("```json") + 7, text.lastIndexOf("```")));
      expect(EvidenceProposal.safeParse(example).success).toBe(true);
      expect(example.parentSimulationIds).toEqual([]);
      expect(example.observationIds).toEqual([expect.stringMatching(/^rotation-o-[0-9a-f]+$/)]);
    });

    for (const [name, field] of [
      ["prose", "`expectedChanges.valGoalWavelengthError` is"],
      ["noHypothesis", "`hypothesis` missing"],
      ["noChange", "`change` missing"],
    ] as const) {
      it(`evaluate the program without a proposal when the repair round still fails (${name})`, async () => {
        const r = await run(`agent-${name}`);
        expect(r.candidate.runCode.trimEnd()).toBe(PROGRAM.trimEnd());
        expect(r.candidate.notes).toBe(`agent-${name} wrote a candidate (inline operation inferred; no candidate.json)`);
        expect(r.candidate.proposal).toBeUndefined();
        expect(r.candidate.proposalWaived?.reason).toContain(field);
        expect(r.candidate.preflightRepairs).toEqual([
          expect.objectContaining({ reason: expect.stringContaining(field) }),
        ]);
      });
    }

    it("records the keys removed from the waived proposal", async () => {
      const r = await run("agent-noChange");
      expect(r.candidate.proposalNormalization).toEqual({ droppedKeys: ["schema", "operation"], directions: [] });
      expect(repairPrompt("agent-noChange")).toContain(
        "removed the keys the contract does not define (`schema`, `operation`)");
    });

    it("uses the repaired proposal when it passes", async () => {
      const r = await run("prose-then-valid");
      expect(r.candidate.proposal?.hypothesis).toBe(RECORDED.extraKeys.hypothesis);
      expect(r.candidate.proposalWaived).toBeUndefined();
      expect(r.candidate.proposalNormalization?.droppedKeys).toEqual(["schema", "datasetId", "findings"]);
    });
  });

  it("passes an application-sized program of 80,889 bytes with no repair round", async () => {
    expect(Buffer.byteLength(APPLICATION_SIZED)).toBe(80_889);
    const r = await run("application-sized");
    expect(r.candidate.runCode.trimEnd()).toBe(APPLICATION_SIZED.trimEnd());
    expect(r.candidate.notes).toBe("application-sized wrote a candidate (inline operation inferred; no candidate.json)");
    expect(r.candidate.preflightRepairs).toEqual([]);
    expect(repairPrompt("application-sized")).toBe("");
  });

  describe("every other rejection keeps its behavior", () => {
    it("a repair round that writes no program fails the attempt", async () => {
      const r = await run("repair-without-program");
      expect(r.candidate.runCode).toBe("");
      expect(r.candidate.proposalWaived).toBeUndefined();
      expect(r.candidate.notes).toContain(
        "workbench preflight failed after one repair: candidate artifact preflight failed: inline candidate defines no simulation source");
    });

    it("a program over the byte cap fails the attempt, and its repair message has no proposal section", async () => {
      const r = await run("repair-oversized");
      expect(r.candidate.runCode).toBe("");
      expect(r.candidate.proposalWaived).toBeUndefined();
      expect(r.candidate.notes).toContain(`workbench preflight cap is ${WORKBENCH_SOURCE_BYTES} bytes`);
      expect(repairPrompt("repair-oversized")).toContain("Preflight rejected the first output: candidate source is");
      expect(repairPrompt("repair-oversized")).not.toContain("### `proposal.json`");
    });

  });

  describe("skips preflight repair after a stall or timeout", () => {
    function installTimedOrStalledAgent(name: string, body: string): string {
      const countFile = join(outDir, `${name}.calls`);
      rmSync(countFile, { force: true });
      const path = join(binDir, name);
      writeFileSync(path, [
        "#!/bin/sh",
        `printf 'x' >> "${countFile}"`,
        "cat > prompt.txt",
        `[ "\${AUTOSIM_INTERNAL_PREFLIGHT_REPAIR:-}" = 1 ] && cp prompt.txt "${outDir}/${name}.repair-prompt"`,
        body,
        "",
      ].join("\n"));
      chmodSync(path, 0o755);
      return countFile;
    }

    it("skips repair when round 1 wrapper records a stall without a program, preserving the stall cause", async () => {
      const countFile = installTimedOrStalledAgent("round1-stalled", [
        "printf 'session log\\n' > codex.retry-001.log",
        'printf \'{"schemaVersion":1,"attemptId":"%s","retry":1,"startedAtEpoch":100,"endedAtEpoch":520,"durationSeconds":420,"timeoutSeconds":720,"timedOut":false,"stalled":true,"exitCode":143,"outcome":"stalled"}\\n\' "$AUTOSIM_INTERNAL_ATTEMPT_ID" > codex.retry-001.meta.json',
        "exit 0",
      ].join("\n"));
      const r = await run("round1-stalled");
      expect(readFileSync(countFile, "utf8")).toBe("x");
      expect(repairPrompt("round1-stalled")).toBe("");
      expect(r.candidate.runCode).toBe("");
      expect(r.candidate.preflightRepairs).toEqual([]);
      expect(r.candidate.providerRounds).toHaveLength(1);
      expect(r.candidate.notes).toContain("no output for the stall limit");
      expect(r.candidate.notes).not.toContain("workbench preflight failed after one repair");
    });

    it("skips repair when round 1 wrapper records an attempt cap timeout without a program", async () => {
      const countFile = installTimedOrStalledAgent("round1-capped", [
        "printf 'session log\\n' > codex.retry-001.log",
        'printf \'{"schemaVersion":1,"attemptId":"%s","retry":1,"startedAtEpoch":100,"endedAtEpoch":820,"durationSeconds":720,"timeoutSeconds":720,"timedOut":true,"stalled":false,"exitCode":143,"outcome":"timeout"}\\n\' "$AUTOSIM_INTERNAL_ATTEMPT_ID" > codex.retry-001.meta.json',
        "exit 0",
      ].join("\n"));
      const r = await run("round1-capped");
      expect(readFileSync(countFile, "utf8")).toBe("x");
      expect(repairPrompt("round1-capped")).toBe("");
      expect(r.candidate.runCode).toBe("");
      expect(r.candidate.preflightRepairs).toEqual([]);
      expect(r.candidate.providerRounds).toHaveLength(1);
      expect(r.candidate.notes).toContain("stopped the attempt at its cap of 720 s");
      expect(r.candidate.notes).not.toContain("workbench preflight failed after one repair");
    });

    it("skips repair when the framework times out round 1", async () => {
      const countFile = installTimedOrStalledAgent("round1-fw-timeout", "sleep 10");
      const r = await new AgentAnalysis({
        env: { PATH: `${binDir}:${process.env.PATH ?? ""}` },
        sandbox: false,
        timeoutMs: 4000,
        observationTools: true,
        loadObservationProfile: observationProfile,
      }).run({
        datasetId: "rotation", description: "synthetic rotation", agent: "round1-fw-timeout",
        bestSimulation: null, relatedSimulations: [], deadEnds: [], iteration: 0, language: "python",
      });
      expect(readFileSync(countFile, "utf8")).toBe("x");
      expect(repairPrompt("round1-fw-timeout")).toBe("");
      expect(r.candidate.runCode).toBe("");
      expect(r.candidate.preflightRepairs).toEqual([]);
      expect(r.candidate.providerRounds).toHaveLength(1);
      expect(r.candidate.executionProvenance?.timedOut).toBe(true);
      expect(r.candidate.notes).toMatch(/timed out/);
      expect(r.candidate.notes).not.toContain("workbench preflight failed after one repair");
    }, 15_000);

    it("still runs preflight repair when round 1 exits normally without writing a program", async () => {
      installAgent("missing-then-valid", {
        first: {},
        repair: { program: PROGRAM, proposal: withAttemptIds("extraKeys") },
      });
      const r = await run("missing-then-valid");
      expect(r.candidate.runCode.trimEnd()).toBe(PROGRAM.trimEnd());
      expect(r.candidate.preflightRepairs).toHaveLength(1);
      expect(repairPrompt("missing-then-valid")).toContain("## Workbench preflight correction (one bounded retry)");
    });
  });
});
