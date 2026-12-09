import { describe, expect, it } from "vitest";
import type { z } from "zod";
import {
  assessExpectedChanges,
  describeProposalRejection,
  EvidenceProposal,
  exampleProposal,
  matchDirection,
  normalizeProposal,
  PROPOSAL_FIELDS,
  proposalFieldForm,
  proposalNormalized,
  proposalProblems,
  proposalRepairText,
  validateProposalEvidence,
} from "./proposalProtocol.js";

describe("evidence proposal", () => {
  const proposal = {
    parentSimulationIds: ["cylinder-s001"],
    observationIds: ["cylinder-o-data", "cylinder-o-residual"],
    hypothesis: "The wake cadence is slower than the measured training cadence.",
    change: "Increase only the stored-frame advance.",
    expectedChanges: {
      valShedFreqPred: "increase",
      valPressureGradientRelativeError: "decrease",
    },
  } as const;

  it("accepts only observations exposed to this attempt and the exact declared parent", () => {
    expect(validateProposalEvidence(proposal, {
      exposedObservationIds: ["cylinder-o-data", "cylinder-o-residual"],
      selectedParentIds: ["cylinder-s001"],
    })).toEqual(proposal);
    expect(() => validateProposalEvidence(proposal, {
      exposedObservationIds: ["cylinder-o-data"],
      selectedParentIds: ["cylinder-s001"],
    })).toThrow(/not exposed/);
    expect(() => validateProposalEvidence(proposal, {
      exposedObservationIds: proposal.observationIds,
      selectedParentIds: ["cylinder-s002"],
    })).toThrow(/exactly match/);
  });

  it("rejects held-out metric predictions before evaluation", () => {
    expect(() => validateProposalEvidence({
      ...proposal,
      expectedChanges: { testRmse: "decrease" },
    }, {
      exposedObservationIds: proposal.observationIds,
      selectedParentIds: proposal.parentSimulationIds,
    })).toThrow(/held-out/);
  });

  it("labels signed parent-to-child predictions without ranking candidates", () => {
    const result = assessExpectedChanges({
      rate: "increase",
      pressure: "decrease",
      cadenceRatio: "toward_1",
      leakage: "unchanged",
      absent: "increase",
    }, {
      rate: 0.2, pressure: 2, cadenceRatio: 0.3, leakage: 0,
    }, {
      rate: 0.4, pressure: 1.5, cadenceRatio: 0.8, leakage: 0, absent: 2,
    });
    expect(result.rate.status).toBe("supported");
    expect(result.pressure.status).toBe("supported");
    expect(result.cadenceRatio.status).toBe("supported");
    expect(result.leakage.status).toBe("supported");
    expect(result.absent.status).toBe("unmeasured");
  });
});

describe("proposal.json normalization before validation", () => {
  const valid = {
    parentSimulationIds: ["cylinder-s001"],
    observationIds: ["cylinder-o-data"],
    hypothesis: "The wake cadence is slower than the measured training cadence.",
    change: "Increase only the stored-frame advance.",
    expectedChanges: { valShedFreqPred: "increase", valRmse: "decrease" },
  };
  const evidence = { exposedObservationIds: ["cylinder-o-data"], selectedParentIds: ["cylinder-s001"] };

  it("returns a file that matches the schema unchanged, with the same key order", () => {
    const { value, normalization } = normalizeProposal(valid);
    expect(value).toEqual(valid);
    expect(Object.keys(value as object)).toEqual(Object.keys(valid));
    expect(Object.keys((value as typeof valid).expectedChanges)).toEqual(Object.keys(valid.expectedChanges));
    expect(normalization).toEqual({ droppedKeys: [], directions: [] });
    expect(proposalNormalized(normalization)).toBe(false);
    expect(validateProposalEvidence(value, evidence)).toEqual(validateProposalEvidence(valid, evidence));
  });

  it("drops keys the schema does not define and adds nothing for a missing field", () => {
    const { value, normalization } = normalizeProposal({
      schema: "autosim.proposal/v1", datasetId: "cylinder", ...valid, findings: "text", fitFindings: "text",
    });
    expect(value).toEqual(valid);
    expect(normalization.droppedKeys).toEqual(["schema", "datasetId", "findings", "fitFindings"]);
    const { hypothesis: _omitted, ...withoutHypothesis } = valid;
    const missing = normalizeProposal({ ...withoutHypothesis, rationale: "text" });
    expect(missing.value).toEqual(withoutHypothesis);
    expect(() => validateProposalEvidence(missing.value, evidence)).toThrow(/hypothesis/);
  });

  it("leaves a value that is not an object to the schema", () => {
    expect(normalizeProposal([valid]).value).toEqual([valid]);
    expect(normalizeProposal(null).value).toBeNull();
  });

  it("reads a direction only when one direction matches", () => {
    const cases: Array<[string, string | null]> = [
      ["Decrease ", "decrease"], ["INCREASE", "increase"], ["toward 1", "toward_1"], ["Towards-1", "toward_1"],
      ["decreases", "decrease"], ["increasing", "increase"], ["unchanging", "unchanged"], ["dec", "decrease"],
      ["unch", "unchanged"], ["decrease: the wavelength error falls", "decrease"],
      ["Unchanged, the coupling is already matched.", "unchanged"],
      ["Should remain small by preserving the observed periodic filament scale.", null],
      ["Retains the band pattern while allowing local evolution near its ends.", null],
      ["May improve over persistence by representing the slow reaction-diffusion evolution.", null],
      ["increase or decrease", null], ["unchanged (no decrease)", null], ["un", null], ["", null], ["lower", null],
    ];
    for (const [input, expected] of cases) expect([input, matchDirection(input)]).toEqual([input, expected]);
  });

  it("records each direction it read and keeps prose that names none", () => {
    const { value, normalization } = normalizeProposal({
      ...valid,
      expectedChanges: { valRmse: "Decrease", valGoalWavelengthError: "Should remain small.", valShedFreqPred: "increase" },
    });
    expect((value as typeof valid).expectedChanges).toEqual({
      valRmse: "decrease", valGoalWavelengthError: "Should remain small.", valShedFreqPred: "increase",
    });
    expect(normalization.directions).toEqual([{ metric: "valRmse", from: "Decrease", to: "decrease" }]);
  });

  it("still rejects a held-out metric after normalization", () => {
    const { value } = normalizeProposal({ ...valid, expectedChanges: { testRmse: "Decrease" } });
    expect(() => validateProposalEvidence(value, evidence)).toThrow(/held-out/);
  });
});

describe("proposal.json repair message", () => {
  it("names each failing field with the form read from the schema", () => {
    const parsed = EvidenceProposal.safeParse({
      parentSimulationIds: [],
      observationIds: ["d-o-1"],
      change: "Add the reaction terms.",
      expectedChanges: { valGoalWavelengthError: "Should remain small by preserving the observed scale." },
    });
    expect(parsed.success).toBe(false);
    const problems = proposalProblems((parsed as { error: z.ZodError }).error);
    expect(problems.map((p) => [p.field, p.problem])).toEqual([
      ["hypothesis", "missing"],
      ["expectedChanges.valGoalWavelengthError", "is \"Should remain small by preserving the observed scale.\""],
    ]);
    expect(problems[0]!.expected).toBe("a string of 12 to 1200 characters: one falsifiable sentence about the data");
    expect(problems[1]!.expected).toBe('one of "increase", "decrease", "toward_1", "unchanged"');
    expect(proposalFieldForm("observationIds")).toMatch(/^a list of 1 to 12 id strings/);
    expect(proposalFieldForm("parentSimulationIds")).toMatch(/^a list of 0 or 1 id strings/);
    expect(proposalFieldForm("expectedChanges")).toMatch(/^an object of 1 to 12 entries/);
    expect(proposalFieldForm("(file)")).toContain("`hypothesis`");
  });

  it("turns a schema error into one line per field and keeps an evidence error's message", () => {
    const schema = describeProposalRejection(
      (EvidenceProposal.safeParse({ observationIds: [] }) as { error: z.ZodError }).error,
    );
    expect(schema.message).toMatch(/^invalid proposal\.json: `parentSimulationIds` missing; /);
    let evidenceError: unknown;
    try {
      validateProposalEvidence({
        parentSimulationIds: [], observationIds: ["d-o-x"], hypothesis: "The field rotates at a fixed rate.",
        change: "Rotate the last frame.", expectedChanges: { valRmse: "decrease" },
      }, { exposedObservationIds: ["d-o-1"], selectedParentIds: [] });
    } catch (error) { evidenceError = error; }
    const evidence = describeProposalRejection(evidenceError);
    expect(evidence.message).toBe("proposal cites observation(s) not exposed to this attempt: d-o-x");
    expect(evidence.problems).toEqual([expect.objectContaining({ field: "observationIds" })]);
  });

  it("builds a minimal example from the schema that passes it, for a root and for a child", () => {
    for (const ctx of [
      { observationIds: ["d-o-1", "d-o-2", "d-o-3"], parentIds: [] },
      { observationIds: ["d-o-1"], parentIds: ["d-s001"] },
      { observationIds: [], parentIds: [] },
    ]) {
      const example = exampleProposal(ctx);
      expect(example).not.toBeNull();
      expect(Object.keys(example!)).toEqual(PROPOSAL_FIELDS);
      expect(EvidenceProposal.safeParse(example).success).toBe(true);
      if (ctx.observationIds.length) {
        expect(validateProposalEvidence(example, {
          exposedObservationIds: ctx.observationIds, selectedParentIds: ctx.parentIds,
        })).toMatchObject({ observationIds: [ctx.observationIds[0]], parentSimulationIds: ctx.parentIds });
      }
    }
  });

  it("renders the fields, the removed keys and the example", () => {
    const text = proposalRepairText({
      problems: [{ field: "hypothesis", problem: "missing", expected: proposalFieldForm("hypothesis") }],
      droppedKeys: ["schema", "findings"],
      example: exampleProposal({ observationIds: ["d-o-1"], parentIds: [] }),
    });
    expect(text).toContain("### `proposal.json`");
    expect(text).toContain("- `hypothesis` missing. Expected: a string of 12 to 1200 characters");
    expect(text).toContain("removed the keys the contract does not define (`schema`, `findings`)");
    const json = text.slice(text.indexOf("```json") + 7, text.lastIndexOf("```"));
    expect(EvidenceProposal.safeParse(JSON.parse(json)).success).toBe(true);
  });
});
