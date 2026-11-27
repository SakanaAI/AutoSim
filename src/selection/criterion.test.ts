import { describe, it, expect } from "vitest";
import { McTier } from "../protocol/records.js";
import {
  evaluateMc, tierLabel, satisfiedTier, AMP_BAND, ADMISSION_TIER,
} from "./criterion.js";
import { EvalResponse } from "../protocol/evalProtocol.js";

const ev = (o: Partial<{ ran: boolean; shapeOk: boolean; finite: boolean; valRmse: number | null }>) =>
  EvalResponse.parse({ ran: true, shapeOk: true, finite: true, valRmse: null, ...o });

describe("minimal condition", () => {
  it("admits at the tier execution: run + correct shape (MC-0)", () => {
    expect(ADMISSION_TIER).toBe("execution");
    expect(evaluateMc(ev({ ran: true, shapeOk: true, finite: false }))).toEqual({ admit: true, tier: "execution" });
    expect(evaluateMc(ev({ ran: false, shapeOk: false })).admit).toBe(false);
    expect(evaluateMc(ev({ ran: true, shapeOk: false })).admit).toBe(false);
    expect(evaluateMc(ev({ finite: true })).admit).toBe(true);
  });

  it("records the error-bounded tier for val_rmse under the sanity limit and bounded diagnostics", () => {
    expect(satisfiedTier(ev({ valRmse: 1e4 }))).toBe("error");
    expect(satisfiedTier(ev({ valRmse: 1e6 }))).toBe("mc1_finite");
    expect(satisfiedTier(ev({ valRmse: null }))).toBe("mc1_finite");
    const unstable = EvalResponse.parse({
      ran: true, shapeOk: true, finite: true, valRmse: 1,
      errorTrace: { stability: 1e4 },
    });
    const drifting = EvalResponse.parse({
      ran: true, shapeOk: true, finite: true, valRmse: 1,
      errorTrace: { conservation: { mass: 1e6 } },
    });
    expect(satisfiedTier(unstable)).toBe("mc1_finite");
    expect(satisfiedTier(drifting)).toBe("mc1_finite");
  });

  it("reports the highest tier actually satisfied", () => {
    expect(satisfiedTier(ev({ ran: false }))).toBe("none");
    expect(satisfiedTier(ev({ finite: false }))).toBe("execution");
    expect(satisfiedTier(ev({ finite: true }))).toBe("mc1_finite");
    expect(satisfiedTier(ev({ valRmse: 10 }))).toBe("error");
  });

  it("caps a near-frozen / under-dynamic sim at execution (temporal-amplitude gate)", () => {
    // finite + low RMSE but barely evolves: the frozen cheat. Capped at execution, not admitted.
    expect(satisfiedTier(ev({ finite: true, valRmse: 0.02, tempVarRatioMin: 0.03 }))).toBe("execution");
    // a partial freeze (one field frozen) still trips the per-field MIN.
    expect(satisfiedTier(ev({ finite: true, valRmse: 0.02, tempVarRatioMin: 0.49 }))).toBe("execution");
    // unstable / over-energetic (> 2.5) also capped.
    expect(satisfiedTier(ev({ finite: true, valRmse: 0.02, tempVarRatioMin: 3.0 }))).toBe("execution");
    // a genuinely evolving sim (~1) passes the gate.
    expect(satisfiedTier(ev({ finite: true, tempVarRatioMin: 1.0 }))).toBe("mc1_finite");
    // null (facet absent, e.g. legacy eval) does not gate — backward compatible.
    expect(satisfiedTier(ev({ finite: true, tempVarRatioMin: null }))).toBe("mc1_finite");
  });

});

// ── `error` is the ERROR-BOUNDED tier — a PASS, not a failure ────────────────────────────────────
// `admitted (error)` reads as a contradiction. The stored VALUE must stay `error` — it lives in `simulations.mcTier` and in every written bundle's trace — so
// only the human-facing prose moves.
describe("tier labels", () => {
  it("renders `error` as error_bounded, so an admission never reads as a failure", () => {
    expect(tierLabel("error")).toBe("error_bounded");
    expect(tierLabel("error")).not.toBe("error");
    expect(`admitted (${tierLabel("error")})`).toBe("admitted (error_bounded)");
  });

  it("leaves every other tier name untouched", () => {
    for (const t of ["none", "execution"] as const) {
      expect(tierLabel(t)).toBe(t);
    }
  });

  // `mc1_finite` names a CONJUNCTION (finite rollout AND in-band temporal amplitude), but reads as
  // "finite is sufficient", so zero admissions on a finite, low-RMSE population can be misread as a
  // framework fault.
  it("renders `mc1_finite` as finite_in_band, naming the conjunction it actually is", () => {
    expect(tierLabel("mc1_finite")).toBe("finite_in_band");
    expect(tierLabel("mc1_finite")).not.toBe("mc1_finite");
    expect(`rejected (${tierLabel("execution")})`).toBe("rejected (execution)");
  });

  it("records the stored tier values on the simulation", () => {
    expect(McTier.options).toEqual(["none", "execution", "mc1_finite", "error"]);
    expect(satisfiedTier(ev({ finite: true }))).toBe("mc1_finite");
    expect(satisfiedTier(ev({ valRmse: 1.0 }))).toBe("error");
  });
});

// ── The SELECTION-horizon amplitude band ─────────────────────────────────────────────────────────
describe("selection-horizon amplitude band", () => {
  const frozen = { finite: true, valRmse: 0.02, tempVarRatioMin: 0.2 };
  const excess = { finite: true, valRmse: 0.02, tempVarRatioMin: 2.9 };

  it("is [0.5, 2.5], inclusive at both bounds", () => {
    expect(AMP_BAND).toEqual({ lo: 0.5, hi: 2.5 });
    expect(satisfiedTier(ev({ ...frozen, tempVarRatioMin: 0.49 }))).toBe("execution");
    expect(satisfiedTier(ev({ ...frozen, tempVarRatioMin: 0.5 }))).toBe("error");
    expect(satisfiedTier(ev({ ...excess, tempVarRatioMin: 2.5 }))).toBe("error");
    expect(satisfiedTier(ev({ ...excess, tempVarRatioMin: 2.51 }))).toBe("execution");
  });

  it("caps an out-of-band candidate at execution, which still admits", () => {
    expect(satisfiedTier(ev(frozen))).toBe("execution");
    expect(satisfiedTier(ev(excess))).toBe("execution");
    expect(evaluateMc(ev(frozen)).admit).toBe(true);
  });

  it("a null facet never gates", () => {
    expect(satisfiedTier(ev({ finite: true, tempVarRatioMin: null }))).toBe("mc1_finite");
  });
});
