import { describe, it, expect } from "vitest";
import {
  DYNAMICS_GATE_DEFAULT_TAU,
  gateRejection,
  passesDynamicsGate,
  selectGated,
  type GateCandidate,
} from "./dynamicsGate.js";

const TAU = DYNAMICS_GATE_DEFAULT_TAU; // 0.95

describe("passesDynamicsGate", () => {
  it("passes a moving carrier below tau", () => {
    expect(passesDynamicsGate(0.3, TAU)).toBe(true);   // genuine solvers are dp≤0.45 → well inside 0.7
    expect(passesDynamicsGate(0.69, TAU)).toBe(true);  // just under the default 0.7
    expect(passesDynamicsGate(0.897, TAU)).toBe(false); // the 5-10%-motion soft shoulder is now excluded
  });

  it("the exactly-1.0000 frozen carrier never passes (the whole point)", () => {
    expect(passesDynamicsGate(1.0, TAU)).toBe(false);
  });

  it("tau is a strict upper bound — a penalty EQUAL to tau does not pass", () => {
    expect(passesDynamicsGate(0.95, 0.95)).toBe(false);
    expect(passesDynamicsGate(0.95, 0.951)).toBe(true);
  });

  it("null / undefined / non-finite penalty = unknown motion → does NOT pass", () => {
    expect(passesDynamicsGate(null, TAU)).toBe(false);
    expect(passesDynamicsGate(undefined, TAU)).toBe(false);
    expect(passesDynamicsGate(NaN, TAU)).toBe(false);
    expect(passesDynamicsGate(Infinity, TAU)).toBe(false);
  });

  it("bare tau still works (back-compat, lower-open)", () => {
    expect(passesDynamicsGate(0.3, 0.95)).toBe(true);
    expect(passesDynamicsGate(-5, 0.95)).toBe(true); // no lower bound
  });
});

describe("selectGated", () => {
  const cfg = { tau: TAU };

  it("names each rejected candidate with a lower score than the pick, lowest score first", () => {
    const cands: GateCandidate[] = [
      { score: 0.02, dynamicsPenalty: 1.0 },                 // frozen
      { score: 0.01, dynamicsPenalty: 0.2, codeGenuine: 0 }, // a code copy that moves
      { score: 0.05, dynamicsPenalty: 0.3 },                 // the pick
      { score: 0.09, dynamicsPenalty: null },                // rejected, but scores worse than the pick
    ];
    const r = selectGated(cands, cfg)!;
    expect(r.index).toBe(2);
    expect(r.skipped.map((s) => s.index)).toEqual([1, 0]);
    expect(r.skipped[0]!.reason).toBe(gateRejection(cands[1]!, cfg));
    expect(gateRejection(cands[2]!, cfg)).toBeNull();
    expect(gateRejection(cands[3]!, cfg)).toMatch(/unknown/);
  });

  it("the fallback (nothing passes) skips nothing", () => {
    expect(selectGated([{ score: 0.1, dynamicsPenalty: 1.0 }], cfg)!.skipped).toEqual([]);
  });

  it("returns null for an empty candidate set", () => {
    expect(selectGated([], cfg)).toBeNull();
  });

  it("prefers a MOVING carrier over a lower-score frozen one (the objective fix)", () => {
    // frozen persistence: best score (0.041) but dynamicsPenalty exactly 1.0.
    // genuine solver: worse score (0.10) but it evolves (0.3). The gate picks the solver.
    const cands: GateCandidate[] = [
      { score: 0.041, dynamicsPenalty: 1.0 }, // frozen — index 0
      { score: 0.10, dynamicsPenalty: 0.3 },  // moving — index 1
    ];
    const r = selectGated(cands, cfg)!;
    expect(r.index).toBe(1);
    expect(r.gateBound).toBe(true);
  });

  it("breaks ties among passing carriers by min score", () => {
    const cands: GateCandidate[] = [
      { score: 0.08, dynamicsPenalty: 0.5 },  // moving, worse score
      { score: 0.05, dynamicsPenalty: 0.4 },  // moving, best score — index 1
      { score: 0.01, dynamicsPenalty: 1.0 },  // frozen (excluded despite best score)
    ];
    const r = selectGated(cands, cfg)!;
    expect(r.index).toBe(1);
    expect(r.gateBound).toBe(true);
  });

  it("all-frozen → falls back to the ungated argmin with gateBound=false (frozen-carrier trap)", () => {
    const cands: GateCandidate[] = [
      { score: 0.04, dynamicsPenalty: 1.0 }, // best score — the fallback pick, index 0
      { score: 0.09, dynamicsPenalty: 1.0 },
    ];
    const r = selectGated(cands, cfg)!;
    expect(r.index).toBe(0);
    expect(r.gateBound).toBe(false);
  });

  it("all null-penalty → no candidate passes → ungated fallback (gateBound=false)", () => {
    const cands: GateCandidate[] = [
      { score: 0.09, dynamicsPenalty: null },
      { score: 0.03, dynamicsPenalty: null }, // best score — index 1
    ];
    const r = selectGated(cands, cfg)!;
    expect(r.index).toBe(1);
    expect(r.gateBound).toBe(false);
  });

  it("the code-genuineness rule rejects a MOVING code-copy, keeps the genuine mover", () => {
    const cfg = { tau: TAU };
    const cands: GateCandidate[] = [
      { score: 0.02, dynamicsPenalty: 0.3, codeGenuine: 0 },  // MOVES but code is a copy → rejected
      { score: 0.06, dynamicsPenalty: 0.4, codeGenuine: 1 },  // genuine mover — index 1
    ];
    const r = selectGated(cands, cfg)!;
    expect(r.index).toBe(1);
    expect(r.gateBound).toBe(true);
  });

  it("unknown code (null = source not read) falls back to the motion gate alone", () => {
    const cfg = { tau: TAU };
    const cands: GateCandidate[] = [
      { score: 0.02, dynamicsPenalty: 0.3, codeGenuine: null }, // julia mover — passes on dp alone
      { score: 0.09, dynamicsPenalty: 1.0, codeGenuine: 0 },
    ];
    const r = selectGated(cands, cfg)!;
    expect(r.index).toBe(0);
    expect(r.gateBound).toBe(true);
  });

  it("a single passing carrier is selected and binds the gate", () => {
    const cands: GateCandidate[] = [
      { score: 0.02, dynamicsPenalty: 1.0 }, // frozen
      { score: 0.06, dynamicsPenalty: 0.5 }, // the only mover (dp<0.7) — index 1
      { score: 0.03, dynamicsPenalty: null },
    ];
    const r = selectGated(cands, cfg)!;
    expect(r.index).toBe(1);
    expect(r.gateBound).toBe(true);
  });
});
