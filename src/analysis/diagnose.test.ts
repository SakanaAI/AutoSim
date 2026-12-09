import { describe, it, expect } from "vitest";

import { EvalResponse } from "../protocol/evalProtocol.js";
import { diagnoseDirection } from "./diagnose.js";

// Minimal EvalResponse fixture (all fields default to null / the finite-runnable case).
const ev = (o: Record<string, unknown>) =>
  EvalResponse.parse({ ran: true, shapeOk: true, finite: true, ...o });

describe("diagnoseDirection (heuristic)", () => {
  it("frozen field → frozen / add_component (a static v0 is a base, not abandonment)", () => {
    expect(diagnoseDirection(ev({ valDynamicsPenalty: 0.95 }))).toEqual({
      failureMode: "frozen",
      recommendedOperator: "add_component",
    });
    // also caught by a below-floor amplitude ratio
    expect(diagnoseDirection(ev({ valDynamicsPenalty: null, tempVarRatioMin: 0.1 }))).toEqual({
      failureMode: "frozen",
      recommendedOperator: "add_component",
    });
    // a frozen node with NO solver still gets add_component even when code is present (genuinely
    // under-built — the negative control that keeps remove_component conservative).
    expect(diagnoseDirection(ev({ valDynamicsPenalty: 0.95 }), "def rollout(w,s,dt,n):\n return w").recommendedOperator)
      .toBe("add_component");
  });

  it("frozen field that ALREADY wraps a real solver → remove_component (strip the suppressor, not add)", () => {
    // A node that froze DESPITE a solver has an over-damping/decay/replay component suppressing the
    // dynamics (for example a fitted decay): deleting it is the right move, and add_component would
    // point the wrong way.
    const withSolver = "import scipy\ndef rollout(w,s,dt,n):\n    sol = solve_ivp(f, (0,dt), w)\n    return sol.y";
    expect(diagnoseDirection(ev({ valDynamicsPenalty: 0.95 }), withSolver)).toEqual({
      failureMode: "frozen",
      recommendedOperator: "remove_component",
    });
    // also fires via the amplitude-ratio freeze path when a recipe is present
    expect(diagnoseDirection(ev({ valDynamicsPenalty: null, tempVarRatioMin: 0.1 }), withSolver).recommendedOperator)
      .toBe("remove_component");
  });

  it("blow-up → blowup / tune, NOT abandon (guard C1: rein in a real solver)", () => {
    // non-finite rollout
    expect(diagnoseDirection(ev({ finite: false, valDynamicsPenalty: 0.3 }))).toEqual({
      failureMode: "blowup",
      recommendedOperator: "tune",
    });
    // unstable growth
    expect(
      diagnoseDirection(ev({ valDynamicsPenalty: 0.3, errorTrace: { stability: 42 } })),
    ).toEqual({ failureMode: "blowup", recommendedOperator: "tune" });
    // diverged by terminal horizon
    expect(diagnoseDirection(ev({ valDynamicsPenalty: 0.3, terminalDivergedFrac: 0.8 }))).toEqual({
      failureMode: "blowup",
      recommendedOperator: "tune",
    });
  });

  // With a python-only vocabulary, guard C1 runs INVERTED for julia: every token is a Python library
  // or a SciPy method name, so a julia candidate wrapping a real solver reads as hand-rolled. A
  // blown-up WaterLily sim is told to abandon and rewrite; a frozen one is told to add more rather
  // than remove the suppressor. The pair below is one candidate per language wrapping a real solver;
  // they must agree.
  it("guard C1 reads a real solver in BOTH languages", () => {
    const python = [
      "from scipy.integrate import solve_ivp",
      "def rollout(w, s, dt, n):",
      "    return solve_ivp(f, (0, dt * n), w.ravel()).y",
    ].join("\n");
    const julia = [
      "using WaterLily",
      "function rollout(w, s, dt, n)",
      "    sim = Simulation((64, 64), (1.0, 0.0), 64; ν = 0.001, body = AutoBody(sdf))",
      "    for _ in 1:n",
      "        sim_step!(sim)",
      "    end",
      "    return w",
      "end",
    ].join("\n");
    for (const [lang, code] of [["python", python], ["julia", julia]] as const) {
      expect(diagnoseDirection(ev({ finite: false }), code), `${lang} blowup`).toEqual({
        failureMode: "blowup",
        recommendedOperator: "tune",
      });
      expect(diagnoseDirection(ev({ valDynamicsPenalty: 0.95 }), code).recommendedOperator, `${lang} frozen`)
        .toBe("remove_component");
    }
  });

  it("the julia vocabulary is anchored to code, not to prose that names a solver", () => {
    // Python candidates can NAME a julia package without using one: "adapted from the WaterLily.jl
    // reference recipe" in a header comment, or the "Krylov subspace" of a Takens/HAVOK embedding.
    // A bare-token vocabulary reclassifies every one of them as a solver wrap. Package names count only in a
    // using/import line or a qualified access; everything else counts only as a CALL.
    const prose = [
      "# Adapted from a WaterLily.jl NACA-wing recipe (AutoBody signed distance),",
      "# re-derived here as an explicit stencil. Time-delay embedding enriches the Krylov subspace.",
      "import numpy as np",
      "def rollout(w, s, dt, n):",
      "    return w + dt * np.gradient(w, axis=0)",
    ].join("\n");
    expect(diagnoseDirection(ev({ finite: false }), prose).recommendedOperator).toBe("rewrite");

    // A hand-rolled JULIA stencil is likewise not a recipe — the negative control that keeps the
    // rewrite branch reachable for julia at all.
    const handRolledJulia = [
      "function rollout(w, s, dt, n)",
      "    for _ in 1:n",
      "        w = w .+ dt .* circshift(w, 1)",
      "    end",
      "    return w",
      "end",
    ].join("\n");
    expect(diagnoseDirection(ev({ finite: false }), handRolledJulia).recommendedOperator).toBe("rewrite");
    expect(diagnoseDirection(ev({ valDynamicsPenalty: 0.95 }), handRolledJulia).recommendedOperator)
      .toBe("add_component");
  });

  it("blow-up guard C1 is recipe-aware: real solver → tune, hand-rolled → rewrite", () => {
    const solver = "from scipy.integrate import solve_ivp\ndef rollout(*a): solve_ivp(...)";
    const handRolled = "import numpy as np\ndef rollout(w, s, dt, n):\n    return w + dt*np.gradient(w)";
    expect(diagnoseDirection(ev({ finite: false }), solver)).toEqual({
      failureMode: "blowup",
      recommendedOperator: "tune",
    });
    expect(diagnoseDirection(ev({ finite: false }), handRolled)).toEqual({
      failureMode: "blowup",
      recommendedOperator: "rewrite",
    });
    // no code → conservative tune (don't abandon a possible solver)
    expect(diagnoseDirection(ev({ finite: false }))).toEqual({
      failureMode: "blowup",
      recommendedOperator: "tune",
    });
  });

  it("blow-up takes precedence over a co-occurring frozen amplitude", () => {
    // a frozen amplitude (tvrMin low) AND unstable growth → blowup wins
    expect(
      diagnoseDirection(ev({ tempVarRatioMin: 0.1, errorTrace: { stability: 42 } })),
    ).toEqual({ failureMode: "blowup", recommendedOperator: "tune" });
  });

  it("evolving + finite + stable → on_track / add_component (keep complexifying)", () => {
    expect(
      diagnoseDirection(ev({ valDynamicsPenalty: 0.2, tempVarRatioMin: 1.0 })),
    ).toEqual({ failureMode: "on_track", recommendedOperator: "add_component" });
  });

  it("non-runnable → rewrite (not a developable direction as-is)", () => {
    expect(diagnoseDirection(ev({ ran: false, shapeOk: false, finite: false }))).toEqual({
      failureMode: "unknown",
      recommendedOperator: "rewrite",
    });
  });

  it("no informative facet → unknown (left for the judgment layer)", () => {
    expect(diagnoseDirection(ev({ valDynamicsPenalty: null }))).toEqual({
      failureMode: "unknown",
      recommendedOperator: "unknown",
    });
    // When penalties.dynamics is off, dynamics penalty and tempVarRatioMin are cleared:
    // finite stable candidates leave failureMode unknown instead of stamping frozen, while
    // genuine blow-ups (non-finite or stability > 5) are still caught.
    expect(diagnoseDirection(ev({ valDynamicsPenalty: null, tempVarRatioMin: null }))).toEqual({
      failureMode: "unknown",
      recommendedOperator: "unknown",
    });
    expect(diagnoseDirection(ev({ valDynamicsPenalty: null, tempVarRatioMin: null, errorTrace: { stability: 12 } }))).toEqual({
      failureMode: "blowup",
      recommendedOperator: "tune",
    });
  });
});
