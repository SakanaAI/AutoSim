// A `julia-decoupled` verdict (a per-cell julia recurrence with no spatial coupling, such as an
// AR(2) that the Python AST cannot read) must reach the KB as codeGenuine=0, so the dynamics gate
// rejects it exactly like a python persistence carrier. `unknown-julia` stays UNSET (dp-only fallback).

import { describe, it, expect, beforeEach } from "vitest";
import { KB } from "../kb/store.js";
import { StubAnalysis } from "../analysis/stub.js";
import { runIteration } from "./discovery.js";
import type { EvalClient } from "../eval/client.js";
import { EvalResponse } from "../protocol/evalProtocol.js";

function evalWith(codeGenuineness: string): EvalClient {
  return {
    async evaluate() {
      return EvalResponse.parse({
        ran: true, shapeOk: true, finite: true, valRmse: 0.05, rolloutHorizon: 16, codeGenuineness,
      });
    },
  };
}

describe("julia-decoupled genuineness → codeGenuine=0", () => {
  let kb: KB;
  beforeEach(() => { kb = new KB(":memory:"); kb.addDataset({ id: "d1", description: "waves" }); });

  const run = async (codeGenuineness: string) => {
    const log = await runIteration(
      { kb, evalClient: evalWith(codeGenuineness), method: new StubAnalysis() },
      { datasetId: "d1", agent: "a", iteration: 0 },
    );
    return kb.getSimulation(log.simulationId)!.metrics.codeGenuine;
  };

  it("persists codeGenuine=0 for a decoupled julia candidate", async () => {
    expect(await run("julia-decoupled")).toBe(0);
  });

  it("leaves codeGenuine UNSET for undecidable julia (dp-only fallback, unchanged)", async () => {
    expect(await run("unknown-julia")).toBeUndefined();
  });

  it("still sets codeGenuine=0 for python persistence and 1 for genuine", async () => {
    expect(await run("persistence")).toBe(0);
    expect(await run("genuine")).toBe(1);
  });
});
