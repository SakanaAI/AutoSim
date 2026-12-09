import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { describe, expect, it } from "vitest";

import type { AnalysisMethod } from "../analysis/method.js";
import { packCapabilityDirectory } from "../analysis/capabilityBundle.js";
import type { EvalClient } from "../eval/client.js";
import { KB } from "../kb/store.js";
import { EvalResponse, type EvalRequest } from "../protocol/evalProtocol.js";
import {
  runIteration,
  scoreHeldOutTest,
} from "./discovery.js";
import type { TraceEvent } from "./types.js";

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "..", "..");
const FIXTURE = resolve(ROOT, "src", "fixtures", "capabilities", "rotation_python");

describe("capability pass-through across evaluation roles", () => {
  it("keeps the exact bundle for the selection, confirmation and held-out roles", async () => {
    const capabilityBundle = packCapabilityDirectory(FIXTURE);
    const runCode = readFileSync(resolve(FIXTURE, "source", "simulation.py"), "utf8");
    const method: AnalysisMethod = {
      name: "capability-fixture",
      async run() {
        return {
          candidate: {
            tags: ["capability"],
            runCode,
            language: "python",
            capabilityBundle,
          },
          comparedSimulationIds: [],
          findings: "hermetic capability",
          parents: [],
        };
      },
    };
    const requests: EvalRequest[] = [];
    const evalClient: EvalClient = {
      async evaluate(request) {
        requests.push(request);
        return EvalResponse.parse({
          ran: true,
          shapeOk: true,
          finite: true,
          valRmse: 0.01,
          testRmse: 0.02,
          rolloutHorizon: request.rolloutHorizon ?? 4,
        });
      },
    };
    const traces: TraceEvent[] = [];
    const kb = new KB(":memory:");
    kb.addDataset({ id: "rotation", description: "synthetic rotation" });
    const log = await runIteration({ kb, evalClient, method }, {
      datasetId: "rotation",
      agent: "fixture",
      iteration: 0,
      confirmSeeds: 1,
      emitTrace: (event) => traces.push(event),
    });
    expect(log.admitted).toBe(true);
    expect(kb.getSimulation(log.simulationId)?.capabilityBundle).toEqual(capabilityBundle);
    expect(traces[0]?.candidate.capabilityHash).toBe(capabilityBundle.capabilityHash);
    expect(traces[0]?.candidate.capabilityInstanceHash).toBe(capabilityBundle.instanceHash);

    // There is no RE-SCORE role: re-scoring fires only when the window advances, and a pinned
    // horizon never advances. The remaining roles — selection,
    // confirmation, held-out test — must still carry the exact bundle.
    await scoreHeldOutTest(kb, evalClient, "rotation");
    expect(requests.length).toBeGreaterThanOrEqual(3);
    expect(requests.some((request) => request.splits?.includes("test"))).toBe(true);
    expect(requests.every(
      (request) => request.capabilityBundle?.capabilityHash === capabilityBundle.capabilityHash
        && request.capabilityBundle.instanceHash === capabilityBundle.instanceHash,
    )).toBe(true);
    kb.close();
  });
});
