// The change kind of every attempt against its parent: a measurement, never a refusal.
import { beforeEach, describe, expect, it } from "vitest";
import { StubSelection } from "../iterationCalls.js";
import { KB } from "../../kb/store.js";
import { runIteration } from "../../loop/discovery.js";
import type { EvalClient } from "../../eval/client.js";
import type { AnalysisMethod } from "../method.js";
import type { TraceEvent } from "../../loop/types.js";
import { EvalResponse } from "../../protocol/evalProtocol.js";
import { attemptChangeKind } from "./changeGate.js";
import { explorationMetrics, fitEffectClass } from "./record.js";

const ROOT = [
  "import numpy as np",
  "PARAMS = {\"k\": 0.5}",
  "def rollout(w, s, dt, n, static_fields=None):",
  "    last = np.asarray(w)[-1] * PARAMS[\"k\"]",
  "    return np.repeat(last[None], n, 0)",
  "",
].join("\n");
const RETUNED = ROOT.replace("0.5", "0.7").replace("import numpy as np", "import numpy as np  # retuned");
const RESTRUCTURED = ROOT.replace(
  "    last = np.asarray(w)[-1] * PARAMS[\"k\"]",
  "    last = np.asarray(w)[-1] * PARAMS[\"k\"] + 0.1 * np.asarray(w)[-2]",
);

describe("attemptChangeKind", () => {
  it("classifies roots, retunes and restructurings", () => {
    expect(attemptChangeKind(null, ROOT, "python").kind).toBe("root");
    expect(attemptChangeKind(ROOT, ROOT + "\n# comment\n", "python").kind).toBe("identical");
    expect(attemptChangeKind(ROOT, RETUNED, "python").kind).toBe("parameter_only");
    expect(attemptChangeKind(ROOT, RESTRUCTURED, "python").kind).toBe("structural");
  });

  it("records a change confined to fit() as fit_only", () => {
    const parent = ROOT + "def fit(train):\n    return 'no-op'\n";
    const child = ROOT + "def fit(train):\n    PARAMS['k'] = 0.6\n    return 'k=0.6'\n";
    expect(attemptChangeKind(parent, child, "python").kind).toBe("fit_only");
  });
});

describe("fitEffectClass", () => {
  it("reads the lifecycle and the witness", () => {
    expect(fitEffectClass({ fitDefined: false })).toBe("none");
    expect(fitEffectClass({ fitDefined: true, fitExecuted: false })).toBe("not_run");
    expect(fitEffectClass({ fitDefined: true, fitExecuted: true, fitMutatedState: false })).toBe("inert");
    expect(fitEffectClass({ fitDefined: true, fitExecuted: true, fitMutatedState: true })).toBe("state_changed");
    expect(fitEffectClass({ fitDefined: true, fitExecuted: true, fitMutatedState: null })).toBe("unknown");
  });
});

// ── through the loop ─────────────────────────────────────────────────────────────────────────────

function client(): EvalClient & { calls: number } {
  const c = {
    calls: 0,
    async evaluate() {
      c.calls += 1;
      return EvalResponse.parse({
        ran: true, shapeOk: true, finite: true, rolloutHorizon: 16, valRmse: 0.1 + 0.01 * c.calls,
      });
    },
  };
  return c;
}

class Scripted implements AnalysisMethod {
  readonly name = "scripted";
  private calls = 0;
  constructor(private readonly programs: string[]) {}
  async run() {
    const code = this.programs[this.calls]!;
    this.calls += 1;
    return {
      candidate: { runCode: code, tags: ["v"], language: "python" as const, notes: "" },
      comparedSimulationIds: [], findings: "", parents: [], 
    };
  }
}

const params = (over: Record<string, unknown> = {}) => ({
  datasetId: "d1", agent: "a",
  iteration: 0, ...over,
});

describe("the change kind through the loop", () => {
  let kb: KB;
  beforeEach(() => { kb = new KB(":memory:"); kb.addDataset({ id: "d1", description: "d" }); });

  async function run() {
    const method = new Scripted([ROOT, RETUNED, RESTRUCTURED]);
    const evalClient = client();
    const traces: TraceEvent[] = [];
    const logs = [];
    for (let i = 0; i < 3; i++) {
      logs.push(await runIteration({ kb, evalClient, method, selector: new StubSelection() },
        params({ iteration: i, emitTrace: (e: TraceEvent) => traces.push(e) })));
    }
    return { evalClient, traces, logs };
  }

  it("records every kind and refuses nothing", async () => {
    const { traces, logs, evalClient } = await run();
    expect(traces.map((t) => t.exploration?.changeKind)).toEqual(["root", "parameter_only", "structural"]);
    expect(traces.every((t) => t.decision.admitted)).toBe(true);
    expect(evalClient.calls).toBe(3);
    const m = explorationMetrics(logs)!;
    expect(m.changeKinds.parameter_only).toBe(1);
    expect(kb.listExplorationMarks({ datasetId: "d1" }).map((r) => r.changeKind))
      .toEqual(["root", "parameter_only", "structural"]);
  });
});
