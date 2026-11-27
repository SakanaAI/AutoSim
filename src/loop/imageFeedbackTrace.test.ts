// The loop half of image-feedback observability: whatever the analysis layer measured about staged
// images must reach the attempt's OWN trace event, because the bundle is the only place a later
// reader can ask "was the image ever opened?" — and before this it could not answer in either
// direction.

import { describe, it, expect } from "vitest";

import { KB } from "../kb/store.js";
import { StubEvalClient } from "../eval/stub.js";
import { runDiscovery } from "./discovery.js";
import { RunSpec } from "../protocol/runspec.js";
import type { AnalysisContext, AnalysisMethod, AnalysisResult } from "../analysis/method.js";
import type { ImageFeedback } from "../analysis/imageFeedback.js";
import type { TraceEvent } from "./types.js";

const OBS = "dataset_observation.png";
const RES = "candidate_residual.png";

/** Emits a fixed `imageFeedback` (or none), standing in for the agent path that measures it. */
class ImageAnalysis implements AnalysisMethod {
  readonly name = "image";
  constructor(private readonly feedback?: ImageFeedback) {}
  async run(_ctx: AnalysisContext): Promise<AnalysisResult> {
    return {
      candidate: {
        tags: ["agent"], runCode: "# candidate\n", language: "python",
        ...(this.feedback ? { imageFeedback: this.feedback } : {}),
      },
      comparedSimulationIds: [], findings: "", parents: [], 
    };
  }
}

async function run(feedback?: ImageFeedback) {
  const kb = new KB(":memory:");
  const trace: TraceEvent[] = [];
  await runDiscovery(
    { kb, evalClient: new StubEvalClient(), method: new ImageAnalysis(feedback) },
    RunSpec.parse({
      id: "r", datasets: [{ id: "ds" }], agent: "a",
      iterations: 1,
    }),
    { onTrace: (e) => trace.push(e) },
  );
  return trace;
}

const opened: ImageFeedback = {
  staged: [OBS, RES], instructed: [OBS, RES],
  logAvailable: true, logTruncated: false,
  logMentions: { [OBS]: 2, [RES]: 1 },
  readLikeMentions: { [OBS]: 1, [RES]: 1 },
};

describe("imageFeedback reaches the attempt's trace event", () => {
  it("carries the staged paths and the mention counts onto the trace", async () => {
    const trace = await run(opened);
    expect(trace).toHaveLength(1);
    const fb = trace[0]!.imageFeedback;
    expect(fb?.staged).toEqual([OBS, RES]);
    expect(fb?.instructed).toEqual([OBS, RES]);
    expect(fb?.logMentions[OBS]).toBe(2);
    expect(fb?.readLikeMentions[RES]).toBe(1);
  });

  it("carries the UNKNOWABLE state as such — a missing log is not a zero-open finding", async () => {
    // The falsification that matters. If the trace flattened this to counts alone, a run with no
    // agent log would be indistinguishable from a run where the agent ignored every image, and the
    // second is a finding while the first is a gap.
    const trace = await run({
      staged: [OBS], instructed: [OBS],
      logAvailable: false, logTruncated: false,
      logMentions: { [OBS]: 0 }, readLikeMentions: { [OBS]: 0 },
    });
    const fb = trace[0]!.imageFeedback;
    expect(fb?.logAvailable).toBe(false);
    expect(fb?.logMentions[OBS]).toBe(0);
    expect(fb?.staged).toEqual([OBS]);   // staged is still known exactly — the framework owns it
  });

  it("a text-only attempt's SERIALIZED trace line is unchanged (control bytes untouched)", async () => {
    // The mirror assigns `imageFeedback: result.candidate.imageFeedback`, matching the neighbouring
    // optional fields, so the in-memory object does carry the key with value `undefined`. That is not
    // the thing to assert: `trace.jsonl` is what a control run is compared against, and
    // JSON.stringify drops undefined-valued keys. So the falsifiable claim is about the bytes.
    const trace = await run(undefined);
    expect(trace[0]!.imageFeedback).toBeUndefined();
    expect(JSON.stringify(trace[0]!)).not.toContain("imageFeedback");
  });

  it("is observability only — it reaches no metric and no scored quantity", async () => {
    const kb = new KB(":memory:");
    const trace: TraceEvent[] = [];
    await runDiscovery(
      { kb, evalClient: new StubEvalClient(), method: new ImageAnalysis(opened) },
      RunSpec.parse({
        id: "r", datasets: [{ id: "ds" }], agent: "a",
        iterations: 1,
      }),
      { onTrace: (e) => trace.push(e) },
    );
    const sim = kb.listSimulations()[0]!;
    // Nothing about image staging or reading leaked into the flat metrics dict…
    for (const key of Object.keys(sim.metrics)) {
      expect(key.toLowerCase()).not.toContain("image");
      expect(key.toLowerCase()).not.toContain("mention");
    }
    // …and the trace still carries it, so absence above is suppression, not a missing measurement.
    expect(trace[0]!.imageFeedback?.staged).toEqual([OBS, RES]);
  });
});
