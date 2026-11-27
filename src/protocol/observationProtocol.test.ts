import { describe, expect, it } from "vitest";

import { ObservationResponse } from "./observationProtocol.js";

const validResponse = {
  protocol: "autosim.observation/v1",
  status: "complete",
  datasetId: "tensor_ds",
  toolName: "profile",
  toolVersion: "observation-profile/2",
  scope: "train",
  parameters: { maxFrames: 32 },
  measurements: {
    visual: {
      artifact: "dataset_observation.png",
      mediaType: "image/png",
      toolVersion: "observation-visual/1",
      sha256: "a".repeat(64),
      bytes: 100,
      width: 100,
      height: 100,
      fields: ["velocity_x", "velocity_y"],
      fieldIndices: [1, 2],
      frameIndices: [0, 3],
      sampleIndex: 0,
      inputFrameCount: 2,
      outputFrameCount: 2,
      selection: "fixture",
      normalization: [
        { field: "velocity_x", kind: "per-field robust p02-p98", min: -1, max: 1, differenceMin: -1, differenceMax: 1 },
        { field: "velocity_y", kind: "per-field robust p02-p98", min: -1, max: 1, differenceMin: -1, differenceMax: 1 },
      ],
      differencePanel: "last minus first",
    },
  },
  summary: "fixture",
  applicability: { status: "valid", reason: "fixture" },
  artifactRefs: ["dataset_observation.png"],
  provenance: { split: "train" },
} as const;

describe("ObservationResponse visual contract", () => {
  it("accepts internally consistent visual metadata", () => {
    expect(ObservationResponse.safeParse(validResponse).success).toBe(true);
  });

  it("rejects invalid field/frame semantics at the subprocess boundary", () => {
    const malformed = structuredClone(validResponse) as any;
    malformed.measurements.visual.fieldIndices = [1, 1];
    malformed.measurements.visual.frameIndices = [3, 0];
    expect(ObservationResponse.safeParse(malformed).success).toBe(false);
  });
});
