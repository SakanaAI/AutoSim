// The metric a viewer shows by default for each dataset of a run (`defaultMetric.ts`).
import { describe, expect, it } from "vitest";

import { RunSpec } from "../protocol/runspec.js";
import { SeedFile } from "../protocol/seed.js";
import { runDefaultMetrics } from "./defaultMetric.js";

describe("runDefaultMetrics", () => {
  it("takes the value the seed resolved for an application dataset and valRmse for every other one", () => {
    const seed = SeedFile.parse({
      datasets: [
        { id: "rotation", accessCode: "", fieldNames: ["re", "im"] },
        { id: "disk_ds", accessCode: "", fieldNames: ["c"] },
        { id: "wave_ds", accessCode: "", fieldNames: ["u"] },
      ],
      applications: [{
        name: "disks", dir: "/apps/disks", datasets: ["disk_ds", "wave_ds"],
        defaultMetrics: { disk_ds: { metric: "objectiveScore", source: "objective" } },
      }],
    });
    const spec = RunSpec.parse({
      id: "t", agent: "a", iterations: 1,
      datasets: ["rotation", "disk_ds", "wave_ds"].map((id) => ({ id, role: "probe" })),
    });
    expect(runDefaultMetrics(seed, spec)).toEqual({
      rotation: { metric: "valRmse", source: "valRmse" },
      disk_ds: { metric: "objectiveScore", source: "objective" },
      wave_ds: { metric: "valRmse", source: "valRmse" },
    });
    expect(runDefaultMetrics(null, spec).disk_ds).toEqual({ metric: "valRmse", source: "valRmse" });
  });
});
