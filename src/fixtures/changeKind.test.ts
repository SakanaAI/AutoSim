// Two real Julia pairs (scatter_ds) whose difference lies in `fit()` and in a
// parameter's initial value while the prediction code is unchanged:
//   acoustic-a: inside `fit()`, `scale = clamp(raw, 0.8, 1.2)` becomes `scale = 1.0`; the rollout
//     keeps reading the parameter `fit()` writes.
//   acoustic-b: a `Ref(1.0)` initial value becomes `Ref(256.0 / 255.0)` and `fit()` no longer
//     writes it.
// The preflight gate (`attemptChangeKind`) and the exploration measures (`computeExploreStats`) must
// classify both as `fit_only`; the measures call the gate's function, so they cannot disagree.
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { attemptChangeKind } from "../analysis/exploration/changeGate.js";
import { computeExploreStats, type RunInput } from "../explore/stats.js";

const here = new URL(".", import.meta.url).pathname;
const src = (name: string) => readFileSync(join(here, "changeKind", name), "utf8");

describe.each(["acoustic-a", "acoustic-b"])("real pair %s", (name) => {
  const parent = src(`${name}.parent.jl`);
  const child = src(`${name}.child.jl`);

  it("the preflight gate classifies it fit_only: no prediction-path token changed", () => {
    const c = attemptChangeKind(parent, child, "julia", undefined);
    expect(c.kind).toBe("fit_only");
    expect(c.detail!.changedTokensByRegion).toMatchObject({ prediction: 0, other: 0 });
    expect(c.detail!.changedTokensByRegion!.fit).toBeGreaterThan(0);
  });

  it("the exploration measures count it as fit_only, also when the run recorded structural", () => {
    const base = { metrics: { valRmse: 1 }, fit: { defined: null, executed: null, mutated: null }, fitEffect: null, language: "julia" as const };
    const input: RunInput = {
      datasetId: "scatter_ds", sources: ["test"],
      has: { rejectedAttempts: false, fitExecution: false },
      versions: [
        { ...base, id: "s1", order: 0, admitted: true, parentId: null, source: parent, recordedChangeKind: null },
        { ...base, id: "s2", order: 1, admitted: true, parentId: "s1", source: child, recordedChangeKind: "structural" },
      ],
    };
    const kinds = computeExploreStats(input).changeKinds.admitted;
    expect(kinds).toMatchObject({ n: 1, structural: 1, fitOnly: 1 });
    expect(kinds.byVersion.s2).toBe("fit_only");
    expect(kinds.recordedDisagreements).toEqual([{ id: "s2", recorded: "structural", computed: "fit_only" }]);
  });
});
