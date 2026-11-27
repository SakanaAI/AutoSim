// End-to-end through the BUNDLE writer: the stop criterion and the run status must be readable from
// the artifacts a pulled run actually carries, not only from in-memory objects.
//
// The rule these tests defend is configured-state-over-defaults: a terminal early stop that is only
// explicable by knowing a schema default is not a configured state, and a run that produced nothing
// because the machine was broken must not reconcile as an ordinary completed row.

import { describe, expect, it } from "vitest";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { KB } from "../kb/store.js";
import { RunBundle } from "./bundle.js";
import { RunSpec } from "../protocol/runspec.js";
import { isSolved } from "./solved.js";
import type { DiscoveryResult } from "./types.js";

function withBundle(fn: (bundle: RunBundle, kb: KB, dir: string) => void): void {
  const dir = mkdtempSync(join(tmpdir(), "stop-staging-"));
  const kb = new KB(join(dir, "kb.sqlite"));
  const bundle = new RunBundle(join(dir, "kb.sqlite"));
  try {
    fn(bundle, kb, dir);
  } finally {
    kb.close();
    rmSync(dir, { recursive: true, force: true });
  }
}

const emptyResult = (over: Partial<DiscoveryResult> = {}): DiscoveryResult => ({
  runId: "r", iterations: [], admitted: 0, rejected: 0, attempted: 0, executed: 0,
  executionRate: 0, preflightRepairs: 0, ...over,
});

describe("run.json states the early-stop contract explicitly", () => {
  it("carries the resolved threshold AND the criterion at the top level", () => {
    withBundle((bundle, kb, dir) => {
      const spec = RunSpec.parse({ id: "r", datasets: [{ id: "d1" }], agent: "a", iterations: 1 });
      bundle.writeRunJson(spec, kb, {});
      const run = JSON.parse(readFileSync(join(dir, "run.json"), "utf8"));
      // The number, resolved — not left to a reader who has to know the schema.
      expect(run.solvedCriterion.solvedRmse).toBe(1e-4);
      // And the RULE, which `spec` alone never expressed at all.
      expect(run.solvedCriterion.criterion).toBe("per-channel");
      expect(run.solvedCriterion.note).toContain("every scored channel");
    });
  });

  it("reflects an explicitly configured threshold rather than the default", () => {
    withBundle((bundle, kb, dir) => {
      bundle.writeRunJson(
        RunSpec.parse({ id: "r", datasets: [{ id: "d1" }], agent: "a", solvedRmse: 5e-6 }),
        kb, {},
      );
      const run = JSON.parse(readFileSync(join(dir, "run.json"), "utf8"));
      expect(run.solvedCriterion.solvedRmse).toBe(5e-6);
    });
  });
});

describe("metrics.json records what actually happened", () => {
  it("publishes each solved-stop firing with the criterion that decided it", () => {
    withBundle((bundle, kb, dir) => {
      bundle.writeRunJson(RunSpec.parse({ id: "r", datasets: [{ id: "d1" }], agent: "a" }), kb, {});
      bundle.recordSolved("scatter_ds", isSolved({
        valRmse: 2.4035695e-7,
        "valRmsePerChannel::pressure": 4.035e-7,
        "valRmsePerChannel::velocity_x": 7.038e-8,
        "valRmsePerChannel::velocity_y": 7.234e-8,
      }, 1e-4));
      bundle.finalize(emptyResult(), kb);
      const metrics = JSON.parse(readFileSync(join(dir, "metrics.json"), "utf8"));
      expect(metrics.solvedStops).toHaveLength(1);
      const stop = metrics.solvedStops[0];
      expect(stop.datasetId).toBe("scatter_ds");
      expect(stop.threshold).toBe(1e-4);
      expect(stop.criterion).toBe("per-channel");
      expect(stop.perChannel.pressure).toBe(4.035e-7);
      expect(stop.solved).toBe(true);
    });
  });

  it("says `pooled-fallback` out loud when no per-channel readouts existed", () => {
    // The fallback must be visible in the artifact. If it were silent, a bundle could claim the
    // strict criterion while the loose one is what fired — and no reader could tell.
    withBundle((bundle, kb, dir) => {
      bundle.writeRunJson(RunSpec.parse({ id: "r", datasets: [{ id: "d1" }], agent: "a" }), kb, {});
      bundle.recordSolved("d1", isSolved({ valRmse: 1e-6 }, 1e-4));
      bundle.finalize(emptyResult(), kb);
      const metrics = JSON.parse(readFileSync(join(dir, "metrics.json"), "utf8"));
      expect(metrics.solvedStops[0].criterion).toBe("pooled-fallback");
    });
  });

  it("carries an empty solvedStops on a run that never stopped early", () => {
    withBundle((bundle, kb, dir) => {
      bundle.writeRunJson(RunSpec.parse({ id: "r", datasets: [{ id: "d1" }], agent: "a" }), kb, {});
      bundle.finalize(emptyResult(), kb);
      expect(JSON.parse(readFileSync(join(dir, "metrics.json"), "utf8")).solvedStops).toEqual([]);
    });
  });
});

describe("the infrastructure status reaches the artifact a reconciler reads", () => {
  it("writes the distinct status and its detail", () => {
    withBundle((bundle, kb, dir) => {
      bundle.writeRunJson(RunSpec.parse({ id: "r", datasets: [{ id: "d1" }], agent: "a" }), kb, {});
      bundle.finalize(emptyResult({
        status: "infrastructureFailure",
        statusDetail: "startup: both framework controls failed (scratch free-space floor)",
      }), kb);
      const metrics = JSON.parse(readFileSync(join(dir, "metrics.json"), "utf8"));
      expect(metrics.status).toBe("infrastructureFailure");
      expect(metrics.statusDetail).toContain("scratch free-space floor");
    });
  });

  it("writes `ok` explicitly on a healthy run, and no statusDetail", () => {
    // `ok` is written rather than omitted so a reader can distinguish "classified, and fine" from
    // "written before classification existed" — those support different claims.
    withBundle((bundle, kb, dir) => {
      bundle.writeRunJson(RunSpec.parse({ id: "r", datasets: [{ id: "d1" }], agent: "a" }), kb, {});
      bundle.finalize(emptyResult({ status: "ok" }), kb);
      const metrics = JSON.parse(readFileSync(join(dir, "metrics.json"), "utf8"));
      expect(metrics.status).toBe("ok");
      expect(metrics).not.toHaveProperty("statusDetail");
    });
  });

  it("keeps the pre-existing metrics keys intact beside the new ones", () => {
    // Guards the shape regression that the existing bundle suite caught once already: adding keys
    // to this object must not displace any.
    withBundle((bundle, kb, dir) => {
      bundle.writeRunJson(RunSpec.parse({ id: "r", datasets: [{ id: "d1" }], agent: "a" }), kb, {});
      bundle.finalize(emptyResult(), kb);
      const metrics = JSON.parse(readFileSync(join(dir, "metrics.json"), "utf8"));
      for (const key of ["runId", "iterations", "admitted", "rejected", "executed",
        "executionRate", "preflightRepairCount",
        "preflightRepairedAttempts", "preflightRepairRate", "durationMs", "timing",
        "headline", "perDataset", "fitLifecycle"]) {
        expect(metrics, `metrics.json lost the ${key} key`).toHaveProperty(key);
      }
    });
  });
});
