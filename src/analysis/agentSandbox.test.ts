import { describe, it, expect } from "vitest";
import { mkdirSync, mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import {
  wrapAgentCommand, bwrapAvailable, planAgentSpawn,
} from "./agentSandbox.js";

/** The pairs `(op, target)` of a bwrap argv, in order. */
function mountOps(args: string[]): Array<[string, string]> {
  const out: Array<[string, string]> = [];
  for (let i = 0; i < args.length; i += 1) {
    if (args[i] === "--") break;
    if (args[i] === "--tmpfs") { out.push(["tmpfs", args[i + 1]!]); i += 1; }
    else if (args[i] === "--bind") { out.push(["bind", args[i + 2]!]); i += 2; }
    else if (args[i] === "--ro-bind") {
      out.push([args[i + 1] === "/dev/null" ? "null" : "ro-bind", args[i + 2]!]);
      i += 2;
    }
  }
  return out;
}

/**
 * Every agent loses the run bundle's per-attempt and per-window artifacts: `rollouts/*.npz` carries
 * val truth arrays, `attempts/` every other call's prompts, replies and event records, and
 * `trace.jsonl` every attempt's scores. Selection calls do read all three. The KB files are blanked too, so the agent can neither write the run's KB nor read it
 * without the shim's filter; the shim reads a per-call copy outside the bundle. The shim's tool log
 * stays visible, because the shim appends to it from inside the namespace. Asserted on the argv
 * through `planAgentSpawn`, so it holds on a host without bubblewrap.
 */
describe("a spawn with a bundle masks the bundle artifacts", () => {
  function spawnPlan(): { bundle: string; seq: Array<[string, string]>; hidden: string[] } {
    const root = mkdtempSync(join(tmpdir(), "autosim-sightedmask-"));
    const bundle = join(root, "results", "300");
    for (const d of ["attempts/a1", "rollouts"]) {
      mkdirSync(join(bundle, d), { recursive: true });
    }
    writeFileSync(join(bundle, "rollouts", "d-s001@ab.npz"), "truth_0");
    for (const f of ["kb.sqlite", "kb.sqlite-wal", "kb.sqlite-shm", "tool_calls.log",
      "trace.jsonl", "run.json", "seed.json", "application-seed.json"]) {
      writeFileSync(join(bundle, f), "x");
    }
    const saved = process.env.AUTOSIM_TEST_SANDBOX_SHADOW;
    try {
      process.env.AUTOSIM_TEST_SANDBOX_SHADOW = "on";
      const plan = planAgentSpawn("codex", "/work", bundle);
      return { bundle, seq: mountOps(plan.args), hidden: plan.isolation.hidden };
    } finally {
      if (saved === undefined) delete process.env.AUTOSIM_TEST_SANDBOX_SHADOW; else process.env.AUTOSIM_TEST_SANDBOX_SHADOW = saved;
    }
  }

  it("blanks rollouts and attempts and nulls trace.jsonl, after the bundle restore", () => {
    const { bundle, seq, hidden } = spawnPlan();
    const at = (op: string, p: string): number => seq.findIndex(([o, q]) => o === op && q === p);
    const restore = at("bind", bundle);
    expect(restore, "the bundle is restored over its blanked results tree").toBeGreaterThanOrEqual(0);
    expect(at("tmpfs", join(bundle, "rollouts"))).toBeGreaterThan(restore);
    expect(at("tmpfs", join(bundle, "attempts"))).toBeGreaterThan(restore);
    expect(at("null", join(bundle, "trace.jsonl"))).toBeGreaterThan(restore);
    // No later mount restores the bundle again and undoes the masking.
    expect(seq.slice(restore + 1).some(([o, p]) => o === "bind" && p === bundle)).toBe(false);
    // Recorded for the provenance record.
    expect(hidden).toContain(join(bundle, "rollouts"));
    expect(hidden).toContain(join(bundle, "trace.jsonl"));
  });

  it("blanks kb.sqlite and its WAL files read-only after the bundle restore, and leaves tool_calls.log", () => {
    const { bundle, seq, hidden } = spawnPlan();
    const restore = seq.findIndex(([o, q]) => o === "bind" && q === bundle);
    for (const f of ["kb.sqlite", "kb.sqlite-wal", "kb.sqlite-shm"]) {
      const at = seq.findIndex(([o, p]) => o === "null" && p === join(bundle, f));
      expect(at, f).toBeGreaterThan(restore);
      // A /dev/null bind and nothing else: no later mount puts the file back writable.
      expect(seq.filter(([, p]) => p === join(bundle, f)), f).toEqual([["null", join(bundle, f)]]);
      expect(hidden, f).toContain(join(bundle, f));
    }
    expect(seq.some(([, p]) => p === join(bundle, "tool_calls.log"))).toBe(false);
  });

  it("nulls both seed files: a --seed copy (seed.json) and the seed of --app (application-seed.json)", () => {
    // The seed holds every dataset's access code, rubric and reference sources. A run with `--app`
    // writes it into the run directory as `application-seed.json`.
    const { bundle, seq, hidden } = spawnPlan();
    const restore = seq.findIndex(([o, q]) => o === "bind" && q === bundle);
    for (const f of ["seed.json", "application-seed.json"]) {
      expect(seq.findIndex(([o, p]) => o === "null" && p === join(bundle, f)), f).toBeGreaterThan(restore);
      expect(hidden, f).toContain(join(bundle, f));
    }
  });

  it("mounts readOnlyMounts after isolation and bundle masks", () => {
    const saved = process.env.AUTOSIM_TEST_SANDBOX_SHADOW;
    try {
      process.env.AUTOSIM_TEST_SANDBOX_SHADOW = "on";
      const plan = planAgentSpawn("codex", "/work", "/tmp/bundle", process.env, undefined, [
        { source: "/tmp/train-staged", target: "/work/train_data" },
      ]);
      const seq = mountOps(plan.args);
      const roIdx = seq.findIndex(([o, p]) => o === "ro-bind" && p === "/work/train_data");
      const lastMaskIdx = Math.max(
        seq.findIndex(([o, p]) => o === "null" && p === "/tmp/bundle/kb.sqlite"),
        0,
      );
      expect(roIdx).toBeGreaterThan(lastMaskIdx);
      expect(plan.args).toContain("/tmp/train-staged");
    } finally {
      if (saved === undefined) delete process.env.AUTOSIM_TEST_SANDBOX_SHADOW;
      else process.env.AUTOSIM_TEST_SANDBOX_SHADOW = saved;
    }
  });

  it("CONTROL: without a bundle no bundle path is masked", () => {
    const saved = process.env.AUTOSIM_TEST_SANDBOX_SHADOW;
    try {
      process.env.AUTOSIM_TEST_SANDBOX_SHADOW = "on";
      const seq = mountOps(planAgentSpawn("codex", "/work").args);
      expect(seq.some(([, p]) => p.endsWith("/rollouts") || p.endsWith("/trace.jsonl"))).toBe(false);
    } finally {
      if (saved === undefined) delete process.env.AUTOSIM_TEST_SANDBOX_SHADOW; else process.env.AUTOSIM_TEST_SANDBOX_SHADOW = saved;
    }
  });
});

describe("wrapAgentCommand", () => {
  it("returns the bare command when sandboxing is disabled", () => {
    const w = wrapAgentCommand("codex", "/work", false);
    expect(w).toEqual({
      command: "codex", args: [], sandboxed: false, reason: "disabled", isolation: null,
    });
  });

  it.skipIf(!bwrapAvailable())("wraps in bwrap that hides datasets but runs the agent last", () => {
    const w = wrapAgentCommand("codex", "/work", true);
    expect(w.sandboxed).toBe(true);
    expect(w.command).toBe("bwrap");
    // dataset roots replaced with tmpfs; agent is the final argv token
    expect(w.args).toContain("--tmpfs");
    expect(w.args).toContain("--chdir");
    expect(w.args[w.args.length - 1]).toBe("codex");
    expect(w.args[w.args.length - 2]).toBe("--");
  });
});
