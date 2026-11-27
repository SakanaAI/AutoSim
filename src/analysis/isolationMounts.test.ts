// Every agent namespace is limited to its own run: the shared scratch root, the provider
// session store, the directories named in `AUTOSIM_SANDBOX_HIDE` (here a workspace holding other
// clones) and the sibling runs of the run's own results tree are blanked, and what the run needs
// (its checkout, bundle, scratch, PATH) is restored over the blanks. Asserted on the mount list,
// which is what the guarantee rests on; and, where bubblewrap runs, inside a real namespace.

import { describe, it, expect, beforeAll, afterAll } from "vitest";
import { execFileSync } from "node:child_process";
import { mkdirSync, mkdtempSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import {
  HOST_HIDDEN_PATHS, bwrapArgs, bwrapAvailable, headlessInstallRoots, hostIsolationPlan, planIsolationMounts,
  type IsolationInputs,
} from "./agentSandbox.js";

let root: string;
let home: string;
let self: string;
let bundle: string;
let sibling: string;
let scratchRoot: string;
let agentScratch: string;
let laneBin: string;

beforeAll(() => {
  root = mkdtempSync(join(tmpdir(), "iso-"));
  home = join(root, "home");
  for (const rel of HOST_HIDDEN_PATHS) mkdirSync(join(home, rel), { recursive: true });
  writeFileSync(join(home, ".codex/sessions/rollout-other.jsonl"), "other run's session");
  // This run's clone lives among other clones in a workspace that AUTOSIM_SANDBOX_HIDE names.
  self = join(home, "work/this-clone");
  mkdirSync(join(home, "work/other-clone/runs/1"), { recursive: true });
  bundle = join(self, "runs/200");
  sibling = join(self, "runs/199");
  mkdirSync(bundle, { recursive: true });
  mkdirSync(sibling, { recursive: true });
  writeFileSync(join(sibling, "seed.json"), "sibling answer");
  writeFileSync(join(bundle, "kb.sqlite"), "own");
  laneBin = join(home, "work/bin");
  mkdirSync(laneBin, { recursive: true });
  scratchRoot = join(root, "tmp");
  agentScratch = join(scratchRoot, "sa-x");
  mkdirSync(agentScratch, { recursive: true });
  mkdirSync(join(scratchRoot, "autosim-other-OTHER"), { recursive: true });
});
afterAll(() => rmSync(root, { recursive: true, force: true }));

const inputs = (shadow: boolean): IsolationInputs => ({
  home, self, bundleDir: bundle, agentScratch, scratchRoots: [scratchRoot],
  needed: [laneBin], extra: [join(home, "work")], shadow,
});

/** The pairs `(op, path)` of a mount list, in order. */
function ops(args: string[]): Array<[string, string]> {
  const out: Array<[string, string]> = [];
  for (let i = 0; i < args.length; i += 1) {
    if (args[i] === "--tmpfs") { out.push(["tmpfs", args[i + 1]!]); i += 1; }
    else if (args[i] === "--bind") { out.push(["bind", args[i + 1]!]); i += 2; }
    else if (args[i] === "--ro-bind") { out.push(["ro-bind", args[i + 2]!]); i += 2; }
  }
  return out;
}

describe("planIsolationMounts (shadow: blank, then restore)", () => {
  it("blanks every host path, the scratch root and the results tree", () => {
    const plan = planIsolationMounts(inputs(true));
    for (const rel of HOST_HIDDEN_PATHS) expect(plan.hidden).toContain(join(home, rel));
    expect(plan.hidden).toContain(scratchRoot);
    expect(plan.hidden).toContain(join(home, "work"));
    expect(plan.hidden).toContain(join(self, "runs"));
    expect(plan.mode).toBe("shadow");
  });

  it("restores the checkout, bundle, scratch and PATH entry after the blank that covers each", () => {
    const seq = ops(planIsolationMounts(inputs(true)).args);
    const at = (op: string, p: string): number => seq.findIndex(([o, q]) => o === op && q === p);
    const agents = at("tmpfs", join(home, "work"));
    const results = at("tmpfs", join(self, "runs"));
    expect(agents).toBeGreaterThanOrEqual(0);
    expect(at("bind", self)).toBeGreaterThan(agents);
    expect(at("bind", laneBin)).toBeGreaterThan(agents);
    // The results tree is blanked INSIDE the restored checkout, then the own bundle comes back.
    expect(results).toBeGreaterThan(at("bind", self));
    expect(at("bind", bundle)).toBeGreaterThan(results);
    expect(at("bind", agentScratch)).toBeGreaterThan(at("tmpfs", scratchRoot));
    // Never restored: a sibling run, another clone.
    expect(seq.some(([o, p]) => o === "bind" && (p === sibling || p.includes("other-clone")))).toBe(false);
  });

  it("blanks nothing under ~/.config", () => {
    mkdirSync(join(home, ".config/gcloud"), { recursive: true });
    const plan = planIsolationMounts(inputs(true));
    expect(plan.hidden).not.toContain(join(home, ".config"));
    expect(plan.hidden).not.toContain(join(home, ".config/gcloud"));
  });

  it("never blanks a directory that holds the home directory", () => {
    const plan = planIsolationMounts({ ...inputs(true), extra: [root, "/"] });
    expect(plan.hidden).not.toContain(root);
    expect(plan.hidden).not.toContain("/");
  });
});

describe("planIsolationMounts (enumerated fallback)", () => {
  it("blanks the siblings of each kept path and never the kept path itself", () => {
    const plan = planIsolationMounts(inputs(false));
    expect(plan.mode).toBe("enumerated");
    expect(plan.hidden).toContain(join(home, "work/other-clone"));
    expect(plan.hidden).toContain(sibling);
    expect(plan.hidden).toContain(join(scratchRoot, "autosim-other-OTHER"));
    expect(plan.hidden).toContain(join(home, ".codex/sessions"));
    for (const kept of [self, bundle, agentScratch, laneBin]) {
      expect(plan.hidden.some((h) => kept === h || kept.startsWith(h + "/"))).toBe(false);
    }
  });
});

// The run's own split-decode cache holds the decoded train and val windows with their targets, and
// its eval scratch holds every evaluation's request and response arrays. Only the evaluator reads
// them, outside the agent namespace, so the host plan blanks both with the scratch root and restores
// only the agent scratch directory. Asserted on `hostIsolationPlan`, which reads the run's paths from
// this process's environment, with every path pointed at a fixture.
describe("hostIsolationPlan leaves the run's own eval scratch blank", () => {
  const VARS = ["TMPDIR", "AUTOSIM_TEST_AGENT_SCRATCH", "AUTOSIM_INTERNAL_EVAL_SPLIT_CACHE", "AUTOSIM_EVAL_SCRATCH_DIR",
    "AUTOSIM_TEST_SANDBOX_SHADOW"] as const;

  /** Run `fn` with the given variables set (undefined deletes), restoring the previous values. */
  function withEnv<T>(vars: Partial<Record<(typeof VARS)[number], string | undefined>>, fn: () => T): T {
    const saved = Object.fromEntries(VARS.map((k) => [k, process.env[k]]));
    try {
      for (const k of VARS) {
        const v = vars[k];
        if (v === undefined) delete process.env[k]; else process.env[k] = v;
      }
      return fn();
    } finally {
      for (const k of VARS) {
        const v = saved[k];
        if (v === undefined) delete process.env[k]; else process.env[k] = v;
      }
    }
  }

  it("hides the scratch root, restores the agent scratch directory, restores neither fixture", () => {
    const tmp = join(root, "host-tmp");
    const sa = join(tmp, "sa-run");
    const cache = join(tmp, "autosim-split-cache-inline-d-1234");
    const evalScratch = join(tmp, "autosim-eval-scratch-1234");
    for (const d of [sa, cache, evalScratch]) mkdirSync(d, { recursive: true });
    writeFileSync(join(cache, "entry.pkl"), "train and val targets");
    const plan = withEnv({
      TMPDIR: tmp, AUTOSIM_TEST_AGENT_SCRATCH: sa, AUTOSIM_INTERNAL_EVAL_SPLIT_CACHE: cache,
      AUTOSIM_EVAL_SCRATCH_DIR: evalScratch, AUTOSIM_TEST_SANDBOX_SHADOW: "on",
    }, () => hostIsolationPlan(undefined, { ...process.env, AUTOSIM_TEST_AGENT_SCRATCH: sa }));
    // Precondition: the plan was built against the fixture root, not the host's real one.
    expect(plan.mode).toBe("shadow");
    expect(plan.hidden).toContain(tmp);
    expect(plan.restored).toContain(sa);
    expect(plan.restored).not.toContain(cache);
    expect(plan.restored).not.toContain(evalScratch);
    // Nothing restored lies inside either fixture, and nothing restored contains one.
    for (const r of plan.restored) {
      for (const f of [cache, evalScratch]) {
        expect(r === f || r.startsWith(f + "/") || f.startsWith(r + "/"), `${r} vs ${f}`).toBe(false);
      }
    }
    // The blank over the scratch root is emitted before the agent scratch restore.
    const seq = ops(plan.args);
    const at = (op: string, p: string): number => seq.findIndex(([o, q]) => o === op && q === p);
    expect(at("bind", sa)).toBeGreaterThan(at("tmpfs", tmp));
  });

  it("restores the node_modules tree of AUTOSIM_HEADLESS_BIN inside a hidden directory", () => {
    const tmp = join(root, "host-tmp4");
    const sa = join(tmp, "sa-run");
    mkdirSync(sa, { recursive: true });
    const installDir = join(home, "work/headless-install");
    const pkg = join(installDir, "npm/node_modules/@roberttlange/headless/dist");
    mkdirSync(pkg, { recursive: true });
    writeFileSync(join(pkg, "cli.js"), "#!/usr/bin/env node\n");
    mkdirSync(join(installDir, "npm/node_modules/.bin"), { recursive: true });
    symlinkSync("../@roberttlange/headless/dist/cli.js", join(installDir, "npm/node_modules/.bin/headless"));
    mkdirSync(join(installDir, "bin"), { recursive: true });
    symlinkSync(join(installDir, "npm/node_modules/.bin/headless"), join(installDir, "bin/headless"));
    const env = { ...process.env, HOME: home, AUTOSIM_TEST_AGENT_SCRATCH: sa, AUTOSIM_SANDBOX_HIDE: join(home, "work") };
    const shadow = { TMPDIR: tmp, AUTOSIM_TEST_AGENT_SCRATCH: sa, AUTOSIM_TEST_SANDBOX_SHADOW: "on" };
    const nodeModules = join(installDir, "npm/node_modules");
    const without = withEnv(shadow, () => hostIsolationPlan(undefined, env));
    // Precondition: the workspace is blanked and nothing restores the install by default.
    expect(without.hidden).toContain(join(home, "work"));
    expect(without.restored.some((r) => nodeModules === r || nodeModules.startsWith(r + "/"))).toBe(false);
    // The .bin link: its node_modules tree (the link target and the dependencies) is restored.
    const viaBin = withEnv(shadow, () =>
      hostIsolationPlan(undefined, { ...env, AUTOSIM_HEADLESS_BIN: join(installDir, "npm/node_modules/.bin/headless") }));
    expect(viaBin.restored).toContain(nodeModules);
    // A link in another directory: that directory too, never the whole workspace.
    const viaLink = withEnv(shadow, () =>
      hostIsolationPlan(undefined, { ...env, AUTOSIM_HEADLESS_BIN: join(installDir, "bin/headless") }));
    expect(viaLink.restored).toContain(nodeModules);
    expect(viaLink.restored).toContain(join(installDir, "bin"));
    expect(viaLink.restored).not.toContain(installDir);
    // A bare name restores nothing.
    const bare = withEnv(shadow, () => hostIsolationPlan(undefined, { ...env, AUTOSIM_HEADLESS_BIN: "headless" }));
    expect(bare.restored).toEqual(without.restored);
    // Without node_modules above it, the file's own directory.
    expect(headlessInstallRoots(join(installDir, "standalone/headless"))).toEqual([join(installDir, "standalone")]);
  });

  it("blanks a cache directory outside the scratch root by name", () => {
    const tmp = join(root, "host-tmp2");
    const sa = join(tmp, "sa-run");
    const cache = join(root, "operator-cache", "autosim-split-cache-x");
    for (const d of [sa, cache]) mkdirSync(d, { recursive: true });
    const plan = withEnv({
      TMPDIR: tmp, AUTOSIM_TEST_AGENT_SCRATCH: sa, AUTOSIM_INTERNAL_EVAL_SPLIT_CACHE: cache, AUTOSIM_TEST_SANDBOX_SHADOW: "on",
    }, () => hostIsolationPlan(undefined, { ...process.env, AUTOSIM_TEST_AGENT_SCRATCH: sa }));
    expect(plan.hidden).toContain(tmp);
    expect(plan.hidden).toContain(cache);
    expect(plan.restored).not.toContain(cache);
  });
});

describe("bwrapArgs carries the isolation mounts for every run", () => {
  it("blanks the host paths and keeps the bundle masking after the isolation mounts", () => {
    const iso = planIsolationMounts(inputs(true)).args;
    const args = bwrapArgs("my-agent", "/w", iso, ["--tmpfs", join(bundle, "rollouts")]);
    const seq = ops(args);
    for (const rel of HOST_HIDDEN_PATHS) {
      expect(seq).toContainEqual(["tmpfs", join(home, rel)]);
    }
    const lastIso = seq.findIndex(([o, p]) => o === "bind" && p === bundle);
    expect(seq.findIndex(([o, p]) => o === "tmpfs" && p === join(bundle, "rollouts"))).toBeGreaterThan(lastIso);
    // The agent is still the last argument.
    expect(args.at(-1)).toBe("my-agent");
  });
});

describe.skipIf(!bwrapAvailable())("inside a real bubblewrap namespace", () => {
  it("hides the sibling run, sessions and other clones; keeps the own bundle and checkout", () => {
    const iso = planIsolationMounts(inputs(true)).args;
    const script = [
      `[ -e ${sibling}/seed.json ] && echo SIBLING_VISIBLE`,
      `[ -e ${home}/.codex/sessions/rollout-other.jsonl ] && echo SESSIONS_VISIBLE`,
      `[ -d ${home}/work/other-clone ] && echo CLONE_VISIBLE`,
      `[ -e ${scratchRoot}/autosim-other-OTHER ] && echo SCRATCH_VISIBLE`,
      `[ -e ${bundle}/kb.sqlite ] && echo OWN_BUNDLE`,
      `[ -d ${self} ] && echo OWN_CHECKOUT`,
      "true",
    ].join("; ");
    const out = execFileSync("bwrap", [
      "--bind", "/", "/", ...iso, "--dev-bind", "/dev", "/dev", "--proc", "/proc",
      "--", "sh", "-c", script,
    ], { encoding: "utf8" });
    expect(out.split("\n").filter(Boolean).sort()).toEqual(["OWN_BUNDLE", "OWN_CHECKOUT"]);
  });
});
