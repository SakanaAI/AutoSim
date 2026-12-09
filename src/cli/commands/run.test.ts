import { afterEach, describe, it, expect, vi } from "vitest";
import { createHash } from "node:crypto";
import { chmodSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { buildRunSpec, probeAgentEnvironment, runCommand } from "./run.js";
import { seedInto } from "./seed.js";
import { KB } from "../../kb/store.js";
import { SeedFile } from "../../protocol/seed.js";
import { BundleReuseError } from "../../loop/bundle.js";
import { rotationSeed } from "../../fixtures/workbenchRun.js";

const hashFile = (path: string) => createHash("sha256").update(readFileSync(path)).digest("hex");

describe("buildRunSpec (command-line flags)", () => {
  it("parses the comma-separated dataset list, the agent and the iteration count", () => {
    const s = buildRunSpec({
      datasets: "wave_ds, pattern_ds, shear_ds, cylinder",
      agent: "codex",
      solvedRmse: 0.01,
      modelLang: "python",
      iterations: 20,
    });
    expect(s.datasets).toEqual([
      { id: "wave_ds" },
      { id: "pattern_ds" },
      { id: "shear_ds" },
      { id: "cylinder" },
    ]);
    expect(s.agent).toBe("codex");
    expect(s.solvedRmse).toBe(0.01);
    expect(s.iterations).toBe(20);
    expect(s.id).toContain("cylinder");
  });

  it("applies schema defaults when optional flags are omitted", () => {
    const s = buildRunSpec({ datasets: "rotation", agent: "reference" });
    expect(s.datasets).toEqual([{ id: "rotation" }]);
    expect(s.iterations).toBe(0);
    expect(s.modelLang).toBe("python"); // default simulation language
    expect(s.solvedRmse).toBe(1e-4);
    expect(s.previousKb).toBeNull();
    // The dynamics gate is on by default (at the fixed τ = 0.7 of selection/dynamicsGate.ts).
    expect(s.dynamicsGate).toBe(true);
  });

  it("renders the skill tree of every agent run, from run facts alone", () => {
    const skill = probeAgentEnvironment(buildRunSpec({ datasets: "rotation", agent: "x" })).skill;
    expect(skill.contentSha256).toMatch(/^[0-9a-f]{64}$/);
    const names = skill.files.map((f) => f.name);
    expect(names).toContain("AGENTS.md");
    expect(names).toContain("autosim/references/capabilities.md");
    expect(names).toContain("autosim/references/observation.md");
  });

  it("probes the Julia environment only on a julia run, so run.json records null elsewhere", () => {
    // `run.json.env.juliaManifestHash` comes from this probe. On a python run there is no Julia
    // environment to pin, and the bundle must say so rather than carry a stale or invented hash —
    // and the probe's subprocesses must not be spent at all.
    // The python run is named explicitly so the test does not depend on the default language
    // (asserted in the schema-defaults test above); the default-language run is python too.
    const spec = (over: Record<string, unknown>) =>
      buildRunSpec({ datasets: "rotation", agent: "x", ...over });
    expect(probeAgentEnvironment(spec({ modelLang: "python" })).juliaLibs).toBeUndefined();
    expect(probeAgentEnvironment(spec({})).juliaLibs).toBeUndefined();
  });
});

describe.skipIf(process.platform === "win32")("runCommand provenance ordering and credential boundary", () => {
  it("rejects stale run evidence before previous_kb copy or SQLite mutation", async () => {
    const root = mkdtempSync(join(tmpdir(), "autosim-run-order-"));
    const src = join(root, "source.sqlite");
    const destDir = join(root, "dest");
    const dest = join(destDir, "kb.sqlite");
    const srcKb = new KB(src); srcKb.addDataset({ id: "source" }); srcKb.close();
    mkdirSync(destDir);
    const destKb = new KB(dest); destKb.addDataset({ id: "sentinel" }); destKb.close();
    writeFileSync(join(destDir, "run.json"), "stale-run-evidence\n");
    const before = hashFile(dest);
    try {
      await expect(runCommand({
        kb: dest, datasets: "source", agent: "a", iterations: 0,
        previousKb: src,
        eval: "stub", analysis: "stub", quiet: true,
      })).rejects.toBeInstanceOf(BundleReuseError);
      expect(hashFile(dest)).toBe(before);
      expect(readFileSync(join(destDir, "run.json"), "utf8")).toBe("stale-run-evidence\n");
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });

  it("copies only named parent credentials into the normal agent path and never persists values", async () => {
    const root = mkdtempSync(join(tmpdir(), "autosim-run-secret-"));
    const bin = join(root, "bin");
    const agent = join(bin, "custom-agent");
    const savedPath = process.env.PATH;
    const savedSecret = process.env.ARBITRARY_VENDOR_CRED;
    const savedAppDir = process.env.AUTOSIM_APP_DIR;
    try {
      mkdirSync(bin);
      writeFileSync(agent, "#!/bin/sh\ncat >/dev/null\nprintf 'credential=%s\\n' \"$ARBITRARY_VENDOR_CRED\"\nprintf 'def rollout(data, scalars, dt):\\n    return data[-1:]\\n' > simulation.py\n");
      chmodSync(agent, 0o755);
      process.env.PATH = `${bin}:${savedPath ?? ""}`;
      process.env.ARBITRARY_VENDOR_CRED = "vendor-secret-value-24680";
      // The seed first: the seed script reads AUTOSIM_APP_DIR, which names no full application here.
      const seed = rotationSeed(root);
      // The application's agent.yaml names the credential under `secret_env`.
      const app = join(root, "app");
      mkdirSync(app);
      writeFileSync(join(app, "agent.yaml"), "agent: claude\nsecret_env: [ARBITRARY_VENDOR_CRED]\n");
      process.env.AUTOSIM_APP_DIR = app;
      await runCommand({
        kb: join(root, "kb.sqlite"), datasets: "rotation", seed, agent: "custom-agent",
        iterations: 1, eval: "stub", analysis: "agent", quiet: true,
      });
      const trace = readFileSync(join(root, "trace.jsonl"), "utf8");
      const attemptId = trace.match(/\"attemptId\":\"([^\"]+)/)![1]!;
      const persisted = trace + readFileSync(join(root, "attempts", attemptId, "manifest.json"), "utf8") +
        readFileSync(join(root, "attempts", attemptId, "transcript.log"), "utf8");
      expect(persisted).not.toContain("vendor-secret-value-24680");
      expect(persisted).toContain("ARBITRARY_VENDOR_CRED");
      // The library probes of an agent run and where their answers came from.
      const probes = (JSON.parse(readFileSync(join(root, "run.json"), "utf8")) as {
        env: { libraryProbes?: { command: string; cache: string }[] } }).env.libraryProbes ?? [];
      expect(probes.map((p) => p.command)).toContain("libraries");
      expect(probes.every((p) => ["hit", "miss", "uncached", "off", "pinned"].includes(p.cache))).toBe(true);
    } finally {
      process.env.PATH = savedPath;
      if (savedAppDir === undefined) delete process.env.AUTOSIM_APP_DIR;
      else process.env.AUTOSIM_APP_DIR = savedAppDir;
      if (savedSecret === undefined) delete process.env.ARBITRARY_VENDOR_CRED;
      else process.env.ARBITRARY_VENDOR_CRED = savedSecret;
      rmSync(root, { recursive: true, force: true });
    }
  });
});

// The node-local split-decode cache reaches ~59 GiB for one mixing_ds run on a
// /tmp that shares the compute node's 194 GB root disk, so a run that keeps it after finishing takes
// the node down for whatever is scheduled there next. `runCommand` must give it back on EVERY exit.
// Mutation check: delete `splitCache?.release()` from runCommand's finally → both tests fail.
describe.skipIf(process.platform === "win32")("runCommand releases its split-decode cache", () => {
  const savedCache = process.env.AUTOSIM_INTERNAL_EVAL_SPLIT_CACHE;
  afterEach(() => {
    if (savedCache === undefined) delete process.env.AUTOSIM_INTERNAL_EVAL_SPLIT_CACHE;
    else process.env.AUTOSIM_INTERNAL_EVAL_SPLIT_CACHE = savedCache;
  });

  it("deletes it after a normal run — witnessed live by the run's own agent child", async () => {
    const root = mkdtempSync(join(tmpdir(), "autosim-run-cache-"));
    const bin = join(root, "bin");
    const witness = join(root, "witness.txt");
    const savedPath = process.env.PATH;
    const savedWitness = process.env.AUTOSIM_TEST_CACHE_WITNESS;
    const savedSandbox = process.env.AUTOSIM_AGENT_SANDBOX;
    const lines: string[] = [];
    const stderr = vi.spyOn(process.stderr, "write").mockImplementation((chunk) => {
      lines.push(String(chunk));
      return true;
    });
    try {
      delete process.env.AUTOSIM_INTERNAL_EVAL_SPLIT_CACHE;
      mkdirSync(bin);
      const agent = join(bin, "cache-witness-agent");
      // The agent is not told where the cache is (`buildAgentEnv` withholds the variable), so it
      // records that, then lists the cache directories present under the scratch root while the
      // iteration runs. The agent sandbox is switched off so the listing sees the host: under
      // bubblewrap the scratch root is blank inside the agent's namespace and the listing is empty.
      process.env.AUTOSIM_AGENT_SANDBOX = "none";
      writeFileSync(agent, "#!/bin/sh\ncat >/dev/null\n" +
        't="${TMPDIR:-/tmp}"; t="${t%/}"\n' +
        '{ printf \'%s\\n\' "${AUTOSIM_INTERNAL_EVAL_SPLIT_CACHE-unset}"; ' +
        'for d in "$t"/autosim-split-cache-*; do [ -d "$d" ] && printf \'%s\\n\' "$d"; done; } ' +
        '> "$AUTOSIM_TEST_CACHE_WITNESS"\n' +
        "printf 'def rollout(data, scalars, dt):\\n    return data[-1:]\\n' > simulation.py\n");
      chmodSync(agent, 0o755);
      process.env.PATH = `${bin}:${savedPath ?? ""}`;
      process.env.AUTOSIM_TEST_CACHE_WITNESS = witness;

      await runCommand({
        kb: join(root, "kb.sqlite"), datasets: "rotation", seed: rotationSeed(root), agent: "cache-witness-agent",
        iterations: 1, eval: "stub", analysis: "agent", quiet: true,
      });

      const claimed = lines.join("").match(/\[cache\] split decode cache at (\S+)/)?.[1];
      expect(claimed, "the run never claimed a cache — the test proves nothing").toBeDefined();
      expect(claimed).toMatch(/autosim-split-cache-.*-\d+$/);
      const [advertised, ...present] = readFileSync(witness, "utf8").trim().split("\n");
      expect(advertised).toBe("unset");           // the agent was not handed the path...
      expect(present).toContain(claimed);         // ...the directory existed while the run used it...
      expect(existsSync(claimed!)).toBe(false);   // ...and the run took it with it on the way out
    } finally {
      stderr.mockRestore();
      process.env.PATH = savedPath;
      if (savedWitness === undefined) delete process.env.AUTOSIM_TEST_CACHE_WITNESS;
      else process.env.AUTOSIM_TEST_CACHE_WITNESS = savedWitness;
      if (savedSandbox === undefined) delete process.env.AUTOSIM_AGENT_SANDBOX;
      else process.env.AUTOSIM_AGENT_SANDBOX = savedSandbox;
      rmSync(root, { recursive: true, force: true });
    }
  });

  it("deletes it when the run throws mid-flight", async () => {
    const root = mkdtempSync(join(tmpdir(), "autosim-run-cache-throw-"));
    const lines: string[] = [];
    const stderr = vi.spyOn(process.stderr, "write").mockImplementation((chunk) => {
      lines.push(String(chunk));
      return true;
    });
    try {
      delete process.env.AUTOSIM_INTERNAL_EVAL_SPLIT_CACHE;
      // A seed whose dataset has no description fails at seeding, inside the run, AFTER the cache
      // has been claimed.
      const seed = join(root, "seed-without-description.json");
      writeFileSync(seed, JSON.stringify({ datasets: [{ id: "d", accessCode: "" }] }));
      await expect(runCommand({
        kb: join(root, "kb.sqlite"), datasets: "d", agent: "a", iterations: 0,
        eval: "stub", analysis: "stub", quiet: true, seed,
      })).rejects.toThrow(/has no description/);
      const log = lines.join("");
      const claimed = log.match(/\[cache\] split decode cache at (\S+)/)?.[1];
      expect(claimed, "the run never claimed a cache — the test proves nothing").toBeDefined();
      expect(log).toContain(`[cache] removed ${claimed}`);
      expect(existsSync(claimed!)).toBe(false);
    } finally {
      stderr.mockRestore();
      rmSync(root, { recursive: true, force: true });
    }
  });
});

// A run the ENVIRONMENT killed must not exit 0: `metrics.json` says
// `status: "infrastructureFailure"`, and a job scheduler reads exit 0 as success. The exit code is
// the only fact the scheduler carries without opening the bundle. Both polarities are asserted: a
// normal run must keep exiting 0.
// Mutation check: delete the `if (infraFailure)` line in runCommand → the first test fails.
describe.skipIf(process.platform === "win32")("runCommand exit code on an infrastructure abort", () => {
  const savedExitCode = process.exitCode;
  const savedPython = process.env.AUTOSIM_EVAL_PYTHON;
  afterEach(() => {
    process.exitCode = savedExitCode;
    if (savedPython === undefined) delete process.env.AUTOSIM_EVAL_PYTHON;
    else process.env.AUTOSIM_EVAL_PYTHON = savedPython;
  });

  it("exits 23 with the bundle intact when the framework could not evaluate", async () => {
    const root = mkdtempSync(join(tmpdir(), "autosim-run-infra-"));
    try {
      // A data plane that cannot write: the ENOSPC signature `infraFailure.ts` allow-lists. Both
      // framework controls fail on it before iteration 0, which is the startup abort.
      const py = join(root, "enospc-python");
      writeFileSync(py, "#!/bin/sh\ncat >/dev/null\n"
        + "echo 'OSError: [Errno 28] No space left on device' >&2\nexit 1\n");
      chmodSync(py, 0o755);
      process.env.AUTOSIM_EVAL_PYTHON = py;
      process.exitCode = 0;

      await runCommand({
        kb: join(root, "kb.sqlite"), datasets: "d", agent: "a", iterations: 2,
        eval: "subprocess", analysis: "stub", quiet: true,
      });

      expect(process.exitCode).toBe(23);
      // ...and the code is raised only AFTER the run bundle is finalized. An exit that truncated
      // metrics.json would destroy the one artifact that says why the run failed.
      const metrics = JSON.parse(readFileSync(join(root, "metrics.json"), "utf8")) as
        { status?: string; statusDetail?: string };
      expect(metrics.status).toBe("infrastructureFailure");
      expect(metrics.statusDetail).toContain("No space left on device");
      expect(existsSync(join(root, "run.json"))).toBe(true);
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });

  // The stalled-search sibling (stallGuard.ts): a deterministic candidate-class failure repeated
  // every iteration is NOT an infrastructure failure (the classifier is a conservative allow-list),
  // so without the guard the run below would exit 0 after its full budget, read as a success.
  // Mutation check: delete the `else if (stalledSearch)` line → this fails.
  it("exits 24 with status stalledSearch when the identical rejection repeats", async () => {
    const root = mkdtempSync(join(tmpdir(), "autosim-run-stall-"));
    try {
      // A data plane that always fails with a CANDIDATE-class message (no infra signature), the
      // same bytes every time: eval never runs, target and message never change.
      const py = join(root, "broken-python");
      writeFileSync(py, "#!/bin/sh\ncat >/dev/null\n"
        + "echo 'ValueError: synthetic deterministic candidate failure' >&2\nexit 1\n");
      chmodSync(py, 0o755);
      process.env.AUTOSIM_EVAL_PYTHON = py;
      process.exitCode = 0;

      await runCommand({
        kb: join(root, "kb.sqlite"), datasets: "d", agent: "a", iterations: 9,
        eval: "subprocess", analysis: "stub", quiet: true,
      });

      expect(process.exitCode).toBe(24);
      const metrics = JSON.parse(readFileSync(join(root, "metrics.json"), "utf8")) as
        { status?: string; statusDetail?: string; iterations?: number };
      expect(metrics.status).toBe("stalledSearch");
      expect(metrics.statusDetail).toContain("without evaluation ever running");
      // The default threshold (5) stops the run well inside its 9-iteration budget.
      expect(metrics.iterations).toBe(5);
      expect(existsSync(join(root, "run.json"))).toBe(true);
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });

  it("leaves an ordinary run exiting 0 — the abort code is not a new default", async () => {
    const root = mkdtempSync(join(tmpdir(), "autosim-run-ok-"));
    try {
      process.exitCode = 0;
      await runCommand({
        kb: join(root, "kb.sqlite"), datasets: "d", agent: "a", iterations: 1,
        eval: "stub", analysis: "stub", quiet: true,
      });
      expect(process.exitCode).toBe(0);
      const metrics = JSON.parse(readFileSync(join(root, "metrics.json"), "utf8")) as { status?: string };
      expect(metrics.status ?? "ok").toBe("ok");
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });
});

const SEED = SeedFile.parse({
  comparisonCode: "def compare(): pass",
  datasets: [
    {
      id: "ds",
      accessCode: "def load_samples(): return {'train': [], 'val': []}",
      description: "a described dataset",
      tags: ["t"],
      references: [{ tags: ["reference"], runCode: "def rollout(): ..." }],
    },
  ],
});

describe("seedInto: descriptions and references, never simulations", () => {
  it("seeds the description and the reference sources but NO warm-start simulations", () => {
    const kb = new KB(":memory:");
    seedInto(kb, SEED);
    expect(kb.getDataset("ds")?.description).toBe("a described dataset");
    expect(kb.getDataset("ds")?.references).toHaveLength(1);
    expect(kb.listSimulations({ datasetId: "ds" })).toHaveLength(0); // description-only KB
    kb.close();
  });
});

describe("the selection-horizon pin", () => {
  const base = { datasets: "d1", agent: "a" };

  it("is UNSET by default, so rolloutHorizon is omitted and the seed-baked horizon applies", () => {
    expect(buildRunSpec({ ...base }).windowHorizon).toBeUndefined();
  });

  it("carries the `--window-horizon` value", () => {
    expect(buildRunSpec({ ...base, windowHorizon: 32 }).windowHorizon).toBe(32);
    expect(buildRunSpec({ ...base, windowHorizon: 14 }).windowHorizon).toBe(14);
  });

  it("REJECTS a non-positive pin rather than silently running unpinned", () => {
    expect(() => buildRunSpec({ ...base, windowHorizon: 0 })).toThrow();
    expect(() => buildRunSpec({ ...base, windowHorizon: -8 })).toThrow();
  });

  it("carries no horizon schedule object", () => {
    // The run spec has no horizon schedule: `--window-schedule`, `--window-factor` and
    // `--window-cap` are unknown options and fail at the CLI.
    expect("windowSchedule" in (buildRunSpec({ ...base }) as object)).toBe(false);
  });
});

describe("the scored channels come from the problem definition", () => {
  it("maps each dataset's declared nScoredFields into the spec and every eval request", async () => {
    const { applyProblemDefinitions } = await import("./run.js");
    const { runDiscovery } = await import("../../loop/discovery.js");
    const { StubAnalysis } = await import("../../analysis/stub.js");
    const { EvalResponse } = await import("../../protocol/evalProtocol.js");
    const root = mkdtempSync(join(tmpdir(), "autosim-scored-"));
    try {
      const seedPath = join(root, "seed.json");
      writeFileSync(seedPath, JSON.stringify({ datasets: [
        { id: "uvp", accessCode: "def load_samples(): pass", description: "d", nScoredFields: 2 },
        { id: "all", accessCode: "def load_samples(): pass", description: "d" },
      ] }));
      const spec = applyProblemDefinitions(buildRunSpec({ datasets: "uvp,all", agent: "a", iterations: 1 }), seedPath);
      expect(spec.nScoredFieldsBy).toEqual({ uvp: 2 });
      // Without a declaration the spec has no map, so its run.json is unchanged.
      expect(applyProblemDefinitions(buildRunSpec({ datasets: "all", agent: "a" }), seedPath)).not.toHaveProperty("nScoredFieldsBy");

      const seen: Array<[string, number | undefined]> = [];
      const kb = new KB(":memory:");
      seedInto(kb, SeedFile.parse(JSON.parse(readFileSync(seedPath, "utf8"))));
      await runDiscovery({ kb, method: new StubAnalysis(), evalClient: { async evaluate(req) {
        seen.push([req.datasetId, req.nScoredFields]);
        return EvalResponse.parse({ ran: true, shapeOk: true, finite: true, valRmse: 0.5 });
      } } }, spec);
      kb.close();
      expect(seen.filter(([d]) => d === "uvp").every(([, n]) => n === 2)).toBe(true);
      expect(seen.filter(([d]) => d === "all").every(([, n]) => n === undefined)).toBe(true);
      expect(seen.some(([d]) => d === "uvp")).toBe(true);
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });
});

describe("a run creates its run directory", () => {
  it("runs with --seed into a directory that does not exist yet", async () => {
    const root = mkdtempSync(join(tmpdir(), "autosim-run-newdir-"));
    const out = vi.spyOn(process.stdout, "write").mockImplementation(() => true);
    try {
      const kb = join(root, "runs", "first", "kb.sqlite");
      await runCommand({
        kb, datasets: "rotation", seed: rotationSeed(root), agent: "a", iterations: 1,
        eval: "stub", analysis: "stub", quiet: true,
      });
      expect(existsSync(kb)).toBe(true);
      expect(existsSync(join(root, "runs", "first", "summary.md"))).toBe(true);
    } finally {
      out.mockRestore();
      rmSync(root, { recursive: true, force: true });
    }
  });
});
