// The per-call KB copy every agent call with the `autosim` shim reads, and the blanking of the run's
// KB files in the agent namespace.
//
// Held-out (`test*`/`ood*`) metrics enter the KB in the held-out pass after a dataset's iterations,
// so a later dataset of a multi-dataset run, a repeated dataset, or a `previous_kb` start has agent
// calls that run while they are in the file; the copy omits them. Every copy also keeps the agent
// away from the run's KB file itself, which it could otherwise write.

import { describe, it, expect, beforeAll, afterAll } from "vitest";
import { chmodSync, existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";

import { AgentAnalysis } from "./agent.js";
import { createAgentKbView, mergeAgentKbNotes } from "./agentKbView.js";
import { agentBundleMounts, bwrapAvailable, planAgentSpawn } from "./agentSandbox.js";
import { runAuxCall } from "./auxCall.js";
import type { AnalysisContext } from "./method.js";
import { KB } from "../kb/store.js";
import { HELD_OUT_TEST_MV_KEY, recordHeldOutTest } from "../loop/heldOutTest.js";

// Distinctive values, so a byte search of a file is a real test of absence.
const TEST_VALUE = 0.918273645546372;
const VAL_VALUE = 0.123456789012345;
const WAL_TEST_VALUE = 0.564738291028374;

const ctx = (agent: string): AnalysisContext => ({
  datasetId: "ds", description: "d", agent, bestSimulation: null, relatedSimulations: [],
  deadEnds: [], iteration: 0, 
});

/** A bundle directory holding a KB with one simulation, with or without held-out metrics. */
function bundleWithKb(heldOut: boolean): { dir: string; kbPath: string } {
  const dir = mkdtempSync(join(tmpdir(), "autosim-kbview-"));
  const kbPath = join(dir, "kb.sqlite");
  const kb = new KB(kbPath);
  kb.addDataset({ id: "ds", description: "d", fieldNames: ["u"] });
  kb.addSimulation({ id: "ds-s001", datasetId: "ds", mcTier: "error", metrics: { valRmse: VAL_VALUE } });
  if (heldOut) {
    kb.updateSimulationMetrics("ds-s001", { testRmse: TEST_VALUE, testTerminalRmse: TEST_VALUE, oodRmse: TEST_VALUE });
    recordHeldOutTest(kb, "ds-s001", {
      status: "scored_fitted", testRmse: TEST_VALUE, fitFallback: false, reason: null,
      testFrameOverlap: [{ status: "unavailable", policy: "shared", horizon: 16 }],
    });
  }
  kb.close();
  return { dir, kbPath };
}

describe("createAgentKbView", () => {
  it("writes a copy without the held-out values while the KB keeps them, WAL included", () => {
    const { dir, kbPath } = bundleWithKb(true);
    // A connection held open, as the loop holds it, with a write still in the WAL.
    const live = new KB(kbPath);
    try {
      live.updateSimulationMetrics("ds-s001", { testRmseT1: WAL_TEST_VALUE, valRmseT1: VAL_VALUE });
      // Preconditions: the main file holds the earlier test value, the WAL holds the new one.
      expect(readFileSync(kbPath).includes(String(TEST_VALUE))).toBe(true);
      expect(readFileSync(kbPath).includes(String(WAL_TEST_VALUE))).toBe(false);
      expect(readFileSync(`${kbPath}-wal`).includes(String(WAL_TEST_VALUE))).toBe(true);
      const view = createAgentKbView(kbPath, join(dir, "view"));
      const bytes = readFileSync(view.path);
      expect(bytes.includes(String(TEST_VALUE))).toBe(false);
      expect(bytes.includes(String(WAL_TEST_VALUE))).toBe(false);
      expect(bytes.includes("testRmse")).toBe(false);
      expect(bytes.includes("oodRmse")).toBe(false);
      expect(bytes.includes("heldOutTest")).toBe(false);
      expect(bytes.includes("testFrameOverlap")).toBe(false);
      expect(bytes.includes("testFitted")).toBe(false);
      expect(bytes.includes("scored_fitted")).toBe(false);
      expect(existsSync(`${view.path}-wal`)).toBe(false);
      expect(view.filtered).toBe(1);
      const copy = new KB(view.path);
      try {
        const sim = copy.getSimulation("ds-s001")!;
        const m = sim.metrics;
        expect(m.valRmse).toBe(VAL_VALUE);
        expect(sim.metricValues[HELD_OUT_TEST_MV_KEY]).toBeUndefined();
        expect(m.valRmseT1).toBe(VAL_VALUE); // the WAL write reached the copy
        expect(Object.keys(m).filter((k) => /^(test|ood)/i.test(k))).toEqual([]);
      } finally {
        copy.close();
      }
      // The run's KB is untouched.
      expect(live.getSimulation("ds-s001")!.metrics.testRmse).toBe(TEST_VALUE);
      expect(live.getSimulation("ds-s001")!.metrics.testRmseT1).toBe(WAL_TEST_VALUE);
    } finally {
      live.close();
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("copies a KB without held-out values as the snapshot wrote it, WAL rows included", () => {
    const { dir, kbPath } = bundleWithKb(false);
    const live = new KB(kbPath);
    try {
      live.addSimulation({ id: "ds-s002", datasetId: "ds", mcTier: "error", metrics: { valRmse: 2 } });
      expect(readFileSync(`${kbPath}-wal`).includes("ds-s002")).toBe(true); // precondition: in the WAL
      const view = createAgentKbView(kbPath, join(dir, "view"));
      expect(view.filtered).toBe(0);
      expect(existsSync(`${view.path}-wal`)).toBe(false);
      const copy = KB.openReadOnly(view.path);
      try {
        expect(copy.listSimulations().map((m) => m.id).sort()).toEqual(["ds-s001", "ds-s002"]);
        expect(copy.getSimulation("ds-s001")!.metrics.valRmse).toBe(VAL_VALUE);
      } finally {
        copy.close();
      }
    } finally {
      live.close();
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("copies a note written into the copy back to the KB, and only a changed one", () => {
    const { dir, kbPath } = bundleWithKb(true);
    try {
      const pre = new KB(kbPath);
      pre.addSimulation({ id: "ds-s002", datasetId: "ds", mcTier: "error", metrics: { valRmse: 1 }, notes: "kept" });
      pre.close();
      const view = createAgentKbView(kbPath, join(dir, "view"));
      const inCopy = new KB(view.path);
      inCopy.setSimulationNotes("ds-s001", "reviewed in the copy");
      inCopy.close();
      expect(mergeAgentKbNotes(view, kbPath)).toEqual(["ds-s001"]);
      const after = new KB(kbPath);
      try {
        expect(after.getSimulation("ds-s001")!.notes).toBe("reviewed in the copy");
        expect(after.getSimulation("ds-s002")!.notes).toBe("kept");
        expect(after.getSimulation("ds-s001")!.metrics.testRmse).toBe(TEST_VALUE);
      } finally {
        after.close();
      }
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});

describe("sandbox mounts of the KB files", () => {
  it("hide kb.sqlite and its WAL files in every namespace, after the bundle restore", () => {
    for (const heldOut of [true, false]) {
    const { dir, kbPath } = bundleWithKb(heldOut);
    const live = new KB(kbPath); // keeps -wal and -shm on disk
    try {
      const pairs = (args: string[]) => args.flatMap((a, i) => (a === "--ro-bind" && args[i + 1] === "/dev/null"
        ? [args[i + 2]!] : []));
      const files = ["kb.sqlite", "kb.sqlite-wal", "kb.sqlite-shm"].map((f) => join(dir, f));
      expect(pairs(agentBundleMounts(dir).args)).toEqual(expect.arrayContaining(files));
      const plan = planAgentSpawn("agent", dir, dir, process.env, undefined);
      const restore = plan.args.findIndex((a, i) => a === "--bind" && plan.args[i + 1] === resolve(dir));
      const masked = plan.args.findIndex((a, i) => a === "/dev/null" && plan.args[i + 1] === resolve(kbPath));
      expect(masked).toBeGreaterThan(-1);
      if (restore > -1) expect(masked).toBeGreaterThan(restore);
      expect(plan.isolation.hidden).toEqual(expect.arrayContaining(files));
      // The copy lives under the agent scratch directory, which no mount blanks after its restore.
      expect(plan.args.some((a) => a.startsWith(resolve(dir, "view")))).toBe(false);
    } finally {
      live.close();
      rmSync(dir, { recursive: true, force: true });
    }
    }
  });
});

describe.skipIf(process.platform === "win32")("every call with the shim points AUTOSIM_INTERNAL_KB at a copy", () => {
  const CLI = resolve(process.cwd(), "dist/cli/index.js");
  let binDir: string;
  let out: string;
  beforeAll(() => {
    if (!existsSync(CLI)) throw new Error(`this suite needs a built CLI at ${CLI}; run \`npm run build\``);
    binDir = mkdtempSync(join(tmpdir(), "autosim-kbview-bin-"));
    out = mkdtempSync(join(tmpdir(), "autosim-kbview-out-"));
    const write = (name: string, body: string) => {
      writeFileSync(join(binDir, name), `#!/bin/sh\n${body}\n`);
      chmodSync(join(binDir, name), 0o755);
    };
    // Records the path it was given, a byte copy of that file, and what the shim answers.
    write("kb-reader",
      "cat > /dev/null\n" +
      'printf "%s" "$AUTOSIM_INTERNAL_KB" > "$AUTOSIM_TEST_OUT/kbpath"\n' +
      'cp "$AUTOSIM_INTERNAL_KB" "$AUTOSIM_TEST_OUT/kbcopy"\n' +
      'autosim simulation show ds-s001 > "$AUTOSIM_TEST_OUT/show.json" 2>&1 || true\n' +
      'autosim simulation note ds-s001 --text "agent note" > /dev/null 2>&1 || true\n' +
      "printf 'def rollout(data, scalars, dt):\\n    return data[-1:]\\n' > simulation.py\n" +
      "printf 'reply\\n' > reply.md");
  });
  afterAll(() => {
    rmSync(binDir, { recursive: true, force: true });
    rmSync(out, { recursive: true, force: true });
  });
  const env = () => ({ PATH: `${binDir}:${process.env.PATH ?? ""}`, AUTOSIM_TEST_OUT: out });

  it("generation: a KB with held-out values is read through the copy; notes and the tool log land in the bundle", async () => {
    const { dir, kbPath } = bundleWithKb(true);
    try {
      await new AgentAnalysis({ kbPath, cliEntry: CLI, env: env(), sandbox: false }).run(ctx("kb-reader"));
      expect(readFileSync(join(out, "kbpath"), "utf8")).not.toBe(kbPath);
      expect(readFileSync(join(out, "kbcopy")).includes(String(TEST_VALUE))).toBe(false);
      const shown = readFileSync(join(out, "show.json"), "utf8");
      expect(shown).toContain(String(VAL_VALUE));
      expect(shown).not.toContain("testRmse");
      // The agent reads the record as JSON: the text output for a person never reaches an agent call.
      expect(JSON.parse(shown).id).toBe("ds-s001");
      expect(readFileSync(join(dir, "tool_calls.log"), "utf8")).toContain("simulation show ds-s001");
      const kb = new KB(kbPath);
      try {
        expect(kb.getSimulation("ds-s001")!.notes).toBe("agent note");
        expect(kb.getSimulation("ds-s001")!.metrics.testRmse).toBe(TEST_VALUE);
      } finally {
        kb.close();
      }
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("generation: a KB without held-out values is read through a copy too; the note still lands", async () => {
    const { dir, kbPath } = bundleWithKb(false);
    try {
      await new AgentAnalysis({ kbPath, cliEntry: CLI, env: env(), sandbox: false }).run(ctx("kb-reader"));
      expect(readFileSync(join(out, "kbpath"), "utf8")).not.toBe(kbPath);
      expect(readFileSync(join(out, "show.json"), "utf8")).toContain(String(VAL_VALUE));
      const kb = new KB(kbPath);
      try {
        expect(kb.getSimulation("ds-s001")!.notes).toBe("agent note");
      } finally {
        kb.close();
      }
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  for (const label of ["selection", "summary"] as const) {
    it(`${label}: a copy with and without held-out values; the note verb refuses`, async () => {
      for (const heldOut of [true, false]) {
        const { dir, kbPath } = bundleWithKb(heldOut);
        try {
          await runAuxCall({ agent: "kb-reader", prompt: "# task\n", label, sandbox: false, cliEntry: CLI,
            kbPath, env: env() });
          expect(readFileSync(join(out, "kbpath"), "utf8")).not.toBe(kbPath);
          expect(readFileSync(join(out, "kbcopy")).includes(String(TEST_VALUE))).toBe(false);
          expect(readFileSync(join(out, "show.json"), "utf8")).toContain(String(VAL_VALUE));
          const kb = new KB(kbPath);
          try {
            expect(kb.getSimulation("ds-s001")!.notes ?? "").not.toBe("agent note");
          } finally {
            kb.close();
          }
          const log = readFileSync(join(dir, "tool_calls.log"), "utf8");
          expect(log).toContain(`simulation show ds-s001\t${label}`);
          expect(log).toContain(`simulation note ds-s001 --text agent note\t${label}`);
        } finally {
          rmSync(dir, { recursive: true, force: true });
        }
      }
    });
  }

  it("selection on a WAL database held open by the run: the shim returns the rows still in the WAL", async () => {
    const { dir, kbPath } = bundleWithKb(false);
    const live = new KB(kbPath);
    try {
      live.addSimulation({ id: "ds-s002", datasetId: "ds", mcTier: "error", metrics: { valRmse: 2 } });
      expect(readFileSync(`${kbPath}-wal`).includes("ds-s002")).toBe(true); // precondition: in the WAL
      writeFileSync(join(binDir, "kb-lister"), "#!/bin/sh\ncat > /dev/null\n" +
        'autosim simulation ls > "$AUTOSIM_TEST_OUT/ls.json" 2>&1 || true\nprintf "reply\\n" > reply.md\n');
      chmodSync(join(binDir, "kb-lister"), 0o755);
      await runAuxCall({ agent: "kb-lister", prompt: "# task\n", label: "selection", sandbox: false,
        cliEntry: CLI, kbPath, env: env() });
      const listed = readFileSync(join(out, "ls.json"), "utf8");
      expect(listed).toContain("ds-s001");
      expect(listed).toContain("ds-s002");
    } finally {
      live.close();
      rmSync(dir, { recursive: true, force: true });
    }
  });
});

/**
 * Inside a real namespace: the agent can neither read nor write the bundle's `kb.sqlite` or its
 * WAL, with or without held-out values in the KB, and the shim still answers from the copy. Needs
 * bubblewrap and the built CLI; skipped on a host without bubblewrap.
 */
describe.skipIf(!bwrapAvailable())("under bwrap: the KB files are hidden from every call", () => {
  const CLI = resolve(process.cwd(), "dist/cli/index.js");
  let binDir: string;
  beforeAll(() => {
    binDir = mkdtempSync(join(tmpdir(), "autosim-kbview-sbx-"));
    writeFileSync(join(binDir, "kb-grep"), [
      "#!/bin/sh",
      "cat >/dev/null",
      "{",
      // A blanked file reads as "Permission denied" (a /dev/null bind); the count is what matters.
      '  echo "raw:"; cat "$AUTOSIM_TEST_BUNDLE/kb.sqlite" "$AUTOSIM_TEST_BUNDLE/kb.sqlite-wal" 2>/dev/null | grep -a -c valRmse',
      // A write through any SQLite client fails: the files are read-only /dev/null binds.
      '  echo "write:"; python3 -c "import sqlite3,sys; c=sqlite3.connect(sys.argv[1]); ' +
        'c.execute(\'UPDATE simulations SET notes=1\'); c.commit(); print(\'WROTE\')" "$AUTOSIM_TEST_BUNDLE/kb.sqlite" 2>/dev/null || echo REFUSED',
      '  echo "shim:"; autosim simulation ls',
      "} > reply.md 2>&1",
      // The bundle is the one directory outside the workdir this namespace can write.
      'cp reply.md "$AUTOSIM_TEST_BUNDLE/reply-copy.md" 2>/dev/null || true',
      "printf 'def rollout(data, scalars, dt):\\n    return data[-1:]\\n' > simulation.py",
      "",
    ].join("\n"));
    chmodSync(join(binDir, "kb-grep"), 0o755);
  });
  afterAll(() => rmSync(binDir, { recursive: true, force: true }));

  for (const heldOut of [true, false]) {
    it(`${heldOut ? "held-out values" : "no held-out values"}: raw reads empty, writes refused, the shim reads`, async () => {
      const { dir, kbPath } = bundleWithKb(heldOut);
      const live = new KB(kbPath);
      try {
        const r = await runAuxCall({ agent: "kb-grep", prompt: "# task\n", label: "summary", sandbox: true,
          cliEntry: CLI, kbPath, bundleDir: dir,
          env: { PATH: `${binDir}:${process.env.PATH ?? ""}`, AUTOSIM_TEST_BUNDLE: dir } });
        expect(r.provenance.sandbox.actual).toBe(true);
        expect(r.text).toContain("ds-s001");
        const hidden = r.provenance.sandbox.isolation?.hidden ?? [];
        expect(hidden).toContain(kbPath);
        expect(r.text).toMatch(/raw:\s*0/);
        expect(r.text).toContain("REFUSED");
        expect(r.text).not.toContain("WROTE");
        const after = new KB(kbPath);
        try {
          expect(after.getSimulation("ds-s001")!.notes ?? "").not.toBe("1");
        } finally {
          after.close();
        }
      } finally {
        live.close();
        rmSync(dir, { recursive: true, force: true });
      }
    });
  }

  it("generation with held-out values: raw reads empty, the shim answers from the copy", async () => {
    const { dir, kbPath } = bundleWithKb(true);
    const live = new KB(kbPath);
    try {
      const r = await new AgentAnalysis({
        kbPath, cliEntry: CLI, sandbox: true,
        env: { PATH: `${binDir}:${process.env.PATH ?? ""}`, AUTOSIM_TEST_BUNDLE: dir },
      }).run(ctx("kb-grep"));
      expect(r.candidate.executionProvenance?.sandbox.actual).toBe(true);
      expect(r.candidate.executionProvenance?.sandbox.isolation?.hidden).toContain(kbPath);
      const reply = readFileSync(join(dir, "reply-copy.md"), "utf8");
      expect(reply).toMatch(/raw:\s*0/);
      expect(reply).toContain("ds-s001");
    } finally {
      live.close();
      rmSync(dir, { recursive: true, force: true });
    }
  });
});
