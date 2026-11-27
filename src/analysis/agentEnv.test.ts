/**
 * The run's evaluation scratch is never advertised to an agent process.
 *
 * `AUTOSIM_INTERNAL_EVAL_SPLIT_CACHE` names the split-decode cache (decoded train and val windows with their
 * targets) and `AUTOSIM_EVAL_SCRATCH_DIR` the per-eval scratch root. The control plane exports both into
 * its own environment for the evaluator, and `buildAgentEnv` forwards `AUTOSIM_*` wholesale, so a
 * selection call was measured printing them with `echo`. Asserted on `buildAgentEnv` and on what a fake
 * agent prints from inside each of the three calls: generation, selection and summary.
 */
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";
import { chmodSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { AGENT_ENV_WITHHELD, AgentAnalysis, buildAgentEnv } from "./agent.js";
import { runAuxCall } from "./auxCall.js";
import { KB } from "../kb/store.js";
import { StubEvalClient } from "../eval/stub.js";
import { runIteration } from "../loop/discovery.js";

const RUN_VALUES = {
  AUTOSIM_INTERNAL_EVAL_SPLIT_CACHE: "/tmp/autosim-split-cache-inline-d-4242",
  AUTOSIM_EVAL_SCRATCH_DIR: "/tmp/autosim-eval-scratch-4242",
  AUTOSIM_APP_DIR: "/apps/autosim-example/autosim",
  AUTOSIM_INTERNAL_PROBLEM_ROOT: "/runs/4242/problem",
} as const;
const CONTROL = "AUTOSIM_TEST_ENV_CONTROL";

let saved: Record<string, string | undefined>;
beforeEach(() => {
  saved = Object.fromEntries([...AGENT_ENV_WITHHELD, CONTROL].map((k) => [k, process.env[k]]));
  Object.assign(process.env, RUN_VALUES, { [CONTROL]: "forwarded" });
});
afterEach(() => {
  for (const [k, v] of Object.entries(saved)) {
    if (v === undefined) delete process.env[k]; else process.env[k] = v;
  }
});

/** Assert a printed environment carries none of the withheld names and does carry the control. */
function expectWithheld(printed: string): void {
  // Precondition: the dump is a real environment listing, not an empty file.
  expect(printed).toContain(`${CONTROL}=forwarded`);
  for (const name of AGENT_ENV_WITHHELD) expect(printed, name).not.toContain(`${name}=`);
  for (const value of Object.values(RUN_VALUES)) expect(printed).not.toContain(value);
}

describe("buildAgentEnv", () => {
  it("lists exactly the two eval-scratch variables, the application directories and the problem root", () => {
    expect([...AGENT_ENV_WITHHELD].sort()).toEqual(Object.keys(RUN_VALUES).sort());
  });

  it("drops them from the control-plane environment and keeps other AUTOSIM_* names", () => {
    const env = buildAgentEnv();
    for (const name of AGENT_ENV_WITHHELD) expect(env, name).not.toHaveProperty(name);
    expect(env[CONTROL]).toBe("forwarded");
  });

  it("drops them from an explicit override as well", () => {
    const env = buildAgentEnv({ AUTOSIM_INTERNAL_EVAL_SPLIT_CACHE: "/override", AUTOSIM_INTERNAL_KB: "/runs/x/kb.sqlite" });
    expect(env).not.toHaveProperty("AUTOSIM_INTERNAL_EVAL_SPLIT_CACHE");
    expect(env.AUTOSIM_INTERNAL_KB).toBe("/runs/x/kb.sqlite");
  });
});

describe.skipIf(process.platform === "win32")("what each agent call can print", () => {
  let binDir: string;
  let dump: string;
  beforeAll(() => {
    binDir = mkdtempSync(join(tmpdir(), "autosim-agentenv-bin-"));
    dump = mkdtempSync(join(tmpdir(), "autosim-agentenv-dump-"));
    const aux = join(binDir, "env-reply");
    writeFileSync(aux, "#!/bin/sh\ncat >/dev/null\nenv | sort > reply.md\n");
    chmodSync(aux, 0o755);
    const gen = join(binDir, "env-generate");
    writeFileSync(gen, [
      "#!/bin/sh",
      "cat >/dev/null",
      'env | sort > "$AUTOSIM_TEST_DUMP/generation-env.txt"',
      "printf 'def rollout(w, s, dt, n):\\n    return w[-1][None].repeat(n, 0)\\n' > simulation.py",
      "",
    ].join("\n"));
    chmodSync(gen, 0o755);
  });
  afterAll(() => {
    rmSync(binDir, { recursive: true, force: true });
    rmSync(dump, { recursive: true, force: true });
  });

  for (const label of ["selection", "summary"] as const) {
    it(`${label}: the reply's printenv has none of them`, async () => {
      const out = await runAuxCall({
        agent: "env-reply", prompt: "# task\n", label, sandbox: false,
        env: { PATH: `${binDir}:${process.env.PATH ?? ""}` },
      });
      expect(out.replySource).toBe("file");
      expect(out.text).toContain(`AUTOSIM_INTERNAL_AGENT_CALL=${label}`);
      expectWithheld(out.text);
    });
  }

  it("generation: the agent's printenv has none of them", async () => {
    const kb = new KB(":memory:");
    kb.addDataset({ id: "d", description: "d", fieldNames: ["u"] });
    try {
      await runIteration({
        kb,
        evalClient: new StubEvalClient(),
        method: new AgentAnalysis({
          sandbox: false,
          env: { PATH: `${binDir}:${process.env.PATH ?? ""}`, AUTOSIM_TEST_DUMP: dump },
        }),
      }, {
        datasetId: "d", agent: "env-generate", iteration: 0,
      });
    } finally {
      kb.close();
    }
    expectWithheld(readFileSync(join(dump, "generation-env.txt"), "utf8"));
  });
});
