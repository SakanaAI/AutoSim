// `autosim doctor` against the interpreter of the test environment and against a missing one.
import { chmodSync, cpSync, mkdtempSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, describe, expect, it } from "vitest";

import { packageRoot } from "../../util/pythonPlane.js";
import { describeChecks, doctor, headlessNodeCheck, juliaCheck } from "./doctor.js";

const dirs: string[] = [];
const tmp = (): string => { const d = realpathSync(mkdtempSync(join(tmpdir(), "doctor-"))); dirs.push(d); return d; };
afterAll(() => { for (const d of dirs) rmSync(d, { recursive: true, force: true }); });

const python = process.env.AUTOSIM_EVAL_PYTHON;
const template = join(packageRoot(), "examples", "damped-wave", "autosim");

describe("autosim doctor", () => {
  it("fails the python check when the interpreter does not run", () => {
    const checks = doctor({}, { HOME: tmp(), PATH: process.env.PATH, AUTOSIM_EVAL_PYTHON: join(tmp(), "missing-python") });
    expect(checks.find((c) => c.name === "python")).toMatchObject({ status: "fail", detail: expect.stringMatching(/does not run/) });
    expect(checks.find((c) => c.name === "node")?.status).toBe("pass");
    // No --agent, no agent.yaml, no launching agent in this environment.
    expect(checks.find((c) => c.name === "agent")).toMatchObject({ status: "warn", detail: expect.stringMatching(/^no agent: .*docs\/coding-agents\.md/) });
    expect(describeChecks(checks)).toMatch(/check\(s\) failed\n$/);
  });

  it.skipIf(!python)("passes the data plane imports and loads an application directory", () => {
    const checks = doctor({ app: [template] }, { HOME: tmp(), PATH: process.env.PATH, AUTOSIM_EVAL_PYTHON: python });
    expect(checks.find((c) => c.name === "python")?.detail).toMatch(/chosen by AUTOSIM_EVAL_PYTHON/);
    expect(checks.find((c) => c.name === "python imports")?.status).toBe("pass");
    expect(["pass", "warn"]).toContain(checks.find((c) => c.name === "sandbox")?.status);
    const app = checks.filter((c) => c.name === "application");
    expect(app[0]).toMatchObject({ status: "pass", detail: expect.stringMatching(/damped-wave at .*: damped_wave/) });
    // The template lies in the repository of this checkout, which also holds the evaluator.
    expect(app[1]).toMatchObject({ status: "warn", detail: expect.stringMatching(/^the AutoSim package lies inside .*, so the sandbox cannot hide/) });
  }, 120_000);

  it("passes an agent command named with --agent", () => {
    const bin = tmp();
    const agent = join(bin, "my-agent");
    writeFileSync(agent, "#!/bin/sh\ncat >/dev/null\n");
    chmodSync(agent, 0o755);
    const checks = doctor({ agent: agent }, { HOME: tmp(), PATH: process.env.PATH, AUTOSIM_EVAL_PYTHON: join(tmp(), "missing-python") });
    expect(checks.find((c) => c.name === "agent")).toMatchObject({ status: "pass", detail: `${agent} (your own adapter); chosen by option` });
    expect(checks.find((c) => c.name === "headless")?.status).toBe("pass");
  });

  it("refuses a directory that is not an application", () => {
    const checks = doctor({ app: [tmp()] }, { HOME: tmp(), PATH: process.env.PATH, AUTOSIM_EVAL_PYTHON: join(tmp(), "missing-python") });
    expect(checks.find((c) => c.name === "application")).toMatchObject({ status: "fail", detail: expect.stringMatching(/no __init__.py/) });
  });

  it("reports Julia as information when it is not set up, and never fails a Python-only setup", () => {
    const want = ["OrdinaryDiffEq", "FFTW"];
    expect(juliaCheck(null, true, want)).toMatchObject({ status: "info", detail: expect.stringMatching(/^not set up/) });
    const julia = { project: "/v/julia_env", depot: "/d", resolved: true, executable: "/j/julia", version: "1.12.7", packages: ["PythonCall", ...want] };
    expect(juliaCheck(julia, true, want)).toMatchObject({ status: "pass", detail: expect.stringContaining("Julia 1.12.7 (/j/julia)") });
    expect(juliaCheck(julia, false, want)).toMatchObject({ status: "warn", detail: expect.stringMatching(/need bubblewrap/) });
    expect(juliaCheck({ ...julia, packages: ["PythonCall"] }, true, want)).toMatchObject({ status: "warn", detail: expect.stringMatching(/missing OrdinaryDiffEq, FFTW/) });
    expect(juliaCheck({ project: "/v/julia_env", depot: "/d", resolved: false }, true, want).status).toBe("warn");
  });

  it("fails when the agent named with --agent cannot run, and only warns when none is named", () => {
    const env = { HOME: tmp(), PATH: "/usr/bin:/bin", AUTOSIM_EVAL_PYTHON: join(tmp(), "missing-python") };
    expect(doctor({ agent: join(tmp(), "no-such-agent") }, env).find((c) => c.name === "agent")?.status).toBe("fail");
    expect(doctor({}, env).find((c) => c.name === "agent")?.status).toBe("warn");
  });

  it.skipIf(!python)("warns per dataset when its data directory does not exist", () => {
    const app = join(tmp(), "autosim");
    cpSync(template, app, { recursive: true });
    rmSync(join(app, "data"), { recursive: true, force: true });
    const checks = doctor({ app: [app] }, { HOME: tmp(), PATH: process.env.PATH, AUTOSIM_EVAL_PYTHON: python });
    expect(checks.find((c) => c.name === "data")).toMatchObject({
      status: "warn", detail: expect.stringMatching(/^damped_wave: the data directory .*autosim\/data\/damped_wave does not exist/),
    });
  }, 120_000);

  it("reports invalid agent.yaml as a failed agent check instead of crashing", () => {
    const app = join(tmp(), "bad-agent-app");
    cpSync(template, app, { recursive: true });
    writeFileSync(join(app, "agent.yaml"), "agent: [not: valid: yaml\n");
    const checks = doctor({ app: [app] }, { HOME: tmp(), PATH: process.env.PATH, AUTOSIM_EVAL_PYTHON: join(tmp(), "missing-python") });
    expect(checks.find((c) => c.name === "agent")).toMatchObject({
      status: "fail", detail: expect.stringMatching(/agent\.yaml/),
    });
  });

  it("checks that the node first on PATH meets the headless CLI", () => {
    const fakeNode = (version: string): string => {
      const bin = tmp();
      writeFileSync(join(bin, "node"), `#!/bin/sh\necho ${version}\n`);
      chmodSync(join(bin, "node"), 0o755);
      return bin;
    };
    expect(headlessNodeCheck({ PATH: fakeNode("v22.18.0") })).toMatchObject({ status: "pass", detail: expect.stringMatching(/^v22\.18\.0 on PATH meets the headless CLI/) });
    expect(headlessNodeCheck({ PATH: fakeNode("v20.11.1") })).toMatchObject({ status: "fail", detail: expect.stringMatching(/^v20\.11\.1 on PATH is older than the headless CLI needs/) });
    expect(headlessNodeCheck({ PATH: tmp() })).toMatchObject({ status: "fail", detail: expect.stringMatching(/no working `node` on PATH/) });
  });
});
