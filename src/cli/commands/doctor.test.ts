// `autosim doctor` against the interpreter of the test environment and against a missing one.
import { chmodSync, cpSync, mkdtempSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, describe, expect, it } from "vitest";

import { packageRoot } from "../../util/pythonPlane.js";
import { describeChecks, doctor, headlessEngines, headlessNodeCheck, juliaCheck, nodeSatisfies } from "./doctor.js";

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

  it("reads engines.node ranges exactly and refuses syntax it cannot read", () => {
    const cases: [string, string, boolean][] = [
      ["v22.18.0", ">=22", true], ["v21.9.0", ">=22", false], ["v22.12.9", ">=22.13", false], ["v22.13.0", ">=22.13", true],
      ["v22.13.0", ">=22.13.1", false], ["v25.0.0", ">=22.13 <25", false], ["v24.9.9", ">=22.13 <25", true],
      ["v21.0.0", "^20.19 || >=22.12", false], ["v20.19.0", "^20.19 || >=22.12", true], ["v22.12.0", "^20.19 || >=22.12", true],
      ["v23.0.0", "^22.0.0", false], ["v22.5.1", "^22.0.0", true],
    ];
    for (const [version, range, expected] of cases) expect([version, range, nodeSatisfies(version, range)]).toEqual([version, range, expected]);
    expect(() => nodeSatisfies("v22.0.0", "~22")).toThrow(/unsupported engines\.node syntax/);
    expect(() => nodeSatisfies("v22.0.0", "*")).toThrow(/unsupported/);
    expect(() => nodeSatisfies("v22.0.0", "<=24")).toThrow(/needs a full version/);
    expect(() => nodeSatisfies("nonsense", ">=22")).toThrow(/cannot read the Node version/);
  });

  it("checks that the node first on PATH meets the headless CLI", () => {
    const fakeNode = (body: string): string => {
      const bin = tmp();
      writeFileSync(join(bin, "node"), `#!/bin/sh\n${body}\n`);
      chmodSync(join(bin, "node"), 0o755);
      return bin;
    };
    const headless = join(packageRoot(), "node_modules", ".bin", "headless");
    // The engines of the bundled headless package.
    expect(headlessNodeCheck({ PATH: fakeNode("echo v22.18.0") }, headless)).toMatchObject({ status: "pass", detail: expect.stringMatching(/^v22\.18\.0 on PATH meets the headless CLI/) });
    expect(headlessNodeCheck({ PATH: fakeNode("echo v20.11.1") }, headless)).toMatchObject({ status: "fail", detail: expect.stringMatching(/^v20\.11\.1 on PATH does not meet the headless CLI/) });
    expect(headlessNodeCheck({ PATH: tmp() }, headless)).toMatchObject({ status: "fail", detail: expect.stringMatching(/no working `node` on PATH/) });
    // The other probe outcomes, with the engines given.
    expect(headlessNodeCheck({ PATH: fakeNode("echo broken >&2; exit 3") }, headless, ">=22")).toMatchObject({ status: "fail", detail: expect.stringMatching(/no working `node` on PATH \(broken\)/) });
    expect(headlessNodeCheck({ PATH: fakeNode("echo garbage") }, headless, ">=22")).toMatchObject({ status: "fail", detail: expect.stringMatching(/cannot read the Node version/) });
    expect(headlessNodeCheck({ PATH: fakeNode("echo v22.13.0") }, headless, ">=22.13.1")).toMatchObject({ status: "fail" });
    expect(headlessNodeCheck({ PATH: fakeNode("echo v22.13.0") }, headless, "~22")).toMatchObject({ status: "fail", detail: expect.stringMatching(/unsupported engines\.node syntax/) });
    expect(headlessNodeCheck({ PATH: fakeNode("echo v22.13.0") }, headless, null)).toMatchObject({ status: "info" });
    // The whole environment reaches the probe (version managers select a Node by variables), NODE_OPTIONS does not.
    expect(headlessNodeCheck({ PATH: fakeNode('test "$PROBE_VERSION" = v23.1.0 && test -z "$NODE_OPTIONS" && echo v23.1.0'), PROBE_VERSION: "v23.1.0", NODE_OPTIONS: "--no-warnings" }, headless, ">=22")).toMatchObject({ status: "pass" });
    // The engines come from the package of the binary given.
    expect(() => headlessEngines(join(tmp(), "headless"))).toThrow();
  });

  it("lists the headless node check in the checks of a run", () => {
    const checks = doctor({}, { HOME: tmp(), PATH: process.env.PATH });
    expect(checks.map((c) => c.name)).toContain("headless node");
    expect(checks.findIndex((c) => c.name === "headless node")).toBe(checks.findIndex((c) => c.name === "headless") + 1);
  });
});
