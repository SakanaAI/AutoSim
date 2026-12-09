// `autosim doctor` against the interpreter of the test environment and against a missing one.
import { chmodSync, cpSync, existsSync, mkdtempSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, describe, expect, it } from "vitest";

import { headlessBinary } from "../../agents/spec.js";
import { packageRoot } from "../../util/pythonPlane.js";
import {
  describeChecks, doctor, headlessEngines, headlessNodeCheck, juliaCheck, liveAgentCheck, reinstallFix, type LiveCall, type LiveRunner,
} from "./doctor.js";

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
    expect(app[1]?.fix).toContain(`cd ${packageRoot()} && npm ci && npm pack && npm install -g ./autosim-*.tgz`);
  }, 120_000);

  it("names the tarball install of docs/install.md, never an npm package named autosim", () => {
    const installed = tmp();
    expect(reinstallFix(installed)).toBe(
      "git clone https://github.com/SakanaAI/AutoSim && cd AutoSim && npm ci && npm pack && npm install -g ./autosim-*.tgz   (docs/install.md, step 2)");
    const checkout = tmp();
    writeFileSync(join(checkout, ".git"), "gitdir: elsewhere\n");
    expect(reinstallFix(checkout)).toBe(`cd ${checkout} && npm ci && npm run build`);
  });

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
      // The application's one staging script, given the data root (the parent of the dataset's directory).
      fix: `eval "$(autosim setup --show)" && "$AUTOSIM_EVAL_PYTHON" ${join(app, "tools", "stage_damped_wave.py")} ${join(app, "data")}`,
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

  it("gives every fail and warn line a fix and prints it under the line", () => {
    const env = { HOME: tmp(), PATH: "/usr/bin:/bin", AUTOSIM_EVAL_PYTHON: join(tmp(), "missing-python") };
    for (const o of [{}, { agent: join(tmp(), "no-such-agent") }, { agent: "claude:some-model" }, { app: [tmp()] }]) {
      const checks = doctor({ ...o, live: false }, env);
      const flagged = checks.filter((c) => c.status === "fail" || c.status === "warn");
      expect(flagged.length).toBeGreaterThan(0);
      for (const c of flagged) expect(c, c.name).toMatchObject({ fix: expect.stringMatching(/\S/) });
    }
    // A harness that is not installed: its install command.
    expect(doctor({ agent: "claude:some-model", live: false }, env).find((c) => c.name === "agent")?.fix).toBe("npm install -g @anthropic-ai/claude-code");
    // A repository given in place of its autosim/ directory.
    const repo = tmp();
    cpSync(template, join(repo, "autosim"), { recursive: true });
    expect(doctor({ app: [repo], live: false }, env).find((c) => c.name === "application")?.fix).toBe(`autosim doctor --app ${join(repo, "autosim")}`);
    const text = describeChecks([
      { name: "python", status: "fail", detail: "does not run", fix: "autosim setup" },
      { name: "agent", status: "pass", detail: "ok", fix: "never printed for a pass" },
    ]);
    expect(text).toBe("fail  python  does not run\n              fix: autosim setup\npass  agent   ok\n1 check(s) failed\n");
  });

  describe("the live call of a named agent", () => {
    const call = (over: Partial<LiveCall>): LiveCall => ({ status: 0, stdout: "", stderr: "", seconds: 2.5, ...over });
    /** A stand-in for the adapter: records the call, writes `reply` as the reply file, returns `result`. */
    const recorder = (result: LiveCall, reply?: string) => {
      const seen: { command: string; env: NodeJS.ProcessEnv; cwd: string; input: string }[] = [];
      const run: LiveRunner = (command, o) => {
        seen.push({ command, env: o.env, cwd: o.cwd, input: o.input });
        if (reply !== undefined) writeFileSync(join(o.cwd, String(o.env.AUTOSIM_INTERNAL_AGENT_REPLY_FILE)), reply);
        return result;
      };
      return { run, seen };
    };
    const env = { PATH: "/bin", HOME: "/home/u", NODE_OPTIONS: "--x" };

    it("passes a reply from the adapter in reply mode, in a temporary directory, without NODE_OPTIONS", () => {
      const { run, seen } = recorder(call({ stdout: "OK\n{\"input_tokens\": 9, \"output_tokens\": 1}\n" }), "OK\n");
      expect(liveAgentCheck("codex:gpt-x@high", env, run))
        .toEqual({ name: "agent live", status: "pass", detail: "codex:gpt-x@high replied in 2.5 s (one call through the agent adapter)" });
      const [c] = seen;
      expect(c!.command).toBe(join(packageRoot(), "adapters", "headless.sh"));
      expect(c!.input).toMatch(/^Reply with the single word OK/);
      expect(c!.env).toMatchObject({
        AUTOSIM_INTERNAL_AGENT_HARNESS: "codex", AUTOSIM_INTERNAL_AGENT_MODEL: "gpt-x", AUTOSIM_INTERNAL_AGENT_EFFORT: "high",
        AUTOSIM_AGENT_BUDGET_SECONDS: "120", AUTOSIM_INTERNAL_AGENT_REPLY_FILE: "reply.md", HOME: "/home/u",
      });
      expect(c!.env.NODE_OPTIONS).toBeUndefined();
      expect(existsSync(c!.cwd)).toBe(false);
    });

    it("fails a refused login with the provider's words, read from the adapter's marker, and the login command", () => {
      const stdout = "AUTOSIM_INTERNAL_AGENT_AUTH_FAILED 2026-12-04T03:28:40Z 401 Unauthorized: Missing bearer or basic authentication in header\n";
      expect(liveAgentCheck("codex:gpt-x", env, recorder(call({ status: 77, stdout })).run)).toEqual({
        name: "agent live", status: "fail",
        detail: "codex:gpt-x refused the login: 401 Unauthorized: Missing bearer or basic authentication in header",
        fix: "log in again with `codex login`, or set OPENAI_API_KEY",
      });
      // Exit 77 alone: the adapter's stderr names the cause.
      expect(liveAgentCheck("claude:haiku", env, recorder(call({ status: 77, stderr: "OAuth access token has expired\n" })).run))
        .toMatchObject({ status: "fail", detail: "claude:haiku refused the login: OAuth access token has expired", fix: expect.stringMatching(/claude auth login/) });
    });

    it("fails a model the agent does not know with the agent's words and where to list and set models", () => {
      const stdout = "AUTOSIM_INTERNAL_AGENT_MODEL_NOT_FOUND 2026-12-06T09:04:44Z The 'gpt-x' model is not supported when using Codex with a ChatGPT account.\n";
      expect(liveAgentCheck("codex:gpt-x@high", env, recorder(call({ status: 78, stdout, stderr: "headless-codex: model not found: ...\n" })).run)).toEqual({
        name: "agent live", status: "fail",
        detail: "codex:gpt-x@high: The 'gpt-x' model is not supported when using Codex with a ChatGPT account.",
        fix: "the model 'gpt-x' is not one Codex CLI can use with your login: list the models (start `codex` and type /model), " +
          "name one with --agent codex:<model>@high or as model: in agent.yaml (docs/coding-agents.md), check it with " +
          "`autosim doctor --agent codex:<model>@high`",
      });
    });

    it("fails a usage limit, a missing agent CLI, no reply and another error with the step to take", () => {
      const repeat = `${headlessBinary()} codex --model gpt-x --prompt 'Reply with OK'`;
      expect(liveAgentCheck("codex:gpt-x", env, recorder(call({ status: 75, stdout: "AUTOSIM_INTERNAL_AGENT_USAGE_LIMIT 2026-12-04T09:00:00Z weekly limit reached\n" })).run))
        .toMatchObject({ status: "fail", detail: expect.stringMatching(/usage limit: weekly limit reached$/), fix: expect.stringMatching(/2026-12-04T09:00:00Z/) });
      expect(liveAgentCheck("codex:gpt-x", env, recorder(call({ status: 1, stdout: "AUTOSIM_INTERNAL_AGENT_EXEC_FAILED provider=codex attempt=1 prompt_bytes=80 codex: not found\n" })).run))
        .toMatchObject({ status: "fail", detail: "codex:gpt-x: codex: not found", fix: "npm install -g @openai/codex" });
      expect(liveAgentCheck("codex:gpt-x", env, recorder(call({ status: 0, stdout: "" })).run))
        .toMatchObject({ status: "fail", detail: "codex:gpt-x returned no reply (the adapter ended after 2.5 s)", fix: expect.stringContaining(repeat) });
      expect(liveAgentCheck("codex:gpt-x", env, recorder(call({ status: 2, stderr: "model gpt-x does not exist\n" })).run))
        .toMatchObject({ status: "fail", detail: "codex:gpt-x call failed (exit 2): model gpt-x does not exist", fix: expect.stringContaining(repeat) });
      expect(liveAgentCheck("codex:gpt-x", env, recorder(call({ status: null, error: "spawnSync /bin/sh ETIMEDOUT" })).run))
        .toMatchObject({ status: "fail", detail: expect.stringMatching(/gave no reply within 120 s/), fix: expect.stringContaining(repeat) });
    });

    it("runs only for a named agent that resolves to a harness, after the agent line, through the adapter", () => {
      const bin = tmp();
      writeFileSync(join(bin, "claude"), "#!/bin/sh\necho 1.0.0\n");
      chmodSync(join(bin, "claude"), 0o755);
      // A stand-in adapter (the test seam of src/agents/spec.ts): replies OK, or refuses the login as the shipped adapter does.
      const adapters = tmp();
      const adapter = (body: string): void => { writeFileSync(join(adapters, "headless.sh"), `#!/bin/sh\ncat >/dev/null\n${body}\n`); chmodSync(join(adapters, "headless.sh"), 0o755); };
      const base = { HOME: tmp(), PATH: `${bin}:${process.env.PATH}`, AUTOSIM_EVAL_PYTHON: join(tmp(), "missing-python"), AUTOSIM_TEST_ADAPTER_DIR: adapters };
      adapter('test "$AUTOSIM_INTERNAL_AGENT_MODEL" = haiku && printf "OK\\n" > "$AUTOSIM_INTERNAL_AGENT_REPLY_FILE" && cat "$AUTOSIM_INTERNAL_AGENT_REPLY_FILE"');
      const checks = doctor({ agent: "claude:haiku" }, base);
      expect(checks.findIndex((c) => c.name === "agent live")).toBe(checks.findIndex((c) => c.name === "agent") + 1);
      expect(checks.find((c) => c.name === "agent live")).toMatchObject({ status: "pass" });
      adapter('echo "AUTOSIM_INTERNAL_AGENT_AUTH_FAILED 2026-12-04T00:00:00Z Failed to authenticate. API Error: 401"; exit 77');
      expect(doctor({ agent: "claude:haiku" }, base).find((c) => c.name === "agent live"))
        .toMatchObject({ status: "fail", detail: "claude:haiku refused the login: Failed to authenticate. API Error: 401", fix: expect.stringMatching(/claude auth login/) });
      expect(doctor({ agent: "claude:haiku", live: false }, base).some((c) => c.name === "agent live")).toBe(false);
      // No agent named (and none detected): no call.
      const { run, seen } = recorder(call({}), "OK");
      expect(doctor({ live: run }, base).some((c) => c.name === "agent live")).toBe(false);
      expect(seen).toHaveLength(0);
    });
  });
});
