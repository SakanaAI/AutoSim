// The agent of a run: spec strings, detection of the launching agent, the application's agent.yaml,
// and the resolution order (option, configuration, detected, else an error naming the guide). Every
// environment is injected; nothing here starts a harness.

import { chmodSync, existsSync, mkdirSync, mkdtempSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it } from "vitest";

import { detectLaunchingAgents } from "./detect.js";
import { AgentResolutionError, describeRunAgents, resolveRunAgents } from "./resolve.js";
import { adapterDir, agentTarget, formatAgentSpec, headlessBinary, normalizeAgentSpec, parseAgentSpec, targetEnv } from "./spec.js";
import { packageRoot } from "../util/pythonPlane.js";
import { applicationAgentConfig, parseAgentConfig } from "../config/agent.js";

const roots: string[] = [];
afterEach(() => { for (const r of roots.splice(0)) rmSync(r, { recursive: true, force: true }); });

function scratch(): string {
  const r = realpathSync(mkdtempSync(join(tmpdir(), "autosim-agents-")));
  roots.push(r);
  return r;
}

/** A PATH directory with fake harness binaries that answer `--version`. */
function fakeBin(names: string[]): string {
  const bin = join(scratch(), "bin");
  mkdirSync(bin);
  for (const n of names) {
    writeFileSync(join(bin, n), `#!/bin/sh\necho "${n} 9.9.9"\n`);
    chmodSync(join(bin, n), 0o755);
  }
  return bin;
}

/** An application directory with an agent.yaml. */
function appWith(yaml: string): string {
  const dir = join(scratch(), "autosim");
  mkdirSync(dir);
  writeFileSync(join(dir, "__init__.py"), "");
  writeFileSync(join(dir, "agent.yaml"), yaml);
  return dir;
}

describe("agent spec strings", () => {
  it("parses a harness with model and effort, keeping colons and slashes in the model", () => {
    expect(parseAgentSpec("claude")).toEqual({ kind: "harness", harness: "claude", model: null, effort: null });
    expect(parseAgentSpec("claude:claude-opus-5-5@xhigh"))
      .toEqual({ kind: "harness", harness: "claude", model: "claude-opus-5-5", effort: "xhigh" });
    expect(parseAgentSpec("codex@high")).toEqual({ kind: "harness", harness: "codex", model: null, effort: "high" });
    expect(parseAgentSpec("opencode:ollama/qwen3:32b"))
      .toEqual({ kind: "harness", harness: "opencode", model: "ollama/qwen3:32b", effort: null });
    expect(parseAgentSpec("antigravity:gemini-3-pro"))
      .toEqual({ kind: "harness", harness: "antigravity", model: "gemini-3-pro", effort: null });
    expect(parseAgentSpec("sakana:fugu-max@high"))
      .toEqual({ kind: "harness", harness: "sakana", model: "fugu-max", effort: "high" });
  });

  it("keeps an `@` that is not an effort word in the model (Vertex model ids)", () => {
    expect(parseAgentSpec("claude:claude-opus-4@20251101"))
      .toEqual({ kind: "harness", harness: "claude", model: "claude-opus-4@20251101", effort: null });
  });

  it("treats anything else as a command, and makes command paths absolute", () => {
    expect(parseAgentSpec("my-agent")).toEqual({ kind: "command", command: "my-agent" });
    expect(parseAgentSpec("./bin/run.sh")).toEqual({ kind: "command", command: "./bin/run.sh" });
    expect(normalizeAgentSpec("./bin/run.sh", "/work/app")).toBe("/work/app/bin/run.sh");
    expect(normalizeAgentSpec("my-agent", "/work/app")).toBe("my-agent");
    expect(normalizeAgentSpec(" codex:gpt-x@low ", "/work")).toBe("codex:gpt-x@low");
  });

  it("formats what it parses", () => {
    for (const s of ["claude", "codex:gpt-x", "gemini@low", "pi:openai/gpt-x@high", "antigravity:gemini-3-pro", "sakana:fugu-max@high", "/abs/agent"]) {
      expect(formatAgentSpec(parseAgentSpec(s))).toBe(s);
    }
  });

  it("maps every harness to the headless adapter with its environment, and a command to itself", () => {
    const bin = fakeBin(["headless"]);
    const env = { AUTOSIM_TEST_ADAPTER_DIR: "/pkg/adapters", PATH: bin, AUTOSIM_HEADLESS_BIN: join(bin, "headless") };
    expect(agentTarget("claude:m@high", env)).toMatchObject({
      command: "/pkg/adapters/headless.sh", harness: "claude", headless: join(bin, "headless"),
      env: { AUTOSIM_INTERNAL_AGENT_HARNESS: "claude", AUTOSIM_INTERNAL_AGENT_MODEL: "m", AUTOSIM_INTERNAL_AGENT_EFFORT: "high", AUTOSIM_HEADLESS_BIN: join(bin, "headless") },
    });
    expect(agentTarget("gemini:g", env)).toMatchObject({
      command: "/pkg/adapters/headless.sh", env: { AUTOSIM_INTERNAL_AGENT_HARNESS: "gemini", AUTOSIM_INTERNAL_AGENT_MODEL: "g" },
    });
    expect(agentTarget("/abs/agent", env)).toEqual({
      command: "/abs/agent", env: {}, harness: null, model: null, effort: null, headless: null,
    });
  });

  it("finds the headless CLI by AUTOSIM_HEADLESS_BIN, else the package's dependency, else PATH", () => {
    const bin = fakeBin(["headless"]);
    const other = fakeBin(["headless"]);
    expect(headlessBinary({ AUTOSIM_HEADLESS_BIN: join(other, "headless"), PATH: bin })).toBe(join(other, "headless"));
    const bundled = join(packageRoot(), "node_modules", ".bin", "headless");
    expect(headlessBinary({ PATH: bin })).toBe(existsSync(bundled) ? bundled : join(bin, "headless"));
  });

  it("finds the shipped adapters at the package root", () => {
    expect(adapterDir({})).toBe(realpathSync(join(packageRoot(), "adapters")));
  });

  it("removes adapter variables a target does not set from the spawn environment", () => {
    const env = targetEnv(agentTarget("/abs/agent", { AUTOSIM_TEST_ADAPTER_DIR: "/a" }),
      { PATH: "/bin", AUTOSIM_INTERNAL_AGENT_MODEL: "ambient", AUTOSIM_INTERNAL_AGENT_EFFORT: "max", AUTOSIM_INTERNAL_AGENT_HARNESS: "x", AUTOSIM_HEADLESS_BIN: "/h" });
    expect(env).toEqual({ PATH: "/bin", AUTOSIM_HEADLESS_BIN: "/h" });
  });
});

describe("detection of the launching agent", () => {
  it("reads Claude Code's markers, its effort, and the model only when the user set one", () => {
    expect(detectLaunchingAgents({ CLAUDECODE: "1", AI_AGENT: "claude-code_2-1-332_agent", CLAUDE_EFFORT: "xhigh" }))
      .toEqual([{ harness: "claude", model: null, effort: "xhigh", variables: ["CLAUDECODE", "AI_AGENT", "CLAUDE_EFFORT"] }]);
    expect(detectLaunchingAgents({ CLAUDECODE: "1", ANTHROPIC_MODEL: "claude-opus-5-5" }))
      .toEqual([{ harness: "claude", model: "claude-opus-5-5", effort: null, variables: ["CLAUDECODE", "ANTHROPIC_MODEL"] }]);
  });

  it("reads Codex CLI, Gemini CLI, OpenCode and Pi", () => {
    expect(detectLaunchingAgents({ CODEX_THREAD_ID: "0199-abcd" }).map((d) => d.harness)).toEqual(["codex"]);
    expect(detectLaunchingAgents({ GEMINI_CLI: "1", GEMINI_MODEL: "gemini-x" }))
      .toEqual([{ harness: "gemini", model: "gemini-x", effort: null, variables: ["GEMINI_CLI", "GEMINI_MODEL"] }]);
    expect(detectLaunchingAgents({ OPENCODE: "1", AGENT: "1" }).map((d) => d.harness)).toEqual(["opencode"]);
    expect(detectLaunchingAgents({ PI_CODING_AGENT: "true" }).map((d) => d.harness)).toEqual(["pi"]);
  });

  it("detects nothing in a plain shell, and ignores markers with other values", () => {
    expect(detectLaunchingAgents({ PATH: "/bin", HOME: "/home/u" })).toEqual([]);
    expect(detectLaunchingAgents({ CLAUDECODE: "0", GEMINI_CLI: "", AI_AGENT: "other-tool" })).toEqual([]);
  });

  it("drops an effort that is not a lower-case word", () => {
    expect(detectLaunchingAgents({ CLAUDECODE: "1", CLAUDE_EFFORT: "x high" })[0]?.effort).toBeNull();
  });
});

describe("the application's agent.yaml", () => {
  it("accepts a spec string or the long form", () => {
    expect(parseAgentConfig("agent: claude:m1@high\n", "/app/autosim/agent.yaml"))
      .toMatchObject({ agent: "claude:m1@high" });
    expect(parseAgentConfig("agent:\n  harness: claude\n  model: m1\n  effort: xhigh\n", "/app/autosim/agent.yaml"))
      .toMatchObject({ agent: "claude:m1@xhigh" });
  });

  it("resolves a command relative to the file", () => {
    expect(parseAgentConfig("agent:\n  command: bin/run.sh\n", "/app/autosim/agent.yaml").agent)
      .toBe("/app/autosim/bin/run.sh");
  });

  it("refuses unknown harnesses, unknown keys, and a command with a model, naming the file", () => {
    expect(() => parseAgentConfig("agent:\n  harness: nope\n", "/a/agent.yaml")).toThrow(/\/a\/agent.yaml.*unknown harness 'nope'/);
    expect(() => parseAgentConfig("agent:\n  harnes: claude\n", "/a/agent.yaml")).toThrow(/\/a\/agent.yaml/);
    expect(() => parseAgentConfig("agent:\n  command: x\n  model: m\n", "/a/agent.yaml")).toThrow(/model and effort apply to a harness/);
    expect(() => parseAgentConfig("aux: claude\n", "/a/agent.yaml")).toThrow(/agent/);
    expect(() => parseAgentConfig("agent: claude:m\naux:\n  model: m2\n", "/a/agent.yaml")).toThrow(/\/a\/agent.yaml/);
  });

  it("is read from the loaded application directories", () => {
    const dir = appWith("agent: codex:gpt-x\n");
    expect(applicationAgentConfig({ AUTOSIM_APP_DIR: dir })?.agent).toBe("codex:gpt-x");
    expect(applicationAgentConfig({})).toBeNull();
  });
});

describe("resolution order", () => {
  const adapters = { AUTOSIM_TEST_ADAPTER_DIR: join(process.cwd(), "adapters") };
  /** A HOME whose Claude Code settings name a default model. */
  function homeWith(settings: Record<string, string>): string {
    const home = scratch();
    for (const [rel, text] of Object.entries(settings)) {
      mkdirSync(join(home, rel, ".."), { recursive: true });
      writeFileSync(join(home, rel), text);
    }
    return home;
  }

  it("takes the option first, and spawns the headless adapter", () => {
    const bin = fakeBin(["claude", "codex", "headless"]);
    const dir = appWith("agent: codex:gpt-x\n");
    const a = resolveRunAgents({
      agent: "claude:m1", needAgent: true, probe: false,
      env: { ...adapters, PATH: bin, AUTOSIM_APP_DIR: dir, CODEX_THREAD_ID: "t", AUTOSIM_HEADLESS_BIN: join(bin, "headless") },
    });
    expect(a.main).toMatchObject({ spec: "claude:m1", source: "option", harness: "claude", model: "m1", modelFrom: "--agent" });
    expect(a.main.command).toBe(join(process.cwd(), "adapters", "headless.sh"));
    expect(a.main.commandSha256).toMatch(/^[0-9a-f]{64}$/);
    expect(a.main.harnessBinary?.path).toBe(join(bin, "claude"));
    expect(a.main.headless?.path).toBe(join(bin, "headless"));
  });

  it("takes the application's agent.yaml next", () => {
    const bin = fakeBin(["claude", "headless"]);
    const dir = appWith("agent:\n  harness: claude\n  model: m1\n");
    const a = resolveRunAgents({ needAgent: true, probe: false, env: { ...adapters, PATH: bin, AUTOSIM_APP_DIR: dir, CLAUDECODE: "1" } });
    expect(a.main).toMatchObject({ spec: "claude:m1", source: "configuration", modelFrom: join(dir, "agent.yaml") });
    expect(a.main.configuration?.path).toBe(join(dir, "agent.yaml"));
  });

  it("detects the launching agent last, with the model of the harness's settings and the session's effort", () => {
    const bin = fakeBin(["claude", "headless"]);
    const home = homeWith({ ".claude/settings.json": JSON.stringify({ model: "claude-settings-model", theme: "dark" }) });
    const a = resolveRunAgents({ needAgent: true, env: { ...adapters, PATH: bin, HOME: home, CLAUDECODE: "1", CLAUDE_EFFORT: "high" } });
    expect(a.main).toMatchObject({ spec: "claude:claude-settings-model@high", source: "detected", model: "claude-settings-model",
      modelFrom: join(home, ".claude", "settings.json"), effort: "high", detectedFrom: ["CLAUDECODE", "CLAUDE_EFFORT"] });
    expect(a.main.harnessBinary?.version).toBe("claude 9.9.9");
    expect(describeRunAgents(a)[0]).toBe(
      `[agent] calls: Claude Code (claude), model claude-settings-model (from ${join(home, ".claude", "settings.json")}), ` +
      "effort high; chosen by detected (CLAUDECODE, CLAUDE_EFFORT)");
  });

  it("prefers the harness's model variable, and takes the model of Codex's config.toml, Antigravity's settings.json, and Sakana Code's state.json", () => {
    const bin = fakeBin(["claude", "codex", "agy", "sakana", "headless"]);
    const home = homeWith({
      ".codex/config.toml": "# c\nmodel = \"gpt-config\"\n[profiles.x]\nmodel = \"other\"\n",
      ".gemini/antigravity-cli/settings.json": JSON.stringify({ model: "antigravity-default-model" }),
      ".sakana/state.json": JSON.stringify({ model: "fugu-max", reasoningEffort: "high" }),
    });
    const claude = resolveRunAgents({ needAgent: true, probe: false,
      env: { ...adapters, PATH: bin, HOME: home, CLAUDECODE: "1", ANTHROPIC_MODEL: "from-env" } });
    expect(claude.main).toMatchObject({ spec: "claude:from-env", modelFrom: "ANTHROPIC_MODEL" });
    const codex = resolveRunAgents({ agent: "codex", needAgent: true, probe: false, env: { ...adapters, PATH: bin, HOME: home } });
    expect(codex.main).toMatchObject({ spec: "codex:gpt-config", modelFrom: join(home, ".codex", "config.toml") });
    const agy = resolveRunAgents({ agent: "antigravity", needAgent: true, probe: false, env: { ...adapters, PATH: bin, HOME: home } });
    expect(agy.main).toMatchObject({
      spec: "antigravity:antigravity-default-model",
      harness: "antigravity",
      model: "antigravity-default-model",
      modelFrom: join(home, ".gemini", "antigravity-cli", "settings.json"),
    });
    expect(agy.main.harnessBinary?.path).toBe(join(bin, "agy"));
    const sakanaFromHome = resolveRunAgents({ agent: "sakana", needAgent: true, probe: false, env: { ...adapters, PATH: bin, HOME: home } });
    expect(sakanaFromHome.main).toMatchObject({
      spec: "sakana:fugu-max",
      harness: "sakana",
      model: "fugu-max",
      modelFrom: join(home, ".sakana", "state.json"),
    });
    expect(sakanaFromHome.main.harnessBinary?.path).toBe(join(bin, "sakana"));
    const customSakanaHome = homeWith({ "state.json": JSON.stringify({ model: "sakana-custom" }) });
    const sakanaFromCustomHome = resolveRunAgents({
      agent: "sakana", needAgent: true, probe: false, env: { ...adapters, PATH: bin, HOME: scratch(), SAKANA_HOME: customSakanaHome },
    });
    expect(sakanaFromCustomHome.main).toMatchObject({
      spec: "sakana:sakana-custom",
      modelFrom: join(customSakanaHome, "state.json"),
    });
    const sakanaFromEnv = resolveRunAgents({
      agent: "sakana", needAgent: true, probe: false, env: { ...adapters, PATH: bin, HOME: home, SAKANA_MODEL: "fugu-from-env" },
    });
    expect(sakanaFromEnv.main).toMatchObject({ spec: "sakana:fugu-from-env", modelFrom: "SAKANA_MODEL" });
  });

  it("stops in one line that says how to set the model when no source has one", () => {
    const bin = fakeBin(["claude", "agy", "sakana", "headless"]);
    expect(() => resolveRunAgents({ agent: "claude", needAgent: true, probe: false, env: { ...adapters, PATH: bin, HOME: scratch() } }))
      .toThrow(/^agent 'claude': no model for Claude Code; name one with --agent claude:<model> or `model:` in the application's agent\.yaml, or set `model` in ~\/\.claude\/settings\.json \(docs\/coding-agents\.md\)$/);
    expect(() => resolveRunAgents({ agent: "antigravity", needAgent: true, probe: false, env: { ...adapters, PATH: bin, HOME: scratch() } }))
      .toThrow(/^agent 'antigravity': no model for Antigravity; name one with --agent antigravity:<model> or `model:` in the application's agent\.yaml, or set `model` in ~\/\.gemini\/antigravity-cli\/settings\.json \(docs\/coding-agents\.md\)$/);
    expect(() => resolveRunAgents({ agent: "sakana", needAgent: true, probe: false, env: { ...adapters, PATH: bin, HOME: scratch() } }))
      .toThrow(/^agent 'sakana': no model for Sakana Code; name one with --agent sakana:<model> or `model:` in the application's agent\.yaml, or set `SAKANA_MODEL` or `model` in ~\/\.sakana\/state\.json \(set with `\/model` in `sakana`\) \(docs\/coding-agents\.md\)$/);
  });

  it("drops a launching session's effort the headless CLI cannot pass, and refuses one the user named", () => {
    const bin = fakeBin(["claude", "headless"]);
    const env = { ...adapters, PATH: bin, HOME: scratch() };
    const a = resolveRunAgents({ needAgent: true, probe: false, env: { ...env, CLAUDECODE: "1", ANTHROPIC_MODEL: "m", CLAUDE_EFFORT: "max" } });
    expect(a.main).toMatchObject({ spec: "claude:m", effort: null });
    expect(a.main.effortNote).toMatch(/effort max cannot be passed through the headless CLI/);
    expect(() => resolveRunAgents({ agent: "claude:m@max", needAgent: true, probe: false, env }))
      .toThrow(/effort max is not one the headless CLI passes on \(low, medium, high, xhigh\)/);
  });

  it("fails in one line that names the guide when nothing names an agent", () => {
    const run = () => resolveRunAgents({ needAgent: true, env: { ...adapters, PATH: fakeBin([]) } });
    expect(run).toThrow(AgentResolutionError);
    expect(run).toThrow(/^no agent: .*docs\/coding-agents\.md\)$/);
    expect(run).not.toThrow(/installed here/);
  });

  it("names the installed agents and the flag to type when nothing names an agent", () => {
    const run = () => resolveRunAgents({ needAgent: true, env: { ...adapters, PATH: fakeBin(["claude", "codex"]) } });
    expect(run).toThrow(/installed here: claude, codex, for example --agent claude \(.*docs\/coding-agents\.md\)$/);
  });

  it("does not take the generic binary name of Cursor CLI for an installed agent", () => {
    const run = () => resolveRunAgents({ needAgent: true, env: { ...adapters, PATH: fakeBin(["agent"]) } });
    expect(run).toThrow(AgentResolutionError);
    expect(run).not.toThrow(/installed here/);
  });

  it("refuses several launching agents, a harness that is not installed, and a missing headless CLI", () => {
    expect(() => resolveRunAgents({ needAgent: true, env: { ...adapters, PATH: fakeBin(["claude", "codex", "headless"]), CLAUDECODE: "1", CODEX_THREAD_ID: "t" } }))
      .toThrow(/several launching agents detected \(claude, codex\)/);
    expect(() => resolveRunAgents({ needAgent: true, env: { ...adapters, PATH: fakeBin(["headless"]), CODEX_THREAD_ID: "t", CODEX_MODEL: "g" } }))
      .toThrow(/the launching agent: Codex CLI \(codex\) is not installed or not on PATH; .*docs\/coding-agents\.md/);
    // AUTOSIM_HEADLESS_BIN naming no file: the package's own copy (a dependency) is not used then.
    expect(() => resolveRunAgents({ agent: "gemini:g", needAgent: true,
      env: { ...adapters, PATH: fakeBin(["gemini"]), HOME: scratch(), AUTOSIM_HEADLESS_BIN: join(scratch(), "none") } }))
      .toThrow(/the headless CLI \(@roberttlange\/headless, installed with AutoSim\) is missing/);
  });

  it("refuses a command that does not exist, and accepts one that does", () => {
    const root = scratch();
    expect(() => resolveRunAgents({ agent: "./missing.sh", needAgent: true, cwd: root, env: { PATH: "" } }))
      .toThrow(new RegExp(`no executable '${root}/missing.sh'`));
    writeFileSync(join(root, "mine.sh"), "#!/bin/sh\n");
    chmodSync(join(root, "mine.sh"), 0o755);
    const a = resolveRunAgents({ agent: "./mine.sh", needAgent: true, cwd: root, env: { PATH: "" } });
    expect(a.main).toMatchObject({ spec: join(root, "mine.sh"), source: "option", harness: null, command: join(root, "mine.sh") });
    expect(describeRunAgents(a)[0]).toBe(`[agent] calls: ${join(root, "mine.sh")} (your own adapter); chosen by option`);
  });

  it("needs no agent for a run without agent calls, and detects nothing then", () => {
    const a = resolveRunAgents({ needAgent: false, placeholder: "stub", env: { CLAUDECODE: "1", PATH: "" } });
    expect(a.main).toMatchObject({ spec: "stub", source: "none" });
  });

  it("refuses a comma-separated list in --agent", () => {
    expect(() => resolveRunAgents({ agent: "codex,claude", needAgent: true, probe: false, env: { PATH: "" } }))
      .toThrow(/--agent names one agent/);
  });
});
