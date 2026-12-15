// The classification of agent failures that stop a run (`failure.ts`): the adapter's markers and exit
// statuses, a command of the user's own that cannot start, and the outcomes that stay search
// outcomes.

import { describe, expect, it } from "vitest";

import { AUTH_FAILED_EXIT_CODE, agentFailureOf, authFailureMarker, loginHint, modelHint } from "./failure.js";

const AUTH_LINE = "AUTOSIM_INTERNAL_AGENT_AUTH_FAILED 2026-12-02T05:10:00Z " +
  "Failed to authenticate. API Error: 401 OAuth access token has expired. Re-authenticate to continue";

describe("agent failures", () => {
  it("reads the authentication marker: the provider's message verbatim and the harness's login command", () => {
    const f = agentFailureOf({ agent: "claude:claude-opus-5-5@medium", stdout: `${AUTH_LINE}\n`, exitCode: AUTH_FAILED_EXIT_CODE });
    expect(f).toEqual({
      kind: "agentAuthentication",
      message: "Failed to authenticate. API Error: 401 OAuth access token has expired. Re-authenticate to continue",
      fix: "log in again with `claude auth login` (or start `claude` and type /login), or set ANTHROPIC_API_KEY, then continue the run",
    });
    expect(authFailureMarker(AUTH_LINE)?.at).toBe("2026-12-02T05:10:00Z");
  });

  it("names the login command of each harness, and the user's own command", () => {
    expect(loginHint("codex:gpt-5.5@xhigh")).toContain("`codex login`");
    expect(loginHint("gemini")).toContain("GEMINI_API_KEY");
    expect(loginHint("opencode:ollama/qwen3-coder:30b")).toContain("`opencode auth login`");
    expect(loginHint("cursor")).toContain("`agent login`");
    expect(loginHint("antigravity")).toContain("start `agy` once and sign in again");
    expect(loginHint("sakana")).toContain("`sakana login`");
    expect(loginHint("pi:some-model")).toContain("Pi's provider");
    expect(loginHint("./my-adapter.sh")).toContain("'./my-adapter.sh'");
  });

  it("treats exit 77 of the shipped adapter as an authentication failure even without the marker", () => {
    const f = agentFailureOf({ agent: "codex:gpt-x", stdout: "", exitCode: 77, stderrTail: "headless-codex: 401 Unauthorized\n" });
    expect(f).toMatchObject({ kind: "agentAuthentication", message: "headless-codex: 401 Unauthorized" });
    // A command of the user's own owns its exit codes.
    expect(agentFailureOf({ agent: "./mine", stdout: "", exitCode: 77 })).toBeNull();
  });

  it("reads an agent CLI that could not be executed, with its message and the install command", () => {
    const f = agentFailureOf({
      agent: "claude:m", exitCode: 0,
      stdout: "AUTOSIM_INTERNAL_AGENT_EXEC_FAILED provider=headless-claude attempt=1 prompt_bytes=120 spawn claude ENOENT\n",
    });
    expect(f).toMatchObject({ kind: "agentCli", message: "spawn claude ENOENT" });
    expect(f?.fix).toContain("npm install -g @anthropic-ai/claude-code");
    expect(f?.fix).toContain("autosim doctor --agent claude:m");
  });

  it("reads a model the agent does not know: the agent's message, the model, where to list models", () => {
    const f = agentFailureOf({
      agent: "claude:autosim-no-such-model@high", exitCode: 78,
      stdout: "AUTOSIM_INTERNAL_AGENT_MODEL_NOT_FOUND 2026-12-06T08:57:56Z There's an issue with the selected model " +
        "(autosim-no-such-model). It may not exist or you may not have access to it. Run --model to pick a different model.\n",
      stderrTail: "headless-claude: model not found: There's an issue with the selected model\n",
    });
    expect(f).toEqual({
      kind: "agentCli",
      message: "There's an issue with the selected model (autosim-no-such-model). It may not exist or you may not have access to it. " +
        "Run --model to pick a different model.",
      fix: "the model 'autosim-no-such-model' is not one Claude Code can use with your login: list the models (start `claude` and " +
        "type /model, or use an alias such as `opus` or `sonnet`), name one with --agent claude:<model>@high or as model: in " +
        "agent.yaml (docs/coding-agents.md), check it with `autosim doctor --agent claude:<model>@high`, then continue the run",
    });
    expect(modelHint("codex:gpt-x")).toContain("start `codex` and type /model");
    expect(modelHint("opencode:ollama/qwen")).toContain("`opencode models`");
    expect(modelHint("pi:vllm/x")).toContain("`pi --list-models`");
    expect(modelHint("cursor:x")).toContain("`agent models`");
    expect(modelHint("antigravity:x")).toContain("start `agy` and type /model");
    expect(modelHint("sakana:x")).toContain("start `sakana` and type /model");
    expect(modelHint("gemini:x")).toContain("start `gemini` and type /model");
    expect(modelHint("./my-adapter.sh")).toContain("'./my-adapter.sh'");
  });

  it("reads an agent CLI that crashed on every attempt", () => {
    const f = agentFailureOf({
      agent: "claude:m", exitCode: 0,
      stdout: "AUTOSIM_INTERNAL_AGENT_CRASHED provider=headless-claude attempts=4 exit=1 API Error: 529 Overloaded\n",
    });
    expect(f).toMatchObject({ kind: "agentCli", message: "API Error: 529 Overloaded" });
    expect(f?.fix).toContain("run `claude` by hand");
  });

  it("reads the adapter's refusal before any attempt (exit 78) from its stderr", () => {
    const f = agentFailureOf({
      agent: "claude", stdout: "", exitCode: 78,
      stderrTail: "headless-claude: headless CLI not found ('headless'); reinstall AutoSim\n",
    });
    expect(f).toMatchObject({ kind: "agentCli", message: "headless-claude: headless CLI not found ('headless'); reinstall AutoSim" });
  });

  it("reads a command of the user's own that cannot start", () => {
    expect(agentFailureOf({ agent: "./nope", stdout: "", exitCode: null, failure: "agent './nope' spawn failed: spawn ./nope ENOENT" }))
      .toMatchObject({ kind: "agentCli", message: "agent './nope' spawn failed: spawn ./nope ENOENT" });
    expect(agentFailureOf({ agent: "./nope", stdout: "", exitCode: 127, stderrTail: "sh: ./nope: not found" }))
      .toMatchObject({ kind: "agentCli", message: "sh: ./nope: not found" });
  });

  it("leaves every other outcome to the search: no output, a non-zero exit of the user's command, a usage limit", () => {
    expect(agentFailureOf({ agent: "claude:m", stdout: "", exitCode: 0 })).toBeNull();
    expect(agentFailureOf({ agent: "./mine", stdout: "", exitCode: 1, failure: "agent './mine' exited 1" })).toBeNull();
    expect(agentFailureOf({ agent: "claude:m", exitCode: 75,
      stdout: "AUTOSIM_INTERNAL_AGENT_USAGE_LIMIT 2026-12-02T05:10:00Z Claude AI usage limit reached\n" })).toBeNull();
  });
});
