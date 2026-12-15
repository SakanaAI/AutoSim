// Agent failures that stop the run: the provider refused the agent's credentials, or the agent CLI
// could not run.
//
// Every later call of the run would fail the same way, so the call that meets one of these ends the
// run at once: no retry inside the call, no repair round, no write-up call, no next iteration. The
// unfinished iteration is undone, as for a usage limit (`analysis/usageLimit.ts`), and the run can
// continue from its knowledge base once the cause is fixed.
//
// Contract with the shipped adapter (`adapters/headless.sh`):
//   - an authentication or authorization refusal (HTTP 401 or 403, an expired login, an invalid API
//     key) ends the call with exit status 77 and the last stdout line
//     `AUTOSIM_INTERNAL_AGENT_AUTH_FAILED <ISO 8601 UTC time> <provider message>`;
//   - a model that the agent CLI or its provider does not know (HTTP 404, model not found) ends the
//     call with exit status 78 and the last stdout line
//     `AUTOSIM_INTERNAL_AGENT_MODEL_NOT_FOUND <ISO 8601 UTC time> <message>`;
//   - an agent CLI that could not be executed (not installed, not on PATH) gives the stdout line
//     `AUTOSIM_INTERNAL_AGENT_EXEC_FAILED provider=<p> attempt=<n> prompt_bytes=<b> <message>`;
//   - an agent CLI that exited non-zero on every attempt of the call gives the stdout line
//     `AUTOSIM_INTERNAL_AGENT_CRASHED provider=<p> attempts=<n> exit=<code> <message>`;
//   - a refusal before any attempt (no model, an unknown agent, the headless CLI missing) exits 78
//     with the reason on stderr.
// A command of the user's own (`--agent ./my-adapter`) that cannot be started, or that the shell
// cannot execute (exit 126 or 127), is an agent CLI failure too.

import { HARNESSES, isHarness, parseAgentSpec, type Harness } from "./spec.js";

export const AUTH_FAILED_EXIT_CODE = 77;
const AUTH_FAILED_MARKER = "AUTOSIM_INTERNAL_AGENT_AUTH_FAILED";
const EXEC_FAILED_MARKER = "AUTOSIM_INTERNAL_AGENT_EXEC_FAILED";
const CRASHED_MARKER = "AUTOSIM_INTERNAL_AGENT_CRASHED";
const MODEL_MISSING_MARKER = "AUTOSIM_INTERNAL_AGENT_MODEL_NOT_FOUND";
/** The shipped adapter's exit status for a refusal before any attempt (EX_CONFIG). */
const ADAPTER_REFUSAL_EXIT_CODE = 78;

/** The run status of a run stopped by an agent failure, and the exit code of `autosim`. */
export const AGENT_FAILURE_STATUS = "agentFailure" as const;
export const AGENT_FAILURE_EXIT_CODE = 26;

export interface AgentFailure {
  kind: "agentAuthentication" | "agentCli";
  /** The provider's or the adapter's message, verbatim. */
  message: string;
  /** What to do about it. */
  fix: string;
}

/** An agent call ended in an agent failure; thrown by the call and caught by the loop, which stops
 *  the run (`loop/discovery.ts`). */
export class AgentFailureError extends Error {
  constructor(readonly callKind: string, readonly agent: string, readonly failure: AgentFailure) {
    super(`${failure.kind === "agentAuthentication" ? "agent authentication failed" : "the agent CLI could not run"} ` +
      `at the ${callKind} call of ${agent}: ${failure.message} (fix: ${failure.fix})`);
    this.name = "AgentFailureError";
  }
}

/** How to log in again, per harness (docs/coding-agents.md, "Supported agents"). */
const LOGIN: Record<Harness, string> = {
  claude: "log in again with `claude auth login` (or start `claude` and type /login), or set ANTHROPIC_API_KEY",
  codex: "log in again with `codex login`, or set OPENAI_API_KEY",
  gemini: "start `gemini` once and sign in again, or set GEMINI_API_KEY",
  opencode: "log in again with `opencode auth login`",
  pi: "set the API key of Pi's provider again (see `pi --help`)",
  cursor: "log in again with `agent login` (the Cursor CLI), or set CURSOR_API_KEY",
  antigravity: "start `agy` once and sign in again",
  sakana: "log in again with `sakana login` (or `sakana login --manual`), or set SAKANA_API_KEY",
};

/** How to install each harness (docs/coding-agents.md, "Supported agents"). */
const INSTALL: Record<Harness, string> = {
  claude: "npm install -g @anthropic-ai/claude-code",
  codex: "npm install -g @openai/codex",
  gemini: "npm install -g @google/gemini-cli",
  opencode: "npm install -g opencode-ai",
  pi: "npm install -g @earendil-works/pi-coding-agent",
  cursor: "curl https://cursor.com/install -fsS | bash",
  antigravity: "install the Antigravity CLI (`agy`, https://antigravity.google/docs/getting-started.md)",
  sakana: "curl -fsSL https://dl.code.sakana.ai/cli/install.sh | sh",
};

/** Where each harness lists the models it accepts. */
const LIST_MODELS: Record<Harness, string> = {
  claude: "start `claude` and type /model, or use an alias such as `opus` or `sonnet`",
  codex: "start `codex` and type /model",
  gemini: "start `gemini` and type /model",
  opencode: "`opencode models`",
  pi: "`pi --list-models`",
  cursor: "`agent models`",
  antigravity: "start `agy` and type /model",
  sakana: "start `sakana` and type /model",
};

function harnessOf(agent: string): Harness | null {
  const spec = parseAgentSpec(agent);
  return spec.kind === "harness" && isHarness(spec.harness) ? spec.harness : null;
}

/** The fix for an authentication failure of `agent`: the harness's login command, then continue. */
export function loginHint(agent: string): string {
  const h = harnessOf(agent);
  const login = h ? LOGIN[h] : `authenticate the agent that the command '${agent}' starts`;
  return `${login}, then continue the run`;
}

/** The fix for an agent CLI that is missing or could not be executed. */
function installHint(agent: string): string {
  const h = harnessOf(agent);
  if (!h) {
    return `check that the agent command '${agent}' exists and is executable (docs/coding-agents.md, ` +
      "\"Writing your own adapter\"), then continue the run";
  }
  const { label, binary } = HARNESSES[h];
  return `install ${label} (\`${INSTALL[h]}\`) so that \`${binary}\` is on PATH, check it with ` +
    `\`autosim doctor --agent ${agent}\`, then continue the run`;
}

/** How to replace a model that the agent CLI or its provider does not know: the model, where the
 *  harness lists its models, and how to set one (also the fix that `autosim doctor` prints). */
export function modelSettingHint(agent: string): string {
  const spec = parseAgentSpec(agent);
  const h = harnessOf(agent);
  if (!h) return `set a model that the agent the command '${agent}' starts can use`;
  const model = spec.kind === "harness" && spec.model ? `'${spec.model}'` : "of the run";
  const effort = spec.kind === "harness" && spec.effort ? `@${spec.effort}` : "";
  return `the model ${model} is not one ${HARNESSES[h].label} can use with your login: list the models (${LIST_MODELS[h]}), ` +
    `name one with --agent ${h}:<model>${effort} or as model: in agent.yaml (docs/coding-agents.md), check it with ` +
    `\`autosim doctor --agent ${h}:<model>${effort}\``;
}

/** The fix of a run stopped by a model that the agent CLI or its provider does not know. */
export function modelHint(agent: string): string {
  return `${modelSettingHint(agent)}, then continue the run`;
}

/** The fix for an agent CLI that exited non-zero on every attempt of a call. */
function crashHint(agent: string): string {
  const h = harnessOf(agent);
  const binary = h ? HARNESSES[h].binary : agent;
  return "read the message: a provider outage or overload passes after a while, so wait and continue the run; " +
    `otherwise run \`${binary}\` by hand to see the error, fix it, then continue the run`;
}

/** The text after `marker` on its last line in `stdout`, or null when no line starts with it. */
function markerLine(stdout: string, marker: string): string | null {
  const lines = stdout.split("\n").filter((l) => l.startsWith(marker));
  const line = lines[lines.length - 1];
  return line === undefined ? null : line.slice(marker.length).trim();
}

/** The message of a marker line: the text after its leading `key=value` fields. */
function markerMessage(rest: string): string {
  return rest.replace(/^(?:\S+=\S*\s*)*/, "").trim();
}

/** The adapter's authentication marker (`<time> <message>`), the last one in `stdout`. */
export function authFailureMarker(stdout: string | null | undefined): { at: string | null; text: string } | null {
  const rest = markerLine(stdout ?? "", AUTH_FAILED_MARKER);
  if (rest === null) return null;
  const m = /^(\d{4}-\d{2}-\d{2}T\S+)\s+([\s\S]*)$/.exec(rest);
  const text = (m ? m[2]! : rest).trim();
  return { at: m ? m[1]! : null, text: text || "authentication failed" };
}

/** The last non-empty line of a text, for an adapter's one-line refusal on stderr. */
function lastLine(text: string | undefined): string {
  return (text ?? "").split("\n").map((l) => l.trim()).filter(Boolean).at(-1) ?? "";
}

/**
 * Whether an agent call ended in an agent failure, from what the adapter returned: its stdout, exit
 * status, stderr tail, and the framework's failure text for the spawn (`spawn failed`, `exited N`).
 * Null for every other outcome, including an agent that ran and wrote nothing usable (a search
 * outcome, handled by the repair round and the failed-call stop).
 */
export function agentFailureOf(o: {
  agent: string;
  stdout: string | null | undefined;
  exitCode: number | null | undefined;
  failure?: string | null;
  stderrTail?: string;
}): AgentFailure | null {
  const stdout = o.stdout ?? "";
  const harness = harnessOf(o.agent) !== null;
  const auth = authFailureMarker(stdout);
  if (auth || (harness && o.exitCode === AUTH_FAILED_EXIT_CODE)) {
    return {
      kind: "agentAuthentication",
      message: auth?.text ?? (lastLine(o.stderrTail) || `the agent adapter exited ${AUTH_FAILED_EXIT_CODE} (authentication)`),
      fix: loginHint(o.agent),
    };
  }
  const missing = markerLine(stdout, MODEL_MISSING_MARKER);
  if (missing !== null) {
    const m = /^(\d{4}-\d{2}-\d{2}T\S+)\s+([\s\S]*)$/.exec(missing);
    return {
      kind: "agentCli",
      message: (m ? m[2]! : missing).trim() || "model not found",
      fix: modelHint(o.agent),
    };
  }
  const exec = markerLine(stdout, EXEC_FAILED_MARKER);
  if (exec !== null) {
    return {
      kind: "agentCli",
      message: markerMessage(exec) || "the agent CLI could not be executed",
      fix: installHint(o.agent),
    };
  }
  const crashed = markerLine(stdout, CRASHED_MARKER);
  if (crashed !== null) {
    const attempts = /attempts=(\d+)/.exec(crashed)?.[1];
    const exit = /exit=(-?\d+)/.exec(crashed)?.[1];
    const text = markerMessage(crashed);
    return {
      kind: "agentCli",
      message: text || `the agent CLI exited ${exit ?? "non-zero"} on ${attempts ?? "every"} attempt(s)`,
      fix: crashHint(o.agent),
    };
  }
  const failure = o.failure ?? "";
  if (/ spawn failed: /.test(failure)) {
    return { kind: "agentCli", message: failure, fix: installHint(o.agent) };
  }
  if (harness && o.exitCode === ADAPTER_REFUSAL_EXIT_CODE) {
    return {
      kind: "agentCli",
      message: lastLine(o.stderrTail) || `the agent adapter refused to start (exit ${ADAPTER_REFUSAL_EXIT_CODE})`,
      fix: "correct the agent setting the message names (docs/coding-agents.md), check it with " +
        `\`autosim doctor --agent ${o.agent}\`, then continue the run`,
    };
  }
  if (!harness && (o.exitCode === 126 || o.exitCode === 127) && !stdout.trim()) {
    return {
      kind: "agentCli",
      message: lastLine(o.stderrTail) || `the agent command exited ${o.exitCode} (not found or not executable)`,
      fix: installHint(o.agent),
    };
  }
  return null;
}

/** The login and install texts of each harness, also printed by `autosim doctor`. */
export { LOGIN as HARNESS_LOGIN, INSTALL as HARNESS_INSTALL };
