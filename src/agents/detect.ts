// Detection of the coding agent that launched AutoSim, from the environment variables the harnesses
// set for the processes they start. AutoSim's own process sees them; the agent calls do not (their
// environment is built from an allow list), so detection happens once, when a run resolves its agent.
//
// What each harness sets (read from the installed packages: Claude Code 2.1.332, Codex CLI 0.171.0,
// Gemini CLI 0.44.1, OpenCode 1.15.13, Pi 0.70.6):
//
//   Claude Code  CLAUDECODE=1, AI_AGENT=claude-code_<version>_agent, CLAUDE_CODE_SESSION_ID,
//                CLAUDE_EFFORT (the session's effort level). The model is not exported;
//                ANTHROPIC_MODEL is visible only when the user set it.
//   Codex CLI    CODEX_THREAD_ID in its shell commands; CODEX_SANDBOX=seatbelt on macOS under its
//                sandbox. Neither the model nor the effort is exported.
//   Gemini CLI   GEMINI_CLI=1. GEMINI_MODEL is visible only when the user set it.
//   OpenCode     OPENCODE=1 (and AGENT=1, OPENCODE_PID). The model is not exported.
//   Pi           PI_CODING_AGENT=true. The model is not exported.
//   Sakana Code  Does not export a launching-agent marker variable yet; runs launched from
//                Sakana Code pass `--agent` or use `agent.yaml`.
//
// Where the model is not visible, the resolution reads the harness's own default model setting
// (`src/agents/model.ts`). The setup procedure writes the launching agent's own harness and model
// into the application's agent.yaml, so a run started later from a plain shell gets the same agent.

import type { Harness } from "./spec.js";

export interface DetectedAgent {
  harness: Harness;
  model: string | null;
  effort: string | null;
  /** The variable names that identified the harness, model and effort (never their values). */
  variables: string[];
}

interface Rule {
  harness: Harness;
  /** Variables whose presence (with the given value, when one is named) identifies the harness. */
  markers: { name: string; value?: RegExp }[];
  model?: string;
  effort?: string;
}

const RULES: readonly Rule[] = [
  {
    harness: "claude",
    markers: [{ name: "CLAUDECODE", value: /^1$/ }, { name: "AI_AGENT", value: /^claude-code[_/]/ }],
    model: "ANTHROPIC_MODEL",
    effort: "CLAUDE_EFFORT",
  },
  { harness: "codex", markers: [{ name: "CODEX_THREAD_ID" }] },
  { harness: "gemini", markers: [{ name: "GEMINI_CLI", value: /^1$/ }], model: "GEMINI_MODEL" },
  { harness: "opencode", markers: [{ name: "OPENCODE", value: /^1$/ }] },
  { harness: "pi", markers: [{ name: "PI_CODING_AGENT", value: /^true$/ }] },
];

const EFFORT_WORD = /^[a-z]+$/;

/** Every harness whose markers are in `env`, in the order of the rules. Several entries mean nested
 *  agents (one started the other), which the environment cannot order. */
export function detectLaunchingAgents(env: NodeJS.ProcessEnv = process.env): DetectedAgent[] {
  const out: DetectedAgent[] = [];
  for (const rule of RULES) {
    const hits = rule.markers.filter((m) => {
      const v = env[m.name];
      return v !== undefined && v !== "" && (!m.value || m.value.test(v));
    }).map((m) => m.name);
    if (hits.length === 0) continue;
    const variables = [...hits];
    const model = rule.model ? env[rule.model]?.trim() || null : null;
    if (model && rule.model) variables.push(rule.model);
    const rawEffort = rule.effort ? env[rule.effort]?.trim().toLowerCase() || null : null;
    const effort = rawEffort && EFFORT_WORD.test(rawEffort) ? rawEffort : null;
    if (effort && rule.effort) variables.push(rule.effort);
    out.push({ harness: rule.harness, model, effort, variables });
  }
  return out;
}
