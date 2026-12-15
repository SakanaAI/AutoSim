// The agent configuration of an application: `<application directory>/agent.yaml`, beside
// `__init__.py` in the application repository (docs/coding-agents.md). It names the coding agent that makes
// the application's AutoSim calls, so choosing an agent changes the application repository and never
// AutoSim. Two forms per entry:
//
//   agent: claude:claude-opus-5-5@xhigh      # an agent spec string (src/agents/spec.ts)
//
//   agent:
//     harness: claude                        # claude | codex | gemini | opencode | pi | cursor | antigravity | sakana
//     model: claude-opus-5-5                 # optional: the harness's default model when omitted
//     effort: xhigh                          # optional
//
// `command: <path>` in place of `harness` names an executable that follows the adapter contract; a
// relative path is relative to the directory of agent.yaml.
//
//   secret_env: [MY_PROVIDER_TOKEN]          # optional: credential variables outside the built-in list
//
// `secret_env` names environment variables whose values the agent needs (a provider token of your own
// adapter, for example). AutoSim passes them from its own environment to every agent call and treats
// them as secrets: values are redacted from transcripts and logs and never written to a spec or the bundle.

import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import YAML from "yaml";
import { z } from "zod";

import { applicationDirs } from "./application.js";
import { formatAgentSpec, HARNESS_NAMES, isHarness, normalizeAgentSpec } from "../agents/spec.js";

export const AGENT_CONFIG_FILE = "agent.yaml";

const Word = z.string().trim().min(1);
const Entry = z.union([
  Word,
  z.object({
    harness: Word.optional(),
    command: Word.optional(),
    model: Word.optional(),
    effort: z.string().trim().regex(/^[a-z]+$/, "an effort is a lower-case word").optional(),
  }).strict(),
]);
const SecretName = z.string().regex(/^[A-Za-z_][A-Za-z0-9_]*$/, "an environment variable name");
const AgentConfigFile = z.object({ agent: Entry, secret_env: z.array(SecretName).optional() }).strict();

export interface AgentConfig {
  /** The file the entries came from. */
  path: string;
  sha256: string;
  /** Agent spec of the run's calls. */
  agent: string;
  /** Credential environment variable names (`secret_env`) passed to every agent call. */
  secretEnv: string[];
}

type EntryValue = z.infer<typeof Entry>;

function entrySpec(e: EntryValue, baseDir: string, where: string): string {
  if (typeof e === "string") return normalizeAgentSpec(e, baseDir);
  if (e.harness && e.command) throw new Error(`${where}: name either harness or command, not both`);
  if (e.command) {
    if (e.model || e.effort) throw new Error(`${where}: model and effort apply to a harness; a command names its own`);
    return normalizeAgentSpec(e.command.includes("/") ? e.command : `./${e.command}`, baseDir);
  }
  const harness = e.harness;
  if (!harness) throw new Error(`${where}: name a harness (${HARNESS_NAMES.join(", ")}) or a command`);
  if (!isHarness(harness)) throw new Error(`${where}: unknown harness '${harness}' (${HARNESS_NAMES.join(", ")}, or a command)`);
  return formatAgentSpec({ kind: "harness", harness, model: e.model ?? null, effort: e.effort ?? null });
}

/** Parse one agent.yaml. Throws with the file named on any error. */
export function parseAgentConfig(text: string, path: string): AgentConfig {
  let raw: unknown;
  try { raw = YAML.parse(text); } catch (err) { throw new Error(`${path}: not YAML (${(err as Error).message})`); }
  const parsed = AgentConfigFile.safeParse(raw);
  if (!parsed.success) {
    const issue = parsed.error.issues[0];
    throw new Error(`${path}: ${issue?.path.join(".") || "file"}: ${issue?.message ?? "invalid"}`);
  }
  const baseDir = dirname(path);
  return {
    path, sha256: createHash("sha256").update(text).digest("hex"),
    agent: entrySpec(parsed.data.agent, baseDir, `${path}: agent`),
    secretEnv: parsed.data.secret_env ?? [],
  };
}

/** The agent configuration of the loaded applications (`AUTOSIM_APP_DIR`, `--app`): the agent.yaml of
 *  the first application directory that has one. Two directories whose files name different agents
 *  are refused. Null without one. */
export function applicationAgentConfig(env: NodeJS.ProcessEnv = process.env): AgentConfig | null {
  const found: AgentConfig[] = [];
  for (const dir of applicationDirs(env)) {
    const path = join(dir, AGENT_CONFIG_FILE);
    if (existsSync(path)) found.push(parseAgentConfig(readFileSync(path, "utf8"), path));
  }
  const first = found[0];
  if (!first) return null;
  const other = found.find((c) => c.agent !== first.agent);
  if (other) {
    throw new Error(`${first.path} and ${other.path} name different agents; keep one ${AGENT_CONFIG_FILE} or pass --agent`);
  }
  return first;
}
