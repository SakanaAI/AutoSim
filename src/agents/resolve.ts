// Which agent a run uses, in this order: the explicit option (`--agent`),
// the application's agent.yaml, the coding agent that launched AutoSim (detected from its
// environment), else a one-line error that names the agent guide. Every call of the run (selection,
// modification, write-up) uses this agent with its model and effort.
//
// A harness spec without a model is completed from the harness's own default setting
// (`src/agents/model.ts`), so the headless CLI always gets a model; without one the run stops.
//
// The result is recorded in run.json `agentResolution`: the spec, the source of the choice,
// harness, model and its source, effort, the adapter or command with its sha256, the headless CLI and
// the harness binary with their versions, and the configuration file or the detection variables.

import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";

import { applicationAgentConfig, AGENT_CONFIG_FILE, type AgentConfig } from "../config/agent.js";
import { detectLaunchingAgents, type DetectedAgent } from "./detect.js";
import { harnessDefaultModel, modelSettingHint } from "./model.js";
import {
  adapterDir, agentTarget, formatAgentSpec, HARNESS_NAMES, HARNESSES, HEADLESS_EFFORTS, harnessBinary, lookupCommand,
  normalizeAgentSpec, parseAgentSpec, type Harness,
} from "./spec.js";

const AGENT_GUIDE = "docs/coding-agents.md";

type AgentSource = "option" | "run-spec" | "configuration" | "detected" | "none";

interface ResolvedAgent {
  /** The spec the calls spawn, with the model filled in (`<harness>:<model>[@<effort>]`). */
  spec: string;
  source: AgentSource;
  harness: Harness | null;
  model: string | null;
  /** Where the model came from: `--agent`, the run spec, agent.yaml, a variable, or the harness's
   *  settings file (its path). */
  modelFrom: string | null;
  effort: string | null;
  /** Why an effort of the launching session was not passed on. */
  effortNote?: string;
  /** Absolute path of the adapter or command the calls spawn (null: a command not found on PATH). */
  command: string | null;
  commandSha256: string | null;
  /** The headless CLI the adapter runs, with its version. */
  headless: { path: string; sha256: string | null; version: string | null } | null;
  /** The harness binary the headless CLI starts, with its `--version` output. */
  harnessBinary: { path: string; sha256: string | null; version: string | null } | null;
  /** agent.yaml the choice came from (`configuration`). */
  configuration?: { path: string; sha256: string };
  /** Variable names that identified the launching agent (`detected`); never their values. */
  detectedFrom?: string[];
}

export interface RunAgents {
  main: ResolvedAgent;
}

export class AgentResolutionError extends Error {
  constructor(message: string) { super(message); this.name = "AgentResolutionError"; }
}

function sha256File(path: string | null): string | null {
  if (!path) return null;
  try { return createHash("sha256").update(readFileSync(path)).digest("hex"); } catch { return null; }
}

function version(path: string, env: NodeJS.ProcessEnv): string | null {
  try {
    const out = execFileSync(path, ["--version"], {
      encoding: "utf8", timeout: 10_000, stdio: ["ignore", "pipe", "ignore"],
      env: { PATH: env.PATH ?? "", HOME: env.HOME ?? "" },
    });
    return out.trim().split("\n")[0]?.slice(0, 200) || null;
  } catch { return null; }
}

const binaryRecord = (path: string | null, env: NodeJS.ProcessEnv, probe: boolean): ResolvedAgent["headless"] =>
  path ? { path, sha256: sha256File(path), version: probe ? version(path, env) : null } : null;

/** Describe an agent spec: the spec completed with the harness's default model when it names none,
 *  what it spawns, with digests of the adapter, the headless CLI and the harness binary. `probe` =
 *  false skips the `--version` calls (tests, and records of specs a run does not use). */
export function describeAgent(spec: string, source: AgentSource, env: NodeJS.ProcessEnv = process.env,
  extra: Pick<ResolvedAgent, "configuration" | "detectedFrom"> & { modelFrom?: string } = {}, probe = true): ResolvedAgent {
  const parsed = parseAgentSpec(spec);
  let completed = spec;
  let modelFrom: string | null = null;
  let effortNote: string | undefined;
  if (parsed.kind === "harness") {
    let { model, effort } = parsed;
    if (model) {
      modelFrom = extra.modelFrom ?? (source === "option" ? "--agent" : source === "run-spec" ? "run spec"
        : source === "configuration" ? extra.configuration?.path ?? AGENT_CONFIG_FILE : source);
    } else {
      const d = harnessDefaultModel(parsed.harness, env);
      if (d) { model = d.model; modelFrom = d.from; }
    }
    // A launching session's effort the headless CLI cannot pass is dropped with a note; an effort the
    // user named is refused (`assertAgentRunnable`).
    if (source === "detected" && effort && !(HEADLESS_EFFORTS as readonly string[]).includes(effort)) {
      effortNote = `the launching session's effort ${effort} cannot be passed through the headless CLI ` +
        `(${HEADLESS_EFFORTS.join(", ")}); the agent's default effort applies`;
      effort = null;
    }
    completed = formatAgentSpec({ ...parsed, model, effort });
  }
  const target = agentTarget(completed, env);
  const command = lookupCommand(target.command, env);
  const { modelFrom: _ignored, ...rest } = extra;
  return {
    spec: completed, source, harness: target.harness, model: target.model, modelFrom, effort: target.effort,
    ...(effortNote ? { effortNote } : {}),
    command, commandSha256: sha256File(command),
    headless: target.harness ? binaryRecord(target.headless, env, probe) : null,
    harnessBinary: target.harness ? binaryRecord(harnessBinary(target.harness, env), env, probe) : null,
    ...rest,
  };
}

/** Refuse, in one line naming the guide, an agent the calls cannot run: a missing adapter, command,
 *  model, harness binary or headless CLI, or an effort the headless CLI does not accept. */
function assertAgentRunnable(a: ResolvedAgent, env: NodeJS.ProcessEnv = process.env): void {
  const role = a.source === "detected" ? "the launching agent" : `agent '${a.spec}'`;
  if (!a.command) {
    throw new AgentResolutionError(a.harness
      ? `AutoSim's agent adapter is missing from ${adapterDir(env)}; reinstall AutoSim (${AGENT_GUIDE})`
      : `${role}: no executable '${a.spec}' (give a path or a command on PATH; see ${AGENT_GUIDE})`);
  }
  if (!a.harness) return;
  const h = HARNESSES[a.harness];
  if (!a.model) {
    throw new AgentResolutionError(
      `${role}: no model for ${h.label}; name one with --agent ${a.harness}:<model> or \`model:\` in the ` +
      `application's ${AGENT_CONFIG_FILE}, or set ${modelSettingHint(a.harness)} (${AGENT_GUIDE})`);
  }
  if (a.effort && !(HEADLESS_EFFORTS as readonly string[]).includes(a.effort)) {
    throw new AgentResolutionError(
      `${role}: effort ${a.effort} is not one the headless CLI passes on (${HEADLESS_EFFORTS.join(", ")}) (${AGENT_GUIDE})`);
  }
  if (!a.harnessBinary) {
    throw new AgentResolutionError(
      `${role}: ${h.label} (${h.binary}) is not installed or not on PATH; install it or choose another agent (${AGENT_GUIDE})`);
  }
  if (!a.headless) {
    throw new AgentResolutionError(
      `${role}: the headless CLI (@roberttlange/headless, installed with AutoSim) is missing; reinstall AutoSim or set AUTOSIM_HEADLESS_BIN (${AGENT_GUIDE})`);
  }
}

function fromDetection(found: DetectedAgent[]): { spec: string; detectedFrom: string[]; modelFrom?: string } | null {
  if (found.length === 0) return null;
  if (found.length > 1) {
    throw new AgentResolutionError(
      `several launching agents detected (${found.map((f) => f.harness).join(", ")}); choose one with --agent or ` +
      `in the application's ${AGENT_CONFIG_FILE} (${AGENT_GUIDE})`);
  }
  const d = found[0]!;
  return {
    spec: formatAgentSpec({ kind: "harness", harness: d.harness, model: d.model, effort: d.effort }),
    detectedFrom: d.variables,
    ...(d.model ? { modelFrom: d.variables.find((v) => v.endsWith("_MODEL")) ?? "detected" } : {}),
  };
}

interface ResolveOptions {
  /** `--agent`: the run's agent spec. */
  agent?: string;
  /** False for runs whose analysis makes no agent call (stub): nothing is detected and a
   *  missing agent is no error. */
  needAgent: boolean;
  /** Spec recorded when no agent is needed and none was named. */
  placeholder?: string;
  env?: NodeJS.ProcessEnv;
  cwd?: string;
  /** Probe the harness binaries' versions (default true). */
  probe?: boolean;
}

/** Resolve the agents of a run (see the header). Throws `AgentResolutionError` with a one-line message. */
export function resolveRunAgents(o: ResolveOptions): RunAgents {
  const env = o.env ?? process.env;
  const cwd = o.cwd ?? process.cwd();
  const probe = o.probe ?? true;
  const optionAgent = o.agent?.trim() || undefined;
  if (optionAgent?.includes(",")) {
    throw new AgentResolutionError(`--agent names one agent, got '${optionAgent}' (${AGENT_GUIDE})`);
  }
  let config: AgentConfig | null | undefined;
  const loadConfig = (): AgentConfig | null => (config === undefined ? (config = applicationAgentConfig(env)) : config);

  let main: ResolvedAgent;
  if (optionAgent) {
    main = describeAgent(normalizeAgentSpec(optionAgent, cwd), "option", env, {}, probe && o.needAgent);
  } else if (!o.needAgent) {
    main = describeAgent(o.placeholder ?? "none", "none", env, {}, false);
  } else if (loadConfig()) {
    const c = config!;
    main = describeAgent(c.agent, "configuration", env, { configuration: { path: c.path, sha256: c.sha256 } }, probe);
  } else {
    const d = fromDetection(detectLaunchingAgents(env));
    if (!d) {
      // Name the agents installed here, so the message holds the flag to type.
      // Cursor CLI's binary is the generic name `agent`, which says nothing about Cursor.
      const installed = HARNESS_NAMES.filter((h) => h !== "cursor" && harnessBinary(h, env) !== null);
      const hint = installed.length ? `; installed here: ${installed.join(", ")}, for example --agent ${installed[0]}` : "";
      throw new AgentResolutionError(
        "no agent: start AutoSim from a coding agent (Claude Code, Codex CLI, Gemini CLI, OpenCode, Pi), " +
        `or name one with --agent or in the application's ${AGENT_CONFIG_FILE}${hint} (${AGENT_GUIDE})`);
    }
    main = describeAgent(d.spec, "detected", env,
      { detectedFrom: d.detectedFrom, ...(d.modelFrom ? { modelFrom: d.modelFrom } : {}) }, probe);
  }
  if (o.needAgent) assertAgentRunnable(main, env);

  return { main };
}

/** One line for the run log, `autosim iter` and `autosim doctor`: harness, model with its source,
 *  effort, and how the agent was chosen. */
export function describeAgentLine(role: string, r: ResolvedAgent): string {
  const chosen = r.source === "configuration" ? `configuration (${r.configuration?.path})`
    : r.source === "detected" ? `detected (${r.detectedFrom?.join(", ")})` : r.source;
  if (!r.harness) return `[agent] ${role}: ${r.spec} (your own adapter); chosen by ${chosen}`;
  const model = r.model ? `${r.model} (from ${r.modelFrom})` : "none";
  const effort = r.effort ?? "the agent's default";
  return `[agent] ${role}: ${HARNESSES[r.harness].label} (${r.harness}), model ${model}, effort ${effort}; ` +
    `chosen by ${chosen}${r.effortNote ? `; ${r.effortNote}` : ""}`;
}

/** The run log lines of a run's agent. */
export function describeRunAgents(a: RunAgents): string[] {
  return [describeAgentLine("calls", a.main)];
}
