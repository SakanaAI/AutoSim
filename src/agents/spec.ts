// The agent of a run: which coding agent makes AutoSim's calls, with which model and effort.
//
// AutoSim supplies no agent. Every call of a run goes through one adapter, `adapters/headless.sh` of
// the package, which runs the coding agent through the headless CLI (the package's dependency
// `@roberttlange/headless`), or through an executable of the user's own that follows the adapter
// contract (docs/coding-agents.md). The choice is written as one string, the agent spec, which is
// what `RunSpec.agents` holds and what every call spawns:
//
//   <harness>[:<model>][@<effort>]     claude:claude-opus-5-5@xhigh, codex:gpt-x@high,
//                                      opencode:ollama/qwen3:32b
//   <path or command name>             ./bin/my-agent, /opt/agents/run.sh, my-agent (on PATH)
//
// The model is everything between the first `:` and a trailing `@<effort>`, so a model id may carry
// `:` and `/`; `@` followed by anything but an effort word stays in the model (Vertex ids). A harness
// name always means the shipped adapter: a user command of the same name is given by its path. The
// headless CLI always gets a model: a spec without one is completed from the harness's own default
// setting when the run resolves its agent (`src/agents/model.ts`).

import { accessSync, constants, realpathSync, statSync } from "node:fs";
import { delimiter, dirname, isAbsolute, join, resolve } from "node:path";

import { harnessDefaultModel } from "./model.js";
import { packageRoot } from "../util/pythonPlane.js";

/** The harnesses the headless CLI runs: the agent name it takes and the binary it starts. */
export const HARNESSES = {
  claude: { label: "Claude Code", binary: "claude" },
  codex: { label: "Codex CLI", binary: "codex" },
  gemini: { label: "Gemini CLI", binary: "gemini" },
  opencode: { label: "OpenCode", binary: "opencode" },
  pi: { label: "Pi", binary: "pi" },
  cursor: { label: "Cursor CLI", binary: "agent" },
  antigravity: { label: "Antigravity", binary: "agy" },
  sakana: { label: "Sakana Code", binary: "sakana" },
} as const satisfies Record<string, { label: string; binary: string }>;

/** The one shipped adapter, in `adapters/` at the package root. */
const ADAPTER_FILE = "headless.sh";

export type Harness = keyof typeof HARNESSES;
export const HARNESS_NAMES = Object.keys(HARNESSES) as Harness[];

export const isHarness = (name: string): name is Harness => Object.hasOwn(HARNESSES, name);

/** Effort words the spec grammar recognizes after `@`. */
const EFFORTS = ["minimal", "low", "medium", "high", "xhigh", "max"] as const;
/** The efforts the headless CLI passes on (it passes none to Gemini CLI, Antigravity, and ACP agents). */
export const HEADLESS_EFFORTS = ["low", "medium", "high", "xhigh"] as const;
const EFFORT_SUFFIX = new RegExp(`@(${EFFORTS.join("|")})$`);

type AgentSpec =
  | { kind: "harness"; harness: Harness; model: string | null; effort: string | null }
  | { kind: "command"; command: string };

/** Parse an agent spec string (see the header). Never throws; any string is at least a command. */
export function parseAgentSpec(spec: string): AgentSpec {
  const s = spec.trim();
  let rest = s;
  let effort: string | null = null;
  const e = EFFORT_SUFFIX.exec(rest);
  if (e) { effort = e[1]!; rest = rest.slice(0, e.index); }
  const colon = rest.indexOf(":");
  const head = colon < 0 ? rest : rest.slice(0, colon);
  if (isHarness(head)) {
    const model = colon < 0 ? null : rest.slice(colon + 1).trim() || null;
    return { kind: "harness", harness: head, model, effort };
  }
  return { kind: "command", command: s };
}

/** The canonical spec string of a parsed spec. */
export function formatAgentSpec(spec: AgentSpec): string {
  if (spec.kind === "command") return spec.command;
  return `${spec.harness}${spec.model ? `:${spec.model}` : ""}${spec.effort ? `@${spec.effort}` : ""}`;
}

/** Normalize a spec given by a user: a command path becomes absolute (calls run in their own working
 *  directories), relative to `baseDir`. Harness specs and bare command names are unchanged. */
export function normalizeAgentSpec(spec: string, baseDir: string = process.cwd()): string {
  const parsed = parseAgentSpec(spec);
  if (parsed.kind === "harness") return formatAgentSpec(parsed);
  const c = parsed.command;
  return c.includes("/") && !isAbsolute(c) ? resolve(baseDir, c) : c;
}

/** The directory of the shipped adapters: `adapters/` at the package root, next to `dist/` and `py/`.
 *  `AUTOSIM_TEST_ADAPTER_DIR` replaces it (tests). */
export function adapterDir(env: NodeJS.ProcessEnv = process.env): string {
  if (env.AUTOSIM_TEST_ADAPTER_DIR) return resolve(env.AUTOSIM_TEST_ADAPTER_DIR);
  const dir = join(packageRoot(), "adapters");
  try { return realpathSync(dir); } catch { return dir; }
}

/** An executable file at `path`, resolved to an absolute path, or null. */
function executable(path: string): string | null {
  try {
    accessSync(path, constants.X_OK);
    return statSync(path).isFile() ? resolve(path) : null;
  } catch { return null; }
}

/** `command` looked up like a shell does: a path as given, a name on PATH. */
export function lookupCommand(command: string, env: NodeJS.ProcessEnv): string | null {
  if (command.includes("/")) return executable(command);
  for (const dir of (env.PATH ?? "").split(delimiter)) {
    const hit = executable(join(dir || ".", command));
    if (hit) return hit;
  }
  return null;
}

/** The headless CLI the adapter runs, in this order: `AUTOSIM_HEADLESS_BIN`, the package's own
 *  dependency (`<package root>/node_modules/.bin/headless`), the copy hoisted beside the package in
 *  a project or global install (`<package root>/../.bin/headless` or `<package root>/../../.bin/headless`
 *  for scoped packages), then `headless` on PATH. The pinned dependency comes before PATH, so a run
 *  uses the version AutoSim was tested with. */
export function headlessBinary(env: NodeJS.ProcessEnv = process.env): string | null {
  if (env.AUTOSIM_HEADLESS_BIN) return lookupCommand(env.AUTOSIM_HEADLESS_BIN, env);
  const root = packageRoot();
  return executable(join(root, "node_modules", ".bin", "headless"))
    ?? executable(join(dirname(root), ".bin", "headless"))
    ?? executable(join(dirname(dirname(root)), ".bin", "headless"))
    ?? lookupCommand("headless", env);
}

/** The variables the adapter reads for its agent, model, effort and headless CLI (the
 *  `AUTOSIM_INTERNAL_*` names are set by AutoSim, never by the user). Set (or removed)
 *  on every spawn, so a value in the user's environment never reaches a call it was not chosen for. */
const ADAPTER_ENV = ["AUTOSIM_INTERNAL_AGENT_HARNESS", "AUTOSIM_INTERNAL_AGENT_MODEL", "AUTOSIM_INTERNAL_AGENT_EFFORT", "AUTOSIM_HEADLESS_BIN"] as const;

export interface AgentTarget {
  /** The executable a call spawns: the adapter's absolute path, or the user's command. */
  command: string;
  /** Values of `ADAPTER_ENV` for the spawn; an absent name is removed from the call's environment. */
  env: Partial<Record<typeof ADAPTER_ENV[number], string>>;
  harness: Harness | null;
  model: string | null;
  effort: string | null;
  /** The headless CLI an adapter target runs (its digest is part of the provenance). */
  headless: string | null;
}

/** What a call spawns for an agent spec. */
export function agentTarget(spec: string, env: NodeJS.ProcessEnv = process.env): AgentTarget {
  const parsed = parseAgentSpec(spec);
  if (parsed.kind === "command") {
    return { command: parsed.command, env: {}, harness: null, model: null, effort: null, headless: null };
  }
  const headless = headlessBinary(env);
  // A run's specs carry the model its resolution chose; a spec without one (from an older run spec)
  // takes the harness's default setting here, so the headless CLI still gets an explicit model.
  const model = parsed.model ?? harnessDefaultModel(parsed.harness, env)?.model ?? null;
  const out: AgentTarget["env"] = { AUTOSIM_INTERNAL_AGENT_HARNESS: parsed.harness };
  if (model) out.AUTOSIM_INTERNAL_AGENT_MODEL = model;
  if (parsed.effort) out.AUTOSIM_INTERNAL_AGENT_EFFORT = parsed.effort;
  if (headless) out.AUTOSIM_HEADLESS_BIN = headless;
  return {
    command: join(adapterDir(env), ADAPTER_FILE), env: out, harness: parsed.harness,
    model, effort: parsed.effort, headless,
  };
}

/** The spawn environment of a call: `env` with the adapter variables of `target` set or removed. A
 *  user's command keeps `AUTOSIM_HEADLESS_BIN` as the user set it. */
export function targetEnv(target: AgentTarget, env: NodeJS.ProcessEnv): NodeJS.ProcessEnv {
  const out: NodeJS.ProcessEnv = { ...env };
  for (const name of ADAPTER_ENV) {
    if (!target.harness && name === "AUTOSIM_HEADLESS_BIN") continue;
    const v = target.env[name];
    if (v === undefined) delete out[name];
    else out[name] = v;
  }
  return out;
}

/** The binary of `harness` on PATH (the headless CLI starts it from there), or null. */
export function harnessBinary(harness: Harness, env: NodeJS.ProcessEnv): string | null {
  return lookupCommand(HARNESSES[harness].binary, env);
}
