// `autosim skills`: list and install the Agent Skills bundled with AutoSim (`skills/<name>/SKILL.md`).
//
// Coding agents (Claude Code, Codex CLI, Gemini CLI, Cursor, OpenCode, Pi, Sakana Code) read skills from
// `~/.agents/skills/` and/or their own `~/.<agent>/skills/` directory. Shipping the skills inside
// the package lets a user or agent install them locally with one command (`autosim skills install`)
// even before a repository is public.
//
// Two scopes: the home directory (`~/.<agent>/skills`, every project; the default) and one project
// (`--project`: `<project>/.<agent>/skills`, where `<project>` is the Git top level of the current
// directory, else the current directory). Run in a terminal without `--target`, `--dir`, `--project`,
// `--dry-run` or `--json`, the command asks for the scope and the agents; with any of them, or
// without a terminal (an agent's shell), it installs without asking.

import { spawnSync } from "node:child_process";
import { cpSync, existsSync, mkdirSync, readdirSync, readFileSync, rmSync } from "node:fs";
import { homedir } from "node:os";
import { join, resolve, sep } from "node:path";
import { createInterface } from "node:readline/promises";
import YAML from "yaml";

import { packageRoot } from "../../util/pythonPlane.js";

export interface BundledSkill {
  name: string;
  description: string;
  dir: string;
}

export interface SkillsInstallReport {
  status: "installed" | "planned";
  source: string;
  skills: string[];
  destinations: string[];
}

export const SKILL_TARGETS: Record<string, { dotDir: string; rel: string }> = {
  agents: { dotDir: ".agents", rel: join(".agents", "skills") },
  claude: { dotDir: ".claude", rel: join(".claude", "skills") },
  codex: { dotDir: ".codex", rel: join(".codex", "skills") },
  gemini: { dotDir: ".gemini", rel: join(".gemini", "skills") },
  cursor: { dotDir: ".cursor", rel: join(".cursor", "skills") },
  sakana: { dotDir: ".sakana", rel: join(".sakana", "skills") },
};

const AUTO_DETECT_AGENTS = ["claude", "codex", "gemini", "cursor", "sakana"] as const;

export interface SkillsInstallOptions {
  /** auto (default), all, or a comma-separated subset of `SKILL_TARGETS`. */
  target?: string;
  /** One explicit directory, in place of the per-agent directories. */
  dir?: string;
  /** The per-agent directories of the project in place of those of the home directory. */
  project?: boolean;
  dryRun?: boolean;
}

/** The project of `--project`: the Git top level of `cwd`, else `cwd`. */
export function projectRoot(cwd: string = process.cwd()): string {
  const r = spawnSync("git", ["-C", cwd, "rev-parse", "--show-toplevel"], { encoding: "utf8" });
  return r.status === 0 && r.stdout.trim() ? resolve(r.stdout.trim()) : resolve(cwd);
}

/** The agents whose configuration directory exists in the home directory, after the shared
 *  `agents` directory, which `auto` always includes. */
function detectedTargets(env: NodeJS.ProcessEnv): string[] {
  const home = env.HOME?.trim() || homedir();
  return ["agents", ...AUTO_DETECT_AGENTS.filter((a) => existsSync(join(home, SKILL_TARGETS[a]!.dotDir)))];
}

export function skillsSourceDir(root: string = packageRoot()): string {
  return join(root, "skills");
}

function parseFrontmatter(content: string): { name?: string; description?: string } {
  const match = /^---\r?\n([\s\S]*?)\r?\n---(?:\r?\n|$)/.exec(content);
  if (!match?.[1]) return {};
  try {
    const parsed = YAML.parse(match[1]) as Record<string, unknown> | null;
    if (!parsed || typeof parsed !== "object") return {};
    return {
      name: typeof parsed.name === "string" ? parsed.name.trim() : undefined,
      description: typeof parsed.description === "string" ? parsed.description.trim() : undefined,
    };
  } catch {
    return {};
  }
}

/** Return the bundled skills found under `source` (`<name>/SKILL.md`), sorted by name. */
export function listBundledSkills(source: string = skillsSourceDir()): BundledSkill[] {
  if (!existsSync(source)) return [];
  const entries = readdirSync(source, { withFileTypes: true })
    .filter((d) => d.isDirectory())
    .sort((a, b) => a.name.localeCompare(b.name));
  const out: BundledSkill[] = [];
  for (const entry of entries) {
    const dir = join(source, entry.name);
    const skillMd = join(dir, "SKILL.md");
    if (!existsSync(skillMd)) continue;
    const fm = parseFrontmatter(readFileSync(skillMd, "utf8"));
    out.push({
      name: fm.name || entry.name,
      description: fm.description || "",
      dir,
    });
  }
  return out;
}

/** Resolve target skill directories from `--dir`, or from `--target` (default `auto`) under the home
 *  directory or, with `--project`, under the project of `cwd`. `auto` detects the agents in the home
 *  directory in both scopes. */
export function resolveSkillDestinations(
  opts: { target?: string; dir?: string; project?: boolean } = {},
  env: NodeJS.ProcessEnv = process.env,
  cwd: string = process.cwd(),
): string[] {
  if (opts.dir && (opts.target || opts.project)) {
    throw new Error("skills install: --dir names one directory; pass it alone, or use --target with or without --project");
  }
  if (opts.dir) return [resolve(opts.dir)];

  const home = env.HOME?.trim() || homedir();
  const base = opts.project ? projectRoot(cwd) : home;
  const raw = (opts.target ?? "auto").trim();
  if (!raw || raw === "auto") {
    return detectedTargets(env).map((name) => join(base, SKILL_TARGETS[name]!.rel));
  }
  if (raw === "all") {
    return Object.values(SKILL_TARGETS).map((cfg) => join(base, cfg.rel));
  }
  const names = raw.split(",").map((s) => s.trim()).filter(Boolean);
  const valid = Object.keys(SKILL_TARGETS);
  const out: string[] = [];
  for (const name of names) {
    const cfg = SKILL_TARGETS[name];
    if (!cfg) {
      throw new Error(`unknown skills target '${name}'; available: auto, all, ${valid.join(", ")}`);
    }
    const dest = join(base, cfg.rel);
    if (!out.includes(dest)) out.push(dest);
  }
  return out;
}

/** Copy every bundled skill directory into each resolved destination. */
export function installSkills(
  opts: SkillsInstallOptions = {},
  env: NodeJS.ProcessEnv = process.env,
  source: string = skillsSourceDir(),
  cwd: string = process.cwd(),
): SkillsInstallReport {
  const skills = listBundledSkills(source);
  if (!skills.length) throw new Error(`no bundled skills found at ${source}`);
  const destinations = resolveSkillDestinations(opts, env, cwd);
  const pkgRoot = resolve(packageRoot());
  for (const dest of destinations) {
    if (dest === pkgRoot || dest.startsWith(pkgRoot + sep)) {
      throw new Error(`skills destination must lie outside the AutoSim package (${pkgRoot})`);
    }
  }
  if (!opts.dryRun) {
    for (const dest of destinations) {
      mkdirSync(dest, { recursive: true });
      for (const skill of skills) {
        const targetDir = join(dest, skill.name);
        rmSync(targetDir, { recursive: true, force: true });
        cpSync(skill.dir, targetDir, { recursive: true });
      }
    }
  }
  return {
    status: opts.dryRun ? "planned" : "installed",
    source,
    skills: skills.map((s) => s.name),
    destinations,
  };
}

export function skillsListCommand(opts: { json?: boolean } = {}): void {
  const source = skillsSourceDir();
  const skills = listBundledSkills(source);
  if (opts.json) {
    process.stdout.write(JSON.stringify({ source, skills: skills.map(({ name, description, dir }) => ({ name, description, dir })) }, null, 2) + "\n");
    return;
  }
  if (!skills.length) {
    process.stdout.write(`no bundled skills found at ${source}\n`);
    return;
  }
  process.stdout.write(`bundled skills (${source}):\n`);
  const width = Math.max(...skills.map((s) => s.name.length));
  for (const s of skills) {
    process.stdout.write(`  ${s.name.padEnd(width)}  ${s.description}\n`);
  }
}

/** Asks one question and returns the answer; rejects when the input ends. */
export type Ask = (question: string) => Promise<string>;

/** The scope and the agents of an interactive install, asked with `ask`. An empty answer takes the
 *  default: the home directory, and the agents `auto` detects. An answer that names no choice is
 *  asked again. */
export async function chooseSkillsInstall(ask: Ask, env: NodeJS.ProcessEnv = process.env, cwd: string = process.cwd()): Promise<{ project: boolean; target: string }> {
  const home = env.HOME?.trim() || homedir();
  const project = projectRoot(cwd);
  let scope = "";
  while (!["1", "2"].includes(scope)) {
    scope = (await ask(
      "Install the AutoSim skills for\n" +
      `  1) every project: your home directory (${join(home, ".<agent>", "skills")})\n` +
      `  2) this project only: ${join(project, ".<agent>", "skills")}\n` +
      "Choice [1]: ")).trim() || "1";
  }
  const names = Object.keys(SKILL_TARGETS);
  const detected = detectedTargets(env);
  const base = scope === "2" ? project : home;
  const menu = names.map((n, i) => `  ${i + 1}) ${n.padEnd(7)} ${join(base, SKILL_TARGETS[n]!.rel)}${detected.includes(n) ? "" : "   (not detected)"}`);
  for (;;) {
    const answer = (await ask(
      "Install for which agents? (`agents` is the shared directory of the Agent Skills standard)\n" +
      `${menu.join("\n")}\n` +
      `Numbers or names, separated by commas [${detected.join(",")}]: `)).trim();
    if (!answer) return { project: scope === "2", target: detected.join(",") };
    const picked = answer.split(",").map((a) => a.trim()).filter(Boolean)
      .map((a) => (/^\d+$/.test(a) ? names[Number(a) - 1] : names.includes(a) ? a : undefined));
    if (picked.length && picked.every((p): p is string => p !== undefined)) {
      return { project: scope === "2", target: [...new Set(picked)].join(",") };
    }
  }
}

export async function skillsInstallCommand(
  opts: SkillsInstallOptions & { json?: boolean } = {},
  io: { interactive?: boolean; ask?: Ask; env?: NodeJS.ProcessEnv; cwd?: string } = {},
): Promise<void> {
  const env = io.env ?? process.env;
  const cwd = io.cwd ?? process.cwd();
  const flags = opts.target !== undefined || opts.dir !== undefined || opts.project || opts.dryRun || opts.json;
  const interactive = io.interactive ?? (process.stdin.isTTY === true && process.stdout.isTTY === true);
  let chosen: SkillsInstallOptions = opts;
  if (!flags && interactive) {
    if (io.ask) {
      chosen = { ...opts, ...(await chooseSkillsInstall(io.ask, env, cwd)) };
    } else {
      // The line iterator keeps answers typed before their question (rl.question drops them).
      const rl = createInterface({ input: process.stdin, output: process.stdout });
      const lines = rl[Symbol.asyncIterator]();
      const ask: Ask = async (question) => {
        const cut = question.lastIndexOf("\n") + 1;
        process.stdout.write(question.slice(0, cut));
        rl.setPrompt(question.slice(cut));
        rl.prompt();
        const line = await lines.next();
        if (line.done) throw new Error("skills install: no answer; pass --target and, for one project, --project");
        return line.value;
      };
      try {
        chosen = { ...opts, ...(await chooseSkillsInstall(ask, env, cwd)) };
      } finally {
        rl.close();
      }
    }
  }
  const report = installSkills(chosen, env, skillsSourceDir(), cwd);
  if (opts.json) {
    process.stdout.write(JSON.stringify(report, null, 2) + "\n");
    return;
  }
  const verb = report.status === "planned" ? "would install" : "installed";
  process.stdout.write(`${verb} ${report.skills.length} skill(s): ${report.skills.join(", ")}\n`);
  for (const dest of report.destinations) {
    process.stdout.write(`  -> ${dest}\n`);
  }
}
