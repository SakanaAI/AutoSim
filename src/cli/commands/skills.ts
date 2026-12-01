// `autosim skills`: list and install the Agent Skills bundled with AutoSim (`skills/<name>/SKILL.md`).
//
// Coding agents (Claude Code, Codex CLI, Gemini CLI, Cursor, OpenCode, Pi) read skills from
// `~/.agents/skills/` and/or their own `~/.<agent>/skills/` directory. Shipping the skills inside
// the package lets a user or agent install them locally with one command (`autosim skills install`)
// even before a repository is public.

import { cpSync, existsSync, mkdirSync, readdirSync, readFileSync, rmSync } from "node:fs";
import { homedir } from "node:os";
import { join, resolve, sep } from "node:path";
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
};

const AUTO_DETECT_AGENTS = ["claude", "codex", "gemini", "cursor"] as const;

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

/** Resolve target skill directories from `--dir` or `--target` (default `auto`). */
export function resolveSkillDestinations(
  opts: { target?: string; dir?: string } = {},
  env: NodeJS.ProcessEnv = process.env,
): string[] {
  if (opts.dir && opts.target) {
    throw new Error("skills install: pass --dir or --target, one at a time");
  }
  if (opts.dir) return [resolve(opts.dir)];

  const home = env.HOME?.trim() || homedir();
  const raw = (opts.target ?? "auto").trim();
  if (!raw || raw === "auto") {
    const dests = [join(home, SKILL_TARGETS.agents!.rel)];
    for (const agent of AUTO_DETECT_AGENTS) {
      const cfg = SKILL_TARGETS[agent]!;
      if (existsSync(join(home, cfg.dotDir))) {
        dests.push(join(home, cfg.rel));
      }
    }
    return dests;
  }
  if (raw === "all") {
    return Object.values(SKILL_TARGETS).map((cfg) => join(home, cfg.rel));
  }
  const names = raw.split(",").map((s) => s.trim()).filter(Boolean);
  const valid = Object.keys(SKILL_TARGETS);
  const out: string[] = [];
  for (const name of names) {
    const cfg = SKILL_TARGETS[name];
    if (!cfg) {
      throw new Error(`unknown skills target '${name}'; available: auto, all, ${valid.join(", ")}`);
    }
    const dest = join(home, cfg.rel);
    if (!out.includes(dest)) out.push(dest);
  }
  return out;
}

/** Copy every bundled skill directory into each resolved destination. */
export function installSkills(
  opts: { target?: string; dir?: string; dryRun?: boolean } = {},
  env: NodeJS.ProcessEnv = process.env,
  source: string = skillsSourceDir(),
): SkillsInstallReport {
  const skills = listBundledSkills(source);
  if (!skills.length) throw new Error(`no bundled skills found at ${source}`);
  const destinations = resolveSkillDestinations(opts, env);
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
  for (const s of skills) {
    process.stdout.write(`  ${s.name.padEnd(22)} ${s.description}\n`);
  }
}

export function skillsInstallCommand(opts: { target?: string; dir?: string; dryRun?: boolean; json?: boolean } = {}): void {
  const report = installSkills(opts);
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
