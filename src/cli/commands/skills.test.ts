import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, describe, expect, it } from "vitest";

import { packageRoot } from "../../util/pythonPlane.js";
import {
  chooseSkillsInstall, installSkills, listBundledSkills, projectRoot, resolveSkillDestinations, skillsInstallCommand, skillsSourceDir, type Ask,
} from "./skills.js";

const dirs: string[] = [];
const tmp = (): string => {
  const d = realpathSync(mkdtempSync(join(tmpdir(), "skills-")));
  dirs.push(d);
  return d;
};
afterAll(() => {
  for (const d of dirs) rmSync(d, { recursive: true, force: true });
});

describe("autosim skills", () => {
  it("bundles the quickstart, data-preparation, search, and literature skills with valid frontmatter", () => {
    const skills = listBundledSkills(skillsSourceDir());
    expect(skills.map((s) => s.name)).toEqual([
      "autosim-find-literature",
      "autosim-prepare-data",
      "autosim-quickstart",
      "autosim-search",
    ]);
    for (const s of skills) {
      expect(s.description.length).toBeGreaterThan(20);
      expect(s.description).toMatch(/Use when /);
      expect(existsSync(join(s.dir, "SKILL.md"))).toBe(true);
    }
  });

  it("resolves auto destinations to ~/.agents/skills plus detected agent config dirs", () => {
    const home = tmp();
    mkdirSync(join(home, ".claude"));
    mkdirSync(join(home, ".codex"));
    const dests = resolveSkillDestinations({}, { HOME: home });
    expect(dests).toEqual([
      join(home, ".agents", "skills"),
      join(home, ".claude", "skills"),
      join(home, ".codex", "skills"),
    ]);
  });

  it("supports explicit targets, rejects unknown targets, and rejects --dir with --target", () => {
    const home = tmp();
    expect(resolveSkillDestinations({ target: "gemini,claude" }, { HOME: home })).toEqual([
      join(home, ".gemini", "skills"),
      join(home, ".claude", "skills"),
    ]);
    expect(resolveSkillDestinations({ target: "all" }, { HOME: home })).toHaveLength(5);
    expect(() => resolveSkillDestinations({ target: "unknown" }, { HOME: home })).toThrow(/unknown skills target/);
    expect(() => resolveSkillDestinations({ target: "claude", dir: tmp() }, { HOME: home })).toThrow(/--dir names one directory/);
  });

  it("installs bundled skills without touching sibling user skills and supports dry-run", () => {
    const dest = tmp();
    const sibling = join(dest, "my-custom-skill");
    mkdirSync(sibling);
    writeFileSync(join(sibling, "SKILL.md"), "---\nname: my-custom-skill\n---\n");

    const plan = installSkills({ dir: dest, dryRun: true });
    expect(plan.status).toBe("planned");
    expect(existsSync(join(dest, "autosim-quickstart"))).toBe(false);

    const installed = installSkills({ dir: dest });
    expect(installed.status).toBe("installed");
    expect(installed.destinations).toEqual([dest]);
    expect(existsSync(join(dest, "autosim-quickstart", "SKILL.md"))).toBe(true);
    expect(existsSync(join(dest, "autosim-prepare-data", "SKILL.md"))).toBe(true);
    expect(existsSync(join(dest, "autosim-search", "SKILL.md"))).toBe(true);
    expect(existsSync(join(dest, "autosim-find-literature", "SKILL.md"))).toBe(true);
    expect(readFileSync(join(sibling, "SKILL.md"), "utf8")).toContain("my-custom-skill");
  });

  it("refuses to install skills inside the AutoSim package itself", () => {
    expect(() => installSkills({ dir: join(packageRoot(), "tmp-skills") })).toThrow(/outside the AutoSim package/);
  });

  it("installs into the project with --project: the Git top level, else the current directory", () => {
    const home = tmp();
    mkdirSync(join(home, ".claude"));
    const plain = tmp();
    expect(resolveSkillDestinations({ project: true }, { HOME: home }, plain)).toEqual([
      join(plain, ".agents", "skills"),
      join(plain, ".claude", "skills"),
    ]);
    const repo = tmp();
    execFileSync("git", ["init", "-q", repo]);
    mkdirSync(join(repo, "sub", "dir"), { recursive: true });
    expect(projectRoot(join(repo, "sub", "dir"))).toBe(repo);
    expect(resolveSkillDestinations({ project: true, target: "codex" }, { HOME: home }, join(repo, "sub"))).toEqual([join(repo, ".codex", "skills")]);
    expect(() => resolveSkillDestinations({ project: true, dir: tmp() }, { HOME: home })).toThrow(/--dir names one directory/);
    const report = installSkills({ project: true, target: "claude" }, { HOME: home }, skillsSourceDir(), repo);
    expect(report.destinations).toEqual([join(repo, ".claude", "skills")]);
    expect(existsSync(join(repo, ".claude", "skills", "autosim-search", "SKILL.md"))).toBe(true);
  });

  it("asks for the scope and the agents in a terminal, with the detected agents as the default", async () => {
    const home = tmp();
    mkdirSync(join(home, ".codex"));
    const cwd = tmp();
    const scripted = (answers: string[]) => {
      const questions: string[] = [];
      const ask: Ask = async (q) => { questions.push(q); return answers.shift() ?? ""; };
      return { ask, questions };
    };
    expect(await chooseSkillsInstall(scripted(["", ""]).ask, { HOME: home }, cwd)).toEqual({ project: false, target: "agents,codex" });
    const s = scripted(["3", "2", "claude, 5,claude"]);
    expect(await chooseSkillsInstall(s.ask, { HOME: home }, cwd)).toEqual({ project: true, target: "claude,cursor" });
    // An answer that names no choice is asked again; the menu shows the project's directories.
    expect(s.questions).toHaveLength(3);
    expect(s.questions[2]).toContain(join(cwd, ".claude", "skills"));
    expect(s.questions[2]).toMatch(/gemini .*\(not detected\)/);
    expect(await chooseSkillsInstall(scripted(["1", "bogus", "1"]).ask, { HOME: home }, cwd)).toEqual({ project: false, target: "agents" });
  });

  it("installs without asking when a flag is given or no terminal is attached", async () => {
    const home = tmp();
    mkdirSync(join(home, ".claude"));
    const never: Ask = async () => { throw new Error("asked"); };
    const out: string[] = [];
    const write = process.stdout.write.bind(process.stdout);
    process.stdout.write = ((chunk: string) => { out.push(String(chunk)); return true; }) as typeof process.stdout.write;
    try {
      await skillsInstallCommand({}, { interactive: false, ask: never, env: { HOME: home }, cwd: tmp() });
      await skillsInstallCommand({ target: "claude", dryRun: true }, { interactive: true, ask: never, env: { HOME: home }, cwd: tmp() });
      const project = tmp();
      await skillsInstallCommand({}, { interactive: true, ask: async (q) => (q.startsWith("Install the") ? "2" : "claude"), env: { HOME: home }, cwd: project });
      expect(existsSync(join(project, ".claude", "skills", "autosim-quickstart", "SKILL.md"))).toBe(true);
    } finally {
      process.stdout.write = write;
    }
    expect(existsSync(join(home, ".agents", "skills", "autosim-quickstart", "SKILL.md"))).toBe(true);
    expect(existsSync(join(home, ".claude", "skills", "autosim-quickstart", "SKILL.md"))).toBe(true);
    expect(out.join("")).toMatch(/would install 4 skill\(s\)/);
  });

  it("ships consistent Claude and Codex desktop plugin manifests and icons", () => {
    const root = packageRoot();
    const readJson = (rel: string): Record<string, unknown> => JSON.parse(readFileSync(join(root, rel), "utf8"));
    const pkgVersion = readJson("package.json").version;

    const claudePlugin = readJson(".claude-plugin/plugin.json");
    const claudeMarket = readJson(".claude-plugin/marketplace.json") as { name: string; plugins: Array<Record<string, unknown>> };
    const agentPlugin = readJson("plugin.json") as Record<string, unknown>;
    const codexMarket = readJson(".agents/plugins/marketplace.json") as { name: string; plugins: Array<Record<string, unknown>> };

    expect(claudePlugin.name).toBe("autosim");
    expect(claudePlugin.version).toBe(pkgVersion);
    expect(existsSync(join(root, String(claudePlugin.icon)))).toBe(true);
    expect(claudeMarket.name).toBe("sakana-autosim");
    expect(claudeMarket.plugins).toEqual([expect.objectContaining({ name: "autosim", source: "./", version: pkgVersion })]);

    expect(agentPlugin.name).toBe("autosim");
    expect(agentPlugin.version).toBe(pkgVersion);
    const openai = (agentPlugin.extensions as Record<string, Record<string, unknown>>)["com.openai"]!;
    expect(openai.requires_local_executor).toBe(true);
    const iface = openai.interface as Record<string, string>;
    for (const key of ["logo", "logoDark", "composerIcon", "composerIconDark"]) {
      expect(existsSync(join(root, iface[key]!))).toBe(true);
    }
    expect(codexMarket.name).toBe("sakana-autosim");
    expect(codexMarket.plugins).toEqual([
      expect.objectContaining({ name: "autosim", source: { source: "local", path: "./" } }),
    ]);
  });
});
