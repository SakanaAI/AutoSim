import { existsSync, mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, describe, expect, it } from "vitest";

import { packageRoot } from "../../util/pythonPlane.js";
import { installSkills, listBundledSkills, resolveSkillDestinations, skillsSourceDir } from "./skills.js";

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
  it("bundles the quickstart, data-preparation, and search skills with valid frontmatter", () => {
    const skills = listBundledSkills(skillsSourceDir());
    expect(skills.map((s) => s.name)).toEqual([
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
    expect(() => resolveSkillDestinations({ target: "claude", dir: tmp() }, { HOME: home })).toThrow(/one at a time/);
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
    expect(readFileSync(join(sibling, "SKILL.md"), "utf8")).toContain("my-custom-skill");
  });

  it("refuses to install skills inside the AutoSim package itself", () => {
    expect(() => installSkills({ dir: join(packageRoot(), "tmp-skills") })).toThrow(/outside the AutoSim package/);
  });
});
