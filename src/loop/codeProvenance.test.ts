import { execFileSync } from "node:child_process";
import { mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, describe, expect, it } from "vitest";
import { runCommand } from "../cli/commands/run.js";
import { packageRoot, repositoryState, runGitFields } from "./codeProvenance.js";

const here = packageRoot();
const head = execFileSync("git", ["rev-parse", "HEAD"], { cwd: here, encoding: "utf8" }).trim();
const dirs: string[] = [];
const tmp = (p: string) => { const d = realpathSync(mkdtempSync(join(tmpdir(), p))); dirs.push(d); return d; };
afterAll(() => { for (const d of dirs) rmSync(d, { recursive: true, force: true }); });

describe("run.json records the commit of the code that runs", () => {
  it("a bundle outside every repository: git is the AutoSim checkout, no bundleGit", async () => {
    const dir = tmp("autosim-codeprov-");
    await runCommand({ kb: join(dir, "kb.sqlite"), datasets: "ds1", agent: "a", iterations: 1, eval: "stub", analysis: "stub", quiet: true });
    const run = JSON.parse(readFileSync(join(dir, "run.json"), "utf8"));
    expect(run.git.sha).toBe(head);
    expect(run.git.root).toBe(here);
    expect(typeof run.git.dirty).toBe("boolean");
    expect(run.git.dirty).toBe(run.git.status.length > 0);
    expect(run).not.toHaveProperty("bundleGit");
  }, 60_000);

  it("a bundle inside another repository: that repository is bundleGit, git stays the code", () => {
    const repo = tmp("autosim-codeprov-repo-");
    const g = (...a: string[]) => execFileSync("git", ["-c", "user.name=t", "-c", "user.email=t@example.org", ...a], { cwd: repo, encoding: "utf8" }).trim();
    g("init", "-q");
    writeFileSync(join(repo, "a.txt"), "a\n");
    g("add", "a.txt");
    g("commit", "-q", "-m", "a");
    writeFileSync(join(repo, "b.txt"), "b\n");
    const fields = runGitFields(repo);
    expect(fields.git.sha).toBe(head);
    expect(fields.bundleGit).toMatchObject({ repository: repo, sha: g("rev-parse", "HEAD"), dirty: true });
    expect(fields.bundleGit!.status).toContain("b.txt");
  });

  it("a code root outside every repository (an exported copy): sha and dirty are null", () => {
    const exported = tmp("autosim-codeprov-export-");
    expect(repositoryState(exported)).toBeNull();
    expect(runGitFields(exported, exported).git).toEqual({ sha: null, status: null, dirty: null, root: exported, repository: null });
  });

  it("an installed package inside the user's repository: no commit, the package version instead", () => {
    const project = tmp("autosim-codeprov-project-");
    execFileSync("git", ["init", "-q"], { cwd: project });
    const installed = join(project, "node_modules", "@sakana-ai", "autosim");
    mkdirSync(installed, { recursive: true });
    expect(repositoryState(installed)?.repository).toBe(project);
    const fields = runGitFields(project, installed);
    expect(fields.git).toEqual({ sha: null, status: null, dirty: null, root: installed, repository: null });
    expect(fields.package).toEqual({ name: "@sakana-ai/autosim", version: JSON.parse(readFileSync(join(here, "package.json"), "utf8")).version });
    expect(fields.bundleGit?.repository).toBe(project);
  });
});
