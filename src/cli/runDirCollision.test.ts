// The commands printed for a run directory that cannot take the run, and after a resumable stop.
import { mkdirSync, mkdtempSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, describe, expect, it } from "vitest";

import { kbVersionCount, runDirCollisionMessage, shellWord, stoppedRunCommand } from "./runDirCollision.js";

const { DatabaseSync } = createRequire(import.meta.url)("node:sqlite") as typeof import("node:sqlite");

const dirs: string[] = [];
const tmp = (): string => { const d = realpathSync(mkdtempSync(join(tmpdir(), "collision-"))); dirs.push(d); return d; };
afterAll(() => { for (const d of dirs) rmSync(d, { recursive: true, force: true }); });

/** A finished run in `dir`: run.json and a KB with one version of each of `datasets`. */
function finishedRun(dir: string, datasets: string[], kbFile = "kb.sqlite"): void {
  mkdirSync(dir, { recursive: true });
  writeFileSync(join(dir, "run.json"), "{}\n");
  for (const name of ["attempts", "rollouts"]) mkdirSync(join(dir, name));
  const db = new DatabaseSync(join(dir, kbFile));
  db.exec("CREATE TABLE simulations (id TEXT PRIMARY KEY, datasetId TEXT)");
  for (const d of datasets) db.prepare("INSERT INTO simulations VALUES (?, ?)").run(`${d}-v1`, d);
  db.close();
}

const ARGS = ["run", "--app", "autosim", "--datasets", "damped_wave", "--agent", "claude", "--iterations", "2"];

describe("the refusal of a run directory that holds a run", () => {
  it("repeats the user's arguments with a new --kb, relative to the current directory", () => {
    const cwd = tmp();
    finishedRun(join(cwd, "runs", "smoke"), ["damped_wave"]);
    const args = [...ARGS, "--kb", "runs/smoke/kb.sqlite"];
    expect(runDirCollisionMessage(join(cwd, "runs", "smoke", "run.json"), args, cwd)).toBe([
      "error: runs/smoke already holds a run (run.json); AutoSim never overwrites a run. Next, one of:",
      "  continue from that run:        autosim run --app autosim --datasets damped_wave --agent claude --iterations 2 --kb runs/smoke-2/kb.sqlite --previous-kb runs/smoke/kb.sqlite",
      "  run again in a new directory:  autosim run --app autosim --datasets damped_wave --agent claude --iterations 2 --kb runs/smoke-2/kb.sqlite",
      "  remove that run first:         rm -r runs/smoke",
      "",
    ].join("\n"));
  });

  it("takes the next free directory, the --kb=value form, an earlier --previous-kb, and quotes paths", () => {
    const cwd = tmp();
    const dir = join(cwd, "my runs", "a");
    finishedRun(dir, ["rotation"], "k.sqlite");
    mkdirSync(`${dir}-2`, { recursive: true });
    const args = ["init", "--kb=my runs/a/k.sqlite", "--previous-kb", "old/kb.sqlite", "--datasets", "rotation"];
    const lines = runDirCollisionMessage(join(dir, "attempts"), args, cwd).split("\n");
    expect(lines[0]).toBe("error: my runs/a already holds a run (attempts); AutoSim never overwrites a run. Next, one of:");
    expect(lines[1]).toBe("  continue from that run:        autosim init --kb 'my runs/a-3/k.sqlite' --previous-kb 'my runs/a/k.sqlite' --datasets rotation");
    expect(lines[2]).toBe("  run again in a new directory:  autosim init --kb 'my runs/a-3/k.sqlite' --previous-kb old/kb.sqlite --datasets rotation");
    expect(lines[3]).toBe("  remove that run first:         rm -r 'my runs/a'");
    // A directory outside the current one is shown with its absolute path.
    expect(runDirCollisionMessage(join(dir, "run.json"), ["run", "--kb", join(dir, "k.sqlite")], tmp()))
      .toContain(`rm -r '${dir}'`);
    expect(shellWord("it's")).toBe("'it'\\''s'");
  });

  it("never offers to remove the current directory: the project root holds the run, a new run goes to runs/<dataset>", () => {
    const project = tmp();
    mkdirSync(join(project, "autosim", "metrics"), { recursive: true });
    finishedRun(project, ["damped_wave"]);
    const message = runDirCollisionMessage(join(project, "run.json"), [...ARGS, "--kb", "kb.sqlite"], project);
    expect(message).not.toContain("rm -r");
    expect(message).toContain("  continue from that run:        autosim run --app autosim --datasets damped_wave --agent claude --iterations 2 --kb runs/damped_wave/kb.sqlite --previous-kb kb.sqlite\n");
    expect(message).toContain("  run again in a new directory:  autosim run --app autosim --datasets damped_wave --agent claude --iterations 2 --kb runs/damped_wave/kb.sqlite\n");
    expect(message).toContain("also holds files that are not the run's, so no removal command is given");
    // The next free name below runs/, and the same refusal from a directory inside the project.
    mkdirSync(join(project, "runs", "damped_wave"), { recursive: true });
    const inside = runDirCollisionMessage(join(project, "run.json"), [...ARGS, "--kb", "../kb.sqlite"], join(project, "autosim"));
    expect(inside).not.toContain("rm -r");
    expect(inside).toContain(`--kb ${join(project, "runs", "damped_wave-2", "kb.sqlite")}`);
  });

  it("never offers to remove a directory that holds files other than the run's", () => {
    const cwd = tmp();
    const dir = join(cwd, "results");
    finishedRun(dir, ["damped_wave"]);
    writeFileSync(join(dir, "notes.txt"), "mine\n");
    const message = runDirCollisionMessage(join(dir, "run.json"), [...ARGS, "--kb", "results/kb.sqlite"], cwd);
    expect(message).not.toContain("rm -r");
    expect(message).toContain("--kb results/runs/damped_wave/kb.sqlite");
  });

  it("offers the continuation only when that run holds a version of a requested dataset", () => {
    const cwd = tmp();
    finishedRun(join(cwd, "runs", "check"), ["damped_wave"]);
    const args = ["run", "--app", "autosim", "--datasets", "plankton_patches", "--kb", "runs/check/kb.sqlite"];
    const message = runDirCollisionMessage(join(cwd, "runs", "check", "run.json"), args, cwd);
    expect(message).not.toContain("continue from that run");
    expect(message).toContain("  run again in a new directory:  autosim run --app autosim --datasets plankton_patches --kb runs/check-2/kb.sqlite\n");
    expect(message).toContain("that run holds no version of plankton_patches, so it cannot be continued\n");
    // A run that stopped before its first version cannot be continued either.
    const empty = join(cwd, "runs", "empty");
    finishedRun(empty, []);
    expect(runDirCollisionMessage(join(empty, "run.json"), [...ARGS, "--kb", "runs/empty/kb.sqlite"], cwd))
      .not.toContain("continue from that run");
  });

  it("names a KB left without run.json by a start that failed, and never offers to continue from it", () => {
    const cwd = tmp();
    const dir = join(cwd, "runs", "check-2");
    finishedRun(dir, ["damped_wave"]);
    for (const name of ["run.json", "attempts", "rollouts"]) rmSync(join(dir, name), { recursive: true });
    writeFileSync(join(dir, "application-seed.json"), "{}\n");
    const message = runDirCollisionMessage(join(dir, "kb.sqlite"), [...ARGS, "--kb", "runs/check-2/kb.sqlite"], cwd);
    expect(message.split("\n")).toEqual([
      "error: runs/check-2 holds a knowledge base (kb.sqlite) without run.json, left by a start that did not finish; AutoSim never reuses it. Next, one of:",
      "  run again in a new directory:  autosim run --app autosim --datasets damped_wave --agent claude --iterations 2 --kb runs/check-3/kb.sqlite",
      "  remove it first:              rm -r runs/check-2",
      "",
    ]);
  });
});

describe("the command after a resumable stop", () => {
  it("continues from the stopped run's KB when it holds a version, with --previous-kb replaced", () => {
    const cwd = tmp();
    finishedRun(join(cwd, "runs", "first"), ["damped_wave"]);
    const args = [...ARGS, "--kb", "runs/first/kb.sqlite"];
    expect(stoppedRunCommand(join(cwd, "runs", "first", "kb.sqlite"), true, args, cwd)).toBe(
      "continue with: autosim run --app autosim --datasets damped_wave --agent claude --iterations 2 --kb runs/first-2/kb.sqlite --previous-kb runs/first/kb.sqlite");
    const continued = [...ARGS, "--previous-kb", "runs/older/kb.sqlite", "--kb", "runs/first/kb.sqlite"];
    expect(stoppedRunCommand(join(cwd, "runs", "first", "kb.sqlite"), true, continued, cwd)).toBe(
      "continue with: autosim run --app autosim --datasets damped_wave --agent claude --iterations 2 --previous-kb runs/first/kb.sqlite --kb runs/first-2/kb.sqlite");
  });

  it("repeats the command in a new directory when the KB holds no version (a continuation would be refused)", () => {
    const cwd = tmp();
    finishedRun(join(cwd, "runs", "first"), []);
    expect(stoppedRunCommand(join(cwd, "runs", "first", "kb.sqlite"), false, [...ARGS, "--kb", "runs/first/kb.sqlite"], cwd)).toBe(
      "run the same command again in a new directory (no version was recorded, so there is nothing to continue from): " +
      "autosim run --app autosim --datasets damped_wave --agent claude --iterations 2 --kb runs/first-2/kb.sqlite");
    // From the project root, the new run goes below runs/.
    expect(stoppedRunCommand(join(cwd, "kb.sqlite"), false, [...ARGS, "--kb", "kb.sqlite"], cwd)).toMatch(/--kb runs\/damped_wave\/kb\.sqlite$/);
    // Without the typed arguments, in words.
    expect(stoppedRunCommand("/r/kb.sqlite", true, null)).toBe("continue with the same options plus --previous-kb /r/kb.sqlite and a new --kb");
    expect(stoppedRunCommand("/r/kb.sqlite", false, null)).toBe(
      "run the same command again with a new --kb (no version was recorded, so there is nothing to continue from)");
  });

  it("counts the versions of the requested datasets in a KB", () => {
    const dir = join(tmp(), "r");
    finishedRun(dir, ["a", "b"]);
    expect(kbVersionCount(join(dir, "kb.sqlite"), ["a"])).toBe(1);
    expect(kbVersionCount(join(dir, "kb.sqlite"), ["c"])).toBe(0);
    expect(kbVersionCount(join(dir, "kb.sqlite"), null)).toBe(2);
    expect(kbVersionCount(join(dir, "missing.sqlite"), ["a"])).toBe(0);
  });
});
