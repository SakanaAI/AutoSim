// The shim guard, its help text and its audit line, run through `sh` as the shim runs them.

import { spawnSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, expect, it } from "vitest";

import { permittedVerbs, SHIM_REFUSAL, shimAuditLine, shimGuard, shQuote } from "./shimGuard.js";

/** Run the guard with `args`; `REACHED` on stdout means the guard let the call through. */
const run = (guard: string, args: string[]) =>
  spawnSync("sh", ["-c", `${guard}echo REACHED`, "autosim", ...args], { encoding: "utf8" });

describe.skipIf(process.platform === "win32")("shimGuard", () => {
  it("read_write admits `simulation note`; read_only refuses it with the refusal text", () => {
    expect(run(shimGuard("read_write"), ["simulation", "note", "x"]).stdout).toContain("REACHED");
    const ro = run(shimGuard("read_only"), ["simulation", "note", "x"]);
    expect(ro.status).toBe(1);
    expect(ro.stderr).toContain(SHIM_REFUSAL);
    expect(ro.stdout).not.toContain("REACHED");
  });

  it("`--help` prints the permitted verbs of the mode and exits 0 without reaching the CLI", () => {
    for (const mode of ["read_only", "read_write"] as const) {
      for (const args of [[], ["--help"], ["-h"], ["help"]]) {
        const r = run(shimGuard(mode), args);
        expect(r.status, `${mode} ${args.join(" ")}`).toBe(0);
        expect(r.stdout).not.toContain("REACHED");
        for (const verb of permittedVerbs(mode)) expect(r.stdout).toContain(`autosim ${verb}\n`);
        expect(r.stdout.includes("simulation note")).toBe(mode === "read_write");
        expect(r.stdout).not.toContain("remove");
      }
    }
  });

  it("`<group> --help` lists that group's permitted verbs; `<verb> --help` reaches the CLI", () => {
    const group = run(shimGuard("read_only"), ["calibration", "--help"]);
    expect(group.status).toBe(0);
    expect(group.stdout).toContain("autosim calibration ls");
    expect(group.stdout).toContain("autosim calibration show");
    expect(group.stdout).not.toContain("autosim dataset ls");
    expect(group.stdout).not.toContain("REACHED");
    expect(run(shimGuard("read_only"), ["calibration", "show", "--help"]).stdout).toContain("REACHED");
    // A group with no permitted verb prints the header only.
    const viz = run(shimGuard("read_only"), ["viz", "--help"]);
    expect(viz.status).toBe(0);
    expect(viz.stdout.trim().split("\n")).toHaveLength(1);
  });

  it("observationTools false refuses the observe and observation verbs and leaves them out of the help", () => {
    const guard = shimGuard("read_write", { observationTools: false });
    for (const args of [["observe", "profile"], ["observation", "ls"], ["observation", "show", "x"]]) {
      const r = run(guard, args);
      expect(r.status, args.join(" ")).toBe(1);
      expect(r.stderr).toContain(SHIM_REFUSAL);
    }
    expect(run(guard, ["simulation", "show", "x"]).stdout).toContain("REACHED");
    const help = run(guard, ["--help"]).stdout;
    expect(help).not.toContain("observe");
    expect(help).toContain("autosim simulation note");
  });

  it("the audit line appends five tab-separated columns, the call kind last", () => {
    const dir = mkdtempSync(join(tmpdir(), "autosim-shimaudit-"));
    try {
      const log = join(dir, "it's a log.tsv");
      const r = spawnSync("sh", ["-c", shimAuditLine(log, "selection"), "autosim", "simulation", "show", "d-s001"], {
        encoding: "utf8", env: { ...process.env, AUTOSIM_INTERNAL_AGENT_NAME: "codex", AUTOSIM_INTERNAL_ITER: "4" },
      });
      expect(r.status).toBe(0);
      const cols = readFileSync(log, "utf8").trimEnd().split("\t");
      expect(cols).toHaveLength(5);
      expect(cols.slice(1)).toEqual(["codex", "4", "simulation show d-s001", "selection"]);
      expect(() => shimAuditLine(log, "sel'ection")).toThrow(/invalid call kind/);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("shQuote survives quotes, spaces and dollar signs", () => {
    const text = "a 'b' $HOME `x`";
    expect(spawnSync("sh", ["-c", `printf '%s' ${shQuote(text)}`], { encoding: "utf8" }).stdout).toBe(text);
  });
});
