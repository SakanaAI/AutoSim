// The structured run error (`runError.ts`) and its terminal report.

import { describe, expect, it } from "vitest";

import {
  afterIterationError, applicationCodeRunError, continuationCommand, failedCallsRunError, formatRunError,
  isInfrastructureKind, runError, runErrorMarkdown, whereText, withContinuation,
} from "./runError.js";

describe("run errors", () => {
  it("reports what failed and where, the verbatim message, the fix and the exit code", () => {
    const e = runError({
      kind: "agentAuthentication",
      message: "Failed to authenticate. API Error: 401 OAuth access token has expired. Re-authenticate to continue",
      fix: "log in again with `claude auth login`, then continue the run",
      where: { step: "generation", datasetId: "survival_extrap", iteration: 1, agent: "claude:claude-opus-5-5@medium" },
      resumable: true,
      exitCode: 26,
    });
    expect(Date.parse(e.at)).not.toBeNaN();
    expect(formatRunError(e)).toBe(
      "[error] the agent could not authenticate with its provider (generation call, dataset survival_extrap, iteration 1)\n" +
      "[error] message: Failed to authenticate. API Error: 401 OAuth access token has expired. Re-authenticate to continue\n" +
      "[error] fix: log in again with `claude auth login`, then continue the run\n" +
      "[error] the run stopped with exit code 26; the unfinished iteration is not recorded, and the command of the fix runs it again\n",
    );
  });

  it("says the iteration is recorded for a stop after it, in the content step", () => {
    const content = afterIterationError(runError({
      kind: "agentAuthentication", message: "401", fix: "log in again, then continue the run",
      where: { step: "write-up", datasetId: "d1", iteration: 3, agent: "claude" }, resumable: true, exitCode: 26,
    }));
    expect(content.where).toEqual({ step: "content", datasetId: "d1", iteration: 3, agent: "claude" });
    const text = formatRunError(content);
    expect(text).toContain("[error] the agent could not authenticate with its provider (content call, dataset d1, iteration 3)\n");
    expect(text).toContain("[error] the run stopped with exit code 26 after iteration 3 was recorded; the analysis content of that iteration was not written\n");
    expect(text).not.toContain("not recorded");
    expect(runErrorMarkdown(content)).toContain(
      "The run stopped with exit code 26 after iteration 3 was recorded; the analysis content of that iteration was not written.");
  });

  it("keeps a multi-line message readable and names a start-up error without an iteration", () => {
    const text = formatRunError(runError({
      kind: "evaluator", message: "line one\nline two", fix: "free disk space", where: { step: "startup", datasetId: "d1" },
      resumable: false, exitCode: 23,
    }));
    expect(text).toContain("[error] the evaluator could not evaluate (startup, dataset d1)\n");
    expect(text).toContain("[error] message: line one\n[error]   line two\n");
    expect(text).toContain("[error] the run stopped with exit code 23\n");
    expect(whereText({ step: "evaluation" })).toBe("evaluation");
  });

  it("tells infrastructure errors from search stops", () => {
    expect(["agentAuthentication", "agentCli", "usageLimit", "evaluator"].every((k) => isInfrastructureKind(k as never))).toBe(true);
    expect(isInfrastructureKind("failedCalls")).toBe(false);
    expect(isInfrastructureKind("stalledSearch")).toBe(false);
    expect(isInfrastructureKind("applicationCode")).toBe(false);
  });

  it("says the iteration runs again only for a stop that undid it", () => {
    const calls = runError({
      kind: "failedCalls", message: "generation: timed out", fix: "continue the run", where: { step: "generation", datasetId: "d1", iteration: 2 },
      resumable: true, exitCode: 25,
    });
    expect(formatRunError(calls)).toContain("[error] the run stopped with exit code 25\n");
    expect(runErrorMarkdown(calls)).toEqual([
      "## Why the run stopped", "",
      "Agent calls failed in consecutive iterations (generation call, dataset d1, iteration 2).", "",
      "> generation: timed out", "",
      "Fix: continue the run", "",
      "The run stopped with exit code 25.", "",
    ]);
  });

  it("reports each problem of the application check with its file, function, cause and fix", () => {
    const e = applicationCodeRunError([
      { datasetId: "disk_ds", file: "/apps/disks/metrics/disk.py", function: "objective", error: "KeyError: 'valRmse'", fix: "read valDiskRmse" },
      { datasetId: "disk_ds", file: "/apps/disks/views/disk_ds.py", function: null, error: "SyntaxError", fix: "correct the syntax" },
    ], true);
    expect(e).toMatchObject({ kind: "applicationCode", where: { step: "startup", datasetId: "disk_ds" }, resumable: false, exitCode: 1 });
    expect(formatRunError(e)).toBe(
      "[error] the application code failed its check before the run (startup, dataset disk_ds)\n" +
      "[error] message: disk_ds: /apps/disks/metrics/disk.py, function objective: KeyError: 'valRmse'\n" +
      "[error]     fix: read valDiskRmse\n" +
      "[error]   disk_ds: /apps/disks/views/disk_ds.py: SyntaxError\n" +
      "[error]     fix: correct the syntax\n" +
      "[error] fix: correct the files and start the run again with the same command (no iteration ran and the earlier run's KB was not copied)\n" +
      "[error] the run stopped with exit code 1\n",
    );
  });

  it("ends the fix of a resumable stop with the continuation command, once", () => {
    const base = { message: "m", where: { step: "generation" }, exitCode: 26 } as const;
    const login = runError({ ...base, kind: "agentAuthentication", fix: "log in again with `codex login`, then continue the run", resumable: true });
    expect(withContinuation(login, continuationCommand("/r/kb.sqlite", false)).fix).toBe(
      "log in again with `codex login`, then continue with the same options plus --previous-kb /r/kb.sqlite and a new --kb");
    expect(withContinuation(login, continuationCommand("/r/kb.sqlite", true)).fix).toBe(
      "log in again with `codex login`, then continue with: autosim iter --kb /r/kb.sqlite");
    const other = runError({ ...base, kind: "failedCalls", fix: "read the causes", resumable: true });
    expect(withContinuation(other, "continue with: autosim iter --kb k").fix).toBe("read the causes, then continue with: autosim iter --kb k");
    const final = runError({ ...base, kind: "stalledSearch", fix: "change the problem", resumable: false });
    expect(withContinuation(final, "continue with: autosim iter --kb k")).toBe(final);
    expect(withContinuation(login, undefined)).toBe(login);
  });

  it("advises raising AUTOSIM_AGENT_BUDGET_SECONDS or lowering reasoning effort on failed calls", () => {
    const err = failedCallsRunError(
      [{ kind: "generation", cause: "timed out" }],
      { datasetId: "d1", iteration: 2 },
      25,
    );
    expect(err.kind).toBe("failedCalls");
    expect(err.fix).toContain("AUTOSIM_AGENT_BUDGET_SECONDS");
    expect(err.fix).toContain("@high or @medium");
    expect(withContinuation(err, "continue with: autosim iter --kb k").fix).toMatch(
      /AUTOSIM_AGENT_BUDGET_SECONDS.*@high or @medium.*continue with: autosim iter --kb k$/,
    );
  });
});
