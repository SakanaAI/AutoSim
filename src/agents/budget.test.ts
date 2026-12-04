// AutoSim's time-out of an agent call exceeds the adapter's own budget by a stated margin, so the
// adapter always stops its last attempt and reports before AutoSim stops the call.

import { chmodSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it } from "vitest";

import {
  ADAPTER_ATTEMPT_CAP_S, ADAPTER_IDLE_LIMIT_S, ADAPTER_TOTAL_BUDGET_S, CALL_TIMEOUT_MARGIN_S, adapterLimits, budgetAdvice,
  callTimeoutMs, wrapperStopReason,
} from "./budget.js";
import { runAuxCall } from "../analysis/auxCall.js";
import { packageRoot } from "../util/pythonPlane.js";

const roots: string[] = [];
afterEach(() => { for (const r of roots.splice(0)) rmSync(r, { recursive: true, force: true }); });

describe("the time-out of an agent call", () => {
  it("is the adapter's default budget plus the margin", () => {
    expect(CALL_TIMEOUT_MARGIN_S).toBeGreaterThan(0);
    expect(callTimeoutMs({})).toBe((ADAPTER_TOTAL_BUDGET_S + CALL_TIMEOUT_MARGIN_S) * 1000);
  });

  it("names the default the adapter uses", () => {
    const adapter = readFileSync(join(packageRoot(), "adapters", "headless.sh"), "utf8");
    expect(adapter).toContain(`TOTAL="\${AUTOSIM_AGENT_BUDGET_SECONDS:-${ADAPTER_TOTAL_BUDGET_S}}"`);
    expect(adapter).toMatch(new RegExp(`^IDLEMAX=${ADAPTER_IDLE_LIMIT_S}$`, "m"));
    expect(adapter).toMatch(new RegExp(`^HARDMAX=${ADAPTER_ATTEMPT_CAP_S}$`, "m"));
    expect(adapter).toMatch(new RegExp(`^DEFAULT_TOTAL=${ADAPTER_TOTAL_BUDGET_S}$`, "m"));
  });

  it("follows a budget set for the call", () => {
    expect(callTimeoutMs({ AUTOSIM_AGENT_BUDGET_SECONDS: "1800" })).toBe((1800 + CALL_TIMEOUT_MARGIN_S) * 1000);
    expect(callTimeoutMs({ AUTOSIM_AGENT_BUDGET_SECONDS: "junk" })).toBe((ADAPTER_TOTAL_BUDGET_S + CALL_TIMEOUT_MARGIN_S) * 1000);
  });

  it.skipIf(process.platform === "win32")("is what a call records when nothing is set", async () => {
    const bin = mkdtempSync(join(tmpdir(), "autosim-budget-"));
    roots.push(bin);
    writeFileSync(join(bin, "reply-agent"), "#!/bin/sh\ncat >/dev/null\nprintf 'ok\\n' > \"$AUTOSIM_INTERNAL_AGENT_REPLY_FILE\"\n");
    chmodSync(join(bin, "reply-agent"), 0o755);
    const saved = process.env.AUTOSIM_AGENT_BUDGET_SECONDS;
    delete process.env.AUTOSIM_AGENT_BUDGET_SECONDS;
    try {
      const out = await runAuxCall({ agent: join(bin, "reply-agent"), prompt: "# task\n", label: "summary", sandbox: false,
        env: { PATH: process.env.PATH ?? "" } });
      expect(out.text.trim()).toBe("ok");
      expect(out.provenance?.timeoutMs).toBe((ADAPTER_TOTAL_BUDGET_S + CALL_TIMEOUT_MARGIN_S) * 1000);
    } finally {
      if (saved !== undefined) process.env.AUTOSIM_AGENT_BUDGET_SECONDS = saved;
    }
  });
});

describe("the adapter's limits of one attempt", () => {
  it("keep the defaults at or below the default budget, and follow a larger budget", () => {
    expect(adapterLimits({})).toEqual({ budgetSeconds: 660, attemptCapSeconds: 540, idleSeconds: 240 });
    expect(adapterLimits({ AUTOSIM_AGENT_BUDGET_SECONDS: "1200" })).toEqual({ budgetSeconds: 1200, attemptCapSeconds: 1080, idleSeconds: 436 });
    expect(adapterLimits({ AUTOSIM_AGENT_BUDGET_SECONDS: "1320" })).toEqual({ budgetSeconds: 1320, attemptCapSeconds: 1200, idleSeconds: 480 });
    expect(adapterLimits({ AUTOSIM_AGENT_BUDGET_SECONDS: "300" })).toEqual({ budgetSeconds: 300, attemptCapSeconds: 300, idleSeconds: 240 });
    expect(adapterLimits({ AUTOSIM_AGENT_BUDGET_SECONDS: "200" })).toEqual({ budgetSeconds: 200, attemptCapSeconds: 200, idleSeconds: 199 });
    expect(adapterLimits({ AUTOSIM_AGENT_BUDGET_SECONDS: "5" })).toEqual({ budgetSeconds: 15, attemptCapSeconds: 15, idleSeconds: 14 });
    expect(adapterLimits({ AUTOSIM_AGENT_BUDGET_SECONDS: "junk" })).toEqual(adapterLimits({}));
  });

  it("name the variable and the value used when an attempt is stopped", () => {
    expect(budgetAdvice({})).toBe("raise AUTOSIM_AGENT_BUDGET_SECONDS (default 660 s) to give each agent call more time");
    expect(budgetAdvice({ AUTOSIM_AGENT_BUDGET_SECONDS: "1200" }))
      .toBe("raise AUTOSIM_AGENT_BUDGET_SECONDS (set to 1200 s) to give each agent call more time");
    const stalled = [{ attempts: [{ wrapper: { stalled: true, timedOut: false, durationSeconds: 450, timeoutSeconds: 1080 } }] }];
    expect(wrapperStopReason(stalled, { AUTOSIM_AGENT_BUDGET_SECONDS: "1200" }, "a program")).toBe(
      "the agent wrapper stopped the attempt after 450 s: no output for the stall limit (436 s), before a program was " +
      "written; raise AUTOSIM_AGENT_BUDGET_SECONDS (set to 1200 s) to give each agent call more time");
    const capped = [{ attempts: [{ wrapper: { stalled: false, timedOut: true, durationSeconds: 540, timeoutSeconds: 540 } }] }];
    expect(wrapperStopReason(capped, {})).toBe("the agent wrapper stopped the attempt at its cap of 540 s, before a complete " +
      "reply was written; raise AUTOSIM_AGENT_BUDGET_SECONDS (default 660 s) to give each agent call more time");
    expect(wrapperStopReason([{ attempts: [{ wrapper: { stalled: false, timedOut: false, durationSeconds: 3, timeoutSeconds: 540 } }] }], {})).toBeNull();
  });
});
