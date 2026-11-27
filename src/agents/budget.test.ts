// AutoSim's time-out of an agent call exceeds the adapter's own budget by a stated margin, so the
// adapter always stops its last attempt and reports before AutoSim stops the call.

import { chmodSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it } from "vitest";

import { ADAPTER_IDLE_LIMIT_S, ADAPTER_TOTAL_BUDGET_S, CALL_TIMEOUT_MARGIN_S, callTimeoutMs } from "./budget.js";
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
