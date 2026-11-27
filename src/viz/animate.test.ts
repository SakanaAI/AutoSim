import { describe, it, expect } from "vitest";

import { agentFromTags } from "../cli/commands/viz.js";

describe("viz animate — agent recovery for the title", () => {
  it("recovers the agent command from an agent run's tags [\"agent\", <cmd>]", () => {
    expect(agentFromTags(["agent", "claude"])).toBe("claude");
    expect(agentFromTags(["agent", "agent-a", "extra"])).toBe("agent-a");
  });

  it("returns undefined for reference/stub/seeded sims (no agent tag)", () => {
    expect(agentFromTags(["reference"])).toBeUndefined();
    expect(agentFromTags(["numerical", "spectral"])).toBeUndefined();
    expect(agentFromTags([])).toBeUndefined();
  });
});
