// The agent environment keeps the user's cache and configuration directories, so the agent's
// `autosim` tools write Python bytecode and read the setup record where the run does.
import { afterEach, describe, expect, it } from "vitest";

import { buildAgentEnv } from "./agent.js";

const NAMES = ["XDG_CACHE_HOME", "XDG_CONFIG_HOME", "PYTHONPYCACHEPREFIX"] as const;
const saved = Object.fromEntries(NAMES.map((n) => [n, process.env[n]]));
afterEach(() => {
  for (const n of NAMES) {
    if (saved[n] === undefined) delete process.env[n]; else process.env[n] = saved[n];
  }
});

describe("agent environment", () => {
  it("passes XDG_CACHE_HOME, XDG_CONFIG_HOME and PYTHONPYCACHEPREFIX", () => {
    process.env.XDG_CACHE_HOME = "/c";
    process.env.XDG_CONFIG_HOME = "/k";
    process.env.PYTHONPYCACHEPREFIX = "/c/autosim/pycache";
    const env = buildAgentEnv();
    expect([env.XDG_CACHE_HOME, env.XDG_CONFIG_HOME, env.PYTHONPYCACHEPREFIX]).toEqual(["/c", "/k", "/c/autosim/pycache"]);
  });
});
