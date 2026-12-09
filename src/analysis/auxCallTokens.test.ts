import { describe, expect, it } from "vitest";

import { auxCallTokens } from "./auxCall.js";

// An auxiliary call's tokens come from the session rollouts of its provider attempts, so a turn the
// wrapper stopped (settle rule, stall, cap) before codex printed its usage is still counted.
type Rounds = Parameters<typeof auxCallTokens>[0];
const attempt = (tokens: { inputTokens: number; cachedInputTokens: number; outputTokens: number;
  reasoningOutputTokens: number; totalTokens: number } | null) =>
  ({ retry: 1, provider: "codex", accountNamespace: "unknown", manifestStatus: "verified", tokens }) as never;

describe("auxCallTokens", () => {
  it("sums the rollout totals of every attempt of every round, with the cached and reasoning parts", () => {
    const rounds = [
      { attempts: [attempt({ inputTokens: 1000, cachedInputTokens: 800, outputTokens: 50, reasoningOutputTokens: 30, totalTokens: 1050 })] },
      { attempts: [attempt(null), attempt({ inputTokens: 500, cachedInputTokens: 100, outputTokens: 20, reasoningOutputTokens: 5, totalTokens: 520 })] },
    ] as unknown as Rounds;
    expect(auxCallTokens(rounds, "input tokens: 9\noutput tokens: 9", "")).toEqual({
      inputTokens: 1500, outputTokens: 70, totalTokens: 1570, cachedInputTokens: 900, reasoningOutputTokens: 35,
    });
  });

  it("falls back to the wrapper's usage line when no attempt left a rollout", () => {
    const rounds = [{ attempts: [attempt(null)] }] as unknown as Rounds;
    expect(auxCallTokens(rounds, "input tokens: 120\noutput tokens: 30", "")).toEqual({
      inputTokens: 120, outputTokens: 30, totalTokens: 150,
    });
    expect(auxCallTokens([] as unknown as Rounds, "", "no usage here")).toBeNull();
  });
});
