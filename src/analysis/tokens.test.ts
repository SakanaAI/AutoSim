import { describe, it, expect } from "vitest";
import { parseAgentUsage } from "./tokens.js";

describe("parseAgentUsage", () => {
  it("parses Anthropic-style JSON usage", () => {
    const u = parseAgentUsage('result {"usage":{"input_tokens":1200,"output_tokens":340}} done');
    expect(u).toEqual({ inputTokens: 1200, outputTokens: 340, totalTokens: 1540 });
  });

  it("parses labeled counts with commas (last summary wins)", () => {
    const u = parseAgentUsage("Input tokens: 12,345\nOutput tokens: 6,789\n");
    expect(u?.inputTokens).toBe(12345);
    expect(u?.outputTokens).toBe(6789);
    expect(u?.totalTokens).toBe(19134); // derived when total not explicit
  });

  it("falls back to a bare total", () => {
    expect(parseAgentUsage("used 5000 tokens to finish")?.totalTokens).toBe(5000);
  });

  it("returns null when no usage is present", () => {
    expect(parseAgentUsage("just some code, no usage line")).toBeNull();
  });
});
