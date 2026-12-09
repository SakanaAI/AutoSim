import { describe, expect, it } from "vitest";
import { classifyEvalFailure, isInfrastructureFailure } from "./infraFailure.js";

// The exact message shape of a cache-floor refusal, head-clipped the way the eval path clips a
// diagnostic, which is how it actually arrives at every consumer.
const CACHE_FLOOR = "eval failed: autosim-eval exited 1: [cache] not caching: 2.1 GiB free on "
  + "/tmp/autosim-split-cache-scatter_ds-3140159 would fall below the "
  + "16.0 GiB scratch free-space floor\n[cache] split decode miss for "
  + "scatter_ds\nTraceback (most recent call last): … "
  + 'py/autosim_eval/__main__.py", li';

describe("framework-side failures are recognised", () => {
  it("classifies the cache-floor refusal that stops every execution", () => {
    const verdict = classifyEvalFailure(CACHE_FLOOR);
    expect(verdict.class).toBe("infrastructure");
    expect(verdict.reason).toContain("disk");
  });

  it("recognises the cache-floor signature even when the traceback tail is what survives clipping", () => {
    // The classifier must not depend on WHERE in the captured text the signature lands, because the
    // clip that produces this string is not something this code controls.
    expect(isInfrastructureFailure(
      "autosim-eval exited 1: …truncated… would fall below the 16.0 GiB scratch free-space floor",
    )).toBe(true);
  });

  it("classifies filesystem exhaustion in both the errno-name and errno-number forms", () => {
    expect(isInfrastructureFailure("autosim-eval exited 1: OSError: [Errno 28] No space left on device")).toBe(true);
    expect(isInfrastructureFailure("autosim-eval exited 1: OSError: [Errno 122] Disk quota exceeded")).toBe(true);
  });

  it("classifies a child that never started", () => {
    expect(isInfrastructureFailure("autosim-eval spawn failed (/usr/bin/python3): ENOENT")).toBe(true);
  });

  it("matches case-insensitively", () => {
    expect(isInfrastructureFailure("SCRATCH FREE-SPACE FLOOR")).toBe(true);
    expect(isInfrastructureFailure("NO SPACE LEFT ON DEVICE")).toBe(true);
  });
});

describe("candidate-caused failures are NEVER classified as infrastructure", () => {
  // This is the half of the boundary that matters most: a false `infrastructure` verdict aborts a
  // healthy run and blames the machine for the agent's bug.

  it("does not classify an ordinary exception from candidate code", () => {
    expect(isInfrastructureFailure(
      "eval failed: autosim-eval exited 1: Traceback (most recent call last):\n"
      + '  File "/tmp/x/simulation.py", line 42, in rollout\n'
      + "ValueError: operands could not be broadcast together with shapes (32,64) (64,32)",
    )).toBe(false);
  });

  it("does not classify an eval TIMEOUT, though a node under load could cause one", () => {
    // Deliberate exclusion. A candidate that writes an accidental O(n^4) loop times out through no
    // fault of the machine, and the message cannot tell the two apart. An undecidable signal must
    // not drive an abort.
    expect(isInfrastructureFailure("autosim-eval timed out after 3600000ms")).toBe(false);
  });

  it("does not classify an out-of-memory failure, though a node under pressure could cause one", () => {
    // Same reasoning as the timeout: a candidate allocating a huge intermediate is the common cause.
    expect(isInfrastructureFailure("autosim-eval exited 1: MemoryError")).toBe(false);
    expect(isInfrastructureFailure("autosim-eval exited 137: Killed")).toBe(false);
  });

  it("does not classify a rollout-contract or shape rejection", () => {
    expect(isInfrastructureFailure("rejected (mc1_finite); rollout produced non-finite values")).toBe(false);
    expect(isInfrastructureFailure("eval failed: autosim-eval exited 1: shape mismatch")).toBe(false);
  });

  it("does not classify an empty or absent message", () => {
    expect(isInfrastructureFailure("")).toBe(false);
    expect(isInfrastructureFailure(null)).toBe(false);
    expect(isInfrastructureFailure(undefined)).toBe(false);
  });

  it("returns no reason on a candidate verdict", () => {
    expect(classifyEvalFailure("ValueError: bad").reason).toBeNull();
  });
});
