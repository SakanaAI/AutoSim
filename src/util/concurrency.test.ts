import { describe, it, expect, afterEach } from "vitest";
import { mapLimit, evalConcurrency } from "./concurrency.js";

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

describe("mapLimit", () => {
  it("preserves RESULT ORDER regardless of completion order", async () => {
    // Item 0 finishes LAST (longest sleep); the result array must still be [0,1,2,3,4] by index.
    const out = await mapLimit([40, 5, 30, 1, 20], 5, async (ms, i) => {
      await sleep(ms);
      return i;
    });
    expect(out).toEqual([0, 1, 2, 3, 4]);
  });

  it("never exceeds the concurrency limit", async () => {
    let inFlight = 0;
    let peak = 0;
    await mapLimit(Array.from({ length: 12 }, (_, i) => i), 3, async () => {
      inFlight++;
      peak = Math.max(peak, inFlight);
      await sleep(5);
      inFlight--;
    });
    expect(peak).toBeLessThanOrEqual(3);
    expect(peak).toBeGreaterThan(1); // it DID run concurrently (a serial mutant would peak at 1)
  });

  it("runs every item even when limit >= n, and clamps a silly limit", async () => {
    const ran: number[] = [];
    const out = await mapLimit([10, 11, 12], 99, async (x) => {
      ran.push(x);
      return x * 2;
    });
    expect(out).toEqual([20, 22, 24]);
    expect(ran.sort()).toEqual([10, 11, 12]);
    // limit <= 0 clamps to 1 (fully serial), still runs everything
    expect(await mapLimit([1, 2, 3], 0, async (x) => x)).toEqual([1, 2, 3]);
  });

  it("returns [] for an empty input without calling fn", async () => {
    let called = false;
    const out = await mapLimit([], 4, async () => {
      called = true;
      return 1;
    });
    expect(out).toEqual([]);
    expect(called).toBe(false);
  });
});

describe("evalConcurrency", () => {
  const saved = process.env.AUTOSIM_EVAL_CONCURRENCY;
  afterEach(() => {
    if (saved === undefined) delete process.env.AUTOSIM_EVAL_CONCURRENCY;
    else process.env.AUTOSIM_EVAL_CONCURRENCY = saved;
  });
  it("defaults to 4 and honours a valid override", () => {
    delete process.env.AUTOSIM_EVAL_CONCURRENCY;
    expect(evalConcurrency()).toBe(4);
    process.env.AUTOSIM_EVAL_CONCURRENCY = "8";
    expect(evalConcurrency()).toBe(8);
    process.env.AUTOSIM_EVAL_CONCURRENCY = "1"; // fully serial
    expect(evalConcurrency()).toBe(1);
  });
  it("falls back to 4 on junk or < 1", () => {
    process.env.AUTOSIM_EVAL_CONCURRENCY = "0";
    expect(evalConcurrency()).toBe(4);
    process.env.AUTOSIM_EVAL_CONCURRENCY = "nonsense";
    expect(evalConcurrency()).toBe(4);
  });
});
