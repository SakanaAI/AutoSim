import { describe, expect, it } from "vitest";
import { describeSolved, isSolved, perChannelValRmse } from "./solved.js";

const THRESHOLD = 1e-4;

describe("the solved criterion is PER CHANNEL", () => {
  it("does NOT stop when the channel average clears the bar but one channel does not", () => {
    // THE FALSIFIABLE CASE this criterion exists for. Pooled = 3.4e-05, comfortably under 1e-4, and
    // the old field-averaged rule would have fired a TERMINAL stop here — abandoning the dataset and
    // reporting `Done` on a candidate whose pressure channel is a full order ABOVE the bar.
    const verdict = isSolved({
      valRmse: 3.4e-5,
      "valRmsePerChannel::pressure": 1.0e-3,
      "valRmsePerChannel::velocity_x": 2.0e-6,
      "valRmsePerChannel::velocity_y": 1.0e-6,
    }, THRESHOLD);
    expect(verdict.solved).toBe(false);
    expect(verdict.criterion).toBe("per-channel");
    expect(verdict.breaching).toEqual(["pressure"]);
    // The pooled number is still reported, so the disagreement between the two rules is legible
    // rather than silently resolved.
    expect(verdict.pooledValRmse).toBe(3.4e-5);
  });

  it("stops when EVERY channel clears the bar", () => {
    // A genuine solve, at its real per-channel values. The stricter criterion must not cost
    // a genuine solve anything — this is the positive control for the test above.
    const verdict = isSolved({
      valRmse: 2.4035695e-7,
      "valRmsePerChannel::pressure": 4.035e-7,
      "valRmsePerChannel::velocity_x": 7.038e-8,
      "valRmsePerChannel::velocity_y": 7.234e-8,
    }, THRESHOLD);
    expect(verdict.solved).toBe(true);
    expect(verdict.criterion).toBe("per-channel");
    expect(verdict.breaching).toEqual([]);
  });

  it("does not stop a second genuine solve short either, and DOES hold the best plateau open", () => {
    // Its real per-channel values: worst channel 2.06e-05, still 4.9x under the 1e-4 bar.
    expect(isSolved({
      valRmse: 1.2267532e-5,
      "valRmsePerChannel::pressure": 2.060e-5,
      "valRmsePerChannel::velocity_x": 3.584e-6,
      "valRmsePerChannel::velocity_y": 3.701e-6,
    }, THRESHOLD).solved).toBe(true);
    // The healthiest non-solving run on the same dataset must stay open: correct-ish physics,
    // wrong scheme, 0.0294 pooled. Nothing about it should read as solved at any sane bar.
    expect(isSolved({
      valRmse: 0.0293709,
      "valRmsePerChannel::pressure": 0.04873,
      "valRmsePerChannel::velocity_x": 0.01075,
      "valRmsePerChannel::velocity_y": 0.008539,
    }, THRESHOLD).solved).toBe(false);
  });

  it("orders the breaching channels worst first", () => {
    const verdict = isSolved({
      valRmse: 1e-5,
      "valRmsePerChannel::a": 1e-6,
      "valRmsePerChannel::b": 5e-3,
      "valRmsePerChannel::c": 2e-2,
    }, THRESHOLD);
    expect(verdict.breaching).toEqual(["c", "b"]);
  });

  it("treats a channel exactly AT the bar as clearing it", () => {
    const verdict = isSolved({
      valRmse: THRESHOLD, "valRmsePerChannel::only": THRESHOLD,
    }, THRESHOLD);
    expect(verdict.solved).toBe(true);
  });
});

describe("the criterion that was applied is recorded, never inferred", () => {
  it("falls back to the pooled value when there are NO per-channel readouts, and SAYS SO", () => {
    // A single-channel dataset, an older KB row, or a scorer that emitted no breakdown. The fallback
    // itself is fine; what must not happen is a run applying the loose rule while a reader assumes
    // the strict one. If this assertion were `per-channel`, the per-channel guarantee would be
    // unfalsifiable from the artifacts.
    const verdict = isSolved({ valRmse: 5e-5 }, THRESHOLD);
    expect(verdict.solved).toBe(true);
    expect(verdict.criterion).toBe("pooled-fallback");
    expect(verdict.perChannel).toEqual({});
  });

  it("reports the effective threshold on every verdict, solved or not", () => {
    expect(isSolved({ valRmse: 1 }, 7e-9).threshold).toBe(7e-9);
    expect(isSolved({ valRmse: 1e-12 }, 7e-9).threshold).toBe(7e-9);
  });

  it("renders a log line carrying the threshold, the criterion and every channel", () => {
    const line = describeSolved("scatter_ds", isSolved({
      valRmse: 2.4e-7,
      "valRmsePerChannel::pressure": 4.0e-7,
      "valRmsePerChannel::velocity_x": 7.0e-8,
    }, THRESHOLD));
    expect(line).toContain("threshold=0.0001");
    expect(line).toContain("criterion=per-channel");
    expect(line).toContain("pressure=4e-7");
    expect(line).toContain("velocity_x=7e-8");
  });
});

describe("nothing-scored never reads as solved", () => {
  it("is not solved when the pooled valRmse is absent", () => {
    expect(isSolved({}, THRESHOLD).solved).toBe(false);
    expect(isSolved(undefined, THRESHOLD).solved).toBe(false);
  });

  it("is not solved when the pooled valRmse is non-finite, even with low per-channel values", () => {
    // An incoherent record — channels reading low while the pooled key is NaN — is read
    // conservatively as unsolved rather than optimistically as solved.
    const verdict = isSolved({
      valRmse: Number.NaN, "valRmsePerChannel::pressure": 1e-9,
    }, THRESHOLD);
    expect(verdict.solved).toBe(false);
  });

  it("ignores non-finite per-channel entries rather than treating them as passing", () => {
    expect(perChannelValRmse({
      "valRmsePerChannel::good": 1e-6,
      "valRmsePerChannel::bad": Number.NaN,
      "valRmsePerChannel::worse": Number.POSITIVE_INFINITY,
      valRmse: 1e-6,
    })).toEqual({ good: 1e-6 });
  });

  it("reads only the valRmse family, not other per-channel metric families", () => {
    expect(perChannelValRmse({
      "valRmsePerChannel::pressure": 1e-6,
      "testRmsePerChannel::pressure": 9e9,
      "valEnergyFractionPerChannel::pressure": 1.0,
    })).toEqual({ pressure: 1e-6 });
  });
});

describe("a cut rollout is never solved", () => {
  it("does not stop on a record whose validation rollout went non-finite on a case", () => {
    // Every channel under the bar over the finite leading steps, one of 8 cases cut short.
    const metrics = {
      valRmse: 2.0e-6, valNScoredIc: 7, valNTotalIc: 8,
      "valRmsePerChannel::pressure": 3.0e-6,
      "valRmsePerChannel::velocity_x": 1.0e-6,
    };
    const verdict = isSolved(metrics, THRESHOLD);
    expect(verdict.solved).toBe(false);
    expect(verdict.pooledValRmse).toBe(2.0e-6); // reported as measured
    expect(isSolved({ valRmse: 2.0e-6, valNScoredIc: 7, valNTotalIc: 8 }, THRESHOLD).solved).toBe(false);
    // The same numbers with every case finite are solved.
    expect(isSolved({ ...metrics, valNScoredIc: 8 }, THRESHOLD).solved).toBe(true);
  });
});
