/**
 * The selection and terminal horizons.
 *
 * The first describe block below pins the horizons a run at a fixed pin derives. The expected
 * values are not derived from the implementation — they are recorded outputs of an independent
 * implementation of the same rule, written here as literals. That is what makes this a check rather
 * than a description: the implementation cannot satisfy it by agreeing with itself.
 */
import { describe, expect, it } from "vitest";
import { selectionHorizonFor, terminalHorizonFor } from "./windowSchedule.js";

describe("selectionHorizonFor — fixed-pin horizons", () => {
  // Recorded outputs of an independent implementation (a fixed schedule with a curriculum cap of
  // 256 that a pin must not hit). Every row is a recorded output.
  const OLD_BEHAVIOUR: [number | undefined, number | null, number | undefined][] = [
    [undefined, null, undefined],   // no pin, no bound        → omit rolloutHorizon
    [undefined, 95, undefined],     // no pin, bounded dataset  → still omit
    [32, null, 32],                 // pin, no bound            → honour the pin
    [32, 95, 32],                   // pin under the bound      → honour the pin
    [512, 95, 95],                  // pin over the bound       → clamp to feasibility
    [512, null, 512],               // pin over a curriculum cap → NOT clamped
    [14, 95, 14],                   // another pinned value
    [256, 194, 194],                // shear_ds's ceiling
  ];

  it.each(OLD_BEHAVIOUR)("horizon=%s, maxHorizon=%s ⇒ %s", (horizon, max, expected) => {
    expect(selectionHorizonFor(horizon, max)).toBe(expected);
  });

  it("is CONSTANT across a dataset's iterations — there is no advance left", () => {
    // The curriculum's whole content was that this sequence changed. It no longer does, which is
    // also why incumbent re-scoring is gone: it fired only on an advance.
    const seq = [0, 1, 2, 3, 4, 5, 6, 7].map(() => selectionHorizonFor(32, 95));
    expect(new Set(seq).size).toBe(1);
    expect(seq[0]).toBe(32);
  });

  it("distinguishes 'no pin' from a pinned number, which is the whole reason it returns undefined", () => {
    // `undefined` means the caller must OMIT `rolloutHorizon`, so the seed-baked registry horizon
    // and an application's per-dataset horizon caps apply. A default number here would
    // silently bypass both.
    expect(selectionHorizonFor(undefined, 95)).toBeUndefined();
    expect(selectionHorizonFor(16, 95)).toBe(16);
  });

  it("clamps a pinned 32 to elastic_ds's measured ceiling of 14", () => {
    // The reason `py/dataset_registry.py` records `max_horizon=14` for that dataset. The ceiling is
    // the ONLY thing that clamps a pin, so an unrecorded one is not a conservative default — it is
    // the pin being honoured in full. At 32 on 20-frame trajectories the run drew train/val/test/ood
    // from the same 6 trajectories in 2 of 7 physical regimes and reported plausible numbers for the
    // wrong quantity, with every guard silent. This is the behaviour that makes the constant matter.
    expect(selectionHorizonFor(32, 14)).toBe(14);
    // and the control: a dataset whose ceiling is above the pin is NOT clamped, so recording a
    // ceiling cannot quietly shorten the other datasets of a run.
    expect(selectionHorizonFor(32, 96)).toBe(32);
    // an unmeasured dataset still honours the pin — `null` means "unknown", never "unlimited by
    // accident".
    expect(selectionHorizonFor(32, null)).toBe(32);
  });

  it("never returns 0 or a negative horizon", () => {
    expect(selectionHorizonFor(1, 0)).toBe(1);
    expect(selectionHorizonFor(8, -5)).toBe(1);
  });
});

describe("terminalHorizonFor — unchanged by the retirement", () => {
  it("steps DOWN a doubling ladder rather than sitting on the feasibility edge", () => {
    // Sitting at maxHorizon starves the split draw: a 101-frame dataset at h=95 yields 9 windows (8/1/0) — an
    // EMPTY test split — so the terminal pass would report nothing at all.
    expect(terminalHorizonFor(256, 95)).toBe(64);    // 101 frames
    expect(terminalHorizonFor(256, 194)).toBe(128);  // shear
    expect(terminalHorizonFor(256, null)).toBe(256); // no bound
  });

  it("passes a request that already fits, untouched", () => {
    expect(terminalHorizonFor(64, 95)).toBe(64);
    expect(terminalHorizonFor(95, 95)).toBe(95);
  });

  it("treats 0 as 'terminal pass disabled' rather than clamping it to 1", () => {
    expect(terminalHorizonFor(0, 95)).toBe(0);
  });
});
