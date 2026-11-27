// Cross-language contract test: the TS EvalClient spawns the REAL Python
// `autosim-eval run` against the synthetic rotation dataset. Skipped when Python
// or numpy is unavailable (like the existing data-gated tests).

import { describe, it, expect } from "vitest";
import { spawnSync } from "node:child_process";
import { chmodSync, existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { SubprocessEvalClient } from "./subprocess.js";
import { bandProfileMetrics, computeBandProfile } from "../analysis/horizonProfile.js";

const REPO = process.cwd();
const PY = process.env.AUTOSIM_EVAL_PYTHON ?? (existsSync(resolve(REPO, ".venv/bin/python")) ? resolve(REPO, ".venv/bin/python") : "python3");
const SEED = resolve(REPO, "py/autosim_eval/seed");

function pythonHasNumpy(): boolean {
  try {
    return spawnSync(PY, ["-c", "import numpy"], { cwd: resolve(REPO, "py") }).status === 0;
  } catch {
    return false;
  }
}

const available = pythonHasNumpy();
const accessCode = available ? readFileSync(resolve(SEED, "synthetic_rotation_access.py"), "utf8") : "";
const comparisonCode = available ? readFileSync(resolve(SEED, "rollout_rmse.py"), "utf8") : "";

const ROTATION = `
import numpy as np
def rollout(data, scalars, dt, n_steps):
    re = data[-1, :, :, 0]; im = data[-1, :, :, 1]
    th = scalars[0] * dt; c = np.cos(th); s = np.sin(th)
    out = []
    for _ in range(int(n_steps)):
        nxt = np.stack([c*re + s*im, -s*re + c*im], axis=-1)
        out.append(nxt); re = nxt[..., 0]; im = nxt[..., 1]
    return np.stack(out, axis=0)
`;

/** Same rotation, rotating by a visibly wrong angle: every radial band lands well above the truth's
 *  round-off floor, so the scorer's band-power-law fit is computable for a physical reason rather
 *  than out of float32 noise. */
const SKEWED_ROTATION = `
import numpy as np
def rollout(data, scalars, dt, n_steps):
    re = data[-1, :, :, 0]; im = data[-1, :, :, 1]
    th = scalars[0] * dt * 1.35; c = np.cos(th); s = np.sin(th)
    out = []
    for _ in range(int(n_steps)):
        nxt = np.stack([c*re + s*im, -s*re + c*im], axis=-1)
        out.append(nxt); re = nxt[..., 0]; im = nxt[..., 1]
    return np.stack(out, axis=0)
`;

// SEAM COVERAGE — why the block below skipping is itself a hazard.
//
// This describe block is the ONLY place the TS schema ever meets a real Python scorer payload, and
// it silently no-ops when the developer's `python3` has no numpy, so "npm test is green" on a
// numpy-less machine means the one cross-language boundary was never checked: a schema-invalid
// scored surface or a float64 bound on a float32 dataset passes unseen. A skip that announces
// itself stops a green run from being read as a covered one.
if (!available) {
  console.warn(
    `[subprocess.test] SEAM NOT COVERED: ${PY} cannot import numpy, so the TS<->Python eval ` +
    `boundary (EvalResponse schema vs the real scorer payload) was NOT exercised by this run. ` +
    `Set AUTOSIM_EVAL_PYTHON to an interpreter with numpy before trusting a green suite here.`);
}

describe.skipIf(!available)("SubprocessEvalClient ↔ autosim-eval", () => {
  const client = new SubprocessEvalClient({ python: PY });

  it("evaluates the exact rotation simulation to ~0 rollout error", async () => {
    const r = await client.evaluate({
      simulationId: "m1", datasetId: "rotation", runCode: ROTATION,
      accessCode, comparisonCode, fieldNames: ["re", "im"],
    });
    expect(r.ran && r.shapeOk && r.finite).toBe(true);
    expect(r.valRmse).not.toBeNull();
    // A FLOAT32 bound, not a float64 one: data is decoded and transported as float32, so the exact
    // rotation, which is analytically exact and only ever loses round-off, scores ~4e-8 and cannot
    // meet a float64 bound such as 1e-9. float32 eps is 1.19e-7 and the roll compounds three steps of it; a wrong model scores O(1)
    // here, so 1e-6 still separates "analytically exact" from "wrong" by six orders of magnitude.
    expect(r.valRmse!).toBeLessThan(1e-6);
    expect(r.rolloutHorizon).toBe(3);
  });

  it("reports ran=false for a simulation that fails to compile", async () => {
    const r = await client.evaluate({
      simulationId: "m2", datasetId: "rotation",
      runCode: "def rollout(d, s, dt, n)\n  return d\n",
      accessCode, comparisonCode,
    });
    expect(r.ran).toBe(false);
    expect(r.message).toContain("compile failed");
  });

  /**
   * THE SEAM TEST FOR THE SCORED SURFACE — a real scorer payload through the real Zod boundary.
   *
   * A key such as `errorTrace.spectral.bandPowerLaw`, a heterogeneous OBJECT in the Python scorer,
   * must be admitted by the `spectral` union of `evalProtocol.ts`. If it is not, both sides' own
   * suites stay green (the Python test asserts on the dict it has just built, the TS tests parse
   * hand-written JSON) and the seam where they meet is never executed, so EVERY eval rejects at Zod
   * once the fit becomes computable. That is the defect class: two green suites and an unexecuted
   * boundary.
   *
   * So this test refuses every shortcut that made the defect possible. It hands the scorer NO
   * fixture JSON: the payload is whatever `rollout_rmse.py` actually writes to stdout, parsed by the
   * actual `EvalResponse` schema at the actual subprocess boundary. Mutation check: revert the
   * `BandPowerLaw` member of the `spectral` union and this fails with the production ZodError —
   * `Expected array, received number (bands)`, `Expected array, received string (kUnits)`.
   *
   * The candidate rotates by a DELIBERATELY WRONG angle. The exact rotation above also reaches this
   * code path, but only through float32 round-off, so its band errors sit at the noise floor and
   * whether the fit is computable at all depends on rounding. A visibly wrong angle puts every band
   * decisively above the truth-energy floor, which is what makes the precondition below hold for a
   * reason rather than by luck.
   */
  it("returns a SCORED result carrying the scorer's bandPowerLaw, typed, to its reader", async () => {
    const r = await client.evaluate({
      simulationId: "band-fit", datasetId: "rotation", runCode: SKEWED_ROTATION,
      accessCode, comparisonCode, fieldNames: ["re", "im"],
    });

    // THE ASSERTION IS "SCORED", NOT "RESPONDED". Under the defect a run looks healthy at every
    // surface checked first (the job running, iterations accumulating with candidates authored),
    // and the ONLY tells are a ZodError in the job log and a scored-iteration count pinned at zero. A test that asserted "a response came back and parsed"
    // would be that same trap one level down, so what is required here is a usable SELECTION NUMBER:
    // `valRmse` is the slot the loop selects and gates on, and an iteration that does not produce a
    // finite one is not a scored iteration however complete the response looks.
    expect(r.ran && r.shapeOk && r.finite).toBe(true);
    expect(r.valRmse, "no selection metric — this is an unscored iteration").not.toBeNull();
    expect(Number.isFinite(r.valRmse!), "valRmse is not a finite number").toBe(true);
    // A wrong-angle rotation must score as WRONG. A scorer that silently returned 0, or NaN coerced
    // somewhere on the way through, would satisfy "finite" and still mean nothing was measured.
    expect(r.valRmse!).toBeGreaterThan(0);

    // PRECONDITION, asserted before anything else is read: the fit must actually have been
    // COMPUTED. `_band_power_law` returns None below three measurable bands, and `null` is a member
    // of the union that has always validated — so without this check the whole test would pass
    // vacuously on a schema without the object member and prove nothing about the object at all.
    const fit = r.errorTrace?.spectral?.bandPowerLaw;
    expect(fit, "the scorer emitted no fit — this test would prove nothing").not.toBeNull();
    expect(fit).toBeTypeOf("object");
    const band = fit as { exponent: number; r2: number; bands: number; kUnits: string };
    expect(band.bands).toBeGreaterThanOrEqual(3);

    // The object survived TYPED — not stripped to {}, not coerced. Each field is checked at the
    // type the producer emits, because the schema's job here is to be the thing that notices when
    // the producer renames or retypes one of them.
    expect(band.exponent).toBeTypeOf("number");
    expect(Number.isFinite(band.exponent)).toBe(true);
    expect(band.r2).toBeTypeOf("number");
    expect(band.r2).toBeGreaterThanOrEqual(0);
    expect(band.r2).toBeLessThanOrEqual(1);
    expect(Number.isInteger(band.bands)).toBe(true);
    expect(band.kUnits).toBeTypeOf("string");
    expect(band.kUnits.length).toBeGreaterThan(0);

    // The null-carrying array path in the same block, on the same real payload: a band the truth
    // does not occupy is `null`, never 0. This dataset genuinely has one (`negligibleTruthBands`),
    // so the union's number|null array member is exercised here too rather than assumed.
    const relative = r.errorTrace?.spectral?.bandsRelative;
    expect(Array.isArray(relative)).toBe(true);
    expect((relative as unknown[]).some((v) => v === null)).toBe(true);

    // PRODUCER -> SCHEMA -> READER, closed on one real payload. `computeBandProfile` prefers the
    // scorer's emitted fit over its own compatibility re-fit, so agreement here is what proves the
    // three sides read the same object; a schema that admitted the value but reshaped it would
    // silently drop the reader onto its local re-fit and disagree.
    const profile = computeBandProfile(r.errorTrace?.spectral);
    expect(profile).not.toBeNull();
    expect(profile!.exponent).toBe(band.exponent);
    expect(profile!.r2).toBe(band.r2);
    expect(profile!.bands).toBe(band.bands);

    // …and the persisted scalars derived from it, so the whole `valErrorBand*` family is exercised
    // from a REAL payload rather than from a hand-built BandProfile. These reach the trace, and a
    // family that silently went empty would look exactly like a candidate for which no fit was
    // computable — indistinguishable, from the trace alone, from a schema that dropped the object.
    const metrics = bandProfileMetrics(profile);
    expect(Object.keys(metrics).sort())
      .toEqual(["valErrorBandExponent", "valErrorBandFitBands", "valErrorBandR2"]);
    expect(metrics.valErrorBandFitBands).toBe(band.bands);
  });

  /**
   * THE SWEEP, AS A TEST RATHER THAN AS A READING.
   *
   * Every key of the spectral and band diagnostics on the scored surface, all required present in
   * ONE real scorer payload that validated. A key in this class fails silently and identically to
   * `bandPowerLaw` — the run stays busy-looking and simply never scores — so a verdict reached by
   * reading the producer and the schema side by side is worth very little. The only verdict that
   * means anything is a payload containing the key, driven through the real boundary.
   *
   * This is deliberately a CENSUS and not a shape check. It fails if the producer stops emitting a
   * key, renames one, or if a future schema edit narrows the union such that a key stops surviving —
   * each of which presents in production as "no candidate ever scores".
   */
  it("carries every instrument-upgrade spectral key across the boundary in one scored payload", async () => {
    const r = await client.evaluate({
      simulationId: "sweep", datasetId: "rotation", runCode: SKEWED_ROTATION,
      accessCode, comparisonCode, fieldNames: ["re", "im"],
    });
    expect(r.ran && r.shapeOk && r.finite).toBe(true);
    expect(Number.isFinite(r.valRmse!), "unscored — the census below would prove nothing").toBe(true);

    const spectral = r.errorTrace?.spectral ?? {};
    // The relative band errors and the wavenumber power law.
    const SWEPT = [
      "highWavenumberErrorFrac", "bands", "bandsRelative", "bandsRelativePerField",
      "bandsTruthEnergyFrac", "negligibleTruthBands", "bandEdgesNyquist",
      "highWavenumberRelativeError", "relativeFloor", "bandPowerLaw",
    ];
    for (const key of SWEPT) {
      expect(Object.prototype.hasOwnProperty.call(spectral, key), `${key} is not in the payload`)
        .toBe(true);
    }
    // Present-but-undefined would mean Zod admitted the key and dropped its value — the failure that
    // looks like a producer that never emitted it.
    for (const key of SWEPT) {
      expect(spectral[key as keyof typeof spectral], `${key} survived as undefined`).toBeDefined();
    }
  });
});

/**
 * WHAT A FAILED EVAL LEAVES BEHIND — the string that IS the record of the failure.
 *
 * When the data plane exits non-zero, the message this client throws is everything the run will
 * ever know about why: it becomes the trace's `eval.message`, the dataset's dead-end note, and the
 * iteration line in the job log, and none of those re-reads the child's stderr. A fixed-length HEAD
 * clip therefore deleted the answer — a Python traceback names its exception on its LAST line.
 * Measured on a 30-iteration run where every iteration failed identically: 62 traceback blocks in
 * the log, all cut inside the first stack frame, and not one occurrence of `Error`, `Exception` or
 * `raise` in 59 KB. The class of the exception was unrecoverable from every stored artifact.
 *
 * The test drives a stand-in data plane that fails the way the real one did — noisy prologue, long
 * traceback, exception last — through the real client, and asserts on the thrown message. Its
 * control asserts the opposite direction on the same bytes.
 */
describe.skipIf(process.platform === "win32")("a failed eval keeps its exception class", () => {
  const FRAMES = 60;
  const EXCEPTION = "OSError: [Errno 28] No space left on device: /tmp/autosim-split-cache-inline";

  /** The stderr text the stand-in emits — the shape the production failure had. */
  function productionShapedStderr(): string {
    return [
      "[cache] not caching: 2.4 GiB free on /tmp/autosim-split-cache-inline-r3-3140159 would fall " +
      "below the 16.0 GiB scratch free-space floor",
      "[cache] split decode miss for example_dataset",
      "Traceback (most recent call last):",
      ...Array.from({ length: FRAMES }, (_, i) =>
        `  File "/opt/autosim/py/autosim_eval/frame_${i}.py", line ${100 + i}, in step_${i}\n` +
        `    return _inner_${i}(payload, split=${i})`),
      EXCEPTION,
    ].join("\n");
  }

  /** A stand-in data plane that writes that text to stderr verbatim (quoted heredoc — no shell
   *  expansion touches the payload) and exits 1. */
  function failingDataPlane(root: string): string {
    const script = join(root, "failing-eval");
    writeFileSync(script,
      "#!/bin/sh\n" +
      "cat > /dev/null\n" +
      "cat >&2 <<'AUTOSIM_TEST_EOF'\n" +
      `${productionShapedStderr()}\n` +
      "AUTOSIM_TEST_EOF\n" +
      "exit 1\n");
    chmodSync(script, 0o755);
    return script;
  }

  it("carries the LAST line of a long traceback into the thrown message", async () => {
    const root = mkdtempSync(join(tmpdir(), "eval-stderr-clip-"));
    try {
      const client = new SubprocessEvalClient({ python: failingDataPlane(root), timeoutMs: 20_000 });
      let message = "";
      try {
        await client.evaluate({
          simulationId: "clip", datasetId: "rotation", runCode: "", accessCode: "", comparisonCode: "",
        });
        throw new Error("the stand-in data plane exited 0 — this test proves nothing");
      } catch (err) {
        message = err instanceof Error ? err.message : String(err);
      }

      // PRECONDITION: the failure reached the non-zero-exit path, not the spawn or timeout one.
      expect(message).toContain("autosim-eval exited 1");
      // The identifying line survived, and it is the end of the record.
      expect(message, "the exception class was clipped away").toContain(EXCEPTION);
      expect(message.trimEnd().endsWith(EXCEPTION)).toBe(true);
      // The clip DID fire — otherwise this would pass on a message that simply fit, and would say
      // nothing about a traceback longer than the budget.
      expect(message).toMatch(/… \[\d+ characters elided\] …/);
      // The opening context is still there: the head is not sacrificed for the tail.
      expect(message).toContain("would fall below the 16.0 GiB scratch free-space floor");
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  }, 30_000);
});

/**
 * WHICH PROCESS THE TIMEOUT KILL REACHES — the question that decides whether a timed-out eval
 * strands its scratch.
 *
 * The topology, from the two spawn sites:
 *   - `subprocess.ts` spawns the data-plane PARENT with `detached: true`, so that parent is a process
 *     GROUP LEADER, and `killTree` signals `-child.pid` — the group the parent itself is in.
 *   - the parent spawns the simulation child with `start_new_session=True` (`runner.py:626`), so the
 *     child is in a DIFFERENT group.
 * The timeout kill therefore lands on the data-plane parent directly. That parent is exactly the
 * process whose `finally` deletes the per-eval scratch, so under an immediate SIGKILL the deletion
 * provably cannot run and the directory — up to 30.6 GB — is stranded.
 *
 * `autosim-eval-*` directories self-clean on the
 * HEALTHY path the eval returns and the `finally` runs. The orphan is specific to the kill path, and
 * this test pins the fix for it: SIGTERM is delivered FIRST, so the parent's handler gets to run.
 *
 * Mutation check: restore `killTree("SIGKILL")` as the first signal → this test fails.
 */
describe.skipIf(process.platform === "win32")("a timed-out eval is signalled catchably first", () => {
  it("delivers SIGTERM to the data-plane parent before it delivers SIGKILL", async () => {
    const root = mkdtempSync(join(tmpdir(), "eval-kill-path-"));
    try {
      // Stands in for the data-plane parent: creates a scratch directory, deletes it on SIGTERM the
      // way `py/autosim_eval/scratch.py` does, and otherwise never exits.
      const fake = join(root, "fake-eval-parent");
      const scratch = join(root, "autosim-eval-fake");
      writeFileSync(fake,
        "#!/bin/sh\n" +
        `mkdir -p ${JSON.stringify(scratch)}\n` +
        `trap 'rm -rf ${JSON.stringify(scratch)}; exit 143' TERM\n` +
        "while : ; do sleep 0.05; done\n");
      chmodSync(fake, 0o755);

      // The timeout must outlast process startup: a freshly written executable takes a few hundred ms
      // to first exec on macOS, and a shorter budget kills the stand-in BEFORE it creates the
      // scratch — which would make this test pass vacuously, whatever signal was sent.
      const client = new SubprocessEvalClient({ python: fake, timeoutMs: 3_000 });
      const evaluated = client.evaluate({
        simulationId: "kill-path", datasetId: "rotation", runCode: "", accessCode: "", comparisonCode: "",
      });
      for (let i = 0; i < 200 && !existsSync(scratch); i += 1) {
        await new Promise((r) => setTimeout(r, 25));
      }
      expect(existsSync(scratch), "the stand-in never got far enough to create a scratch").toBe(true);

      // The grace must not buy the eval extra time in anything recorded: the rejection lands at the
      // timeout instant, not after the grace. Measured from the moment the scratch appeared, so the
      // (variable) process-startup cost is excluded rather than mistaken for slack.
      const readyAt = Date.now();
      await expect(evaluated).rejects.toThrow(/timed out/);
      expect(Date.now() - readyAt, "the kill grace leaked into the eval's timeout budget")
        .toBeLessThan(3_000);

      for (let i = 0; i < 200 && existsSync(scratch); i += 1) {
        await new Promise((r) => setTimeout(r, 25));
      }
      expect(existsSync(scratch), "the eval was SIGKILLed outright and stranded its scratch").toBe(false);
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  }, 30_000);
});
