import { spawnSync } from "node:child_process";
import { existsSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";

import { SubprocessObservationClient } from "./subprocess.js";

const REPO = process.cwd();
const PY = process.env.AUTOSIM_EVAL_PYTHON ??
  (existsSync(resolve(REPO, ".venv/bin/python")) ? resolve(REPO, ".venv/bin/python") : "python3");

function pythonHasNumpy(): boolean {
  try {
    return spawnSync(PY, ["-c", "import numpy"], { cwd: resolve(REPO, "py") }).status === 0;
  } catch {
    return false;
  }
}

const ACCESS = `
import numpy as np
def load_samples():
    y, x = np.meshgrid(np.arange(5), np.arange(6), indexing="ij")
    frames = []
    for t in range(5):
        phase = 2*np.pi*(x/6 + t/10)
        frames.append(np.stack([0.5 + 0.2*np.sin(phase), np.sin(phase), np.cos(phase)], axis=-1))
    seq = np.stack(frames)
    sample = {"data_in": seq[:3], "data_out": seq[3:], "scalars": np.array([4., .1, .5]), "dt": .25}
    return {"train": [sample], "test": ["must not cross the boundary"]}
`;

describe.skipIf(!pythonHasNumpy())("SubprocessObservationClient ↔ autosim-eval observe", () => {
  it("returns a parsed train-only profile through the real JSON boundary", async () => {
    const client = new SubprocessObservationClient({ python: PY, timeoutMs: 30_000 });
    const response = await client.observe({
      datasetId: "tensor_ds", accessCode: ACCESS,
      fieldNames: ["concentration", "velocity_x", "velocity_y"],
      scalarNames: ["L", "zeta", "alpha"], toolName: "profile",
      maxSamples: 2, maxFrames: 8,
    });
    expect(response.status).toBe("complete");
    expect(response.scope).toBe("train");
    expect(JSON.stringify(response)).not.toContain("must not cross");
    const dimensions = response.measurements.dimensions as { spatialShape: number[]; fieldCount: number };
    expect(dimensions.spatialShape).toEqual([5, 6]);
    expect(dimensions.fieldCount).toBe(3);

    // `spectralEvolution`, required present and MEASURED on a real payload rather than
    // argued safe from the schema. `ObservationResponse.measurements` is
    // `z.record(z.string(), z.unknown())`, so this boundary cannot reject a new key the way the eval
    // boundary rejected `bandPowerLaw` — but "structurally cannot fail" is exactly the claim that
    // deserves an executed check rather than a reading, and the k-resolved block is the richest
    // thing these commits added to the profile. Asserted as VALID, not merely present: an
    // `inapplicable` block would satisfy a presence check while carrying no measurement at all.
    const evolution = (response.measurements.fields as Array<Record<string, unknown>>)[0]!
      .spectralEvolution as { applicability: string; amplitudes: unknown[]; impliedRatePerFrame: unknown[];
        frameIndices: number[]; wavenumbersCyclesPerCell: number[] };
    expect(evolution.applicability).toBe("valid");
    expect(evolution.frameIndices.length).toBe(3);
    expect(evolution.wavenumbersCyclesPerCell.length).toBeGreaterThan(0);
    expect(evolution.amplitudes.length).toBeGreaterThan(0);
    expect(evolution.impliedRatePerFrame.length).toBeGreaterThan(0);
  });

  // An exactly-integrable one-channel diffusion, so the answer is known in closed form: the symbol
  // is -D|k|^2, and the tool must return exponent 2 without being told that a Laplacian is involved.
  // This runs the whole boundary — argv, the widened request schema, the python dispatch, the
  // response schema — because none of those failures are visible in a diff or in a unit test that
  // stubs the client.
  const DIFFUSION = `
import numpy as np
def load_samples():
    n, D, dt, T = 16, 0.3, 0.05, 16
    k = 2*np.pi*np.fft.fftfreq(n, d=1.0)
    k2 = k[:, None]**2 + k[None, :]**2
    rng = np.random.default_rng(0)
    hat0 = np.fft.fft2(rng.standard_normal((n, n)))
    seq = np.stack([np.fft.ifft2(np.exp(-D*k2*t*dt)*hat0).real for t in range(T)])[..., None]
    return {"train": [{"data_in": seq[:1], "data_out": seq[1:],
                       "scalars": np.array([D]), "dt": dt}],
            "val": ["must not cross the boundary"]}
`;

  it("returns the per-mode operator symbol through the real JSON boundary", async () => {
    const client = new SubprocessObservationClient({ python: PY, timeoutMs: 60_000 });
    const response = await client.observe({
      datasetId: "probe", accessCode: DIFFUSION, fieldNames: ["u"], scalarNames: [],
      toolName: "operator", maxSamples: 1, maxFrames: 16, reduction: "both",
    });
    expect(response.status).toBe("complete");
    expect(response.toolName).toBe("operator");
    expect(JSON.stringify(response)).not.toContain("must not cross");

    const fit = (response.measurements.powerLaw as { leadingEigenvalueReal: { exponent: number; r2: number } })
      .leadingEigenvalueReal;
    expect(fit.exponent).toBeCloseTo(2, 2);
    expect(fit.r2).toBeGreaterThan(0.999);
    // The (kx, ky) plane survives the boundary, and the radial table announces what it discarded.
    expect(response.measurements.map2d).toBeTruthy();
    expect((response.measurements.caveats as string[]).join(" ")).toContain("EFFECTIVE symbol");
  });

  // The dominant-balance path, end to end. `-0.3 * Laplacian` means the |k|^2 SYMBOL coefficient is
  // +0.3 — the sign convention a wrong guess inverts — and the polynomial reaction here is exactly
  // representable, so a rich-enough basis has to recover it.
  const BALANCE = `
import numpy as np
def load_samples():
    n, dt, T, sub = 24, 0.02, 14, 20
    k = 2*np.pi*np.fft.fftfreq(n, d=1.0)
    k2 = k[:, None]**2 + k[None, :]**2
    rng = np.random.default_rng(1)
    u = 0.3*rng.standard_normal((n, n))
    def rhs(a):
        lap = np.real(np.fft.ifft2(np.fft.fft2(a) * (-k2)))
        return -0.3*lap + (0.4*a - 0.6*a**3)
    frames = [u.copy()]
    h = dt/sub
    for _ in range(T-1):
        for _ in range(sub):
            k1 = rhs(u); k2_ = rhs(u+0.5*h*k1); k3 = rhs(u+0.5*h*k2_); k4 = rhs(u+h*k3)
            u = u + (h/6.0)*(k1+2*k2_+2*k3+k4)
        frames.append(u.copy())
    seq = np.stack(frames)[..., None]
    return {"train": [{"data_in": seq[:1], "data_out": seq[1:],
                       "scalars": np.array([0.0]), "dt": dt}]}
`;

  it("runs the dominant-balance sweep and its null control across the real boundary", async () => {
    const client = new SubprocessObservationClient({ python: PY, timeoutMs: 120_000 });
    const response = await client.observe({
      datasetId: "probe", accessCode: BALANCE, fieldNames: ["u"], scalarNames: [],
      toolName: "operator", maxSamples: 1, maxFrames: 16,
      reactionBasis: { degrees: [2, 3], nullControl: true },
    });
    expect(response.status).toBe("complete");

    const balance = response.measurements.dominantBalance as {
      byDegree: Array<{ degree: number; minR2: number;
        channels: Array<{ channel: string; symbolK2: number }>;
        traceSymbolK2: { sign: string; windows: number } }>;
      signStableAcrossBasis: boolean; richestFitByR2: number;
    };
    expect(balance.byDegree.map((r) => r.degree)).toEqual([2, 3]);
    const rich = balance.byDegree.find((r) => r.degree === 3)!;
    expect(rich.minR2).toBeGreaterThan(0.99);
    // symbol(Lap) = -|k|^2, so `-0.3 * Lap` gives a symbol coefficient of +0.3.
    expect(rich.channels[0]!.symbolK2).toBeCloseTo(0.3, 2);
    expect(rich.traceSymbolK2.sign).toBe("positive");
    expect(balance.signStableAcrossBasis).toBe(true);

    // The angular reading arrives with its control, or not at all.
    const angular = response.measurements.angularHarmonics as
      { meanA4OverA0: number; control: { meanA4OverA0: number } | null } | undefined;
    if (angular) {
      expect(angular.control).not.toBeNull();
      expect(Number.isFinite(angular.control!.meanA4OverA0)).toBe(true);
    }
  });
});
