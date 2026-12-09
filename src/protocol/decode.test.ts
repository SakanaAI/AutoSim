/** The float32 decode era's witness: it must be stamped, and its absence must stay meaningful.
 *
 * The era boundary is only useful if a recording says which side of it it was produced on. These
 * tests pin the two halves of that: the stamp travels seed file -> KB -> run.json, and an UNSTAMPED
 * seed stays unstamped (absence is the float64-era marker, so a helpful default would erase it).
 */
import { describe, it, expect } from "vitest";
import { mkdtempSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { KB } from "../kb/store.js";
import { runCommand } from "../cli/commands/run.js";
import { seedInto } from "../cli/commands/seed.js";
import { SeedFile } from "./seed.js";
import { TRANSPORT_DTYPE } from "./decode.js";

const here = dirname(fileURLToPath(import.meta.url));

describe("decode era witness", () => {
  it("agrees with the data plane's own constant", () => {
    // The control plane only COPIES this value into provenance; the Python data plane is the
    // authority on what it actually decodes at. A drift between them would stamp recordings with an
    // era they were not produced in — the one failure mode the stamp exists to prevent.
    const py = readFileSync(join(here, "../../py/autosim_eval/decode.py"), "utf8");
    const match = /DECODE_DTYPE_NAME\s*=\s*"([^"]+)"/.exec(py);
    expect(match, "py/autosim_eval/decode.py must define DECODE_DTYPE_NAME").toBeTruthy();
    expect(match![1]).toBe(TRANSPORT_DTYPE);
  });

  it("a stamped seed puts the decode era in the KB", () => {
    const kb = new KB(":memory:");
    seedInto(kb, SeedFile.parse({ decodeDtype: "float32", datasets: [{ id: "ds", accessCode: "ac" }] }), {
    });
    expect(kb.getMeta("decodeDtype")).toBe("float32");
    kb.close();
  });

  it("an UNSTAMPED (pre-era) seed leaves no stamp — absence is the float64 witness", () => {
    const kb = new KB(":memory:");
    // Exactly the shape of a seed file generated before the float32 era: no `decodeDtype` key.
    seedInto(kb, SeedFile.parse({ datasets: [{ id: "ds", accessCode: "ac" }] }), {  });
    // If this ever returns "float32", every pre-era KB starts claiming an era it was not seeded in
    // and a cross-era gate miss becomes undiagnosable. Never default this field.
    expect(kb.getMeta("decodeDtype")).toBeNull();
    kb.close();
  });

  it("run.json records BOTH the KB's era and the build's, so a mixed run is legible", async () => {
    const dir = mkdtempSync(join(tmpdir(), "autosim-decode-era-"));
    await runCommand({
      kb: join(dir, "kb.sqlite"),
      datasets: "ds1",
      agent: "a",
      iterations: 1,
      eval: "stub",
      analysis: "stub",
      quiet: true,
    });
    const runJson = JSON.parse(readFileSync(join(dir, "run.json"), "utf8"));
    // The build's own era is always known.
    expect(runJson.dataDecode.transportDtype).toBe(TRANSPORT_DTYPE);
    // This KB was created ad hoc, never seeded from a stamped seed file, so its accessCode era is
    // unknown — which is float64 by convention, and must read as null rather than inherit the
    // build's value. That asymmetry IS the diagnostic: seedDtype null + transportDtype float32 is a
    // mixed run, and a reproduction mismatch on it is classifiable without guessing.
    expect(runJson.dataDecode.seedDtype).toBeNull();
  });
});
