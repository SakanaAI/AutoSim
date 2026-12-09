// Reality-based library advertisement (Python, and its Julia twin here). Hermetic: the
// data-plane interpreter is a fake `AUTOSIM_EVAL_PYTHON` script that prints canned JSON, so no Python
// stack — and certainly no Julia — is required to prove the parse and the fail-safe.

import { describe, it, expect, beforeAll, afterAll } from "vitest";
import { chmodSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { detectJuliaLibraries, PROBE_ANSWERS_ENV, PROBE_CACHE_ENV, probeProvenance } from "./libraries.js";

let dir: string;

const fakePython = (name: string, body: string): string => {
  const path = join(dir, name);
  writeFileSync(path, `#!/bin/sh\n${body}\n`);
  chmodSync(path, 0o755);
  return path;
};

// These tests feed canned probe output; the suite's probe cache would answer from an earlier one.
const cacheDir = process.env[PROBE_CACHE_ENV];
beforeAll(() => { dir = mkdtempSync(join(tmpdir(), "autosim-libprobe-")); delete process.env[PROBE_CACHE_ENV]; });
afterAll(() => {
  rmSync(dir, { recursive: true, force: true });
  if (cacheDir !== undefined) process.env[PROBE_CACHE_ENV] = cacheDir;
});

describe("detectJuliaLibraries", () => {
  it("parses the probe's available AND unavailable lists plus the env identity", () => {
    const py = fakePython("probe-ok", [
      // juliapkg/precompile noise precedes the report on a real run; the parser takes the last
      // line carrying the payload, so emit noise first.
      "echo 'Precompiling WaterLily...'",
      `echo '{"julia":{"available":["WaterLily","FFTW"],"unavailable":["DifferentialEquations"],` +
      `"project":"/venv/julia_env/Project.toml","depot":"/depot","version":"1.12.6",` +
      `"projectSha256":"159873000987e8","manifestSha256":"094c71e884a9fd"}}'`,
    ].join("\n"));
    expect(detectJuliaLibraries(py)).toEqual({
      available: ["WaterLily", "FFTW"],
      unavailable: ["DifferentialEquations"],
      // The ACTIVE project, as reported by Julia (the juliapkg per-venv env when no project is
      // named), not a named project the caller assumed was activated.
      project: "/venv/julia_env/Project.toml",
      depot: "/depot",
      version: "1.12.6",
      projectSha256: "159873000987e8",
      manifestSha256: "094c71e884a9fd",
    });
  });

  it("tolerates a probe that reports no identity fields", () => {
    const py = fakePython("probe-thin", `echo '{"julia":{"available":["FFTW"],"unavailable":[]}}'`);
    expect(detectJuliaLibraries(py)).toEqual({
      available: ["FFTW"], unavailable: [],
      project: null, depot: null, version: null, projectSha256: null, manifestSha256: null,
    });
  });

  it("reports UNPROBED (both lists empty) when the juliacall bridge itself is missing", () => {
    // "every package is unavailable" would be a fabrication, not a measurement — the caller must
    // be able to tell "probed and absent" from "never probed".
    const py = fakePython("probe-nobridge",
      `echo '{"julia":{"available":[],"unavailable":[],"error":"juliacall is not importable"}}'`);
    expect(detectJuliaLibraries(py)).toEqual({ available: [], unavailable: [] });
  });

  it("is best-effort: a failing or garbage-emitting interpreter yields an unprobed report", () => {
    expect(detectJuliaLibraries(fakePython("probe-fail", "exit 3"))).toEqual({ available: [], unavailable: [] });
    expect(detectJuliaLibraries(fakePython("probe-junk", "echo not-json"))).toEqual({ available: [], unavailable: [] });
    expect(detectJuliaLibraries(join(dir, "does-not-exist"))).toEqual({ available: [], unavailable: [] });
  });
});

describe("probe cache of a test session", () => {
  it("answers a repeated probe from the cache and does not cache a failure", () => {
    const cache = mkdtempSync(join(tmpdir(), "autosim-probecache-"));
    const calls = join(cache, "calls.txt");
    const py = fakePython("probe-counted", [
      `echo x >> ${JSON.stringify(calls)}`,
      `echo '{"julia":{"available":["FFTW"],"unavailable":[]}}'`,
    ].join("\n"));
    const failing = fakePython("probe-failing", `echo x >> ${JSON.stringify(calls)}\nexit 3`);
    process.env[PROBE_CACHE_ENV] = cache;
    try {
      expect(detectJuliaLibraries(py).available).toEqual(["FFTW"]);
      expect(detectJuliaLibraries(py).available).toEqual(["FFTW"]);
      expect(detectJuliaLibraries(failing).available).toEqual([]);
      expect(detectJuliaLibraries(failing).available).toEqual([]);
      expect(readFileSync(calls, "utf8").trim().split("\n")).toHaveLength(3);
    } finally {
      delete process.env[PROBE_CACHE_ENV];
      rmSync(cache, { recursive: true, force: true });
    }
  });
});

describe("pinned probe answers", () => {
  it("answer from AUTOSIM_TEST_PROBE_ANSWERS without running the probe", () => {
    const d = mkdtempSync(join(tmpdir(), "autosim-probepin-"));
    const calls = join(d, "calls.txt");
    const py = fakePython("probe-pinned", `echo x >> ${JSON.stringify(calls)}\necho '{"julia":{"available":["FFTW"],"unavailable":[]}}'`);
    writeFileSync(join(d, "answers.json"), JSON.stringify({ "julia-libraries": '{"julia":{"available":["Optim"],"unavailable":["FFTW"]}}\n' }));
    process.env[PROBE_ANSWERS_ENV] = join(d, "answers.json");
    try {
      expect(detectJuliaLibraries(py)).toMatchObject({ available: ["Optim"], unavailable: ["FFTW"] });
      expect(probeProvenance().at(-1)!.cache).toBe("pinned");
      expect(() => readFileSync(calls, "utf8")).toThrow();
    } finally {
      delete process.env[PROBE_ANSWERS_ENV];
      rmSync(d, { recursive: true, force: true });
    }
  });
});
