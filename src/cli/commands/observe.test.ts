import { mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";

import { KB } from "../../kb/store.js";
import type { ObservationClient } from "../../observation/client.js";
import { ObservationResponse as ObservationResponseSchema } from "../../protocol/observationProtocol.js";
import type { ObservationResponse } from "../../protocol/observationProtocol.js";
import { observeOperator, observeProfile, parseNonlinearity } from "./observe.js";

afterEach(() => vi.restoreAllMocks());

const response: ObservationResponse = {
  protocol: "autosim.observation/v1", status: "complete", datasetId: "tensor_ds",
  toolName: "profile", toolVersion: "observation-profile/1", scope: "train",
  parameters: {}, measurements: {}, summary: "ok",
  applicability: { status: "valid", reason: "fixture" }, artifactRefs: [], provenance: { split: "train" },
};

describe("autosim observe profile", () => {
  it("resolves the dataset from the KB for the data-plane request", async () => {
    const dir = mkdtempSync(join(tmpdir(), "autosim-observe-"));
    const path = join(dir, "kb.sqlite");
    const kb = new KB(path);
    kb.addDataset({ id: "tensor_ds", accessCode: "def load_samples(): pass", fieldNames: ["concentration"] });
    kb.close();
    let received: unknown;
    const client: ObservationClient = {
      observe: async (request) => { received = request; return response; },
    };
    vi.spyOn(process.stdout, "write").mockImplementation(() => true);
    await observeProfile(path, {
      dataset: "tensor_ds", maxSamples: 3, maxFrames: 12, scalarNames: "L,zeta,alpha",
      visualOutPath: join(dir, "dataset_observation.png"),
    }, client);
    expect(received).toMatchObject({
      datasetId: "tensor_ds", toolName: "profile",
      fieldNames: ["concentration"], scalarNames: ["L", "zeta", "alpha"],
      maxSamples: 3, maxFrames: 12,
      visualOutPath: join(dir, "dataset_observation.png"),
    });
  });
});

const CUBIC = {
  complexPair: [0, 1],
  terms: [{ target: "A", coefficient: { re: [-1], im: [0, -1] }, absPowers: { A: 2 }, powers: { A: 1 } }],
};

function seededKb(): { path: string; dir: string } {
  const dir = mkdtempSync(join(tmpdir(), "autosim-operator-"));
  const path = join(dir, "kb.sqlite");
  const kb = new KB(path);
  kb.addDataset({ id: "probe", accessCode: "def load_samples(): pass", fieldNames: ["re", "im"] });
  kb.close();
  return { path, dir };
}

describe("autosim observe operator", () => {
  it("forwards the declared nonlinearity and the chosen reduction to the trusted data plane", async () => {
    const { path, dir } = seededKb();
    writeFileSync(join(dir, "nl.json"), JSON.stringify(CUBIC));
    let received: unknown;
    const client: ObservationClient = { observe: async (r) => { received = r; return { ...response, toolName: "operator" }; } };
    vi.spyOn(process.stdout, "write").mockImplementation(() => true);

    await observeOperator(path, {
      dataset: "probe", reduction: "both", maxSamples: 3, maxFrames: 24,
      nonlinearity: join(dir, "nl.json"),
    }, client);

    expect(received).toMatchObject({
      datasetId: "probe", toolName: "operator", reduction: "both",
      fieldNames: ["re", "im"], maxSamples: 3, maxFrames: 24,
    });
    expect((received as { nonlinearity?: unknown }).nonlinearity).toMatchObject(CUBIC);
  });

  it("defaults to the radial reduction and to NO declared nonlinearity", async () => {
    // The default must not silently declare a nonlinearity on the caller's behalf: an undeclared
    // one is what makes the data plane return the effective-symbol caveat instead of a number that
    // reads like a linear operator.
    const { path } = seededKb();
    let received: unknown;
    const client: ObservationClient = { observe: async (r) => { received = r; return { ...response, toolName: "operator" }; } };
    vi.spyOn(process.stdout, "write").mockImplementation(() => true);

    await observeOperator(path, { dataset: "probe" }, client);

    expect(received).toMatchObject({ toolName: "operator", reduction: "radial" });
    expect((received as { nonlinearity?: unknown }).nonlinearity).toBeUndefined();
  });

  it("rejects an unknown reduction before spawning the data plane", async () => {
    const { path } = seededKb();
    const client: ObservationClient = { observe: async () => { throw new Error("must not be called"); } };
    await expect(observeOperator(path, { dataset: "probe", reduction: "shells" }, client))
      .rejects.toThrow(/radial, map2d or both/);
  });

  it("reads the nonlinearity from inline JSON, from a path, and from an @path", () => {
    const dir = mkdtempSync(join(tmpdir(), "autosim-nl-"));
    writeFileSync(join(dir, "nl.json"), JSON.stringify(CUBIC));
    expect(parseNonlinearity(JSON.stringify(CUBIC))).toMatchObject(CUBIC);
    expect(parseNonlinearity(join(dir, "nl.json"))).toMatchObject(CUBIC);
    expect(parseNonlinearity(`@${join(dir, "nl.json")}`)).toMatchObject(CUBIC);
    expect(parseNonlinearity(undefined)).toBeUndefined();
    expect(() => parseNonlinearity("{not json")).toThrow(/not valid JSON/);
  });

  it("admits an operator response through the shared observation schema", () => {
    // The response contract is one schema for both tools; a widening that only worked for `profile`
    // would fail here rather than at the first real run.
    const parsed = ObservationResponseSchema.safeParse({
      ...response, toolName: "operator", toolVersion: "observation-operator/1",
      applicability: { status: "conditional", reason: "declared-ansatz dependent" },
      measurements: { schema: "autosim.operator-symbol/v1", radial: [], caveats: ["x"] },
    });
    expect(parsed.success).toBe(true);
  });
});
