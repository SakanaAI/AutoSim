import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { describe, expect, it } from "vitest";

import {
  CapabilityInstance,
  CapabilityManifest,
  isSafeCapabilityPath,
  packCapabilityBundle,
} from "./capabilityProtocol.js";

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "..", "..");
const FIXTURE = resolve(ROOT, "src", "fixtures", "capabilities", "rotation_python");

function fixtureInput() {
  const manifest = CapabilityManifest.parse(
    JSON.parse(readFileSync(resolve(FIXTURE, "manifest.json"), "utf8")),
  );
  const instance = CapabilityInstance.parse(
    JSON.parse(readFileSync(resolve(FIXTURE, "instance.json"), "utf8")),
  );
  const files = new Map(
    manifest.sourceFiles.map((path) => [path, readFileSync(resolve(FIXTURE, path))]),
  );
  return { manifest, instance, files };
}

describe("portable simulator-capability protocol", () => {
  it("packs the non-CFD fixture with stable definition and instance identities", () => {
    const { manifest, instance, files } = fixtureInput();
    const expected = JSON.parse(readFileSync(resolve(FIXTURE, "expected.json"), "utf8"));
    const first = packCapabilityBundle(manifest, instance, files);
    const second = packCapabilityBundle(
      JSON.parse(JSON.stringify(manifest)),
      JSON.parse(JSON.stringify(instance)),
      new Map([...files].reverse()),
    );
    expect(first.capabilityHash).toBe(expected.capabilityHash);
    expect(first.instanceHash).toBe(expected.instanceHash);
    expect(second.capabilityHash).toBe(first.capabilityHash);
    expect(second.instanceHash).toBe(first.instanceHash);
    expect(JSON.parse(first.definitionCanonical).manifest.id).toBe("rotation-python");
    expect(first.files).toHaveLength(1);
  });

  it("normalizes defaults but rejects undeclared and out-of-range parameters", () => {
    const { manifest, instance, files } = fixtureInput();
    const defaulted = packCapabilityBundle(
      manifest,
      { ...instance, parameters: {} },
      files,
    );
    expect(defaulted.instance.parameters.quarter_turns_per_step).toBe(1);
    expect(() => packCapabilityBundle(
      manifest,
      { ...instance, parameters: { quarter_turns_per_step: 4 } },
      files,
    )).toThrow(/above maximum/);
    expect(() => packCapabilityBundle(
      manifest,
      { ...instance, parameters: { quarter_turns_per_step: 1, dataset_id: "rotation" } },
      files,
    )).toThrow(/undeclared/);
  });

  it("rejects traversal, absolute, empty-segment, and Windows paths", () => {
    expect(isSafeCapabilityPath("source/simulation.py")).toBe(true);
    for (const value of ["../escape.py", "/tmp/escape.py", "source//x.py", "source\\x.py"]) {
      expect(isSafeCapabilityPath(value)).toBe(false);
    }
    const { manifest, instance, files } = fixtureInput();
    expect(() => packCapabilityBundle(
      { ...manifest, runtime: { ...manifest.runtime, entrypoint: "../escape.py" } },
      instance,
      files,
    )).toThrow(/unsafe capability path/);
  });

  it("binds the definition hash to every source byte", () => {
    const { manifest, instance, files } = fixtureInput();
    const original = packCapabilityBundle(manifest, instance, files);
    const changedFiles = new Map(files);
    changedFiles.set("source/simulation.py", Buffer.concat([
      changedFiles.get("source/simulation.py")!,
      Buffer.from("\n# changed\n"),
    ]));
    const changed = packCapabilityBundle(manifest, instance, changedFiles);
    expect(changed.capabilityHash).not.toBe(original.capabilityHash);
    expect(changed.instanceHash).not.toBe(original.instanceHash);
  });
});
