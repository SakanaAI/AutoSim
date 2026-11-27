import { mkdtempSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";

import { packCapabilityDirectory } from "../analysis/capabilityBundle.js";
import { packCapabilityBundle } from "../protocol/capabilityProtocol.js";
import { KB } from "./store.js";

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "..", "..");
const FIXTURE = resolve(ROOT, "src", "fixtures", "capabilities", "rotation_python");

describe("capability bundle KB persistence", () => {
  it("round-trips the exact immutable definition and typed instance", () => {
    const kb = new KB(":memory:");
    kb.addDataset({ id: "rotation" });
    const capabilityBundle = packCapabilityDirectory(FIXTURE);
    kb.addSimulation({
      id: "rotation-s001",
      datasetId: "rotation",
      runCode: readFileSync(resolve(FIXTURE, "source", "simulation.py"), "utf8"),
      capabilityBundle,
      implementationKind: "author",
    });
    const stored = kb.getSimulation("rotation-s001");
    expect(stored?.capabilityBundle).toEqual(capabilityBundle);
    expect(stored?.implementationKind).toBe("author");
    const row = kb.db.prepare(
      "SELECT capabilityInstanceHash FROM simulations WHERE id = ?",
    ).get("rotation-s001") as Record<string, unknown>;
    expect(row.capabilityInstanceHash).toBe(capabilityBundle.instanceHash);
    expect(kb.listCapabilityBundles()).toEqual([capabilityBundle]);
    kb.close();
  });

  it("deduplicates one definition across independently configured instances", () => {
    const kb = new KB(":memory:");
    kb.addDataset({ id: "rotation" });
    const first = packCapabilityDirectory(FIXTURE);
    const files = new Map(first.files.map((file) => [
      file.path,
      Buffer.from(file.content, "base64"),
    ]));
    const second = packCapabilityBundle(
      first.manifest,
      {
        ...first.instance,
        parameters: { quarter_turns_per_step: 2 },
      },
      files,
    );
    kb.addSimulation({
      id: "rotation-s001", datasetId: "rotation", runCode: "x",
      capabilityBundle: first, implementationKind: "author",
    });
    kb.addSimulation({
      id: "rotation-s002", datasetId: "rotation", runCode: "x",
      capabilityBundle: second, implementationKind: "configure",
      baseCapabilityHash: first.capabilityHash,
    });

    const definitions = kb.db.prepare("SELECT count(*) AS n FROM capabilities").get() as { n: number };
    const instances = kb.db.prepare("SELECT count(*) AS n FROM capabilityInstances").get() as { n: number };
    expect(definitions.n).toBe(1);
    expect(instances.n).toBe(2);
    expect(kb.getSimulation("rotation-s002")).toMatchObject({
      implementationKind: "configure",
      baseCapabilityHash: first.capabilityHash,
    });
    kb.close();
  });

});
