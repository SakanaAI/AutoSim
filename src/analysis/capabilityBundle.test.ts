import {
  cpSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  statSync,
  symlinkSync,
  unlinkSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { describe, expect, it } from "vitest";

import {
  CAPABILITY_DIRECTORY,
  packCapabilityDirectory,
  readCapabilityCandidate,
  resolveCandidateArtifact,
  writeCapabilityInventory,
} from "./capabilityBundle.js";

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "..", "..");
const FIXTURE = resolve(ROOT, "src", "fixtures", "capabilities", "rotation_python");

describe("agent capability bundle parsing", () => {
  it("preserves the legacy path when the agent emitted no capability directory", () => {
    const workdir = mkdtempSync(join(tmpdir(), "autosim-no-capability-"));
    expect(readCapabilityCandidate(workdir)).toBeNull();
  });

  it("packs an agent-emitted directory as an immutable bundle", () => {
    const workdir = mkdtempSync(join(tmpdir(), "autosim-capability-"));
    cpSync(FIXTURE, join(workdir, CAPABILITY_DIRECTORY), { recursive: true });
    const bundle = readCapabilityCandidate(workdir);
    expect(bundle?.manifest.id).toBe("rotation-python");
    expect(bundle?.manifest.provenance.origin).toBe("manual_bootstrap");
    expect(bundle?.files[0]?.path).toBe("source/simulation.py");
  });

  it("refuses symlinked capability source files", () => {
    const root = mkdtempSync(join(tmpdir(), "autosim-capability-link-"));
    cpSync(FIXTURE, root, { recursive: true });
    const source = join(root, "source", "simulation.py");
    const outside = join(root, "outside.py");
    cpSync(source, outside);
    // Replace only inside a fresh nested fixture so the tracked fixture is untouched.
    const nested = join(root, "nested");
    cpSync(FIXTURE, nested, { recursive: true });
    const nestedSource = join(nested, "source", "simulation.py");
    mkdirSync(dirname(nestedSource), { recursive: true });
    unlinkSync(nestedSource);
    symlinkSync(outside, nestedSource);
    expect(() => packCapabilityDirectory(nested)).toThrow(/non-symlink/);
  });

  it("configures only by preserving an available definition hash", () => {
    const base = packCapabilityDirectory(FIXTURE);
    const workdir = mkdtempSync(join(tmpdir(), "autosim-capability-configure-"));
    cpSync(FIXTURE, join(workdir, CAPABILITY_DIRECTORY), { recursive: true });
    writeFileSync(join(workdir, "candidate.json"), JSON.stringify({
      schema: "autosim.candidate-choice/v1",
      kind: "configure",
      baseCapabilityHash: base.capabilityHash,
    }));
    expect(resolveCandidateArtifact(workdir, {
      language: "python",
      hasInlineSource: false,
      availableCapabilities: [base],
    })).toMatchObject({
      choice: { kind: "configure", baseCapabilityHash: base.capabilityHash },
      capabilityBundle: { capabilityHash: base.capabilityHash },
    });

    writeFileSync(
      join(workdir, CAPABILITY_DIRECTORY, "source", "simulation.py"),
      readFileSync(join(FIXTURE, "source", "simulation.py"), "utf8") + "\n# source edit\n",
    );
    expect(() => resolveCandidateArtifact(workdir, {
      language: "python",
      hasInlineSource: false,
      availableCapabilities: [base],
    })).toThrow(/configure must preserve/);
  });

  it("requires an explicit parent-linked definition change for a fork", () => {
    const base = packCapabilityDirectory(FIXTURE);
    const workdir = mkdtempSync(join(tmpdir(), "autosim-capability-fork-"));
    const root = join(workdir, CAPABILITY_DIRECTORY);
    cpSync(FIXTURE, root, { recursive: true });
    const manifest = JSON.parse(readFileSync(join(root, "manifest.json"), "utf8"));
    manifest.provenance = {
      origin: "agent_forked",
      source: "fork contract test",
      parentCapabilityHash: base.capabilityHash,
    };
    writeFileSync(join(root, "manifest.json"), JSON.stringify(manifest));
    writeFileSync(join(workdir, "candidate.json"), JSON.stringify({
      schema: "autosim.candidate-choice/v1",
      kind: "fork",
      baseCapabilityHash: base.capabilityHash,
    }));
    const resolved = resolveCandidateArtifact(workdir, {
      language: "python",
      hasInlineSource: false,
      availableCapabilities: [base],
    });
    expect(resolved.choice?.kind).toBe("fork");
    expect(resolved.capabilityBundle?.capabilityHash).not.toBe(base.capabilityHash);
    expect(resolved.capabilityBundle?.manifest.provenance.parentCapabilityHash)
      .toBe(base.capabilityHash);
  });

  it("materializes an immutable inventory without treating it as candidate output", () => {
    const base = packCapabilityDirectory(FIXTURE);
    const workdir = mkdtempSync(join(tmpdir(), "autosim-capability-inventory-"));
    const inventory = writeCapabilityInventory(workdir, [base, base]);
    expect(inventory).toHaveLength(1);
    expect(inventory[0]?.capabilityHash).toBe(base.capabilityHash);
    expect(existsSync(join(
      workdir,
      "available_capabilities",
      base.capabilityHash,
      "source",
      "simulation.py",
    ))).toBe(true);
    expect(statSync(join(
      workdir,
      "available_capabilities",
      base.capabilityHash,
      "manifest.json",
    )).mode & 0o222).toBe(0);
    expect(readCapabilityCandidate(workdir)).toBeNull();
  });
});

/** The importable half of the design: `uses` puts an immutable definition on the candidate's import
 *  path instead of replacing its program. Orthogonal to `kind`, and fail-closed in the same style as
 *  the whole-bundle operations — an unavailable or wrong-language hash never reaches evaluation. */
describe("importable capability uses", () => {
  const base = packCapabilityDirectory(FIXTURE);

  /** An inline candidate workdir: `candidate.json` plus (by default) a simulation source. */
  const inlineWorkdir = (uses: unknown, label: string): string => {
    const workdir = mkdtempSync(join(tmpdir(), `autosim-uses-${label}-`));
    writeFileSync(join(workdir, "candidate.json"), JSON.stringify({
      schema: "autosim.candidate-choice/v1",
      kind: "inline",
      ...(uses === undefined ? {} : { uses }),
    }));
    return workdir;
  };

  it("resolves declared hashes against the surfaced inventory, in declaration order", () => {
    const workdir = inlineWorkdir([base.capabilityHash], "resolve");
    const resolved = resolveCandidateArtifact(workdir, {
      language: "python",
      hasInlineSource: true,
      availableCapabilities: [base],
    });
    expect(resolved.choice?.kind).toBe("inline");
    // The candidate keeps its own program: `uses` imports, it does not replace.
    expect(resolved.capabilityBundle).toBeNull();
    expect(resolved.entrypointSource).toBeNull();
    expect(resolved.usedCapabilities.map((used) => used.capabilityHash))
      .toEqual([base.capabilityHash]);
  });

  it("still requires the inline candidate to emit a simulation source", () => {
    const workdir = inlineWorkdir([base.capabilityHash], "nosource");
    expect(() => resolveCandidateArtifact(workdir, {
      language: "python",
      hasInlineSource: false,
      availableCapabilities: [base],
    })).toThrow(/inline candidate defines no simulation source/);
  });

  it("refuses a hash that is not in the surfaced inventory", () => {
    const workdir = inlineWorkdir(["b".repeat(64)], "unavailable");
    expect(() => resolveCandidateArtifact(workdir, {
      language: "python",
      hasInlineSource: true,
      availableCapabilities: [base],
    })).toThrow(/uses references unavailable capability/);
  });

  it("refuses a used capability whose runtime language is not the run language", () => {
    const workdir = inlineWorkdir([base.capabilityHash], "language");
    expect(() => resolveCandidateArtifact(workdir, {
      language: "julia",
      hasInlineSource: true,
      availableCapabilities: [base],
    })).toThrow(/does not match run language/);
  });

  it("refuses duplicate and malformed hashes at the schema boundary", () => {
    const duplicate = inlineWorkdir([base.capabilityHash, base.capabilityHash], "duplicate");
    expect(() => resolveCandidateArtifact(duplicate, {
      language: "python", hasInlineSource: true, availableCapabilities: [base],
    })).toThrow(/duplicate used capability/);

    const malformed = inlineWorkdir(["not-a-hash"], "malformed");
    expect(() => resolveCandidateArtifact(malformed, {
      language: "python", hasInlineSource: true, availableCapabilities: [base],
    })).toThrow();

    const overCap = inlineWorkdir(
      Array.from({ length: 9 }, (_, i) => String(i).repeat(64)), "overcap",
    );
    expect(() => resolveCandidateArtifact(overCap, {
      language: "python", hasInlineSource: true, availableCapabilities: [base],
    })).toThrow();
  });

  it("is orthogonal to the whole-bundle operations", () => {
    const workdir = mkdtempSync(join(tmpdir(), "autosim-uses-configure-"));
    cpSync(FIXTURE, join(workdir, CAPABILITY_DIRECTORY), { recursive: true });
    writeFileSync(join(workdir, "candidate.json"), JSON.stringify({
      schema: "autosim.candidate-choice/v1",
      kind: "configure",
      baseCapabilityHash: base.capabilityHash,
      uses: [base.capabilityHash],
    }));
    const resolved = resolveCandidateArtifact(workdir, {
      language: "python",
      hasInlineSource: false,
      availableCapabilities: [base],
    });
    expect(resolved.capabilityBundle?.capabilityHash).toBe(base.capabilityHash);
    expect(resolved.usedCapabilities).toHaveLength(1);
  });

  it("stays empty for an ordinary candidate without a capability declaration", () => {
    const workdir = inlineWorkdir(undefined, "absent");
    expect(resolveCandidateArtifact(workdir, {
      language: "python", hasInlineSource: true, availableCapabilities: [base],
    }).usedCapabilities).toEqual([]);
  });
});

/** A capability-search run must not lose a complete inline program because the declaration file is
 *  missing. The agent wrappers stop the provider the instant `simulation.py`/`simulation.jl` appears,
 *  so `candidate.json` is routinely never written even though the program is. Recovery is limited to
 *  the artifact set that admits exactly one reading. */
describe("undeclared candidate artifacts under capability search", () => {
  const base = packCapabilityDirectory(FIXTURE);

  it("reads a bare simulation source as the inline operation it can only be", () => {
    const workdir = mkdtempSync(join(tmpdir(), "autosim-undeclared-inline-"));
    const resolved = resolveCandidateArtifact(workdir, {
      language: "python", hasInlineSource: true, availableCapabilities: [base],
    });
    expect(resolved.choice?.kind).toBe("inline");
    expect(resolved.choiceInferred).toBe(true);
    expect(resolved.capabilityBundle).toBeNull();
    expect(resolved.usedCapabilities).toEqual([]);
  });

  it("marks a declared inline candidate as declared, not inferred", () => {
    const workdir = mkdtempSync(join(tmpdir(), "autosim-declared-inline-"));
    writeFileSync(join(workdir, "candidate.json"), JSON.stringify({
      schema: "autosim.candidate-choice/v1",
      kind: "inline",
    }));
    expect(resolveCandidateArtifact(workdir, {
      language: "python", hasInlineSource: true, availableCapabilities: [base],
    }).choiceInferred).toBe(false);
  });

  it("still refuses an undeclared capability directory, whose operation is ambiguous", () => {
    const workdir = mkdtempSync(join(tmpdir(), "autosim-undeclared-capability-"));
    cpSync(FIXTURE, join(workdir, CAPABILITY_DIRECTORY), { recursive: true });
    expect(() => resolveCandidateArtifact(workdir, {
      language: "python", hasInlineSource: false, availableCapabilities: [base],
    })).toThrow(/capability search requires candidate\.json/);
  });

  it("blames the absent program, not the absent declaration, when nothing was emitted", () => {
    const workdir = mkdtempSync(join(tmpdir(), "autosim-undeclared-empty-"));
    expect(() => resolveCandidateArtifact(workdir, {
      language: "python", hasInlineSource: false, availableCapabilities: [base],
    })).toThrow(/inline candidate defines no simulation source/);
  });

});
