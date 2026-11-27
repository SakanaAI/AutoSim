import { existsSync, lstatSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join, resolve, sep } from "node:path";

import {
  CapabilityInstance,
  CapabilityManifest,
  PackedCapabilityBundle,
  packCapabilityBundle,
} from "../protocol/capabilityProtocol.js";
import {
  CANDIDATE_CHOICE_SCHEMA,
  CandidateArtifactChoice,
} from "../protocol/candidateArtifactProtocol.js";

export const CAPABILITY_DIRECTORY = "capability";
const CAPABILITY_MANIFEST = "manifest.json";
const CAPABILITY_INSTANCE = "instance.json";
const CANDIDATE_CHOICE_FILE = "candidate.json";
const CAPABILITY_INVENTORY_DIRECTORY = "available_capabilities";

function parseJson(path: string): unknown {
  try {
    return JSON.parse(readFileSync(path, "utf8"));
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    throw new Error(`cannot parse ${path}: ${message}`);
  }
}

function sourcePath(root: string, relative: string): string {
  const full = resolve(root, relative);
  const prefix = root.endsWith(sep) ? root : `${root}${sep}`;
  if (!full.startsWith(prefix)) throw new Error(`capability source escapes bundle root: ${relative}`);
  const stat = lstatSync(full);
  if (!stat.isFile() || stat.isSymbolicLink()) {
    throw new Error(`capability source must be a regular non-symlink file: ${relative}`);
  }
  return full;
}

export function packCapabilityDirectory(root: string): PackedCapabilityBundle {
  const resolved = resolve(root);
  const manifest = CapabilityManifest.parse(parseJson(join(resolved, CAPABILITY_MANIFEST)));
  const instance = CapabilityInstance.parse(parseJson(join(resolved, CAPABILITY_INSTANCE)));
  const sources = new Map(
    manifest.sourceFiles.map((relative) => [
      relative,
      readFileSync(sourcePath(resolved, relative)),
    ]),
  );
  return packCapabilityBundle(manifest, instance, sources);
}

/** Parse a capability candidate from an agent workdir. Absence preserves the legacy source-file path. */
export function readCapabilityCandidate(workdir: string): PackedCapabilityBundle | null {
  const root = join(workdir, CAPABILITY_DIRECTORY);
  if (!existsSync(root)) return null;
  const stat = lstatSync(root);
  if (!stat.isDirectory() || stat.isSymbolicLink()) {
    throw new Error(`${CAPABILITY_DIRECTORY} must be a real directory`);
  }
  return packCapabilityDirectory(root);
}

export function readCandidateChoice(workdir: string): CandidateArtifactChoice {
  const path = join(workdir, CANDIDATE_CHOICE_FILE);
  if (!existsSync(path)) {
    throw new Error(`capability search requires ${CANDIDATE_CHOICE_FILE}`);
  }
  return CandidateArtifactChoice.parse(parseJson(path));
}

/**
 * The operation an undeclared artifact set implies.
 *
 * A run must not lose the whole iteration when `candidate.json` is absent although the agent
 * emitted a complete inline program: the agent wrappers stop the provider the
 * instant `simulation.py`/`simulation.jl` appears, so a declaration the agent meant to write beside
 * it never lands. A workdir holding a simulation source and NO `capability/` admits exactly one
 * operation, so reading it as `inline` recovers the program without inventing information — it can
 * never manufacture a capability adoption, only the control operation. Real ambiguity still fails
 * closed: `capability/` with no declaration names neither the operation (configure/fork/author) nor
 * its base capability, and is refused.
 */
function inferredInlineChoice(): CandidateArtifactChoice {
  return CandidateArtifactChoice.parse({ schema: CANDIDATE_CHOICE_SCHEMA, kind: "inline" });
}

interface ResolvedCandidateArtifact {
  choice: CandidateArtifactChoice | null;
  /** True when `choice` was implied by the emitted artifacts rather than read from `candidate.json`,
   *  so declarations can still be counted honestly. */
  choiceInferred: boolean;
  capabilityBundle: PackedCapabilityBundle | null;
  /** Bundle entry-point source used by existing audit/lineage surfaces. */
  entrypointSource: string | null;
  /** Immutable capabilities the candidate declared via `uses`, in declaration order. Their source
   *  roots are materialized read-only onto the child's import path; no entry point is imported. */
  usedCapabilities: PackedCapabilityBundle[];
}

/**
 * Resolve the explicit candidate artifact operation.
 *
 * Reads `candidate.json` when it exists, falls back to the single operation an undeclared artifact
 * set can only be (see `inferredInlineChoice`), and fails closed on ambiguous inline+bundle output.
 */
export function resolveCandidateArtifact(
  workdir: string,
  options: {
    language: string;
    hasInlineSource: boolean;
    availableCapabilities?: readonly PackedCapabilityBundle[];
  },
): ResolvedCandidateArtifact {
  const hasCapabilityDirectory = existsSync(join(workdir, CAPABILITY_DIRECTORY));
  const hasChoice = existsSync(join(workdir, CANDIDATE_CHOICE_FILE));
  // Only an undeclared workdir WITHOUT `capability/` is unambiguous; anything else must declare.
  const choiceInferred = !hasChoice && !hasCapabilityDirectory;
  const choice = choiceInferred ? inferredInlineChoice() : readCandidateChoice(workdir);
  const byHash = new Map(
    (options.availableCapabilities ?? []).map((bundle) => [bundle.capabilityHash, bundle]),
  );
  // `uses` is orthogonal to `kind`, so it is resolved for every operation before the kind-specific
  // rules. Same fail-closed discipline as the whole-bundle path: an unavailable hash or a
  // wrong-language definition is refused before any numerical evaluation.
  const usedCapabilities = (choice.uses ?? []).map((hash) => {
    const bundle = byHash.get(hash);
    if (!bundle) throw new Error(`uses references unavailable capability ${hash}`);
    const usedLanguage = bundle.manifest.runtime.language.toLowerCase();
    if (usedLanguage !== options.language.toLowerCase()) {
      throw new Error(
        `used capability ${hash} runtime language '${usedLanguage}' does not match run language '${options.language}'`,
      );
    }
    return bundle;
  });

  if (choice.kind === "inline") {
    if (hasCapabilityDirectory) {
      throw new Error("inline candidate must not also emit capability/");
    }
    if (!options.hasInlineSource) {
      throw new Error("inline candidate defines no simulation source");
    }
    return {
      choice, choiceInferred, capabilityBundle: null, entrypointSource: null, usedCapabilities,
    };
  }
  if (options.hasInlineSource) {
    throw new Error(`${choice.kind} candidate must not also emit a simulation source`);
  }
  if (!hasCapabilityDirectory) {
    throw new Error(`${choice.kind} candidate requires capability/`);
  }

  const capabilityBundle = readCapabilityCandidate(workdir)!;
  const capabilityLanguage = capabilityBundle.manifest.runtime.language.toLowerCase();
  if (capabilityLanguage !== options.language.toLowerCase()) {
    throw new Error(
      `capability runtime language '${capabilityLanguage}' does not match run language '${options.language}'`,
    );
  }
  if (choice.kind === "author") {
    if (
      capabilityBundle.manifest.provenance.origin !== "agent_authored"
      || capabilityBundle.manifest.provenance.parentCapabilityHash !== null
    ) {
      throw new Error("author capability requires agent_authored origin and no parentCapabilityHash");
    }
  } else {
    const baseHash = choice.baseCapabilityHash!;
    if (!byHash.has(baseHash)) {
      throw new Error(`${choice.kind} references unavailable capability ${baseHash}`);
    }
    if (choice.kind === "configure") {
      if (capabilityBundle.capabilityHash !== baseHash) {
        throw new Error("configure must preserve the base capability definition hash");
      }
    } else {
      if (capabilityBundle.capabilityHash === baseHash) {
        throw new Error("fork must produce a new capability definition hash");
      }
      if (
        capabilityBundle.manifest.provenance.origin !== "agent_forked"
        || capabilityBundle.manifest.provenance.parentCapabilityHash !== baseHash
      ) {
        throw new Error("fork requires agent_forked origin and matching parentCapabilityHash");
      }
    }
  }

  const entrypoint = capabilityBundle.files.find(
    (file) => file.path === capabilityBundle.manifest.runtime.entrypoint,
  );
  return {
    choice,
    choiceInferred,
    capabilityBundle,
    entrypointSource: entrypoint ? Buffer.from(entrypoint.content, "base64").toString("utf8") : null,
    usedCapabilities,
  };
}

/** Materialize immutable KB capabilities as read-only agent inputs for configure/fork operations. */
export function writeCapabilityInventory(
  workdir: string,
  rawBundles: readonly PackedCapabilityBundle[],
): Array<{ capabilityHash: string; instanceHash: string; path: string }> {
  const unique = new Map<string, PackedCapabilityBundle>();
  for (const raw of rawBundles) {
    const bundle = PackedCapabilityBundle.parse(raw);
    if (!unique.has(bundle.capabilityHash)) unique.set(bundle.capabilityHash, bundle);
  }
  const inventory = [];
  for (const bundle of unique.values()) {
    const relativeRoot = `${CAPABILITY_INVENTORY_DIRECTORY}/${bundle.capabilityHash}`;
    const root = join(workdir, relativeRoot);
    mkdirSync(root, { recursive: true });
    writeFileSync(
      join(root, CAPABILITY_MANIFEST),
      JSON.stringify(bundle.manifest, null, 2) + "\n",
      { mode: 0o444 },
    );
    writeFileSync(
      join(root, CAPABILITY_INSTANCE),
      JSON.stringify(bundle.instance, null, 2) + "\n",
      { mode: 0o444 },
    );
    for (const file of bundle.files) {
      const output = join(root, file.path);
      mkdirSync(dirname(output), { recursive: true });
      writeFileSync(output, Buffer.from(file.content, "base64"), { mode: 0o444 });
    }
    inventory.push({
      capabilityHash: bundle.capabilityHash,
      instanceHash: bundle.instanceHash,
      path: relativeRoot,
    });
  }
  return inventory;
}
