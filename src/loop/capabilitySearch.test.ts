import { describe, expect, it } from "vitest";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import type { AnalysisContext, AnalysisMethod } from "../analysis/method.js";
import { packCapabilityDirectory } from "../analysis/capabilityBundle.js";
import type { EvalClient } from "../eval/client.js";
import { KB } from "../kb/store.js";
import {
  packCapabilityBundle,
  type PackedCapabilityBundle,
} from "../protocol/capabilityProtocol.js";
import { EvalResponse, type EvalRequest } from "../protocol/evalProtocol.js";
import { runIteration } from "./discovery.js";
import type { TraceEvent } from "./types.js";

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "..", "..");
const FIXTURE = resolve(ROOT, "src", "fixtures", "capabilities", "rotation_python");
const FIXTURE_BUNDLE = packCapabilityDirectory(FIXTURE);
const ENTRYPOINT_SOURCE = Buffer.from(
  FIXTURE_BUNDLE.files.find(
    (file) => file.path === FIXTURE_BUNDLE.manifest.runtime.entrypoint,
  )!.content,
  "base64",
).toString("utf8");

const DOMAINS = [
  { id: "tensor_ds", staticFieldNames: [] },
  {
    id: "maze_ds",
    staticFieldNames: ["density", "speed_of_sound"],
  },
] as const;

function authoredCapability(datasetId: string): PackedCapabilityBundle {
  return packCapabilityBundle(
    {
      ...FIXTURE_BUNDLE.manifest,
      id: `${datasetId.replaceAll("_", "-")}-test-solver`,
      provenance: {
        origin: "agent_authored",
        source: `hermetic ${datasetId} capability-search test`,
        parentCapabilityHash: null,
      },
    },
    FIXTURE_BUNDLE.instance,
    new Map(FIXTURE_BUNDLE.files.map((file) => [
      file.path,
      Buffer.from(file.content, "base64"),
    ])),
  );
}

function configuredCapability(base: PackedCapabilityBundle): PackedCapabilityBundle {
  return packCapabilityBundle(
    base.manifest,
    {
      ...base.instance,
      parameters: { ...base.instance.parameters, quarter_turns_per_step: 2 },
    },
    new Map(base.files.map((file) => [
      file.path,
      Buffer.from(file.content, "base64"),
    ])),
  );
}

function acceptingEval(requests: EvalRequest[]): EvalClient {
  return {
    async evaluate(request) {
      requests.push(request);
      return EvalResponse.parse({
        ran: true,
        shapeOk: true,
        finite: true,
        valRmse: 0.01,
        rolloutHorizon: 4,
        staticContextDelivery: request.exposeStaticFields ? "passed" : "absent",
      });
    },
  };
}

async function runTreatment(datasetId: string, staticFieldNames: readonly string[]) {
  const kb = new KB(":memory:");
  kb.addDataset({
    id: datasetId,
    description: `synthetic ${datasetId}`,
    staticFieldNames: [...staticFieldNames],
  });
  const requests: EvalRequest[] = [];
  const contexts: AnalysisContext[] = [];
  const traces: TraceEvent[] = [];
  const authored = authoredCapability(datasetId);
  const configured = configuredCapability(authored);
  const method: AnalysisMethod = {
    name: "capability-treatment",
    async run(ctx) {
      contexts.push(ctx);
      if (contexts.length === 1) {
        return {
          candidate: {
            tags: ["capability"],
            runCode: ENTRYPOINT_SOURCE,
            language: "python",
            capabilityBundle: authored,
            artifactChoice: {
              schema: "autosim.candidate-choice/v1",
              kind: "author",
            },
          },
          comparedSimulationIds: [],
          findings: "authored reusable solver",
          parents: [],
        };
      }
      return {
        candidate: {
          tags: ["capability"],
          runCode: ENTRYPOINT_SOURCE,
          language: "python",
          capabilityBundle: configured,
          artifactChoice: {
            schema: "autosim.candidate-choice/v1",
            kind: "configure",
            baseCapabilityHash: authored.capabilityHash,
          },
        },
        comparedSimulationIds: [],
        findings: "configured existing solver",
        parents: [],
      };
    },
  };
  for (let iteration = 0; iteration < 2; iteration += 1) {
    const log = await runIteration({ kb, evalClient: acceptingEval(requests), method }, {
      datasetId,
      agent: "fixture",
      modelLang: "python",
      iteration,
      emitTrace: (event) => traces.push(event),
    });
    expect(log.admitted).toBe(true);
  }
  return { kb, requests, contexts, traces, authored, configured };
}

/** The shelf is scoped to the dataset of the iteration and to the run's language. */
describe("capability shelf scope", () => {
  const inlineMethod = (
    contexts: AnalysisContext[],
    bundle: PackedCapabilityBundle | null,
  ): AnalysisMethod => ({
    name: "shelf-probe",
    async run(ctx) {
      contexts.push(ctx);
      return {
        candidate: bundle
          ? {
              tags: ["capability"], runCode: ENTRYPOINT_SOURCE, language: "python",
              capabilityBundle: bundle,
              artifactChoice: { schema: "autosim.candidate-choice/v1", kind: "author" as const },
            }
          : {
              tags: ["inline"], runCode: "def rollout(w, s, dt, n):\n    return w[-1:]\n",
              language: "python",
              artifactChoice: { schema: "autosim.candidate-choice/v1", kind: "inline" as const },
            },
        comparedSimulationIds: [], findings: "shelf probe", parents: [], 
      };
    },
  });

  /** Author a capability on `tensor_ds`, then take one iteration on a SECOND dataset. */
  async function shelfOnSecondDataset() {
    const kb = new KB(":memory:");
    kb.addDataset({ id: "tensor_ds", description: "prior" });
    kb.addDataset({ id: "maze_ds", description: "probe" });
    const requests: EvalRequest[] = [];
    const priorContexts: AnalysisContext[] = [];
    await runIteration(
      { kb, evalClient: acceptingEval(requests), method: inlineMethod(priorContexts, authoredCapability("tensor_ds")) },
      {
        datasetId: "tensor_ds", agent: "fixture", modelLang: "python",
        iteration: 0,
      },
    );
    const probeContexts: AnalysisContext[] = [];
    await runIteration(
      { kb, evalClient: acceptingEval(requests), method: inlineMethod(probeContexts, null) },
      {
        datasetId: "maze_ds", agent: "fixture", modelLang: "python",
        iteration: 1,
      },
    );
    return { kb, shelf: probeContexts[0]?.availableCapabilities ?? [] };
  }

  // The run's LANGUAGE scopes the shelf. A python capability handed to a julia run is not a weaker
  // option — the child hard-refuses it at preflight
  // (`capability runtime language 'python' != request language 'julia'`), so the attempt is lost
  // before any numerical work.
  it("never shows a julia run a python capability", async () => {
    const kb = new KB(":memory:");
    kb.addDataset({ id: "tensor_ds", description: "prior" });
    const requests: EvalRequest[] = [];
    const priorContexts: AnalysisContext[] = [];
    await runIteration(
      { kb, evalClient: acceptingEval(requests), method: inlineMethod(priorContexts, authoredCapability("tensor_ds")) },
      {
        datasetId: "tensor_ds", agent: "fixture", modelLang: "python",
        iteration: 0,
      },
    );
    try {
      // A python run on the same KB still sees it — the control that keeps this a LANGUAGE filter
      // and not an accidental emptying of the shelf.
      const py: AnalysisContext[] = [];
      await runIteration(
        { kb, evalClient: acceptingEval(requests), method: inlineMethod(py, null) },
        {
          datasetId: "tensor_ds", agent: "fixture", modelLang: "python",
          iteration: 1,
        },
      );
      expect(py[0]?.availableCapabilities ?? []).toHaveLength(1);

      const jl: AnalysisContext[] = [];
      await runIteration(
        { kb, evalClient: acceptingEval(requests), method: inlineMethod(jl, null) },
        {
          datasetId: "tensor_ds", agent: "fixture",
          iteration: 2, modelLang: "julia",
        },
      );
      expect(jl[0]?.availableCapabilities ?? []).toEqual([]);
    } finally {
      kb.close();
    }
  });

  it("hides another dataset's capability", async () => {
    const { kb, shelf } = await shelfOnSecondDataset();
    try {
      expect(shelf).toEqual([]);
    } finally {
      kb.close();
    }
  });

  it("counts implementers and importers, and caps the shelf", () => {
    const kb = new KB(":memory:");
    kb.addDataset({ id: "tensor_ds", description: "d" });
    kb.addDataset({ id: "maze_ds", description: "d" });
    const authored = authoredCapability("tensor_ds");
    try {
      kb.addSimulation({
        id: "tensor_ds-s001", datasetId: "tensor_ds", runCode: ENTRYPOINT_SOURCE,
        capabilityBundle: authored, implementationKind: "author", mcTier: "execution",
      });
      kb.addSimulation({
        id: "maze_ds-s001", datasetId: "maze_ds",
        runCode: "import x", capabilityUses: [authored], mcTier: "execution",
      });
      const wide = kb.listCapabilityShelf();
      expect(wide).toHaveLength(1);
      expect(wide[0]?.useCount).toBe(2);            // one implementer + one importer
      expect(wide[0]?.originDatasetId).toBe("tensor_ds");
      // Dataset scope keeps a definition that the dataset itself has used — including by import.
      expect(kb.listCapabilityShelf({ datasetId: "maze_ds" })).toHaveLength(1);
      expect(kb.listCapabilityShelf({ datasetId: "rotation" })).toEqual([]);
      expect(kb.listCapabilityShelf({ limit: 0 })).toEqual([]);
    } finally {
      kb.close();
    }
  });
});

/** Availability and order are the capability's OWN state, decoupled from the owning simulation. */
describe("capability shelf availability and ranking", () => {
  /** N distinct definitions, differing only by manifest id (so each gets its own hash). */
  const definitions = (n: number): PackedCapabilityBundle[] =>
    Array.from({ length: n }, (_, i) => packCapabilityBundle(
      { ...FIXTURE_BUNDLE.manifest, id: `shelf-solver-${i}` },
      FIXTURE_BUNDLE.instance,
      new Map(FIXTURE_BUNDLE.files.map((file) => [
        file.path, Buffer.from(file.content, "base64"),
      ])),
    ));

  const seed = (kb: KB, bundles: PackedCapabilityBundle[]): void => {
    kb.addDataset({ id: "tensor_ds", description: "d" });
    bundles.forEach((bundle, i) => kb.addSimulation({
      id: `tensor_ds-s${String(i + 1).padStart(3, "0")}`,
      datasetId: "tensor_ds", runCode: ENTRYPOINT_SOURCE,
      capabilityBundle: bundle, implementationKind: "author", mcTier: "execution",
      // Explicit, increasing: real iterations are minutes apart, but a test writes them inside one
      // millisecond, which would leave the recency tiebreak resolving on hash order instead.
      createdAt: `2026-07-24T00:${String(i).padStart(2, "0")}:00.000Z`,
    }));
  };

  // A julia run shown a python capability loses the attempt at PREFLIGHT, before any numerical work:
  // `simulation_runner.py` raises `capability runtime language 'python' != request language 'julia'`
  // (and `capability_bundle.py` does the same for `uses`). The shelf is capped at 8 and ranked purely
  // by reuse evidence, and the KB is carried across runs and datasets by design — so in a
  // python-majority KB an unfiltered shelf could hand a julia run 8/8 definitions that can only fail.
  // Ranking cannot fix this: the off-language rows are not worse options, they are non-options.
  it("filters the shelf by the run's runtime language, keeping the ranking within it", () => {
    const kb = new KB(":memory:");
    // Same fixture files; only `runtime.language` differs, which is exactly the field the child
    // compares. Interleaved so a passing test cannot be explained by insertion order.
    const bundles = Array.from({ length: 6 }, (_, i) => packCapabilityBundle(
      {
        ...FIXTURE_BUNDLE.manifest,
        id: `shelf-solver-${i}`,
        runtime: { ...FIXTURE_BUNDLE.manifest.runtime, language: i % 2 === 0 ? "python" : "julia" },
      },
      FIXTURE_BUNDLE.instance,
      new Map(FIXTURE_BUNDLE.files.map((file) => [file.path, Buffer.from(file.content, "base64")])),
    ));
    try {
      seed(kb, bundles);
      const julia = bundles.filter((_, i) => i % 2 === 1).map((b) => b.capabilityHash);
      const python = bundles.filter((_, i) => i % 2 === 0).map((b) => b.capabilityHash);

      const juliaShelf = kb.listCapabilityShelf({ language: "julia" }).map((e) => e.bundle.capabilityHash);
      expect(new Set(juliaShelf)).toEqual(new Set(julia));
      expect(juliaShelf.some((h) => python.includes(h))).toBe(false);

      const pythonShelf = kb.listCapabilityShelf({ language: "python" }).map((e) => e.bundle.capabilityHash);
      expect(new Set(pythonShelf)).toEqual(new Set(python));

      // Within a language the reuse ranking is unchanged (all equal use, so newest-first).
      expect(juliaShelf[0]).toBe(bundles[5]!.capabilityHash);
      // Omitting the option keeps every language — `autosim inspect` reports the KB, not one run's view.
      expect(kb.listCapabilityShelf()).toHaveLength(6);
      // Dataset scope and language scope compose.
      expect(kb.listCapabilityShelf({ datasetId: "tensor_ds", language: "julia" })).toHaveLength(3);
      expect(kb.listCapabilityShelf({ datasetId: "rotation", language: "julia" })).toEqual([]);
    } finally {
      kb.close();
    }
  });

  it("ranks by reuse evidence, so a late capability is reachable past the cap", () => {
    const kb = new KB(":memory:");
    const bundles = definitions(10);
    try {
      seed(kb, bundles);
      const newest = bundles[9]!;
      // Import the NEWEST definition twice. Under the old createdAt-ascending order + cap of 8 it
      // was unreachable forever, no matter how much it was used.
      for (const i of [1, 2]) {
        kb.addSimulation({
          id: `tensor_ds-i${i}`, datasetId: "tensor_ds", runCode: "import x",
          capabilityUses: [newest], mcTier: "execution",
          createdAt: `2026-07-24T01:0${i}:00.000Z`,
        });
      }
      const shelf = kb.listCapabilityShelf({ datasetId: "tensor_ds" });
      expect(shelf).toHaveLength(8);                       // the cap still holds
      expect(shelf[0]?.bundle.capabilityHash).toBe(newest.capabilityHash);
      expect(shelf[0]?.useCount).toBe(3);                  // one implementer + two importers
      // Every other definition has exactly one use, so the tiebreak is newest-first.
      expect(shelf.slice(1).every((entry) => entry.useCount === 1)).toBe(true);
      expect(shelf[1]?.bundle.capabilityHash).toBe(bundles[8]!.capabilityHash);
      expect(shelf.at(-1)?.bundle.capabilityHash).toBe(bundles[2]!.capabilityHash);
    } finally {
      kb.close();
    }
  });
});

describe("importable capability uses (the utils/-shelf mode)", () => {
  const INLINE_SOURCE =
    "from source.simulation import rollout as spin\n" +
    "def rollout(initial_window, scalars, dt, n_steps):\n" +
    "    return spin(initial_window, scalars, dt, n_steps)\n";

  it("carries the used hashes from inventory through eval, trace and the KB row", async () => {
    const kb = new KB(":memory:");
    const datasetId = "tensor_ds";
    kb.addDataset({ id: datasetId, description: "synthetic uses fixture" });
    const requests: EvalRequest[] = [];
    const contexts: AnalysisContext[] = [];
    const traces: TraceEvent[] = [];
    const authored = authoredCapability(datasetId);
    const method: AnalysisMethod = {
      name: "capability-uses",
      async run(ctx) {
        contexts.push(ctx);
        // Iteration 1 authors the shared utility; iteration 2 stays INLINE and imports it.
        if (contexts.length === 1) {
          return {
            candidate: {
              tags: ["capability"], runCode: ENTRYPOINT_SOURCE, language: "python",
              capabilityBundle: authored,
              artifactChoice: { schema: "autosim.candidate-choice/v1", kind: "author" },
            },
            comparedSimulationIds: [], findings: "authored reusable solver",
            parents: [], 
          };
        }
        return {
          candidate: {
            tags: ["inline"], runCode: INLINE_SOURCE, language: "python",
            usedCapabilities: (ctx.availableCapabilities ?? []).map((entry) => entry.bundle),
            artifactChoice: {
              schema: "autosim.candidate-choice/v1",
              kind: "inline",
              uses: (ctx.availableCapabilities ?? []).map((entry) => entry.bundle.capabilityHash),
            },
          },
          comparedSimulationIds: [], findings: "imported the shared solver",
          parents: [], 
        };
      },
    };
    try {
      for (let iteration = 0; iteration < 2; iteration += 1) {
        const log = await runIteration({ kb, evalClient: acceptingEval(requests), method }, {
          datasetId, agent: "fixture", modelLang: "python",
          iteration, emitTrace: (event) => traces.push(event),
        });
        expect(log.admitted).toBe(true);
      }

      // The importing candidate is NOT a capability candidate: it keeps its own program.
      expect(requests[1]?.capabilityBundle).toBeUndefined();
      expect(requests[1]?.runCode).toBe(INLINE_SOURCE);
      expect(requests[1]?.usedCapabilities?.map((used) => used.capabilityHash))
        .toEqual([authored.capabilityHash]);
      // …and the whole bundle travels, not just the hash: the child materializes and re-verifies it.
      expect(requests[1]?.usedCapabilities?.[0]?.files?.length)
        .toBe(authored.files.length);
      expect(requests[0]?.usedCapabilities).toEqual([]);

      expect(traces[1]?.candidate.implementationKind).toBe("inline");
      expect(traces[1]?.candidate.capabilityUses).toEqual([authored.capabilityHash]);
      expect(traces[0]?.candidate.capabilityUses).toBeUndefined();

      const simulations = kb.listSimulations({ datasetId });
      expect(simulations[1]?.implementationKind).toBe("inline");
      expect(simulations[1]?.capabilityBundle).toBeNull();
      expect(simulations[1]?.capabilityUses.map((used) => used.capabilityHash))
        .toEqual([authored.capabilityHash]);
      // Round-tripped from the normalized capability tables, byte-for-byte — a later re-evaluation
      // (confirm-seeds, held-out test, kb filter) reconstructs the exact same import path.
      expect(simulations[1]?.capabilityUses[0]).toEqual(authored);
      expect(simulations[0]?.capabilityUses).toEqual([]);
    } finally {
      kb.close();
    }
  });

  it("stores an imported definition independently of the importing simulation", async () => {
    const kb = new KB(":memory:");
    const datasetId = "tensor_ds";
    kb.addDataset({ id: datasetId, description: "synthetic uses fixture" });
    const authored = authoredCapability(datasetId);
    try {
      // No owning simulation for the definition at all: the import alone makes it durable, which is
      // what lets the shelf outlive whichever simulation happened to introduce it.
      kb.addSimulation({
        id: `${datasetId}-s001`, datasetId, runCode: INLINE_SOURCE,
        capabilityUses: [authored], mcTier: "execution",
      });
      expect(kb.listCapabilityBundles().map((bundle) => bundle.capabilityHash))
        .toEqual([authored.capabilityHash]);
      expect(kb.capabilityBundleForDefinition(authored.capabilityHash)).toEqual(authored);
      expect(kb.capabilityBundleForDefinition("f".repeat(64))).toBeNull();
    } finally {
      kb.close();
    }
  });
});

describe.each(DOMAINS)("optional capability search: $id", ({ id, staticFieldNames }) => {
  it("treatment authors once, then configures the immutable definition from KB inventory", async () => {
    const { kb, requests, contexts, traces, authored, configured } =
      await runTreatment(id, staticFieldNames);
    try {
      expect(contexts[0]?.availableCapabilities).toEqual([]);
      expect(contexts[1]?.availableCapabilities).toHaveLength(1);
      expect(contexts[1]?.availableCapabilities?.[0]?.bundle.capabilityHash)
        .toBe(authored.capabilityHash);
      expect(contexts[1]?.staticFieldNames).toEqual([...staticFieldNames]);
      expect(contexts[1]?.staticFieldsEnabled).toBe(staticFieldNames.length > 0);

      expect(requests.map((request) => request.capabilityBundle?.instanceHash))
        .toEqual([authored.instanceHash, configured.instanceHash]);
      expect(requests.every(
        (request) => request.capabilityBundle?.capabilityHash === authored.capabilityHash,
      )).toBe(true);
      expect(traces.map((trace) => trace.candidate.implementationKind))
        .toEqual(["author", "configure"]);
      expect(traces[1]?.candidate.capabilityBaseHash).toBe(authored.capabilityHash);
      expect(traces[1]?.context.surfaced.capabilityHashes).toEqual([authored.capabilityHash]);

      const simulations = kb.listSimulations({ datasetId: id });
      expect(simulations.map((simulation) => simulation.implementationKind))
        .toEqual(["author", "configure"]);
      expect(simulations[1]?.baseCapabilityHash).toBe(authored.capabilityHash);
      expect(kb.listCapabilityBundles()).toHaveLength(2);
      expect(new Set(
        kb.listCapabilityBundles().map((bundle) => bundle.capabilityHash),
      ).size).toBe(1);
    } finally {
      kb.close();
    }
  });

});
