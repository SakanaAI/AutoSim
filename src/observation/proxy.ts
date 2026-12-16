// The observation proxy: an agent's own `autosim observe` call answered by the control plane outside
// the agent's namespace.
//
// Inside the agent's bubblewrap namespace the dataset roots are empty, so the observation tools (which
// execute the dataset's access code) cannot read the data there. For an agent call with observation
// tools, the control plane creates a request directory in the agent's working directory, exports it
// as `AUTOSIM_INTERNAL_OBSERVE_PROXY`, and watches it while the call runs. The `autosim observe` command inside
// the namespace then writes `req-<id>.json` ({tool, datasetId, options}) and waits for
// `resp-<id>.json`. The control plane validates the request against the call (the tool, the call's
// own dataset, bounded options, a stored program of that dataset for `residual`), builds the
// observation request from its own KB record (never from the agent's request: no access code or
// program source crosses), runs the tool with the trusted data plane on the training split only,
// and writes the response. Validation and test data are never loaded for a response: the tools run
// with `scope: "train"`.

import { randomUUID } from "node:crypto";
import { existsSync, mkdirSync, readdirSync, readFileSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";

import { KB } from "../kb/store.js";
import type { ObservationClient } from "./client.js";
import { computeObservationProfile, computeOperatorSymbol, computePredictObservation } from "./profile.js";
import { SubprocessObservationClient } from "./subprocess.js";
import { NonlinearitySpec, OperatorReduction, ReactionBasisSpec } from "../protocol/observationProtocol.js";

export const OBSERVE_PROXY_ENV = "AUTOSIM_INTERNAL_OBSERVE_PROXY";
/** Off until the exchange is hardened (responses in a directory the agent cannot write, request
 *  files checked with lstat, size and count limits): an agent can replace a name in its own working
 *  directory by a symbolic link, and the control plane must never write through one. */
export const DEFAULT_OBSERVE_PROXY: "auto" | "on" | "off" = "off";
export const OBSERVE_PROXY_DIR = ".observe";
const TOOLS = ["profile", "operator", "binned", "residual"] as const;
type Tool = typeof TOOLS[number];

interface ObserveProxyRequest {
  tool: Tool;
  datasetId: string;
  options: Record<string, unknown>;
}

const failed = (datasetId: string, tool: string, reason: string) => ({
  protocol: "autosim.observation/v1", status: "failed", datasetId, toolName: tool, toolVersion: "proxy/1",
  scope: "train", parameters: {}, measurements: {}, summary: reason,
  applicability: { status: "invalid", reason }, artifactRefs: [], provenance: { via: "observation proxy" },
});

const intIn = (v: unknown, lo: number, hi: number): number | undefined =>
  typeof v === "number" && Number.isInteger(v) && v >= lo && v <= hi ? v : undefined;

/** Answer one request for the call's dataset with the trusted data plane. Never throws. */
export async function answerObserveRequest(
  req: unknown, call: { datasetId: string; kbPath: string }, client: ObservationClient = new SubprocessObservationClient(),
): Promise<unknown> {
  const r = (req ?? {}) as Partial<ObserveProxyRequest>;
  const tool = String(r.tool ?? "");
  if (!(TOOLS as readonly string[]).includes(tool)) return failed(call.datasetId, tool, `observation proxy: unknown tool '${tool}'`);
  if (r.datasetId !== call.datasetId) {
    return failed(call.datasetId, tool, "observation proxy: only this call's dataset can be observed");
  }
  const o = (r.options && typeof r.options === "object" ? r.options : {}) as Record<string, unknown>;
  const kb = new KB(call.kbPath);
  let dataset;
  let program: { simulationId: string; runCode: string; language: string } | undefined;
  try {
    dataset = kb.getDataset(call.datasetId);
    if (tool === "residual") {
      const sim = typeof o.simulation === "string" ? kb.getSimulation(o.simulation) : null;
      if (!sim || sim.datasetId !== call.datasetId) {
        return failed(call.datasetId, tool, `observation proxy: '${String(o.simulation)}' is not a program of this dataset`);
      }
      program = { simulationId: sim.id, runCode: sim.runCode, language: sim.language ?? "python" };
    }
  } finally {
    kb.close();
  }
  if (!dataset || !dataset.accessCode.trim()) return failed(call.datasetId, tool, "observation proxy: dataset has no access code");
  const predict = dataset.protocol?.kind === "predict";
  if ((tool === "operator" && predict) || ((tool === "binned" || tool === "residual") && !predict)) {
    return failed(call.datasetId, tool, `observation proxy: '${tool}' does not apply to this problem`);
  }
  try {
    if (tool === "profile") {
      return await computeObservationProfile(client, dataset, {
        maxSamples: intIn(o.maxSamples, 1, 16), maxFrames: intIn(o.maxFrames, 2, 64),
      });
    }
    if (tool === "operator") {
      const reduction = OperatorReduction.safeParse(o.reduction ?? "radial");
      if (!reduction.success) return failed(call.datasetId, tool, "observation proxy: reduction must be radial, map2d or both");
      const nl = o.nonlinearity === undefined ? undefined : NonlinearitySpec.safeParse(o.nonlinearity);
      if (nl && !nl.success) return failed(call.datasetId, tool, `observation proxy: nonlinearity is malformed: ${nl.error.message}`);
      const rb = o.reactionBasis === undefined ? undefined : ReactionBasisSpec.safeParse(o.reactionBasis);
      if (rb && !rb.success) return failed(call.datasetId, tool, `observation proxy: reaction basis is malformed: ${rb.error.message}`);
      return await computeOperatorSymbol(client, dataset, {
        maxSamples: intIn(o.maxSamples, 1, 8), maxFrames: intIn(o.maxFrames, 2, 64), reduction: reduction.data,
        ...(nl?.success ? { nonlinearity: nl.data } : {}), ...(rb?.success ? { reactionBasis: rb.data } : {}),
      });
    }
    const inputs = dataset.protocol?.kind === "predict" ? dataset.protocol.inputs : [];
    if (o.input !== undefined && !inputs.includes(String(o.input))) {
      return failed(call.datasetId, tool, `observation proxy: '${String(o.input)}' is not an input of this problem`);
    }
    return await computePredictObservation(client, dataset, tool as "binned" | "residual", {
      ...(o.input !== undefined ? { input: String(o.input) } : {}),
      ...(intIn(o.component, 0, 1_000_000) !== undefined ? { component: o.component as number } : {}),
      ...(intIn(o.bins, 2, 16) !== undefined ? { bins: o.bins as number } : {}),
      ...(program ? { program } : {}),
    });
  } catch (e) {
    return failed(call.datasetId, tool, `observation proxy: ${(e as Error).message}`);
  }
}

/** The server side for one agent call: watches `dir` and answers each request once. */
export function startObserveProxy(o: {
  dir: string; datasetId: string; kbPath: string; client?: ObservationClient;
  onRequest?: (tool: string, ok: boolean) => void; pollMs?: number;
}): { stop(): Promise<void> } {
  mkdirSync(o.dir, { recursive: true });
  const seen = new Set<string>();
  let chain: Promise<void> = Promise.resolve();
  const poll = () => {
    let names: string[] = [];
    try { names = readdirSync(o.dir); } catch { return; }
    for (const name of names) {
      const m = /^req-([0-9a-f-]{36})\.json$/.exec(name);
      if (!m || seen.has(m[1]!)) continue;
      seen.add(m[1]!);
      const id = m[1]!;
      chain = chain.then(async () => {
        let req: unknown = null;
        try { req = JSON.parse(readFileSync(join(o.dir, name), "utf8")); } catch { req = null; }
        const resp = await answerObserveRequest(req, { datasetId: o.datasetId, kbPath: o.kbPath }, o.client);
        const tmp = join(o.dir, `.resp-${id}.json`);
        writeFileSync(tmp, JSON.stringify(resp));
        renameSync(tmp, join(o.dir, `resp-${id}.json`));
        o.onRequest?.(String((req as { tool?: unknown } | null)?.tool ?? "?"), (resp as { status?: string }).status === "complete");
      });
    }
  };
  const timer = setInterval(poll, o.pollMs ?? 200);
  return {
    async stop() {
      clearInterval(timer);
      poll();
      await chain;
    },
  };
}

/** The client side, inside the agent's namespace: send one request and wait for its response. */
export async function proxyObserve(
  dir: string, tool: Tool, datasetId: string, options: Record<string, unknown>,
  timeoutMs = 600_000,
): Promise<unknown> {
  const id = randomUUID();
  const tmp = join(dir, `.req-${id}.json`);
  writeFileSync(tmp, JSON.stringify({ tool, datasetId, options } satisfies ObserveProxyRequest));
  renameSync(tmp, join(dir, `req-${id}.json`));
  const resp = join(dir, `resp-${id}.json`);
  const t0 = Date.now();
  while (Date.now() - t0 < timeoutMs) {
    if (existsSync(resp)) {
      const out = JSON.parse(readFileSync(resp, "utf8"));
      rmSync(resp, { force: true });
      return out;
    }
    await new Promise((res) => setTimeout(res, 200));
  }
  throw new Error(`observe ${tool}: no answer from the observation proxy within ${timeoutMs} ms`);
}
