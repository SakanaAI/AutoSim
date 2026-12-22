// The viewer server of `autosim viz ui`: what it serves, where it binds, which requests it refuses,
// and when it exports a run again. The export is a stub that writes the data layout of the page.

import { request } from "node:http";
import { mkdirSync, mkdtempSync, readdirSync, readFileSync, realpathSync, rmSync, writeFileSync, utimesSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import { runSignature, startViewerServer, viewerRunDirs, viewerRunKeys, type ViewerServer, type ViewerExport } from "./server.js";

const dirs: string[] = [];
const servers: ViewerServer[] = [];
const tmp = (): string => { const d = realpathSync(mkdtempSync(join(tmpdir(), "viewer-server-"))); dirs.push(d); return d; };

afterEach(async () => {
  for (const s of servers.splice(0)) await s.close();
  for (const d of dirs.splice(0)) rmSync(d, { recursive: true, force: true });
});

const status = (over: Record<string, unknown> = {}): string => JSON.stringify({
  schema: "autosim-run-status/1", status: "running", runId: "r", command: "run", pid: 1,
  startedAt: "2026-12-06T00:00:00.000Z", updatedAt: "2026-12-06T00:00:30.000Z", refreshSeconds: 30,
  datasets: ["wave"], datasetId: "wave", iteration: 1, totalIterations: 2, phase: "writing the candidate model",
  phaseKey: "generation", lastIteration: null, lastError: null, lastFailure: null, recentLines: [], ...over,
});

function makeRun(parent: string, name: string): string {
  const run = join(parent, name);
  mkdirSync(run, { recursive: true });
  writeFileSync(join(run, "kb.sqlite"), "kb");
  writeFileSync(join(run, "run.json"), "{}");
  writeFileSync(join(run, "status.json"), status());
  return run;
}

/** An export stub: one entry per dataset name, a run.json that counts the exports. */
function stubExport(datasets: (runDir: string) => string[] = () => [""]): ViewerExport & { calls: number } {
  const fn = (async ({ runDir, outDir }: { runDir: string; outDir: string }) => {
    fn.calls++;
    const base = runDir.split("/").pop()!;
    const runs = datasets(runDir).map((d) => ({ key: d ? `${base}-${d}` : base, label: d || base }));
    for (const r of runs) {
      mkdirSync(join(outDir, r.key, "rollout"), { recursive: true });
      writeFileSync(join(outDir, r.key, "run.json"), JSON.stringify({ key: r.key, export: fn.calls }));
      writeFileSync(join(outDir, r.key, "rollout", "v1.json"), "0123456789");
    }
    writeFileSync(join(outDir, "runs.json"), JSON.stringify({ runs }));
    return { runs };
  }) as ViewerExport & { calls: number };
  fn.calls = 0;
  return fn;
}

/** A raw request: the path is sent as given, so `..` and encoded separators reach the server. */
function get(port: number, path: string, headers: Record<string, string> = {}, method = "GET"):
  Promise<{ status: number; headers: Record<string, string | string[] | undefined>; body: string }> {
  return new Promise((resolve, reject) => {
    const req = request({ host: "127.0.0.1", port, path, method, headers: { host: `127.0.0.1:${port}`, ...headers } }, (res) => {
      let body = "";
      res.setEncoding("utf8");
      res.on("data", (d) => (body += d));
      res.on("end", () => resolve({ status: res.statusCode ?? 0, headers: res.headers, body }));
    });
    req.on("error", reject);
    req.end();
  });
}

async function serve(runDirs: string[], exportData: ViewerExport, cacheRoot: string): Promise<ViewerServer> {
  const s = await startViewerServer({ runDirs, exportData, cacheRoot, port: 0 });
  servers.push(s);
  return s;
}

let root: string;
let cache: string;
beforeEach(() => { root = tmp(); cache = join(tmp(), "cache"); });

describe("viewer server", () => {
  it("serves the page, its modules and fonts from the viewer directory", async () => {
    const s = await serve([makeRun(root, "first")], stubExport(), cache);
    expect(s.url).toMatch(/^http:\/\/127\.0\.0\.1:\d+\/$/);
    const index = await get(s.port, "/");
    expect(index.status).toBe(200);
    expect(index.headers["content-type"]).toBe("text/html; charset=utf-8");
    expect(index.body).toContain('<script type="module" src="js/app.js"></script>');
    const app = await get(s.port, "/js/app.js");
    expect(app.status).toBe(200);
    expect(app.headers["content-type"]).toBe("text/javascript; charset=utf-8");
    expect((await get(s.port, "/fonts/Lexend-VF.ttf")).headers["content-type"]).toBe("font/ttf");
    expect((await get(s.port, "/vendor/katex/katex.min.css")).status).toBe(200);
    expect((await get(s.port, "/missing.js")).status).toBe(404);
  });

  it("serves tree annotation fixes, auto-copy on completion, and updated agent paste guidance", async () => {
    const s = await serve([makeRun(root, "first")], stubExport(), cache);
    const index = await get(s.port, "/");
    expect(index.body).toContain("Paste it into Sakana Code, Claude, Codex or another coding agent.");
    const tree = await get(s.port, "/js/tree.js");
    expect(tree.body).toContain('state.annotating && e.target instanceof Element && e.target.closest("[data-annot]")');
    expect(tree.body.split("pointermove")[0]).not.toContain("setPointerCapture");
    expect(tree.body).toContain("svg.setPointerCapture?.(e.pointerId)");
    const annotate = await get(s.port, "/js/annotate.js");
    expect(annotate.body).toContain("copyText(markdown())");
    expect(annotate.body).toContain("showCopiedToast(notes.length)");
  });

  it("binds 127.0.0.1 only and refuses requests addressed to another host", async () => {
    const s = await serve([makeRun(root, "first")], stubExport(), cache);
    expect((await get(s.port, "/", { host: `localhost:${s.port}` })).status).toBe(200);
    expect((await get(s.port, "/", { host: "attacker.example" })).status).toBe(403);
    expect((await get(s.port, "/data/runs.json", { host: `attacker.example:${s.port}` })).status).toBe(403);
    expect((await get(s.port, "/", {}, "POST")).status).toBe(405);
    const head = await get(s.port, "/", {}, "HEAD");
    expect(head.status).toBe(200);
    expect(head.body).toBe("");
  });

  it("refuses paths that leave the viewer or the exported data", async () => {
    const run = makeRun(root, "first");
    writeFileSync(join(cache, "..", "secret.txt"), "secret");
    const s = await serve([run], stubExport(), cache);
    expect((await get(s.port, "/data/first/run.json")).status).toBe(200);
    for (const path of [
      "/../package.json", "/js/../../package.json", "/%2e%2e/package.json", "/js/..%2f..%2fpackage.json",
      "/js/%2e%2e%2f%2e%2e%2fpackage.json", "/js/..%5c..%5cpackage.json", "/js/%00app.js", "/%E0%A4%A",
      "/data/first/../../secret.txt", "/data/first/..%2f..%2f..%2fsecret.txt", "/data/first/rollout/..%2f..%2frun.json",
      "/data/first/%2e%2e/%2e%2e/%2e%2e/secret.txt", "/data/..%2f..%2fsecret.txt/run.json",
    ]) {
      const res = await get(s.port, path);
      expect([400, 403, 404], `${path} -> ${res.status}`).toContain(res.status);
      expect(res.body).not.toContain("secret");
      expect(res.body).not.toContain('"@sakana-ai/autosim"');
    }
  });

  it("lists the runs with their directories and serves the exported data and the status file", async () => {
    const run = makeRun(root, "first");
    const exp = stubExport();
    const s = await serve([run], exp, cache);
    const data = await get(s.port, "/data/first/run.json");
    expect(JSON.parse(data.body)).toEqual({ key: "first", export: 1 });
    expect(data.headers.etag).toMatch(/^"[0-9a-f]{20}"$/);
    const runs = JSON.parse((await get(s.port, "/data/runs.json")).body);
    expect(runs.runs).toEqual([{ key: "first", label: "first", runDir: run, dataDir: expect.stringContaining(cache) }]);
    expect(readFileSync(join(runs.runs[0].dataDir, "run.json"), "utf8")).toBe(data.body);
    expect((await get(s.port, "/data/first/rollout/v1.json")).body).toBe("0123456789");
    const st = JSON.parse((await get(s.port, "/data/first/status.json")).body);
    expect(st).toMatchObject({ schema: "autosim-run-status/1", status: "running", phaseKey: "generation" });
    rmSync(join(run, "status.json"));
    expect((await get(s.port, "/data/first/status.json")).body).toBe("null");
    writeFileSync(join(run, "status.json"), JSON.stringify({ schema: "other" }));
    expect((await get(s.port, "/data/first/status.json")).body).toBe("null");
    expect((await get(s.port, "/data/other/run.json")).status).toBe(404);
  });

  it("answers 304 while the run is unchanged and exports again when the run changes", async () => {
    const run = makeRun(root, "first");
    const exp = stubExport();
    const s = await serve([run], exp, cache);
    const first = await get(s.port, "/data/first/run.json");
    const etag = String(first.headers.etag);
    expect((await get(s.port, "/data/first/run.json", { "if-none-match": etag })).status).toBe(304);
    // A heartbeat rewrite of status.json (only updatedAt changes) starts no export.
    writeFileSync(join(run, "status.json"), status({ updatedAt: "2026-12-06T00:01:00.000Z", elapsedSeconds: 60 }));
    expect((await get(s.port, "/data/first/run.json", { "if-none-match": etag })).status).toBe(304);
    expect(exp.calls).toBe(1);
    // A new version in the knowledge base: the request that notices it gets the previous export,
    // marked pending; the next one gets the new export.
    writeFileSync(join(run, "kb.sqlite-wal"), "frames");
    const noticed = await get(s.port, "/data/first/run.json", { "if-none-match": etag });
    expect(noticed.headers["x-viewer-export"]).toBe("pending");
    await s.ensureExported(run);
    const next = await get(s.port, "/data/first/run.json", { "if-none-match": etag });
    expect(next.status).toBe(200);
    expect(JSON.parse(next.body).export).toBe(2);
    expect(next.headers["x-viewer-export"]).toBeUndefined();
    // The run ends: the state in status.json changes, and the data are exported once more.
    writeFileSync(join(run, "status.json"), status({ status: "complete", phase: null, phaseKey: null }));
    await s.ensureExported(run);
    expect(exp.calls).toBe(3);
  });

  it("never writes into the run directory", async () => {
    const run = makeRun(root, "first");
    const before = readdirSync(run).sort();
    const s = await serve([run], stubExport(), cache);
    await get(s.port, "/data/first/run.json");
    await get(s.port, "/data/first/status.json");
    expect(readdirSync(run).sort()).toEqual(before);
  });

  it("uses the export of an earlier server while the run has not changed", async () => {
    const run = makeRun(root, "first");
    const exp = stubExport();
    const a = await serve([run], exp, cache);
    await get(a.port, "/data/first/run.json");
    await a.close();
    const b = await serve([run], exp, cache);
    expect(JSON.parse((await get(b.port, "/data/first/run.json")).body).export).toBe(1);
    expect(exp.calls).toBe(1);
    const t = new Date(Date.now() + 5000);
    utimesSync(join(run, "kb.sqlite"), t, t);
    await b.ensureExported(run);
    expect(exp.calls).toBe(2);
  });

  it("lists one entry per dataset after the export and keeps every key it gave out", async () => {
    const one = makeRun(join(root, "a"), "run");
    const two = makeRun(join(root, "b"), "run");
    const exp = stubExport((dir) => (dir === one ? ["wave", "heat"] : [""]));
    const s = await serve([one, two], exp, cache);
    const keys = async (): Promise<string[]> => JSON.parse((await get(s.port, "/data/runs.json")).body).runs.map((r: { key: string }) => r.key);
    expect(await keys()).toEqual(["run", "run-2"]);
    // The run's first dataset takes over the key of the run directory.
    expect(JSON.parse((await get(s.port, "/data/run/run.json")).body).key).toBe("run-wave");
    expect(await keys()).toEqual(["run", "run-heat", "run-2"]);
    expect(JSON.parse((await get(s.port, "/data/run-heat/run.json")).body).key).toBe("run-heat");
    expect(JSON.parse((await get(s.port, "/data/run-2/run.json")).body).key).toBe("run");
    expect(await keys()).toEqual(["run", "run-heat", "run-2"]);
    const listed = JSON.parse((await get(s.port, "/data/runs.json")).body).runs;
    expect(listed[1]).toMatchObject({ label: "heat", runDir: one, dataDir: expect.stringMatching(/data\/run-heat$/) });
  });

  it("reports a failed export with its message and exports again once the run changes", async () => {
    const run = makeRun(root, "first");
    let fail = true;
    const ok = stubExport();
    const s = await serve([run], async (a) => { if (fail) throw new Error("no kb tables"); return ok(a); }, cache);
    const res = await get(s.port, "/data/first/run.json");
    expect(res.status).toBe(500);
    expect(res.body).toContain("no kb tables");
    fail = false;
    expect((await get(s.port, "/data/first/run.json")).status).toBe(500);   // same run state: not repeated
    writeFileSync(join(run, "trace.jsonl"), "{}\n");
    expect((await get(s.port, "/data/first/run.json")).status).toBe(200);
  });

  it("serves byte ranges of exported files (video seeking)", async () => {
    const s = await serve([makeRun(root, "first")], stubExport(), cache);
    await get(s.port, "/data/first/run.json");
    const part = await get(s.port, "/data/first/rollout/v1.json", { range: "bytes=2-5" });
    expect(part.status).toBe(206);
    expect(part.body).toBe("2345");
    expect(part.headers["content-range"]).toBe("bytes 2-5/10");
    expect((await get(s.port, "/data/first/rollout/v1.json", { range: "bytes=20-30" })).status).toBe(416);
  });
});

describe("viewer run directories", () => {
  it("takes run directories, kb.sqlite paths and parents of run directories", () => {
    const parent = tmp();
    const a = makeRun(parent, "b-run");
    const b = makeRun(parent, "a-run");
    mkdirSync(join(parent, "notes"));
    expect(viewerRunDirs([a])).toEqual([a]);
    expect(viewerRunDirs([join(a, "kb.sqlite")])).toEqual([a]);
    expect(viewerRunDirs([parent])).toEqual([b, a]);
    expect(() => viewerRunDirs([join(parent, "notes")])).toThrow(/not a run directory/);
    expect(() => viewerRunDirs([join(parent, "missing")])).toThrow(/path not found/);
    expect(() => viewerRunDirs([])).toThrow(/at least one run directory/);
  });

  it("keys the picker by directory name, unique", () => {
    expect(viewerRunKeys(["/x/first", "/y/first", "/z/my run"])).toEqual(["first", "first-2", "my-run"]);
  });

  it("changes the signature with the knowledge base and the run state, not with a status heartbeat", () => {
    const run = makeRun(tmp(), "first");
    const sig = runSignature(run);
    writeFileSync(join(run, "status.json"), status({ updatedAt: "2026-12-06T00:05:00.000Z", recentLines: ["x"] }));
    expect(runSignature(run)).toBe(sig);
    writeFileSync(join(run, "status.json"), status({ status: "error", lastError: { at: "2026-12-06T00:06:00.000Z" } }));
    expect(runSignature(run)).not.toBe(sig);
    const sig2 = runSignature(run);
    mkdirSync(join(run, "analysis-content", "mappings"), { recursive: true });
    writeFileSync(join(run, "analysis-content", "mappings", "wave-v1.json"), "{}");
    expect(runSignature(run)).not.toBe(sig2);
  });
});
