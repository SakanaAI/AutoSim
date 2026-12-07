// The local HTTP server of `autosim viz ui`: the viewer page (`viewer/` of the package) and the data
// of one or more run directories.
//
// The server binds 127.0.0.1 only and answers only requests addressed to that host or `localhost`,
// so neither another machine nor a web page that rebinds a domain name to 127.0.0.1 can read the
// run data (the data hold the validation targets of the rollouts).
//
// Each run directory's data are written by an export function (`exportViewerData`) into a cache
// directory outside the run directory, so serving a run never changes its bundle. A run with several
// datasets gives one entry per dataset, each with its own key. The export runs again when the run
// changed: the knowledge base, the trace, the analysis content, the views manifest, the rollouts, or
// the state and last iteration of `status.json` (its heartbeat writes do not count). A new export is
// written beside the current one and then renamed over it, so a request never reads a half-written
// export; while it runs, the current export stays served (marked `X-Viewer-Export: pending`), so a
// long export does not hold the page. `data/<key>/status.json` is the run's own status file, read on
// every request; the page polls it while the run is going.
//
// Routes:
//   /                         the viewer page (viewer/index.html); other paths: files of viewer/
//   /data/runs.json           the entries served: key, label, run directory, exported data directory
//   /data/<key>/run.json      the entry's exported data (ETag; 304 while unchanged)
//   /data/<key>/status.json   the run's status.json, or null when it has none
//   /data/<key>/<file>        other exported files (rollouts, media, code, views)

import { createHash } from "node:crypto";
import {
  createReadStream, existsSync, mkdirSync, readdirSync, readFileSync, realpathSync, renameSync, rmSync, statSync,
  writeFileSync, type Stats,
} from "node:fs";
import { createServer, type IncomingMessage, type Server, type ServerResponse } from "node:http";
import type { AddressInfo } from "node:net";
import { tmpdir } from "node:os";
import { basename, dirname, extname, join, resolve, sep } from "node:path";

import { RUN_STATUS_FILE, RUN_STATUS_SCHEMA } from "../loop/runStatus.js";
import { packageInfo, packageRoot, pyDir } from "../util/pythonPlane.js";

/** The only address the server binds. */
export const VIEWER_HOST = "127.0.0.1";
/** Ports tried in order when none is given; the operating system chooses one after them. */
export const VIEWER_DEFAULT_PORTS = Array.from({ length: 20 }, (_, i) => 8780 + i);

/** Writes the viewer data of one run directory into `outDir`: `runs.json` and one `<key>/run.json`
 *  per dataset. It may return the entries and warnings it wrote. */
export type ViewerExport = (args: { runDir: string; outDir: string }) =>
  Promise<ViewerExportResult | void> | ViewerExportResult | void;

export interface ViewerExportResult {
  runs?: Array<{ key: string; label?: string }>;
  warnings?: string[];
}

export interface ViewerServerOptions {
  /** Run directories (absolute), in the order of the run picker. */
  runDirs: readonly string[];
  /** The export of one run's viewer data (`exportViewerData`). */
  exportData: ViewerExport;
  /** Port to bind; omitted: the first free port of VIEWER_DEFAULT_PORTS, else any free port. */
  port?: number;
  /** The viewer's files; default `<package root>/viewer`. */
  viewerDir?: string;
  /** Where the exported data go; default `<temporary directory>/autosim-viewer`. */
  cacheRoot?: string;
  /** Progress and export errors, one line each. */
  log?: (line: string) => void;
}

/** One entry of the run picker: a run directory, or one dataset of a run with several. */
export interface ViewerEntry {
  key: string;
  label: string;
  runDir: string;
  /** The entry's exported files, once exported. */
  dataDir: string | null;
}

export interface ViewerServer {
  url: string;
  port: number;
  /** The entries now: one per run directory until it is exported, then one per dataset. */
  entries(): ViewerEntry[];
  /** Export a run directory now, or again when it changed, and wait for it. */
  ensureExported(runDir: string): Promise<void>;
  close(): Promise<void>;
}

interface Export {
  /** `<cacheDir>/data`: one directory per exported entry. */
  dataRoot: string;
  /** Keys and labels of the export, in its order. */
  runs: Array<{ key: string; label: string }>;
  signature: string;
  etag: string;
}

/** A run directory and its export. */
interface Source {
  runDir: string;
  /** Key of the entry before the first export: the directory name. */
  baseKey: string;
  cacheDir: string;
  current: Export | null;
  pending: Promise<Export | null> | null;
  pendingSignature: string;
  failed: { signature: string; message: string } | null;
}

/** The default cache root. The agent sandbox blanks the temporary directory of a run, so a cache
 *  here stays out of the agent's sight while the run and the viewer share it. */
export function defaultViewerCacheRoot(): string {
  return join(tmpdir(), "autosim-viewer");
}

/** Keys of the run picker: the directory names, made unique with a numeric suffix. */
export function viewerRunKeys(runDirs: readonly string[]): string[] {
  const seen = new Map<string, number>();
  return runDirs.map((dir) => {
    const base = basename(dir).replace(/[^A-Za-z0-9._-]+/g, "-").replace(/^[.-]+/, "") || "run";
    const n = (seen.get(base) ?? 0) + 1;
    seen.set(base, n);
    return n === 1 ? base : `${base}-${n}`;
  });
}

const stamp = (p: string): string => {
  const st = statSync(p, { throwIfNoEntry: false });
  return st ? `${st.mtimeMs}:${st.size}` : "-";
};

/** The newest modification time, the file count and the total size of a directory tree. */
function treeStamp(dir: string): string {
  let files = 0, size = 0, newest = 0;
  const walk = (d: string): void => {
    let names: string[];
    try { names = readdirSync(d); } catch { return; }
    for (const name of names) {
      const p = join(d, name);
      const st = statSync(p, { throwIfNoEntry: false });
      if (!st) continue;
      newest = Math.max(newest, st.mtimeMs);
      if (st.isDirectory()) walk(p);
      else { files++; size += st.size; }
    }
  };
  walk(dir);
  return `${files}:${size}:${newest}`;
}

/** What the export reads from a run directory, reduced to a string that changes when the run does.
 *  From `status.json` only the state, the last iteration and the error count, so the rewrites every
 *  30 seconds of a running step do not start an export. */
export function runSignature(runDir: string): string {
  let status: unknown = null;
  try {
    const st = JSON.parse(readFileSync(join(runDir, RUN_STATUS_FILE), "utf8")) as Record<string, unknown>;
    status = [st.status, st.lastIteration ?? null, (st.lastError as { at?: string } | null)?.at ?? null];
  } catch { /* no status file */ }
  return JSON.stringify({
    package: packageInfo().version,
    // The data plane that writes the export: a changed reader (a new AutoSim, an edited checkout)
    // writes the run data again.
    exporter: stamp(join(pyDir(), "autosim_render", "viewer_data.py")),
    kb: ["kb.sqlite", "kb.sqlite-wal"].map((f) => stamp(join(runDir, f))),
    files: ["run.json", "trace.jsonl", "summary.md", "metrics.json", join("views", "manifest.json")].map((f) => stamp(join(runDir, f))),
    content: treeStamp(join(runDir, "analysis-content")),
    rollouts: treeStamp(join(runDir, "rollouts")),
    status,
  });
}

/** The entries of an export directory: the result of the export, else its `runs.json`; each must
 *  have a `<key>/run.json`. */
function exportedRuns(out: string, result: ViewerExportResult | void): Array<{ key: string; label: string }> {
  let runs = result && Array.isArray(result.runs) ? result.runs : undefined;
  if (!runs) {
    try {
      runs = (JSON.parse(readFileSync(join(out, "runs.json"), "utf8")) as { runs?: Array<{ key: string; label?: string }> }).runs;
    } catch { /* checked below */ }
  }
  const found = (runs ?? []).filter((r) => typeof r?.key === "string" && existsSync(join(out, r.key, "run.json")));
  if (!found.length) throw new Error(`the export wrote no runs.json naming a directory with run.json in ${out}`);
  return found.map((r) => ({ key: r.key, label: r.label || r.key }));
}

const TYPES: Record<string, string> = {
  ".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".mjs": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8", ".json": "application/json; charset=utf-8", ".txt": "text/plain; charset=utf-8",
  ".md": "text/plain; charset=utf-8", ".py": "text/plain; charset=utf-8", ".jl": "text/plain; charset=utf-8",
  ".csv": "text/csv; charset=utf-8", ".svg": "image/svg+xml", ".png": "image/png", ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg", ".gif": "image/gif", ".webp": "image/webp", ".mp4": "video/mp4", ".webm": "video/webm",
  ".woff2": "font/woff2", ".woff": "font/woff", ".ttf": "font/ttf",
};

class HttpError extends Error {
  constructor(readonly status: number, message: string) { super(message); }
}

/** A file under `root` named by URL path segments, or an HttpError: segments are decoded once, and
 *  `..`, `.`, empty segments, separators and NUL inside a segment are refused, as is a resolved
 *  path (symbolic links followed) outside the root. */
export function resolveUnder(root: string, segments: readonly string[]): string {
  const parts = segments.map((s) => {
    let d: string;
    try { d = decodeURIComponent(s); } catch { throw new HttpError(400, "bad path encoding"); }
    if (!d || d === "." || d === ".." || /[\\/\0]/.test(d)) throw new HttpError(403, "path refused");
    return d;
  });
  const base = realpathSync(root);
  const file = resolve(base, ...parts);
  if (file !== base && !file.startsWith(base + sep)) throw new HttpError(403, "path refused");
  if (!existsSync(file)) throw new HttpError(404, "not found");
  const real = realpathSync(file);
  if (real !== base && !real.startsWith(base + sep)) throw new HttpError(403, "path refused");
  return real;
}

function sendFile(req: IncomingMessage, res: ServerResponse, file: string, headers: Record<string, string> = {}): void {
  let st: Stats;
  try { st = statSync(file); } catch { throw new HttpError(404, "not found"); }
  if (!st.isFile()) throw new HttpError(404, "not found");
  const type = TYPES[extname(file).toLowerCase()] ?? "application/octet-stream";
  const base = { "Content-Type": type, "Accept-Ranges": "bytes", ...headers };
  const range = /^bytes=(\d*)-(\d*)$/.exec(req.headers.range ?? "");
  if (range && (range[1] || range[2])) {
    let start = range[1] ? Number(range[1]) : Math.max(0, st.size - Number(range[2]));
    let end = range[1] && range[2] ? Number(range[2]) : st.size - 1;
    end = Math.min(end, st.size - 1);
    if (start > end || start >= st.size) {
      res.writeHead(416, { ...base, "Content-Range": `bytes */${st.size}` }).end();
      return;
    }
    start = Math.max(0, start);
    res.writeHead(206, { ...base, "Content-Range": `bytes ${start}-${end}/${st.size}`, "Content-Length": String(end - start + 1) });
    if (req.method === "HEAD") { res.end(); return; }
    createReadStream(file, { start, end }).pipe(res);
    return;
  }
  res.writeHead(200, { ...base, "Content-Length": String(st.size) });
  if (req.method === "HEAD") { res.end(); return; }
  createReadStream(file).pipe(res);
}

function sendJson(req: IncomingMessage, res: ServerResponse, value: unknown, headers: Record<string, string> = {}): void {
  const body = JSON.stringify(value);
  res.writeHead(200, { "Content-Type": TYPES[".json"]!, "Content-Length": String(Buffer.byteLength(body)), ...headers });
  res.end(req.method === "HEAD" ? undefined : body);
}

/** The run's status.json when it is a status file of the known schema, else null. */
function readStatus(runDir: string): unknown {
  try {
    const st = JSON.parse(readFileSync(join(runDir, RUN_STATUS_FILE), "utf8")) as { schema?: unknown };
    return st && st.schema === RUN_STATUS_SCHEMA ? st : null;
  } catch {
    return null;
  }
}

async function listen(server: Server, port: number): Promise<number> {
  return new Promise((resolveListen, reject) => {
    const onError = (err: Error): void => { server.off("listening", onListening); reject(err); };
    const onListening = (): void => { server.off("error", onError); resolveListen((server.address() as AddressInfo).port); };
    server.once("error", onError);
    server.once("listening", onListening);
    server.listen(port, VIEWER_HOST);
  });
}

/** Start the viewer server. The returned URL opens the first entry. */
export async function startViewerServer(opts: ViewerServerOptions): Promise<ViewerServer> {
  if (!opts.runDirs.length) throw new Error("viz ui: no run directory to serve");
  const viewerDir = opts.viewerDir ?? join(packageRoot(), "viewer");
  if (!existsSync(join(viewerDir, "index.html"))) throw new Error(`viz ui: the viewer files are missing (${join(viewerDir, "index.html")})`);
  const cacheRoot = opts.cacheRoot ?? defaultViewerCacheRoot();
  const log = opts.log ?? (() => {});
  const baseKeys = viewerRunKeys(opts.runDirs);
  const sources: Source[] = opts.runDirs.map((runDir, i) => ({
    runDir: resolve(runDir),
    baseKey: baseKeys[i]!,
    cacheDir: join(cacheRoot, createHash("sha256").update(resolve(runDir)).digest("hex").slice(0, 16)),
    current: null,
    pending: null,
    pendingSignature: "",
    failed: null,
  }));
  let staging = 0;

  const etagOf = (signature: string): string => `"${createHash("sha256").update(signature).digest("hex").slice(0, 20)}"`;

  // An export of an earlier server on the same run is used again when the run has not changed.
  for (const src of sources) {
    try {
      const saved = JSON.parse(readFileSync(join(src.cacheDir, "export.json"), "utf8")) as { signature?: string; runs?: Array<{ key: string; label: string }> };
      const dataRoot = join(src.cacheDir, "data");
      if (saved.signature && saved.signature === runSignature(src.runDir) && saved.runs?.length
        && saved.runs.every((r) => existsSync(join(dataRoot, r.key, "run.json")))) {
        src.current = { dataRoot, runs: saved.runs, signature: saved.signature, etag: etagOf(saved.signature) };
      }
    } catch { /* no earlier export */ }
  }

  // Page keys, assigned once and kept: a page that is open on a key keeps it when the export
  // replaces the run directory's single entry by its datasets (the first dataset takes over the
  // key) and when another run directory is exported.
  const assigned = new Map<string, string>();
  const used = new Set<string>();
  function keyFor(i: number, exportKey: string | null, first: boolean): string {
    const id = `${i}\u0000${exportKey ?? ""}`;
    const known = assigned.get(id) ?? (exportKey !== null && first ? assigned.get(`${i}\u0000`) : undefined);
    if (known) { assigned.set(id, known); return known; }
    const base = exportKey ?? sources[i]!.baseKey;
    let key = base;
    for (let n = 2; used.has(key); n++) key = `${base}-${n}`;
    used.add(key);
    assigned.set(id, key);
    return key;
  }

  /** The entries: one per run directory until it is exported, then one per exported dataset. */
  function table(): Array<ViewerEntry & { src: Source; exportKey: string | null }> {
    return sources.flatMap((src, i) => (src.current?.runs ?? [null]).map((r, j) => ({
      key: keyFor(i, r?.key ?? null, j === 0),
      label: r?.label ?? src.baseKey,
      runDir: src.runDir,
      dataDir: src.current && r ? join(src.current.dataRoot, r.key) : null,
      src,
      exportKey: r?.key ?? null,
    })));
  }

  async function exportRun(src: Source, signature: string): Promise<Export> {
    mkdirSync(src.cacheDir, { recursive: true });
    const out = join(src.cacheDir, `staging-${process.pid}-${++staging}`);
    rmSync(out, { recursive: true, force: true });
    mkdirSync(out, { recursive: true });
    const started = Date.now();
    log(`${src.current ? "exporting again" : "exporting"} ${src.runDir}`);
    try {
      const result = await opts.exportData({ runDir: src.runDir, outDir: out });
      const runs = exportedRuns(out, result);
      for (const w of (result && result.warnings) || []) log(`warning: ${w}`);
      const data = join(src.cacheDir, "data");
      const old = join(src.cacheDir, `old-${process.pid}-${staging}`);
      if (existsSync(data)) renameSync(data, old);
      renameSync(out, data);
      rmSync(old, { recursive: true, force: true });
      writeFileSync(join(src.cacheDir, "export.json"), JSON.stringify({ signature, runs, runDir: src.runDir }));
      log(`exported ${src.runDir} (${runs.map((r) => r.key).join(", ")}) in ${((Date.now() - started) / 1000).toFixed(1)} s`);
      return { dataRoot: data, runs, signature, etag: etagOf(signature) };
    } catch (err) {
      rmSync(out, { recursive: true, force: true });
      throw err;
    }
  }

  /** Start an export of the run's present state unless one runs or failed for it. */
  function refresh(src: Source, signature: string): Promise<Export | null> {
    if (src.pending) return src.pending;
    if (src.failed?.signature === signature) return Promise.resolve(src.current);
    src.pendingSignature = signature;
    src.pending = exportRun(src, signature).then(
      (exp) => { src.current = exp; src.failed = null; return exp; },
      (err: unknown) => {
        const message = `the export of ${src.runDir} failed: ${err instanceof Error ? err.message : String(err)}`;
        src.failed = { signature, message };
        log(message);
        return src.current;
      },
    ).finally(() => { src.pending = null; });
    return src.pending;
  }

  /** The run's export for a request. With no export yet, the request waits for the first one. When
   *  the run changed since, an export starts and the current one is served meanwhile (`pending`). */
  async function forRequest(src: Source): Promise<{ exp: Export; pending: boolean }> {
    const signature = runSignature(src.runDir);
    if (src.current?.signature === signature) return { exp: src.current, pending: !!src.pending };
    if (src.current) {
      void refresh(src, signature);
      return { exp: src.current, pending: !!src.pending };
    }
    const exp = await refresh(src, signature);
    if (!exp) throw new HttpError(500, src.failed?.message ?? "the export failed");
    return { exp, pending: !!src.pending };
  }

  /** Wait until the export matches the run's present state (or failed for it). */
  async function ensureExported(src: Source): Promise<void> {
    for (let i = 0; i < 5; i++) {
      const signature = runSignature(src.runDir);
      if (src.current?.signature === signature) return;
      if (src.pending) { await src.pending; continue; }
      if (src.failed?.signature === signature) throw new Error(src.failed.message);
      await refresh(src, signature);
    }
  }

  let port = 0;
  const allowedHosts = (): Set<string> => new Set([`${VIEWER_HOST}:${port}`, `localhost:${port}`]);

  async function handle(req: IncomingMessage, res: ServerResponse): Promise<void> {
    if (req.method !== "GET" && req.method !== "HEAD") throw new HttpError(405, "method not allowed");
    if (!allowedHosts().has((req.headers.host ?? "").toLowerCase())) throw new HttpError(403, "host refused");
    const pathname = (req.url ?? "/").split("?", 1)[0]!.split("#", 1)[0]!;
    if (!pathname.startsWith("/")) throw new HttpError(400, "bad path");
    const segments = pathname.slice(1).split("/");
    if (pathname === "/" || pathname === "/index.html") {
      sendFile(req, res, join(viewerDir, "index.html"), { "Cache-Control": "no-cache" });
      return;
    }
    if (segments[0] !== "data") {
      sendFile(req, res, resolveUnder(viewerDir, segments), { "Cache-Control": "no-cache" });
      return;
    }
    if (segments.length === 2 && segments[1] === "runs.json") {
      sendJson(req, res, { runs: table().map(({ key, label, runDir, dataDir }) => ({ key, label, runDir, dataDir })) }, { "Cache-Control": "no-store" });
      return;
    }
    const key = decodeURIComponentSafe(segments[1] ?? "");
    let entry = table().find((e) => e.key === key);
    if (!entry || segments.length < 3) throw new HttpError(404, "not found");
    const rest = segments.slice(2);
    if (rest.length === 1 && rest[0] === "status.json") {
      sendJson(req, res, readStatus(entry.runDir), { "Cache-Control": "no-store" });
      return;
    }
    const { exp, pending } = await forRequest(entry.src);
    // A key of a dataset the export no longer writes opens the run's first dataset.
    entry = table().find((e) => e.key === key) ?? entry;
    const exportKey = entry.exportKey && exp.runs.some((r) => r.key === entry!.exportKey) ? entry.exportKey : exp.runs[0]!.key;
    const dataDir = join(exp.dataRoot, exportKey);
    const headers: Record<string, string> = { "Cache-Control": "no-cache", ...(pending ? { "X-Viewer-Export": "pending" } : {}) };
    if (rest.length === 1 && rest[0] === "run.json") {
      if (req.headers["if-none-match"] === exp.etag) {
        res.writeHead(304, { ETag: exp.etag, ...headers }).end();
        return;
      }
      sendFile(req, res, join(dataDir, "run.json"), { ETag: exp.etag, ...headers });
      return;
    }
    sendFile(req, res, resolveUnder(dataDir, rest), headers);
  }

  const server = createServer((req, res) => {
    res.setHeader("X-Content-Type-Options", "nosniff");
    res.setHeader("Cross-Origin-Resource-Policy", "same-origin");
    res.setHeader("Referrer-Policy", "no-referrer");
    handle(req, res).catch((err: unknown) => {
      const status = err instanceof HttpError ? err.status : 500;
      const message = err instanceof Error ? err.message : String(err);
      if (res.headersSent) { res.destroy(); return; }
      res.writeHead(status, { "Content-Type": TYPES[".txt"]!, "Cache-Control": "no-store" });
      res.end(req.method === "HEAD" ? undefined : `${message}\n`);
    });
  });

  if (opts.port !== undefined) {
    port = await listen(server, opts.port);
  } else {
    for (const candidate of [...VIEWER_DEFAULT_PORTS, 0]) {
      try {
        port = await listen(server, candidate);
        break;
      } catch (err) {
        if ((err as NodeJS.ErrnoException).code !== "EADDRINUSE" || candidate === 0) throw err;
      }
    }
  }

  return {
    url: `http://${VIEWER_HOST}:${port}/`,
    port,
    entries: () => table().map(({ key, label, runDir, dataDir }) => ({ key, label, runDir, dataDir })),
    async ensureExported(runDir: string): Promise<void> {
      const src = sources.find((s) => s.runDir === resolve(runDir));
      if (!src) throw new Error(`viz ui: ${runDir} is not served`);
      await ensureExported(src);
    },
    close: () => new Promise<void>((resolveClose) => {
      server.closeAllConnections();
      server.close(() => resolveClose());
    }),
  };
}

function decodeURIComponentSafe(s: string): string {
  try { return decodeURIComponent(s); } catch { return ""; }
}

/** Whether a directory holds a run: its knowledge base, `run.json` or `trace.jsonl`. */
export function isRunDir(dir: string): boolean {
  return existsSync(join(dir, "kb.sqlite")) || existsSync(join(dir, "run.json")) || existsSync(join(dir, "trace.jsonl"));
}

/** The run directories named on the command line: a run directory, the `kb.sqlite` of one, or a
 *  directory whose subdirectories are runs (all of them, by name). */
export function viewerRunDirs(paths: readonly string[]): string[] {
  if (!paths.length) throw new Error("viz ui: pass at least one run directory");
  const out: string[] = [];
  for (const p of paths) {
    const abs = resolve(p);
    const st = statSync(abs, { throwIfNoEntry: false });
    if (!st) throw new Error(`viz ui: path not found: ${p}`);
    if (st.isFile()) {
      if (basename(abs) !== "kb.sqlite") throw new Error(`viz ui: ${p} is not a run directory or a kb.sqlite file`);
      out.push(dirname(abs));
      continue;
    }
    if (isRunDir(abs)) { out.push(abs); continue; }
    const children = readdirSync(abs).sort()
      .map((name) => join(abs, name))
      .filter((d) => statSync(d, { throwIfNoEntry: false })?.isDirectory() && isRunDir(d));
    if (!children.length) throw new Error(`viz ui: ${p} is not a run directory (no kb.sqlite, run.json or trace.jsonl) and holds none`);
    out.push(...children);
  }
  return [...new Set(out)];
}
