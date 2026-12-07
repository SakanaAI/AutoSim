// Entry point: loads the run list and a run, wires tabs, the minimizable tree panel, the URL hash,
// and the live refresh of a run that is still going (status.json and the run data).

import { $, esc, fitMath, inlineCode } from "./util.js";
import { state, on, emit, version, resetSelection, versions, bestId } from "./state.js";
import { initLeft, onLeftResize } from "./tree.js";
import { initResults } from "./results.js";
import { initExplain } from "./explain.js";
import { initBottom } from "./bottom.js";
import { initStatus, isLive } from "./status.js";
import { initAnnotate } from "./annotate.js";
import { initOnboard } from "./onboard.js";

let runList = [];

const GLOSSARY = [
  ["Version", "One program written by the agent during the search. V1 is the first; each later version edits an earlier one, its parent."],
  ["Primary", "The version shown in the Explanation and Code tabs and in the first row of Results. Click a version in the tree to make it primary."],
  ["Compared versions", "Versions added with Shift+click or + Compare. Each keeps its colour in every plot and table."],
  ["Model versions", "The left panel: the Tree of versions and the Graph of a metric against iteration. ‹‹ minimizes it so the results take the full width."],
  ["Tree", "Which version each version was derived from. Colour shows the default metric (red worse, blue better); ★ marks the reported best version; × marks an attempt that was rejected."],
  ["Rollout", "The program run forward from the observed start of a validation example over the whole forecast."],
  ["Validation, test, training", "Validation data guides the search. Held-out test data is scored separately and is not used to choose versions. Model parameters are fitted on training data."],
  ["Model parameters", "The constants of the primary version, in the Explanation tab."],
  ["Global parameters", "Numeric parameters that several versions set, compared across all versions (parallel coordinates or a table). The section is shown when at least two of them vary."],
  ["Run summary", "The run's own account of its best version and of the main changes between versions, written at the end of the search."],
  ["Iteration", "One step of the search in four phases: selection (choose the parent version), modification (an agent writes the new program), evaluation (run it on the data and record its metrics) and write-up (explanation, equations and math-to-code mapping). An iteration that produces no usable program is a rejected attempt."],
  ["Seed", "The start of a run: the problem description, the data and, when given, an initial program."],
];

// "?" markers: the title text (or the glossary) opens in a popover on click.
function initHelp() {
  const pop = document.createElement("div");
  pop.className = "popover qpop";
  pop.hidden = true;
  document.body.appendChild(pop);
  document.addEventListener("click", (e) => {
    const q = e.target.closest(".q");
    if (!q || state.annotating) { if (!e.target.closest(".qpop")) pop.hidden = true; return; }
    e.preventDefault();
    e.stopPropagation();
    pop.innerHTML = q.dataset.glossary !== undefined
      ? `<b>Terms used on this page</b>${GLOSSARY.map(([t, d]) => `<p style="margin:6px 0 0"><b style="font-weight:500">${esc(t)}.</b> ${esc(d)}</p>`).join("")}`
      : esc(q.getAttribute("title") || "");
    pop.hidden = false;
    const r = q.getBoundingClientRect();
    pop.style.left = `${Math.min(r.left, window.innerWidth - 380)}px`;
    pop.style.top = `${Math.min(r.bottom + 6, window.innerHeight - pop.offsetHeight - 10)}px`;
  }, true);
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") pop.hidden = true; });
}

function renderHeader() {
  const run = state.run;
  document.title = `${run.title} · AutoSim`;
  $("#run-title").textContent = run.title;
  // One plain-language paragraph about the search; the task description moved to "Dataset & split".
  $("#run-summary").innerHTML = inlineCode(run.summary || run.description);
  $("#hint-compare").hidden = versions().length < 2;
}

function setRightTab(tab) {
  state.rightTab = tab;
  $("#right-tabs").querySelectorAll("button").forEach((b) => b.classList.toggle("active", b.dataset.tab === tab));
  for (const t of ["results", "explanation", "code"]) $(`#pane-${t}`).hidden = t !== tab;
  fitMath($(`#pane-${tab}`));
  writeHash();
  emit("right-tab", tab);
}

// Left panel (Model versions). It starts minimized at widths up to LEFT_COLLAPSE_W (the page
// beside a coding agent) and open on wider screens. Until the user presses the toggle, the panel
// follows the viewport when a resize crosses that width; after a toggle it stays as the user set it.
const LEFT_COLLAPSE_W = 1100;
let leftUserSet = false;
function setLeftCollapsed(collapsed) {
  const was = $("#left").hidden;
  $("#left").hidden = collapsed;
  $("#left-rail").hidden = !collapsed;
  if (was && !collapsed) onLeftResize();
  if (was !== collapsed) { fitMath(); emit("left-panel", collapsed); }
}
function initLeftPanel() {
  let narrow = window.innerWidth <= LEFT_COLLAPSE_W;
  setLeftCollapsed(narrow);
  $("#left-collapse").addEventListener("click", () => { leftUserSet = true; setLeftCollapsed(true); });
  $("#left-rail").addEventListener("click", () => { leftUserSet = true; setLeftCollapsed(false); });
  window.addEventListener("resize", () => {
    const now = window.innerWidth <= LEFT_COLLAPSE_W;
    if (now !== narrow && !leftUserSet) setLeftCollapsed(now);
    narrow = now;
  });
}

function writeHash() {
  if (!state.run) return;
  const p = new URLSearchParams();
  p.set("run", state.runKey);
  if (state.primary) p.set("v", version(state.primary)?.short || "");
  if (state.compare.length) p.set("c", state.compare.map((id) => version(id)?.short).join(","));
  if (state.rightTab !== "results") p.set("tab", state.rightTab);
  if (state.activeMetric !== state.run.defaultMetric) p.set("m", state.activeMetric);
  history.replaceState(null, "", `#${p.toString()}`);
}

function readHash() {
  return new URLSearchParams(location.hash.slice(1));
}

// The run data of the open run: data/<key>/run.json, with the ETag of the export it comes from.
let runEtag = "";
// The server is exporting the run again and served the previous export (X-Viewer-Export: pending).
let exportPending = false;

function fillRunPicker() {
  $("#run-select").innerHTML = runList.map((r) => `<option value="${esc(r.key)}">${esc(r.label)}</option>`).join("");
  $("#run-select").hidden = runList.length < 2;
}

async function loadRun(key, fromHash = null) {
  stopLive();
  const res = await fetch(`data/${encodeURIComponent(key)}/run.json`, { cache: "no-store" });
  if (!res.ok) throw new Error(`data/${key}/run.json: HTTP ${res.status}: ${(await res.text()).trim()}`);
  runEtag = res.headers.get("ETag") || "";
  exportPending = res.headers.get("X-Viewer-Export") === "pending";
  state.dataPending = exportPending;
  const run = await res.json();
  // runDir and dataDir of the run list: the absolute directories behind "Copy path". The server
  // knows dataDir once the run is exported, which the request for run.json does; a run with several
  // datasets then lists one entry per dataset.
  const listed = await fetch("data/runs.json", { cache: "no-store" }).then((r) => (r.ok ? r.json() : null)).catch(() => null);
  if (listed?.runs?.length) { runList = listed.runs; fillRunPicker(); }
  if (!runList.some((r) => r.key === key) && runList.length) key = runList[0].key;
  run.dirs = runList.find((r) => r.key === key) || null;
  state.run = run;
  state.runKey = key;
  state.status = undefined;
  const visible = versions();
  const byShort = (s) => visible.find((v) => v.short === s)?.id;
  const primary = (fromHash?.get("v") && byShort(fromHash.get("v"))) || bestId() || visible[visible.length - 1]?.id || null;
  const compare = (fromHash?.get("c") || "").split(",").map(byShort).filter(Boolean);
  resetSelection(primary, compare);
  state.activeMetric = (fromHash?.get("m") && run.metrics.some((m) => m.key === fromHash.get("m"))) ? fromHash.get("m") : run.defaultMetric;
  $("#run-select").value = key;
  renderHeader();
  emit("run");
  setRightTab(fromHash?.get("tab") || state.rightTab || "results");
  startLive();
}

// ------------------------------------------------------------------------------- live refresh
//
// While the run is going (status running or waiting), the page reads status.json every
// STATUS_LIVE_MS and asks for the run data every DATA_LIVE_MS. The server answers 304 while the
// run data is unchanged and exports it again when the knowledge base or the analysis content
// changed; while that export runs it serves the previous one, and the page asks again at the next
// status read. A finished run is checked every IDLE_MS, so a run continued in steps is picked up.
// A refresh keeps the selection, the tab, the folds and the scroll position.
const STATUS_LIVE_MS = 5000, DATA_LIVE_MS = 15000, IDLE_MS = 60000;
let liveTimer = null, lastData = 0, liveKey = "";

const currentStatus = () => (state.status !== undefined ? state.status : state.run?.runStatus || null);

function stopLive() { clearTimeout(liveTimer); liveTimer = null; liveKey = ""; }
function startLive() {
  stopLive();
  liveKey = state.runKey;
  lastData = Date.now();
  liveTimer = setTimeout(liveStep, isLive(currentStatus()) || exportPending ? STATUS_LIVE_MS : IDLE_MS);
}

async function liveStep() {
  const key = liveKey;
  if (!key || key !== state.runKey) return;
  const wasLive = isLive(currentStatus());
  try {
    await refreshStatus(key);
    const nowLive = isLive(currentStatus());
    // The data follow every DATA_LIVE_MS while the run goes, once more when it stops, and every
    // IDLE_MS after that.
    if (key === state.runKey && (exportPending || Date.now() - lastData >= (nowLive ? DATA_LIVE_MS : IDLE_MS) || (wasLive && !nowLive))) {
      lastData = Date.now();
      await refreshData(key);
    }
  } catch { /* the server stopped or the connection dropped: try again at the next step */ }
  if (key !== state.runKey || key !== liveKey) return;
  liveTimer = setTimeout(liveStep, isLive(currentStatus()) || exportPending ? STATUS_LIVE_MS : IDLE_MS);
}

async function refreshStatus(key) {
  const res = await fetch(`data/${encodeURIComponent(key)}/status.json`, { cache: "no-store" });
  if (!res.ok || key !== state.runKey) return;
  const rs = await res.json();
  if (JSON.stringify(rs) === JSON.stringify(currentStatus())) return;
  // When the run ends, the server writes the run data once more; until they arrive, the versions
  // shown are those of the previous export.
  if (isLive(currentStatus()) && !isLive(rs)) state.dataPending = true;
  state.status = rs;
  emit("status");
}

async function refreshData(key) {
  const res = await fetch(`data/${encodeURIComponent(key)}/run.json`, { cache: "no-store", headers: runEtag ? { "If-None-Match": runEtag } : {} });
  if (key !== state.runKey) return;
  exportPending = res.headers.get("X-Viewer-Export") === "pending";
  if (res.status === 304 || !res.ok) {
    if (res.status === 304 && state.dataPending !== exportPending) { state.dataPending = exportPending; emit("status"); }
    return;
  }
  state.dataPending = exportPending;
  const run = await res.json();
  if (key !== state.runKey) return;
  runEtag = res.headers.get("ETag") || "";
  run.dirs = state.run.dirs;
  const scroll = window.scrollY;
  const hadVersions = versions().length > 0;
  state.run = run;
  const ids = new Set(versions().map((v) => v.id));
  // Keep the selection; a run that had no version yet opens on its best version.
  const primary = ids.has(state.primary) ? state.primary : bestId() || versions()[versions().length - 1]?.id || null;
  resetSelection(primary, state.compare.filter((id) => ids.has(id)));
  if (!run.metrics.some((m) => m.key === state.activeMetric)) state.activeMetric = run.defaultMetric;
  renderHeader();
  emit("run", { refresh: hadVersions });
  fitMath($(`#pane-${state.rightTab}`));
  requestAnimationFrame(() => window.scrollTo(0, scroll));
}

async function boot() {
  initHelp();
  let resizeTimer = null;
  window.addEventListener("resize", () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(() => fitMath(), 150); });
  document.addEventListener("toggle", (e) => { if (e.target.open) fitMath(e.target); }, true);
  initLeft();
  initResults();
  initExplain();
  initBottom();
  initStatus();
  initAnnotate();
  initOnboard();
  initLeftPanel();
  on("selection", writeHash);
  on("metric", writeHash);
  on("tab", (t) => setRightTab(t));

  $("#right-tabs").addEventListener("click", (e) => { const b = e.target.closest("button[data-tab]"); if (b) setRightTab(b.dataset.tab); });

  const res = await fetch("data/runs.json", { cache: "no-store" });
  if (!res.ok) throw new Error(`data/runs.json: HTTP ${res.status}`);
  runList = (await res.json()).runs || [];
  if (!runList.length) throw new Error("data/runs.json lists no run");
  fillRunPicker();
  $("#run-select").addEventListener("change", (e) => { history.replaceState(null, "", "#"); loadRun(e.target.value).catch(showError); });

  const h = readHash();
  const key = runList.some((r) => r.key === h.get("run")) ? h.get("run") : runList[0].key;
  await loadRun(key, h);
  emit("ready");
}

function showError(err) {
  document.body.insertAdjacentHTML("afterbegin", `<pre class="boot-error" style="color:#c72828;padding:12px;white-space:pre-wrap">The viewer could not load the run data: ${esc(err?.message || err)}\nOpen the page with autosim viz ui &lt;run directory&gt;, which serves the viewer and the data of the run.</pre>`);
}

boot().catch(showError);
