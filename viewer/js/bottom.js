// Full-width sections below the workspace: Run summary, Global parameters, Dataset & split.

import { $, esc, fmt, markdown, rdbu, scaleFn, duration, inlineCode, videoModeLabel } from "./util.js";
import { state, on, versions, version, metricMeta, selected, colorFor, qualityScale } from "./state.js";

let paramView = "pcp";

// The run's discoveries.md under the title "Run summary"; a leading "What the run found" heading
// repeats the title and is dropped.
export function renderDiscoveries() {
  const el = $("#discoveries");
  const run = state.run;
  const info = run?.info || {};
  const metaBits = [`Video mode: ${videoModeLabel(info)}`];
  if (info.metricsFeedback === "minimal") metaBits.push("metrics feedback: minimal");
  const metaLine = `<p class="muted" style="font-size:.8125rem;margin-bottom:8px">${esc(metaBits.join(" · "))}</p>`;
  if (!versions().length) { el.innerHTML = `${metaLine}<p class="muted">No run summary yet: no version was evaluated.</p>`; return; }
  const text = (run.discoveries || "").replace(/^\s*#{1,6}\s*What the run found\s*\n+/i, "");
  const rej = run.rejected.length ? `<h4>Rejected attempts</h4><table class="kv"><tr><th>Iteration</th><th>Parent</th><th>Reason</th></tr>${run.rejected.map((r) => `<tr><td>${r.iteration + 1}</td><td>${esc(version(r.parent)?.short || "—")}</td><td class="muted" title="${esc(r.detail)}">${esc(r.reason)}</td></tr>`).join("")}</table>` : "";
  el.innerHTML = `${metaLine}<div class="prose disc">${markdown(text) || '<p class="muted">The run wrote no summary.</p>'}${rej}</div>`;
}

// ----------------------------------------------------------------------------------- parameters

function paramRows() {
  const run = state.run;
  const descr = new Map((run.parameterTracking?.parameters || []).map((p) => [p.name, p]));
  const names = new Map();
  for (const v of versions()) {
    for (const [k, p] of Object.entries(v.parameters || {})) {
      if (typeof p.value !== "number" || !Number.isFinite(p.value)) continue;
      if (!names.has(k)) names.set(k, { name: k, unit: p.unit, description: p.description || descr.get(k)?.description || "", values: new Map() });
      names.get(k).values.set(v.id, p.value);
    }
  }
  const key = run.defaultMetric;
  const dir = metricMeta(key).direction;
  const rows = [...names.values()].map((r) => {
    const pairs = [...r.values].map(([id, x]) => [x, version(id).metrics[key]]).filter(([, y]) => Number.isFinite(y));
    const vals = [...r.values.values()];
    return { ...r, n: r.values.size, lo: Math.min(...vals), hi: Math.max(...vals), corr: pairs.length >= 4 ? spearman(pairs) : NaN, dir };
  });
  rows.sort((a, b) => (Number.isFinite(b.corr) ? Math.abs(b.corr) : -1) - (Number.isFinite(a.corr) ? Math.abs(a.corr) : -1) || b.n - a.n);
  return rows;
}

function rank(a) {
  const idx = a.map((x, i) => [x, i]).sort((p, q) => p[0] - q[0]);
  const r = new Array(a.length);
  for (let i = 0; i < idx.length;) {
    let j = i;
    while (j + 1 < idx.length && idx[j + 1][0] === idx[i][0]) j++;
    for (let k = i; k <= j; k++) r[idx[k][1]] = (i + j) / 2;
    i = j + 1;
  }
  return r;
}
function spearman(pairs) {
  const rx = rank(pairs.map((p) => p[0])), ry = rank(pairs.map((p) => p[1]));
  const n = pairs.length, mx = (n - 1) / 2;
  let num = 0, dx = 0, dy = 0;
  for (let i = 0; i < n; i++) { num += (rx[i] - mx) * (ry[i] - mx); dx += (rx[i] - mx) ** 2; dy += (ry[i] - mx) ** 2; }
  return dx && dy ? num / Math.sqrt(dx * dy) : NaN;
}

// Axes of the parallel coordinates: parameters that at least 3 versions set and that take more than
// one value, the 9 with the strongest correlation. The plot is meaningful, and the Global parameters
// section is shown, when there are at least 2 such axes and at least 3 versions set 2 or more of them.
function pcpAxes(rows) {
  const axes = rows.filter((r) => r.n >= 3 && r.hi > r.lo).slice(0, 9);
  const lines = versions().filter((v) => axes.filter((a) => a.values.has(v.id)).length >= 2).length;
  return axes.length >= 2 && lines >= 3 ? axes : null;
}

export function renderParams() {
  const el = $("#params");
  const rows = !versions().length ? [] : paramRows();
  const axes = pcpAxes(rows);
  $("#fold-params").hidden = !axes;
  if (!axes) { el.innerHTML = ""; return; }
  const ids = selected();
  const meta = metricMeta(state.run.defaultMetric);
  const seg = `<div class="controls"><span class="seg"><button data-pv="pcp" class="${paramView === "pcp" ? "on" : ""}">Parallel coordinates</button><button data-pv="table" class="${paramView === "table" ? "on" : ""}">Table</button></span>${paramView === "table" ? `<span class="muted" style="font-size:.75rem">Correlation: Spearman rank correlation between the parameter and ${esc(meta.label)} over the versions that set it (n ≥ 4). It describes the search archive, not a causal effect.</span>` : ""}</div>`;
  if (paramView === "table") {
    el.innerHTML = seg + `<div class="param-wrap"><table class="kv"><tr><th>Parameter</th><th>Unit</th><th>Versions</th><th>Range</th>${ids.map((id) => `<th><span style="display:inline-block;width:8px;height:8px;border-radius:50%;background:${colorFor(id)};margin-right:4px"></span>${esc(version(id).short)}</th>`).join("")}<th>Correlation with ${esc(meta.label)}</th></tr>
      ${rows.map((r) => `<tr data-annot="parameters:${esc(r.name)}"><td class="mono" title="${esc(r.description)}">${esc(r.name)}</td><td class="muted">${esc(r.unit === "unknown" ? "" : r.unit || "")}</td><td class="num">${r.n}</td><td class="num">${r.lo === r.hi ? fmt(r.lo, 3) : `${fmt(r.lo, 3)} to ${fmt(r.hi, 3)}`}</td>${ids.map((id) => `<td class="num">${r.values.has(id) ? fmt(r.values.get(id), 4) : "—"}</td>`).join("")}<td class="num">${corrText(r)}</td></tr>`).join("")}</table></div>`;
  } else {
    el.innerHTML = seg + pcp(axes);
  }
  el.querySelectorAll("[data-pv]").forEach((b) => b.addEventListener("click", () => { paramView = b.dataset.pv; renderParams(); }));
}

function corrText(r) {
  if (!Number.isFinite(r.corr)) return `<span class="muted">—</span>`;
  const better = r.dir === "higher" ? r.corr > 0 : r.corr < 0;
  const strength = Math.abs(r.corr) > 0.6 ? "strong" : Math.abs(r.corr) > 0.3 ? "moderate" : "weak";
  return `${r.corr > 0 ? "+" : ""}${r.corr.toFixed(2)} <span class="${better ? "better" : "worse"}" style="font-size:.75rem">${strength}, larger values ${better ? "better" : "worse"}</span>`;
}

function pcp(axes) {
  const key = state.run.defaultMetric;
  const meta = metricMeta(key);
  const W = 1000, H = 300, m = { l: 24, r: 60, t: 34, b: 40 };
  const allAxes = [...axes.map((a) => ({ label: a.name, get: (id) => a.values.get(id), lo: a.lo, hi: a.hi })),
    { label: meta.label, get: (id) => version(id).metrics[key], ...rangeOf(versions().map((v) => v.metrics[key])) }];
  allAxes.forEach((a) => { a.log = a.lo > 0 && a.hi / a.lo > 20; a.sy = scaleFn(a.lo, a.hi, H - m.b, m.t, a.log); });
  const sx = (i) => m.l + (i * (W - m.l - m.r)) / Math.max(1, allAxes.length - 1);
  const q = qualityScale();
  const sel = new Set(selected());
  const parts = [`<svg class="pcp chart" viewBox="0 0 ${W} ${H}" data-annot="global-parameters:plot">`];
  const lines = versions().map((v) => {
    let d = "", pen = false;
    allAxes.forEach((a, i) => {
      const val = a.get(v.id);
      if (!Number.isFinite(val)) { pen = false; return; }
      d += `${pen ? "L" : "M"}${sx(i)},${a.sy(val)} `; pen = true;
    });
    const t = q.t(v.metrics[key]);
    return { v, d, sel: sel.has(v.id), color: sel.has(v.id) ? colorFor(v.id) : (t === null ? "#b7b7b7" : rdbu(t)) };
  });
  lines.sort((a, b) => a.sel - b.sel);
  for (const l of lines) parts.push(`<path class="line${l.sel ? " sel" : ""}" d="${l.d}" stroke="${l.color}"><title>${esc(l.v.short)}</title></path>`);
  allAxes.forEach((a, i) => {
    parts.push(`<g class="axis"><line x1="${sx(i)}" x2="${sx(i)}" y1="${m.t}" y2="${H - m.b}"/>`);
    const anchor = i === 0 ? "start" : i === allAxes.length - 1 ? "end" : "middle";
    parts.push(`<text x="${sx(i) + (i === 0 ? -6 : i === allAxes.length - 1 ? 6 : 0)}" y="${m.t - 18}" text-anchor="${anchor}" style="font-size:10px">${esc(a.label.length > 22 ? a.label.slice(0, 21) + "…" : a.label)}${a.log ? " (log)" : ""}</text>`);
    parts.push(`<text x="${sx(i) + 4}" y="${m.t - 4}">${fmt(a.hi, 3)}</text><text x="${sx(i) + 4}" y="${H - m.b + 12}">${fmt(a.lo, 3)}</text></g>`);
  });
  parts.push(`</svg>`);
  return `<div class="chart-note">One line per version, coloured by ${esc(meta.label)} (red worse, blue better); the selected versions are drawn thick in their comparison colours. Axes: the ${axes.length} parameters with the strongest rank correlation that at least 3 versions set, and the metric.</div>${parts.join("")}`;
}

function rangeOf(vals) {
  const f = vals.filter((x) => Number.isFinite(x));
  return { lo: Math.min(...f), hi: Math.max(...f) };
}

// ----------------------------------------------------------------------------------- dataset

export function renderDataset() {
  const run = state.run;
  const el = $("#dataset");
  const g = run.goal || {};
  const info = run.info || {};
  // Read-only goal of the run; each part takes notes in annotation mode.
  const goal = g.question ? `<div class="goal" data-annot="goal:question"><h4>Question</h4><p>${esc(g.question)}</p></div>${g.hypothesis ? `<div class="goal" data-annot="goal:hypothesis"><h4>Hypothesis</h4><p>${esc(g.hypothesis)}</p></div>` : ""}${g.criteria?.length ? `<div class="goal" data-annot="goal:criteria"><h4>Criteria</h4><ul>${g.criteria.map((c) => `<li>${esc(c)}</li>`).join("")}</ul></div>` : ""}` : "";
  const runText = [
    info.agent ? `agent ${info.agent}` : "",
    info.iterations != null ? `${info.iterations} iteration${info.iterations === 1 ? "" : "s"}` : "",
    info.durationS ? duration(info.durationS) : "",
    `video mode: ${videoModeLabel(info)}`,
    info.metricsFeedback === "minimal" ? "metrics: minimal" : "",
  ].filter(Boolean).join(" · ");
  el.innerHTML = `<div class="prose" style="max-width:1000px">
      <table class="kv" style="margin-bottom:8px">
        <tr data-annot="dataset:task"><th>Task</th><td>${inlineCode(run.description)}</td></tr>
        <tr data-annot="dataset:fields"><th>Fields</th><td>${esc((run.fieldNames || []).join(", ") || "—")}</td></tr>
        <tr data-annot="dataset:split"><th>Split</th><td>${esc(run.split || "—")}</td></tr>
        ${runText ? `<tr><th>Run</th><td>${esc(runText)}</td></tr>` : ""}
      </table>
      ${goal}
      ${run.datasetDescription ? `<details class="fold" id="fold-problem" style="margin-top:10px"><summary><span class="fold-title">Problem description given to the agent</span><button class="btn fold-copy" id="copy-problem" title="Copy the problem description, for example to give it to your coding agent">Copy</button></summary><div class="fold-body" id="problem-text" data-annot="dataset:problem-description">${markdown(run.datasetDescription)}</div></details>` : ""}
    </div>`;
  $("#copy-problem")?.addEventListener("click", async (e) => {
    e.preventDefault();
    e.stopPropagation();
    const btn = e.currentTarget;
    try { await navigator.clipboard.writeText(run.datasetDescription); btn.textContent = "Copied"; }
    catch {
      $("#fold-problem").open = true;
      const r = document.createRange(); r.selectNodeContents($("#problem-text")); getSelection().removeAllRanges(); getSelection().addRange(r);
      btn.textContent = "Press Ctrl+C or Cmd+C";
    }
    setTimeout(() => { btn.textContent = "Copy"; }, 1600);
  });
}

export function initBottom() {
  on("run", () => { renderDiscoveries(); renderParams(); renderDataset(); });
  on("selection", renderParams);
}
