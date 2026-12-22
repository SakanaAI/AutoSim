// Left panel: the version tree (default) and the metric-over-iterations graph, with the hover strip.

import { $, esc, fmt, rdbu, inkOn, firstSentence, niceTicks, scaleFn, videoModeLabel } from "./util.js";
import { state, on, emit, versions, version, metricMeta, selected, colorFor, setPrimary, toggleCompare, qualityScale, bestId } from "./state.js";
import { runStatus, errorKind } from "./status.js";

const SVG = "http://www.w3.org/2000/svg";
// Node radius and spacing in tree units. At the initial view one unit is at most R / MIN_SCREEN_R
// screen pixels, so a node is never drawn smaller than MIN_SCREEN_R px; a taller tree is panned.
const R = 14, DX = 36, DY = 44, PADX = 18, PADY = 24;
const MIN_SCREEN_R = 10;
const DRAG_PX = 6;          // pointer travel (px) that turns a press into a pan instead of a click
let view = null;        // current viewBox {x, y, w, h}
let bounds = null;      // layout bounds
let positions = new Map();
let sticky = null;      // id shown in the hover strip
let userView = false;   // the user panned or zoomed since the last fit; a refresh then keeps the view

// ------------------------------------------------------------------------------------- layout

function layout(nodes, wrap = 8) {
  const byId = new Map(nodes.map((n) => [n.id, n]));
  const kids = new Map(nodes.map((n) => [n.id, []]));
  const parentOf = new Map();
  for (const n of nodes) {
    const p = (n.parents || []).find((x) => byId.has(x)) || null;
    parentOf.set(n.id, p);
    if (p) kids.get(p).push(n);
  }
  const roots = nodes.filter((n) => !parentOf.get(n.id));
  const pos = new Map();
  let next = 0;
  const size = new Map();
  const measure = (n) => { const s = 1 + kids.get(n.id).reduce((a, k) => a + measure(k), 0); size.set(n.id, s); return s; };
  roots.forEach(measure);
  const place = (n, row) => {
    const ks = kids.get(n.id);
    let x;
    if (ks.length > wrap && ks.every((k) => !kids.get(k.id).length)) {
      ks.forEach((k, i) => pos.set(k.id, { x: next + (i % wrap), y: row + 1 + Math.floor(i / wrap) }));
      x = next + (wrap - 1) / 2;
      next += wrap;
    } else if (!ks.length) {
      x = next; next += 1;
    } else {
      const xs = ks.map((k) => place(k, row + 1));
      const sizes = ks.map((k) => size.get(k.id));
      const big = Math.max(...sizes);
      x = sizes.filter((s) => s === big).length === 1 && big > 1 ? xs[sizes.indexOf(big)] : (xs[0] + xs[xs.length - 1]) / 2;
    }
    pos.set(n.id, { x, y: row });
    return x;
  };
  roots.forEach((r) => { place(r, 0); next += 0.6; });
  return { pos, parentOf };
}

function treeNodes() {
  const vs = versions().map((v) => ({ id: v.id, parents: v.parents, kind: "version", v }));
  if (vs.length && $("#rejected-toggle").checked) {
    for (const r of state.run.rejected) vs.push({ id: r.id, parents: r.parent ? [r.parent] : [], kind: "rejected", r });
  }
  return vs;
}

// ------------------------------------------------------------------------------------- render

export function renderTree(refit = false) {
  const svg = $("#tree-svg");
  const nodes = treeNodes();
  if (!nodes.length) {
    svg.innerHTML = "";
    renderEmptyCanvas(svg);
    renderColorbar();
    renderStrip();
    return;
  }
  const { pos, parentOf } = layout(nodes);
  positions = new Map([...pos].map(([id, p]) => [id, { x: PADX + p.x * DX, y: PADY + p.y * DY }]));
  const xs = [...positions.values()].map((p) => p.x), ys = [...positions.values()].map((p) => p.y);
  bounds = { x: Math.min(...xs) - PADX, y: Math.min(...ys) - PADY, w: Math.max(...xs) - Math.min(...xs) + 2 * PADX, h: Math.max(...ys) - Math.min(...ys) + 2 * PADY };
  renderColorbar();
  if (!view || refit) fit();

  const q = qualityScale();
  const sel = new Set(selected());
  const best = bestId();
  const parts = [];
  for (const n of nodes) {
    const p = parentOf.get(n.id);
    if (!p) continue;
    const a = positions.get(p), b = positions.get(n.id);
    const mid = b.y - DY / 2;
    parts.push(`<path class="tree-link${n.kind !== "version" ? " rejected" : ""}" d="M${a.x},${a.y + R} V${mid} H${b.x} V${b.y - R}"/>`);
    for (const extra of (n.parents || []).slice(1)) {
      const c = positions.get(extra);
      if (c) parts.push(`<path class="tree-link secondary" d="M${c.x},${c.y + R} C${c.x},${mid} ${b.x},${mid} ${b.x},${b.y - R}"/>`);
    }
  }
  for (const n of nodes) {
    const { x, y } = positions.get(n.id);
    if (n.kind === "rejected") {
      parts.push(`<g class="tree-node rejected" data-id="${esc(n.id)}" data-kind="rejected"><circle class="hit" cx="${x}" cy="${y}" r="${R + 4}"/><circle class="body" cx="${x}" cy="${y}" r="${R - 4}"/><text x="${x}" y="${y + 0.5}" text-anchor="middle" dominant-baseline="central">×</text></g>`);
      continue;
    }
    const t = q.t(n.v.metrics[state.run.defaultMetric]);
    const fill = t === null ? "#e3e3e3" : rdbu(t);
    const ink = t === null ? "#4a4a4a" : inkOn(0.08 + 0.84 * t);
    const ring = sel.has(n.id) ? `<circle class="ring" cx="${x}" cy="${y}" r="${R + 3.5}" stroke="${colorFor(n.id)}"/>` : "";
    const star = n.id === best ? `<text class="star" x="${x + R - 1}" y="${y - R + 1}">★</text>` : "";
    parts.push(`<g class="tree-node" data-id="${esc(n.id)}" data-kind="version" data-annot="tree:${esc(n.v.short)}"><circle class="hit" cx="${x}" cy="${y}" r="${R + 5}"/>${ring}<circle class="body" cx="${x}" cy="${y}" r="${R}" fill="${fill}"/><text class="num" x="${x}" y="${y + 0.5}" fill="${ink}">${n.v.number}</text>${star}</g>`);
  }
  svg.innerHTML = parts.join("");
  applyView();
  renderStrip();
}

function renderEmptyCanvas(svg) {
  svg.setAttribute("viewBox", "0 0 300 200");
  const rs = runStatus();
  const err = rs?.lastError;
  const live = rs && (rs.status === "running" || rs.status === "waiting");
  const msg = err ? "No version was evaluated." : live ? `Iteration ${rs.iteration || 1} is running.` : "No versions yet.";
  svg.innerHTML = `<text x="150" y="90" text-anchor="middle" font-size="12" fill="#7a7a7a">${esc(msg)}</text>` +
    (err ? `<text x="150" y="110" text-anchor="middle" font-size="11" fill="#c72828">The run stopped: ${esc(errorKind(err.kind))}. See the status.</text>`
      : live ? `<text x="150" y="110" text-anchor="middle" font-size="11" fill="#7a7a7a">The first version appears here once it is evaluated.</text>` : "");
}

function renderColorbar() {
  const el = $("#colorbar");
  if (!state.run || !versions().length) { el.innerHTML = ""; return; }
  const q = qualityScale();
  if (!Number.isFinite(q.lo)) { el.innerHTML = ""; return; }
  const stops = Array.from({ length: 11 }, (_, i) => rdbu(i / 10)).join(",");
  const worse = q.meta.direction === "higher" ? q.lo : q.hi;
  const better = q.meta.direction === "higher" ? q.hi : q.lo;
  el.innerHTML = `<div>${esc(q.meta.label)}${q.log ? " (log)" : ""} <span class="q" title="Node colour: the run's default visualization metric. Red is worse, blue is better. ★ marks the reported best version.">?</span></div>
    <div class="bar" style="background:linear-gradient(90deg,${stops})"></div>
    <div class="ends"><span>worse ${fmt(worse)}</span><span>better ${fmt(better)}</span></div>
    <div>★ best · ring = selected</div>`;
}

// ------------------------------------------------------------------------------------- pan, zoom

// Initial view: the whole tree when its nodes stay at least MIN_SCREEN_R px; otherwise that scale,
// centred on the primary version. whole = true (the Fit button) always shows the whole tree.
function fit(whole = false) {
  const svg = $("#tree-svg");
  const W = svg.clientWidth || 300, H = svg.clientHeight || 300;
  const Hfit = Math.max(120, H - ($("#colorbar").offsetHeight || 0));   // keep nodes above the colour legend
  let scale = Math.max(bounds.w / W, bounds.h / Hfit, 1.0);
  if (!whole) scale = Math.min(scale, R / MIN_SCREEN_R);
  const w = W * scale, h = H * scale;
  const focus = positions.get(state.primary) || positions.get(bestId());
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const x = bounds.w <= w || !focus ? bounds.x - (w - bounds.w) / 2 : clamp(focus.x - w / 2, bounds.x, bounds.x + bounds.w - w);
  const y = bounds.h <= h * Hfit / H || !focus ? bounds.y - 4 : clamp(focus.y - h / 2, bounds.y, bounds.y + bounds.h - h * Hfit / H);
  view = { x, y, w, h };
  userView = false;
}
function applyView() {
  if (view) $("#tree-svg").setAttribute("viewBox", `${view.x} ${view.y} ${view.w} ${view.h}`);
}
function zoom(factor, cx, cy) {
  if (!view) return;
  cx ??= view.x + view.w / 2; cy ??= view.y + view.h / 2;
  const w = Math.max(80, Math.min(view.w * factor, 6000));
  const f = w / view.w;
  view = { x: cx - (cx - view.x) * f, y: cy - (cy - view.y) * f, w, h: view.h * f };
  userView = true;
  applyView();
}
function center(id) {
  const p = positions.get(id);
  if (!p || !view) return;
  view = { ...view, x: p.x - view.w / 2, y: p.y - view.h / 3 };
  applyView();
}

function svgPoint(svg, evt) {
  const r = svg.getBoundingClientRect();
  const vb = svg.viewBox.baseVal;
  const s = Math.max(vb.width / r.width, vb.height / r.height);
  const ox = (r.width * s - vb.width) / 2, oy = (r.height * s - vb.height) / 2;
  return { x: vb.x - ox + (evt.clientX - r.left) * s, y: vb.y - oy + (evt.clientY - r.top) * s, s };
}

function bindTree() {
  const svg = $("#tree-svg");
  let drag = null;
  svg.addEventListener("pointerdown", (e) => {
    if (!view || e.button !== 0) return;
    if (state.annotating && e.target instanceof Element && e.target.closest("[data-annot]")) return;
    drag = { x: e.clientX, y: e.clientY, view: { ...view }, moved: false, target: e.target.closest(".tree-node") };
  });
  svg.addEventListener("pointermove", (e) => {
    if (drag) {
      const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
      if (!drag.moved && Math.hypot(dx, dy) > DRAG_PX) {
        drag.moved = true;
        svg.classList.add("dragging");
        svg.setPointerCapture?.(e.pointerId);
      }
      if (drag.moved) {
        const s = svgPoint(svg, e).s;
        view = { ...drag.view, x: drag.view.x - dx * s, y: drag.view.y - dy * s };
        userView = true;
        applyView();
      }
      return;
    }
    const node = e.target.closest(".tree-node");
    if (node && node.dataset.id !== sticky) { sticky = node.dataset.id; renderStrip(); }
  });
  svg.addEventListener("pointerup", (e) => {
    svg.classList.remove("dragging");
    if (svg.hasPointerCapture?.(e.pointerId)) svg.releasePointerCapture(e.pointerId);
    const d = drag; drag = null;
    if (!d || d.moved || state.annotating) return;
    const node = d.target;
    if (!node) return;
    const id = node.dataset.id;
    if (node.dataset.kind !== "version") { sticky = id; renderStrip(); return; }
    emit("tree-used");
    if (e.shiftKey) toggleCompare(id); else setPrimary(id);
  });
  svg.addEventListener("pointercancel", (e) => {
    if (svg.hasPointerCapture?.(e.pointerId)) svg.releasePointerCapture(e.pointerId);
    drag = null;
    svg.classList.remove("dragging");
  });
  // Zoom in proportion to the wheel distance: a trackpad sends many small deltas, a mouse wheel a
  // few large ones (capped per event), and a trackpad pinch arrives as ctrl+wheel with small deltas.
  svg.addEventListener("wheel", (e) => {
    e.preventDefault();
    const p = svgPoint(svg, e);
    const px = e.deltaY * (e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? 400 : 1);
    const d = Math.max(-36, Math.min(36, px));
    zoom(Math.exp(d * (e.ctrlKey ? 0.01 : 0.0022)), p.x, p.y);
  }, { passive: false });
  $("#tree-tools").addEventListener("click", (e) => {
    const act = e.target.closest("[data-act]")?.dataset.act;
    if (act === "fit") { fit(true); applyView(); }
    if (act === "zoom-in") zoom(1 / 1.3);
    if (act === "zoom-out") zoom(1.3);
    if (act === "best") { center(bestId()); sticky = bestId(); renderStrip(); }
  });
  $("#rejected-toggle").addEventListener("change", () => renderTree(true));
}

// ------------------------------------------------------------------------------------- strip

export function renderStrip() {
  const el = $("#hover-strip");
  if (!state.run) { el.innerHTML = ""; return; }
  if (!versions().length) {
    const rs = runStatus();
    el.innerHTML = rs?.lastError ? `<div class="hs-text hs-reject">The run stopped before any version was evaluated.</div>`
      : rs && (rs.status === "running" || rs.status === "waiting") ? `<div class="hs-text">The run is going. Versions appear in the tree as they are evaluated.</div>`
      : `<div class="hs-text">The run recorded no version.</div>`;
    return;
  }
  const id = sticky && (version(sticky) || (sticky.startsWith("rejected") && state.run.rejected.some((r) => r.id === sticky))) ? sticky : state.primary;
  if (id && id.startsWith("rejected")) {
    const r = state.run.rejected.find((x) => x.id === id);
    el.innerHTML = `<div class="hs-head"><span class="hs-id">Rejected attempt · iteration ${r.iteration + 1}</span><span class="hs-metric">parent ${esc(version(r.parent)?.short || "—")}</span></div>
      <div class="hs-text hs-reject" title="${esc(r.detail)}">${esc(r.reason)}</div>`;
    return;
  }
  const v = version(id);
  if (!v) { el.innerHTML = ""; return; }
  const key = state.run.defaultMetric;
  const meta = metricMeta(key);
  const text = firstSentence(v.mapping?.overview || v.notes, 260);
  const isPrimary = id === state.primary;
  const inCompare = state.compare.includes(id);
  const parent = version(v.parents?.[0]);
  const btn = isPrimary ? `<span class="muted" style="font-size:.75rem">Primary version (Explanation and Code show it)</span>`
    : versions().length < 2 ? "" : `<button class="btn" data-strip="${inCompare ? "remove" : "add"}">${inCompare ? "− Remove from comparison" : "+ Compare"}</button><button class="btn ghost" data-strip="inspect">Inspect</button>`;
  el.innerHTML = `<div class="hs-head"><span class="hs-id">${esc(v.short)}${id === bestId() ? " ★" : ""} <span class="muted" style="font-weight:300">· iteration ${v.iteration != null ? v.iteration + 1 : "—"}${parent ? ` · parent ${esc(parent.short)}` : " · root"}</span></span>
    <span class="hs-metric">${esc(meta.label)} ${fmt(v.metrics[key])}</span></div>
    <div class="hs-text">${esc(text)}</div><div class="hs-actions">${btn}</div>`;
  el.querySelectorAll("[data-strip]").forEach((b) => b.addEventListener("click", () => {
    emit("tree-used");
    if (b.dataset.strip === "inspect") setPrimary(id); else toggleCompare(id);
  }));
}

// ------------------------------------------------------------------------------------- graph

export function renderGraph() {
  const svg = $("#graph-svg");
  const vs = versions();
  const key = state.activeMetric;
  const meta = metricMeta(key);
  $("#graph-metric-label").textContent = `Y: ${meta.label}`;
  const W = svg.clientWidth || 300, H = svg.clientHeight || 300;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const pts = vs.map((v, i) => ({ v, x: v.iteration != null ? v.iteration + 1 : i + 1, y: v.metrics[key] })).filter((p) => Number.isFinite(p.y));
  if (!pts.length) {
    svg.innerHTML = `<text x="${W / 2}" y="${H / 2}" text-anchor="middle" font-size="12" fill="#7a7a7a">${vs.length ? "No values for this metric." : "No versions."}</text>`;
    return;
  }
  const ysAll = pts.map((p) => p.y);
  let lo = Math.min(...ysAll), hi = Math.max(...ysAll);
  const logBox = $("#graph-log");
  if (!logBox.dataset.touched) logBox.checked = lo > 0 && hi / lo > 20;
  const log = logBox.checked && lo > 0;
  if (!log) { const pad = (hi - lo) * 0.08 || Math.abs(hi) * 0.1 || 1; lo -= pad; hi += pad; } else { lo /= 1.3; hi *= 1.3; }
  // The colour legend sits in the top-right corner of the panel: keep the points below it.
  const legend = $("#colorbar");
  const m = { l: 46, r: 12, t: Math.max(12, (legend?.offsetHeight || 0) + 10), b: 30 };
  const xMax = Math.max(...pts.map((p) => p.x));
  const sx = scaleFn(0.5, xMax + 0.5, m.l, W - m.r);
  const sy = scaleFn(lo, hi, H - m.b, m.t, log);
  const q = qualityScale();
  const sel = new Set(selected());
  const parts = [`<g class="graph-axis">`];
  for (const t of niceTicks(lo, hi, 5, log)) parts.push(`<line x1="${m.l}" x2="${W - m.r}" y1="${sy(t)}" y2="${sy(t)}" stroke-dasharray="2 3"/><text x="${m.l - 5}" y="${sy(t) + 3}" text-anchor="end">${fmt(t, 2)}</text>`);
  const xt = niceTicks(1, xMax, Math.min(8, xMax)).filter((t) => Number.isInteger(t));
  for (const t of xt) parts.push(`<text x="${sx(t)}" y="${H - m.b + 14}" text-anchor="middle">${t}</text>`);
  parts.push(`<text x="${(m.l + W - m.r) / 2}" y="${H - 4}" text-anchor="middle">Iteration</text></g>`);
  const byId = new Map(pts.map((p) => [p.v.id, p]));
  for (const p of pts) {
    const par = byId.get(p.v.parents?.[0]);
    if (par) parts.push(`<line x1="${sx(par.x)}" y1="${sy(par.y)}" x2="${sx(p.x)}" y2="${sy(p.y)}" stroke="#d6d6d6" stroke-width="1"/>`);
  }
  for (const p of pts) {
    const t = q.t(p.v.metrics[state.run.defaultMetric]);
    const fill = t === null ? "#e3e3e3" : rdbu(t);
    const ring = sel.has(p.v.id) ? `<circle cx="${sx(p.x)}" cy="${sy(p.y)}" r="9" fill="none" stroke="${colorFor(p.v.id)}" stroke-width="3"/>` : "";
    const star = p.v.id === bestId() ? `<text x="${sx(p.x) + 6}" y="${sy(p.y) - 6}" font-size="11">★</text>` : "";
    parts.push(`<g class="tree-node" data-id="${esc(p.v.id)}" data-kind="version" data-annot="graph:${esc(p.v.short)}">${ring}<circle class="body" cx="${sx(p.x)}" cy="${sy(p.y)}" r="5.5" fill="${fill}"/>${star}</g>`);
  }
  svg.innerHTML = parts.join("");
}

function bindGraph() {
  const svg = $("#graph-svg");
  svg.addEventListener("pointermove", (e) => {
    const node = e.target.closest(".tree-node");
    if (node && node.dataset.id !== sticky) { sticky = node.dataset.id; renderStrip(); }
  });
  svg.addEventListener("click", (e) => {
    if (state.annotating) return;
    const node = e.target.closest(".tree-node");
    if (!node) return;
    emit("tree-used");
    if (e.shiftKey) toggleCompare(node.dataset.id); else setPrimary(node.dataset.id);
  });
  $("#graph-log").addEventListener("change", (e) => { e.target.dataset.touched = "1"; renderGraph(); });
}

function renderLeftMeta() {
  const el = $("#left-run-meta");
  const info = state.run?.info;
  if (!el || !info) { if (el) el.hidden = true; return; }
  const videoOn = info.analysisMedia === "video";
  const parts = [];
  if (info.agent) parts.push(`<span>${esc(info.agent)}</span>`);
  parts.push(`<span class="meta-badge${videoOn ? " on" : ""}" title="Whether --analysis-media video was enabled for agent calls">Video mode: ${esc(videoModeLabel(info))}</span>`);
  if (info.metricsFeedback === "minimal") {
    parts.push(`<span class="meta-badge" title="Validation diagnostics withheld beyond RMSE">minimal metrics</span>`);
  }
  el.innerHTML = parts.join("");
  el.hidden = parts.length === 0;
}

export function renderLeft(refit = false) {
  const tree = state.leftTab === "tree";
  $("#tree-svg").style.display = tree ? "" : "none";
  $("#graph-svg").style.display = tree ? "none" : "";
  $("#tree-tools").hidden = !tree;
  $("#graph-tools").hidden = tree;
  $("#left-canvas").classList.toggle("graph", !tree);
  renderLeftMeta();
  if (tree) renderTree(refit); else { renderGraph(); renderColorbar(); renderStrip(); }
}

export function initLeft() {
  bindTree();
  bindGraph();
  $("#left-tabs").addEventListener("click", (e) => {
    const b = e.target.closest("button[data-tab]");
    if (!b) return;
    state.leftTab = b.dataset.tab;
    $("#left-tabs").querySelectorAll("button").forEach((x) => x.classList.toggle("active", x === b));
    renderLeft();
  });
  on("selection", () => { sticky = state.primary; renderLeft(); });
  on("metric", () => { if (state.leftTab === "graph") renderGraph(); });
  on("run", (detail) => {
    // A refresh of the open run keeps the hovered version and, after a pan or zoom, the view.
    if (!detail?.refresh) { sticky = null; view = null; $("#graph-log").dataset.touched = ""; }
    $("#rejected-count").textContent = state.run.rejected.length;
    $("#rejected-toggle-wrap").hidden = !state.run.rejected.length;
    renderLeft(!detail?.refresh || !userView);
  });
  on("status", () => { if (!versions().length) renderLeft(); });
  window.addEventListener("resize", () => renderLeft(true));
}

export function onLeftResize() { renderLeft(true); }
export { emit };
