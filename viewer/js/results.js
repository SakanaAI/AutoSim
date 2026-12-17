// Results tab: field or series view of the selected versions, metric over the forecast, metrics table.

import { delta, $, esc, fmt, pct, lut, viridisRgb, rdbuRgb, niceTicks, scaleFn } from "./util.js";
import { runStatus, errorKind, stepLabel, statusWord, staleSeconds } from "./status.js";
import { state, on, emit, versions, version, metricMeta, selected, colorFor, toggleCompare, setActiveMetric, parentOf, bestId } from "./state.js";

const VIRIDIS = lut(viridisRgb);
const RDBU = lut((t) => rdbuRgb(1 - t)); // red = simulation above data, blue = below
const cache = new Map();                  // decoded frame stacks
const play = { step: 0, timer: null, playing: true, field: 0, sample: 0, inputIdx: 0, channelView: "all" };
let foldState = { fields: true, curve: true, table: true };
const tableOpen = {};                     // metric group -> all rows shown

// Metric groups in table and dropdown order: [group, heading, name in "Show N more ... metrics"].
const GROUPS = [["validation", "Validation", "validation"], ["train", "Training", "training"], ["test", "Held-out test", "held-out test"]];
const TABLE_ROWS = 5;                     // rows per group before "Show N more"

// ----------------------------------------------------------------------------------- decoding

function decodeSprite(uri, w, h, steps) {
  if (cache.has(uri)) return cache.get(uri);
  const p = new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => {
      const c = document.createElement("canvas");
      c.width = img.width; c.height = img.height;
      const ctx = c.getContext("2d", { willReadFrequently: true });
      ctx.drawImage(img, 0, 0);
      const data = ctx.getImageData(0, 0, img.width, img.height).data;
      const out = new Uint8Array(img.width * img.height);
      for (let i = 0; i < out.length; i++) out[i] = data[i * 4];
      resolve({ data: out, w, h, steps: Math.min(steps, Math.floor(img.height / h)) });
    };
    img.onerror = reject;
    img.src = uri;
  });
  cache.set(uri, p);
  return p;
}

function loadRollout(vid) {
  const key = `${state.runKey}|${vid}`;
  if (!cache.has(key)) cache.set(key, fetch(`data/${state.runKey}/rollout/${encodeURIComponent(vid)}.json`).then((r) => (r.ok ? r.json() : null)).catch(() => null));
  return cache.get(key);
}

// ----------------------------------------------------------------------------------- render

export function renderResults() {
  const pane = $("#pane-results");
  stopTimer();
  if (!state.run) { pane.innerHTML = ""; return; }
  const rs = runStatus();
  const prim = version(state.primary);
  if (!prim && !versions().length) { pane.innerHTML = statusCard(rs); return; }
  if (!prim) { pane.innerHTML = `<div class="empty-state"><h3>No version selected</h3><p>Click a version in the tree.</p></div>`; return; }
  const chips = selected().map((id, i) => {
    const v = version(id);
    const close = i === 0 ? (state.compare.length ? `<button data-close="${esc(id)}" title="Remove; the next version becomes primary">×</button>` : "") : `<button data-close="${esc(id)}" title="Remove from the comparison">×</button>`;
    return `<span class="chip${i === 0 ? " primary" : ""}"><span class="sw" style="background:${colorFor(id)}"></span>${esc(v.short)}${id === bestId() ? " ★" : ""}<span class="role">${i === 0 ? "primary" : ""}</span>${close}</span>`;
  }).join("");
  const runningNote = statusBanner(rs);

  pane.innerHTML = `
    <div class="res-head"><div class="chips">${chips}</div></div>
    ${runningNote}
    <details class="fold" id="fold-fields" ${foldState.fields ? "open" : ""}><summary><span class="fold-title">Results visualization</span></summary><div class="fold-body" id="fields"></div></details>
    <details class="fold" id="fold-curve" ${foldState.curve ? "open" : ""}><summary><span class="fold-title curve-title"><select id="curve-metric" class="metric-select" aria-label="Metric to plot">${metricOptions()}</select><span id="curve-tail">${curveTail()}</span></span></summary><div class="fold-body" id="curve"></div></details>
    <details class="fold" id="fold-table" ${foldState.table ? "open" : ""}><summary><span class="fold-title">Metrics</span></summary><div class="fold-body" id="mtable"></div></details>`;
  pane.querySelectorAll("[data-close]").forEach((b) => b.addEventListener("click", () => toggleCompare(b.dataset.close)));
  for (const k of Object.keys(foldState)) $(`#fold-${k}`, pane).addEventListener("toggle", (e) => { foldState[k] = e.target.open; });
  bindMetricSelect();
  renderFields();
  renderCurve();
  renderTable();
}

// The metric dropdown sits in the summary of the curve fold. Space and Enter on it must not
// toggle the fold (Chrome toggles the parent details on keyup).
function bindMetricSelect() {
  const sel = $("#curve-metric");
  sel.addEventListener("change", () => { revealInTable(sel.value); setActiveMetric(sel.value); });
  sel.addEventListener("keyup", (e) => { if (e.key === " " || e.key === "Enter") e.preventDefault(); });
  sel.closest("summary").addEventListener("click", (e) => { if (e.target.closest(".metric-select")) e.preventDefault(); });
  fitSelect(sel);
  document.fonts?.ready.then(() => fitSelect(sel));
}

// A native select is as wide as its longest option; size it to the selected label instead.
const measureCtx = document.createElement("canvas").getContext("2d");
function fitSelect(sel) {
  if (!sel.isConnected) return;
  const cs = getComputedStyle(sel);
  measureCtx.font = `${cs.fontWeight} ${cs.fontSize} ${cs.fontFamily}`;
  const w = measureCtx.measureText(sel.options[sel.selectedIndex]?.text || "").width;
  sel.style.width = w ? `${Math.ceil(w) + 30}px` : "";
}

function metricOptions() {
  const key = state.activeMetric;
  const listed = GROUPS.some(([g]) => rankedMetrics(g).some((m) => m.key === key));
  return (listed ? "" : `<option value="${esc(key)}" selected>${esc(metricMeta(key).label)}</option>`) + GROUPS.map(([g, heading]) => {
    const ms = rankedMetrics(g);
    if (!ms.length) return "";
    const suffix = g === "validation" ? "" : ` (${heading.toLowerCase()})`;
    return `<optgroup label="${heading}">${ms.map((m) => `<option value="${esc(m.key)}" ${m.key === key ? "selected" : ""}>${esc(m.label + suffix)}</option>`).join("")}</optgroup>`;
  }).join("");
}

function curveTail() {
  return curveSource(state.activeMetric).type === "scalar" ? "by version" : "over the forecast";
}

// A metric change redraws only the curve and the table; the data view keeps playing.
function onMetric() {
  const sel = $("#curve-metric");
  if (!sel || !$("#curve") || !$("#mtable")) return renderResults();
  if (![...sel.options].some((o) => o.value === state.activeMetric)) sel.innerHTML = metricOptions();
  sel.value = state.activeMetric;
  fitSelect(sel);
  $("#curve-tail").textContent = curveTail();
  renderCurve();
  renderTable();
}

// ----------------------------------------------------------------------------------- fields

// Views of the data panel: the problem's own modules and generated views first, then the standard view.
function viewOptions(r) {
  const run = state.run, gv = run.generatedViews, opts = [];
  if (gv?.viewer && r) opts.push({ id: "app-module", label: "Application view", note: "The viewer module shipped with the application.", src: `../data/${state.runKey}/${gv.viewer}` });
  if (gv && Object.values(gv.versions).some((v) => v.views.some((w) => w.files.length || w.error))) opts.push({ id: "generated", label: "Generated views", note: "Plots and animations that the application's view functions wrote for each version during the run." });
  if (r) opts.push({ id: "standard", label: "Standard", note: "The generic view for this kind of data." });
  return opts;
}

function renderFields() {
  const outer = $("#fields");
  const r = state.run.rollout;
  stopTimer();
  const opts = viewOptions(r);
  if (!opts.length) {
    outer.innerHTML = `<div class="empty-state"><h3>No rollout data for this run</h3><p class="muted">The run directory holds no stored rollouts (<code>rollouts/&lt;version&gt;.npz</code>) and no generated views, so only metrics are shown. The application's view functions (<code>views/&lt;dataset&gt;.py</code>) draw a custom view here.</p></div>`;
    return;
  }
  if (opts.length === 1 && opts[0].id === "standard") return renderStandard(outer, r);
  if (!opts.some((o) => o.id === play.view)) play.view = opts[0].id;
  const cur = opts.find((o) => o.id === play.view);
  outer.innerHTML = `<div class="controls"><span class="muted">View</span><span class="seg">${opts.map((o) => `<button data-view="${o.id}" class="${o.id === cur.id ? "on" : ""}">${esc(o.label)}</button>`).join("")}</span><span class="muted" style="font-size:.75rem">${esc(cur.note)}</span></div><div id="fields-body"></div>`;
  outer.querySelectorAll("[data-view]").forEach((b) => b.addEventListener("click", () => { play.view = b.dataset.view; renderFields(); }));
  const host = $("#fields-body");
  if (cur.id === "standard") return renderStandard(host, r);
  if (cur.id === "generated") return renderGenerated(host);
  return renderCustom(host, r, cur);
}

// Generated views: one block per view, the selected versions side by side.
function renderGenerated(host) {
  const gv = state.run.generatedViews;
  const ids = selected();
  const names = gv.views.length ? gv.views : [...new Map(Object.values(gv.versions).flatMap((v) => v.views).map((w) => [w.name, w])).values()];
  const fileHtml = (f, title) => {
    const src = `data/${state.runKey}/${f.path}`;
    if (f.kind === "image") return `<img src="${esc(src)}" alt="${esc(title)}" loading="lazy">`;
    if (f.kind === "video") return `<video src="${esc(src)}" controls autoplay loop muted playsinline></video>`;
    return `<a href="${esc(src)}" target="_blank" rel="noopener">${esc(f.path.split("/").pop())}</a>`;
  };
  host.innerHTML = names.map((n) => `<div class="gen-view" data-annot="results:view:${esc(n.name)}"><h4>${esc(n.title || n.name)}</h4><div class="gen-grid">${ids.map((id) => {
    const rec = gv.versions[id];
    const w = rec?.views.find((x) => x.name === n.name);
    const body = !rec ? `<div class="muted">No views for this version.</div>`
      : rec.error ? `<div class="err-text">No view ran: ${esc(rec.error)}</div>`
      : !w ? `<div class="muted">This view was not run for this version.</div>`
      : w.error ? `<div class="err-text">The view failed: ${esc(w.error)}</div>`
      : `${w.files.filter((f) => f.kind === "image" || f.kind === "video").map((f) => fileHtml(f, n.title)).join("")}<div class="gen-files">${w.files.filter((f) => f.kind !== "image" && f.kind !== "video").map((f) => fileHtml(f, n.title)).join(" · ")}</div>${w.caption ? `<div class="muted gen-cap">${esc(w.caption)}</div>` : ""}`;
    return `<figure><figcaption><span class="sw" style="background:${colorFor(id)}"></span>${esc(version(id)?.short || rec?.label || id)}</figcaption>${body}</figure>`;
  }).join("")}</div></div>`).join("");
}

function renderStandard(host, r) {
  if (r.kind === "field2d") return renderField2d(host, r);
  if (r.kind === "series") return renderSeries(host, r);
  if (r.kind === "clip") return renderClips(host, r);
  if (r.kind === "profile1d") return renderProfile1d(host, r);
  if (r.kind === "predict1d") return renderPredict1d(host, r);
  if (r.kind === "predict2d") return renderPredict2d(host, r);
}

// Generic view of 1D profiles: data, start profile and simulations at one lead, with a lead slider.
function renderProfile1d(host, r) {
  play.sample = Math.min(play.sample, r.samples.length - 1);
  const s = r.samples[play.sample];
  const ids = selected().filter((id) => r.pred[id]?.[play.sample]);
  const steps = r.steps;
  play.step = Math.min(play.step, steps - 1);
  const playHtml = `<span class="play-group"><button class="btn" id="play-btn">${play.playing ? "Pause" : "Play"}</button><input type="range" id="play-slider" min="0" max="${steps - 1}" value="${play.step}"><span class="step" id="play-step"></span></span>`;
  host.innerHTML = controlsHtml(r, playHtml) + `<div class="legend"><span><i style="border-color:#1c2026"></i>Observed</span>${s.start ? `<span><i class="dash"></i>Last observed input</span>` : ""}${ids.map((id) => `<span><i style="border-color:${colorFor(id)}"></i>${esc(version(id).short)}</span>`).join("")}</div><div id="profile-chart" data-annot="results:profile"></div>`;
  bindControls(() => renderFields());
  const draw = () => {
    const t = play.step;
    $("#play-step").textContent = `${r.timeUnit === "week" ? "week" : "step"} ${t + 1} / ${steps}`;
    $("#play-slider").value = t;
    $("#profile-chart").innerHTML = lineChart({ xs: r.x, height: 260, xLabel: r.xLabel, yLabel: r.yLabel, series: [
      ...(s.start ? [{ y: s.start, cls: "baseline", label: "Last observed input" }] : []),
      { y: s.truth[t], cls: "observed" },
      ...ids.map((id) => ({ y: r.pred[id][play.sample][t], color: colorFor(id), id })),
    ] });
  };
  draw();
  const start = () => { stopTimer(); play.timer = setInterval(() => { play.step = (play.step + 1) % steps; draw(); }, 450); };
  if (play.playing) start();
  $("#play-btn").addEventListener("click", (e) => { play.playing = !play.playing; e.target.textContent = play.playing ? "Pause" : "Play"; if (play.playing) start(); else stopTimer(); });
  $("#play-slider").addEventListener("input", (e) => { play.playing = false; stopTimer(); $("#play-btn").textContent = "Play"; play.step = +e.target.value; draw(); });
}

// An application view module (views/<dataset>.js of the application, listed in views/manifest.json)
// exports render(host, ctx).
async function renderCustom(host, r, cv) {
  host.innerHTML = `<div class="chart-note">Loading ${esc(cv.label)}…</div>`;
  try {
    const mod = await import(cv.src);
    if (!host.isConnected) return;
    mod.render(host, {
      run: state.run, rollout: r, ids: selected(), primary: state.primary, version, colorFor, params: cv.params || {},
      sample: play.sample, setSample: (k) => { play.sample = k; },
      // Shared playback position and state, so adding a version keeps the frame and the play state.
      get step() { return play.step; }, setStep: (t) => { play.step = t; },
      get playing() { return play.playing; }, setPlaying: (on) => { play.playing = on; },
      startTimer: (fn, ms) => { stopTimer(); play.timer = setInterval(fn, ms); }, stopTimer,
      lineChart, esc, fmt,
    });
  } catch (err) {
    host.innerHTML = `<div class="empty">The view "${esc(cv.label)}" failed to load: ${esc(err.message)}</div>`;
  }
}

function controlsHtml(r, extra = "") {
  const fieldOpts = (r.fields || r.channels).map((f, i) => `<option value="${i}" ${i === play.field ? "selected" : ""}>${esc(f)}</option>`).join("");
  const samples = r.samples || r.cases;
  const sampleOpts = samples.map((s, i) => `<option value="${i}" ${i === play.sample ? "selected" : ""}>${esc(s.label)}</option>`).join("");
  return `<div class="controls">
    <label>Field <select id="ctl-field">${fieldOpts}</select></label>
    <label>${r.kind === "series" ? "Example" : r.kind === "profile1d" ? "Window" : "Trajectory"} <select id="ctl-sample">${sampleOpts}</select></label>${extra}</div>`;
}

function bindControls(rerender) {
  $("#ctl-field")?.addEventListener("change", (e) => { play.field = +e.target.value; rerender(); });
  $("#ctl-sample")?.addEventListener("change", (e) => { play.sample = +e.target.value; rerender(); });
}

async function renderField2d(host, r) {
  play.field = Math.min(play.field, r.fields.length - 1);
  play.sample = Math.min(play.sample, r.samples.length - 1);
  const s = r.samples[play.sample];
  const ids = selected();
  const c = play.field;
  const steps = s.steps;
  play.step = Math.min(play.step, steps - 1);
  const rowsHtml = ids.map((id, i) => {
    const v = version(id);
    const has = r.versionsWithRollout.includes(id);
    const close = i === 0 ? "" : `<button data-close="${esc(id)}">× remove</button>`;
    const label = `<div class="rowlabel" style="border-color:${colorFor(id)}"><span>${esc(v.short)}${i === 0 ? " · primary" : ""}</span><span class="escale" data-escale="${esc(id)}"></span>${close}</div>`;
    // Every row repeats the observed data, so each version sits next to it.
    const dataCell = `<div class="field-cell"><canvas data-role="data" data-id="${esc(id)}" data-annot="results:field:data"></canvas></div>`;
    if (!has) return `${label}${dataCell}<div class="field-cell" style="grid-column: span 2"><div class="empty">No stored rollout for ${esc(v.short)}.</div></div>`;
    return `${label}${dataCell}<div class="field-cell"><canvas data-role="sim" data-id="${esc(id)}" data-annot="results:field:sim:${esc(v.short)}"></canvas></div><div class="field-cell"><canvas data-role="err" data-id="${esc(id)}" data-annot="results:field:error:${esc(v.short)}"></canvas></div>`;
  }).join("");
  const [lo, hi] = s.range[c];
  host.style.setProperty("--field-h", `${Math.round(Math.min(360, Math.max(200, 240 * Math.sqrt(s.height / s.width))))}px`);
  const playHtml = `<span class="play-group"><button class="btn" id="play-btn">${play.playing ? "Pause" : "Play"}</button><input type="range" id="play-slider" min="0" max="${steps - 1}" value="${play.step}"><span class="step" id="play-step"></span></span>`;
  host.innerHTML = controlsHtml(r, playHtml) + `<div class="readout" id="readout">Hover a field to read values.</div>
    <div class="field-grid">
      <div></div><div class="colhead">Data (observed)</div><div class="colhead">Simulation</div><div class="colhead">Error = simulation − data</div>
      <div></div><div class="cbar"><span>${fmt(lo, 2)}</span><canvas id="cb-data" width="90" height="1"></canvas><span>${fmt(hi, 2)}</span></div>
      <div class="cbar"><span>${fmt(lo, 2)}</span><canvas id="cb-sim" width="90" height="1"></canvas><span>${fmt(hi, 2)}</span></div>
      <div class="cbar"><span id="cb-err-lo"></span><canvas id="cb-err" width="90" height="1"></canvas><span id="cb-err-hi"></span></div>
      ${rowsHtml}
    </div>`;
  for (const [id, table] of [["cb-data", VIRIDIS], ["cb-sim", VIRIDIS], ["cb-err", RDBU]]) paintBar($(`#${id}`), table);
  bindControls(() => renderFields());
  host.querySelectorAll("[data-close]").forEach((b) => b.addEventListener("click", () => toggleCompare(b.dataset.close)));

  const truth = await decodeSprite(s.truth[c], s.width, s.height, steps);
  // Each version's error frames are encoded around zero on their own scale (128 is zero, 1 and 255
  // are -scale and +scale, 0 is not finite). The rows share the largest scale of the shown versions,
  // so equal colours mean equal errors; each row states its own range.
  const preds = new Map(), errs = new Map(), scales = new Map();
  await Promise.all(ids.filter((id) => r.versionsWithRollout.includes(id)).map(async (id) => {
    const ro = await loadRollout(id);
    const ps = ro?.samples?.[play.sample];
    if (!ps) return;
    preds.set(id, await decodeSprite(ps.pred[c], s.width, s.height, steps));
    if (ps.error?.[c]) { errs.set(id, await decodeSprite(ps.error[c], s.width, s.height, steps)); scales.set(id, ps.errorScale[c]); }
  }));
  if (!host.isConnected || !$("#play-slider")) return;
  const span = (hi - lo) / 255;
  const shared = Math.max(0, ...scales.values());
  $("#cb-err-lo").textContent = `−${fmt(shared, 2)}`;
  $("#cb-err-hi").textContent = `+${fmt(shared, 2)}`;
  host.querySelectorAll("[data-escale]").forEach((el) => {
    const sc = scales.get(el.dataset.escale);
    el.textContent = sc === undefined ? "" : `error within ±${fmt(sc, 2)}`;
  });
  const errorAt = (id, k) => {
    const q = errs.get(id)?.data[k];
    return q ? ((q - 128) / 127) * scales.get(id) : NaN;
  };
  const flip = r.origin === "lower";
  const draw = () => {
    const t = play.step;
    $("#play-step").textContent = `step ${t + 1} / ${steps}`;
    $("#play-slider").value = t;
    host.querySelectorAll("canvas[data-role]").forEach((cv) => {
      const role = cv.dataset.role;
      const W = s.width, H = s.height;
      if (cv.width !== W) { cv.width = W; cv.height = H; }
      const ctx = cv.getContext("2d");
      const img = ctx.createImageData(W, H);
      const off = t * W * H;
      const pred = preds.get(cv.dataset.id);
      for (let y = 0; y < H; y++) {
        const sy = flip ? H - 1 - y : y;
        for (let x = 0; x < W; x++) {
          const k = off + sy * W + x;
          let r0, g0, b0;
          if (role === "data") { const q = truth.data[k] * 3; r0 = VIRIDIS[q]; g0 = VIRIDIS[q + 1]; b0 = VIRIDIS[q + 2]; }
          else if (!pred || t >= pred.steps) { r0 = g0 = b0 = 240; }
          else if (role === "sim") { const q = pred.data[k] * 3; r0 = VIRIDIS[q]; g0 = VIRIDIS[q + 1]; b0 = VIRIDIS[q + 2]; }
          else {
            const e = errorAt(cv.dataset.id, k);
            if (!Number.isFinite(e)) { r0 = g0 = b0 = 160; }
            else {
              const q = Math.max(0, Math.min(255, Math.round(127.5 + (shared > 0 ? e / shared : 0) * 127.5))) * 3;
              r0 = RDBU[q]; g0 = RDBU[q + 1]; b0 = RDBU[q + 2];
            }
          }
          const o = (y * W + x) * 4;
          img.data[o] = r0; img.data[o + 1] = g0; img.data[o + 2] = b0; img.data[o + 3] = 255;
        }
      }
      ctx.putImageData(img, 0, 0);
    });
  };
  draw();
  const tick = () => { play.step = (play.step + 1) % steps; draw(); };
  const start = () => { stopTimer(); play.timer = setInterval(tick, 180); };
  if (play.playing) start();
  $("#play-btn").addEventListener("click", (e) => {
    play.playing = !play.playing;
    e.target.textContent = play.playing ? "Pause" : "Play";
    if (play.playing) start(); else stopTimer();
  });
  $("#play-slider").addEventListener("input", (e) => { play.playing = false; stopTimer(); $("#play-btn").textContent = "Play"; play.step = +e.target.value; draw(); });
  host.querySelectorAll("canvas[data-role]").forEach((cv) => {
    cv.addEventListener("click", () => { if (state.annotating) return; play.playing = false; stopTimer(); $("#play-btn").textContent = "Play"; });
    cv.addEventListener("mousemove", (e) => {
      const rect = cv.getBoundingClientRect();
      const x = Math.floor(((e.clientX - rect.left) / rect.width) * s.width);
      const yv = Math.floor(((e.clientY - rect.top) / rect.height) * s.height);
      const y = flip ? s.height - 1 - yv : yv;
      const k = play.step * s.width * s.height + y * s.width + x;
      const d = lo + truth.data[k] * span;
      const id = preds.has(cv.dataset.id) ? cv.dataset.id : state.primary;
      const pred = preds.get(id);
      const sv = pred ? lo + pred.data[k] * span : NaN;
      $("#readout").textContent = `row ${y}, column ${x} · data ${fmt(d, 3)} · simulation ${fmt(sv, 3)} · error ${fmt(errorAt(id, k), 2)}`;
    });
  });
}

function paintBar(cv, table) {
  if (!cv) return;
  const ctx = cv.getContext("2d");
  const img = ctx.createImageData(90, 1);
  for (let x = 0; x < 90; x++) { const q = Math.round((x / 89) * 255) * 3; img.data.set([table[q], table[q + 1], table[q + 2], 255], x * 4); }
  ctx.putImageData(img, 0, 0);
}

function stopTimer() { if (play.timer) { clearInterval(play.timer); play.timer = null; } }

function renderSeries(host, r) {
  play.field = Math.min(play.field, r.channels.length - 1);
  play.sample = Math.min(play.sample, r.cases.length - 1);
  const c = play.field, k = play.sample;
  const ids = selected();
  const obs = r.caseTarget[k].map((row) => row[c]);
  const lines = ids.filter((id) => r.casePred[id]).map((id) => ({ id, color: colorFor(id), y: r.casePred[id][k].map((row) => row[c]) }));
  const missing = ids.filter((id) => !r.casePred[id]).map((id) => version(id).short);
  const xs = obs.map((_, i) => xOf(r, i));
  host.innerHTML = controlsHtml(r) + `
    <div class="legend"><span><i style="border-color:#1c2026"></i>Observed</span>${lines.map((l) => `<span><i style="border-color:${l.color}"></i>${esc(version(l.id).short)}</span>`).join("")}</div>
    <div data-annot="results:series:${esc(r.channels[c])}">${lineChart({ xs, series: [{ y: obs, cls: "observed" }, ...lines.map((l) => ({ y: l.y, color: l.color, id: l.id }))], height: 230, xLabel: state.run.timeLabel, yLabel: `${r.channels[c]}` })}</div>
    <div class="chart-note">Residual (simulation − observed)</div>
    ${lineChart({ xs, series: lines.map((l) => ({ y: l.y.map((v, i) => v - obs[i]), color: l.color, id: l.id })), height: 110, zero: true, xLabel: "" })}
    ${missing.length ? `<div class="chart-note">No stored predictions for ${esc(missing.join(", "))}.</div>` : ""}
    <div class="chart-note">${r.cases.length} validation examples are stored with the run; the metric plot below uses all ${r.nExamples}.</div>`;
  bindControls(() => renderFields());
}

function renderClips(host, r) {
  const ids = selected();
  host.innerHTML = `<div class="chart-note">${esc(r.clipLayout)}. Shift+click versions to stack their clips.</div>` + ids.map((id, i) => {
    const v = version(id);
    const src = r.clips[id];
    const close = i === 0 ? "" : `<button data-close="${esc(id)}">× remove</button>`;
    return `<div class="clip-row"><div class="field-grid" style="display:block"><div class="rowlabel" style="border-color:${colorFor(id)}"><span>${esc(v.short)}${i === 0 ? " · primary" : ""}</span>${close}</div></div>
      ${src ? `<video src="data/${esc(state.runKey)}/${esc(src)}" muted loop autoplay playsinline controls data-annot="results:clip:${esc(v.short)}"></video>` : `<div class="empty">No clip for ${esc(v.short)}.</div>`}</div>`;
  }).join("") + `<button class="btn" id="clips-sync">Restart all clips together</button>`;
  host.querySelectorAll("[data-close]").forEach((b) => b.addEventListener("click", () => toggleCompare(b.dataset.close)));
  $("#clips-sync").addEventListener("click", () => host.querySelectorAll("video").forEach((vd) => { vd.currentTime = 0; vd.play(); }));
}

const SCATTERS = new Map();
let scatterSeq = 0;

function scatterPlot({ xVals, pointsSeries, height = 225, diagonal = false, zeroLine = false, xLabel = "", yLabel = "", title = "", indices = [] }) {
  const W = 440, H = height, m = { l: 54, r: 14, t: 18, b: 36 };
  const xs = [], ys = [];
  for (let i = 0; i < xVals.length; i++) {
    const xv = xVals[i];
    if (!Number.isFinite(xv)) continue;
    for (const s of pointsSeries) {
      const yv = s.y[i];
      if (Number.isFinite(yv)) { xs.push(xv); ys.push(yv); }
    }
  }
  if (!xs.length) return `<div class="chart-note">No finite points for ${esc(title || yLabel)}.</div>`;
  let xLo = Math.min(...xs), xHi = Math.max(...xs);
  let yLo = Math.min(...ys, zeroLine ? 0 : Infinity), yHi = Math.max(...ys, zeroLine ? 0 : -Infinity);
  if (diagonal) { const lo = Math.min(xLo, yLo), hi = Math.max(xHi, yHi); xLo = yLo = lo; xHi = yHi = hi; }
  const pxPad = (xHi - xLo) * 0.06 || Math.abs(xLo) * 0.1 || 1;
  const pyPad = (yHi - yLo) * 0.06 || Math.abs(yLo) * 0.1 || 1;
  xLo -= pxPad; xHi += pxPad; yLo -= pyPad; yHi += pyPad;
  const sx = scaleFn(xLo, xHi, m.l, W - m.r);
  const sy = scaleFn(yLo, yHi, H - m.b, m.t);
  const sid = ++scatterSeq;
  SCATTERS.set(sid, { xVals, pointsSeries, indices, xLabel, yLabel, sx, sy, W, H, m });
  if (SCATTERS.size > 80) SCATTERS.delete(SCATTERS.keys().next().value);
  const parts = [`<div class="scatter-wrap" data-sid="${sid}">`];
  if (title) parts.push(`<div class="chart-note" style="margin-bottom:2px"><b>${esc(title)}</b></div>`);
  parts.push(`<svg class="chart" viewBox="0 0 ${W} ${H}" style="max-height:${Math.round(H * 1.35)}px"><g class="grid">`);
  for (const t of niceTicks(yLo, yHi, 5)) parts.push(`<line x1="${m.l}" x2="${W - m.r}" y1="${sy(t)}" y2="${sy(t)}"/>`);
  parts.push(`</g><g class="axis">`);
  for (const t of niceTicks(yLo, yHi, 5)) parts.push(`<text x="${m.l - 6}" y="${sy(t) + 3}" text-anchor="end">${fmt(t, 3)}</text>`);
  for (const t of niceTicks(xLo, xHi, 6)) parts.push(`<text x="${sx(t)}" y="${H - m.b + 13}" text-anchor="middle">${fmt(t, 3)}</text>`);
  parts.push(`<line x1="${m.l}" x2="${W - m.r}" y1="${H - m.b}" y2="${H - m.b}"/>`);
  if (xLabel) parts.push(`<text x="${(m.l + W - m.r) / 2}" y="${H - 4}" text-anchor="middle">${esc(xLabel)}</text>`);
  if (yLabel) parts.push(`<text x="12" y="${(m.t + H - m.b) / 2}" text-anchor="middle" transform="rotate(-90 12 ${(m.t + H - m.b) / 2})">${esc(yLabel)}</text>`);
  if (diagonal) parts.push(`<line x1="${sx(xLo)}" x2="${sx(xHi)}" y1="${sy(xLo)}" y2="${sy(xHi)}" stroke="#8c8c8c" stroke-dasharray="5 4"/>`);
  if (zeroLine) parts.push(`<line x1="${m.l}" x2="${W - m.r}" y1="${sy(0)}" y2="${sy(0)}" stroke="#8c8c8c" stroke-dasharray="4 3"/>`);
  parts.push(`</g>`);
  const radius = xVals.length > 250 ? 2.4 : 3.2;
  for (const s of pointsSeries) {
    parts.push(`<g fill="${s.color}" fill-opacity="0.72">`);
    for (let i = 0; i < xVals.length; i++) {
      const xv = xVals[i], yv = s.y[i];
      if (Number.isFinite(xv) && Number.isFinite(yv)) parts.push(`<circle cx="${sx(xv).toFixed(1)}" cy="${sy(yv).toFixed(1)}" r="${radius}"/>`);
    }
    parts.push(`</g>`);
  }
  parts.push(`<circle class="hover-pt" cx="0" cy="0" r="4.5" fill="none" stroke="#1c2026" stroke-width="1.4" visibility="hidden"/></svg><div class="chart-tip" hidden></div></div>`);
  return parts.join("");
}

function renderPredict1d(host, r) {
  const outputs = r.outputs || [];
  const feats = r.inputFeatures || [];
  play.field = Math.min(play.field, Math.max(0, outputs.length - 1));
  play.inputIdx = Math.min(play.inputIdx, Math.max(0, feats.length - 1));
  play.sample = Math.min(play.sample, Math.max(0, (r.cases || []).length - 1));
  const outIdx = play.field;
  const inIdx = play.inputIdx;
  const outName = outputs[outIdx] || "target";
  const featName = feats[inIdx] || "input";
  const ids = selected().filter((id) => r.allPred?.[id]);
  const missing = selected().filter((id) => !r.allPred?.[id]).map((id) => version(id).short);

  const outCtl = outputs.length > 1
    ? `<label>Output <select id="pred-out">${outputs.map((f, i) => `<option value="${i}" ${i === outIdx ? "selected" : ""}>${esc(f)}</option>`).join("")}</select></label>` : "";
  const inCtl = feats.length > 0
    ? `<label>Input feature <select id="pred-in">${feats.map((f, i) => `<option value="${i}" ${i === inIdx ? "selected" : ""}>${esc(f)}</option>`).join("")}</select></label>` : "";
  const sampleCtl = r.mode === "profile" && r.cases?.length
    ? `<label>Example <select id="ctl-sample">${r.cases.map((s, i) => `<option value="${i}" ${i === play.sample ? "selected" : ""}>${esc(s.label)}</option>`).join("")}</select></label>` : "";

  const obsAll = (r.allTarget || []).map((row) => row[outIdx]);
  const predSeries = ids.map((id) => ({ id, color: colorFor(id), label: version(id).short, y: r.allPred[id].map((row) => row[outIdx]) }));
  const residSeries = ids.map((id) => ({ id, color: colorFor(id), label: version(id).short, y: r.allPred[id].map((row, i) => Number.isFinite(row[outIdx]) && Number.isFinite(obsAll[i]) ? row[outIdx] - obsAll[i] : null) }));

  // Input -> Output 1D response view (sorted by selected input feature).
  let ioHtml = "";
  if (feats.length > 0 && r.inputValues?.length) {
    const useAll = r.inputCoverage === "all" && r.inputValues.length === obsAll.length;
    const rawX = r.inputValues.map((row) => row[inIdx]);
    const obsY = useAll ? obsAll : (r.caseTarget || []).map((row) => row[outIdx]);
    const order = rawX.map((x, i) => ({ x, i })).filter((p) => Number.isFinite(p.x)).sort((a, b) => a.x - b.x || a.i - b.i);
    const xs = order.map((p) => p.x);
    const obsSorted = order.map((p) => obsY[p.i]);
    const ioSeries = ids.map((id) => {
      const src = useAll ? r.allPred[id] : r.casePred?.[id];
      return src ? { id, color: colorFor(id), y: order.map((p) => src[p.i]?.[outIdx]), dots: !useAll || order.length <= 24 } : null;
    }).filter(Boolean);
    const covNote = useAll
      ? `${order.length} validation examples plotted by ${featName} (stored in all_input__).`
      : `${order.length} stored validation case examples (full validation targets and predictions are in the parity plots above).`;
    ioHtml = `<div class="chart-note"><b>Input → Output</b> (${esc(outName)} vs ${esc(featName)})</div>
      <div data-annot="results:predict:io">${lineChart({ xs, series: [{ y: obsSorted, cls: "observed" }, ...ioSeries], height: 220, xLabel: featName, yLabel: outName })}</div>
      <div class="chart-note">${esc(covNote)}</div>`;
  }

  // Optional 1D profile plots when mode === "profile".
  let profileHtml = "";
  if (r.mode === "profile" && r.caseProfileTarget?.[play.sample]) {
    const k = play.sample;
    const xs = r.x || r.caseProfileTarget[k].map((_, i) => i);
    const pObs = r.caseProfileTarget[k];
    const pLines = ids.filter((id) => r.caseProfilePred?.[id]?.[k]).map((id) => ({ id, color: colorFor(id), y: r.caseProfilePred[id][k] }));
    const inCurve = r.caseInputProfile?.[k];
    profileHtml = `
      ${inCurve ? `<div class="chart-note"><b>Input profile</b> (${esc(r.cases[k]?.label || "")})</div>${lineChart({ xs, series: [{ y: inCurve, cls: "baseline", label: "Input" }], height: 140, xLabel: "", yLabel: feats[0] || "input" })}` : ""}
      <div class="chart-note"><b>Output profile</b> (Observed vs predict())</div>
      ${lineChart({ xs, series: [{ y: pObs, cls: "observed" }, ...pLines], height: 210, xLabel: "index", yLabel: outName })}
      <div class="chart-note">Residual (predicted − observed)</div>
      ${lineChart({ xs, series: pLines.map((l) => ({ id: l.id, color: l.color, y: l.y.map((v, i) => v - pObs[i]) })), height: 110, zero: true, xLabel: "" })}`;
  }

  // Stored validation sample table.
  let tableHtml = "";
  if (r.cases?.length && r.caseTarget?.length) {
    const featSlice = feats.slice(0, 6);
    const rows = r.cases.map((c, k) => {
      const xVals = (r.inputValues?.[k] || []).slice(0, featSlice.length);
      const obsVal = r.caseTarget[k]?.[outIdx];
      const vCells = ids.map((id) => {
        const pv = r.casePred?.[id]?.[k]?.[outIdx];
        const err = Number.isFinite(pv) && Number.isFinite(obsVal) ? pv - obsVal : null;
        return `<td>${fmt(pv, 4)}</td><td>${err === null ? "—" : `${err >= 0 ? "+" : ""}${fmt(err, 3)}`}</td>`;
      }).join("");
      return `<tr><td>${k + 1}</td>${xVals.map((v) => `<td>${fmt(v, 3)}</td>`).join("")}<td><b>${fmt(obsVal, 4)}</b></td>${vCells}</tr>`;
    }).join("");
    tableHtml = `<details class="predict-cases"><summary class="chart-note" style="cursor:pointer">Stored validation sample values (${r.cases.length} examples)</summary>
      <div class="predict-table-wrap"><table class="metrics predict-table"><thead><tr><th>#</th>${featSlice.map((f) => `<th>${esc(f)}</th>`).join("")}<th>Observed (${esc(outName)})</th>${ids.map((id) => `<th>${esc(version(id).short)} pred</th><th>err</th>`).join("")}</tr></thead><tbody>${rows}</tbody></table></div></details>`;
  }

  host.innerHTML = `<div class="controls">${outCtl}${inCtl}${sampleCtl}<span class="muted" style="font-size:.75rem">${obsAll.length} of ${r.nExamples || obsAll.length} validation examples shown</span></div>
    <div class="legend"><span><i style="border-color:#1c2026"></i>Observed / y = x</span>${ids.map((id) => `<span><i style="border-color:${colorFor(id)}"></i>${esc(version(id).short)}</span>`).join("")}</div>
    ${profileHtml}
    <div class="predict-scatter-grid" data-annot="results:predict:scatter">
      ${scatterPlot({ xVals: obsAll, pointsSeries: predSeries, diagonal: true, xLabel: `Observed ${outName}`, yLabel: `Predicted ${outName}`, title: "Predicted vs Observed", indices: r.sampleIndices || [] })}
      ${scatterPlot({ xVals: obsAll, pointsSeries: residSeries, zeroLine: true, xLabel: `Observed ${outName}`, yLabel: "Residual", title: "Residual (predicted − observed)", indices: r.sampleIndices || [] })}
    </div>
    ${ioHtml}
    ${missing.length ? `<div class="chart-note">No stored predictions for ${esc(missing.join(", "))}.</div>` : ""}
    ${tableHtml}`;

  $("#pred-out", host)?.addEventListener("change", (e) => { play.field = +e.target.value; renderFields(); });
  $("#pred-in", host)?.addEventListener("change", (e) => { play.inputIdx = +e.target.value; renderFields(); });
  $("#ctl-sample", host)?.addEventListener("change", (e) => { play.sample = +e.target.value; renderFields(); });
}

async function renderPredict2d(host, r) {
  const outputs = r.outputs || [];
  const inputs = r.inputs || [];
  play.field = Math.min(play.field, Math.max(0, outputs.length - 1));
  play.inputIdx = Math.min(play.inputIdx, Math.max(0, inputs.length - 1));
  play.sample = Math.min(play.sample, Math.max(0, r.samples.length - 1));
  const c = play.field, inIdx = play.inputIdx;
  const s = r.samples[play.sample];
  const outSpec = s.outputs[c];
  const inMeta = inputs[inIdx];
  const inSample = s.inputs?.[inIdx];
  const hasFieldInput = inMeta?.kind === "field2d" && inSample?.kind === "field2d";
  const ids = selected();

  const outCtl = outputs.length > 1
    ? `<label>Output <select id="pred-out">${outputs.map((f, i) => `<option value="${i}" ${i === c ? "selected" : ""}>${esc(f)}</option>`).join("")}</select></label>` : "";
  const inCtl = inputs.length > 1
    ? `<label>Input <select id="pred-in">${inputs.map((f, i) => `<option value="${i}" ${i === inIdx ? "selected" : ""}>${esc(f.name)}</option>`).join("")}</select></label>` : "";
  const exCtl = `<label>Example <select id="ctl-sample">${r.samples.map((sm, i) => `<option value="${i}" ${i === play.sample ? "selected" : ""}>${esc(sm.label)}</option>`).join("")}</select></label>
    <button class="btn" id="pred-prev" ${play.sample <= 0 ? "disabled" : ""}>Prev</button>
    <button class="btn" id="pred-next" ${play.sample >= r.samples.length - 1 ? "disabled" : ""}>Next</button>`;

  const vecBanner = !hasFieldInput && inputs.length
    ? `<div class="chart-note">${inputs.map((m, idx) => m.kind === "vector" ? `${esc(m.name)}: ${(s.inputs[idx]?.values || []).map((v) => fmt(v, 3)).join(", ")}` : "").filter(Boolean).join(" · ")}</div>` : "";

  const [lo, hi] = outSpec.range;
  const [ilo, ihi] = hasFieldInput ? inSample.range : [0, 1];
  const colsClass = hasFieldInput ? "field-grid predict-grid" : "field-grid";
  const rowsHtml = ids.map((id, i) => {
    const v = version(id);
    const has = r.versionsWithRollout.includes(id);
    const close = i === 0 ? "" : `<button data-close="${esc(id)}">× remove</button>`;
    const label = `<div class="rowlabel" style="border-color:${colorFor(id)}"><span>${esc(v.short)}${i === 0 ? " · primary" : ""}</span><span class="escale" data-prmse="${esc(id)}"></span><span class="escale" data-escale="${esc(id)}"></span>${close}</div>`;
    const inCell = hasFieldInput ? `<div class="field-cell"><canvas data-role="input" data-id="${esc(id)}" data-annot="results:predict:input"></canvas></div>` : "";
    const dataCell = `<div class="field-cell"><canvas data-role="data" data-id="${esc(id)}" data-annot="results:field:data"></canvas></div>`;
    if (!has) return `${label}${inCell}${dataCell}<div class="field-cell" style="grid-column: span 2"><div class="empty">No stored predictions for ${esc(v.short)}.</div></div>`;
    return `${label}${inCell}${dataCell}<div class="field-cell"><canvas data-role="sim" data-id="${esc(id)}" data-annot="results:field:sim:${esc(v.short)}"></canvas></div><div class="field-cell"><canvas data-role="err" data-id="${esc(id)}" data-annot="results:field:error:${esc(v.short)}"></canvas></div>`;
  }).join("");

  const gridH = Math.round(Math.min(340, Math.max(190, 220 * Math.sqrt(outSpec.height / outSpec.width))));
  host.style.setProperty("--field-h", `${gridH}px`);
  host.innerHTML = `<div class="controls">${outCtl}${inCtl}${exCtl}<span class="muted" style="font-size:.75rem">${r.samples.length} stored examples (metric uses all ${r.nExamples || r.samples.length})</span></div>
    ${vecBanner}
    <div class="readout" id="readout">Hover a field to read values.</div>
    <div class="${colsClass}">
      <div></div>${hasFieldInput ? `<div class="colhead">Input (${esc(inMeta.name)})</div>` : ""}<div class="colhead">Observed (${esc(outSpec.name)})</div><div class="colhead">Predicted</div><div class="colhead">Error = predicted − observed</div>
      <div></div>${hasFieldInput ? `<div class="cbar"><span>${fmt(ilo, 2)}</span><canvas id="cb-in" width="90" height="1"></canvas><span>${fmt(ihi, 2)}</span></div>` : ""}
      <div class="cbar"><span>${fmt(lo, 2)}</span><canvas id="cb-data" width="90" height="1"></canvas><span>${fmt(hi, 2)}</span></div>
      <div class="cbar"><span>${fmt(lo, 2)}</span><canvas id="cb-sim" width="90" height="1"></canvas><span>${fmt(hi, 2)}</span></div>
      <div class="cbar"><span id="cb-err-lo"></span><canvas id="cb-err" width="90" height="1"></canvas><span id="cb-err-hi"></span></div>
      ${rowsHtml}
    </div>`;

  for (const [id, table] of [["cb-in", VIRIDIS], ["cb-data", VIRIDIS], ["cb-sim", VIRIDIS], ["cb-err", RDBU]]) paintBar($(`#${id}`, host), table);
  $("#pred-out", host)?.addEventListener("change", (e) => { play.field = +e.target.value; renderFields(); });
  $("#pred-in", host)?.addEventListener("change", (e) => { play.inputIdx = +e.target.value; renderFields(); });
  $("#ctl-sample", host)?.addEventListener("change", (e) => { play.sample = +e.target.value; renderFields(); });
  $("#pred-prev", host)?.addEventListener("click", () => { if (play.sample > 0) { play.sample -= 1; renderFields(); } });
  $("#pred-next", host)?.addEventListener("click", () => { if (play.sample < r.samples.length - 1) { play.sample += 1; renderFields(); } });
  host.querySelectorAll("[data-close]").forEach((b) => b.addEventListener("click", () => toggleCompare(b.dataset.close)));

  const truth = await decodeSprite(outSpec.truth, outSpec.width, outSpec.height, 1);
  const inImg = hasFieldInput ? await decodeSprite(inSample.data, inSample.width, inSample.height, 1) : null;
  const preds = new Map(), errs = new Map(), scales = new Map(), rmses = new Map();
  await Promise.all(ids.filter((id) => r.versionsWithRollout.includes(id)).map(async (id) => {
    const ro = await loadRollout(id);
    const ps = ro?.samples?.[play.sample];
    if (!ps) return;
    preds.set(id, await decodeSprite(ps.pred[c], outSpec.width, outSpec.height, 1));
    if (ps.error?.[c]) { errs.set(id, await decodeSprite(ps.error[c], outSpec.width, outSpec.height, 1)); scales.set(id, ps.errorScale[c]); }
    if (Array.isArray(ps.rmse) && Number.isFinite(ps.rmse[c])) rmses.set(id, ps.rmse[c]);
  }));
  if (!host.isConnected || !$("#readout", host)) return;

  const span = (hi - lo) / 255;
  const inSpan = (ihi - ilo) / 255;
  const shared = Math.max(0, ...scales.values());
  $("#cb-err-lo", host).textContent = `−${fmt(shared, 2)}`;
  $("#cb-err-hi", host).textContent = `+${fmt(shared, 2)}`;
  host.querySelectorAll("[data-escale]").forEach((el) => {
    const sc = scales.get(el.dataset.escale);
    el.textContent = sc === undefined ? "" : `error within ±${fmt(sc, 2)}`;
  });
  host.querySelectorAll("[data-prmse]").forEach((el) => {
    const rv = rmses.get(el.dataset.prmse);
    el.textContent = rv === undefined ? "" : `example RMSE ${fmt(rv, 3)}`;
  });
  const errorAt = (id, k) => {
    const q = errs.get(id)?.data[k];
    return q ? ((q - 128) / 127) * scales.get(id) : NaN;
  };
  const flip = r.origin === "lower";
  host.querySelectorAll("canvas[data-role]").forEach((cv) => {
    const role = cv.dataset.role;
    const W = role === "input" ? inSample.width : outSpec.width;
    const H = role === "input" ? inSample.height : outSpec.height;
    cv.width = W; cv.height = H;
    const ctx = cv.getContext("2d");
    const img = ctx.createImageData(W, H);
    const pred = preds.get(cv.dataset.id);
    for (let y = 0; y < H; y++) {
      const sy = flip ? H - 1 - y : y;
      for (let x = 0; x < W; x++) {
        const k = sy * W + x;
        let r0, g0, b0;
        if (role === "input") { const q = inImg.data[k] * 3; r0 = VIRIDIS[q]; g0 = VIRIDIS[q + 1]; b0 = VIRIDIS[q + 2]; }
        else if (role === "data") { const q = truth.data[k] * 3; r0 = VIRIDIS[q]; g0 = VIRIDIS[q + 1]; b0 = VIRIDIS[q + 2]; }
        else if (!pred) { r0 = g0 = b0 = 240; }
        else if (role === "sim") { const q = pred.data[k] * 3; r0 = VIRIDIS[q]; g0 = VIRIDIS[q + 1]; b0 = VIRIDIS[q + 2]; }
        else {
          const e = errorAt(cv.dataset.id, k);
          if (!Number.isFinite(e)) { r0 = g0 = b0 = 160; }
          else {
            const q = Math.max(0, Math.min(255, Math.round(127.5 + (shared > 0 ? e / shared : 0) * 127.5))) * 3;
            r0 = RDBU[q]; g0 = RDBU[q + 1]; b0 = RDBU[q + 2];
          }
        }
        const o = (y * W + x) * 4;
        img.data[o] = r0; img.data[o + 1] = g0; img.data[o + 2] = b0; img.data[o + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
  });

  host.querySelectorAll("canvas[data-role]").forEach((cv) => {
    cv.addEventListener("mousemove", (e) => {
      const role = cv.dataset.role;
      const W = role === "input" ? inSample.width : outSpec.width;
      const H = role === "input" ? inSample.height : outSpec.height;
      const rect = cv.getBoundingClientRect();
      const fx = Math.max(0, Math.min(0.999999, (e.clientX - rect.left) / rect.width));
      const fy = Math.max(0, Math.min(0.999999, (e.clientY - rect.top) / rect.height));
      const syFrac = flip ? 1 - 1e-6 - fy : fy;
      const x = Math.floor(fx * W), y = Math.floor(syFrac * H);
      const ox = Math.floor(fx * outSpec.width), oy = Math.floor(syFrac * outSpec.height);
      const k = oy * outSpec.width + ox;
      const id = preds.has(cv.dataset.id) ? cv.dataset.id : state.primary;
      const pred = preds.get(id);
      const d = lo + truth.data[k] * span;
      const sv = pred ? lo + pred.data[k] * span : NaN;
      const ik = inImg ? Math.floor(syFrac * inSample.height) * inSample.width + Math.floor(fx * inSample.width) : 0;
      const iv = inImg ? ilo + inImg.data[ik] * inSpan : NaN;
      $("#readout", host).textContent = `${hasFieldInput ? `input ${fmt(iv, 3)} · ` : ""}row ${y}, column ${x} · observed ${fmt(d, 3)} · predicted ${fmt(sv, 3)} · error ${fmt(errorAt(id, k), 2)}`;
    });
  });
}

function xOf(r, i) {
  return r.timeUnit === "frame" || r.timeUnit === "step" ? i + 1 : Number(((i + 1) * (r.dt || 1)).toPrecision(6));
}

// ----------------------------------------------------------------------------------- curve

function curveSource(key) {
  const r = state.run.rollout;
  if (r?.perStep) {
    let k = key;
    const anyHas = (kk) => Object.values(r.perStep).some((p) => p[kk]);
    if (!anyHas(k) && /^valRmsePerChannel::/.test(k) && r.kind === "series") k = "valRmse";
    if (!anyHas(k) && key === "objectiveScore" && state.run.selectionMetric === "objectiveScore") k = null;
    if (k && anyHas(k)) {
      const channelKeys = r.kind === "series" && k === "valRmse" ? r.channels.map((c) => `channel::${c}`) : [];
      return { type: "perStep", key: k, channelKeys };
    }
  }
  return { type: "scalar" };
}

function renderCurve() {
  const host = $("#curve");
  const key = state.activeMetric;
  const meta = metricMeta(key);
  const ids = selected();
  const src = curveSource(key);
  const r = state.run.rollout;
  let html = "";
  if (src.type === "perStep") {
    let k = src.key;
    const chSel = src.channelKeys.length ? `<label class="tb-check">Channel <select id="curve-channel"><option value="all">all channels</option>${src.channelKeys.map((c) => `<option value="${esc(c)}" ${play.channelView === c ? "selected" : ""}>${esc(c.slice(9))}</option>`).join("")}</select></label>` : "";
    if (src.channelKeys.includes(play.channelView)) k = play.channelView;
    const series = ids.filter((id) => r.perStep[id]?.[k]).map((id) => ({ y: r.perStep[id][k], color: colorFor(id), id }));
    const len = Math.max(...series.map((s) => s.y.length), 1);
    const xs = Array.from({ length: len }, (_, i) => xOf(r, i));
    const all = series.flatMap((s) => s.y).filter((v) => v > 0);
    const autoLog = all.length && Math.max(...all) / Math.min(...all) > 20;
    const logBox = $("#curve-log");
    const log = logBox?.dataset.touched ? logBox.checked : autoLog;
    const missing = ids.filter((id) => !r.perStep[id]?.[k]).map((id) => version(id).short);
    const logCheck = `<label class="tb-check"><input type="checkbox" id="curve-log" ${log ? "checked" : ""} ${logBox?.dataset.touched ? 'data-touched="1"' : ""}> Log scale</label>`;
    html = `<div class="legend">${series.map((s) => `<span><i style="border-color:${s.color}"></i>${esc(version(s.id).short)}</span>`).join("")}</div>
      <div data-annot="results:curve:${esc(key)}">${lineChart({ xs, series, height: 240, log, xLabel: state.run.timeLabel, yLabel: meta.label, xControls: chSel + logCheck })}</div>
      ${missing.length ? `<div class="chart-note">No stored rollout for ${esc(missing.join(", "))}.</div>` : ""}`;
  } else {
    const vals = ids.map((id) => ({ id, v: version(id).metrics[key] }));
    html = `<div class="chart-note">${esc(meta.label)} is one number per version; the run stores no per-step values for it. The bars compare the selected versions.</div>` + barChart(vals);
  }
  host.innerHTML = html;
  $("#curve-log")?.addEventListener("change", (e) => { e.target.dataset.touched = "1"; renderCurve(); });
  $("#curve-channel")?.addEventListener("change", (e) => { play.channelView = e.target.value; renderCurve(); });
}

const CHARTS = new Map();
let chartSeq = 0;

// xControls: optional HTML (checkboxes, selects) set on the row of the X-axis label. With it, the
// label moves out of the SVG into an HTML row under the plot, centred on the plot area.
function lineChart({ xs, series, height = 220, log = false, zero = false, xLabel = "", yLabel = "", xControls = "" }) {
  const svgXLabel = xControls ? "" : xLabel;
  const W = 760, H = height, m = { l: 58, r: 14, t: 10, b: svgXLabel ? 34 : 20 };
  const ys = series.flatMap((s) => s.y).filter((v) => Number.isFinite(v) && (!log || v > 0));
  if (!ys.length) return `<div class="chart-note">No values.</div>`;
  let lo = Math.min(...ys, zero ? 0 : Infinity), hi = Math.max(...ys, zero ? 0 : -Infinity);
  if (log) { lo /= 1.2; hi *= 1.2; } else { const p = (hi - lo) * 0.06 || Math.abs(hi) * 0.1 || 1; lo -= p; hi += p; }
  const x0 = Math.min(...xs), x1 = Math.max(...xs);
  const sx = scaleFn(x0, x1 === x0 ? x0 + 1 : x1, m.l, W - m.r);
  const sy = scaleFn(lo, hi, H - m.b, m.t, log);
  const cid = ++chartSeq;
  CHARTS.set(cid, { xs, sx, sy, W, H, m, xLabel, yLabel, series: series.map((s) => ({ y: s.y, label: s.label || (s.cls === "observed" ? "Observed" : s.cls === "baseline" ? state.run.rollout?.baselineLabel || "Baseline" : s.id ? version(s.id)?.short : ""), color: s.color || (s.cls === "observed" ? "#1c2026" : "#7a7a7a") })) });
  if (CHARTS.size > 120) CHARTS.delete(CHARTS.keys().next().value);
  const parts = [`<div class="chart-wrap" data-cid="${cid}"><svg class="chart" viewBox="0 0 ${W} ${H}" style="max-height:${Math.round(H * 1.35)}px">`, `<g class="grid">`];
  const yt = niceTicks(lo, hi, 5, log);
  for (const t of yt) parts.push(`<line x1="${m.l}" x2="${W - m.r}" y1="${sy(t)}" y2="${sy(t)}"/>`);
  parts.push(`</g><g class="axis">`);
  for (const t of yt) parts.push(`<text x="${m.l - 6}" y="${sy(t) + 3}" text-anchor="end">${fmt(t, 2)}</text>`);
  for (const t of niceTicks(x0, x1, 8)) parts.push(`<text x="${sx(t)}" y="${H - m.b + 13}" text-anchor="middle">${fmt(t, 3)}</text>`);
  parts.push(`<line x1="${m.l}" x2="${W - m.r}" y1="${H - m.b}" y2="${H - m.b}"/>`);
  if (svgXLabel) parts.push(`<text x="${(m.l + W - m.r) / 2}" y="${H - 3}" text-anchor="middle">${esc(svgXLabel)}</text>`);
  if (yLabel) parts.push(`<text x="12" y="${(m.t + H - m.b) / 2}" text-anchor="middle" transform="rotate(-90 12 ${(m.t + H - m.b) / 2})">${esc(yLabel)}</text>`);
  if (zero && !log) parts.push(`<line x1="${m.l}" x2="${W - m.r}" y1="${sy(0)}" y2="${sy(0)}" stroke="#7a7a7a"/>`);
  parts.push(`</g>`);
  for (const s of series) {
    const pts = s.y.map((v, i) => (Number.isFinite(v) && (!log || v > 0) ? `${sx(xs[i])},${sy(v)}` : null));
    let d = "", pen = false;
    for (const p of pts) { if (p) { d += `${pen ? "L" : "M"}${p} `; pen = true; } else pen = false; }
    const cls = s.cls ? `class="${s.cls}"` : `class="series" stroke="${s.color}"${s.dash ? ' stroke-dasharray="5 4"' : ""}`;
    parts.push(`<path ${cls} d="${d.trim()}"/>`);
    if (s.dots) for (const p of pts.filter(Boolean)) { const [x, y] = p.split(","); parts.push(`<circle cx="${x}" cy="${y}" r="3.5" fill="${s.color}"/>`); }
  }
  parts.push(`<line class="hover-line" x1="0" x2="0" y1="${m.t}" y2="${H - m.b}" stroke="#7a7a7a" stroke-dasharray="3 3" visibility="hidden"/></svg><div class="chart-tip" hidden></div></div>`);
  if (xControls) parts.push(`<div class="chart-xrow" style="padding-left:${((m.l / W) * 100).toFixed(2)}%;padding-right:${((m.r / W) * 100).toFixed(2)}%"><span></span><span class="chart-xlabel">${esc(xLabel)}</span><span class="chart-xctl">${xControls}</span></div>`);
  return parts.join("");
}

function onChartMove(e) {
  const sWrap = e.target.closest?.(".scatter-wrap");
  document.querySelectorAll(".scatter-wrap.hovering").forEach((w) => { if (w !== sWrap) hideScatterTip(w); });
  if (sWrap) showScatterTip(sWrap, e);
  const wrap = e.target.closest?.(".chart-wrap");
  document.querySelectorAll(".chart-wrap.hovering").forEach((w) => { if (w !== wrap) hideTip(w); });
  if (!wrap) return;
  const c = CHARTS.get(+wrap.dataset.cid);
  const svg = wrap.querySelector("svg");
  if (!c || !svg) return;
  const rect = svg.getBoundingClientRect();
  const px = ((e.clientX - rect.left) / rect.width) * c.W;
  let best = 0;
  c.xs.forEach((x, i) => { if (Math.abs(c.sx(x) - px) < Math.abs(c.sx(c.xs[best]) - px)) best = i; });
  const x = c.sx(c.xs[best]);
  const line = svg.querySelector(".hover-line");
  line.setAttribute("x1", x); line.setAttribute("x2", x); line.setAttribute("visibility", "visible");
  const rows = c.series.filter((s) => Number.isFinite(s.y[best])).map((s) => `<div class="r"><i style="background:${s.color}"></i>${esc(s.label || "")}<b style="margin-left:auto;font-weight:400">${fmt(s.y[best], 4)}</b></div>`);
  const tip = wrap.querySelector(".chart-tip");
  tip.innerHTML = `<div class="muted">${esc(c.xLabel || "x")}: ${fmt(c.xs[best], 4)}</div>${rows.join("")}`;
  tip.hidden = false;
  const left = (x / c.W) * rect.width;
  tip.style.left = `${left + 12 + tip.offsetWidth > rect.width ? left - tip.offsetWidth - 12 : left + 12}px`;
  tip.style.top = "6px";
  wrap.classList.add("hovering");
}
function hideTip(wrap) {
  wrap.classList.remove("hovering");
  const tip = wrap.querySelector(".chart-tip");
  if (tip) tip.hidden = true;
  wrap.querySelector(".hover-line")?.setAttribute("visibility", "hidden");
}

function showScatterTip(wrap, e) {
  const sc = SCATTERS.get(+wrap.dataset.sid);
  const svg = wrap.querySelector("svg");
  if (!sc || !svg) return;
  const rect = svg.getBoundingClientRect();
  const px = ((e.clientX - rect.left) / rect.width) * sc.W;
  const py = ((e.clientY - rect.top) / rect.height) * sc.H;
  let bestI = -1, bestDist = Infinity;
  for (let i = 0; i < sc.xVals.length; i++) {
    const xv = sc.xVals[i];
    if (!Number.isFinite(xv)) continue;
    const gx = sc.sx(xv);
    for (const s of sc.pointsSeries) {
      const yv = s.y[i];
      if (!Number.isFinite(yv)) continue;
      const d2 = (gx - px) ** 2 + (sc.sy(yv) - py) ** 2;
      if (d2 < bestDist) { bestDist = d2; bestI = i; }
    }
  }
  if (bestI < 0 || bestDist > 625) return hideScatterTip(wrap);
  const primaryY = sc.pointsSeries.find((s) => Number.isFinite(s.y[bestI]))?.y[bestI];
  const pt = svg.querySelector(".hover-pt");
  const cx = sc.sx(sc.xVals[bestI]), cy = sc.sy(primaryY);
  pt.setAttribute("cx", cx); pt.setAttribute("cy", cy); pt.setAttribute("visibility", "visible");
  const rows = sc.pointsSeries.filter((s) => Number.isFinite(s.y[bestI])).map((s) => `<div class="r"><i style="background:${s.color}"></i>${esc(s.label)}<b style="margin-left:auto;font-weight:400">${fmt(s.y[bestI], 4)}</b></div>`);
  const exNum = sc.indices?.[bestI] !== undefined ? sc.indices[bestI] + 1 : bestI + 1;
  const tip = wrap.querySelector(".chart-tip");
  tip.innerHTML = `<div class="muted">Example ${exNum} · ${esc(sc.xLabel)}: ${fmt(sc.xVals[bestI], 4)}</div>${rows.join("")}`;
  tip.hidden = false;
  const left = (cx / sc.W) * rect.width;
  tip.style.left = `${left + 12 + tip.offsetWidth > rect.width ? left - tip.offsetWidth - 12 : left + 12}px`;
  tip.style.top = "6px";
  wrap.classList.add("hovering");
}

function hideScatterTip(wrap) {
  wrap.classList.remove("hovering");
  const tip = wrap.querySelector(".chart-tip");
  if (tip) tip.hidden = true;
  wrap.querySelector(".hover-pt")?.setAttribute("visibility", "hidden");
}

function barChart(vals) {
  const items = vals.map((x) => ({ label: version(x.id).short, v: x.v, color: colorFor(x.id) })).filter((x) => Number.isFinite(x.v));
  if (!items.length) return `<div class="chart-note">No values.</div>`;
  const W = 760, rowH = 24, H = items.length * rowH + 10;
  const lo = Math.min(0, ...items.map((x) => x.v)), hi = Math.max(0, ...items.map((x) => x.v));
  const sx = scaleFn(lo, hi || 1, 110, W - 80);
  return `<svg class="chart" viewBox="0 0 ${W} ${H}" style="max-height:${H * 1.35}px">${items.map((x, i) => `<text x="100" y="${i * rowH + 18}" text-anchor="end">${esc(x.label)}</text><rect x="${Math.min(sx(0), sx(x.v))}" y="${i * rowH + 6}" width="${Math.abs(sx(x.v) - sx(0))}" height="15" fill="${x.color}"/><text x="${Math.max(sx(0), sx(x.v)) + 6}" y="${i * rowH + 18}">${fmt(x.v, 4)}</text>`).join("")}</svg>`;
}

// ----------------------------------------------------------------------------------- table

// Metrics of one group: the selection metric, then the metric plotted when the run opened (the
// default metric, or the hash metric), then the metrics the problem declares (custom: true in
// run.json, from the extractor's declared_metrics), then the others in stored order. The order
// stays fixed while the user picks other metrics, so rows do not move under the pointer.
let pinnedMetric = "";
function rankedMetrics(g) {
  const run = state.run;
  const rank = (m) => (m.key === run.selectionMetric || m.selection ? 0 : m.key === pinnedMetric ? 1 : m.custom ? 2 : 3);
  return run.metrics.map((m, i) => ({ m, i })).filter((x) => x.m.group === g).sort((a, b) => rank(a.m) - rank(b.m) || a.i - b.i).map((x) => x.m);
}

// Rows of a closed group: the first TABLE_ROWS, with the plotted metric in the last slot when it
// ranks lower, so the plotted metric is always visible.
function closedRows(all) {
  const top = all.slice(0, TABLE_ROWS);
  const active = all.find((m) => m.key === state.activeMetric);
  return active && !top.includes(active) ? [...top.slice(0, TABLE_ROWS - 1), active] : top;
}

// A metric picked in the dropdown opens its group in the table when it is past the first rows.
function revealInTable(key) {
  const g = metricMeta(key).group;
  if (rankedMetrics(g).findIndex((m) => m.key === key) >= TABLE_ROWS) tableOpen[g] = true;
}

function renderTable() {
  const host = $("#mtable");
  const ids = selected();
  const prim = version(state.primary);
  const parent = version(parentOf(prim.id));
  const cols = ids.length + 1;
  const head = `<tr><th></th>${ids.map((id) => `<th><span class="sw" style="background:${colorFor(id)}"></span>${esc(version(id).short)}</th>`).join("")}</tr>`;
  const body = [];
  for (const [g, heading, name] of GROUPS) {
    const all = rankedMetrics(g);
    if (!all.length) continue;
    const extra = all.length - TABLE_ROWS;
    const ms = extra > 0 && !tableOpen[g] ? closedRows(all) : all;
    body.push(`<tr class="group"><td colspan="${cols}">${heading}</td></tr>`);
    for (const m of ms) {
      const cells = ids.map((id, i) => {
        const v = version(id).metrics[m.key];
        let dHtml = "";
        if (i > 0) {
          const d = delta(v, prim.metrics[m.key], m.direction);
          if (d && d.rel !== 0) dHtml = `<span class="delta ${d.cls}">${pct(d.rel)} vs ${esc(prim.short)}</span>`;
        } else if (parent && !state.compare.length) {
          const d = delta(v, parent.metrics[m.key], m.direction);
          if (d && d.rel !== 0) dHtml = `<span class="delta ${d.cls}">${pct(d.rel)} vs ${esc(parent.short)}</span>`;
        }
        return `<td data-annot="results:metric:${esc(m.key)}:${esc(version(id).short)}">${fmt(v, 4)}${dHtml}</td>`;
      }).join("");
      const tip = [m.description, m.unit ? `Unit: ${m.unit}.` : "", `${m.direction === "higher" ? "Higher" : "Lower"} is better.`, `Key: ${m.key}`].filter(Boolean).join(" ");
      body.push(`<tr class="${m.key === state.activeMetric ? "active" : ""}" data-key="${esc(m.key)}"><td class="mname"><span class="ml">${esc(m.label)}</span>${m.unit ? `<span class="unit">${esc(m.unit)}</span>` : ""}<span class="q" title="${esc(tip)}">?</span>${m.selection ? `<span class="tag" title="The search ranked versions by this metric">Selection</span>` : ""}${m.custom ? `<span class="tag custom" title="Defined for this problem">custom</span>` : ""}${m.key === state.run.defaultMetric ? `<span class="tag custom" title="Default visualization metric (tree colour)">default</span>` : ""}</td>${cells}</tr>`);
    }
    if (extra > 0) {
      const label = tableOpen[g] ? "Show fewer" : `Show ${extra} more ${name} metric${extra === 1 ? "" : "s"}`;
      body.push(`<tr class="more"><td colspan="${cols}"><button class="btn" data-more="${g}" aria-expanded="${tableOpen[g] ? "true" : "false"}">${label}</button></td></tr>`);
    }
  }
  host.innerHTML = `<div class="trust">Split: ${esc(state.run.split || "not recorded")}</div><table class="metrics"><thead>${head}</thead><tbody>${body.join("")}</tbody></table>`;
  host.querySelectorAll("td.mname").forEach((td) => td.addEventListener("click", () => { if (!state.annotating) plotMetric(td.parentElement.dataset.key); }));
  host.querySelectorAll("[data-more]").forEach((b) => b.addEventListener("click", () => { tableOpen[b.dataset.more] = !tableOpen[b.dataset.more]; renderTable(); }));
}

// A click on a metric name plots it (the dropdown follows) and brings the curve into view.
function plotMetric(key) {
  const fold = $("#fold-curve");
  if (fold && !fold.open) { fold.open = true; foldState.curve = true; }
  setActiveMetric(key);
  $("#fold-curve")?.scrollIntoView({ behavior: "smooth", block: "start" });
}

// ----------------------------------------------------------------------------------- run state

// Cards and banners from the run's own status.json.
const sentence = (t) => { t = String(t || "").trim(); return !t || /[.!?)]$/.test(t) ? t : `${t}.`; };
function statusCard(rs) {
  const err = rs?.lastError;
  const step = err?.where?.step || rs?.phaseKey;
  if (err) return `<div class="empty-state error" data-annot="results:error"><h3>The run stopped${err.where?.iteration ? ` in iteration ${err.where.iteration}` : rs.iteration ? ` in iteration ${rs.iteration}` : ""}${step ? ` (${esc(stepLabel(step))})` : ""}</h3><p>No version has been evaluated. ${esc(sentence(errorKind(err.kind)).replace(/^./, (c) => c.toUpperCase()))}</p><p class="mono" style="font-size:.8125rem;overflow-wrap:anywhere">${esc(err.message || "")}</p>${err.fix ? `<p>${esc(err.fix)}</p>` : ""}<button class="btn" id="open-status">Open the status and log</button></div>`;
  if (rs && (rs.status === "running" || rs.status === "waiting")) {
    const stale = staleSeconds(rs);
    return `<div class="empty-state" data-annot="results:starting"><h3>${rs.status === "waiting" ? "Waiting for the next step" : `Iteration ${rs.iteration || 1} is running`}</h3><p>The first version appears here once it has been evaluated.${rs.status === "running" ? ` Current step: ${esc(rs.phase || "between steps")}.` : ""}${stale ? ` The status file has not changed for ${Math.round(stale / 60)} min.` : ""}</p>${rs.recentLines?.length ? `<div class="log" style="text-align:left;max-width:640px;margin:10px auto">${rs.recentLines.slice(-6).map((l) => esc(l)).join("\n")}</div>` : ""}<button class="btn" id="open-status">Open the status and log</button></div>`;
  }
  if (rs && state.dataPending) return `<div class="empty-state"><h3>${esc(statusWord(rs.status))}</h3><p>The results are being updated from the run directory.</p></div>`;
  if (rs) return `<div class="empty-state"><h3>${esc(statusWord(rs.status))}</h3><p>The run recorded no version.</p><button class="btn" id="open-status">Open the status and log</button></div>`;
  return `<div class="empty-state"><h3>No versions</h3><p class="muted">The run recorded no version and has no status file.</p></div>`;
}
function statusBanner(rs) {
  if (!rs || rs.status === "complete") return "";
  const err = rs.lastError;
  if (err) return `<div class="banner error-banner" id="run-banner" data-annot="results:error"><b>The run stopped${err.where?.iteration ? ` in iteration ${err.where.iteration}` : ""}.</b> ${esc(sentence(err.message))} ${err.fix ? esc(sentence(err.fix)) : ""} The versions evaluated before it remain available below. <a href="#" id="open-status">Status and log</a></div>`;
  const what = rs.status === "running" ? `Iteration ${rs.iteration} is running (${esc(rs.phase || "between steps")}).` : `${esc(statusWord(rs.status))}.`;
  return `<div class="banner" id="run-banner">${what} Results below are for the versions evaluated so far. <a href="#" id="open-status">Status and log</a></div>`;
}

/** A new status.json: the banner changes in place; with no version yet the whole card changes. */
function onStatus() {
  const pane = $("#pane-results");
  if (!state.run) return;
  if (!versions().length) { renderResults(); return; }
  const old = $("#run-banner", pane);
  const html = statusBanner(runStatus());
  if (old) { if (html) old.outerHTML = html; else old.remove(); }
  else if (html) $(".res-head", pane)?.insertAdjacentHTML("afterend", html);
}

export function initResults() {
  document.addEventListener("mousemove", onChartMove);
  $("#pane-results").addEventListener("click", (e) => { if (e.target.id === "open-status") { e.preventDefault(); emit("open-status"); } });
  on("selection", renderResults);
  on("metric", onMetric);
  on("run", (detail) => {
    // A refresh of the open run (new versions while it runs) keeps the player, the folds and the
    // open metric groups; a newly opened run starts from the defaults.
    if (!detail?.refresh) { play.field = 0; play.sample = 0; play.inputIdx = 0; play.step = 0; play.playing = true; play.channelView = "all"; play.view = null; for (const g of Object.keys(tableOpen)) delete tableOpen[g]; pinnedMetric = state.activeMetric; }
    for (const k of [...cache.keys()]) if (detail?.refresh && !k.startsWith("data:")) cache.delete(k);
    renderResults();
  });
  on("status", onStatus);
}
export { stopTimer };
