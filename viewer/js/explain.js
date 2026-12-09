// Explanation and Code tabs. Both describe the primary version only; the Code tab's Diff shows
// its code beside the code of another version (by default its parent).

import { $, esc, fmt, tex, texBlock, fitMath, markdown, MAP_COLORS, rgba, highlightLines } from "./util.js";
import { state, on, version, versions, parentOf, colorFor, bestId } from "./state.js";
import { diffLines, sideBySide, collapse, changedSpan, markRange } from "./diff.js";

const folds = { text: true, eq: true, params: false, glossary: false, m2c: true, outline: true, diff: true, full: true };

// The primary version's chip, drawn like the first chip of the Results tab.
function primaryChip(v) {
  return `<div class="chips"><span class="chip primary"><span class="sw" style="background:${colorFor(v.id)}"></span>${esc(v.short)}${v.id === bestId() ? " ★" : ""}<span class="role">primary</span></span></div>`;
}

function fold(id, title, body) {
  return `<details class="fold" data-fold="${id}" ${folds[id] ? "open" : ""}><summary><span class="fold-title">${title}</span></summary><div class="fold-body">${body}</div></details>`;
}
function bindFolds(pane) {
  pane.querySelectorAll("details[data-fold]").forEach((d) => d.addEventListener("toggle", () => { folds[d.dataset.fold] = d.open; }));
}

const capital = (s) => (s ? s[0].toUpperCase() + s.slice(1) : "");
const mapColor = (i) => MAP_COLORS[i % MAP_COLORS.length];

// ----------------------------------------------------------------------------------- explanation

export function renderExplanation() {
  const pane = $("#pane-explanation");
  const v = version(state.primary);
  if (!v || !versions().length) { pane.innerHTML = `<div class="empty-state"><h3>No version to explain</h3><p class="muted">Explanations appear once a version has been evaluated.</p></div>`; return; }
  const map = v.mapping;
  const parent = version(parentOf(v.id));
  const overview = map?.overview || v.notes || "";
  const textBody = `<div class="prose" data-annot="explanation:text:${esc(v.short)}">${markdown(overview)}${v.modification && parent ? `<h4>Modification from ${esc(parent.short)}</h4>${markdown(v.modification)}` : ""}</div>`;
  const entries = map?.entries || [];
  const eqBody = `<div class="eq-list">${entries.map((e, i) => {
    const color = mapColor(i);
    return `<div class="eq" style="border-left-color:${color}" data-annot="explanation:equation:${esc(v.short)}:${esc(e.term)}">
        <div class="eq-term">${e.category ? `<span class="eq-cat" style="background:${rgba(color, 0.14)};border-color:${rgba(color, 0.55)}">${esc(e.category)}</span>` : ""}<span class="eq-name">${esc(capital(e.term))}</span></div>
        ${e.description ? `<div class="eq-desc">${esc(e.description)}</div>` : ""}
        <div class="eq-math">${texBlock(e.equation)}</div></div>`;
  }).join("")}</div>`;
  const params = Object.entries(v.parameters || {});
  const unitOf = (p) => (p.unit === "unknown" ? "" : p.unit || "");
  const hasUnit = params.some(([, p]) => unitOf(p)), hasDesc = params.some(([, p]) => p.description);
  const paramBody = `<table class="kv"><tr><th>Parameter</th><th>Value</th>${hasUnit ? "<th>Unit</th>" : ""}<th>Fitted</th>${hasDesc ? "<th>Description</th>" : ""}</tr>${params.map(([k, p]) => `<tr data-annot="explanation:parameter:${esc(v.short)}:${esc(k)}"><td class="mono">${esc(k)}</td><td class="num">${fmtValue(p.value)}</td>${hasUnit ? `<td>${esc(unitOf(p))}</td>` : ""}<td>${p.fitted ? "yes" : "no"}</td>${hasDesc ? `<td class="muted">${esc(p.description || "")}</td>` : ""}</tr>`).join("")}</table>`;
  const symbols = map?.symbols || [];
  const glossBody = `<table class="kv"><tr><th>Symbol</th><th>Meaning</th><th>Unit</th></tr>${symbols.map((s) => `<tr><td>${tex(s.symbol)}</td><td>${esc(s.meaning)}</td><td class="muted">${esc(s.unit || "")}</td></tr>`).join("")}</table>`;
  pane.innerHTML = `<div class="pane-head">${primaryChip(v)}<div class="actions"><button class="btn" id="copy-latex" ${entries.length ? "" : "disabled"}>Copy LaTeX</button></div></div>
    ${map ? "" : `<div class="banner">The run wrote no math-to-code mapping for ${esc(v.short)}, so there are no equations or symbols to show. The text below is the agent's own description of the model.</div>`}
    ${fold("text", "Model description", textBody)}
    ${entries.length ? fold("eq", "Equations", eqBody) : ""}
    ${params.length ? fold("params", "Model parameters", paramBody) : ""}
    ${symbols.length ? fold("glossary", "Symbol glossary", glossBody) : ""}`;
  bindFolds(pane);
  fitMath(pane);
  $("#copy-latex")?.addEventListener("click", (e) => {
    navigator.clipboard?.writeText(entries.map((x) => `% ${x.term}\n${x.equation}`).join("\n\n"));
    e.target.textContent = "Copied";
    setTimeout(() => { e.target.textContent = "Copy LaTeX"; }, 1200);
  });
}

function fmtValue(x) {
  if (typeof x === "number") return fmt(x, 4);
  if (Array.isArray(x)) return esc(x.length > 6 ? `[${x.slice(0, 6).map((y) => (typeof y === "number" ? fmt(y, 3) : y)).join(", ")}, … ${x.length} values]` : JSON.stringify(x));
  if (x && typeof x === "object") return esc(JSON.stringify(x).slice(0, 120));
  return esc(String(x ?? "—"));
}

// ----------------------------------------------------------------------------------- code

function lineEntries(map, nLines) {
  const owner = new Array(nLines + 2).fill(-1);
  (map?.entries || []).forEach((e, i) => {
    for (const [a, b] of e.lines || []) for (let l = a; l <= b && l <= nLines; l++) if (owner[l] < 0) owner[l] = i;
  });
  return owner;
}

export function renderCode() {
  const pane = $("#pane-code");
  const v = version(state.primary);
  if (!v || !versions().length) { pane.innerHTML = `<div class="empty-state"><h3>No code yet</h3><p class="muted">Code appears once a version has been evaluated.</p></div>`; return; }
  const path = codePath(v);
  const head = `<div class="pane-head">${primaryChip(v)}<div class="actions">${path ? `<code class="code-path" title="${esc(path)}">${esc(shortPath(path))}</code><button class="btn" id="copy-path" title="Copy the file path, for example to give it to your coding agent">Copy path</button>` : ""}</div></div>`;
  pane.innerHTML = head + annotatedHtml(v);
  bindFolds(pane);
  $("#copy-path")?.addEventListener("click", async (e) => {
    const btn = e.currentTarget;
    try { await navigator.clipboard.writeText(path); btn.textContent = "Copied"; }
    catch { const r = document.createRange(); r.selectNodeContents(pane.querySelector(".code-path")); getSelection().removeAllRanges(); getSelection().addRange(r); btn.textContent = "Press Ctrl+C or Cmd+C"; }
    setTimeout(() => { btn.textContent = "Copy path"; }, 1600);
  });
  fitMath(pane);
  bindAnnotated(pane, v);
  renderDiff(pane, v);
}

// The last three parts of a path, for display; the button copies the whole path.
function shortPath(path) {
  const parts = path.split("/");
  return parts.length > 3 ? `…/${parts.slice(-3).join("/")}` : path;
}

// Path of the version's program file: in the run directory, or in the exported data when the run
// holds no file with the displayed program. Absolute when the server names both directories
// (runDir and dataDir of the run list), otherwise relative to the run directory or the page.
function codePath(v) {
  const f = v.codeFile;
  if (!f) return "";
  const base = f.base === "run" ? state.run.dirs?.runDir : state.run.dirs?.dataDir;
  return base ? `${base.replace(/\/$/, "")}/${f.path}` : (f.base === "run" ? f.path : `data/${state.runKey}/${f.path}`);
}

function annotatedHtml(v) {
  const map = v.mapping;
  const lines = v.code.split("\n");
  const owner = lineEntries(map, lines.length);
  const hl = highlightLines(v.code, v.language);
  const entries = map?.entries || [];
  const m2c = entries.length ? `<div class="m2c">${entries.map((e, i) => {
    const color = mapColor(i);
    const ranges = e.lines || [];
    const shown = [];
    let count = 0;
    for (const [a, b] of ranges) for (let l = a; l <= b && l <= lines.length; l++) { if (count < 8) shown.push(`<span class="ln">${l}</span>${hl[l - 1] ?? ""}`); count++; }
    const more = count > 8 ? `\n<span class="more">… ${count - 8} more lines (${ranges.map(([a, b]) => (a === b ? a : `${a}–${b}`)).join(", ")})</span>` : "";
    return `<div class="m2c-row" data-entry="${i}" ${i === 0 ? 'data-onboard="m2c" ' : ""}style="border-left-color:${color}" data-annot="code:mapping:${esc(v.short)}:${esc(e.term)}">
      <div class="m2c-math" style="background:${rgba(color, 0.07)}"><div class="t">${esc(capital(e.term))}</div>${e.description ? `<div class="d">${esc(e.description)}</div>` : ""}${texBlock(e.equation)}</div>
      <div class="m2c-code">${shown.join("\n")}${more}</div></div>`;
  }).join("")}</div>` : "";
  const ticks = owner.map((o, n) => (o >= 0 && owner[n - 1] !== o ? `<span class="mm-tick" data-line="${n}" title="${esc(capital(entries[o].term))} (line ${n})" style="top:${((n - 1) / lines.length) * 100}%;height:${Math.max(0.4, (runLength(owner, n) / lines.length) * 100)}%;background:${mapColor(o)}"></span>` : "")).join("");
  const full = `<div class="code-wrap">${entries.length ? `<div class="minimap" title="Where the mapped terms sit in the file; click to jump">${ticks}</div>` : ""}<div class="code-view" id="code-view">${lines.map((_, i) => {
    const n = i + 1, o = owner[n];
    const color = o >= 0 ? mapColor(o) : null;
    return `<div class="code-line${o >= 0 ? " mapped" : ""}" data-line="${n}" ${o >= 0 ? `data-entry="${o}" style="background:${rgba(color, 0.1)}" title="${esc(capital(entries[o].term))}: click to see its equation"` : ""}><span class="ln">${n}</span><span class="mk" style="background:${color || "transparent"}"></span><span class="tx">${hl[i] || " "}</span></div>`;
  }).join("")}</div></div>`;
  const outline = codeOutline(lines, v.language);
  const outlineHtml = !entries.length && outline.length ? fold("outline", "Outline", `<div class="outline">${outline.map((o) => `<a data-jump="${o.line}"><span class="ln">${o.line}</span>${esc(o.text)}</a>`).join("")}</div>`) : "";
  const none = map ? "" : `<div class="banner">The run wrote no math-to-code mapping for ${esc(v.short)}. The outline lists the functions of the program; click one to jump to it.</div>`;
  const diff = versions().length > 1 ? fold("diff", "Diff", `<div id="diff-host"></div>`) : "";
  return `${none}${entries.length ? fold("m2c", "Math to code", m2c) : ""}${outlineHtml}${diff}
    ${fold("full", "Full code", full)}`;
}

function runLength(owner, n) {
  let k = n;
  while (owner[k] === owner[n]) k++;
  return k - n;
}

function codeOutline(lines, language) {
  const re = language === "julia" ? /^\s*(function|struct|mutable struct|module)\s+[A-Za-z_]/ : /^\s*(async\s+)?(def|class)\s+[A-Za-z_]/;
  return lines.map((text, i) => ({ text: text.trim().replace(/:\s*$/, ""), line: i + 1, indent: text.search(/\S/) })).filter((o) => re.test(lines[o.line - 1]) && o.indent <= 4);
}

function jumpTo(pane, line) {
  const fullFold = pane.querySelector('details[data-fold="full"]');
  if (fullFold) fullFold.open = true;
  const target = pane.querySelector(`.code-line[data-line="${line}"]`);
  if (!target) return;
  target.scrollIntoView({ block: "center", behavior: "smooth" });
  target.classList.add("flash");
  setTimeout(() => target.classList.remove("flash"), 1600);
}

function bindAnnotated(pane, v) {
  pane.querySelectorAll("[data-jump], .mm-tick").forEach((a) => a.addEventListener("click", () => jumpTo(pane, a.dataset.jump || a.dataset.line)));
  pane.querySelectorAll(".m2c-row").forEach((row) => row.addEventListener("click", () => {
    if (state.annotating) return;
    const i = +row.dataset.entry;
    const e = v.mapping.entries[i];
    const first = e.lines?.[0]?.[0];
    const fullFold = pane.querySelector('details[data-fold="full"]');
    fullFold.open = true;
    const target = pane.querySelector(`.code-line[data-line="${first}"]`);
    if (target) {
      target.scrollIntoView({ block: "center", behavior: "smooth" });
      pane.querySelectorAll(`.code-line[data-entry="${i}"]`).forEach((l) => { l.classList.add("flash"); setTimeout(() => l.classList.remove("flash"), 1600); });
    }
  }));
  pane.querySelectorAll(".code-line.mapped").forEach((line) => line.addEventListener("click", () => {
    if (state.annotating) return;
    const row = pane.querySelector(`.m2c-row[data-entry="${line.dataset.entry}"]`);
    pane.querySelector('details[data-fold="m2c"]').open = true;
    row?.scrollIntoView({ block: "center", behavior: "smooth" });
    row?.classList.add("flash");
    setTimeout(() => row?.classList.remove("flash"), 1600);
  }));
}

// ----------------------------------------------------------------------------------- diff

// Version chosen in the Diff dropdown, per run and primary version. Without a choice the diff is
// against the parent; a version without a parent starts with the version listed before it, and
// the first version starts with no diff until a version is chosen.
const diffChoice = new Map();
let diffShowAll = false;

function diffDefault(v, list) {
  const p = parentOf(v.id);
  if (p && list.some((x) => x.id === p)) return { id: p, note: "" };
  const prev = list[list.findIndex((x) => x.id === v.id) - 1];
  return prev
    ? { id: prev.id, note: `${esc(v.short)} has no parent; the diff starts with ${esc(prev.short)}, the version before it.` }
    : { id: "", note: `${esc(v.short)} is the first version and has no parent. Choose a version to compare its code with.` };
}

function renderDiff(pane, v) {
  const host = pane.querySelector("#diff-host");
  if (!host) return;
  const list = versions();
  const key = `${state.runKey}|${v.id}`;
  const def = diffDefault(v, list);
  const chosen = list.some((x) => x.id === diffChoice.get(key));
  const other = version(chosen ? diffChoice.get(key) : def.id);
  const parentId = parentOf(v.id);
  const label = (x) => `${esc(x.short)}${x.id === parentId ? " · parent" : ""}`;
  const options = `${other ? "" : `<option value="" selected>Choose a version</option>`}${list.filter((x) => x.id !== v.id).map((x) => `<option value="${esc(x.id)}" ${x.id === other?.id ? "selected" : ""}>${label(x)}</option>`).join("")}`;
  let stat = "", body = `<p class="muted diff-note">${def.note}</p>`, parts = [], d = null, hl = null;
  if (other) {
    d = diffLines(other.code, v.code);
    const rows = sideBySide(d.ops);
    const nAdd = d.ops.filter((o) => o.op === "+").length, nDel = d.ops.filter((o) => o.op === "-").length;
    stat = `<span class="diff-stat"><span class="n-del">−${nDel}</span> <span class="n-add">+${nAdd}</span> lines</span>${nAdd + nDel ? `<button class="btn" id="diff-all">${diffShowAll ? "Collapse unchanged lines" : "Show all lines"}</button>` : ""}`;
    parts = diffShowAll ? [{ type: "rows", rows }] : collapse(rows);
    hl = { a: highlightLines(other.code, other.language), b: highlightLines(v.code, v.language) };
    const note = !chosen && def.note && other.id === def.id ? `<p class="muted diff-note">${def.note}</p>` : "";
    body = nAdd + nDel
      ? `${note}<div class="sbs-wrap" data-annot="code:diff ${esc(other.short)} to ${esc(v.short)}"><table class="sbs"><colgroup><col class="c-ln"><col><col class="c-ln"><col></colgroup>
          <thead><tr><th colspan="2">${label(other)}</th><th colspan="2">${esc(v.short)}</th></tr></thead>
          ${parts.map((p, k) => (p.type === "gap" ? gapHtml(p, k) : `<tbody>${p.rows.map((r) => rowHtml(r, d, hl, other, v)).join("")}</tbody>`)).join("")}</table></div>`
      : `${note}<p class="muted diff-note">The code of ${esc(other.short)} and ${esc(v.short)} is identical.</p>`;
  }
  host.innerHTML = `<div class="controls diff-controls"><label>Compare ${esc(v.short)} with <select id="diff-against">${options}</select></label>${stat}</div>${body}`;
  host.querySelector("#diff-against").addEventListener("change", (e) => { diffChoice.set(key, e.target.value); diffShowAll = false; renderDiff(pane, v); });
  host.querySelector("#diff-all")?.addEventListener("click", () => { diffShowAll = !diffShowAll; renderDiff(pane, v); });
  host.querySelectorAll("tbody.gap").forEach((tb) => tb.addEventListener("click", () => {
    const p = parts[+tb.dataset.gap];
    const shown = document.createElement("tbody");
    shown.innerHTML = p.rows.map((r) => rowHtml(r, d, hl, other, v)).join("");
    tb.replaceWith(shown);
  }));
}

function gapHtml(p, k) {
  const first = p.rows[0], last = p.rows[p.rows.length - 1];
  return `<tbody class="gap" data-gap="${k}"><tr><td colspan="4"><button class="diff-gap" title="Lines ${first.a + 1}–${last.a + 1} on the left, ${first.b + 1}–${last.b + 1} on the right">⋯ ${p.rows.length} unchanged lines</button></td></tr></tbody>`;
}

// One row: line number and code on each side. A paired removed and added line marks the
// characters that differ when the two lines share most of their text.
function rowHtml(r, d, hl, other, v) {
  let spanA = null, spanB = null;
  if (r.kind === "chg") {
    const x = d.a[r.a], y = d.b[r.b], s = changedSpan(x, y);
    if (s.a[1] - s.a[0] < 0.7 * x.length || s.b[1] - s.b[0] < 0.7 * y.length) { spanA = s.a; spanB = s.b; }
  }
  const cell = (i, html, span) => (i < 0
    ? `<td class="ln none"></td><td class="tx none"></td>`
    : `<td class="ln">${i + 1}</td><td class="tx">${(span ? markRange(html[i] || "", span[0], span[1]) : html[i]) || " "}</td>`);
  const ref = r.b >= 0 ? `${esc(v.short)} line ${r.b + 1}` : `${esc(other.short)} line ${r.a + 1}`;
  return `<tr class="${r.kind}" data-annot="code:diff ${esc(other.short)} to ${esc(v.short)}:${ref}">${cell(r.a, hl.a, spanA)}${cell(r.b, hl.b, spanB)}</tr>`;
}

export function initExplain() {
  const rerender = () => { renderExplanation(); renderCode(); };
  on("selection", rerender);
  on("run", rerender);
}
