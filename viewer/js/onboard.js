// First-visit walkthrough: one short tip at a time beside the part of the page it explains, with
// Next and Close and no overlay, so the page stays usable. Three steps: the version tree, the
// math-to-code blocks of the Code tab, and annotation. The ? button in the header starts it again.
// Progress is kept in localStorage under STORE_KEY:
//   done      the walkthrough was finished or closed (it no longer starts by itself)
//   closed    the user pressed Close (no tip shows by itself any more)
//   treeUsed  the user clicked a version once (the hint under the tabs is hidden)
//   m2cSeen   the math-to-code tip was shown at the blocks themselves
//   off       no tip starts by itself (for automated browser checks)

import { $, esc } from "./util.js";
import { state, on, emit } from "./state.js";

const STORE_KEY = "autosim-viewer-walkthrough";
let store = {};
let tip = null;
let step = -1;        // index into STEPS while the walkthrough runs
let single = null;    // a tip shown outside the walkthrough (math to code on first opening of Code)
let target = null;    // the highlighted element
let lastHtml = "";

function load() { try { return JSON.parse(localStorage.getItem(STORE_KEY) || "{}") || {}; } catch { return {}; } }
function save() { try { localStorage.setItem(STORE_KEY, JSON.stringify(store)); } catch { /* storage blocked: the walkthrough shows again next visit */ } }

const visible = (el) => { if (!el) return false; const r = el.getBoundingClientRect(); return r.width > 0 && r.height > 0; };
const inside = (r, box) => r.left >= box.left && r.right <= box.right && r.top >= box.top && r.bottom <= box.bottom;

function m2cBlock() {
  const el = $("#pane-code [data-onboard=\"m2c\"]") || $("#pane-code .m2c-row");
  return state.rightTab === "code" && visible(el) ? el : null;
}

// ------------------------------------------------------------------------------------- steps

function treeStep() {
  const title = "Model versions";
  if ($("#left").hidden) {
    return { anchor: $("#left-rail"), prefs: ["right", "bottom"], title,
      body: `<p>This panel holds the tree of program versions. Open it, then click a version to inspect it. Shift+click a version, or use <b>+ Compare</b>, to compare it with the one you inspect.</p>` };
  }
  // Point at the primary version from beside the panel, so the tip covers no other version.
  const canvas = $("#left-canvas");
  const node = $(`#tree-svg .tree-node[data-id="${CSS.escape(state.primary || "")}"]`);
  const c = canvas.getBoundingClientRect(), b = node?.querySelector(".body").getBoundingClientRect();
  const nodeOk = state.leftTab === "tree" && b && inside(b, c);
  const rect = nodeOk ? { left: b.left, right: c.right, top: b.top, bottom: b.bottom, width: c.right - b.left, height: b.height } : null;
  return { anchor: nodeOk ? node : canvas, rect, prefs: ["right", "bottom", "top"], title,
    body: `<p>Each circle is one version of the program, linked to the version it was derived from. Click a version to inspect it. Shift+click a version, or use <b>+ Compare</b> below the tree, to compare it with the one you inspect.</p>` };
}

function codeStep() {
  const title = "Math to code";
  const block = m2cBlock();
  if (block) {
    return { anchor: block, prefs: ["bottom", "top", "left"], title, m2c: true,
      body: `<p>Each block pairs one term of the equations with the code lines that compute it. Click a block to jump to its lines in the full code; click a coloured code line to jump back to its block.</p>` };
  }
  const onCode = state.rightTab === "code";
  return { anchor: $("#right-tabs button[data-tab=\"code\"]"), prefs: ["bottom", "right"], title,
    body: onCode ? `<p>Versions with a math-to-code mapping show one block per term of the equations here, each linked to the code lines that compute it. This version has no mapping.</p>`
      : `<p>The Code tab pairs each term of the equations with the code lines that compute it, and jumps between the two.</p>`,
    extra: onCode ? "" : `<button class="btn" data-ob="open-code">Open the Code tab</button>` };
}

function annotateStep() {
  return { anchor: $("#annotate-btn"), prefs: ["bottom", "left"], title: "Notes for your agent",
    body: `<p>Press <b>Annotate</b>, then click a chart, a metric, an equation or a question to attach a note. <b>Copy notes for agent</b> gives Markdown that cites the run and the versions: paste it into your coding agent.</p><p class="ob-muted">The <b>?</b> button shows this walkthrough again.</p>` };
}

const STEPS = [treeStep, codeStep, annotateStep];

// ------------------------------------------------------------------------------------- display

function ensureTip() {
  if (tip) return tip;
  tip = document.createElement("div");
  tip.className = "onboard-tip";
  tip.id = "onboard-tip";
  tip.setAttribute("role", "dialog");
  tip.setAttribute("aria-label", "Walkthrough");
  tip.hidden = true;
  document.body.appendChild(tip);
  tip.addEventListener("click", (e) => {
    const act = e.target.closest("[data-ob]")?.dataset.ob;
    if (act === "next") next();
    else if (act === "close") close(true);
    else if (act === "ok") close(false);
    else if (act === "open-code") emit("tab", "code");
  });
  return tip;
}

function clearTarget() {
  target?.classList.remove("onboard-target");
  target = null;
}

function render(focus = false) {
  const spec = step >= 0 ? STEPS[step]() : single ? single() : null;
  if (!spec || !visible(spec.anchor)) { if (tip) tip.hidden = true; clearTarget(); return; }
  if (spec.m2c && !store.m2cSeen) { store.m2cSeen = true; save(); }
  const el = ensureTip();
  const last = step === STEPS.length - 1;
  const actions = step >= 0
    ? `${spec.extra || ""}<button class="btn ob-next" data-ob="next">${last ? "Done" : "Next"}</button><button class="btn ghost" data-ob="close">Close</button>`
    : `<button class="btn ob-next" data-ob="ok">Got it</button>`;
  const html = `<div class="ob-head"><b>${esc(spec.title)}</b>${step >= 0 ? `<span class="ob-count">${step + 1} of ${STEPS.length}</span>` : ""}</div>${spec.body}<div class="ob-actions">${actions}</div><span class="ob-arrow"></span>`;
  if (html !== lastHtml || el.hidden) { el.innerHTML = html; lastHtml = html; }
  el.hidden = false;
  if (target !== spec.anchor) { clearTarget(); target = spec.anchor; target.classList.add("onboard-target"); }
  place(el, spec.rect || spec.anchor.getBoundingClientRect(), spec.prefs);
  if (focus) el.querySelector(".ob-next")?.focus({ preventScroll: true });
}

// Put the tip on the first side of the anchor where it fits, keep it in the viewport, and point
// the arrow at the anchor.
function place(el, a, prefs) {
  const vw = document.documentElement.clientWidth, vh = window.innerHeight;
  const w = el.offsetWidth, h = el.offsetHeight, gap = 12, m = 8;
  const fits = { right: a.right + gap + w <= vw - m, left: a.left - gap - w >= m, bottom: a.bottom + gap + h <= vh - m, top: a.top - gap - h >= m };
  const side = prefs.find((p) => fits[p]) || ["bottom", "top", "right", "left"].find((p) => fits[p]) || "bottom";
  const cx = a.left + a.width / 2, cy = a.top + a.height / 2;
  let x = side === "right" ? a.right + gap : side === "left" ? a.left - gap - w : cx - w / 2;
  let y = side === "bottom" ? a.bottom + gap : side === "top" ? a.top - gap - h : cy - h / 2;
  if (side === "bottom" || side === "top") x = Math.min(x, a.right - 24);   // keep the arrow on the anchor
  x = Math.max(m, Math.min(x, vw - m - w));
  y = Math.max(m, Math.min(y, vh - m - h));
  el.style.left = `${Math.round(x)}px`;
  el.style.top = `${Math.round(y)}px`;
  el.dataset.side = side;
  const arrow = el.querySelector(".ob-arrow");
  if (side === "right" || side === "left") { arrow.style.top = `${Math.max(12, Math.min(h - 12, cy - y))}px`; arrow.style.left = ""; }
  else { arrow.style.left = `${Math.max(12, Math.min(w - 12, cx - x))}px`; arrow.style.top = ""; }
}

let rafPending = false;
function reposition() {
  if (rafPending || !tip || tip.hidden && step < 0 && !single) return;
  rafPending = true;
  requestAnimationFrame(() => { rafPending = false; if (step >= 0 || single) render(); });
}

// ------------------------------------------------------------------------------------- flow

export function startWalkthrough(focus = true) {
  single = null;
  step = 0;
  render(focus);
}

function next() {
  if (step < 0) return;
  if (step >= STEPS.length - 1) { close(false); return; }
  step += 1;
  render(true);
}

// closedByUser: the Close button or Escape. Finishing the last step only marks the walkthrough done.
function close(closedByUser) {
  if (step >= 0) { store.done = true; if (closedByUser) store.closed = true; save(); }
  step = -1;
  single = null;
  if (tip) tip.hidden = true;
  clearTarget();
  updateHint();
}

function updateHint() {
  $("#left-hint").hidden = !!(store.treeUsed || store.done || store.off);
}

// The math-to-code tip at the blocks themselves, the first time the user opens the Code tab
// (unless the walkthrough already showed it there, or the user closed the walkthrough).
function maybeM2cTip() {
  if (step >= 0 || single || store.m2cSeen || store.closed || store.off) return;
  requestAnimationFrame(() => {
    if (step >= 0 || single || store.m2cSeen || !m2cBlock()) return;
    single = () => ({ ...codeStep(), extra: "" });
    render();
  });
}

export function initOnboard() {
  store = load();
  $("#tour-btn").addEventListener("click", () => startWalkthrough(true));
  document.addEventListener("keydown", (e) => { if (e.key === "Escape" && (step >= 0 || single)) close(step >= 0); });
  window.addEventListener("resize", reposition);
  window.addEventListener("scroll", reposition, { capture: true, passive: true });
  for (const ev of ["selection", "left-panel", "run", "metric"]) on(ev, reposition);
  for (const ev of ["pointerup", "wheel"]) $("#tree-svg").addEventListener(ev, reposition, { passive: true });   // pan and zoom move the anchored version
  on("right-tab", (tab) => {
    if (step >= 0 || single) requestAnimationFrame(() => render());
    if (tab === "code") maybeM2cTip();
    else if (single) close(false);
  });
  on("selection", () => { if (state.rightTab === "code") maybeM2cTip(); });
  on("tree-used", () => {
    if (!store.treeUsed) { store.treeUsed = true; save(); updateHint(); }
    if (step === 0) requestAnimationFrame(() => next());
  });
  on("ready", () => {
    updateHint();
    if (!store.done && !store.off) setTimeout(() => { if (step < 0) startWalkthrough(false); }, 500);
  });
}
