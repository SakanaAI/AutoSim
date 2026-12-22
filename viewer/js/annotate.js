// Annotation mode: attach notes to parts of the page and copy them as Markdown for a coding agent.

import { $, esc } from "./util.js";
import { state, on, version } from "./state.js";

let notes = [];
let bar = null;
let toast = null;
let toastTimer = null;

async function copyText(text) {
  try {
    if (navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch { /* fall back to textarea copy */ }
  try {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.setAttribute("readonly", "");
    ta.style.cssText = "position:fixed;left:-9999px;top:0";
    document.body.appendChild(ta);
    ta.select();
    const ok = document.execCommand("copy");
    ta.remove();
    return ok;
  } catch {
    return false;
  }
}

function showCopiedToast(count) {
  if (!toast) {
    toast = document.createElement("div");
    toast.className = "annot-toast";
    document.body.appendChild(toast);
  }
  toast.textContent = `Copied ${count} note${count === 1 ? "" : "s"} to clipboard. Paste it into Sakana Code, Claude, Codex or another coding agent.`;
  toast.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { if (toast) toast.hidden = true; }, 3200);
}

// Notes stay in this browser's local storage, one list per run directory.
const storeKey = () => `autosim-viewer-notes:${state.run?.dirs?.runDir || state.runKey}`;
function load() { try { notes = JSON.parse(localStorage.getItem(storeKey()) || "[]"); } catch { notes = []; } }
function save() { try { localStorage.setItem(storeKey(), JSON.stringify(notes)); } catch { /* storage refused: notes last until the page closes */ } updateCount(); markNotes(); }

// Mark every annotated element that has a note (the left edge turns amber).
function markNotes() {
  const refs = new Set(notes.map((n) => n.ref));
  document.querySelectorAll(".has-note").forEach((el) => el.classList.remove("has-note"));
  document.querySelectorAll("[data-annot]").forEach((el) => { if (refs.has(el.dataset.annot)) el.classList.add("has-note"); });
  const short = version(state.primary)?.short;
  for (const n of notes) {
    const m = n.ref.match(/^code:([^:]+):line (\d+)$/);
    if (m && m[1] === short) document.querySelector(`.code-line[data-line="${m[2]}"]`)?.classList.add("has-note");
  }
}

function renderNoteList() {
  const host = $("#note-list");
  host.innerHTML = notes.length ? notes.map((n, i) => `<div class="note-item"><div><div class="ref">${esc(refLabel(n.ref))}${n.primary ? ` · primary ${esc(n.primary)}` : ""}</div><textarea data-i="${i}">${esc(n.text)}</textarea></div><button data-del="${i}" title="Delete this note">Delete</button></div>`).join("") : `<p class="muted">No notes yet. Switch on Annotate and click a part of the page.</p>`;
  host.querySelectorAll("textarea[data-i]").forEach((ta) => ta.addEventListener("input", () => { notes[+ta.dataset.i].text = ta.value; save(); $("#notes-md").value = markdown(); }));
  host.querySelectorAll("[data-del]").forEach((b) => b.addEventListener("click", () => { notes.splice(+b.dataset.del, 1); save(); renderNoteList(); $("#notes-md").value = markdown(); }));
}

function updateCount() {
  $("#annot-count").textContent = `(${notes.length})`;
  if (bar) bar.querySelector("[data-n]").textContent = notes.length;
}

function refLabel(ref) {
  return ref.split(":").filter(Boolean).map((p, i) => (i === 0 ? p[0].toUpperCase() + p.slice(1) : p)).join(" › ");
}

function openPopover(x, y, ref) {
  const pop = $("#popover");
  pop.hidden = false;
  pop.innerHTML = `<div class="muted" style="font-size:.75rem">${esc(refLabel(ref))}</div><textarea placeholder="Your note (for example: this term looks wrong, or try a higher value)"></textarea><div class="pa"><button class="btn" data-a="save">Add note</button><button class="btn ghost" data-a="cancel">Cancel</button></div>`;
  pop.style.left = `${Math.min(x, window.innerWidth - 340)}px`;
  pop.style.top = `${Math.min(y + 8, window.innerHeight - 160)}px`;
  const ta = pop.querySelector("textarea");
  ta.focus();
  pop.querySelector('[data-a="save"]').onclick = () => {
    const text = ta.value.trim();
    if (text) {
      notes.push({ ref, text, primary: version(state.primary)?.short || "", compare: state.compare.map((id) => version(id)?.short), at: new Date().toISOString() });
      save();
      copyText(markdown()).then((ok) => {
        if (!ok || !bar) return;
        const msg = bar.querySelector("[data-msg]");
        if (msg) {
          msg.textContent = "Copied.";
          setTimeout(() => { if (msg.textContent === "Copied.") msg.textContent = ""; }, 2000);
        }
      });
    }
    pop.hidden = true;
  };
  pop.querySelector('[data-a="cancel"]').onclick = () => { pop.hidden = true; };
}

function markdown() {
  const run = state.run;
  const lines = [`# Notes on the AutoSim run "${run.title}"`, "", `Run: ${run.key} (${run.info?.source || ""}). Dataset: ${run.datasetId}. Default metric: ${run.defaultMetric}.`, ""];
  notes.forEach((n, i) => {
    const ctx = [n.primary ? `primary ${n.primary}` : "", n.compare?.length ? `compared ${n.compare.join(", ")}` : ""].filter(Boolean).join("; ");
    lines.push(`${i + 1}. **${refLabel(n.ref)}**${ctx ? ` (${ctx})` : ""}`);
    lines.push(`   ${n.text.replace(/\n/g, "\n   ")}`);
  });
  if (!notes.length) lines.push("_No notes yet._");
  return lines.join("\n");
}

function openModal() {
  renderNoteList();
  $("#notes-md").value = markdown();
  $("#notes-copied").textContent = "";
  $("#modal-back").hidden = false;
  if (notes.length) {
    copyText($("#notes-md").value).then((ok) => {
      if (ok) $("#notes-copied").textContent = "Copied.";
    });
  }
}

function setMode(onMode) {
  const wasAnnotating = state.annotating;
  state.annotating = onMode;
  document.body.classList.toggle("annotating", onMode);
  $("#annotate-btn").classList.toggle("on", onMode);
  if (onMode && !bar) {
    bar = document.createElement("div");
    bar.style.cssText = "position:fixed;left:50%;bottom:14px;transform:translateX(-50%);background:#fff;border:1px solid #8a5a00;padding:6px 12px;z-index:65;font-size:.8125rem;display:flex;gap:10px;align-items:center";
    bar.innerHTML = `<span>Annotation mode: click any outlined part of the page to attach a note.</span><button class="btn" data-b="copy">Copy notes for agent (<span data-n>${notes.length}</span>)</button><button class="btn ghost" data-b="done">Done</button><span class="muted" data-msg></span>`;
    bar.querySelector('[data-b="copy"]').onclick = openModal;
    bar.querySelector('[data-b="done"]').onclick = () => setMode(false);
    document.body.appendChild(bar);
  }
  if (bar) bar.hidden = !onMode;
  if (!onMode) {
    $("#popover").hidden = true;
    if (wasAnnotating && notes.length) {
      copyText(markdown()).then((ok) => { if (ok) showCopiedToast(notes.length); });
    }
  }
}

export function initAnnotate() {
  $("#annotate-btn").addEventListener("click", () => setMode(!state.annotating));
  $("#modal-close").addEventListener("click", () => { $("#modal-back").hidden = true; });
  $("#notes-copy").addEventListener("click", async () => {
    const ok = await copyText($("#notes-md").value);
    if (ok) $("#notes-copied").textContent = "Copied.";
  });
  $("#notes-clear").addEventListener("click", () => { notes = []; save(); renderNoteList(); $("#notes-md").value = markdown(); });
  let pending = false;
  new MutationObserver(() => { if (pending) return; pending = true; requestAnimationFrame(() => { pending = false; markNotes(); }); })
    .observe(document.body, { childList: true, subtree: true });
  document.addEventListener("click", (e) => {
    if (!state.annotating) return;
    const target = e.target instanceof Element ? e.target : e.target?.parentElement;
    if (!target) return;
    if (target.closest("#popover, .modal, #annotate-btn, .mockbar") || (bar && bar.contains(target))) return;
    const line = target.closest(".code-line");
    const el = target.closest("[data-annot]");
    if (!line && !el) return;
    e.preventDefault();
    e.stopPropagation();
    const ref = line ? `code:${version(state.primary)?.short}:line ${line.dataset.line}` : el.dataset.annot;
    openPopover(e.clientX, e.clientY, ref);
  }, true);
  on("run", () => { load(); updateCount(); markNotes(); });
}
