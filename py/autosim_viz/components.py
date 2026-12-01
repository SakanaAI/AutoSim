"""Interactive Marimo UI primitives for ``notebooks/analysis.py``."""

from __future__ import annotations

import base64
import difflib
import html as _html
import json
from pathlib import Path

import pandas as pd

from .run import Run
from .summary import step_curves

SCATTER_CONFIG = {"displayModeBar": False, "scrollZoom": False, "doubleClick": False}


def _mo():
    import marimo as mo

    return mo


def folded(title: str, build):
    """A closed fold whose content ``build()`` is computed only when the reader opens it."""
    mo = _mo()
    return mo.accordion({title: mo.lazy(build, show_loading_indicator=True)})


def _language(run: Run, version_id: str) -> str:
    return {"julia": "jl"}.get(run.versions[version_id].language, run.versions[version_id].language or "python")


def steps_table(run: Run, version_id: str) -> pd.DataFrame:
    """Error by rollout step of a version: one row per (case, step)."""
    rows = [{"case": case, "step": i + 1, "error": value} for case, values in step_curves(run, version_id).items() for i, value in enumerate(values)]
    return pd.DataFrame(rows, columns=["case", "step", "error"])


def goal_keys(run: Run, references: bool = False) -> list[str]:
    """The goal metrics an admitted version records (:attr:`Run.goal_metric_keys`), in the goal's
    order; with ``references``, each followed by its recorded reference values (``ref:<control>:<key>``)."""
    recorded = set(run.metric_keys(min_versions=1))
    out = []
    for key in run.goal_metric_keys:
        if key in recorded:
            out.append(key)
            if references:
                out += sorted(k for k in recorded if k.startswith("ref:") and k.endswith(":" + key))
    return out


def journal_view(run: Run):
    """The run's development journal as a table: per iteration why the parent was chosen
    (``selection``) and what each rejected attempt tried (``tried``)."""
    mo = _mo()
    frame = run.journal_frame()
    if frame.empty:
        return mo.md("This run recorded no development journal (KB table `journal`).")
    return mo.ui.table(frame, page_size=10, show_column_summaries=False, show_data_types=False, selection=None, show_download=False, wrapped_columns=["text"])


def video_size(path) -> tuple[int, int] | None:
    """Width and height of an MP4 file from its first video track header (``tkhd``), or None."""
    try:
        data = Path(path).read_bytes()
    except OSError:
        return None
    start = 0
    while True:
        at = data.find(b"tkhd", start)
        if at < 0:
            return None
        size = int.from_bytes(data[at - 4:at], "big")
        end = at - 4 + size
        if 84 <= size <= 120 and end <= len(data):
            width, height = int.from_bytes(data[end - 8:end - 4], "big") >> 16, int.from_bytes(data[end - 4:end], "big") >> 16
            if width and height:
                return width, height
        start = at + 4


def _clip_src(mo, path: Path) -> str:
    # On a server marimo serves the file and gives a URL; elsewhere it inlines the bytes.
    import re as _re

    text = mo.video(path).text
    found = _re.search(r"src='([^']+)'", text) or _re.search(r'src="([^"]+)"', text)
    src = found.group(1) if found else "data:video/mp4;base64," + base64.b64encode(path.read_bytes()).decode()
    return "./" + src if src.startswith("@file/") else src


# Synchronized video player script: the first clip that loads leads, the others follow it.
# Clip time is the playback position in seconds, not a forecast lead. When ``KEY`` is set,
# playback time is saved in sessionStorage on explicit actions (seek, play, pause, end).
_SYNCED_CLIPS_JS = r"""
const at=location.href.indexOf('/@file/');
const vs=[...document.querySelectorAll('video')], p=document.getElementById('p'), s=document.getElementById('s'), t=document.getElementById('t'), msg=document.getElementById('m');
const store=(()=>{ if(!KEY) return null; try { const w=window.sessionStorage, k='autosim-probe'; w.setItem(k,'1'); w.removeItem(k); return w; } catch(e) { return null; } })();
let pending=vs.length, ready=false, dur=0, lead=null;
const fmt=x=>x.toFixed(1);
const live=()=>vs.filter(v=>!v.dataset.failed && isFinite(v.duration) && v.duration>0);
function show(x){ t.textContent='Clip time '+fmt(x)+' s / '+fmt(dur)+' s'; s.setAttribute('aria-valuetext', fmt(x)+' of '+fmt(dur)+' seconds of clip time'); }
function save(x){ if(!store || !ready) return; try { store.setItem(KEY, JSON.stringify({t:x})); } catch(e) {} }
function saved(){ if(!store) return null; try { const o=JSON.parse(store.getItem(KEY)||'null'); return (o && typeof o.t==='number' && isFinite(o.t) && o.t>=0) ? o.t : null; } catch(e) { return null; } }
function note(text){ msg.textContent=(msg.textContent ? msg.textContent+' ' : '')+text; }
function start(){
  const ok=live();
  if(!ok.length){ note('No clip could be loaded.'); return; }
  lead=ok[0]; dur=Math.min(...ok.map(v=>v.duration));
  if(Math.max(...ok.map(v=>v.duration))-dur>0.05) note('The clips differ in length; playback stops at the shorter one ('+fmt(dur)+' s).');
  const kept=saved(), x=kept===null ? 0 : Math.min(kept, dur);
  ok.forEach(v=>{ v.currentTime=x; });
  s.max=String(dur); s.value=String(x); s.disabled=false; p.disabled=false; show(x); ready=true;
  ok.forEach(v=>{
    v.addEventListener('timeupdate', ()=>{
      if(v!==lead) return;
      const x=Math.min(lead.currentTime, dur);
      live().forEach(o=>{ if(o!==lead && Math.abs(o.currentTime-x)>0.08) o.currentTime=x; });
      s.value=String(x); show(x);
      if(!lead.paused) save(x);
      if(!lead.paused && x>=dur-0.02) stop();
    });
    v.addEventListener('ended', ()=>{ if(v===lead) stop(); });
  });
}
function stop(){ live().forEach(v=>v.pause()); p.textContent='Play'; if(lead) save(Math.min(lead.currentTime, dur)); }
function settle(v){ if(v.dataset.settled) return; v.dataset.settled='1'; pending-=1; if(pending===0) start(); }
vs.forEach(v=>{
  v.addEventListener('loadedmetadata', ()=>settle(v));
  v.addEventListener('error', ()=>{
    if(v.dataset.failed) return;
    v.dataset.failed='1';
    note('The clip of '+v.dataset.name+' could not be loaded.');
    if(v===lead){ lead=live()[0] || null; stop(); if(!lead){ p.disabled=true; s.disabled=true; } }
    settle(v);
  });
  const u=v.dataset.src; v.src=(at>=0 && u.startsWith('./@file/')) ? location.href.slice(0, at)+u.slice(1) : u;
});
if(!vs.length) note('No clip to play.');
p.onclick=()=>{
  if(!ready || !lead) return;
  if(lead.paused){
    const x=lead.currentTime>=dur-0.02 ? 0 : lead.currentTime;
    live().forEach(v=>{ v.currentTime=x; const r=v.play(); if(r && r.catch) r.catch(()=>{}); });
    p.textContent='Pause'; save(x);
  } else { stop(); }
};
function seek(x){
  if(!ready) return;
  x=Math.max(0, Math.min(x, dur));
  live().forEach(v=>{ v.currentTime=x; });
  s.value=String(x); show(x); save(x);
}
s.oninput=()=>seek(Number(s.value));
s.onkeydown=(event)=>{
  if(event.key==='End'){
    event.preventDefault();
    seek(dur);
    return;
  }
  const direction={ArrowLeft:-1, ArrowDown:-1, ArrowRight:1, ArrowUp:1}[event.key];
  if(!direction) return;
  event.preventDefault();
  seek(Number(s.value)+direction*0.1);
};
"""


def synced_clips_page(entries: list[tuple[str, Path | None]], caption: str = "", state_key: str | None = None, height: str | None = None):
    """Clips played in step by one control, as an iframe. ``entries`` are (name, video path or
    None); a None path is shown as a missing clip of that name, never replaced by another case.
    ``state_key`` keeps the clip time in the browser session (sessionStorage) under that key."""
    mo = _mo()
    playable = [(name, path) for name, path in entries if path is not None and path.is_file()]
    if not playable:
        return None
    if height is None:
        size = next((video_size(path) for _, path in playable), None)
        per_width = (1150 - 10 * (len(entries) - 1)) / len(entries)
        height = f"{int(min(560, per_width * size[1] / size[0]) + 115) if size else 680}px"
    figures = []
    for name, path in entries:
        head = f'<figcaption><b>{_html.escape(name)}</b></figcaption>'
        if path is None or not path.is_file():
            figures.append(f'<figure style="flex:1;min-width:0;margin:0">{head}<div role="note" style="padding:24px 8px;border:1px dashed #cbd5e1;color:#6b7480">No clip of {_html.escape(name)} is recorded for this case.</div></figure>')
        else:
            figures.append(
                f'<figure style="flex:1;min-width:0;margin:0">{head}'
                f'<video muted playsinline preload="auto" style="width:100%;max-height:560px;object-fit:contain" data-name="{_html.escape(name)}" data-src="{_html.escape(_clip_src(mo, path))}"></video></figure>'
            )
    config = "const KEY=" + json.dumps(state_key).replace("</", "<\\/") + ";"
    page = f"""<!doctype html><html><body style="margin:0;font:13px system-ui,sans-serif">
<div style="display:flex;gap:8px;align-items:center;margin-bottom:6px"><button id="p" type="button" disabled>Play</button><input id="s" type="range" min="0" max="0" step="0.01" value="0" disabled aria-label="Clip time (playback seconds)" style="flex:1;min-width:80px"><span id="t" aria-live="off">Loading clips…</span></div>
<div style="color:#6b7480;margin-bottom:4px">{_html.escape(caption[:160])}</div><div id="m" role="status" style="color:#b42318;min-height:1em;margin-bottom:4px"></div><div style="display:flex;gap:10px">{"".join(figures)}</div>
<script>{config}{_SYNCED_CLIPS_JS}</script></body></html>"""
    return mo.iframe(page, height=height)


def source_view(run: Run, version_id: str, max_height: int = 520):
    """The source of a version, read-only, with highlighting and folding."""
    mo = _mo()
    text = run.source(version_id)
    if text is None:
        return mo.md("The source of this version is not in this copy of the run.")
    return mo.ui.code_editor(value=text, language=_language(run, version_id), disabled=True, max_height=max_height)


def diff_html(old: str, new: str, old_name: str = "before", new_name: str = "after", context: int = 3, max_height: int = 520):
    """A colored unified diff of two texts, with a one-line summary of added and removed lines."""
    mo = _mo()
    lines = list(difflib.unified_diff(old.splitlines(), new.splitlines(), fromfile=old_name, tofile=new_name, lineterm="", n=context))
    if not lines:
        return mo.md("No difference.")
    colors = {"+": "#e6f4ea", "-": "#fce8e6", "@": "#e8f0fe"}
    rows = "".join(f'<div style="background:{"#f1f3f4" if l.startswith(("+++", "---")) else colors.get(l[:1], "transparent")};white-space:pre">{_html.escape(l) or " "}</div>' for l in lines)
    added = sum(1 for l in lines if l.startswith("+") and not l.startswith("+++"))
    removed = sum(1 for l in lines if l.startswith("-") and not l.startswith("---"))
    return mo.vstack([mo.md(f"{added} lines added, {removed} removed."), mo.Html(f'<div style="font:12px/1.45 ui-monospace,Menlo,monospace;max-height:{max_height}px;overflow:auto;border:1px solid #e4e8e9">{rows}</div>')])
