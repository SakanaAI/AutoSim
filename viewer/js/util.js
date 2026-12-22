// Shared helpers: DOM, number format, Markdown with math, colour scales, code tokens.

export const $ = (sel, root = document) => root.querySelector(sel);
export const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

export function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
}

/** One line of plain text with its `code spans` set as code, escaped for HTML. */
export function inlineCode(s) {
  return esc(s).replace(/`([^`]+)`/g, "<code>$1</code>");
}

export function fmt(x, digits = 3) {
  if (x === null || x === undefined || !Number.isFinite(x)) return "—";
  const a = Math.abs(x);
  if (a === 0) return "0";
  if (a >= 1e5 || a < 1e-3) return x.toExponential(2);
  return Number(x.toPrecision(digits)).toString();
}

export function pct(delta) {
  if (!Number.isFinite(delta)) return "";
  const a = Math.abs(delta);
  if (a === 0) return "0%";
  const s = a < 0.001 ? (delta * 100).toPrecision(1) : (delta * 100).toFixed(a >= 0.995 ? 2 : a < 0.1 ? 1 : 0);
  return `${delta > 0 ? "+" : ""}${s}%`;
}

/** Relative change from `ref` to `x`, signed so that a negative number is always an improvement. */
// Relative change of x against ref (sign of the actual change) and whether it is an improvement.
export function delta(x, ref, direction) {
  if (!Number.isFinite(x) || !Number.isFinite(ref) || ref === 0) return null;
  const rel = (x - ref) / Math.abs(ref);
  return { rel, cls: rel === 0 ? "" : (direction === "higher" ? rel > 0 : rel < 0) ? "better" : "worse" };
}

export function improvement(x, ref, direction) {
  if (!Number.isFinite(x) || !Number.isFinite(ref) || ref === 0) return NaN;
  const rel = (x - ref) / Math.abs(ref);
  return direction === "higher" ? -rel : rel;
}

export function duration(seconds) {
  if (!Number.isFinite(seconds)) return "—";
  if (seconds < 59.5) return `${Math.round(seconds)} s`;
  const h = Math.floor(seconds / 3600);
  const m = Math.round((seconds % 3600) / 60);
  return h ? `${h} h ${m} min` : `${m} min`;
}

export function thousands(n) {
  return Number.isFinite(n) ? n.toLocaleString("en-US") : "—";
}

/** Concise label describing whether `--analysis-media video` was used for the run. */
export function videoModeLabel(info) {
  if (info?.analysisMedia !== "video") return "off";
  const parts = [];
  if (Number.isFinite(info.analysisMediaFps)) parts.push(`${info.analysisMediaFps} fps`);
  if (Number.isFinite(info.analysisMediaCases)) parts.push(`${info.analysisMediaCases} case${info.analysisMediaCases === 1 ? "" : "s"}`);
  return parts.length ? `on (${parts.join(", ")})` : "on";
}

// ------------------------------------------------------------------------------------------ math

// Display math that wraps inside its column. The source is split at top-level separators
// (",\quad", ";\qquad", "\\", ...), and each part is rendered in inline mode with \displaystyle,
// where KaTeX may also break the line after relations and binary operators.
export function texBlock(src) {
  if (!src) return "";
  return `<span class="texblock">${mathParts(src).map((p) => `<span class="texpart">${renderPart(p)}</span>`).join("")}</span>`;
}

// An equation that is one aligned block is split into its rows (alignment marks dropped).
function mathParts(src) {
  const m = src.match(/^\s*\\begin\{(aligned|align\*?|gathered|split)\}([\s\S]*)\\end\{\1\}\s*$/);
  return m ? splitTopLevel(m[2], true) : splitTopLevel(src);
}

// A part with long \text{...} phrases is rendered as flowing text with inline math, so it wraps.
function renderPart(p) {
  const pieces = [];
  let i = 0, last = 0, depth = 0, longText = false;
  while (i < p.length) {
    if (p[i] === "\\" && depth === 0 && p.startsWith("\\text{", i)) {
      let j = i + 6, d = 1;
      while (j < p.length && d > 0) { j++; if (p[j] === "{" && p[j - 1] !== "\\") d++; else if (p[j] === "}" && p[j - 1] !== "\\") d--; }
      const text = p.slice(i + 6, j);
      if (text.length > 25) longText = true;
      pieces.push({ math: p.slice(last, i) }, { text });
      i = last = j + 1;
      continue;
    }
    if (p[i] === "\\") { i += 2; continue; }
    if (p[i] === "{") depth++;
    else if (p[i] === "}" && depth > 0) depth--;
    i++;
  }
  if (!longText) return tex(`\\displaystyle ${p}`);
  pieces.push({ math: p.slice(last) });
  return `<span class="texmix">${pieces.map((x) => (x.text !== undefined ? `<span class="tx">${esc(x.text)}</span>` : x.math.trim() ? tex(x.math) : "")).join("")}</span>`;
}

// Shrink rendered parts that still overflow their column (down to 60%); beyond that they scroll.
export function fitMath(root = document) {
  requestAnimationFrame(() => {
    for (const el of root.querySelectorAll(".texpart")) {
      if (!el.offsetParent) continue;
      el.style.fontSize = "";
      let size = 1;
      for (let k = 0; k < 4 && el.scrollWidth > el.clientWidth + 1 && size > 0.6; k++) {
        size = Math.max(0.6, size * Math.min(0.97, el.clientWidth / el.scrollWidth));
        el.style.fontSize = `${size.toFixed(3)}em`;
      }
    }
  });
}

const SEPARATORS = [/^[,;]\s*\\qquad\b/, /^[,;]\s*\\quad\b/, /^[,;]\s*\\[;:, ]\s*(\\[;:, ]\s*)*/, /^\\qquad\b/, /^\\quad\b/, /^\\\\(\[[^\]]*\])?/];

function splitTopLevel(s, dropAmp = false) {
  const parts = [];
  let depth = 0, start = 0, i = 0;
  if (dropAmp) {
    let out = "", d = 0;
    for (let k = 0; k < s.length; k++) {
      const c = s[k];
      if (c === "\\") { const name = s.slice(k + 1).match(/^[A-Za-z]+/)?.[0]; if (name === "begin") d++; else if (name === "end") d--; out += c + (name || s[k + 1] || ""); k += name ? name.length : 1; continue; }
      if (c === "&" && d === 0) continue;
      out += c;
    }
    s = out;
  }
  let paren = 0;
  while (i < s.length) {
    const ch = s[i];
    if (ch === "(" || ch === "[") paren++;
    else if ((ch === ")" || ch === "]") && paren > 0) paren--;
    if (depth === 0 && paren === 0 && (ch === "," || ch === ";" || ch === "\\")) {
      const rest = s.slice(i);
      const m = SEPARATORS.map((re) => rest.match(re)).find(Boolean);
      if (m) {
        const keep = ch === "," || ch === ";" ? ch : "";
        parts.push(s.slice(start, i) + keep);
        i += m[0].length;
        start = i;
        continue;
      }
    }
    if (ch === "\\") {
      const name = s.slice(i + 1).match(/^[A-Za-z]+/)?.[0];
      if (!name) { i += 2; continue; }
      if (name === "begin" || name === "left") depth++;
      else if ((name === "end" || name === "right") && depth > 0) depth--;
      i += 1 + name.length;
      continue;
    }
    if (ch === "{") depth++;
    else if (ch === "}" && depth > 0) depth--;
    i++;
  }
  parts.push(s.slice(start));
  return parts.map((p) => p.trim()).filter(Boolean);
}

export function tex(src, display = false) {
  if (!src) return "";
  try {
    return window.katex.renderToString(src, { displayMode: display, throwOnError: false, strict: "ignore", output: "html" });
  } catch {
    return `<code>${esc(src)}</code>`;
  }
}

function inline(text) {
  // Split out inline math first so Markdown emphasis does not touch it.
  const parts = [];
  let rest = text;
  const re = /\$\$([^$]+)\$\$|\$([^$\n]+?)\$/;
  while (rest.length) {
    const m = re.exec(rest);
    if (!m) { parts.push({ t: rest }); break; }
    if (m.index) parts.push({ t: rest.slice(0, m.index) });
    parts.push({ m: m[1] ?? m[2], d: Boolean(m[1]) });
    rest = rest.slice(m.index + m[0].length);
  }
  return parts.map((p) => {
    if (p.m !== undefined) return tex(p.m, p.d);
    let s = esc(p.t);
    s = s.replace(/`([^`]+)`/g, "<code>$1</code>");
    s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    s = s.replace(/(^|[^*\w])\*([^*\n]+)\*(?!\w)/g, "$1<em>$2</em>");
    s = s.replace(/\[([^\]]+)\]\(([^)]+)\)/g, (_m, t, u) => /^https?:/.test(u) ? `<a href="${u}" target="_blank" rel="noopener">${t}</a>` : t);
    return s;
  }).join("");
}

/** Small Markdown renderer: headings, paragraphs, lists, pipe tables, block quotes, $math$. */
export function markdown(src) {
  if (!src) return "";
  const lines = String(src).replace(/\r/g, "").split("\n");
  const out = [];
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    if (!line.trim()) { i++; continue; }
    let m;
    if ((m = /^(#{1,6})\s+(.*)$/.exec(line))) {
      const level = Math.min(6, m[1].length + 2);
      out.push(`<h${level}>${inline(m[2])}</h${level}>`);
      i++;
    } else if (/^\s*\$\$/.test(line)) {
      const buf = [line.replace(/^\s*\$\$/, "")];
      i++;
      while (i < lines.length && !/\$\$\s*$/.test(buf[buf.length - 1])) buf.push(lines[i++]);
      out.push(`<div class="eq-math">${tex(buf.join("\n").replace(/\$\$\s*$/, ""), true)}</div>`);
    } else if (/^\s*\|/.test(line)) {
      const rows = [];
      while (i < lines.length && /^\s*\|/.test(lines[i])) rows.push(lines[i++]);
      const cells = (r) => r.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim());
      const body = rows.filter((r) => !/^\s*\|[\s:|-]+\|\s*$/.test(r));
      out.push("<table>" + body.map((r, k) => `<tr>${cells(r).map((c) => (k === 0 ? `<th>${inline(c)}</th>` : `<td>${inline(c)}</td>`)).join("")}</tr>`).join("") + "</table>");
    } else if (/^\s*([-*]|\d+\.)\s+/.test(line)) {
      const ordered = /^\s*\d+\./.test(line);
      const items = [];
      while (i < lines.length && (/^\s*([-*]|\d+\.)\s+/.test(lines[i]) || (/^\s{2,}\S/.test(lines[i]) && items.length))) {
        if (/^\s*([-*]|\d+\.)\s+/.test(lines[i])) items.push(lines[i].replace(/^\s*([-*]|\d+\.)\s+/, ""));
        else items[items.length - 1] += " " + lines[i].trim();
        i++;
      }
      const tag = ordered ? "ol" : "ul";
      out.push(`<${tag}>${items.map((t) => `<li>${inline(t)}</li>`).join("")}</${tag}>`);
    } else if (/^>\s?/.test(line)) {
      const buf = [];
      while (i < lines.length && /^>\s?/.test(lines[i])) buf.push(lines[i++].replace(/^>\s?/, ""));
      out.push(`<blockquote>${inline(buf.join(" "))}</blockquote>`);
    } else {
      const buf = [];
      while (i < lines.length && lines[i].trim() && !/^(#{1,6}\s|\s*([-*]|\d+\.)\s+|\s*\||>)/.test(lines[i])) buf.push(lines[i++]);
      out.push(`<p>${inline(buf.join(" "))}</p>`);
    }
  }
  return out.join("\n");
}

export function firstSentence(text, max = 220) {
  if (!text) return "";
  const plain = String(text).replace(/\s+/g, " ").trim();
  const m = /^(.{20,}?[.;])\s/.exec(plain);
  const s = m ? m[1] : plain;
  return s.length > max ? s.slice(0, max - 1) + "…" : s;
}

// --------------------------------------------------------------------------------------- colours

/** Primary version first, then compared versions. */
export const COMPARE_COLORS = ["#c72828", "#2166ac", "#2a7f62", "#8a5a00", "#6b4c9a", "#d95f02", "#1b9e9e", "#7a7a7a"];

/** Background tints for math-to-code entries. */
export const MAP_COLORS = ["#4e79a7", "#59a14f", "#e15759", "#b07aa1", "#f28e2b", "#76b7b2", "#9c755f", "#edc948", "#bab0ac", "#86bcb6", "#d37295", "#8cd17d"];

export function hexToRgb(hex) {
  const n = parseInt(hex.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}
export function rgba(hex, a) {
  const [r, g, b] = hexToRgb(hex);
  return `rgba(${r},${g},${b},${a})`;
}

function interp(stops, t) {
  t = Math.max(0, Math.min(1, t));
  const k = t * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(k));
  const f = k - i;
  const a = stops[i], b = stops[i + 1];
  return [0, 1, 2].map((j) => Math.round(a[j] + (b[j] - a[j]) * f));
}

// RdBu (ColorBrewer, 11 classes), from red (0) to blue (1).
const RDBU = ["#67001f", "#b2182b", "#d6604d", "#f4a582", "#fddbc7", "#f7f7f7", "#d1e5f0", "#92c5de", "#4393c3", "#2166ac", "#053061"].map(hexToRgb);
const VIRIDIS = ["#440154", "#482878", "#3e4989", "#31688e", "#26828e", "#1f9e89", "#35b779", "#6ece58", "#b5de2b", "#fde725"].map(hexToRgb);

/** t in [0, 1]: 0 = worst (red), 1 = best (blue). Trimmed so the ends stay readable. */
export function rdbu(t) {
  const [r, g, b] = interp(RDBU, 0.08 + 0.84 * t);
  return `rgb(${r},${g},${b})`;
}
export function rdbuRgb(t) { return interp(RDBU, t); }
export function viridisRgb(t) { return interp(VIRIDIS, t); }
export function inkOn(t) { return t < 0.22 || t > 0.78 ? "#ffffff" : "#1c2026"; }

export function lut(fn) {
  const table = new Uint8ClampedArray(256 * 3);
  for (let i = 0; i < 256; i++) {
    const [r, g, b] = fn(i / 255);
    table[i * 3] = r; table[i * 3 + 1] = g; table[i * 3 + 2] = b;
  }
  return table;
}

// ----------------------------------------------------------------------------------- code tokens

const KW = new Set(("def class return if elif else for while in not and or is None True False import from as with try except finally raise lambda yield " +
  "function end const local global let begin module using struct mutable abstract type where do break continue nothing true false").split(" "));

/** Tokenize source lines for colouring. Tracks triple-quoted strings across lines. */
export function highlightLines(source, language) {
  const lines = (source || "").split("\n");
  let inTriple = null;
  return lines.map((line) => {
    let out = "";
    let i = 0;
    if (inTriple) {
      const end = line.indexOf(inTriple);
      if (end < 0) return `<span class="tok-s">${esc(line)}</span>`;
      out += `<span class="tok-s">${esc(line.slice(0, end + 3))}</span>`;
      i = end + 3;
      inTriple = null;
    }
    while (i < line.length) {
      const rest = line.slice(i);
      let m;
      if (rest.startsWith('"""') || rest.startsWith("'''")) {
        const q = rest.slice(0, 3);
        const end = rest.indexOf(q, 3);
        if (end < 0) { out += `<span class="tok-s">${esc(rest)}</span>`; inTriple = q; break; }
        out += `<span class="tok-s">${esc(rest.slice(0, end + 3))}</span>`; i += end + 3; continue;
      }
      if (rest[0] === "#") { out += `<span class="tok-c">${esc(rest)}</span>`; break; }
      if ((m = /^("([^"\\]|\\.)*"|'([^'\\]|\\.)*')/.exec(rest))) { out += `<span class="tok-s">${esc(m[0])}</span>`; i += m[0].length; continue; }
      if ((m = /^[A-Za-z_][A-Za-z0-9_!]*/.exec(rest))) { out += KW.has(m[0]) ? `<span class="tok-k">${m[0]}</span>` : esc(m[0]); i += m[0].length; continue; }
      if ((m = /^\d+(\.\d+)?([eE][+-]?\d+)?/.exec(rest))) { out += `<span class="tok-n">${m[0]}</span>`; i += m[0].length; continue; }
      out += esc(rest[0]); i++;
    }
    return out;
  });
}

// ------------------------------------------------------------------------------------- SVG axes

export function niceTicks(lo, hi, count = 6, log = false) {
  if (log) {
    const a = Math.floor(Math.log10(lo)), b = Math.ceil(Math.log10(hi));
    const ticks = [];
    for (let e = a; e <= b; e++) ticks.push(10 ** e);
    if (ticks.length < 3) { for (let e = a; e <= b; e++) { ticks.push(2 * 10 ** e, 5 * 10 ** e); } ticks.sort((x, y) => x - y); }
    return ticks.filter((t) => t >= lo * 0.999 && t <= hi * 1.001);
  }
  const span = hi - lo || Math.abs(hi) || 1;
  const step0 = span / count;
  const mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 2.5, 5, 10].map((f) => f * mag).find((s) => span / s <= count) || 10 * mag;
  const ticks = [];
  for (let i = Math.ceil(lo / step); i * step <= hi + step * 1e-9; i++) ticks.push(i === 0 ? 0 : Number((i * step).toPrecision(12)));
  return ticks;
}

export function scaleFn(d0, d1, r0, r1, log = false) {
  if (log) {
    const l0 = Math.log10(d0), l1 = Math.log10(d1);
    return (v) => r0 + ((Math.log10(Math.max(v, 1e-300)) - l0) / (l1 - l0 || 1)) * (r1 - r0);
  }
  return (v) => r0 + ((v - d0) / (d1 - d0 || 1)) * (r1 - r0);
}
