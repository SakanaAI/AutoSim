// Line diff for the Code tab, computed in the browser from the code of two versions.
// Myers' O(ND) difference algorithm with the linear-space bisection of diff-match-patch
// (forward and reverse searches meet in the middle, then both halves are diffed again).
// Lines are compared exactly, after mapping each distinct line to an integer.

/** Diff two texts by lines. ops: {op: "=", a, b} | {op: "-", a} | {op: "+", b}, 0-based. */
export function diffLines(oldText, newText) {
  const a = (oldText || "").split("\n"), b = (newText || "").split("\n");
  const ids = new Map();
  const id = (s) => { let k = ids.get(s); if (k === undefined) { k = ids.size; ids.set(s, k); } return k; };
  const A = Int32Array.from(a, id), B = Int32Array.from(b, id);
  const ops = [];
  diffRange(A, 0, A.length, B, 0, B.length, ops);
  return { a, b, ops };
}

function diffRange(A, a0, a1, B, b0, b1, ops) {
  let pre = 0;
  while (a0 + pre < a1 && b0 + pre < b1 && A[a0 + pre] === B[b0 + pre]) pre++;
  for (let k = 0; k < pre; k++) ops.push({ op: "=", a: a0 + k, b: b0 + k });
  a0 += pre; b0 += pre;
  let suf = 0;
  while (a1 - suf > a0 && b1 - suf > b0 && A[a1 - 1 - suf] === B[b1 - 1 - suf]) suf++;
  const ea = a1 - suf, eb = b1 - suf;
  if (a0 === ea) for (let j = b0; j < eb; j++) ops.push({ op: "+", b: j });
  else if (b0 === eb) for (let i = a0; i < ea; i++) ops.push({ op: "-", a: i });
  else {
    const split = bisect(A, a0, ea, B, b0, eb);
    if (split) {
      diffRange(A, a0, split[0], B, b0, split[1], ops);
      diffRange(A, split[0], ea, B, split[1], eb, ops);
    } else {
      for (let i = a0; i < ea; i++) ops.push({ op: "-", a: i });
      for (let j = b0; j < eb; j++) ops.push({ op: "+", b: j });
    }
  }
  for (let k = suf; k > 0; k--) ops.push({ op: "=", a: a1 - k, b: b1 - k });
}

// Point (absolute indices) where the forward and reverse D-paths overlap.
function bisect(A, a0, a1, B, b0, b1) {
  const n = a1 - a0, m = b1 - b0;
  const maxD = Math.ceil((n + m) / 2);
  const off = maxD + 1, len = 2 * maxD + 3;
  const v1 = new Int32Array(len).fill(-1), v2 = new Int32Array(len).fill(-1);
  v1[off + 1] = 0; v2[off + 1] = 0;
  const delta = n - m, front = (delta & 1) !== 0;
  let k1s = 0, k1e = 0, k2s = 0, k2e = 0;
  for (let d = 0; d < maxD; d++) {
    for (let k1 = -d + k1s; k1 <= d - k1e; k1 += 2) {
      const i1 = off + k1;
      let x1 = k1 === -d || (k1 !== d && v1[i1 - 1] < v1[i1 + 1]) ? v1[i1 + 1] : v1[i1 - 1] + 1;
      let y1 = x1 - k1;
      while (x1 < n && y1 < m && A[a0 + x1] === B[b0 + y1]) { x1++; y1++; }
      v1[i1] = x1;
      if (x1 > n) k1e += 2;
      else if (y1 > m) k1s += 2;
      else if (front) {
        const i2 = off + delta - k1;
        if (i2 >= 0 && i2 < len && v2[i2] !== -1 && x1 >= n - v2[i2]) return [a0 + x1, b0 + y1];
      }
    }
    for (let k2 = -d + k2s; k2 <= d - k2e; k2 += 2) {
      const i2 = off + k2;
      let x2 = k2 === -d || (k2 !== d && v2[i2 - 1] < v2[i2 + 1]) ? v2[i2 + 1] : v2[i2 - 1] + 1;
      let y2 = x2 - k2;
      while (x2 < n && y2 < m && A[a1 - 1 - x2] === B[b1 - 1 - y2]) { x2++; y2++; }
      v2[i2] = x2;
      if (x2 > n) k2e += 2;
      else if (y2 > m) k2s += 2;
      else if (!front) {
        const i1 = off + delta - k2;
        if (i1 >= 0 && i1 < len && v1[i1] !== -1) {
          const x1 = v1[i1], y1 = x1 - (delta - k2);
          if (x1 >= n - x2) return [a0 + x1, b0 + y1];
        }
      }
    }
  }
  return null;
}

/**
 * Rows of a side-by-side view. Inside each changed block, removed and added lines are paired in
 * order ("chg"); the rest stay one-sided ("del": left only, "add": right only). a, b: line
 * indices, -1 for an empty side.
 */
export function sideBySide(ops) {
  const rows = [];
  let dels = [], adds = [];
  const flush = () => {
    for (let k = 0; k < Math.max(dels.length, adds.length); k++) {
      const a = k < dels.length ? dels[k] : -1, b = k < adds.length ? adds[k] : -1;
      rows.push({ kind: a >= 0 && b >= 0 ? "chg" : a >= 0 ? "del" : "add", a, b });
    }
    dels = []; adds = [];
  };
  for (const o of ops) {
    if (o.op === "=") { flush(); rows.push({ kind: "eq", a: o.a, b: o.b }); }
    else if (o.op === "-") dels.push(o.a);
    else adds.push(o.b);
  }
  flush();
  return rows;
}

/**
 * Split rows into shown runs and collapsed runs of unchanged lines: `context` unchanged lines stay
 * visible on each side of a change; a collapsed run holds at least `minGap` lines.
 */
export function collapse(rows, context = 3, minGap = 4) {
  const keep = new Uint8Array(rows.length);
  rows.forEach((r, i) => {
    if (r.kind === "eq") return;
    for (let k = Math.max(0, i - context); k <= Math.min(rows.length - 1, i + context); k++) keep[k] = 1;
  });
  const parts = [];
  let i = 0;
  while (i < rows.length) {
    let j = i;
    while (j < rows.length && keep[j] === keep[i]) j++;
    const run = rows.slice(i, j);
    if (keep[i] || run.length < minGap) {
      const last = parts[parts.length - 1];
      if (last && last.type === "rows") last.rows.push(...run); else parts.push({ type: "rows", rows: run });
    } else parts.push({ type: "gap", rows: run });
    i = j;
  }
  return parts;
}

/** Character range that differs between two paired lines (common prefix and suffix removed). */
export function changedSpan(x, y) {
  let p = 0;
  while (p < x.length && p < y.length && x[p] === y[p]) p++;
  let s = 0;
  while (s < x.length - p && s < y.length - p && x[x.length - 1 - s] === y[y.length - 1 - s]) s++;
  return { a: [p, x.length - s], b: [p, y.length - s] };
}

/** Wrap characters [start, end) of the text in highlighted HTML in <mark>, around its tags. */
export function markRange(html, start, end) {
  if (!(start < end)) return html;
  let out = "", pos = 0, open = false, i = 0;
  while (i < html.length) {
    if (open && pos >= end) { out += "</mark>"; open = false; }
    if (html[i] === "<") {
      const j = html.indexOf(">", i) + 1 || html.length;
      out += open ? `</mark>${html.slice(i, j)}<mark>` : html.slice(i, j);
      i = j;
      continue;
    }
    if (!open && pos >= start && pos < end) { out += "<mark>"; open = true; }
    let j = i + 1;
    if (html[i] === "&") { const e = html.indexOf(";", i); if (e > i && e - i < 10) j = e + 1; }
    out += html.slice(i, j);
    i = j;
    pos++;
  }
  if (open) out += "</mark>";
  return out;
}
