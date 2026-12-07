// Viewer state: the open run, the primary version, compared versions, the active metric.
// Components subscribe with on(event, fn); emit() notifies them.

import { COMPARE_COLORS, improvement } from "./util.js";

export const state = {
  run: null,          // the bundle (data/<key>/run.json)
  runKey: "",
  status: undefined,  // the latest status.json read by the live refresh (undefined until the first read)
  dataPending: false, // the server is writing the run data again; the versions shown are the previous ones
  primary: null,      // version id: Explanation, Code and the first row of Results
  compare: [],        // version ids added with shift+click, in order of addition
  colorOf: new Map(), // version id -> comparison colour, stable while the version stays selected
  activeMetric: "",   // metric shown in the metric-over-time plot and on the Graph Y axis
  hover: null,        // version id under the pointer
  leftTab: "tree",
  rightTab: "results",
  annotating: false,
};

const listeners = new Map();
export function on(event, fn) {
  if (!listeners.has(event)) listeners.set(event, []);
  listeners.get(event).push(fn);
}
export function emit(event, detail) {
  for (const fn of listeners.get(event) || []) fn(detail);
}

/** The versions of the open run, in the order of the bundle (creation order). */
export function versions() {
  return state.run?.versions || [];
}
export function version(id) {
  return state.run?.versions.find((v) => v.id === id) || null;
}
export function metricMeta(key) {
  return state.run?.metrics.find((m) => m.key === key) || { key, label: key, direction: "lower", group: "validation", description: "", unit: "" };
}
export function selected() {
  return [state.primary, ...state.compare].filter(Boolean);
}
export function colorFor(id) {
  return state.colorOf.get(id) || "#7a7a7a";
}

function assignColors() {
  const keep = new Map();
  if (state.primary) keep.set(state.primary, COMPARE_COLORS[0]);
  const used = new Set([COMPARE_COLORS[0]]);
  for (const id of state.compare) {
    const prev = state.colorOf.get(id);
    if (prev && !used.has(prev)) { keep.set(id, prev); used.add(prev); }
  }
  for (const id of state.compare) {
    if (keep.has(id)) continue;
    const c = COMPARE_COLORS.slice(1).find((x) => !used.has(x)) || COMPARE_COLORS[COMPARE_COLORS.length - 1];
    keep.set(id, c); used.add(c);
  }
  state.colorOf = keep;
}

/** Plain click: make `id` the primary version and keep the compared versions. */
export function setPrimary(id) {
  if (!id || id === state.primary) return;
  state.compare = state.compare.filter((x) => x !== id);
  state.primary = id;
  assignColors();
  emit("selection");
}

/** Shift+click: add `id` to the comparison, or remove it if it is already selected. */
export function toggleCompare(id) {
  if (!id) return;
  if (id === state.primary) {
    if (!state.compare.length) return;
    state.primary = state.compare.shift();
  } else if (state.compare.includes(id)) {
    state.compare = state.compare.filter((x) => x !== id);
  } else {
    state.compare.push(id);
  }
  assignColors();
  emit("selection");
}

export function resetSelection(primary, compare = []) {
  state.primary = primary;
  state.compare = compare.filter((x) => x && x !== primary);
  state.colorOf = new Map();
  assignColors();
}

export function setActiveMetric(key) {
  if (!key || key === state.activeMetric) return;
  state.activeMetric = key;
  emit("metric");
}

export function bestId() {
  const vs = versions();
  if (vs.some((v) => v.id === state.run?.bestId)) return state.run.bestId;
  const key = state.run?.defaultMetric, lower = metricMeta(key).direction !== "higher";
  const scored = vs.filter((v) => Number.isFinite(v.metrics[key]));
  if (!scored.length) return vs[vs.length - 1]?.id || null;
  return scored.reduce((a, b) => ((lower ? b.metrics[key] < a.metrics[key] : b.metrics[key] > a.metrics[key]) ? b : a)).id;
}

/** Parent of a version (first entry of its parents list). */
export function parentOf(id) {
  return version(id)?.parents?.[0] || null;
}

/** Normalised quality in [0, 1] (1 = best) of every version on the default metric, for the tree fill. */
export function qualityScale() {
  const run = state.run;
  const key = run.defaultMetric;
  const meta = metricMeta(key);
  const vals = versions().map((v) => v.metrics[key]).filter((x) => Number.isFinite(x));
  if (!vals.length) return { t: () => null, lo: NaN, hi: NaN, log: false, meta };
  const lo = Math.min(...vals), hi = Math.max(...vals);
  const log = lo > 0 && hi / lo > 20;
  const f = (x) => (log ? Math.log10(x) : x);
  const span = f(hi) - f(lo) || 1;
  const t = (x) => {
    if (!Number.isFinite(x)) return null;
    const u = (f(x) - f(lo)) / span;
    return meta.direction === "higher" ? u : 1 - u;
  };
  return { t, lo, hi, log, meta };
}

export function deltaVs(id, refId, key) {
  const v = version(id), r = version(refId);
  if (!v || !r) return NaN;
  return improvement(v.metrics[key], r.metrics[key], metricMeta(key).direction);
}
