// Application metrics (a dataset's metric hook), as the search agent and the trace see them.
//
// A dataset that declares `metric_kind` (py/dataset_registry.py) has its domain metrics measured by
// its application's hook in the trusted eval parent, on the VALIDATION rollouts
// (py/autosim_eval/metric_hooks.py), and returned as `valForecastSkill`. The loop stores the values as
// flat `val*` metric keys on the simulation. This module renders them for the three agent calls (the
// parent block of the generation prompt, the tree rows of the selection and generation prompts, the
// summary call's measurement table) and labels them for the version records, from the application's display
// file (`<app dir>/metrics/<kind>.json`, see `src/config/application.ts`). The display file holds the
// text; this module holds no application text.
//
// The values are REPORTED: no gate or parent choice reads them. The hook's `objective`, when the
// dataset defines one, reaches selection only through objectiveScore, set parent-side. Every function returns nothing
// when no display matches the metrics, so the prompts of every other dataset, and of every run
// without an application, are unchanged.

import { applicationDisplays, type MetricDisplay } from "../config/application.js";

type Metrics = Record<string, unknown>;

const finite = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);

/** A metric value in a display format: `.Nf` decimals, `.Ng` significant digits (exponent form
 *  below 1e-3 or from 1e4), `d` integer; `n/a` when absent or not finite. */
export function formatMetricValue(v: unknown, spec = ".2f"): string {
  if (!finite(v)) return "n/a";
  if (spec === "d") return String(Math.round(v));
  const m = /^\.(\d+)([fg])$/.exec(spec);
  if (!m) return v.toFixed(2);
  const n = Number(m[1]);
  if (m[2] === "f") return v.toFixed(n);
  const a = Math.abs(v);
  if (a !== 0 && (a < 1e-3 || a >= 1e4)) return v.toExponential(Math.max(n - 1, 0));
  return String(Number(v.toPrecision(Math.max(n, 1))));
}

const PLACEHOLDER = /\{([A-Za-z0-9_]+)(?::(\.\d+[fg]|d))?\}/g;

/** Substitute `{key}` and `{key:spec}` placeholders with formatted metric values. */
export function renderMetricTemplate(template: string, m: Metrics, format = ".2f"): string {
  return template.replace(PLACEHOLDER, (_, key: string, spec?: string) => formatMetricValue(m[key], spec ?? format));
}

/** The metric names a template refers to. */
function templateKeys(template: string): string[] {
  return [...template.matchAll(PLACEHOLDER)].map((x) => x[1]!);
}

/** The display whose keys the metrics carry (first match in `AUTOSIM_APP_DIR` order), if any. */
export function forecastSkillDisplayFor(
  m: Metrics | undefined | null, displays: readonly MetricDisplay[] = applicationDisplays(),
): MetricDisplay | undefined {
  if (!m) return undefined;
  return displays.find((d) => d.keys.some((k) => finite(m[k])));
}

/** The display keys of a metrics map, finite values only (for a tree node). */
export function pickForecastSkill(
  m: Metrics, displays: readonly MetricDisplay[] = applicationDisplays(),
): Record<string, number> | undefined {
  const d = forecastSkillDisplayFor(m, displays);
  if (!d) return undefined;
  const out: Record<string, number> = {};
  for (const k of d.keys) {
    const v = m[k];
    if (finite(v)) out[k] = v;
  }
  return out;
}

/** Copy an eval response's metric map into flat KB metrics (finite `val*` values only). The data
 *  plane already restricts the map to its display's keys, so no display is needed here. */
export function forecastSkillMetrics(skill: Record<string, number | null> | null | undefined): Record<string, number> {
  const out: Record<string, number> = {};
  for (const [k, v] of Object.entries(skill ?? {})) if (/^val[A-Z_]/.test(k) && finite(v)) out[k] = v;
  return out;
}

/** The block under the parent's RMSE in the generation prompt. Zero lines without a display; an
 *  optional line whose metrics are all missing is left out. */
export function forecastSkillLines(
  m: Metrics, displays: readonly MetricDisplay[] = applicationDisplays(),
): string[] {
  const d = forecastSkillDisplayFor(m, displays);
  if (!d) return [];
  const out: string[] = [];
  for (const line of d.prompt.lines) {
    const text = typeof line === "string" ? line : line.text;
    const optional = typeof line !== "string" && line.optional;
    if (optional) {
      const keys = templateKeys(text);
      if (keys.length > 0 && keys.every((k) => !finite(m[k]))) continue;
    }
    out.push(renderMetricTemplate(text, m, d.format));
  }
  return out;
}

/** One compact facet for a tree row, or null without a display. */
export function forecastSkillFacet(
  m: Metrics | undefined | null, displays: readonly MetricDisplay[] = applicationDisplays(),
): string | null {
  const d = forecastSkillDisplayFor(m, displays);
  return d && d.prompt.facet && m ? renderMetricTemplate(d.prompt.facet, m, d.format) : null;
}

/** The legend printed once above a tree whose rows carry the facet, or null when no row does. */
export function forecastSkillLegend(
  nodes: readonly (Metrics | undefined | null)[],
  displays: readonly MetricDisplay[] = applicationDisplays(),
): string | null {
  for (const n of nodes) {
    const d = forecastSkillDisplayFor(n, displays);
    if (d && d.prompt.facet && d.prompt.legend) return d.prompt.legend;
  }
  return null;
}

/** Label/value rows for the summary call's measurement table. Empty without a display. */
export function forecastSkillRows(
  m: Metrics | undefined | null, displays: readonly MetricDisplay[] = applicationDisplays(),
): { label: string; value: number | null }[] {
  const d = forecastSkillDisplayFor(m, displays);
  if (!d || !m) return [];
  const rows = d.prompt.rows ?? d.keys.map((k) => [d.labels[k] ?? k, k] as [string, string]);
  return rows.map(([label, key]) => ({ label, value: finite(m[key]) ? m[key] : null }));
}

/** Best-so-far entries of every display, in the shape of the loop's metric-best table. A key no
 *  simulation carries adds no line there. */
export function forecastSkillBests(
  displays: readonly MetricDisplay[] = applicationDisplays(),
): { metric: string; label: string; kind: "min" | "max" | "toward1" }[] {
  return displays.flatMap((d) => d.prompt.bests.map((b) => ({ metric: b.key, label: b.label, kind: b.direction })));
}
