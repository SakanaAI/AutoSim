// Version ids of admitted simulations. The knowledge base stores `<dataset>-v<n>`, with `n`
// counted from 1 per dataset and written without zero padding (`plankton_patches-v3`,
// `plankton_patches-v12`). Text for people names a version `V<n>` (`V3`).
//
// Runs made before this format stored `<dataset>-s<nnn>` (`plankton_patches-s003`). Those ids
// stay valid: they parse, sort and display the same way (`V3`), and a run continued from such a
// knowledge base numbers its new versions after the highest existing number, so `s001` to `s005`
// are followed by `v6`.
//
// Analysis ids (`-a001`), calibration ids (`-c001`) and observation ids (`-o-<hash>`) keep their
// own formats and are not version ids.

/** One parsed version id. `legacy`: the id has the earlier `-s<nnn>` form. */
export interface ParsedVersionId {
  datasetId: string;
  number: number;
  legacy: boolean;
}

const VERSION_ID = /^(.+)-([vs])(\d+)$/;

/** A regular expression source that matches one version id inside a longer text, both forms.
 *  Callers add their own boundaries. */
export const VERSION_ID_PATTERN = "[A-Za-z0-9_][A-Za-z0-9_-]*-[vs]\\d+";

/** The stored id of version `n` of a dataset: `<dataset>-v<n>`. */
export function versionId(datasetId: string, n: number): string {
  if (!Number.isInteger(n) || n < 1) throw new Error(`version number must be a positive integer, got ${n}`);
  return `${datasetId}-v${n}`;
}

/** The dataset and number of a version id, either form; null for any other id. */
export function parseVersionId(id: string): ParsedVersionId | null {
  const m = VERSION_ID.exec(id);
  if (!m) return null;
  const number = Number(m[3]);
  if (!Number.isSafeInteger(number) || number < 1) return null;
  return { datasetId: m[1]!, number, legacy: m[2] === "s" };
}

/** The number of a version id, null for any other id. */
export function versionNumber(id: string): number | null {
  return parseVersionId(id)?.number ?? null;
}

/** The name of a version in text for people: `V<n>`. With `datasetPrefix` (a run that searched
 *  several datasets): `<dataset> V<n>`. An id that is not a version id is returned unchanged. */
export function versionLabel(id: string, opts: { datasetPrefix?: boolean } = {}): string {
  const p = parseVersionId(id);
  if (!p) return id;
  return opts.datasetPrefix ? `${p.datasetId} V${p.number}` : `V${p.number}`;
}

/** The number of the next version of a dataset, given the ids it already has: one more than the
 *  highest number among them, and never lower than one more than their count (ids in another
 *  format still take a place). */
export function nextVersionNumber(existingIds: readonly string[]): number {
  let highest = 0;
  for (const id of existingIds) highest = Math.max(highest, versionNumber(id) ?? 0);
  return Math.max(highest, existingIds.length) + 1;
}

const codeUnitOrder = (a: string, b: string): number => (a < b ? -1 : a > b ? 1 : 0);

/** Order of two ids: versions of the same dataset by number (`v9` before `v10`, `s005` before
 *  `v6`); every other pair by `otherwise`, by default code-unit order (the order of a plain
 *  `sort()`). */
export function compareVersionIds(a: string, b: string, otherwise: (a: string, b: string) => number = codeUnitOrder): number {
  const pa = parseVersionId(a);
  const pb = parseVersionId(b);
  if (pa && pb && pa.datasetId === pb.datasetId && pa.number !== pb.number) return pa.number - pb.number;
  return otherwise(a, b);
}

/** `V<n>` tokens of a text for people, as numbers (`V3` gives 3). */
export function versionLabelNumbers(text: string): number[] {
  return [...text.matchAll(/\bV(\d+)\b/g)].map((m) => Number(m[1]));
}
