// Which versions the selection prompt shows with their full refit tables (`predict` problems with
// declared training subsets). One table is about 5.7 kB, so the section shows at most
// `REFIT_FULL_MAX` tables: the parent of the newest version, the best versions by the selection
// objective, then the most recent; every other active version gets one line naming where its table
// is. The tables stay in each version's stored metrics (`autosim simulation show <id>`).

export const REFIT_FULL_MAX = 4;
export const REFIT_FULL_BEST = 2;

interface RefitCandidate {
  id: string;
  parents?: readonly string[];
  metrics?: Record<string, number> | null;
}

const objectiveOf = (s: RefitCandidate): number => {
  const m = s.metrics ?? {};
  const v = typeof m.objectiveScore === "number" ? m.objectiveScore : m.valRmse;
  return typeof v === "number" && Number.isFinite(v) ? v : Number.POSITIVE_INFINITY;
};

/** Split the active versions (oldest first) into those shown with full tables and the others. */
export function refitVersions<T extends RefitCandidate>(
  active: readonly T[], parentOfNewest?: string | null,
): { full: T[]; others: T[] } {
  const order: string[] = [];
  const add = (id: string | null | undefined): void => {
    if (id && !order.includes(id) && active.some((s) => s.id === id) && order.length < REFIT_FULL_MAX) order.push(id);
  };
  add(parentOfNewest ?? active.at(-1)?.parents?.[0]);
  [...active].sort((a, b) => objectiveOf(a) - objectiveOf(b)).slice(0, REFIT_FULL_BEST).forEach((s) => add(s.id));
  for (const s of [...active].reverse()) add(s.id);
  return {
    full: active.filter((s) => order.includes(s.id)),
    others: active.filter((s) => !order.includes(s.id)),
  };
}
