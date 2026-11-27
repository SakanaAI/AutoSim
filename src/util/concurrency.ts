/**
 * Bounded-concurrency map — the loop's parallelism primitive.
 *
 * Besides agent generation and selection evals, a run spends wall-clock on EXTRA eval passes:
 * confirm-seeds (N independent val-evals per admission), incumbent re-scoring on window-advance,
 * the terminal test pass. Those evals are independent and isolated (each
 * `evalClient.evaluate` spawns a fresh subprocess with its own `mkdtemp` scratch + env), so running
 * them concurrently is boundary-free — no numerics change, identical results.
 *
 * This is also the concurrency contract that staging admitted rollouts builds on: when N evals
 * finish at once, the artifact staging must be race-free, so a single bounded primitive owns
 * the fan-out.
 */

/** Largest number of eval subprocesses to run at once. Env-overridable (`AUTOSIM_EVAL_CONCURRENCY`);
 *  defaults to 4 — enough to hide the per-eval spawn+decode latency without oversubscribing a
 *  CPU-only node (the eval child is itself compute-heavy). `1` restores fully-serial behaviour. */
export function evalConcurrency(): number {
  const n = Number(process.env.AUTOSIM_EVAL_CONCURRENCY);
  return Number.isFinite(n) && n >= 1 ? Math.floor(n) : 4;
}

/**
 * Run `fn` over `items` with at most `limit` in flight, preserving RESULT ORDER
 * (`results[i]` corresponds to `items[i]`, regardless of completion order). A rejection from `fn`
 * propagates (the caller decides how to handle failure — the eval passes wrap each call in a
 * try/catch so `fn` never rejects and a failed eval simply doesn't count).
 */
export async function mapLimit<T, R>(
  items: readonly T[],
  limit: number,
  fn: (item: T, index: number) => Promise<R>,
): Promise<R[]> {
  const n = items.length;
  const results = new Array<R>(n);
  if (n === 0) return results;
  const cap = Math.max(1, Math.min(Math.floor(limit) || 1, n));
  let next = 0;
  const worker = async (): Promise<void> => {
    for (;;) {
      const i = next++;
      if (i >= n) return;
      results[i] = await fn(items[i]!, i);
    }
  };
  await Promise.all(Array.from({ length: cap }, () => worker()));
  return results;
}
