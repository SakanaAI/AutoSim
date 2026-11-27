// Library-adoption escape hatch.
//
// WHY THIS EXISTS. The workbench loop tells the agent to `Make ONE incremental change … do NOT
// rewrite the whole simulator each iteration`, and enforces it with a keep-all archive, a mandatory
// `# PARENT:` declaration and a byte cap on the candidate source. Replacing a hand-rolled
// discretisation with a solver library is not an increment on that parent — it discards it — so the
// rule that keeps lineages coherent also makes library adoption unreachable after iteration 0. The
// consequence is a monotone accretion: candidates grow by an order of magnitude over a run, and few
// attempts import any curated solver package even where all of them load.
//
// WHAT THE HATCH IS. One increment per lineage may be "swap the core for a library".
// The candidate declares it in the same header that carries `# PARENT:`:
//
//     # PARENT: wake_sim-s014
//     # ADOPT: WaterLily
//
// and that candidate — and only that candidate — is exempt from the workbench byte cap.
//
// WHAT THE HATCH IS NOT. It is deliberately NOT a general cap bypass:
//   1. the declared package must actually be loaded by the source (`using`/`import`), so the marker
//      cannot be pasted onto an oversized hand-rolled program to buy bytes;
//   2. the exemption is still bounded, by ADOPTION_SOURCE_BYTES — a ceiling, not "unlimited";
//   3. it is spent once per lineage: a candidate whose declared parent already has an adopting
//      ancestor gets no exemption, because that lineage already has its library;
//   4. it exempts the BYTE CAP only. Every other preflight verdict (missing source, the
//      `# PARENT:` count contract, every `proposal.json` verdict) is unchanged.
//
// LANGUAGE-AGNOSTIC BY CONSTRUCTION, and tested that way. `# ADOPT:` is a `#` comment in Julia and
// Python alike, it sits in the same leading-comment header as `# PARENT:`, and `loadsPackage` reads
// `import x` / `from x import y` as well as `using X` / `import X`. So a python candidate declaring
// `# ADOPT: scipy` over a `from scipy.integrate import solve_ivp` earns the exemption on exactly the
// terms a julia one does. "By construction" is a claim, so both languages have real fixtures through the
// real workbench rather than a shared unit test standing in for one of them.
//
// The declaration is written into the candidate source, so it is readable from `attempts/*/candidate.{jl,py}`
// in the run's own bundle.

/** Bounded ceiling for an adopting candidate. The ordinary cap is 128 KiB; a library wrap is
 *  normally SHORTER than what it replaces (tens of lines against well over a thousand in typical
 *  cases), so this is headroom for a transitional candidate that still carries the parent's
 *  calibration block — not an invitation to grow. Above it the ordinary rejection message applies. */
export const ADOPTION_SOURCE_BYTES = 256 * 1024;

/** The `# ADOPT: <Package>` declaration in the leading comment header, if present and well-formed.
 *  Read with the same header discipline as `# PARENT:` (leading comment/blank prefix only, so a
 *  declaration quoted inside an embedded parent program is not a fresh one). Returns the package
 *  name verbatim; null when absent. A declaration-shaped line that fails the contract is reported
 *  through `malformed` so a typo fails visibly instead of silently losing the exemption. */
export function parseAdoptDeclaration(code: string): { pkg: string | null; malformed: string[] } {
  const malformed: string[] = [];
  let pkg: string | null = null;
  for (const line of code.split(/\r\n?|\n/)) {
    const header = line.trimStart();
    if (header === "") continue;
    if (!header.startsWith("#")) break;
    const m = /^# ADOPT: ([A-Za-z_][A-Za-z0-9_.]*)$/.exec(header);
    if (m) {
      if (pkg === null) pkg = m[1]!;
    } else if (/^#\s*adopt\b/i.test(header)) {
      malformed.push(line);
    }
  }
  return { pkg, malformed };
}

/** True when `code` actually loads `pkg` at module scope. Julia `using X` / `import X` (including
 *  `using X: a, b` and comma lists), Python `import x` / `from x import y`. Comment lines are
 *  skipped, so the `# ADOPT:` header itself never satisfies its own claim. */
export function loadsPackage(code: string, pkg: string): boolean {
  const name = pkg.split(".")[0]!;
  const escaped = name.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const jl = new RegExp(`^\\s*(?:using|import)\\s+[^#\\n]*\\b${escaped}\\b`, "m");
  const py = new RegExp(`^\\s*(?:from\\s+${escaped}\\b|import\\s+[^#\\n]*\\b${escaped}\\b)`, "m");
  const withoutComments = code
    .split(/\r\n?|\n/)
    .filter((line) => !line.trimStart().startsWith("#"))
    .join("\n");
  return jl.test(withoutComments) || py.test(withoutComments);
}

export interface AdoptionHatch {
  /** Ids (in the SAME space the agent declares parents in) whose lineage
   *  has already spent the hatch. A candidate declaring one of these as its parent gets no
   *  exemption. */
  spentParents: ReadonlySet<string>;
}

type AdoptionVerdict =
  | { exempt: true; pkg: string }
  | { exempt: false; reason: null | "not_declared" | "not_loaded" | "spent" | "over_ceiling"; pkg: string | null };

/** Decide whether an over-cap candidate is an adopting increment entitled to the exemption. */
export function adoptionVerdict(
  source: string,
  declaredParents: readonly string[],
  hatch: AdoptionHatch,
): AdoptionVerdict {
  const { pkg } = parseAdoptDeclaration(source);
  if (!pkg) return { exempt: false, reason: "not_declared", pkg: null };
  if (!loadsPackage(source, pkg)) return { exempt: false, reason: "not_loaded", pkg };
  if (declaredParents.some((id) => hatch.spentParents.has(id))) {
    return { exempt: false, reason: "spent", pkg };
  }
  if (Buffer.byteLength(source) > ADOPTION_SOURCE_BYTES) {
    return { exempt: false, reason: "over_ceiling", pkg };
  }
  return { exempt: true, pkg };
}
