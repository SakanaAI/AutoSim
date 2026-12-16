// What the agent's injected `autosim` shim is allowed to run.
//
// THE GUARD IS AN ALLOWLIST. A denylist admits by silence: every command added to the CLI afterwards
// would be exposed to the agent, and nothing would tell the agent the verb exists. An allowlist fails
// the other way: a new command is unreachable until it is added here, which is the direction this
// seam should fail in.
//
// THE PERMITTED WRITE SURFACE under `read_write` is the three-call design: the dataset description
// and its development log are written by the framework from the SELECTION call's parsed output, the
// per-candidate markdown by the framework from the EVALUATION call's, and lineage by the
// `# PARENT:` source header. None of those needs a shim verb. What is left for the
// agent itself is `simulation note` (annotation, additive) and nothing else. Every other command
// (`kb seed`, `kb journal`, `run`, `init`, `iter`, `evaluate`, `viz ...`) is refused.
//
// ONE GUARD FOR EVERY CALL. The modification call (`agent.ts`) and every auxiliary call given a KB
// (`auxCall.ts`; in `autosim run` the selection and write-up calls) build their shim
// with `shimScript`, so each gets this allowlist and writes the same audit line to the bundle's
// `tool_calls.log`, with its call kind. The auxiliary calls always get `read_only`.
//
// The guard narrows what the agent is offered; it is not what protects the KB. The real CLI stays
// reachable by its path (the shim is a readable script), so a process that calls it directly
// passes no guard. The KB is protected by what `AUTOSIM_INTERNAL_KB` names: every shimmed call reads a per-call
// copy (`agentKbView.ts`), and the agent sandbox hides the run's `kb.sqlite`, `-wal` and `-shm`
// (`agentSandbox.ts`). A write into the copy is discarded, except the notes that the framework
// copies back under `read_write` (`mergeAgentKbNotes`).

/** KB access mode of a shimmed call. An auxiliary call always gets `read_only`; the modification
 *  call gets `read_write`. */
type KbShimMode = "read_only" | "read_write";

/** Subcommands any shimmed run may call. All of them are reads; none can change stored state.
 *  `kb capability ls` is a three-word verb and is matched separately. */
const READ_VERBS = [
  "kb status",
  "kb query",
  "dataset ls",
  "simulation ls",
  "simulation show",
  "simulation best",
  "analysis ls",
  "calibration ls",
  "calibration show",
  "observation ls",
  "observation show",
  "observe profile",
  "observe operator",
  // `predict` problems (`py/autosim_eval/predict_observe.py`): train-only, bounded, as `observe profile`.
  "observe binned",
  "observe residual",
] as const;

/** Additionally permitted under `read_write`. Annotation only — additive, and it destroys nothing. */
const WRITE_VERBS = ["simulation note"] as const;

/** The exact refusal text. Asserted by tests, so it is defined once rather than typed twice. */
export const SHIM_REFUSAL = "not available to the agent in this run";

/** Options of the guard beyond the mode. */
interface ShimGuardOptions {
  /** False: the `observe` and `observation` verbs are left out of the allowlist and the help text
   *  (the modification call of a run with `--observe off`). Default true. */
  observationTools?: boolean;
}

/** Every subcommand the guard admits for this mode, in a fixed order (`kb capability ls` included).
 *  The help text the shim prints is this list. */
export function permittedVerbs(mode: KbShimMode, opts: ShimGuardOptions = {}): string[] {
  const observation = opts.observationTools !== false;
  return [...READ_VERBS, "kb capability ls", ...(mode === "read_write" ? WRITE_VERBS : [])]
    .filter((verb) => observation || !/^(observe|observation) /.test(verb));
}

/** The `sh` snippet the shim runs before exec'ing the real CLI.
 *
 *  Written as a `case` over `"$1 $2"` so a two-word subcommand is matched whole — matching `$1`
 *  alone would admit `simulation note` under `read_only` on the strength of `simulation show` being
 *  permitted.
 *
 *  `autosim`, `autosim --help` (`-h`, `help`) and `autosim <group> --help` print the permitted
 *  subcommands and exit 0. The CLI's own help would print the whole command inventory, write verbs
 *  included, and the inventory is what this seam exists to narrow. `autosim <permitted verb>
 *  --help` reaches the CLI, which prints that verb's options. */
export function shimGuard(mode: KbShimMode, opts: ShimGuardOptions = {}): string {
  const verbs = permittedVerbs(mode, opts);
  const allowed = verbs.filter((verb) => verb !== "kb capability ls")
    .map((verb) => `"${verb}"`)
    .join("|");
  const refuse = (what: string) =>
    `echo "${what}: ${SHIM_REFUSAL} (KB access ${mode})" >&2; exit 1`;
  const help = (filter: string) =>
    `printf '%s\\n' "autosim commands available to the agent in this call (KB access ${mode}):" ` +
    `${verbs.map((verb) => `"  autosim ${verb}"`).join(" ")}${filter}; exit 0`;
  const observation = opts.observationTools !== false;
  return [
    'case "$1" in ""|--help|-h|help)',
    `  ${help("")} ;;`,
    "esac",
    'case "$2" in --help|-h|help)',
    // `grep` keeps the lines of the named group; a group with no permitted verb prints the header only.
    `  case "$1" in -*) ;; *) ${help(' | grep -e "available" -e " autosim $1 "')} ;; esac ;;`,
    "esac",
    ...(observation ? [] : [
      'case "$1" in "observe"|"observation")',
      `  ${refuse("autosim $1 $2")} ;;`,
      "esac",
    ]),
    // `kb capability ls` has three words: match its third word before the general two-word case.
    'case "$1 $2" in "kb capability")',
    `  case "$3" in ls) ;; *) ${refuse("autosim kb capability $3")} ;; esac ;;`,
    `  ${allowed}) ;;`,
    `  *) ${refuse("autosim $1 $2")} ;;`,
    "esac",
    "",
  ].join("\n");
}

/** Quote a string for `sh` (single quotes; an embedded quote is closed, escaped and reopened). */
export function shQuote(text: string): string {
  return `'${text.replace(/'/g, "'\\''")}'`;
}

/** The bundle file the shim appends its audit lines to. */
export const TOOL_CALLS_LOG = "tool_calls.log";

/** The shim's audit line: one TSV line per call, `<epoch>\t<agent>\t<iteration>\t<argv>\t<call kind>`,
 *  appended to `toolLog` before any guard, so a refused call is recorded too. The columns are epoch,
 *  agent, iteration, argv and call kind (`src/loop/toolUsage.ts` parses them). A failed append (no
 *  bundle directory) is ignored. */
export function shimAuditLine(toolLog: string, callKind: string): string {
  if (!/^[a-z][a-z_]*$/.test(callKind)) throw new Error(`invalid call kind for the shim audit line: ${callKind}`);
  return "printf '%s\\t%s\\t%s\\t%s\\t%s\\n' \"$(date +%s)\" \"${AUTOSIM_INTERNAL_AGENT_NAME:-?}\" \"${AUTOSIM_INTERNAL_ITER:-}\" \"$*\" " +
    `${shQuote(callKind)} >> ${shQuote(toolLog)} 2>/dev/null\n`;
}

/** The whole shim: audit line, guard, then `exec` of the real CLI with the same arguments. */
export function shimScript(o: {
  mode: KbShimMode; callKind: string; toolLog: string; cliEntry: string; node?: string;
} & ShimGuardOptions): string {
  // The shim marks agent context itself (train and validation records only, JSON output), so what
  // the agent's tools print never depends on which variables reach the shim.
  return `#!/bin/sh\n${shimAuditLine(o.toolLog, o.callKind)}${shimGuard(o.mode, o)}` +
    "AUTOSIM_INTERNAL_AGENT_SHIM=1\nexport AUTOSIM_INTERNAL_AGENT_SHIM\n" +
    `exec ${shQuote(o.node ?? process.execPath)} ${shQuote(o.cliEntry)} "$@"\n`;
}
