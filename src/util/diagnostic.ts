// Clipping for captured subprocess diagnostics (stderr, or a stdout that failed to parse).
//
// THE DEFECT THIS EXISTS TO PREVENT. A fixed-length HEAD of the child's stderr
// (`stderr.slice(0, 500)`) loses the exception: a Python traceback names its exception on the LAST
// line, so a head clip discards precisely the identifying part and keeps the part a reader already
// knows. The bundle's dead-end notes and `trace.jsonl` read the same captured string, so the
// exception class would be unrecoverable from any stored artifact.
//
// The clip keeps BOTH ends. The head is what the message opens with (a cache note, a warning,
// the first frames); the tail is where the exception lives. Anything in between is elided, and the
// marker says how much — so a clipped record is self-describing rather than silently short.

/** Chars kept from the START. 500 matches a head-only clip of 500 chars, so a clipped record opens
 *  identically to such a clip. */
export const DIAGNOSTIC_HEAD_CHARS = 500;

/** Chars kept from the END. Sized to hold a traceback's
 *  innermost frames plus its `SomeError: message` line with room for a long message. Kept modest
 *  on purpose: these strings reach `datasets.deadEnds`, which is rendered into later prompts, so
 *  every char here is a char of every subsequent prompt for that dataset. */
export const DIAGNOSTIC_TAIL_CHARS = 1_000;

interface ClipDiagnosticOptions {
  /** Chars to keep from the start (default `DIAGNOSTIC_HEAD_CHARS`). */
  head?: number;
  /** Chars to keep from the end (default `DIAGNOSTIC_TAIL_CHARS`). */
  tail?: number;
}

/**
 * Clip a captured diagnostic to head + tail with an elision marker between them.
 *
 * Shorter than the budget ⇒ returned unchanged. Otherwise the result is
 * `<head>\n… [N characters elided] …\n<tail>`, where N is exact, so the record states its own
 * incompleteness and a reader can tell a clipped capture from a short one.
 */
export function clipDiagnostic(text: string, opts: ClipDiagnosticOptions = {}): string {
  const head = Math.max(0, opts.head ?? DIAGNOSTIC_HEAD_CHARS);
  const tail = Math.max(0, opts.tail ?? DIAGNOSTIC_TAIL_CHARS);
  // Trailing whitespace would otherwise spend the tail budget on newlines and push the exception
  // line out of the kept window — the exact failure this function exists to prevent.
  const body = text.trimEnd();
  if (body.length <= head + tail) return body;
  const elided = body.length - head - tail;
  return `${body.slice(0, head)}\n… [${elided} characters elided] …\n${body.slice(body.length - tail)}`;
}
