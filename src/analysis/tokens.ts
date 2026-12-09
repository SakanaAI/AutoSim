// Best-effort token-usage parsing from an agent's transcript (its raw stdout).
// Agent CLIs report usage in varied formats, so this tries a few shapes and is
// meant to be tuned as we see real transcripts; the raw transcript is always saved
// to the run bundle regardless, so nothing is lost when parsing misses.

export interface TokenUsage {
  inputTokens: number | null;
  outputTokens: number | null;
  totalTokens: number | null;
  /** Present when the usage came from provider session rollouts (`token_count` events): the part of
   *  `inputTokens` served from the provider's cache, and the reasoning part of `outputTokens`. */
  cachedInputTokens?: number;
  reasoningOutputTokens?: number;
}

const num = (s: string | undefined): number | null => {
  if (!s) return null;
  const n = parseInt(s.replace(/[,_]/g, ""), 10);
  return Number.isFinite(n) ? n : null;
};

/** Last match of a global regex (agents print a final usage summary). */
function last(re: RegExp, text: string): number | null {
  const g = new RegExp(re, "gi");
  let m: RegExpExecArray | null;
  let v: number | null = null;
  while ((m = g.exec(text)) !== null) v = num(m[1]);
  return v;
}

export function parseAgentUsage(transcript: string): TokenUsage | null {
  if (!transcript) return null;

  // 1) Anthropic-style JSON usage (e.g. claude --output-format json).
  const j = transcript.match(/"input_tokens"\s*:\s*(\d+)[^}]*?"output_tokens"\s*:\s*(\d+)/);
  if (j) {
    const i = num(j[1]);
    const o = num(j[2]);
    return { inputTokens: i, outputTokens: o, totalTokens: (i ?? 0) + (o ?? 0) };
  }

  // 2) Labeled counts anywhere ("input tokens: N", "output_tokens=M", "total tokens 1,234").
  const i = last(/input[ _-]?tokens?["'\s:=]+([\d,_]+)/, transcript);
  const o = last(/output[ _-]?tokens?["'\s:=]+([\d,_]+)/, transcript);
  let t = last(/total[ _-]?tokens?["'\s:=]+([\d,_]+)/, transcript);
  if (i !== null || o !== null || t !== null) {
    if (t === null) t = (i ?? 0) + (o ?? 0);
    return { inputTokens: i, outputTokens: o, totalTokens: t };
  }

  // 3) A bare "<n> tokens" total.
  const bare = last(/([\d,_]+)\s+tokens\b/, transcript);
  if (bare !== null) return { inputTokens: null, outputTokens: null, totalTokens: bare };

  return null;
}
