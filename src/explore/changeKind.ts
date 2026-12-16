// Change kind of a child program against its parent: identical, parameter-only, or structural.
//
// A candidate that differs from its parent only in numeric constants is parameter tuning, which is
// the job of the program's own `fit()`. This module decides that question from the two sources
// alone, deterministically and without running either program, for Python and Julia.
//
// Method. Both sources are lexed into tokens (identifiers, numeric literals, string literals,
// single punctuation characters, statement breaks, and for Python the indentation depth of each
// statement). Comments and docstrings are removed (a statement that consists only of string
// literals is a docstring or has no effect). Whitespace inside a statement is ignored. Each numeric
// literal is then replaced by a placeholder. Two sources that are equal after this masking are
// `identical` when every literal has the same value on both sides, and `parameter_only` otherwise.
// String literals are masked the same way by default (see the rules below).
// Any other difference is `structural`.
//
// Rules for the cases that need a choice:
// - Literals are compared by value: `1.0`, `1e0`, `1.` and `1` are the same parameter value, and
//   `1_000` equals `1000`. Julia `1f-3` (Float32), `0x1p-3` (hex float), `0xff`, `0b101`, `0o17`
//   are literals; `2im` is the literal `2` followed by the identifier `im`; `1//3` is two literals
//   and the operator `//`; Python `2j` is an imaginary literal (never equal to the real `2`).
// - A minus sign directly before a literal in operand position (after an operator, an opening
//   bracket, a comma, a statement start, or a keyword such as `return`) is part of the literal, so
//   a sign change is a parameter change. `x - 1` and Julia `x .- 1` keep their binary minus.
// - Digits inside identifiers (`x1`, `k_2`, `Float64`) are identifier characters, never literals.
// - String literals are masked like numeric literals (option `strings: "mask"`, the default):
//   programs rewrite their report and description strings at nearly every version (often with the
//   version name in them), and such a rewrite does not change the program. A change of string
//   values alone is therefore `parameter_only`, counted in `changedStringCount`. With
//   `strings: "exact"` a changed string is structural (strings can select methods and fields).
// - Arithmetic over literals is folded into one literal before the comparison (`0.3 * 1.1`,
//   `3/10`, `2^-3`, `-(0.5)`), following operator precedence: writing a constant as a product is a
//   parameter change, and `x * 0.3 + 0.1` keeps its offset term.
// - Arrays of constants with the same length differ only in parameters; a change of length adds
//   or removes tokens and is structural.
// - A top-level name bound once to one numeric literal (Python `K = 0.3`, `K: float = 0.3`; Julia
//   `const K = 0.3`, `K = 0.3`), never assigned again and used at least once is inlined before the
//   comparison (an unused constant stays a statement of its own). Moving a
//   literal into such a named constant is therefore not structural, and changing the constant's
//   value is parameter-only. A name assigned more than once, used as a keyword argument, or bound
//   inside a container (dict, tuple, NamedTuple, struct, vector of parameters) is not inlined:
//   moving constants into a parameter container is structural.
// - A Julia statement continued on the next line after a trailing binary operator or `=` is one
//   statement, so reflowing a long expression is not a change.
// - Reordering top-level definitions (functions, classes, structs, constants, imports) without
//   other changes is not structural: when the source-order comparison fails, the top-level blocks
//   are compared as a sorted multiset, and `reordered` is set when that comparison succeeds.
//
// The size of a structural difference is `changedLines` (deleted plus inserted normalised
// statements in a Myers alignment) and `changedTokens` (deleted plus inserted masked tokens inside
// the changed statement hunks). Literal changes never count toward either size.
//
// Callers compare two programs of the same language; a change of language is structural by
// definition and is not passed here.

/** The two languages a candidate program can be written in. */
export type ChangeLang = "python" | "julia";

export type ChangeKind = "identical" | "parameter_only" | "structural";

/** How string literals take part in the comparison (see the module comment). */
type StringMode = "mask" | "exact";

interface ChangedLiteral {
  /** Literal text in the parent (after sign folding), for example `-0.5`. */
  parent: string;
  /** Literal text in the child. */
  child: string;
  /** 1-based line of the literal in the child source (the definition line of an inlined constant). */
  line: number;
  /** The inlined constant the literal came from, when it came from one. */
  name?: string;
}

export interface ChangeKindResult {
  kind: ChangeKind;
  /** Masked tokens deleted plus inserted inside the changed statement hunks (0 unless structural). */
  changedTokens: number;
  /** Normalised statements deleted plus inserted (0 unless structural). */
  changedLines: number;
  /** Literals whose value differs at aligned positions, at most `MAX_REPORTED_LITERALS` entries. */
  changedLiterals: ChangedLiteral[];
  /** Number of changed literals before the list cap. */
  changedLiteralCount: number;
  /** Number of string literals whose text differs at aligned positions (masked strings only). */
  changedStringCount: number;
  /** True when only the order of top-level definitions differs besides any literal changes. */
  reordered: boolean;
  /** Names of the constants inlined in the parent or the child, sorted. */
  inlinedConstants: string[];
  /** Normalised token counts of both programs (statement breaks excluded). */
  tokens: { parent: number; child: number };
  /** True when a hunk was too large for an exact token alignment and `changedTokens` is a bound. */
  approximate: boolean;
  /** Structural only: the prediction path (the entry function and every top-level definition it
   *  reaches) is equal after parameter-plumbing normalisation, so every change lies in `fit()`, the
   *  functions only `fit()` reaches, parameter containers, or code the prediction does not reach. */
  fitOnly: boolean;
  /** Structural only: the whole program is equal after parameter-plumbing normalisation (constants
   *  moved into or out of a parameter container, consistent renames). Best effort, see the rules. */
  plumbingOnly: boolean;
  /** Changed tokens per region (masked, containers as literals, names not renamed; 0 when the region
   *  is equal after parameter-plumbing normalisation), or null when a program has no entry function
   *  (or the change is not structural). */
  changedTokensByRegion: { prediction: number; fit: number; other: number } | null;
}

/** Options of `classifyChange`. */
interface ClassifyOptions {
  strings?: StringMode;
  /** Names of the prediction entry functions (default `rollout`). */
  entry?: string[];
}

const MAX_REPORTED_LITERALS = 200;
/** Edit distance above which the alignments stop and fall back to a multiset bound. */
const LINE_EDIT_CAP = 2000;
const TOKEN_EDIT_CAP = 4000;

type TokKind = "num" | "str" | "id" | "op" | "nl" | "indent";

interface Tok {
  kind: TokKind;
  text: string;
  line: number;
  /** Canonical value of a numeric literal. */
  value?: string;
  /** Name of the inlined constant a numeric literal stands for. */
  name?: string;
}

/** One normalised statement: its tokens and whether it starts at the top level of the program. */
interface Stmt {
  toks: Tok[];
  top: boolean;
}

interface Normalised {
  stmts: Stmt[];
  inlined: string[];
}

// ---------------------------------------------------------------------------------------------
// Lexer

const PY_NUM =
  /0[xX][0-9a-fA-F_]+|0[oO][0-7_]+|0[bB][01_]+|(?:\d[\d_]*(?:\.[\d_]*)?|\.\d[\d_]*)(?:[eE][+-]?\d[\d_]*)?[jJ]?/y;
const JL_NUM =
  /0x[0-9a-fA-F_]+(?:\.[0-9a-fA-F_]*)?(?:[pP][+-]?\d+)?|0b[01_]+|0o[0-7_]+|(?:\d[\d_]*(?:\.(?![.*/^+\-\\'=<>!&|%÷])[\d_]*)?|\.\d[\d_]*)(?:[eEf][+-]?\d+)?/y;
const PY_ID = /[\p{L}_][\p{L}\p{N}_]*/uy;
const JL_ID = /[\p{L}_](?:[\p{L}\p{N}_]|!(?!=))*/uy;
const PY_STRING_PREFIX = /^[rRbBuUfF]{1,2}$/;
const JL_CONTINUATION = new Set(["=", "+", "-", "*", "/", "\\", "^", "%", "÷", "&", "|", "<", ">", ",", "?", ":", "~", "∘", "⋅", "×"]);
const IDENT_CHAR = /[\p{L}\p{N}_!]/u;

function lex(src: string, lang: ChangeLang): Tok[] {
  const toks: Tok[] = [];
  const n = src.length;
  let i = 0;
  let line = 1;
  let depth = 0;
  let lineHasToken = false;
  let width = 0;
  const py = lang === "python";

  const measureWidth = (): void => {
    let w = 0;
    let j = i;
    while (j < n) {
      const c = src[j];
      if (c === " ") w += 1;
      else if (c === "\t") w = (Math.floor(w / 8) + 1) * 8;
      else if (c === "\f") w = 0;
      else break;
      j++;
    }
    width = w;
  };
  const push = (t: Tok): void => {
    if (!lineHasToken && py && depth === 0) toks.push({ kind: "indent", text: String(width), line: t.line });
    lineHasToken = true;
    toks.push(t);
  };
  const breakStatement = (): void => {
    if (lineHasToken) toks.push({ kind: "nl", text: "", line });
    lineHasToken = false;
  };
  const countLines = (s: string): number => {
    let c = 0;
    for (let k = 0; k < s.length; k++) if (s[k] === "\n") c++;
    return c;
  };

  // Scan a string body that starts at `start` with opening quote `q` (1 or 3 characters) and
  // return the index after the closing quote.
  const scanString = (start: number, q: string, interpolate: boolean): number => {
    let j = start + q.length;
    while (j < n) {
      const c = src[j];
      if (c === "\\") {
        j += 2;
        continue;
      }
      if (interpolate && c === "$" && src[j + 1] === "(") {
        j = scanInterpolation(j + 2);
        continue;
      }
      if (src.startsWith(q, j)) return j + q.length;
      if (q.length === 1 && c === "\n" && py) return j;
      j++;
    }
    return n;
  };
  // Julia `$( ... )` inside a string: skip to the matching parenthesis, across nested strings.
  const scanInterpolation = (start: number): number => {
    let d = 1;
    let j = start;
    while (j < n && d > 0) {
      const c = src[j];
      if (c === "(") d++;
      else if (c === ")") d--;
      else if (c === '"') {
        const q = src.startsWith('"""', j) ? '"""' : '"';
        j = scanString(j, q, true);
        continue;
      }
      j++;
    }
    return j;
  };
  const lexString = (start: number, quoteAt: number, interpolate: boolean): void => {
    const c = src[quoteAt]!;
    const q = src.startsWith(c + c + c, quoteAt) ? c + c + c : c;
    const end = scanString(quoteAt, q, interpolate);
    const text = src.slice(start, end);
    push({ kind: "str", text, line });
    line += countLines(text);
    i = end;
  };

  measureWidth();
  while (i < n) {
    const c = src[i]!;
    if (c === "\n") {
      i++;
      line++;
      // Julia continues an expression across a line that ends in a binary operator or `=`.
      const last = toks[toks.length - 1];
      const continues = !py && lineHasToken && last?.kind === "op" && JL_CONTINUATION.has(last.text);
      if (depth === 0 && !continues) {
        breakStatement();
        measureWidth();
      }
      continue;
    }
    if (c === "\\" && py && (src[i + 1] === "\n" || (src[i + 1] === "\r" && src[i + 2] === "\n"))) {
      i += src[i + 1] === "\n" ? 2 : 3;
      line++;
      continue;
    }
    if (c === " " || c === "\t" || c === "\r" || c === "\f" || c === "\v") {
      i++;
      continue;
    }
    if (c === "#") {
      if (!py && src[i + 1] === "=") {
        let d = 1;
        let j = i + 2;
        while (j < n && d > 0) {
          if (src.startsWith("#=", j)) {
            d++;
            j += 2;
          } else if (src.startsWith("=#", j)) {
            d--;
            j += 2;
          } else {
            if (src[j] === "\n") line++;
            j++;
          }
        }
        i = j;
        continue;
      }
      while (i < n && src[i] !== "\n") i++;
      continue;
    }
    if (c === ";" && depth === 0) {
      breakStatement();
      i++;
      continue;
    }
    // Strings.
    if (c === '"' || (py && c === "'")) {
      lexString(i, i, !py);
      continue;
    }
    if (!py && c === "`") {
      lexString(i, i, true);
      continue;
    }
    if (!py && c === "'") {
      const prev = i > 0 ? src[i - 1]! : "";
      const transpose = prev !== "" && (IDENT_CHAR.test(prev) || ")]}'.".includes(prev));
      if (!transpose) {
        const m = /'(?:\\.[^']{0,10}|[^'\\])'/uy;
        m.lastIndex = i;
        const hit = m.exec(src);
        if (hit) {
          push({ kind: "str", text: hit[0], line });
          i += hit[0].length;
          continue;
        }
      }
      push({ kind: "op", text: "'", line });
      i++;
      continue;
    }
    // Numbers.
    const prevChar = i > 0 ? src[i - 1]! : "";
    const startsNumber = (c >= "0" && c <= "9") || (c === "." && /[0-9]/.test(src[i + 1] ?? "") && !IDENT_CHAR.test(prevChar) && !")]}".includes(prevChar));
    if (startsNumber) {
      const re = py ? PY_NUM : JL_NUM;
      re.lastIndex = i;
      const m = re.exec(src);
      if (m && m[0].length > 0) {
        push({ kind: "num", text: m[0], line, value: literalValue(m[0], lang) });
        i += m[0].length;
        continue;
      }
    }
    // Identifiers, with string prefixes (Python `rb"..."`, Julia `raw"..."`, `r"..."`).
    const idRe = py ? PY_ID : JL_ID;
    idRe.lastIndex = i;
    const idm = idRe.exec(src);
    if (idm && idm.index === i) {
      const word = idm[0];
      const after = src[i + word.length];
      if (after === '"' || (py && after === "'")) {
        if (!py || PY_STRING_PREFIX.test(word)) {
          lexString(i, i + word.length, false);
          continue;
        }
      }
      push({ kind: "id", text: word, line });
      i += word.length;
      continue;
    }
    if (c === "(" || c === "[" || c === "{") depth++;
    else if (c === ")" || c === "]" || c === "}") depth = Math.max(0, depth - 1);
    // A surrogate pair is one character of the source.
    const cp = src.codePointAt(i)!;
    const ch = String.fromCodePoint(cp);
    push({ kind: "op", text: ch, line });
    i += ch.length;
  }
  breakStatement();
  return toks;
}

/** Canonical value of a numeric literal: equal values give equal strings. */
export function literalValue(raw: string, lang: ChangeLang): string {
  let s = raw.replace(/_/g, "").toLowerCase();
  let neg = false;
  if (s.startsWith("-")) {
    neg = true;
    s = s.slice(1);
  }
  let imag = false;
  if (lang === "python" && s.endsWith("j")) {
    imag = true;
    s = s.slice(0, -1);
  }
  let v: number;
  if (s.startsWith("0x")) {
    const m = /^0x([0-9a-f]*)(?:\.([0-9a-f]*))?(?:p([+-]?\d+))?$/.exec(s);
    if (!m) return raw;
    const intPart = m[1] ? parseInt(m[1], 16) : 0;
    let frac = 0;
    const f = m[2] ?? "";
    for (let k = 0; k < f.length; k++) frac += parseInt(f[k]!, 16) / 16 ** (k + 1);
    v = (intPart + frac) * 2 ** (m[3] ? Number(m[3]) : 0);
  } else if (s.startsWith("0b")) {
    v = parseInt(s.slice(2), 2);
  } else if (s.startsWith("0o")) {
    v = parseInt(s.slice(2), 8);
  } else {
    v = Number(lang === "julia" ? s.replace("f", "e") : s);
  }
  if (!Number.isFinite(v)) return (neg ? "-" : "") + (imag ? "j:" : "") + s;
  if (neg) v = -v;
  const key = Object.is(v, -0) ? "0" : String(v);
  return imag ? `j:${key}` : key;
}

// ---------------------------------------------------------------------------------------------
// Normalisation passes

/** Python: replace each indentation width by its block depth, as the Python tokenizer does. */
function indentDepths(toks: Tok[]): Tok[] {
  const stack = [0];
  return toks.map((t) => {
    if (t.kind !== "indent") return t;
    const w = Number(t.text);
    while (stack.length > 1 && stack[stack.length - 1]! > w) stack.pop();
    if (stack[stack.length - 1]! < w) stack.push(w);
    return { ...t, text: String(stack.length - 1) };
  });
}

const FOLD_AFTER_KEYWORDS = new Set([
  "return", "in", "else", "elif", "elseif", "if", "while", "and", "or", "not", "is", "lambda",
  "yield", "assert", "for", "do", "then", "where", "isa",
]);

/** Fold a minus sign in operand position into the numeric literal after it. */
function foldUnaryMinus(toks: Tok[]): Tok[] {
  const out: Tok[] = [];
  for (let k = 0; k < toks.length; k++) {
    const t = toks[k]!;
    const next = toks[k + 1];
    if (t.kind === "op" && t.text === "-" && next && next.kind === "num") {
      const prev = out[out.length - 1];
      const operand =
        prev === undefined ||
        prev.kind === "nl" ||
        prev.kind === "indent" ||
        (prev.kind === "op" && !")]}'.".includes(prev.text)) ||
        (prev.kind === "id" && FOLD_AFTER_KEYWORDS.has(prev.text));
      if (operand) {
        const text = "-" + next.text;
        out.push({ kind: "num", text, line: next.line, value: negateValue(next.value ?? next.text) });
        k++;
        continue;
      }
    }
    out.push(t);
  }
  return out;
}

/** Two-character operators the folding needs as one token: Python `**` and `//`, Julia `//`. */
function mergeOperators(toks: Tok[], lang: ChangeLang): Tok[] {
  const out: Tok[] = [];
  for (let k = 0; k < toks.length; k++) {
    const t = toks[k]!;
    const n = toks[k + 1];
    if (t.kind === "op" && n?.kind === "op" && t.line === n.line
      && ((t.text === "/" && n.text === "/") || (lang === "python" && t.text === "*" && n.text === "*"))) {
      out.push({ ...t, text: t.text + n.text });
      k++;
      continue;
    }
    out.push(t);
  }
  return out;
}

const PRECEDENCE: Record<string, number> = { "^": 3, "**": 3, "*": 2, "/": 2, "//": 2, "%": 2, "÷": 2, "+": 1, "-": 1 };

function numericValue(t: Tok): number | null {
  if (t.kind !== "num" || t.value === undefined || t.value.startsWith("j:")) return null;
  const v = Number(t.value);
  return Number.isFinite(v) ? v : null;
}

function applyOp(op: string, a: number, b: number): number | null {
  let v: number;
  switch (op) {
    case "^": case "**": v = a ** b; break;
    case "*": v = a * b; break;
    case "/": case "//": v = a / b; break;
    case "%": v = a % b; break;
    case "÷": v = Math.trunc(a / b); break;
    case "+": v = a + b; break;
    case "-": v = a - b; break;
    default: return null;
  }
  return Number.isFinite(v) ? v : null;
}

const valueKey = (v: number): string => (Object.is(v, -0) ? "0" : String(v));

/**
 * Fold arithmetic over numeric literals into one literal: `0.3 * 1.1`, `3/10`, `2^-3`, `-(0.5)`
 * and `(1 + 2)` become literals, so that a change confined to literals and the operators and
 * brackets between them is a parameter change. Operator precedence and associativity decide which
 * predict fold: `x * 0.3 + 0.1` keeps its offset term, `x^2 * 3` keeps its exponent.
 */
function foldConstants(input: Tok[]): Tok[] {
  let toks = input;
  for (let changed = true; changed;) {
    changed = false;
    const out: Tok[] = [];
    for (let k = 0; k < toks.length; k++) {
      const t = toks[k]!;
      const prev = out[out.length - 1];
      // `( literal )` used for grouping (not a call, index or tuple).
      if (t.kind === "op" && t.text === "(" && toks[k + 1]?.kind === "num" && toks[k + 2]?.kind === "op" && toks[k + 2]!.text === ")") {
        const grouping = prev === undefined || prev.kind === "nl" || prev.kind === "indent" || (prev.kind === "op" && !")]}'".includes(prev.text))
          || (prev.kind === "id" && FOLD_AFTER_KEYWORDS.has(prev.text));
        if (grouping) {
          const n = toks[k + 1]!;
          out.push({ ...n, text: `(${n.text})` });
          k += 2;
          changed = true;
          continue;
        }
      }
      // A minus in operand position before a literal (after a fold produced a new literal).
      if (t.kind === "op" && t.text === "-" && toks[k + 1]?.kind === "num") {
        const operand = prev === undefined || prev.kind === "nl" || prev.kind === "indent"
          || (prev.kind === "op" && !")]}'.".includes(prev.text)) || (prev.kind === "id" && FOLD_AFTER_KEYWORDS.has(prev.text));
        if (operand) {
          const n = toks[k + 1]!;
          out.push({ ...n, text: "-" + n.text, value: negateValue(n.value ?? n.text) });
          k++;
          changed = true;
          continue;
        }
      }
      // literal op literal, when precedence and associativity allow it.
      if (t.kind === "num" && toks[k + 1]?.kind === "op" && toks[k + 2]?.kind === "num") {
        const op = toks[k + 1]!.text;
        const p = PRECEDENCE[op];
        const right = toks[k + 3];
        const a = numericValue(t);
        const b = numericValue(toks[k + 2]!);
        if (p !== undefined && a !== null && b !== null) {
          const lp = prev?.kind === "op" ? PRECEDENCE[prev.text] : undefined;
          const rp = right?.kind === "op" ? PRECEDENCE[right.text] : undefined;
          const leftOk = prev === undefined || prev.kind === "nl" || prev.kind === "indent"
            || (prev.kind === "op" && prev.text !== "." && (lp === undefined || lp < p
              || (lp === p && p === 3) || (lp === p && p === 2 && prev.text === "*" && (op === "*" || op === "/"))
              || (lp === p && p === 1 && prev.text === "+")))
            || (prev.kind === "id" && FOLD_AFTER_KEYWORDS.has(prev.text));
          const rightOk = right === undefined || right.kind === "nl" || right.kind === "indent"
            || (right.kind === "op" && !"([.'".includes(right.text) && (rp === undefined || rp < p || (rp === p && p !== 3)));
          const v = leftOk && rightOk ? applyOp(op, a, b) : null;
          if (v !== null) {
            const n = toks[k + 2]!;
            out.push({ kind: "num", text: `${t.text}${op}${n.text}`, line: t.line, value: valueKey(v) });
            k += 2;
            changed = true;
            continue;
          }
        }
      }
      out.push(t);
    }
    toks = out;
  }
  return toks;
}

function negateValue(v: string): string {
  if (v.startsWith("j:")) return "j:" + negateValue(v.slice(2));
  if (v === "0") return "0";
  return v.startsWith("-") ? v.slice(1) : "-" + v;
}

function splitStatements(toks: Tok[]): Tok[][] {
  const out: Tok[][] = [];
  let cur: Tok[] = [];
  for (const t of toks) {
    if (t.kind === "nl") {
      if (cur.some((x) => x.kind !== "indent")) out.push(cur);
      cur = [];
    } else cur.push(t);
  }
  if (cur.some((x) => x.kind !== "indent")) out.push(cur);
  return out;
}

/** A statement of string literals only: a docstring, or an expression without effect. */
function isStringOnly(stmt: Tok[]): boolean {
  const body = stmt.filter((t) => t.kind !== "indent");
  return body.length > 0 && body.every((t) => t.kind === "str");
}

const JL_OPENERS = new Set([
  "function", "macro", "module", "baremodule", "struct", "quote", "begin", "let", "if", "for",
  "while", "try", "do",
]);

/** Mark the statements that start at the top level of the program (outside any block). */
function markTopLevel(stmts: Tok[][], lang: ChangeLang): Stmt[] {
  if (lang === "python") {
    return stmts.map((toks) => ({ toks, top: toks[0]?.kind === "indent" && toks[0].text === "0" }));
  }
  // A module body counts as the top level: its definitions are the program's definitions.
  const open: boolean[] = [];
  let kwDepth = 0;
  return stmts.map((toks) => {
    const top = kwDepth === 0;
    let br = 0;
    for (let k = 0; k < toks.length; k++) {
      const t = toks[k]!;
      if (t.kind === "op") {
        if ("([{".includes(t.text)) br++;
        else if (")]}".includes(t.text)) br = Math.max(0, br - 1);
        continue;
      }
      if (t.kind !== "id" || br > 0) continue;
      const prev = toks[k - 1];
      if (prev && prev.kind === "op" && (prev.text === "." || prev.text === ":")) continue;
      const isModule = t.text === "module" || t.text === "baremodule";
      const opens = JL_OPENERS.has(t.text) || (t.text === "type" && prev?.kind === "id" && (prev.text === "abstract" || prev.text === "primitive"));
      if (opens) {
        open.push(!isModule);
        if (!isModule) kwDepth++;
      } else if (t.text === "end" && open.length > 0) {
        if (open.pop()) kwDepth--;
      }
    }
    return { toks, top };
  });
}

const ASSIGN_OPS = new Set(["+", "-", "*", "/", "^", "%", "&", "|", "÷", "@", "<", ">"]);

/** Count the places where `name` is bound: `name =`, `name op=`, `for name`, `global name`. */
function bindingCount(stmts: Stmt[], name: string): number {
  let count = 0;
  for (const s of stmts) {
    const t = s.toks;
    for (let k = 0; k < t.length; k++) {
      const x = t[k]!;
      if (x.kind !== "id" || x.text !== name) continue;
      const prev = t[k - 1];
      if (prev && prev.kind === "op" && prev.text === ".") continue;
      const a = t[k + 1];
      const b = t[k + 2];
      if (a?.kind === "op" && a.text === "=" && !(b?.kind === "op" && b.text === "=")) count++;
      else if (a?.kind === "op" && ASSIGN_OPS.has(a.text) && b?.kind === "op" && b.text === "=") {
        // `<=` and `>=` are comparisons, never bindings.
        if (a.text !== "<" && a.text !== ">") count++;
      } else if (prev?.kind === "id" && (prev.text === "for" || prev.text === "global" || prev.text === "local" || prev.text === "nonlocal")) count++;
      else if (a?.kind === "op" && a.text === ":" && annotatedBinding(t, k)) count++;
    }
  }
  return count;
}

/** Count the uses of `name` that are not bindings and not attribute accesses. */
function useCount(stmts: Stmt[], name: string): number {
  let count = 0;
  for (const s of stmts) {
    const t = s.toks;
    for (let k = 0; k < t.length; k++) {
      const x = t[k]!;
      if (x.kind !== "id" || x.text !== name) continue;
      const prev = t[k - 1];
      if (prev && prev.kind === "op" && prev.text === ".") continue;
      count++;
    }
  }
  return count - bindingCount(stmts, name);
}

/** Python `name: type = value` or Julia `const name::Type = value` at the start of a statement. */
function annotatedBinding(t: Tok[], k: number): boolean {
  let first = t[0]?.kind === "indent" ? 1 : 0;
  if (t[first]?.kind === "id" && t[first]!.text === "const") first++;
  if (k !== first) return false;
  return t.slice(k + 2).some((x, m, rest) => x.kind === "op" && x.text === "=" && rest[m + 1]?.text !== "=" && rest[m - 1]?.text !== "=");
}

/** The constant a top-level statement defines, when it is `NAME = <literal>` (with an optional
 *  Python annotation or Julia `const`). */
function constantDefinition(stmt: Stmt): { name: string; lit: Tok } | null {
  if (!stmt.top) return null;
  let t = stmt.toks.filter((x) => x.kind !== "indent");
  if (t[0]?.kind === "id" && t[0].text === "const") t = t.slice(1);
  if (t.length === 3 && t[0]!.kind === "id" && t[1]!.kind === "op" && t[1]!.text === "=" && t[2]!.kind === "num") {
    return { name: t[0]!.text, lit: t[2]! };
  }
  if (t.length === 5 && t[0]!.kind === "id" && t[1]!.text === ":" && t[2]!.kind === "id" && t[3]!.text === "=" && t[4]!.kind === "num") {
    return { name: t[0]!.text, lit: t[4]! };
  }
  // Julia `const NAME::Float64 = <literal>`.
  if (t.length === 6 && t[0]!.kind === "id" && t[1]!.text === ":" && t[2]!.text === ":" && t[3]!.kind === "id" && t[4]!.text === "=" && t[5]!.kind === "num") {
    return { name: t[0]!.text, lit: t[5]! };
  }
  return null;
}

function inlineConstants(stmts: Stmt[]): Normalised {
  const defs = new Map<string, { index: number; lit: Tok }>();
  stmts.forEach((s, index) => {
    const d = constantDefinition(s);
    if (d && !defs.has(d.name)) defs.set(d.name, { index, lit: d.lit });
  });
  const inline = new Map<string, Tok>();
  const drop = new Set<number>();
  for (const [name, d] of defs) {
    if (bindingCount(stmts, name) !== 1 || useCount(stmts, name) === 0) continue;
    inline.set(name, { ...d.lit, name });
    drop.add(d.index);
  }
  if (inline.size === 0) return { stmts, inlined: [] };
  const out: Stmt[] = [];
  stmts.forEach((s, index) => {
    if (drop.has(index)) return;
    const toks = s.toks.map((t, k) => {
      if (t.kind !== "id") return t;
      const lit = inline.get(t.text);
      if (!lit) return t;
      const prev = s.toks[k - 1];
      if (prev && prev.kind === "op" && prev.text === ".") return t;
      return lit;
    });
    out.push({ toks, top: s.top });
  });
  return { stmts: out, inlined: [...inline.keys()].sort() };
}

function normalise(source: string, lang: ChangeLang): Normalised {
  let toks = lex(source.replace(/^\uFEFF/, ""), lang);
  if (lang === "python") toks = indentDepths(toks);
  toks = foldConstants(foldUnaryMinus(mergeOperators(toks, lang)));
  const stmts = splitStatements(toks).filter((s) => !isStringOnly(s));
  return inlineConstants(markTopLevel(stmts, lang));
}

const NUM_MASK = "\u27e8n\u27e9";
const STR_MASK = "\u27e8s\u27e9";

function maskTok(t: Tok, strings = false): string {
  if (t.kind === "num") return NUM_MASK;
  if (strings && t.kind === "str") return STR_MASK;
  if (t.kind === "indent") return "\u21e5" + t.text;
  return t.text;
}

function stmtKey(s: Stmt, strings: boolean): string {
  return s.toks.map((t) => maskTok(t, strings)).join(" ");
}

// ---------------------------------------------------------------------------------------------
// Blocks (for reordering) and alignment

/** Group statements into top-level blocks: a definition with its body, a decorated definition with
 *  its decorators, an `if`/`try` with its continuation clauses. */
function topBlocks(stmts: Stmt[], lang: ChangeLang): Stmt[][] {
  const blocks: Stmt[][] = [];
  let cur: Stmt[] = [];
  let decorator = false;
  const continuation = new Set(["else", "elif", "except", "finally"]);
  for (const s of stmts) {
    const first = s.toks.find((t) => t.kind !== "indent");
    const startsBlock = s.top && !decorator && !(lang === "python" && first?.kind === "id" && continuation.has(first.text));
    if (startsBlock && cur.length > 0) {
      blocks.push(cur);
      cur = [];
    }
    cur.push(s);
    decorator = s.top && first?.kind === "op" && first.text === "@" && lang === "python";
  }
  if (cur.length > 0) blocks.push(cur);
  return blocks;
}

function sortedBlocks(stmts: Stmt[], lang: ChangeLang, strings: boolean): Stmt[] {
  const blocks = topBlocks(stmts, lang).map((b) => ({
    b,
    key: b.map((s) => stmtKey(s, strings)).join("\n"),
    raw: b.map((s) => s.toks.map((t) => t.text).join(" ")).join("\n"),
  }));
  blocks.sort((x, y) => (x.key < y.key ? -1 : x.key > y.key ? 1 : x.raw < y.raw ? -1 : x.raw > y.raw ? 1 : 0));
  return blocks.flatMap((x) => x.b);
}

/** Myers edit distance (insertions plus deletions), or null when it exceeds `cap`. */
function editCount(a: Int32Array | number[], b: Int32Array | number[], cap: number): number | null {
  const N = a.length;
  const M = b.length;
  if (N + M === 0) return 0;
  const lim = Math.min(N + M, cap);
  const off = lim + 1;
  const v = new Int32Array(2 * lim + 3);
  v[off + 1] = 0;
  for (let d = 0; d <= lim; d++) {
    for (let k = -d; k <= d; k += 2) {
      let x = k === -d || (k !== d && v[off + k - 1]! < v[off + k + 1]!) ? v[off + k + 1]! : v[off + k - 1]! + 1;
      let y = x - k;
      while (x < N && y < M && a[x] === b[y]) {
        x++;
        y++;
      }
      v[off + k] = x;
      if (x >= N && y >= M) return d;
    }
  }
  return null;
}

/** Matched index predict of a Myers alignment, or null when the distance exceeds `cap`. */
function align(a: number[], b: number[], cap: number): Array<[number, number]> | null {
  // Common prefix and suffix are matched without entering the alignment.
  let pre = 0;
  while (pre < a.length && pre < b.length && a[pre] === b[pre]) pre++;
  let suf = 0;
  while (suf < a.length - pre && suf < b.length - pre && a[a.length - 1 - suf] === b[b.length - 1 - suf]) suf++;
  const inner = alignCore(a.slice(pre, a.length - suf), b.slice(pre, b.length - suf), cap);
  if (inner === null) return null;
  const out: Array<[number, number]> = [];
  for (let k = 0; k < pre; k++) out.push([k, k]);
  for (const [i, j] of inner) out.push([i + pre, j + pre]);
  for (let k = suf; k > 0; k--) out.push([a.length - k, b.length - k]);
  return out;
}

function alignCore(a: number[], b: number[], cap: number): Array<[number, number]> | null {
  const N = a.length;
  const M = b.length;
  const lim = Math.min(N + M, cap);
  const off = lim + 1;
  const v = new Int32Array(2 * lim + 3);
  // trace[d] holds v[-d-1 .. d+1] as it was before round d (local index k + d + 1).
  const trace: Int32Array[] = [];
  let found = -1;
  outer: for (let d = 0; d <= lim; d++) {
    trace.push(v.slice(off - d - 1, off + d + 2));
    for (let k = -d; k <= d; k += 2) {
      let x = k === -d || (k !== d && v[off + k - 1]! < v[off + k + 1]!) ? v[off + k + 1]! : v[off + k - 1]! + 1;
      let y = x - k;
      while (x < N && y < M && a[x] === b[y]) {
        x++;
        y++;
      }
      v[off + k] = x;
      if (x >= N && y >= M) {
        found = d;
        break outer;
      }
    }
  }
  if (found < 0) return null;
  const predict: Array<[number, number]> = [];
  let x = N;
  let y = M;
  for (let d = found; d >= 0; d--) {
    const vd = trace[d]!;
    const at = (kk: number): number => vd[kk + d + 1]!;
    const k = x - y;
    const prevK = k === -d || (k !== d && at(k - 1) < at(k + 1)) ? k + 1 : k - 1;
    const prevX = at(prevK);
    const prevY = prevX - prevK;
    while (x > prevX && y > prevY) {
      predict.push([x - 1, y - 1]);
      x--;
      y--;
    }
    if (d > 0) {
      x = prevX;
      y = prevY;
    }
  }
  return predict.reverse();
}

function multisetDistance(a: ArrayLike<number>, b: ArrayLike<number>): number {
  const count = new Map<number, number>();
  for (let k = 0; k < a.length; k++) count.set(a[k]!, (count.get(a[k]!) ?? 0) + 1);
  let common = 0;
  for (let k = 0; k < b.length; k++) {
    const c = count.get(b[k]!) ?? 0;
    if (c > 0) {
      common++;
      count.set(b[k]!, c - 1);
    }
  }
  return a.length + b.length - 2 * common;
}

class Interner {
  private readonly ids = new Map<string, number>();
  id(s: string): number {
    let v = this.ids.get(s);
    if (v === undefined) {
      v = this.ids.size;
      this.ids.set(s, v);
    }
    return v;
  }
}

function literalChanges(p: Stmt[], c: Stmt[], predict: Array<[number, number]>): { literals: ChangedLiteral[]; strings: number } {
  const out: ChangedLiteral[] = [];
  const seen = new Set<string>();
  let strings = 0;
  for (const [i, j] of predict) {
    const pt = p[i]!.toks;
    const ct = c[j]!.toks;
    for (let k = 0; k < pt.length && k < ct.length; k++) {
      const a = pt[k]!;
      const b = ct[k]!;
      if (a.kind === "str" && b.kind === "str" && a.text !== b.text) strings++;
      if (a.kind !== "num" || b.kind !== "num" || a.value === b.value) continue;
      const name = b.name ?? a.name;
      if (name !== undefined) {
        const key = `${name}\u0000${a.value}\u0000${b.value}`;
        if (seen.has(key)) continue;
        seen.add(key);
      }
      out.push({ parent: a.text, child: b.text, line: b.line, ...(name !== undefined ? { name } : {}) });
    }
  }
  return { literals: out, strings };
}

const countTokens = (stmts: Stmt[]): number => stmts.reduce((n, s) => n + s.toks.filter((t) => t.kind !== "indent").length, 0);

/**
 * Classify the change from `parentSource` to `childSource`, both written in `lang`.
 *
 * `identical`: equal after normalisation, with every numeric literal equal by value.
 * `parameter_only`: equal after normalisation with literals masked, and at least one literal value
 * differs. `structural`: any other difference; `changedLines` and `changedTokens` give its size.
 */
export function classifyChange(
  parentSource: string,
  childSource: string,
  lang: ChangeLang,
  opts: ClassifyOptions = {},
): ChangeKindResult {
  const maskStrings = (opts.strings ?? "mask") === "mask";
  const key = (s: Stmt): string => stmtKey(s, maskStrings);
  const P = normalise(parentSource, lang);
  const C = normalise(childSource, lang);
  const inlinedConstants = [...new Set([...P.inlined, ...C.inlined])].sort();
  const tokens = { parent: countTokens(P.stmts), child: countTokens(C.stmts) };
  const finish = (kind: ChangeKind, lits: { literals: ChangedLiteral[]; strings: number }, reordered: boolean, changedLines = 0, changedTokens = 0, approximate = false): ChangeKindResult => ({
    kind,
    changedTokens,
    changedLines,
    changedLiterals: lits.literals.slice(0, MAX_REPORTED_LITERALS),
    changedLiteralCount: lits.literals.length,
    changedStringCount: lits.strings,
    reordered,
    inlinedConstants,
    tokens,
    approximate,
    fitOnly: false,
    plumbingOnly: false,
    changedTokensByRegion: null,
  });
  const sameMasked = (p: Stmt[], c: Stmt[]): boolean => p.length === c.length && p.every((s, k) => key(s) === key(c[k]!));
  const changed = (l: { literals: ChangedLiteral[]; strings: number }): boolean => l.literals.length > 0 || l.strings > 0;
  const identityPairs = (n: number): Array<[number, number]> => Array.from({ length: n }, (_, k) => [k, k] as [number, number]);

  if (sameMasked(P.stmts, C.stmts)) {
    const lits = literalChanges(P.stmts, C.stmts, identityPairs(P.stmts.length));
    return finish(changed(lits) ? "parameter_only" : "identical", lits, false);
  }
  const ps = sortedBlocks(P.stmts, lang, maskStrings);
  const cs = sortedBlocks(C.stmts, lang, maskStrings);
  if (sameMasked(ps, cs)) {
    const lits = literalChanges(ps, cs, identityPairs(ps.length));
    return finish(changed(lits) ? "parameter_only" : "identical", lits, true);
  }

  // Structural: align statements in source order, then count token edits inside each hunk.
  const lineIds = new Interner();
  const a = P.stmts.map((s) => lineIds.id(key(s)));
  const b = C.stmts.map((s) => lineIds.id(key(s)));
  let predict = align(a, b, LINE_EDIT_CAP);
  let approximate = false;
  let changedLines: number;
  if (predict === null) {
    approximate = true;
    predict = [];
    changedLines = multisetDistance(a, b);
  } else changedLines = a.length + b.length - 2 * predict.length;
  const tokIds = new Interner();
  const hunkTokens = (stmts: Stmt[], from: number, to: number): number[] => {
    const out: number[] = [];
    for (let k = from; k < to; k++) for (const t of stmts[k]!.toks) if (t.kind !== "indent") out.push(tokIds.id(maskTok(t, maskStrings)));
    return out;
  };
  let changedTokens = 0;
  let pi = 0;
  let ci = 0;
  const bounds = [...predict, [a.length, b.length] as [number, number]];
  for (const [i, j] of bounds) {
    if (i > pi || j > ci) {
      const ha = hunkTokens(P.stmts, pi, i);
      const hb = hunkTokens(C.stmts, ci, j);
      const d = editCount(ha, hb, TOKEN_EDIT_CAP);
      if (d === null) {
        approximate = true;
        changedTokens += multisetDistance(ha, hb);
      } else changedTokens += d;
    }
    pi = i + 1;
    ci = j + 1;
  }
  const lits = literalChanges(P.stmts, C.stmts, predict);
  const result = finish("structural", lits, false, changedLines, changedTokens, approximate);
  const pr = regionKeys(P.stmts, lang, opts.entry ?? ["rollout"]);
  const cr = regionKeys(C.stmts, lang, opts.entry ?? ["rollout"]);
  if (pr && cr) {
    const ids = new Interner();
    const dist = (x: string[], y: string[]): number => {
      const a = x.flatMap((b) => b.split(" ").map((t) => ids.id(t)));
      const b = y.flatMap((b) => b.split(" ").map((t) => ids.id(t)));
      return editCount(a, b, TOKEN_EDIT_CAP) ?? multisetDistance(a, b);
    };
    const same = (x: string[], y: string[]): boolean => x.length === y.length && x.every((b, k) => b === y[k]);
    const count = (r: "prediction" | "fit" | "other"): number =>
      same(pr.renamed[r], cr.renamed[r]) ? 0 : Math.max(1, dist(pr.plain[r], cr.plain[r]));
    const prediction = count("prediction");
    const fit = count("fit");
    const other = count("other");
    result.changedTokensByRegion = { prediction, fit, other };
    result.fitOnly = prediction === 0;
    result.plumbingOnly = prediction === 0 && fit === 0 && other === 0;
  }
  return result;
}

// ---------------------------------------------------------------------------------------------
// Regions of a program and parameter-plumbing normalisation
//
// A program is split into top-level blocks (as for reordering). Each block defines names (a
// function, class, struct, constant, import) and references names. The prediction path is the set
// of blocks reachable from the entry function by references; the fit region is the set reachable
// from `fit` and not from the entry; the rest is `other`. A top-level statement that defines no name
// (a call or a mutation run at load time) belongs to the prediction path, since it can change state
// the prediction reads.
//
// Parameter-plumbing normalisation, applied to every block before the regions are compared:
// - a top-level binding whose right-hand side holds only literals, strings, brackets and
//   constructor or type names is a container (`P = {"k": 0.3}`, `const C = Dict("k" => 0.3)`,
//   `const G = Ref{Float64}(0.9)`, `REGIONS = (("a", 1.0), ("b", 2.0))`); every use of its name
//   (`P["k"]`, `P.k`, `G[]`, `P`) counts as one literal. A keyed container (dict, `Dict(k => v)`,
//   named tuple) is parameter plumbing and is left out of the comparison; a sequence container keeps
//   its masked shape in the comparison, since adding an entry to it changes what the program
//   computes (for example a new state variable);
// - names bound by the program (functions, variables, arguments, loop variables) are renamed by
//   order of first occurrence inside each block, so a consistent rename is not a change; library
//   names (`np`, `exp`, `solve_ivp`) and attribute names keep their text;
// - the blocks of a region are compared as a sorted list.
// A Python class whose methods the prediction path calls through an attribute joins the path.
// Limits: the reachability is by name, so a name reached only through a string or `getattr`, a
// function stored by `fit()` in a container and called from it, or a method added to a library
// type, is not followed (a change there can be reported as fit-only); a global mutated inside `fit()` and read by the
// prediction is plumbing only when it is a parameter container; a renamed parameter container key is
// not detected as a rename (its accesses are literals on both sides).

const CONTAINER_NAMES = new Set([
  "dict", "list", "tuple", "set", "frozenset", "float", "int", "complex", "bool", "str", "np", "numpy",
  "array", "asarray", "zeros", "ones", "full", "fill", "OrderedDict", "namedtuple",
  "True", "False", "None", "true", "false", "nothing", "missing", "Inf", "NaN", "inf", "nan", "pi", "π",
]);

interface BlockInfo {
  stmts: Stmt[];
  defines: Set<string>;
  refs: Set<string>;
  dataOnly: boolean;
  /** A data-only binding with named entries (dict, `Dict(k => v)`, named tuple). */
  keyed: boolean;
  /** Names of the methods a Python class block defines. */
  methods: string[];
  sideEffect: boolean;
}

function firstBody(st: Stmt): Tok[] {
  return st.toks.filter((t) => t.kind !== "indent");
}

/** Names a block defines, whether it is a parameter container, and whether it only has effects. */
function blockInfo(block: Stmt[], lang: ChangeLang): BlockInfo {
  const defines = new Set<string>();
  const refs = new Set<string>();
  for (const st of block) {
    const t = st.toks;
    for (let k = 0; k < t.length; k++) {
      const x = t[k]!;
      if (x.kind === "id" && !(t[k - 1]?.kind === "op" && t[k - 1]!.text === ".")) refs.add(x.text);
    }
  }
  let head = firstBody(block[0]!);
  while (lang === "python" && head[0]?.text === "@" && block.length > 1) {
    const next = block.find((st) => firstBody(st)[0]?.text !== "@");
    if (!next) break;
    head = firstBody(next);
    break;
  }
  const w = head.map((x) => x.text);
  let isImport = false;
  let dataOnly = false;
  let keyed = false;
  const assignAt = (from: number): number => {
    let br = 0;
    for (let k = from; k < head.length; k++) {
      const x = head[k]!;
      if (x.kind === "op" && "([{".includes(x.text)) br++;
      else if (x.kind === "op" && ")]}".includes(x.text)) br--;
      else if (br === 0 && x.kind === "op" && x.text === "=" && head[k + 1]?.text !== "=" && !"=<>!".includes(head[k - 1]?.text ?? "")) return k;
    }
    return -1;
  };
  if (lang === "python" && (w[0] === "def" || w[0] === "class" || (w[0] === "async" && w[1] === "def"))) {
    const name = w[0] === "async" ? w[2] : w[1];
    if (name) defines.add(name);
  } else if (lang === "julia" && (w[0] === "function" || w[0] === "macro")) {
    // `function f(`, `function Base.f(`, `function (x::T)(`: the identifier before the first `(`.
    let name: string | undefined;
    for (let k = 1; k < head.length && head[k]!.text !== "("; k++) if (head[k]!.kind === "id") name = head[k]!.text;
    if (name) defines.add(name);
  } else if (lang === "julia" && (w[0] === "struct" || (w[0] === "mutable" && w[1] === "struct") || ((w[0] === "abstract" || w[0] === "primitive") && w[1] === "type") || w[0] === "module")) {
    const name = head.find((x, k) => k > 0 && x.kind === "id" && !["struct", "type"].includes(x.text));
    if (name) defines.add(name.text);
  } else if (w[0] === "import" || w[0] === "from" || w[0] === "using") {
    isImport = true;
    for (let k = 1; k < head.length; k++) {
      const x = head[k]!;
      const next = head[k + 1];
      if (x.kind !== "id" || ["import", "as", "from"].includes(x.text)) continue;
      if (next?.kind === "op" && next.text === ".") continue;
      defines.add(x.text);
    }
  } else {
    let start = 0;
    if (w[0] === "const" || w[0] === "global") start = 1;
    const eq = assignAt(start);
    if (eq > start) {
      const lhs = head.slice(start, eq);
      // Julia short-form function `f(x) = ...`: the name before the parenthesis.
      if (lang === "julia" && lhs[0]?.kind === "id" && lhs[1]?.text === "(") defines.add(lhs[0].text);
      else {
        let br = 0;
        lhs.forEach((x, k) => {
          if (x.kind === "op" && "([{".includes(x.text)) br++;
          else if (x.kind === "op" && ")]}".includes(x.text)) br--;
          else if (br === 0 && x.kind === "id" && !(lhs[k - 1]?.text === ":" || lhs[k - 1]?.text === ".")) defines.add(x.text);
        });
        const rhs = head.slice(eq + 1);
        dataOnly = block.length === 1 && defines.size === 1 && lhs.every((x) => x.kind === "id" || x.text === ":") && isDataOnly(rhs);
        keyed = dataOnly && rhs.some((x, k) => (x.kind === "str" && rhs[k + 1]?.text === ":")
          || (x.text === "=" && rhs[k + 1]?.text === ">")
          || (x.kind === "id" && rhs[k + 1]?.text === "=" && rhs[k + 2]?.text !== "="));
      }
    }
  }
  const methods = lang === "python" && (w[0] === "class")
    ? block.slice(1).map((st) => firstBody(st)).filter((t) => t[0]?.text === "def" && t[1]?.kind === "id").map((t) => t[1]!.text)
    : [];
  return { stmts: block, defines, refs, dataOnly, keyed, methods, sideEffect: defines.size === 0 && !isImport };
}

function isDataOnly(rhs: Tok[]): boolean {
  if (rhs.length === 0) return false;
  for (let k = 0; k < rhs.length; k++) {
    const x = rhs[k]!;
    if (x.kind === "num" || x.kind === "str") continue;
    if (x.kind === "op") {
      if ("()[]{},:=>.".includes(x.text)) continue;
      return false;
    }
    if (x.kind === "id") {
      const prev = rhs[k - 1];
      const next = rhs[k + 1];
      if (prev?.kind === "op" && prev.text === ".") continue;
      if (CONTAINER_NAMES.has(x.text)) continue;
      if (/^[A-Z]/.test(x.text) && (next?.text === "(" || next?.text === "{" || next?.text === "," || next?.text === "}")) continue;
      // A key of a named tuple or keyword argument: `(k = 0.3,)`, `dict(k=0.3)`.
      if (next?.kind === "op" && next.text === "=" && rhs[k + 2]?.text !== "=") continue;
      return false;
    }
    return false;
  }
  return true;
}

/** Names bound anywhere in the program: definitions, assignment targets, loop variables, arguments. */
function boundNames(stmts: Stmt[], blocks: BlockInfo[]): Set<string> {
  const out = new Set<string>();
  for (const b of blocks) for (const n of b.defines) out.add(n);
  for (const st of stmts) {
    const t = st.toks;
    let inParams = 0;
    for (let k = 0; k < t.length; k++) {
      const x = t[k]!;
      const prev = t[k - 1];
      const next = t[k + 1];
      if (x.kind === "id" && (x.text === "def" || x.text === "function")) inParams = -1;
      if (inParams === -1 && x.kind === "op" && x.text === "(") { inParams = 1; continue; }
      if (inParams > 0 && x.kind === "op" && x.text === "(") inParams++;
      if (inParams > 0 && x.kind === "op" && x.text === ")") { inParams--; if (inParams === 0) inParams = -2; continue; }
      if (x.kind !== "id" || (prev?.kind === "op" && prev.text === ".")) continue;
      if (inParams > 0 && (prev?.text === "(" || prev?.text === "," || prev?.text === ";" || prev?.text === "*" || prev?.text === "**")) out.add(x.text);
      else if (next?.kind === "op" && next.text === "=" && t[k + 2]?.text !== "=") out.add(x.text);
      else if (prev?.kind === "id" && ["for", "as", "local", "global", "nonlocal", "const"].includes(prev.text)) out.add(x.text);
      else if (next?.kind === "op" && next.text === "," && prev?.kind === "id" && prev.text === "for") out.add(x.text);
    }
  }
  return out;
}

/** Canonical text of one block: literals and strings masked, container uses as literals, bound
 *  names renamed by order of first occurrence. */
function canonicalBlock(block: Stmt[], containers: Set<string>, bound: Set<string>, rename: boolean): string {
  const names = new Map<string, string>();
  const out: string[] = [];
  for (const st of block) {
    const t = st.toks;
    for (let k = 0; k < t.length; k++) {
      const x = t[k]!;
      const prev = t[k - 1];
      const attr = prev?.kind === "op" && prev.text === ".";
      if (x.kind === "num" || x.kind === "str") { out.push(NUM_MASK); continue; }
      if (x.kind === "id" && !attr && containers.has(x.text)) {
        const a = t[k + 1];
        const b = t[k + 2];
        const c = t[k + 3];
        if (a?.text === "[" && (b?.kind === "num" || b?.kind === "str") && c?.text === "]") k += 3;
        else if (a?.text === "[" && b?.text === "]") k += 2;
        else if (a?.text === "[" && b?.text === ":" && t[k + 3]?.kind === "id" && t[k + 4]?.text === "]") k += 4;
        else if (a?.text === "." && b?.kind === "id") k += 2;
        out.push(NUM_MASK);
        continue;
      }
      if (rename && x.kind === "id" && !attr && bound.has(x.text)) {
        let n = names.get(x.text);
        if (n === undefined) {
          n = `\u00a7${names.size}`;
          names.set(x.text, n);
        }
        out.push(n);
        continue;
      }
      out.push(maskTok(x));
    }
    out.push("\u23ce");
  }
  return out.join(" ");
}

interface RegionKeys {
  /** Sorted canonical blocks with bound names renamed (for the equality test). */
  renamed: { prediction: string[]; fit: string[]; other: string[] };
  /** The same without renaming (for counting changed tokens). */
  plain: { prediction: string[]; fit: string[]; other: string[] };
}

/** The canonical blocks of each region, sorted, or null when no block defines an entry name. */
function regionKeys(stmts: Stmt[], lang: ChangeLang, entry: string[]): RegionKeys | null {
  const blocks = topBlocks(stmts, lang).map((b) => blockInfo(b, lang));
  const byName = new Map<string, number[]>();
  blocks.forEach((b, i) => {
    for (const n of b.defines) byName.set(n, [...(byName.get(n) ?? []), i]);
  });
  const roots = blocks.map((b, i) => (entry.some((e) => b.defines.has(e)) ? i : -1)).filter((i) => i >= 0);
  if (roots.length === 0) return null;
  const reach = (start: number[]): Set<number> => {
    const seen = new Set<number>();
    const stack = [...start];
    while (stack.length > 0) {
      const i = stack.pop()!;
      if (seen.has(i)) continue;
      seen.add(i);
      for (const r of blocks[i]!.refs) for (const j of byName.get(r) ?? []) if (!seen.has(j)) stack.push(j);
    }
    return seen;
  };
  let prediction = reach([...roots, ...blocks.map((b, i) => (b.sideEffect ? i : -1)).filter((i) => i >= 0)]);
  // A Python class whose methods the prediction path calls through an attribute (`obj.predict(x)`
  // on an object built in `fit()`) belongs to the prediction path.
  for (let grew = true; grew;) {
    grew = false;
    const called = new Set<string>();
    for (const i of prediction) {
      for (const st of blocks[i]!.stmts) {
        st.toks.forEach((t, k) => {
          if (t.kind === "id" && st.toks[k - 1]?.text === "." && st.toks[k + 1]?.text === "(") called.add(t.text);
        });
      }
    }
    const extra = blocks.map((b, i) => (!prediction.has(i) && b.methods.some((m) => called.has(m)) ? i : -1)).filter((i) => i >= 0);
    if (extra.length > 0) {
      prediction = reach([...prediction, ...extra]);
      grew = true;
    }
  }
  const fitRoots = blocks.map((b, i) => (b.defines.has("fit") ? i : -1)).filter((i) => i >= 0);
  const fit = new Set([...reach(fitRoots)].filter((i) => !prediction.has(i)));
  const containers = new Set(blocks.filter((b) => b.dataOnly).flatMap((b) => [...b.defines]));
  const bound = boundNames(stmts, blocks);
  for (const c of containers) bound.delete(c);
  const empty = () => ({ prediction: [] as string[], fit: [] as string[], other: [] as string[] });
  const keys: RegionKeys = { renamed: empty(), plain: empty() };
  blocks.forEach((b, i) => {
    // A keyed parameter container is plumbing; a sequence container keeps its shape in the comparison.
    if (b.keyed) return;
    const region = prediction.has(i) ? "prediction" : fit.has(i) ? "fit" : "other";
    keys.renamed[region].push(canonicalBlock(b.stmts, containers, bound, true));
    keys.plain[region].push(canonicalBlock(b.stmts, containers, bound, false));
  });
  for (const k of [keys.renamed, keys.plain]) for (const r of [k.prediction, k.fit, k.other]) r.sort();
  return keys;
}
