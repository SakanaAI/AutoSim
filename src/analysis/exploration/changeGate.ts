// The change kind of an attempt against its parent.
//
// Every attempt with a parent is classified with `classifyChange` (comments, whitespace and numeric
// literals normalised): `identical`, `parameter_only`, `fit_only` or `structural`; an attempt
// without a parent is a `root`. The kind is a measurement recorded per attempt, never a refusal.

import { classifyChange, type ChangeKindResult, type ChangeLang } from "../../explore/changeKind.js";

export type AttemptChangeKind =
  | "root" | "identical" | "parameter_only" | "fit_only" | "structural" | "unclassified";

export interface AttemptChange {
  kind: AttemptChangeKind;
  /** The classifier's result when one ran. */
  detail?: ChangeKindResult;
}

/** Classify `childSource` against `parentSource`. A missing parent is a root; a classifier error is
 *  `unclassified`. */
export function attemptChangeKind(
  parentSource: string | null | undefined,
  childSource: string | null | undefined,
  language: string | undefined,
  /** The prediction entry function (`rollout`, or the declared entry of a `predict` problem). */
  entry?: string,
): AttemptChange {
  if (!parentSource) return { kind: "root" };
  if (!childSource) return { kind: "unclassified" };
  const lang: ChangeLang = language === "python" ? "python" : "julia";
  try {
    const detail = classifyChange(parentSource, childSource, lang, entry ? { entry: [entry] } : {});
    // A structural difference confined to `fit()`, the code only `fit()` reaches, and parameter
    // plumbing leaves the prediction code as it was: recorded as its own kind.
    if (detail.kind === "structural" && detail.fitOnly) return { kind: "fit_only", detail };
    return { kind: detail.kind, detail };
  } catch {
    return { kind: "unclassified" };
  }
}
