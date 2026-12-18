"""Deep-stage re-eval driver: re-run a NAMED sim's selection eval at a requested horizon with
rollout dumping ON, faithfully sourcing every EvalRequest parameter from the bundle. It serves metric
validation, deep verdicts on moving candidates, and renders of them.

WHY it is faithful where the render-side reroll is not: it re-runs the SAME eval machinery (the dataset
access code → the candidate's `fit(train)` → `rollout`) that produced the score, not a separate loader
(a separate loader can reconstruct different inputs). It FITS at the sim's ADMISSION horizon and ROLLS to the requested (deep)
horizon (fit at admission, roll long), so a fit-dependent per-lead-table candidate cannot silently
redefine itself as a K=horizon model. Emits a v2-provenance npz (`stage_rollout_artifact`) that analysis tools
and the visualizer replay directly.

LOUD, never guessing: any parameter that cannot be recovered from the bundle RAISES, naming
what is missing — a wrong dt/scale/seed silently produces a different program.
Faithfulness is per-KEY and audited: `REQUEST_PROVENANCE` classifies every EvalRequest key as sourced or
deliberately not sent, and a test fails on any key left unclassified — a re-copied field list quietly
falling behind the loop's request IS the failure mode (see `exposeStaticFields` in that ledger).
Python re-execution is byte-exact; julia (WaterLily multigrid) is not bit-reproducible — the caller
labels those distribution/phase-level.
"""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from typing import Any

from .fit_detect import defines_fit


_CAPABILITY_BUNDLE_SCHEMA = "autosim.capability-bundle/v1"

# Every EvalRequest key and where a restaged request gets it. EXHAUSTIVE by test (an added protocol
# key fails `test_every_eval_request_key_has_declared_provenance` until it is classified here), because
# the defect class this closes is the SILENT CONFIG SUBSET: this module rebuilds by hand what the loop
# sends, so a key nobody re-copied here is not an error — it is a quietly different program. That is how
# `exposeStaticFields`/`staticFieldNames` went missing: an acoustic candidate restaged without its
# density/sound-speed maps silently fell back to a homogeneous rho = c = 1 medium and scored 2.8x worse.
REQUEST_PROVENANCE: dict[str, str] = {
    # Sourced — the restaged request must carry these or it re-runs a different program.
    "simulationId": "argument",
    "datasetId": "kb: simulations.datasetId",
    "runCode": "kb: simulations.runCode",
    "language": "kb: simulations.language",
    "capabilityBundle": "kb: simulations.capabilityInstanceHash -> capabilities+capabilityInstances "
                        "(or the pre-normalization inline simulations.capabilityBundle)",
    "usedCapabilities": "kb: simulations.capabilityUses -> newest instance of each definition",
    "accessCode": "kb: datasets.accessCode",
    "comparisonCode": "kb: kb_meta.comparisonCode",
    "fieldNames": "kb: datasets.fieldNames",
    "staticFieldNames": "kb: datasets.staticFieldNames",
    "exposeStaticFields": "derived: (spec.staticFields is not False) and bool(staticFieldNames) (matches deliversStaticFields)",
    "fit": "run.json: spec.fit",
    "objective": "run.json: spec.selectionObjective, else application (mirrors evalObjective())",
    "nScoredFields": "run.json: spec.nScoredFieldsBy[datasetId], else legacy spec.nScoredFields (omitted when unset)",
    "seed": "argument, else the staged v2 npz `seed`, else the eval default 0",
    "rolloutHorizon": "argument (the requested deep horizon)",
    "fitHorizon": "kb: simulations.metrics.admissionHorizon — fit at admission, roll long",
    "dumpRollout": "argument (the deep-stage artifact path)",
    "dumpTrainRollout": "omitted — restage dumps only the requested selection split via dumpRollout",
    "dumpRolloutFp32Rmse": "run.json: spec.solvedRmse (omitted when unset). SOURCED, not omitted: a "
                           "re-stage of a SOLVING candidate that dropped this would silently come "
                           "back at fp16, whose ~1e-5 quantization floor is above the error such a "
                           "candidate is being re-staged to show",
    "splits": "derived: ['val','train'] when the candidate fits, else ['val'] (matches reEvalSplits)",
    "feedback": "pinned False: a re-stage scores, it does not build agent-facing diagnostics; the "
                "physics-aware facets cost a second pass and feed nothing here",
    # Deliberately NOT SENT at all — each is a decision with a reason, not an oversight.
    "protocol": "omitted-by-design for rollout datasets (absent = rollout, the request is byte-identical); "
                "a dataset whose KB `datasets.protocol` is `predict` raises RestageError, because predict runs "
                "have no horizon to roll and are not re-staged",
    "control": "omitted-by-design: the predict startup control (`train_mean`) is scored once at run start; a "
               "re-stage re-runs a stored candidate, never a control",
    "refit": "omitted-by-design: the predict refit request (one fit per named training subset, sent "
             "once after admission) is a measurement of the search loop; a re-stage never issues it, "
             "and a predict dataset is refused before a request is built",
}


class RestageError(RuntimeError):
    """A bundle parameter needed to faithfully re-run a sim could not be recovered."""


def _columns(con: sqlite3.Connection, table: str) -> set[str]:
    """Which columns a bundle's KB actually has. Bundle KBs are frozen copies, so an OLD one predates
    columns the current schema declares; reading them conditionally keeps legacy bundles restageable
    (an absent column means the run could not have used the feature)."""
    return {str(row[1]) for row in con.execute(f"PRAGMA table_info({table})")}


def _packed_bundle(con: sqlite3.Connection, instance_hash: str) -> dict[str, Any] | None:
    """Rebuild one executable capability bundle from the normalized KB tables (the same join the TS
    store does when it hydrates a simulation)."""
    if not {"capabilities", "capabilityInstances"} <= {
        str(r[0]) for r in con.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
    }:
        return None
    row = con.execute(
        """SELECT c.capabilityHash, c.manifest, c.files, c.definitionCanonical,
                  i.instanceHash, i.instance, i.instanceCanonical
             FROM capabilityInstances i
             JOIN capabilities c ON c.capabilityHash = i.capabilityHash
            WHERE i.instanceHash = ?""",
        (instance_hash,),
    ).fetchone()
    if row is None:
        return None
    return {
        "schema": _CAPABILITY_BUNDLE_SCHEMA,
        "manifest": json.loads(row["manifest"] or "{}"),
        "instance": json.loads(row["instance"] or "{}"),
        "files": json.loads(row["files"] or "[]"),
        "definitionCanonical": row["definitionCanonical"],
        "instanceCanonical": row["instanceCanonical"],
        "capabilityHash": row["capabilityHash"],
        "instanceHash": row["instanceHash"],
    }


def _newest_instance(con: sqlite3.Connection, capability_hash: str) -> str | None:
    """Any instance of a definition materializes byte-identical source (importing never calls
    `configure()`); the newest is chosen so the surfaced provenance matches the TS shelf."""
    row = con.execute(
        """SELECT instanceHash FROM capabilityInstances
            WHERE capabilityHash = ? ORDER BY createdAt DESC, instanceHash DESC LIMIT 1""",
        (capability_hash,),
    ).fetchone()
    return str(row["instanceHash"]) if row is not None else None


def _load_capabilities(con: sqlite3.Connection, sim: sqlite3.Row, cols: set[str], sim_id: str) -> dict[str, Any]:
    """The candidate's OWN multi-file bundle + the immutable bundles it IMPORTS. runCode mirrors only
    the entry point, so dropping these silently re-runs a DIFFERENT program (or an ImportError) for
    every capability candidate. Unrecoverable means RAISE — never a quiet inline-only fallback."""
    bundle: dict[str, Any] | None = None
    instance_hash = sim["capabilityInstanceHash"] if "capabilityInstanceHash" in cols else None
    if instance_hash:
        bundle = _packed_bundle(con, str(instance_hash))
        if bundle is None:
            raise RestageError(
                f"sim '{sim_id}' is a capability candidate (instance {instance_hash}) whose bundle is "
                "not in this KB — its runCode mirrors the entry point only, so re-running it inline "
                "would score a different program."
            )
    elif "capabilityBundle" in cols and (sim["capabilityBundle"] or "").strip():
        bundle = json.loads(sim["capabilityBundle"])  # pre-normalization inline column

    used: list[dict[str, Any]] = []
    for capability_hash in (json.loads(sim["capabilityUses"] or "[]") if "capabilityUses" in cols else []):
        instance = _newest_instance(con, str(capability_hash))
        packed = _packed_bundle(con, instance) if instance else None
        if packed is None:
            raise RestageError(
                f"sim '{sim_id}' imports capability {capability_hash}, which has no materializable "
                "instance in this KB — the candidate's imports would resolve differently than in-run."
            )
        used.append(packed)
    return {"capabilityBundle": bundle, "usedCapabilities": used}


def _load_kb(kb_path: Path, sim_id: str) -> dict[str, Any]:
    """Pull the sim + its dataset access/comparison code from the bundle KB (read-only)."""
    if not kb_path.exists():
        raise RestageError(f"no KB at {kb_path} — cannot source the sim's runCode/accessCode")
    con = sqlite3.connect(f"file:{kb_path}?mode=ro", uri=True)
    try:
        con.row_factory = sqlite3.Row
        sim_cols = _columns(con, "simulations")
        sim = con.execute("SELECT * FROM simulations WHERE id = ?", (sim_id,)).fetchone()
        if sim is None:
            raise RestageError(f"sim '{sim_id}' not in {kb_path}")
        ds_cols = _columns(con, "datasets")
        ds = con.execute("SELECT * FROM datasets WHERE id = ?", (sim["datasetId"],)).fetchone()
        if ds is None or not (ds["accessCode"] or "").strip():
            raise RestageError(
                f"dataset '{sim['datasetId']}' has no accessCode in {kb_path} — cannot load its splits"
            )
        cc = con.execute("SELECT value FROM kb_meta WHERE key = 'comparisonCode'").fetchone()
        if cc is None or not (cc["value"] or "").strip():
            raise RestageError(f"no comparisonCode in {kb_path} — cannot score the re-eval")
        static_names = ds["staticFieldNames"] if "staticFieldNames" in ds_cols else "[]"
        # Problem protocol (absent column or NULL = rollout, the only protocol a re-stage supports).
        protocol_raw = ds["protocol"] if "protocol" in ds_cols else None
        try:
            protocol = json.loads(protocol_raw) if protocol_raw else None
        except json.JSONDecodeError as e:
            raise RestageError(f"dataset '{sim['datasetId']}' has an unreadable protocol: {e}") from e
        return {
            "protocol": protocol,
            "datasetId": sim["datasetId"],
            "runCode": sim["runCode"] or "",
            "language": sim["language"] or "python",
            "metrics": json.loads(sim["metrics"] or "{}"),
            "accessCode": ds["accessCode"],
            "fieldNames": json.loads(ds["fieldNames"] or "[]"),
            # Time-independent spatial context (density / sound-speed / mask maps). Absent column =>
            # a bundle written before the feature existed, so [] is the recorded truth, not a guess.
            "staticFieldNames": json.loads(static_names or "[]"),
            "comparisonCode": cc["value"],
            **_load_capabilities(con, sim, sim_cols, sim_id),
        }
    finally:
        con.close()


def _eval_objective(spec: dict[str, Any]) -> str:
    """The scorer `objective` the run used — mirrors the loop's `evalObjective()`: the selection
    objective of a run spec that records one (runs before the option was removed), else
    `application` (the problem definition decides)."""
    return str(spec.get("selectionObjective") or "application")


def _load_run_spec(bundle_dir: Path) -> dict[str, Any]:
    """The run-level EvalRequest params (nScoredFields/fit/staticFields/objective) live in
    run.json's `spec`. See `REQUEST_PROVENANCE` for the full ledger."""
    rj = bundle_dir / "run.json"
    if not rj.exists():
        raise RestageError(f"no run.json in {bundle_dir} — cannot source nScoredFields/fit")
    spec = json.loads(rj.read_text()).get("spec")
    if not isinstance(spec, dict):
        raise RestageError(f"run.json in {bundle_dir} has no `spec` block")
    return spec


def _resolve_seed(bundle_dir: Path, sim_id: str, seed: int | None) -> int:
    """The sample-draw seed. Prefer an explicit override; else the sim's staged v2 npz `seed` (the exact
    value the selection eval used); else the eval default 0 (unset AUTOSIM_INTERNAL_EVAL_SEED — the documented default,
    not a guess) with a note. Never silently wrong: the source is returned to the caller for logging."""
    if seed is not None:
        return int(seed)
    npz = bundle_dir / "rollouts" / f"{sim_id}.npz"
    if npz.exists():
        import numpy as np  # noqa: PLC0415 - optional until a staged npz exists

        with np.load(npz, allow_pickle=True) as z:
            if "seed" in z:
                return int(z["seed"])
    return 0


def build_restage_request(
    bundle_dir: str | Path, sim_id: str, horizon: int, out_path: str, seed: int | None = None
) -> dict[str, Any]:
    """Reconstruct the faithful EvalRequest to re-run `sim_id` at `horizon` with dumping to `out_path`.

    Pure + the unit-test target: sources every param from the bundle (KB + run.json + staged seed) and
    RAISES `RestageError` naming any that is unrecoverable. Does NOT run anything."""
    bundle_dir = Path(bundle_dir)
    kb = _load_kb(bundle_dir / "kb.sqlite", sim_id)
    if isinstance(kb.get("protocol"), dict) and kb["protocol"].get("kind") == "predict":
        raise RestageError(
            f"dataset '{kb['datasetId']}' uses the predict protocol: predict runs have no horizon to roll "
            "and are not re-staged; re-score a predict candidate with `autosim evaluate --kb` instead"
        )
    spec = _load_run_spec(bundle_dir)
    if int(horizon) <= 0:
        raise RestageError(f"horizon must be positive, got {horizon}")

    run_code = kb["runCode"]
    # A capability candidate declares its fit hook in the MANIFEST, not in the entry-point mirror
    # (`runCode`), so reading only the source would drop its train split and fit it not at all.
    bundle_fit = ((kb["capabilityBundle"] or {}).get("manifest", {}).get("runtime", {}).get("fit"))
    # Language-aware: a Python-only `\bdef\s+fit\s*\(` would re-run a JULIA sim unfitted, the
    # "different program than the one admitted" this module exists to prevent.
    candidate_fits = defines_fit(run_code) or bundle_fit is not None
    fit_enabled = spec.get("fit", True) is not False
    do_fit = candidate_fits and fit_enabled

    # Fit at admission, roll long: fit at the sim's ADMISSION horizon, roll the scored split to
    # `horizon`. Without this a fit-dependent per-lead-table sim re-fits itself as a K=horizon model and
    # the deep score is of a DIFFERENT program than what admitted. Admission depth is recorded on the sim.
    fit_horizon: int | None = None
    if do_fit:
        ah = kb["metrics"].get("admissionHorizon")
        if not isinstance(ah, (int, float)) or int(ah) <= 0:
            raise RestageError(
                f"sim '{sim_id}' defines fit() but has no admissionHorizon in the KB — cannot pin the fit "
                "depth; a deep roll would re-fit it into a different program. Re-score is unsafe."
            )
        fit_horizon = int(ah)
        if fit_horizon > int(horizon):
            raise RestageError(
                f"admissionHorizon {fit_horizon} > requested horizon {horizon}: a deep-stage must roll "
                "at least as far as the fit depth."
            )

    req: dict[str, Any] = {
        "simulationId": sim_id,
        "datasetId": kb["datasetId"],
        "runCode": run_code,
        "language": kb["language"],
        "accessCode": kb["accessCode"],
        "comparisonCode": kb["comparisonCode"],
        "fieldNames": kb["fieldNames"],
        # Static context is delivered whenever the dataset declares static fields (matching
        # src/loop/staticFields.ts deliversStaticFields), unless a legacy control bundle set
        # spec.staticFields = false.
        "staticFieldNames": kb["staticFieldNames"],
        "exposeStaticFields": (spec.get("staticFields") is not False) and bool(kb["staticFieldNames"]),
        "usedCapabilities": kb["usedCapabilities"],
        # Fit needs its train split; else val-only (matches discovery.reEvalSplits). val stays first.
        "splits": ["val", "train"] if do_fit else ["val"],
        "fit": fit_enabled,
        "feedback": False,
        "objective": _eval_objective(spec),
        "rolloutHorizon": int(horizon),
        "seed": _resolve_seed(bundle_dir, sim_id, seed),
        "dumpRollout": str(out_path),
    }
    if kb["capabilityBundle"] is not None:
        req["capabilityBundle"] = kb["capabilityBundle"]
    if fit_horizon is not None:
        req["fitHorizon"] = fit_horizon
    # Optional run-level levers — only when the run used them, so an absent lever is byte-identical.
    n_scored_by = spec.get("nScoredFieldsBy")
    if isinstance(n_scored_by, dict) and kb["datasetId"] in n_scored_by:
        n_scored = n_scored_by[kb["datasetId"]]
    else:
        n_scored = spec.get("nScoredFields")
    if n_scored is not None:
        req["nScoredFields"] = n_scored
    # The float32 staging bar. A re-stage exists to produce a viewable artifact, and the artifact most
    # worth re-staging is a SOLVING candidate's — precisely the case fp16 cannot represent.
    if spec.get("solvedRmse") is not None:
        req["dumpRolloutFp32Rmse"] = spec["solvedRmse"]
    return req


def restage(
    bundle_dir: str | Path, sim_id: str, horizon: int, out_path: str, seed: int | None = None
) -> dict[str, Any]:
    """Build the faithful request and run it (fit@admission, roll@horizon, dump v2 npz to out_path).
    Returns the EvalResponse. Julia re-runs are not bit-reproducible — the caller labels accordingly."""
    from .runner import run_eval  # noqa: PLC0415 - heavy import, only when actually running

    req = build_restage_request(bundle_dir, sim_id, horizon, out_path, seed=seed)
    return run_eval(req)
