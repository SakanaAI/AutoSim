"""#21 deep-stage re-eval driver — the param-sourcing path (LOUD-not-guess) + an end-to-end re-run.

Hermetic: builds a synthetic bundle (a minimal kb.sqlite + run.json) around the synthetic rotation access
+ the real scorer; no downloaded data.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from autosim_eval.restage import REQUEST_PROVENANCE, RestageError, build_restage_request, restage

SEED = Path(__file__).resolve().parents[1] / "seed"
ACCESS = (SEED / "synthetic_rotation_access.py").read_text()
COMPARISON = (SEED / "rollout_rmse.py").read_text()

ROT = """
import numpy as np
def rollout(data, scalars, dt, n_steps):
    re = data[-1, :, :, 0]; im = data[-1, :, :, 1]
    th = scalars[0] * dt; c = np.cos(th); s = np.sin(th)
    out = []
    for _ in range(int(n_steps)):
        nxt = np.stack([c*re + s*im, -s*re + c*im], axis=-1)
        out.append(nxt); re = nxt[..., 0]; im = nxt[..., 1]
    return np.stack(out, axis=0)
"""

FIT_ROT = """
import numpy as np
_TH = [0.0]
def fit(train):
    _TH[0] = float(train[0]["scalars"][0]) * float(train[0]["dt"]); return "th=%f" % _TH[0]
def rollout(data, scalars, dt, n_steps):
    re = data[-1, :, :, 0]; im = data[-1, :, :, 1]
    c = np.cos(_TH[0]); s = np.sin(_TH[0]); out = []
    for _ in range(int(n_steps)):
        nxt = np.stack([c*re + s*im, -s*re + c*im], axis=-1)
        out.append(nxt); re = nxt[..., 0]; im = nxt[..., 1]
    return np.stack(out, axis=0)
"""


@pytest.fixture(autouse=True)
def _clean_env():
    saved = {k: os.environ.get(k) for k in ("AUTOSIM_INTERNAL_RP_HORIZON", "AUTOSIM_AGENT_SANDBOX", "AUTOSIM_INTERNAL_EVAL_SEED")}
    os.environ["AUTOSIM_AGENT_SANDBOX"] = "none"
    try:
        yield
    finally:
        for k, v in saved.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)


# The JULIA twin of FIT_ROT. Its `fit` is spelled `function fit(train) … end`, which a Python-only
# Python-only `_DEFINES_FIT` regex could not see — so every deep re-eval of a Julia sim silently took
# the val-only, unfitted path. Not executed here: these tests exercise REQUEST SOURCING, and the
# request is built from source text alone.
JULIA_FIT_ROT = """
const _TH = Float64[0.0]

function fit(train)
    _TH[1] = Float64(train[1]["scalars"][1]) * Float64(train[1]["dt"])
    return "th=$(_TH[1])"
end

function rollout(data, scalars, dt, n_steps)
    return data
end
"""

#: Julia SHORT-form hook — the other spelling the detector must see.
JULIA_SHORT_FIT_ROT = """
const _TH = Float64[0.0]
fit(train) = (_TH[1] = 1.0; "th=1.0")
function rollout(data, scalars, dt, n_steps)
    return data
end
"""

JULIA_NO_FIT = """
function rollout(data, scalars, dt, n_steps)
    return data
end
"""


def _bundle(tmp_path: Path, run_code: str, metrics=None, spec=None, access=ACCESS,
            language: str = "python") -> Path:
    """A LEGACY bundle KB: the columns as they were before static context and capabilities existed.
    Restaging one must still work (an absent column means the run could not have used the feature)."""
    b = tmp_path / "bundle"
    (b / "rollouts").mkdir(parents=True)
    con = sqlite3.connect(str(b / "kb.sqlite"))
    con.execute("CREATE TABLE datasets (id TEXT, accessCode TEXT, fieldNames TEXT)")
    con.execute("CREATE TABLE simulations (id TEXT, datasetId TEXT, runCode TEXT, language TEXT, metrics TEXT)")
    con.execute("CREATE TABLE kb_meta (key TEXT, value TEXT)")
    con.execute("INSERT INTO datasets VALUES (?,?,?)", ("rotation", access, json.dumps(["re", "im"])))
    con.execute("INSERT INTO simulations VALUES (?,?,?,?,?)",
                ("rotation-s001", "rotation", run_code, language, json.dumps(metrics or {})))
    con.execute("INSERT INTO kb_meta VALUES ('comparisonCode', ?)", (COMPARISON,))
    con.commit()
    con.close()
    (b / "run.json").write_text(json.dumps({"spec": spec or {"fit": True}}))
    return b


def _current_bundle(
    tmp_path: Path, run_code: str = ROT, *, metrics=None, spec=None,
    static_field_names=(), instance_hash=None, capability_uses=(), capabilities=(),
) -> Path:
    """A bundle KB on the CURRENT schema (static context + normalized capability tables), which is what
    every bundle a real deep-stage reads looks like."""
    b = tmp_path / "bundle"
    (b / "rollouts").mkdir(parents=True)
    con = sqlite3.connect(str(b / "kb.sqlite"))
    con.executescript(
        """CREATE TABLE datasets (id TEXT, accessCode TEXT, fieldNames TEXT, staticFieldNames TEXT);
           CREATE TABLE simulations (id TEXT, datasetId TEXT, runCode TEXT, language TEXT, metrics TEXT,
                                     capabilityBundle TEXT, capabilityInstanceHash TEXT, capabilityUses TEXT);
           CREATE TABLE capabilities (capabilityHash TEXT, manifest TEXT, files TEXT, definitionCanonical TEXT);
           CREATE TABLE capabilityInstances (instanceHash TEXT, capabilityHash TEXT, instance TEXT,
                                             instanceCanonical TEXT, createdAt TEXT);
           CREATE TABLE kb_meta (key TEXT, value TEXT);"""
    )
    con.execute("INSERT INTO datasets VALUES (?,?,?,?)",
                ("rotation", ACCESS, json.dumps(["re", "im"]), json.dumps(list(static_field_names))))
    con.execute("INSERT INTO simulations VALUES (?,?,?,?,?,?,?,?)",
                ("rotation-s001", "rotation", run_code, "python", json.dumps(metrics or {}),
                 None, instance_hash, json.dumps(list(capability_uses))))
    for cap in capabilities:
        con.execute("INSERT INTO capabilities VALUES (?,?,?,?)",
                    (cap["capabilityHash"], json.dumps(cap["manifest"]), json.dumps(cap["files"]), "def-canon"))
        con.execute("INSERT INTO capabilityInstances VALUES (?,?,?,?,?)",
                    (cap["instanceHash"], cap["capabilityHash"], json.dumps({"parameters": {}}),
                     "inst-canon", "2026-07-01T00:00:00Z"))
    con.execute("INSERT INTO kb_meta VALUES ('comparisonCode', ?)", (COMPARISON,))
    con.commit()
    con.close()
    (b / "run.json").write_text(json.dumps({"spec": spec or {"fit": True}}))
    return b


def _capability(hash_suffix: str = "a", fit: str | None = None) -> dict:
    return {
        "capabilityHash": f"cap-{hash_suffix}",
        "instanceHash": f"inst-{hash_suffix}",
        "files": [{"path": "solver.py", "text": "def step(): pass\n", "sha256": "0" * 64}],
        "manifest": {"id": "solver", "runtime": {"entry": "solver.py", "rollout": "rollout", "fit": fit}},
    }


# ── param sourcing (the LOUD-not-guess unit-test target) ─────────────────────────────────────────

def test_sources_a_fit_independent_request(tmp_path):
    b = _bundle(tmp_path, ROT)
    req = build_restage_request(b, "rotation-s001", 8, str(tmp_path / "o.npz"))
    assert req["runCode"] == ROT and req["datasetId"] == "rotation"
    assert req["accessCode"] == ACCESS and req["comparisonCode"] == COMPARISON
    assert req["rolloutHorizon"] == 8 and req["seed"] == 0
    assert req["splits"] == ["val"]          # no fit() → val-only
    assert "fitHorizon" not in req           # nothing to pin


def test_fit_dependent_pins_fit_at_admission_horizon(tmp_path):
    b = _bundle(tmp_path, FIT_ROT, metrics={"admissionHorizon": 3})
    req = build_restage_request(b, "rotation-s001", 16, str(tmp_path / "o.npz"))
    assert req["splits"] == ["val", "train"]  # fit() → needs train
    assert req["fitHorizon"] == 3             # fit at admission, roll to 16


# ── julia parity (the site-3 blind spot) ─────────────────────────────────────────────────────────
#
# `restage.py` promises, in its own docstring, never to grade "a quietly different program". Its fit
# detector was the Python-only `\bdef\s+fit\s*\(`, so for every JULIA simulation it did exactly
# that: no `train` split, no `fitHorizon`, and a deep score of the candidate's UNFITTED fallback with
# entirely plausible numbers. This suite had ZERO julia fixtures, so it could not fail.

def test_julia_fit_hook_is_detected_and_pinned_like_a_python_one(tmp_path):
    b = _bundle(tmp_path, JULIA_FIT_ROT, metrics={"admissionHorizon": 3}, language="julia")
    req = build_restage_request(b, "rotation-s001", 16, str(tmp_path / "o.npz"))
    assert req["splits"] == ["val", "train"], "a julia fit() must get its train split"
    assert req["fitHorizon"] == 3, "#49 must pin julia fit depth at admission too"


def test_julia_short_form_fit_hook_is_detected(tmp_path):
    b = _bundle(tmp_path, JULIA_SHORT_FIT_ROT, metrics={"admissionHorizon": 2}, language="julia")
    req = build_restage_request(b, "rotation-s001", 8, str(tmp_path / "o.npz"))
    assert req["splits"] == ["val", "train"]
    assert req["fitHorizon"] == 2


def test_julia_without_a_hook_still_takes_the_val_only_path(tmp_path):
    b = _bundle(tmp_path, JULIA_NO_FIT, language="julia")
    req = build_restage_request(b, "rotation-s001", 8, str(tmp_path / "o.npz"))
    assert req["splits"] == ["val"]
    assert "fitHorizon" not in req


def test_julia_fit_without_admission_horizon_raises_rather_than_guessing(tmp_path):
    """The loud-not-guess rule must reach julia too, which a Python-only fit detector would miss, because a julia hook is
    never detected and so never got as far as needing an admission horizon."""
    b = _bundle(tmp_path, JULIA_FIT_ROT, metrics={}, language="julia")
    with pytest.raises(RestageError, match="admissionHorizon"):
        build_restage_request(b, "rotation-s001", 16, str(tmp_path / "o.npz"))


def test_fit_dependent_without_admission_horizon_raises_not_guesses(tmp_path):
    b = _bundle(tmp_path, FIT_ROT, metrics={})  # defines fit() but no admissionHorizon
    with pytest.raises(RestageError, match="admissionHorizon"):
        build_restage_request(b, "rotation-s001", 16, str(tmp_path / "o.npz"))


def test_missing_bundle_pieces_raise_loud(tmp_path):
    b = _bundle(tmp_path, ROT)
    with pytest.raises(RestageError, match="not in"):
        build_restage_request(b, "rotation-s999", 8, str(tmp_path / "o.npz"))  # unknown sim
    (b / "run.json").unlink()
    with pytest.raises(RestageError, match="run.json"):
        build_restage_request(b, "rotation-s001", 8, str(tmp_path / "o.npz"))


def test_seed_prefers_explicit_then_staged_then_zero(tmp_path):
    b = _bundle(tmp_path, ROT)
    assert build_restage_request(b, "rotation-s001", 8, "o", seed=7)["seed"] == 7  # explicit wins
    np.savez_compressed(str(b / "rollouts" / "rotation-s001.npz"), seed=np.int64(42))
    assert build_restage_request(b, "rotation-s001", 8, "o")["seed"] == 42          # staged npz


# ── the in-run request is reproduced in FULL, not as a hand-copied subset ────────────────────────

def test_static_field_treatment_is_reproduced(tmp_path):
    """The restaged request must deliver static context exactly as the run did. Dropping these two
    keys hands the candidate `static_fields = nothing`: an acoustic solver then silently integrates a
    homogeneous rho = c = 1 medium and scores a different (2.8x worse) program than the one admitted."""
    names = ["density", "speed_of_sound"]
    b = _current_bundle(tmp_path, static_field_names=names, spec={"fit": True, "staticFields": True})
    req = build_restage_request(b, "rotation-s001", 8, str(tmp_path / "o.npz"))
    assert req["exposeStaticFields"] is True
    assert req["staticFieldNames"] == names


def test_static_fields_deliver_by_default_and_respect_legacy_control_off(tmp_path):
    """Current public runs omit spec.staticFields and deliver static fields whenever staticFieldNames
    is non-empty (matching deliversStaticFields); legacy control-arm bundles set staticFields=False."""
    b_pub = _current_bundle(tmp_path / "pub", static_field_names=["density"], spec={"fit": True})
    req_pub = build_restage_request(b_pub, "rotation-s001", 8, str(tmp_path / "o1.npz"))
    assert req_pub["exposeStaticFields"] is True
    assert req_pub["staticFieldNames"] == ["density"]

    b_empty = _current_bundle(tmp_path / "empty", static_field_names=[], spec={"fit": True})
    req_empty = build_restage_request(b_empty, "rotation-s001", 8, str(tmp_path / "o2.npz"))
    assert req_empty["exposeStaticFields"] is False
    assert req_empty["staticFieldNames"] == []

    b_ctrl = _current_bundle(
        tmp_path / "ctrl", static_field_names=["density"], spec={"fit": True, "staticFields": False}
    )
    req_ctrl = build_restage_request(b_ctrl, "rotation-s001", 8, str(tmp_path / "o3.npz"))
    assert req_ctrl["exposeStaticFields"] is False
    assert req_ctrl["staticFieldNames"] == ["density"]


def test_n_scored_fields_by_dataset_and_legacy_fallback(tmp_path):
    """Public runs record per-dataset scored channels in spec.nScoredFieldsBy[datasetId]; legacy
    bundles record spec.nScoredFields. Matching datasets forward the count; others omit it."""
    b_match = _current_bundle(
        tmp_path / "match", spec={"fit": True, "nScoredFieldsBy": {"rotation": 1, "other": 2}}
    )
    assert build_restage_request(b_match, "rotation-s001", 8, "o")["nScoredFields"] == 1

    b_other = _current_bundle(
        tmp_path / "other", spec={"fit": True, "nScoredFieldsBy": {"cylinder_sim": 2}}
    )
    assert "nScoredFields" not in build_restage_request(b_other, "rotation-s001", 8, "o")

    b_legacy = _current_bundle(tmp_path / "legacy", spec={"fit": True, "nScoredFields": 2})
    assert build_restage_request(b_legacy, "rotation-s001", 8, "o")["nScoredFields"] == 2


def test_legacy_bundle_without_static_columns_restages_as_the_control(tmp_path):
    b = _bundle(tmp_path, ROT)  # pre-static-fields schema and run.json
    req = build_restage_request(b, "rotation-s001", 8, str(tmp_path / "o.npz"))
    assert req["staticFieldNames"] == [] and req["exposeStaticFields"] is False


def test_selection_objective_is_reproduced(tmp_path):
    """A run spec that records a selection objective (runs before the option was removed) restages
    with it; a current spec restages with the problem's objective."""
    b = _current_bundle(tmp_path, spec={"fit": True, "selectionObjective": "rmse"})
    assert build_restage_request(b, "rotation-s001", 8, "o")["objective"] == "rmse"
    b2 = _current_bundle(tmp_path / "b2", spec={"fit": True})
    assert build_restage_request(b2, "rotation-s001", 8, "o")["objective"] == "application"


def test_capability_candidate_carries_its_bundle_and_imports(tmp_path):
    """`runCode` mirrors the ENTRY POINT only. Restaging a capability candidate without its bundle
    re-runs a different program (or an ImportError), never the admitted one."""
    own, used = _capability("own"), _capability("used")
    b = _current_bundle(
        tmp_path, instance_hash="inst-own", capability_uses=["cap-used"], capabilities=[own, used],
    )
    req = build_restage_request(b, "rotation-s001", 8, "o")
    assert req["capabilityBundle"]["instanceHash"] == "inst-own"
    assert req["capabilityBundle"]["manifest"] == own["manifest"]
    assert req["capabilityBundle"]["files"] == own["files"]
    assert [u["instanceHash"] for u in req["usedCapabilities"]] == ["inst-used"]


def test_capability_fit_hook_pins_the_admission_horizon(tmp_path):
    """A capability declares fit() in its MANIFEST, not in the entry-point mirror, so a source-only
    read would drop its train split and silently score the unfitted fallback."""
    b = _current_bundle(
        tmp_path, metrics={"admissionHorizon": 4},
        instance_hash="inst-own", capabilities=[_capability("own", fit="calibrate")],
    )
    req = build_restage_request(b, "rotation-s001", 16, "o")
    assert req["splits"] == ["val", "train"] and req["fitHorizon"] == 4


def test_unmaterializable_capability_raises_instead_of_running_inline(tmp_path):
    b = _current_bundle(tmp_path, instance_hash="inst-gone")
    with pytest.raises(RestageError, match="not in this KB"):
        build_restage_request(b, "rotation-s001", 8, "o")
    b2 = _current_bundle(tmp_path / "b2", capability_uses=["cap-gone"])
    with pytest.raises(RestageError, match="no materializable instance"):
        build_restage_request(b2, "rotation-s001", 8, "o")


def test_every_eval_request_key_has_declared_provenance(tmp_path):
    """The defect class: this module rebuilds BY HAND what the loop sends, so a protocol key nobody
    re-copied here is not an error — it is a quietly different program (how exposeStaticFields went
    missing). Every EvalRequest key must be classified as sourced or deliberately omitted, and every
    key declared SOURCED must actually appear in a built request."""
    protocol = Path(__file__).resolve().parents[3] / "src" / "protocol" / "evalProtocol.ts"
    if not protocol.exists():
        pytest.skip("parity audit needs the TS protocol from a repository checkout")
    body = protocol.read_text().split("export const EvalRequest = z.object({", 1)[1].split("\n});", 1)[0]
    declared = set(re.findall(r"^  ([A-Za-z][A-Za-z0-9]*):", body, re.M))
    assert declared, "could not parse EvalRequest — fix the parse, do not delete the audit"
    assert declared == set(REQUEST_PROVENANCE), (
        "EvalRequest and restage's provenance ledger disagree; classify every new key in "
        "REQUEST_PROVENANCE (source it, or say why a re-stage must not)"
    )

    # A bundle exercising EVERY optional lever at once, so "sourced" is checked against a request
    # that has no excuse to omit anything.
    b = _current_bundle(
        tmp_path, FIT_ROT, metrics={"admissionHorizon": 4}, static_field_names=["density"],
        spec={"fit": True, "staticFields": True, "nScoredFields": 2,
              "solvedRmse": 1e-4},
        instance_hash="inst-own", capability_uses=["cap-used"],
        capabilities=[_capability("own"), _capability("used")],
    )
    req = build_restage_request(b, "rotation-s001", 8, str(tmp_path / "o.npz"))
    sent = {k for k, why in REQUEST_PROVENANCE.items() if not why.startswith("omitted")}
    assert sent - set(req) == set(), "a key the ledger says is sent is absent from the built request"
    assert set(req) - sent == set(), "the built request carries a key with no declared provenance"


def test_a_predict_dataset_is_refused_with_a_clear_error(tmp_path):
    b = _current_bundle(tmp_path, FIT_ROT, metrics={"admissionHorizon": 4})
    con = sqlite3.connect(str(b / "kb.sqlite"))
    con.execute("ALTER TABLE datasets ADD COLUMN protocol TEXT")
    con.execute("UPDATE datasets SET protocol = ?",
                (json.dumps({"kind": "predict", "entry": "predict", "inputs": ["x"], "outputs": ["y"]}),))
    con.commit()
    con.close()
    with pytest.raises(RestageError, match="predict protocol"):
        build_restage_request(b, "rotation-s001", 8, str(tmp_path / "o.npz"))


# ── end-to-end: it actually re-runs the eval machinery and dumps a v2 npz ─────────────────────────

def test_restage_reruns_and_dumps_v2_provenance(tmp_path):
    b = _bundle(tmp_path, ROT)
    out = tmp_path / "deep.npz"
    resp = restage(b, "rotation-s001", 3, str(out))  # rotation delivers 3 targets
    assert resp["shapeOk"] and resp["finite"] and resp["valRmse"] is not None
    assert out.exists()
    z = np.load(out, allow_pickle=True)
    assert int(z["artifact_version"]) >= 3          # v3 provenance + pre-fp16 pressure gauge alignment
    assert int(z["requested_steps"]) == 3
