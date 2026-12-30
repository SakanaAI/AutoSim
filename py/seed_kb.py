"""Seed generator.

Emits the seed JSON that describes the first KB instances: the datasets of the registry (the
application directories of `AUTOSIM_APP_DIR`) and the hermetic `rotation` dataset, each with its
access code, description, references and rubric, and the shared comparison harness. It writes
JSON to stdout and does NOT touch the KB; `autosim run --seed` (TypeScript, the single writer)
ingests it.

This is the concrete form of "the Python simulation/evaluation code creates the
first KB instances, not the framework": the numerics live in the emitted KB
content, executed later by the generic data-plane runner.

Run:  python py/seed_kb.py > seed.json
"""

from __future__ import annotations

import json
import os
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent  # py/
sys.path.insert(0, str(HERE))  # make the sibling dataset_registry importable

from dataset_registry import (  # noqa: E402
    APPLICATIONS,
    BUILTIN,
)

SEED = HERE / "autosim_eval" / "seed"


ROTATION_SRC = """import numpy as np
def rollout(data, scalars, dt, n_steps):
    re = data[-1, :, :, 0]; im = data[-1, :, :, 1]
    th = scalars[0] * dt; c = np.cos(th); s = np.sin(th)
    out = []
    for _ in range(int(n_steps)):
        nxt = np.stack([c*re + s*im, -s*re + c*im], axis=-1)
        out.append(nxt); re = nxt[..., 0]; im = nxt[..., 1]
    return np.stack(out, axis=0)
"""

# ── DECODE DTYPE (float32 era) ──────────────────────────────────────────────────────────────────
# Every dataset access code decodes storage into `DECODE_DTYPE` field arrays. It is float32, which is
# the dtype the underlying storage commonly holds (the_well HDF5 is float32), so the decode does not
# widen the data on the way in. That halves the two large
# node-local families that hold decoded arrays: the split-decode cache and the eval sandbox npz.
#
# 🔴 HARD ERA BOUNDARY. Recordings made at pins BEFORE this commit decoded at float64. A float32-era
# run is NOT digit-exact reproducible against a float64-era recording, and it is not meant to be —
# cross-era comparisons are label-only. The era is stamped machine-readably (`decodeDtype` in the seed
# file → kb_meta → `run.json`'s `dataDecode` block); ABSENCE of that field means float64 era.
# See README "Data decode precision" for the full convention.
#
# SCOPE. This is the DATA path only. Scalars/dt (a handful of physical control parameters per sample,
# ~0 bytes) stay float64, and neither the scorer nor a candidate solver is forced into float32 — the
# scorer still upcasts to float64, so every metric DEFINITION is unchanged by this.
DECODE_DTYPE = "float32"

# A self-contained the_well loader, parameterised per dataset. Runs inside the
# data-plane runner subprocess; needs `the_well` + the downloaded splits. Returns
# four splits: train (feedback/fittable), val (selection), test
# (in-distribution report), and ood (out-of-distribution: a LONGER rollout horizon
# on disjoint trajectories — tests generalization beyond the training horizon).
WELL_ACCESS_TEMPLATE = '''import numpy as np
import os

def _load_well_draw():
    # The evaluator caches these coordinates with the raw decode, before fit truncation.
    draw = {{}}
    return dict(load_samples(draw), _well_draw=draw)

def load_samples(_draw=None):
    from the_well.data import WellDataset
    _static_names = {static_field_names!r}
    _expose_static = os.environ.get("AUTOSIM_INTERNAL_STATIC_FIELDS", "").strip().lower() in (
        "1", "true", "yes", "on"
    )

    def static_names(source):
        raw = getattr(source.metadata, "constant_field_names", {{}})
        if not isinstance(raw, dict):
            raise ValueError("constant_field_names metadata must be a tensor-order mapping")
        return [str(name) for order in sorted(raw) for name in raw[order]]

    def make(n_out, split_name="valid"):
        # `max_rollout_steps` MUST be passed. Its library default is 100, and `WellDataset` applies it
        # as `output_steps = min(n_steps_output, max_rollout_steps)` — a SILENT truncation that never
        # raises. Omitting it capped every the_well access at 100 output frames since the_well was
        # wired in. Only a dataset whose ceiling EXCEEDS 100 can witness it, and of the three the_well
        # entries measured (ceilings 95, 95, 194) the 194 one is the sole witness: it asked for 128 and
        # silently got 100, for eleven consecutive unscoreable iterations. Measured: the
        # request tracks to 100 and then flatlines (16→16, 95→95, 100→100, 101→100, 128→100, 194→100)
        # while the HDF5 holds 200 frames. Evals were protected only because `_horizon_mismatch`
        # refuses to score a short roll; renders have no such guard and were captioned as if the
        # SIMULATION had chosen to stop at 100.
        # The locator below is one of two entry points, chosen by the registry's
        # `well_access_by_path`. The named one — `well_base_path=` plus `well_dataset_name=` —
        # asserts the name against a HARDCODED allowlist of the 23 PUBLISHED the_well datasets, so a
        # dataset we generated ourselves is rejected BY NAME, not by format, however conformant its
        # HDF5 is.
        # The `path=` entry point skips that assertion and reads the same directory identically
        # (it appends "data/<split>" itself), so a bespoke dataset loads through the same code path
        # as a published one — no bespoke access function, no second loader to keep in sync.
        return WellDataset(
            {well_locator},
            well_split_name=split_name, n_steps_input={n_in}, n_steps_output=n_out,
            max_rollout_steps=n_out,{well_extra}
        )

    _loc = dict({well_locator})
    _root = _loc.get("path") or (
        os.path.join(_loc["well_base_path"], _loc["well_dataset_name"])
        if "well_base_path" in _loc and "well_dataset_name" in _loc
        else ""
    )

    def _has_split_files(split_name):
        if not _root:
            return False
        _sd = os.path.join(_root, "data", split_name)
        return os.path.isdir(_sd) and any(
            _fn.endswith((".hdf5", ".h5")) for _fn in os.listdir(_sd)
        )
    def build(source, indices):
        if _expose_static and _static_names:
            actual_static_names = static_names(source)
            if actual_static_names != _static_names:
                raise ValueError(
                    "static field names mismatch for {name}: expected "
                    + repr(_static_names) + ", got " + repr(actual_static_names)
                )
        out = []
        for i in indices:
            s = source[int(i)]
            # float32 era: the HDF5 already holds float32, so decode at the storage dtype rather
            # than widening it. Scalars stay float64 below — they are control parameters, not data.
            di = np.asarray(s["input_fields"], dtype=np.float32)
            do = np.asarray(s["output_fields"], dtype=np.float32)
            # Some the_well datasets (with material properties as constant fields) expose no
            # constant_scalars; tolerate the missing key with an empty vector.
            sc_raw = s["constant_scalars"] if "constant_scalars" in s else []
            scalars = np.asarray(sc_raw, dtype=np.float64).ravel()
            itg = np.asarray(s["input_time_grid"]).ravel()
            otg = np.asarray(s["output_time_grid"]).ravel()
            dt = float(otg[0] - itg[-1]){calendar_code}{forcing_code}
            rec = {{"data_in": di, "data_out": do, "scalars": scalars, "dt": dt}}
            if _expose_static and _static_names:
                if "constant_fields" not in s:
                    raise ValueError(
                        "static fields enabled for {name}, but sample has no constant_fields"
                    )
                sf = np.asarray(s["constant_fields"], dtype=np.float32)
                expected_shape = (*di.shape[1:-1], len(_static_names))
                if sf.shape != expected_shape:
                    raise ValueError(
                        "static fields shape mismatch for {name}: expected "
                        + repr(expected_shape) + ", got " + repr(sf.shape)
                    )
                if not np.isfinite(sf).all():
                    raise ValueError("static fields for {name} contain non-finite values")
                rec["static_fields"] = sf
            out.append(rec)
        return out
    # Conditional split DECODE (eval cost): only build (decode) the requested splits — build() does the
    # per-window read. The runner advertises them via AUTOSIM_INTERNAL_EVAL_SPLITS; absent => all (back-compat).
    # In particular, skipping `ood` avoids constructing + decoding a whole SECOND WellDataset.
    _want = set(os.environ.get("AUTOSIM_INTERNAL_EVAL_SPLITS", "train,val,test,ood").split(","))
    # Runtime rollout-horizon override: as in an application's own access code, so every
    # access family honors AUTOSIM_INTERNAL_RP_HORIZON — the eval can request a longer roll (rmse@T, or an
    # expanding selection window) without re-baking the seed. Unset = the baked default.
    # A baked literal horizon would silently ignore the override and score an @T request at the
    # baked horizon (the runner's requested-vs-achieved guard makes any such mismatch loud).
    # The OOD split deliberately keeps its baked horizon: "OOD" is DEFINED as a longer roll
    # than the TRAINING horizon, so it must not track the override.
    _h = int(os.environ.get("AUTOSIM_INTERNAL_RP_HORIZON", "{horizon}"))
    _seed = int(os.environ.get("AUTOSIM_INTERNAL_EVAL_SEED", "0"))
    import sys as _sys

    def _is_degenerate(rec):
        do = rec["data_out"]
        return max(float(do[..., _c].std(axis=0).mean()) for _c in range(do.shape[-1])) == 0.0

    if _draw is not None:
        _draw.update(horizon=_h, nInput={n_in}, train=[], val=[], test=[])
        _files = {{}}

    def _take(source, order, k, label=None):
        """Walk `order`, decode, drop degenerate windows, return (k live records, excluded count)."""
        kept, excluded = [], 0
        for _i in order:
            if len(kept) >= k:
                break
            rec = build(source, [int(_i)])[0]
            if _is_degenerate(rec):
                excluded += 1
                continue
            # Record survivors in draw order, even when the shared pool is decoded for test alone.
            if _draw is not None and label is not None:
                split = label(len(kept)) if callable(label) else label
                try:
                    fi, trajectory, start = _window(source, int(_i))
                    if (source.min_dt_stride != 1 or source.max_dt_stride != 1
                            or source.n_windows_per_trajectory[fi] <= 0
                            or len(rec["data_in"]) != {n_in} or len(rec["data_out"]) != _h):
                        raise ValueError("unsupported window layout")
                    path = os.path.realpath(str(source.files_paths[fi]))
                    _draw[split].append((_files.setdefault(path, len(_files)), trajectory, start))
                except (AttributeError, IndexError, TypeError, ValueError, OSError):
                    _draw["unavailable"] = True
            kept.append(rec)
        return kept, excluded

    def _finish_ood(splits):
        """Append the OOD split. Factored out ONLY so the two train/val/test draws below share it
        verbatim — its behaviour, its separate `_seed + 777` generator and its baked horizon are
        unchanged from when this was inline."""
        # OOD: disjoint trajectories rolled out to a longer horizon (temporal generalization — a
        # model that fits the baked {horizon} steps may diverge over {ood_h}). Baked, not
        # overridden: see the AUTOSIM_INTERNAL_RP_HORIZON note above.
        if "ood" in _want:
            _ood_split = "test" if _has_split_files("test") else "valid"
            ood_ds = make({ood_h}, _ood_split)
            m = len(ood_ds)
            # Same degenerate-window filter as the train/val/test draw — a constant-truth window is
            # no more scoreable at the OOD horizon than at the training one.
            _oorder = np.random.default_rng(_seed + 777).permutation(m)
            _olive, _oexcluded = _take(ood_ds, _oorder, min({n_ood}, m))
            if _oexcluded:
                _sys.stderr.write("[access] degenerate-window filter (ood): EXCLUDED "
                                  + str(_oexcluded) + " constant-truth window(s) of "
                                  + str(_oexcluded + len(_olive)) + " decoded for {name} @H="
                                  + str({ood_h}) + "; kept " + str(len(_olive)) + ".\\n")
            splits["ood"] = _olive
        return splits

    # ── RECORDING-AWARE SPLIT (opt-in, per dataset) ───────────────────────────────────────────
    # OFF (every dataset but those that declare it): the draw below is a single shuffled pool over
    # ALL windows, so windows from ONE trajectory land in train AND val AND test. Overlapping
    # windows of the same trajectory are not independent samples of each other, so that is latent
    # leakage on every the_well dataset here — FLAGGED, deliberately NOT changed, because altering
    # the draw unconditionally would move every existing dataset's windows and break comparability
    # with the whole recorded corpus for no ordered reason.
    #
    # ON: partition the RECORDINGS across train/val/test first, then draw windows only within each
    # group, so no trajectory is ever split across two splits. Required by datasets whose
    # trajectories are independent physical captures rather than i.i.d. solver runs, for example
    # recorded plumes whose evaluation contract forbids sharing a recording between train and test.
    #
    # `rng` is deliberately NOT touched before this branch: with the flag off, the permutation below
    # is the FIRST draw from the generator exactly as it was before this feature existed, so the
    # emitted splits are bit-identical. A test pins that.
    _GROUP_AWARE = {group_aware}

    def _window(source, i):
        """The (file, trajectory, start) of a unit-stride window.

        Derived from the loader's OWN index tables rather than from an assumed layout, and verified
        against its private `_load_one_sample` on a 6-file / 20-trajectories-per-file dataset
        (400/400 exact). Note `file_index_offsets[0]` is -1, not 0, in the library; the
        `base` below is why this is not a plain subtraction.
        """
        o = np.asarray(source.file_index_offsets)
        fi = int(np.searchsorted(o, i, side="right") - 1)
        base = 0 if fi == 0 else int(o[fi])
        w = max(int(source.n_windows_per_trajectory[fi]), 1)
        return (fi, *divmod(int(i) - base, w))

    def _group_of(source, i):
        return _window(source, i)[:2]
{file_split_code}
    if _has_split_files("train"):
        _has_test = _has_split_files("test")
        if _draw is not None:
            _draw["policy"] = "dedicated" if _has_test else (
                "dedicated-train-grouped" if _GROUP_AWARE else "dedicated-train")

        def _draw_dedicated_split(well_split, label, req_count, split_seed):
            _s_ds = make(_h, well_split)
            _sn = len(_s_ds)
            if _sn == 0:
                raise ValueError(
                    "the_well dataset {name} split '" + well_split + "' has no windows at rollout horizon "
                    + str(_h) + " (n_steps_input={n_in}) — trajectory too short"
                )
            _s_rng = np.random.default_rng(split_seed)
            if _GROUP_AWARE:
                _s_by_rec = {{}}
                for _i in range(_sn):
                    _s_by_rec.setdefault(_group_of(_s_ds, _i), []).append(_i)
                _s_recs = sorted(_s_by_rec)
                _s_perm = _s_rng.permutation(len(_s_recs))
                _s_order = []
                for _j in _s_perm:
                    _r = _s_recs[int(_j)]
                    _r_idx = _s_by_rec[_r]
                    _r_sub = _s_rng.permutation(len(_r_idx))
                    _s_order.extend(_r_idx[int(_jj)] for _jj in _r_sub)
            else:
                _s_order = [int(_i) for _i in _s_rng.permutation(_sn)]
            _got, _exc = _take(_s_ds, _s_order, min(req_count, _sn), label)
            if _exc:
                _sys.stderr.write("[access] degenerate-window filter (" + label + "): EXCLUDED "
                                  + str(_exc) + " constant-truth window(s) of "
                                  + str(_exc + len(_got)) + " decoded for {name} @H="
                                  + str(_h) + "; kept " + str(len(_got)) + ".\\n")
            if len(_got) < min(req_count, _sn):
                _sys.stderr.write("[access] WARNING: only " + str(len(_got)) + " NON-DEGENERATE windows "
                                  "available for " + label + " (" + str(min(req_count, _sn))
                                  + " requested) on {name}.\\n")
            return _got

        splits = {{}}
        if "train" in _want:
            splits["train"] = _draw_dedicated_split("train", "train", {n_train}, _seed)
        if _has_test:
            if "val" in _want:
                splits["val"] = _draw_dedicated_split("valid", "val", {n_val}, _seed + 100003)
            if "test" in _want:
                splits["test"] = _draw_dedicated_split("test", "test", {n_test}, _seed + 200003)
        elif "val" in _want or "test" in _want:
            _v_ds = make(_h, "valid")
            _vn = len(_v_ds)
            if _vn == 0:
                raise ValueError(
                    "the_well dataset {name} split 'valid' has no windows at rollout horizon "
                    + str(_h) + " (n_steps_input={n_in}) — trajectory too short"
                )
            _v_rng = np.random.default_rng(_seed + 100003)
            _v_need = {n_val} + {n_test}
            if _GROUP_AWARE:
                _by_rec = {{}}
                for _i in range(_vn):
                    _by_rec.setdefault(_group_of(_v_ds, _i), []).append(_i)
                _recs = sorted(_by_rec)
                if len(_recs) < 2:
                    raise ValueError(
                        "{name} declares a recording-aware split but 'valid' holds only "
                        + str(len(_recs)) + " recording(s); val/test cannot be made disjoint."
                    )
                _perm = _v_rng.permutation(len(_recs))
                _shuffled = [_recs[int(j)] for j in _perm]
                _cut = max(1, min(len(_shuffled) - 1, int(round(len(_shuffled) * {n_val} / max(_v_need, 1)))))
                _v_chunks = [_shuffled[:_cut], _shuffled[_cut:]]
                for _label, _chunk, _k in zip(("val", "test"), _v_chunks, ({n_val}, {n_test})):
                    _pool = [i for r in _chunk for i in _by_rec[r]]
                    _sub = _v_rng.permutation(len(_pool))
                    _got, _exc = _take(_v_ds, [_pool[int(j)] for j in _sub], min(_k, len(_pool)), _label)
                    if _label in _want:
                        splits[_label] = _got
            else:
                _v_order = _v_rng.permutation(_vn)
                _v_live, _v_exc = _take(_v_ds, _v_order, min(_v_need, _vn),
                                        lambda j: "val" if j < {n_val} else "test")
                if _v_exc:
                    _sys.stderr.write("[access] degenerate-window filter (val/test): EXCLUDED "
                                      + str(_v_exc) + " constant-truth window(s) of "
                                      + str(_v_exc + len(_v_live)) + " decoded for {name} @H="
                                      + str(_h) + ".\\n")
                if "val" in _want:
                    splits["val"] = _v_live[:{n_val}]
                if "test" in _want:
                    splits["test"] = _v_live[{n_val}:{n_val} + {n_test}]
        return _finish_ood(splits)

    if _draw is not None:
        _draw["policy"] = "grouped" if _GROUP_AWARE else "shared"
    ds = make(_h)
    n = len(ds)
    if n == 0:  # loud feasibility guard: trajectories too short to reach this horizon
        raise ValueError("the_well dataset {name} has no windows at rollout horizon "
                         + str(_h) + " (n_steps_input={n_in}) — trajectory too short")
    rng = np.random.default_rng(_seed)
    need = {n_train} + {n_val} + {n_test}
    if n < need:  # windows collapse near the feasibility ceiling (measured: 720 @16 but only 9 @95)
        _sys.stderr.write("[access] WARNING: only " + str(n) + " windows at rollout horizon "
                          + str(_h) + " for a " + str(need) + "-window train/val/test draw — the "
                          "splits are STARVED (val may receive <1 sample). Lower the horizon.\\n")

    if _GROUP_AWARE:
        _by_rec = {{}}
        for _i in range(n):
            _by_rec.setdefault(_group_of(ds, _i), []).append(_i)
        _recs = sorted(_by_rec)
        if len(_recs) < 3:
            raise ValueError(
                "{name} declares a recording-aware split but the split directory holds only "
                + str(len(_recs)) + " recording(s); train/val/test cannot be made disjoint. "
                "Stage more recordings — a grouped draw over one recording is the ungrouped draw "
                "wearing a different name.")
        _perm = rng.permutation(len(_recs))
        _shuffled = [_recs[int(j)] for j in _perm]
        # Recordings are apportioned in proportion to the windows each split asks for, with at
        # least one recording each — an empty group would silently produce an empty split.
        _wants = [{n_train}, {n_val}, {n_test}]
        _tot = max(sum(_wants), 1)
        _cuts, _acc = [], 0
        for _k in _wants[:-1]:
            _acc += max(1, int(round(len(_shuffled) * _k / _tot)))
            _cuts.append(min(_acc, len(_shuffled) - 1))
        _chunks = [_shuffled[:_cuts[0]], _shuffled[_cuts[0]:_cuts[1]], _shuffled[_cuts[1]:]]
        _sys.stderr.write("[access] recording-aware split for {name}: "
                          + str(len(_recs)) + " recordings -> "
                          + "/".join(str(len(c)) for c in _chunks) + " (train/val/test); no "
                          "recording appears in two splits.\\n")
        splits = {{}}
        _excluded_total = 0
        for _label, _chunk, _k in zip(("train", "val", "test"), _chunks, _wants):
            _pool = [i for r in _chunk for i in _by_rec[r]]
            _sub = rng.permutation(len(_pool))
            _got, _exc = _take(ds, [_pool[int(j)] for j in _sub], min(_k, len(_pool)), _label)
            _excluded_total += _exc
            if len(_got) < _k:
                _sys.stderr.write("[access] WARNING: {name} " + _label + " got " + str(len(_got))
                                  + " of " + str(_k) + " requested windows from "
                                  + str(len(_chunk)) + " recording(s).\\n")
            if _label in _want:
                splits[_label] = _got
        if _excluded_total:
            _sys.stderr.write("[access] degenerate-window filter: EXCLUDED "
                              + str(_excluded_total) + " constant-truth window(s) across the "
                              "recording-aware draw for {name} @H=" + str(_h) + ".\\n")
        return _finish_ood(splits)

    _order = rng.permutation(n)
    a, b, c = {n_train}, {n_train} + {n_val}, {n_train} + {n_val} + {n_test}
    _live, _excluded = _take(ds, _order, min(need, n),
                             lambda j: "train" if j < a else "val" if j < b else "test")
    if _excluded:
        # NEVER exclude silently: a survivor mean wearing a full denominator is the defect this
        # filter exists to prevent, so the count is always reported with its denominator.
        _sys.stderr.write("[access] degenerate-window filter: EXCLUDED " + str(_excluded)
                          + " constant-truth window(s) of " + str(_excluded + len(_live))
                          + " decoded for {name} @H=" + str(_h) + "; kept " + str(len(_live))
                          + " of " + str(min(need, n)) + " requested.\\n")
    if len(_live) < min(need, n):
        _sys.stderr.write("[access] WARNING: only " + str(len(_live)) + " NON-DEGENERATE windows "
                          "available for a " + str(min(need, n)) + "-window draw on {name} — the "
                          "splits are STARVED after filtering. Absence of windows here is a DATA "
                          "property, not a scoring result.\\n")
    splits = {{}}
    if "train" in _want:
        splits["train"] = _live[:a]
    if "val" in _want:
        splits["val"] = _live[a:b]
    if "test" in _want:
        splits["test"] = _live[b:c]
    return _finish_ood(splits)
'''


def _reference_manifest(base: pathlib.Path) -> dict:
    """`<app dir>/references/manifest.json`, or {} when the application has none."""
    path = base / "manifest.json"
    if not path.exists():
        return {}
    raw = json.loads(path.read_text())
    if not isinstance(raw, dict) or not all(isinstance(v, list) for v in raw.values()):
        raise ValueError(f"{path}: a references manifest maps each dataset id to a list of entries")
    return raw


def app_references(spec, lang: str) -> list:
    """Reference sources of an application dataset, as the seed's `references` channel. They reach
    the agent as dataset documentation.

    A dataset listed in `<app dir>/references/manifest.json` gets the entries listed there, in
    order: `file` (relative to `references/`), optional `tags`, `source` and `notes`, and an
    optional `lang` (`python` or `julia`) that delivers the entry only to runs in that language
    (`AUTOSIM_INTERNAL_SIM_LANG`). Otherwise the dataset gets `<app dir>/references/<id>.py` in Python runs and
    `<id>.jl` in Julia runs, when that file exists."""
    base = pathlib.Path(spec.app_dir) / "references"
    listed = _reference_manifest(base).get(spec.problem_id)
    if listed is not None:
        out = []
        for entry in listed:
            want = entry.get("lang")
            if want is not None and str(want).strip().lower() != lang:
                continue
            path = base / str(entry.get("file", ""))
            if not entry.get("file") or not path.is_file():
                raise ValueError(f"{base / 'manifest.json'}: {spec.problem_id}: "
                                 f"reference file {entry.get('file')!r} does not exist")
            ref = {"tags": list(entry.get("tags", ["numerical", "reference"])), "runCode": path.read_text()}
            if "source" in entry:
                ref["source"] = str(entry["source"])
            ref["notes"] = str(entry.get("notes", ""))
            out.append(ref)
        return out
    ext = "jl" if lang == "julia" else "py"
    path = base / f"{spec.problem_id}.{ext}"
    if not path.exists():
        return []
    return [{"tags": ["numerical", "reference"], "runCode": path.read_text(),
             "notes": f"reference source ({spec.problem_id}, {path.name})"}]


def well_locator(spec) -> str:
    """The WellDataset constructor arguments that select this dataset's directory.

    A dataset outside the_well's published list must use `path=`: the named entry point asserts
    `well_dataset_name` against the_well's hardcoded allowlist of its published datasets. Both
    routes resolve to the same `<base>/<name>/data/<split>` directory.
    """
    base = _well_base(spec)
    root = os.path.join(base, spec.well_dataset_name)
    if spec.well_access_by_path:
        return f"path={root!r}"
    return f"well_base_path={base!r}, well_dataset_name={spec.well_dataset_name!r}"


def _well_base(spec) -> str:
    """The dataset's the_well root: its declared `data_root`, else "" (no data location)."""
    return spec.data_root or ""


# Opt-in access-code fragments. Each renders to the empty string for a dataset that does not declare
# the flag, so every other dataset's baked access code stays byte-identical.

# `calendar_scalars`: the time axis is read unnormalized (months since 1970-01), and the year and
# month of the last input frame are appended to the window's scalars.
_CALENDAR_WELL_KWARGS = "\n            normalize_time_grid=False,"
_CALENDAR_CODE = """
            # Calendar scalars: the file's time axis is months since 1970-01 and is read
            # unnormalized, so the last input frame names the initialization month.
            _m = int(round(float(itg[-1])))
            scalars = np.concatenate([scalars, np.array([1970 + _m // 12, _m % 12 + 1], dtype=np.float64)])"""

# `calendar_scalars` with `calendar_step_days > 0`: the time axis is in days since 1970-01-01, and
# the year and day of year of the last input frame are appended to the window's scalars.
_CALENDAR_DAYS_CODE = """
            # Calendar scalars: the file's time axis is days since 1970-01-01 and is read
            # unnormalized. The date of the last input frame is appended as
            # [init_year, init_day_of_year] (day of year 1 to 366). `dt` is the step in days, and
            # output step k (1-based) is dated k * dt days after the last input frame.
            import datetime as _dtm
            _d = _dtm.date(1970, 1, 1) + _dtm.timedelta(days=int(round(float(itg[-1]))))
            scalars = np.concatenate([scalars, np.array([_d.year, _d.timetuple().tm_yday], dtype=np.float64)])"""

# `forcing_scalar_names`: exogenous forcing, staged as time-varying scalars, is appended to the
# window's scalars for the input window and the forecast horizon. This text is rendered with
# `str.format` (placeholders such as names, units, n_sub, n_var), so literal braces are doubled.
_FORCING_CODE = """
            # Exogenous forcing (hindcast mode). The forcing block is appended to `scalars` AFTER
            # the constant and calendar scalars, which are the first {n_lead} entries
            # ({lead_names}). Layout, with F = scalars[{n_lead}:]:
            #   F.reshape(n_steps_input + n_steps, {n_sub}, {n_var})   (C order)
            #   axis 0: state step. The first n_steps_input entries are the input window, in the
            #           same order as `initial_window`. Entry n_steps_input + k - 1 is output step
            #           k, so the forcing over the whole forecast horizon is given.
            #   axis 1: substep inside the state step, {n_sub} per step, in time order.
            #   axis 2: variable, in this order: {names}
            #   units, same order: {units}
            # The horizon forcing is OBSERVED forcing, as in a hindcast: a forecast made in real
            # time would not have it. It is an input only. It is not a field channel, a rollout
            # does not return it, and it is not scored. It comes from the file's time-varying
            # scalars and holds no value of any field channel.
            _fnames = [str(v) for v in source.scalar_names]
            if _fnames != {tv_names!r}:
                raise ValueError("forcing scalar names mismatch for {name}: expected "
                                 + repr({tv_names!r}) + ", got " + repr(_fnames))
            _fin = np.asarray(s["input_scalars"], dtype=np.float64)
            _fout = np.asarray(s["output_scalars"], dtype=np.float64)
            if _fin.shape != (di.shape[0], {n_tv}) or _fout.shape != (do.shape[0], {n_tv}):
                raise ValueError("forcing shape mismatch for {name}: got " + repr(_fin.shape)
                                 + " and " + repr(_fout.shape) + ", expected [steps, {n_tv}]")
            _forcing = np.concatenate([_fin, _fout], axis=0)
            if not np.isfinite(_forcing).all():
                raise ValueError("forcing for {name} contains non-finite values")
            scalars = np.concatenate([scalars, _forcing.ravel()])"""


def forcing_file_names(spec) -> list[str]:
    """Names and order of the time-varying scalars a forcing dataset's files must hold."""
    names = [str(v) for v in spec.forcing_scalar_names]
    return [f"{v}_sub{j}" for j in range(int(spec.forcing_substeps)) for v in names]


def forcing_code(spec) -> str:
    """The forcing access fragment, or the empty string for a dataset that declares no forcing."""
    names = [str(v) for v in spec.forcing_scalar_names]
    if not names:
        return ""
    n_sub = int(spec.forcing_substeps)
    units = [str(u) for u in spec.forcing_scalar_units]
    if n_sub < 1:
        raise ValueError(f"{spec.problem_id}: forcing_substeps must be at least 1")
    if units and len(units) != len(names):
        raise ValueError(f"{spec.problem_id}: forcing_scalar_units must match forcing_scalar_names")
    if len(set(names)) != len(names) or set(names) & set(spec.field_names):
        raise ValueError(f"{spec.problem_id}: forcing names must be unique and differ from field names")
    return _FORCING_CODE.format(
        n_lead=len(spec.scalar_names), lead_names=", ".join(spec.scalar_names) or "none",
        name=spec.well_dataset_name, n_sub=n_sub, n_var=len(names), n_tv=n_sub * len(names),
        names=", ".join(names), units=", ".join(units) if units else "not stated",
        tv_names=forcing_file_names(spec))


# `split_by_file`: the split directory holds train.hdf5, val.hdf5 and test.hdf5; each split draws
# only from its own file. A pool smaller than the request is taken whole and reported.
_FILE_SPLIT_INIT = """
    # Explicit file assignments take precedence over automatic directory detection.
    ds = make(_h)
    n = len(ds)
    rng = np.random.default_rng(_seed)
    if _draw is not None:
        _draw["policy"] = "files"
"""

_FILE_SPLIT_CODE = """

    # ── FILE SPLIT (opt-in, per dataset) ──────────────────────────────────────────────────────
    # Each split draws windows only from its own file, so the assignment of months to splits is the
    # staging tool's, fixed and chronological. The permutation is drawn for every split whether or
    # not it is requested, so a split's windows do not depend on which other splits are decoded.
    _stems = {{"train.hdf5": "train", "val.hdf5": "val", "test.hdf5": "test"}}
    _names = [os.path.basename(str(p)) for p in ds.files_paths]
    if sorted(_names) != sorted(_stems):
        raise ValueError("{name} declares a file split but its split directory holds "
                         + repr(sorted(_names)) + "; expected exactly " + repr(sorted(_stems)))
    _off = np.asarray(ds.file_index_offsets)
    _pools = {{"train": [], "val": [], "test": []}}
    for _i in range(n):
        _pools[_stems[_names[int(np.searchsorted(_off, _i, side="right") - 1)]]].append(_i)
    splits = {{}}
    for _label, _k in (("train", {n_train}), ("val", {n_val}), ("test", {n_test})):
        _pool = _pools[_label]
        _sub = rng.permutation(len(_pool))
        if _label not in _want:
            continue
        _got, _exc = _take(ds, [_pool[int(j)] for j in _sub], min(_k, len(_pool)), _label)
        if _exc:
            _sys.stderr.write("[access] degenerate-window filter: EXCLUDED " + str(_exc)
                              + " constant-truth window(s) from {name} " + _label + ".\\n")
        _sys.stderr.write("[access] file split for {name}: " + _label + " " + str(len(_got))
                          + " of " + str(len(_pool)) + " windows (requested " + str(_k) + ").\\n")
        splits[_label] = _got
    return _finish_ood(splits)"""


# `split_by_file` with `split_file_order = "file"`: windows in file order, every window of the file.
_FILE_SPLIT_FILE_ORDER_CODE = """

    # FILE SPLIT (opt-in, per dataset). Each split draws windows only from its own file, so the
    # assignment of recordings to splits is the staging tool's, fixed by a declared rule.
    # {order_note}
    _stems = {{"train.hdf5": "train", "val.hdf5": "val", "test.hdf5": "test"}}
    _names = [os.path.basename(str(p)) for p in ds.files_paths]
    if sorted(_names) != sorted(_stems):
        raise ValueError("{name} declares a file split but its split directory holds "
                         + repr(sorted(_names)) + "; expected exactly " + repr(sorted(_stems)))
    _off = np.asarray(ds.file_index_offsets)
    _pools = {{"train": [], "val": [], "test": []}}
    for _i in range(n):
        _pools[_stems[_names[int(np.searchsorted(_off, _i, side="right") - 1)]]].append(_i)
    splits = {{}}
    for _label, _k in (("train", {n_train}), ("val", {n_val}), ("test", {n_test})):
        _pool = _pools[_label]
        _sub = {order_expr}
        if _label not in _want:
            continue
        _got, _exc = _take(ds, [_pool[int(j)] for j in _sub], min(_k, len(_pool)), _label)
        if _exc:
            _sys.stderr.write("[access] degenerate-window filter: EXCLUDED " + str(_exc)
                              + " constant-truth window(s) from {name} " + _label + ".\\n")
        _sys.stderr.write("[access] file split for {name}: " + _label + " " + str(len(_got))
                          + " of " + str(len(_pool)) + " windows (requested " + str(_k) + ").\\n")
        splits[_label] = _got
    return _finish_ood(splits)"""

_ORDER_FILE = ("Windows are taken in FILE ORDER: the staging tool wrote the protocol's display\n"
               "    # cases first, and every window of a split is requested.")


# `split_by_file` with `split_file_order = "first"`: file order, the first window of each trajectory,
# and an optional ood.hdf5 as the OOD split. Rendered with `str.format`, so literal braces are doubled.
_FILE_SPLIT_FIRST_CODE = """

    # ── FILE SPLIT (opt-in, per dataset) ──────────────────────────────────────────────────────
    # Each split draws windows only from its own file, so the assignment of samples to splits is the
    # staging tool's and fixed. The permutation is drawn for every split whether or not it is
    # requested, so a split's windows do not depend on which other splits are decoded.
    # ORDERED (`split_file_order`): each split keeps the file's order and uses only the first window
    # of every trajectory, so one trajectory is one sample and the staged order decides which
    # samples come first (the retained comparison cases are the first validation samples).
    _ORDERED = {ordered}
    _stems = {{"train.hdf5": "train", "val.hdf5": "val", "test.hdf5": "test", "ood.hdf5": "ood"}}
    _names = [os.path.basename(str(p)) for p in ds.files_paths]
    _core = sorted(_n for _n in _names if _n != "ood.hdf5")
    if _core != ["test.hdf5", "train.hdf5", "val.hdf5"] or len(set(_names)) != len(_names):
        raise ValueError("{name} declares a file split but its split directory holds "
                         + repr(sorted(_names)) + "; expected train.hdf5, val.hdf5, test.hdf5 "
                         "and optionally ood.hdf5")
    _off = np.asarray(ds.file_index_offsets)
    _pools = {{_stems[_n]: [] for _n in _names}}
    for _i in range(n):
        _fi = int(np.searchsorted(_off, _i, side="right") - 1)
        if _ORDERED:
            _base = 0 if _fi == 0 else int(_off[_fi])
            _w = max(int(ds.n_windows_per_trajectory[_fi]), 1)
            if (_i - _base) % _w:
                continue
        _pools[_stems[_names[_fi]]].append(_i)
    splits = {{}}
    for _label, _k in (("train", {n_train}), ("val", {n_val}), ("test", {n_test}), ("ood", {n_ood})):
        if _label not in _pools:
            continue
        _pool = _pools[_label]
        _sub = rng.permutation(len(_pool))
        if _label not in _want:
            continue
        _order = list(range(len(_pool))) if _ORDERED else [int(j) for j in _sub]
        _got, _exc = _take(ds, [_pool[j] for j in _order], min(_k, len(_pool)),
                           None if _label == "ood" else _label)
        if _exc:
            _sys.stderr.write("[access] degenerate-window filter: EXCLUDED " + str(_exc)
                              + " constant-truth window(s) from {name} " + _label + ".\\n")
        _sys.stderr.write("[access] file split for {name}: " + _label + " " + str(len(_got))
                          + " of " + str(len(_pool)) + " windows (requested " + str(_k) + ").\\n")
        splits[_label] = _got
    if "ood" in _pools:
        return splits
    return _finish_ood(splits)"""


def file_split_code(spec) -> str:
    """The file-split access fragment of `split_file_order`, or the empty string for a dataset
    without `split_by_file` (whose access code then stays byte-identical)."""
    if not bool(spec.split_by_file):
        return ""
    order = str(spec.split_file_order or "")
    if order == "":
        return _FILE_SPLIT_INIT + _FILE_SPLIT_CODE.format(name=spec.well_dataset_name, n_train=spec.n_train,
                                       n_val=spec.n_val, n_test=spec.n_test)
    if order == "file":
        return _FILE_SPLIT_INIT + _FILE_SPLIT_FILE_ORDER_CODE.format(
            name=spec.well_dataset_name, n_train=spec.n_train, n_val=spec.n_val, n_test=spec.n_test,
            order_note=_ORDER_FILE, order_expr="np.arange(len(_pool))")
    if order == "first":
        return _FILE_SPLIT_INIT + _FILE_SPLIT_FIRST_CODE.format(name=spec.well_dataset_name, n_train=spec.n_train,
                                             n_val=spec.n_val, n_test=spec.n_test, n_ood=spec.n_ood,
                                             ordered=True)
    raise ValueError(f"{spec.problem_id}: split_file_order must be '', 'file' or 'first', got {order!r}")


# `window_file`: a prepared numpy archive replaces the_well access. Each split's windows are taken in
# the archive's order (the dataset fixes splits, display cases and chronology when it is built), so
# the sample set does not depend on AUTOSIM_INTERNAL_EVAL_SEED. Parent-only metadata (star and tile index) and
# the sibling controls archive are attached to each sample for the application scorer; the eval
# runner never writes them into the candidate's request.
WINDOW_ACCESS_TEMPLATE = '''import os
import numpy as np
def load_samples():
    """Frozen window file of {name}: the windows of each split in the file's order."""
    path = {path!r}
    controls_path = os.path.join(os.path.dirname(path), "controls.npz")
    want = [s for s in os.environ.get("AUTOSIM_INTERNAL_EVAL_SPLITS", "train,val,test,ood").split(",") if s]
    horizon = int(os.environ.get("AUTOSIM_INTERNAL_RP_HORIZON") or 0) or {horizon}
    limits = {{"train": {n_train}, "val": {n_val}, "test": {n_test}}}
    ctrl = np.load(controls_path, allow_pickle=False) if os.path.exists(controls_path) else None
    out = {{}}
    try:
        with np.load(path, allow_pickle=False) as z:
            files = set(z.files)
            for split in ("train", "val", "test"):
                if split not in want or split + "_in" not in files:
                    continue
                xin, xout = z[split + "_in"], z[split + "_out"]
                if xin.shape[1:] != ({n_in}, 1, {n_fields}) or xout.shape[2:] != (1, {n_fields}):
                    raise ValueError("{name}: unexpected window layout " + repr((xin.shape, xout.shape)))
                if horizon > xout.shape[1]:
                    raise ValueError("{name}: horizon " + str(horizon) + " exceeds the stored "
                                     + str(xout.shape[1]) + " nights")
                sc, dts = z[split + "_scalars"], z[split + "_dt"]
                star = z[split + "_star"] if split + "_star" in files else None
                tile = z[split + "_tile"] if split + "_tile" in files else None
                names = sorted(k[len(split) + 1:] for k in (ctrl.files if ctrl is not None else [])
                               if k.startswith(split + "_"))
                cdata = {{c: ctrl[split + "_" + c] for c in names}}
                n = xin.shape[0] if limits[split] <= 0 else min(limits[split], xin.shape[0])
                samples = []
                for i in range(n):
                    s = {{"data_in": np.asarray(xin[i], dtype=np.float32),
                         "data_out": np.asarray(xout[i, :horizon], dtype=np.float32),
                         "scalars": np.asarray(sc[i], dtype=np.float64).ravel(),
                         "dt": float(dts[i])}}
                    meta = {{"index": i}}
                    if star is not None:
                        meta["star"] = int(star[i])
                    if tile is not None:
                        meta["tile"] = int(tile[i])
                    s["meta"] = meta
                    if names and all(cdata[c].shape[0] == xin.shape[0] for c in names):
                        s["controls"] = {{c: np.asarray(cdata[c][i, :horizon], dtype=np.float64)
                                         for c in names}}
                    samples.append(s)
                if samples:
                    out[split] = samples
    finally:
        if ctrl is not None:
            ctrl.close()
    return out
'''


def window_path(spec) -> str:
    """The window archive of a `window_file` dataset, under its data root."""
    return os.path.join(_well_base(spec), spec.well_dataset_name, spec.window_file)


def window_access(spec) -> str:
    """Access code of a dataset that declares a frozen `window_file`."""
    return WINDOW_ACCESS_TEMPLATE.format(
        name=spec.well_dataset_name, path=window_path(spec), horizon=int(spec.rollout_horizon),
        n_train=int(spec.n_train), n_val=int(spec.n_val), n_test=int(spec.n_test),
        n_in=int(spec.n_steps_input), n_fields=len(spec.field_names))


PREDICT_ACCESS_PRELUDE = """# Problem constants baked at seed generation (predict protocol).
DATASET_ID = {pid!r}
DATA_ROOT = {root!r}  # the problem's declared data_root (hidden from candidates), "" when none
INPUT_NAMES = {inputs!r}
OUTPUT_NAMES = {outputs!r}

"""


def predict_access(spec) -> str:
    """Access code of a `predict` problem: the constants above, then the application's `access_file`.

    The file defines `load_samples()` returning `{"train": [...], "val": [...], "test": [...]}` with
    examples `{"inputs": {name: array}, "targets": {name: array}}`. It runs in the trusted evaluator
    parent, like every access code, and reads `AUTOSIM_INTERNAL_EVAL_SEED` and `AUTOSIM_INTERNAL_EVAL_SPLITS` when it draws."""
    record = spec.protocol_record()
    source = (pathlib.Path(spec.app_dir) / spec.access_file).read_text()
    return PREDICT_ACCESS_PRELUDE.format(
        pid=spec.problem_id, root=str(spec.data_root or ""),
        inputs=list(record["inputs"]), outputs=list(record["outputs"])) + source


ROLLOUT_ACCESS_PRELUDE = """# Problem constants baked at seed generation (rollout problem with an access file).
DATASET_ID = {pid!r}
DATA_ROOT = {root!r}  # the problem's declared data_root (hidden from candidates), "" when none
FIELD_NAMES = {fields!r}
STATIC_FIELD_NAMES = {static!r}
N_STEPS_INPUT = {n_in!r}
HORIZON = {horizon!r}
OOD_HORIZON = {ood!r}

"""


def rollout_access(spec) -> str:
    """Access code of a rollout problem that names an `access_file`: the constants above, then the
    file. Its `load_samples()` returns the windows of each split (`data_in`, `data_out`, `scalars`,
    `dt`, optional `static_fields` and `meta`); it reads `AUTOSIM_INTERNAL_EVAL_SPLITS`, `AUTOSIM_INTERNAL_RP_HORIZON` and
    `AUTOSIM_INTERNAL_STATIC_FIELDS` as the_well access does."""
    source = (pathlib.Path(spec.app_dir) / spec.access_file).read_text()
    return ROLLOUT_ACCESS_PRELUDE.format(
        pid=spec.problem_id, root=str(spec.data_root or ""), fields=list(spec.field_names),
        static=list(spec.static_field_names), n_in=int(spec.n_steps_input), horizon=int(spec.rollout_horizon),
        ood=int(spec.ood_horizon or 0)) + source


def well_access(spec) -> str:
    calendar = bool(spec.calendar_scalars)
    return WELL_ACCESS_TEMPLATE.format(
        well_extra=_CALENDAR_WELL_KWARGS if calendar else "",
        calendar_code=((_CALENDAR_DAYS_CODE if int(spec.calendar_step_days) > 0
                        else _CALENDAR_CODE) if calendar else ""),
        forcing_code=forcing_code(spec),
        file_split_code=file_split_code(spec),
        well_locator=well_locator(spec),
        name=spec.well_dataset_name,
        n_in=spec.n_steps_input,
        horizon=spec.rollout_horizon,
        ood_h=spec.ood_horizon or 2 * spec.rollout_horizon,
        n_train=spec.n_train,
        n_val=spec.n_val,
        n_test=spec.n_test,
        n_ood=spec.n_ood,
        static_field_names=spec.static_field_names,
        group_aware=bool(spec.group_aware_split),
    )


# A hand-written channel list per dataset can disagree with the data (a registry that says
# [density, velocity_x, velocity_y, pressure] where the HDF5 delivers [density, pressure,
# velocity_x, velocity_y] makes every candidate advect the flow with the pressure channel). This
# compares the list against the source at seed time, before a run starts.
_FIELD_TIERS = ("t0_fields", "t1_fields", "t2_fields")


def well_hdf5_field_names(spec) -> list[str] | None:
    """The channel order the_well will actually deliver, read from the source HDF5 attributes.

    `WellDataset` flattens `t0_fields`, `t1_fields`, `t2_fields` IN THAT ORDER, naming a tier-`r`
    entry once per combination of `r` spatial dims: a 2-D `velocity` in `t1_fields` becomes
    `velocity_x, velocity_y`; a `D` in `t2_fields` becomes `D_xx, D_xy, D_yx, D_yy`.

    ONLY `time_varying` fields are counted. the_well routes the rest to `constant_fields`
    (`datasets.py:508-517`), which reach `rollout()` as the separate static-field argument and are
    never prediction/scoring channels — so they must NOT appear here. MEASURED against thirteen
    the_well datasets: four carry a non-time-varying entry inside a `t*_fields` group (a `mask`,
    or material `density` + `speed_of_sound`), and counting those made this check REFUSE to seed
    all four with a correct registry.

    Returns None — no opinion, not a failure — whenever the data cannot be read here: h5py absent,
    the dataset not downloaded, or no `t*_fields`/`dimensions` attrs. So hermetic datasets
    (`rotation`), datasets with their own access code, and any the_well split that is simply not on this machine are
    unaffected; only a dataset whose HDF5 is actually reachable is checked.
    """
    try:
        import h5py
    except ImportError:  # a missing optional dep means "cannot check", never "check passed"
        return None
    root = pathlib.Path(_well_base(spec)) / spec.well_dataset_name / "data"
    # `valid` is the only split the access code ever reads (WELL_ACCESS_TEMPLATE hardcodes
    # well_split_name="valid"), so check the split that is actually consumed. Several datasets are
    # GCS-tiered and keep only `valid` on disk; fall back to any split for the rest.
    files = sorted(root.glob("valid/*.hdf5")) or sorted(root.glob("*/*.hdf5"))
    if not files:
        return None
    with h5py.File(files[0], "r") as h:
        if "dimensions" not in h:
            return None
        dims = [str(d) for d in h["dimensions"].attrs.get("spatial_dims", [])]
        names: list[str] = []
        for rank, tier in enumerate(_FIELD_TIERS):
            if tier not in h:
                continue
            for raw in h[tier].attrs.get("field_names", []):
                entry = h[tier].get(str(raw))
                # A real the_well file always carries the flag; attribute-only fixtures do not, and
                # for those "unmarked" means "an ordinary time-varying field".
                if entry is not None and not bool(entry.attrs.get("time_varying", True)):
                    continue
                suffixes = [""]
                for _ in range(rank):  # rank 0 -> [""], 1 -> [x, y], 2 -> [xx, xy, yx, yy]
                    suffixes = [s + d for s in suffixes for d in dims]
                names.extend(str(raw) + (f"_{s}" if s else "") for s in suffixes)
    return names or None


def assert_well_field_names(spec) -> list[str] | None:
    """Refuse to seed a dataset whose registry `field_names` contradict its own HDF5.

    Returns the verified list, or None when the data was not reachable (check skipped).
    """
    actual = well_hdf5_field_names(spec)
    if actual is None:
        return None
    if list(spec.field_names) != actual:
        raise ValueError(
            f"{spec.problem_id}: dataset_registry.py field_names contradict the source HDF5.\n"
            f"  registry: {list(spec.field_names)}\n"
            f"  HDF5:     {actual}\n"
            "the_well flattens t0_fields, t1_fields, t2_fields in that order, and every consumer "
            "downstream (seed fieldNames, the agent-facing description, the scorer's pressure "
            "gauge-centring, render panel labels) inherits the registry list — so a mismatch "
            "silently mislabels every channel for every candidate. Fix dataset_registry.py."
        )
    return actual


def app_metric_definitions(app) -> dict:
    """Problem-defined metrics of an application's datasets, keyed by dataset id: name, title,
    description, unit, direction, aggregate and the penalty switches of each display
    file that defines `metrics` or `penalties` (`autosim_eval/problem_metrics.py`). Recorded in the
    seed's application provenance so a reader of the run knows each metric's unit and direction.
    Empty for an application without such a file, so its seed is unchanged."""
    import dataset_registry  # noqa: PLC0415 - the live registry (tests swap it)
    from autosim_eval import problem_metrics  # noqa: PLC0415

    out = {}
    for pid in app.datasets:
        kind = getattr(dataset_registry.BUILTIN.get(pid), "metric_kind", "")
        definitions = problem_metrics.read_definitions(app.dir, kind)
        if definitions is not None:
            out[pid] = definitions
    return out


def app_default_metrics(app) -> dict:
    """The metric a viewer shows by default for each dataset of an application, keyed by dataset id:
    ``{"metric", "source"}`` (`autosim_eval/problem_metrics.py` `default_metric`). Recorded in the
    seed's application provenance; no prompt reads it. Datasets that fall back to ``valRmse`` are
    left out, so the seed of an application without metric files is unchanged. Raises ValueError for
    a `defaultMetric` that names no metric of its dataset."""
    import dataset_registry  # noqa: PLC0415 - the live registry (tests swap it)
    from autosim_eval import problem_metrics  # noqa: PLC0415

    out = {}
    for pid in app.datasets:
        kind = getattr(dataset_registry.BUILTIN.get(pid), "metric_kind", "")
        resolved = problem_metrics.default_metric(app.dir, kind, pid)
        if resolved["source"] != "valRmse":
            out[pid] = resolved
    return out


def main() -> int:
    datasets = [
        {
            "id": "rotation",
            "accessCode": (SEED / "synthetic_rotation_access.py").read_text(),
            "description": "Synthetic point-wise temporal rotation of a two-channel (re, im) field; "
            "the hermetic test dataset. Needs no the_well install or downloaded data.",
            "tags": ["synthetic", "rotation", "linear"],
            "fieldNames": ["re", "im"],
            "references": [
                {"tags": ["numerical", "reference", "rotation"],
                 "runCode": ROTATION_SRC, "notes": "exact rotation reference"},
            ],
        }
    ]

    # Reference sources follow the run's language (AUTOSIM_INTERNAL_SIM_LANG, default python).
    _ref_lang = (os.environ.get("AUTOSIM_INTERNAL_SIM_LANG") or "python").strip().lower()

    # The datasets of the application directories.
    for pid, spec in BUILTIN.items():
        protocol = spec.protocol_record()  # raises on an unknown or incomplete protocol
        if protocol is not None:
            # A `predict` problem: its own access file, its output names as the scored channels, and the
            # protocol record. Rollout datasets carry no `protocol` key, so their seed is unchanged.
            datasets.append({
                "id": pid,
                "accessCode": predict_access(spec),
                "description": spec.description(),
                "tags": spec.physics_tags,
                "fieldNames": list(protocol["outputs"]),
                "references": app_references(spec, _ref_lang) if spec.app_dir else [],
                "rubric": spec.rubric(),
                "protocol": protocol,
            })
            continue
        # Raises on a contradicted channel contract; no-ops for datasets whose HDF5 isn't here (and
        # for a problem with its own access code or access file, which reads no the_well HDF5).
        verified = None if (spec.access_code or spec.access_file) else assert_well_field_names(spec)
        if verified is not None:
            sys.stderr.write(f"[seed] {pid}: field_names verified against HDF5 "
                             f"({len(verified)} channels)\n")
        entry = {
            "id": pid,
            # Access code built by the application, else its access file, else a prepared window
            # archive, else the_well HDF5 files.
            "accessCode": (spec.access_code or (rollout_access(spec) if spec.access_file
                           else window_access(spec) if spec.window_file else well_access(spec))),
            "description": spec.description(),
            "tags": spec.physics_tags,
            "fieldNames": spec.field_names,
            "staticFieldNames": spec.static_field_names,
            "references": app_references(spec, _ref_lang) if spec.app_dir else [],
            # `<app dir>/rubrics/<id>.json`, None without one.
            "rubric": spec.rubric(),
            # Feasibility ceiling (None = unmeasured; the framework then does not clamp).
            "maxHorizon": spec.max_horizon,
        }
        # Present only when declared, so every other dataset's entry is unchanged.
        if spec.prompt_contract:
            entry["promptContract"] = spec.prompt_contract
        if spec.n_scored_fields is not None:
            entry["nScoredFields"] = int(spec.n_scored_fields)
        datasets.append(entry)

    out = {
        "comparisonCode": (SEED / "rollout_rmse.py").read_text(),
        "datasets": datasets,
        # ERA WITNESS. The dtype the access codes above decode stored fields into. It travels
        # seed file -> kb_meta.decodeDtype -> run.json's `dataDecode.seedDtype`, so a verifier can
        # CLASSIFY a reproduction mismatch as a decode-era difference instead of inferring it.
        # A seed file WITHOUT this key was generated in the float64 era (see DECODE_DTYPE above).
        "decodeDtype": DECODE_DTYPE,
    }
    # Application provenance (directory, repository, commit, working-tree state, content hash) of
    # every `AUTOSIM_APP_DIR` entry. Absent when no application is loaded, so the seed of a run without
    # one is unchanged. The seed is written into the run bundle, and run.json records its hash.
    if APPLICATIONS:
        out["applications"] = [app.provenance() for app in APPLICATIONS]
        for app, prov in zip(APPLICATIONS, out["applications"]):
            definitions = app_metric_definitions(app)
            if definitions:
                prov["metricDefinitions"] = definitions
            defaults = app_default_metrics(app)
            if defaults:
                prov["defaultMetrics"] = defaults
    json.dump(out, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
