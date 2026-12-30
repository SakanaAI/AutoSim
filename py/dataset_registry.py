"""Dataset registry of the data plane.

Every dataset comes from an application directory (`AUTOSIM_APP_DIR`, `autosim run --app`): a
directory in the application's own repository whose `problems(registry)` returns one `ProblemSpec`
per dataset (docs/applications.md). This module defines `ProblemSpec`, loads the application
directories at import time and is the registry that seed generation, the trusted evaluator,
observation tools and the media renderer read. It has no dependency on any framework package, so
`seed_kb.py` and `autosim_render` import it directly.
"""

from __future__ import annotations

import os
import pathlib
import re
from dataclasses import dataclass, field
from typing import Optional


def scoring_profile_for(dataset_id: str):
    """Dataset-declared scoring policy for ``score_splits``, or None for an unregistered id."""
    spec = BUILTIN.get(dataset_id)
    return spec.scoring_profile() if spec is not None else None


PROBLEM_PROTOCOLS = ("rollout", "predict")
_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def problem_protocol_record(spec) -> Optional[dict]:
    """Validated protocol declaration of a problem: None for `rollout`, a dict for `predict`."""
    kind = str(getattr(spec, "protocol", "rollout") or "rollout")
    if kind not in PROBLEM_PROTOCOLS:
        raise ValueError(f"{spec.problem_id}: unknown protocol {kind!r} "
                         f"(supported: {', '.join(PROBLEM_PROTOCOLS)})")
    if kind == "rollout":
        return None
    entry = str(spec.entry_function or "")
    inputs = [str(n) for n in spec.input_names]
    outputs = [str(n) for n in spec.output_names]
    problems = []
    if not _IDENTIFIER.match(entry) or entry in ("fit", "parameters", "rollout"):
        problems.append(f"entry_function {entry!r} is not a usable function name")
    for label, names in (("input_names", inputs), ("output_names", outputs)):
        if not names:
            problems.append(f"{label} is empty")
        elif len(set(names)) != len(names) or not all(_IDENTIFIER.match(n) for n in names):
            problems.append(f"{label} {names} must be distinct identifiers")
    if not spec.access_file:
        problems.append("access_file is empty")
    refit = [str(n) for n in getattr(spec, "refit_splits", []) or []]
    if refit and (len(set(refit)) != len(refit) or not all(_IDENTIFIER.match(n) for n in refit)
                  or set(refit) & {"train", "val", "test", "ood"}):
        problems.append(f"refit_splits {refit} must be distinct identifiers other than train, val, test, ood")
    scoring = {str(k): [str(n) for n in v] for k, v in (getattr(spec, "refit_scoring", {}) or {}).items()}
    reserved = {"train", "test", "ood", "param", "on"}
    for k, held in scoring.items():
        if k not in refit:
            problems.append(f"refit_scoring key {k!r} is not one of refit_splits")
        if (not held or len(set(held)) != len(held) or not all(_IDENTIFIER.match(n) for n in held)
                or set(held) & reserved):
            problems.append(f"refit_scoring[{k!r}] {held} must be distinct identifiers other than "
                            "train, test, ood, param, on")
    extras = {str(k): str(v) for k, v in (getattr(spec, "extra_outputs", {}) or {}).items()}
    for name, like in extras.items():
        if not _IDENTIFIER.match(name) or name in inputs or name in outputs:
            problems.append(f"extra output {name!r} must be an identifier distinct from the inputs and outputs")
        if like not in outputs:
            problems.append(f"extra output {name!r} names {like!r}, which is not an output")
    if problems:
        raise ValueError(f"{spec.problem_id}: incomplete predict protocol: {'; '.join(problems)}")
    record = {"kind": "predict", "entry": entry, "inputs": inputs, "outputs": outputs}
    if extras:
        record["extraOutputs"] = extras
    if refit:
        record["refitSplits"] = refit
    if scoring:
        record["refitScoring"] = scoring
    return record


def protocol_of(dataset_id: str) -> str:
    """The protocol name of a registered dataset (`rollout` for an unknown id)."""
    spec = BUILTIN.get(str(dataset_id))
    return str(getattr(spec, "protocol", "rollout") or "rollout") if spec is not None else "rollout"


@dataclass
class ProblemSpec:
    problem_id: str
    # Name of the dataset's directory under the data root, `<data_root>/<well_dataset_name>/`;
    # empty means the problem id.
    well_dataset_name: str = ""
    # Load through `WellDataset(path=...)` instead of `well_base_path=`/`well_dataset_name=`.
    # REQUIRED for any dataset we generated ourselves: the named entry point asserts the name
    # against the_well's hardcoded allowlist of its 23 PUBLISHED datasets, so a bespoke dataset is
    # rejected BY NAME, not by format, however conformant its HDF5 is. `path=` skips that assertion
    # and resolves the identical `<base>/<name>/data/<split>` directory. Default False keeps every
    # published dataset's baked access code byte-identical.
    well_access_by_path: bool = False
    # Partition RECORDINGS across train/val/test before drawing windows, so no trajectory is ever
    # split across two splits.
    #
    # Default False is NOT a judgement that the ungrouped draw is correct — it is not. The standard
    # draw shuffles ALL windows into one pool, and a 150-frame trajectory yields ~129 OVERLAPPING
    # windows at H=16, so the same trajectory reaches train, val and test. Those windows are not
    # independent samples of one another, so every dataset here carries that latent leakage. It is
    # left ON PURPOSE: changing the draw unconditionally would move every recorded dataset's windows
    # and break comparability against the entire existing corpus, which is a deliberate era boundary
    # to be priced, not a side effect to slip in. Flagged for a future decision.
    #
    # Turn it ON where trajectories are INDEPENDENT PHYSICAL CAPTURES rather than i.i.d. solver runs
    # and the evaluation contract forbids sharing one across splits — plume_ds's smoke plumes.
    group_aware_split: bool = False
    # Assign windows to splits by FILE NAME. The split directory holds `train.hdf5`, `val.hdf5` and
    # `test.hdf5`, and each split draws windows only from its own file, so the staging tool decides
    # the membership of every split (a single observed record cut into time periods, recordings
    # assigned by a declared rule). Off (default) keeps the shared random draw.
    split_by_file: bool = False
    # Order of the windows inside each file of a file split:
    #   ""       a seeded permutation of every window of the file (default);
    #   "file"   file order, every window, so the first validation windows (the retained display
    #            cases) are the ones the staging tool wrote first;
    #   "first"  file order, only the FIRST window of each trajectory (one trajectory, one sample),
    #            and an optional `ood.hdf5` in the split directory becomes the OOD split at the split
    #            horizon (`ood_horizon` must then equal `rollout_horizon`).
    split_file_order: str = ""
    # Append the calendar date of each window's LAST INPUT frame to `scalars`. With
    # `calendar_step_days == 0` the file's time axis is in months since 1970-01 (absolute, read
    # with `normalize_time_grid=False`) and the year and month are appended. For monthly data with a
    # seasonal cycle, the calendar month is information a model needs and the_well's normalized
    # per-window time grid does not carry it.
    calendar_scalars: bool = False
    # Time step of a day-based calendar. 0 (default) keeps the monthly calendar above. A positive
    # value N declares that the file's time axis is in days since 1970-01-01 with a fixed step of N
    # days (7 for weekly data). `calendar_scalars` then appends the calendar year and the day of
    # year (1 to 366) of the last input frame, and clip labels are dates N days apart.
    calendar_step_days: int = 0
    # Exogenous forcing: observed drivers that a candidate receives for the input window AND for
    # the whole forecast horizon, and that are never predicted or scored. Empty (default) = off.
    # The staging tool writes the forcing as TIME-VARYING SCALARS in the the_well `scalars` group
    # (never as field channels). With `forcing_substeps = S` and V names, the file holds S * V
    # time-varying scalars, each of shape [n_trajectories, time], named and ordered
    # `<name>_sub<j>` for j in 0..S-1 (outer) and name in `forcing_scalar_names` (inner). Substep j
    # of a state step is the j-th forcing sample inside that step (for example day j of a week).
    # The access code appends the block to each window's `scalars` after the constant and calendar
    # scalars: shape [n_steps_input + n_steps_output, S, V], flattened in C order.
    # `scalar_names` lists only the constant and calendar scalars; the forcing entries follow them.
    forcing_scalar_names: list[str] = field(default_factory=list)
    # One unit string per forcing name, shown to the agent in the access code. Empty = unstated.
    forcing_scalar_units: list[str] = field(default_factory=list)
    forcing_substeps: int = 1
    # Frozen window file. A non-empty name (relative to `<data root>/<well_dataset_name>/`) makes the
    # seed emit a loader for a prepared numpy archive instead of the_well HDF5 access
    # (`seed_kb.WINDOW_ACCESS_TEMPLATE`). The archive holds `<split>_in`, `<split>_out`,
    # `<split>_scalars`, `<split>_dt` per split (train, val, test) in the sample order the dataset
    # fixes; optional `<split>_star`, `<split>_tile` and a sibling `controls.npz`
    # (`<split>_<control>` channel-0 forecasts) become parent-only sample metadata (`meta`,
    # `controls`) for a metric hook and never reach the candidate. Empty (default) = the_well access.
    window_file: str = ""
    # Render policy: when non-empty, cells whose truth is exactly zero in every channel for the
    # whole clip are drawn in a neutral colour and named with this label in the clip (for example
    # "land"). Predict with `exclude_static_zero_cells`, which removes the same cells from the RMSE.
    render_zero_region_label: str = ""
    # Render policy: a non-empty dict declares that the field is ONE profile repeated over the first
    # spatial axis (a one-dimensional state staged as [time, ny, nx, channel] with ny identical
    # rows). Clips then draw the row-mean profile as lines against the second spatial axis in place
    # of the image panels. Keys: `x0`, `dx` (coordinate of column i is x0 + dx * i), `xlabel`,
    # `ylabel`, `ylim` (fixed [lo, hi] for the whole clip), `unit` (of the field, for the RMSE
    # readout), `lead_unit` (name of one step, for example "week"), and optionally `level` with
    # `level_label` (a horizontal reference line; the most seaward downward crossing of each
    # profile is marked on it). Empty (default) = image panels, unchanged.
    render_profile: dict = field(default_factory=dict)
    # Domain metric hook of an application dataset: `<app_dir>/metrics/<metric_kind>.py` (run by the
    # trusted eval parent on the validation rollouts) and its display file `<metric_kind>.json`
    # (`autosim_eval/metric_hooks.py` defines the contract). "" (default) = none. The values never
    # reach the gate or admission; the hook's `objective`, when defined, is the selection score of
    # the dataset, and an `apply_score` function may replace the split scores.
    metric_kind: str = ""
    # Options merged into the hook profile (`metric_profile()`), for example the name of a
    # sub-objective or a controls file. A key that reuses a profile key is refused at load time.
    metric_options: dict = field(default_factory=dict)
    # Renderer of an application dataset: `<app_dir>/render/<render_kind>.py`, whose `residual_panel`
    # draws the agent-facing residual card (`autosim_render/candidate_panel.py`). "" (default) = the
    # generic card.
    render_kind: str = ""
    # Retained validation cases: leading-scalar prefixes (for example `[[2006, 9], [2006, 184]]`, a
    # calendar year and day of year). The evaluator retains, for the residual card and the viewer, the
    # first validation sample matching each prefix in this order instead of the first samples of the
    # split (`autosim_eval/rollout_artifact.py`). Empty (default) = the first samples.
    retained_cases: list = field(default_factory=list)
    # Reader's name of an application dataset in run views (`autosim viz export`), recorded in the
    # seed's application provenance. "" = the id.
    display_name: str = ""
    # Complete access code built by the application in `problems()` (for example from its own
    # template with the dataset's constants filled in). Non-empty: the seed uses it verbatim in place
    # of `access_file`, `window_file` and the_well access. "" (default) = those.
    access_code: str = ""
    # Agent-facing description built by the application in `problems()`. None (default) =
    # `<app_dir>/descriptions/<problem_id>.md`.
    description_text: Optional[str] = None
    # Interface contract stated verbatim in the modification prompt, after the goal and directives
    # and before the rubric: Markdown with its own heading, for facts about the data layout that
    # every program must respect (for example the order and meaning of the staged spatial axes).
    # Shown to the agent, since it describes the data, not the task. "" (default) = none.
    prompt_contract: str = ""
    # Root of the_well-layout data for this dataset: `<data_root>/<well_dataset_name>/data/valid`.
    # None (default) = no data location (an empty root). An application may stage its data elsewhere;
    # the eval and agent sandboxes hide every declared root.
    data_root: Optional[str] = None
    # The application directory that registered this dataset (set by `load_application`). Its
    # `descriptions/`, `rubrics/`, `references/`, `metrics/` and `render/` serve this dataset.
    app_dir: str = ""
    physics_tags: list[str] = field(default_factory=list)
    field_names: list[str] = field(default_factory=list)
    # Ordered, time-independent spatial context channels. These are inputs to a
    # conditioned rollout, never dynamic prediction/scoring channels.
    static_field_names: list[str] = field(default_factory=list)
    # The scored channels: every metric scores only the first N channels of `field_names`
    # (for example u and v of a (u, v, p) dataset, with p an input that is autoregressed but never
    # scored). None scores every channel.
    n_scored_fields: Optional[int] = None
    scalar_names: list[str] = field(default_factory=list)
    n_steps_input: int = 6     # longer window -> better time-derivative estimation
    rollout_horizon: int = 16  # val/selection horizon; 4 was too short (persistence wins)
    n_train: int = 8     # feedback / fittable split (model may fit on it)
    n_val: int = 8       # selection / admission split
    n_test: int = 8      # in-distribution held-out report
    n_ood: int = 4       # out-of-distribution: longer-horizon generalization
    ood_horizon: int = 0  # 0 => 2x rollout_horizon (set in well_access)
    # Feasibility ceiling: the longest rollout this dataset's trajectories can supply,
    # = (frames per trajectory) - n_steps_input. `None` = UNMEASURED, not "unbounded" — the
    # framework simply won't clamp, and an over-long request fails loudly inside WellDataset.
    # MEASURE before running a horizon curriculum on a dataset (open the HDF5; the_well
    # trajectories can be far shorter than a requested terminal horizon).
    max_horizon: Optional[int] = None
    # Cells whose TRUTH is identically zero at every step of the scored window are not a physics
    # target on this dataset, and scoring them dilutes every error by the size of the dead region.
    # Declared per dataset because "always exactly zero" means "inside a solid scatterer" on the
    # acoustic sets and "a quiescent but live fluid cell" almost everywhere else — the scorer must
    # not guess. Default False keeps every other dataset's `valRmse` byte-identical.
    exclude_static_zero_cells: bool = False
    # Exact identities this dataset's own channels satisfy — the manifold an emitted state should lie
    # on. Declared here (never inferred, never hard-coded into the scorer for one dataset) because
    # only the dataset knows which of its channels are DERIVABLE from the others. Three kinds:
    #   {"kind": "linear",   "terms": [[channel, coeff], ...]}          Sum(c_i * ch_i) == 0
    #   {"kind": "gradient", "terms": [[channel, coeff, axis|None]]}    Sum(c_i * d_axis ch_i) == 0
    #   {"kind": "stokes",   "velocity": [u, v], "tensor": [[..],[..]]} u == (-Lap)^-1 P[div D]
    # Every gradient identity must be homogeneous in derivative order (one derivative per term), so
    # the physical grid spacing cancels — the rollout contract does not carry it.
    constraint_identities: list = field(default_factory=list)
    # Evaluation protocol of the problem, fixed at setup (see `PROBLEM_PROTOCOLS`).
    #   "rollout" (default): the candidate's `rollout(initial_window, scalars, dt, n_steps)` continues
    #             a trajectory; the fields above describe that trajectory.
    #   "predict":  examples of input and target arrays without a time axis, `dt`, initial window or
    #             step count. The candidate defines `entry_function` (default `predict`, called with
    #             the inputs of a batch, returning the outputs) and optionally `fit(train)`.
    #             `input_names` and `output_names` name the arrays of every example; `access_file`
    #             (relative to the application directory) is the trusted loader whose `load_samples()`
    #             returns `{"train": [...], "val": [...], "test": [...]}`, each example
    #             `{"inputs": {name: array}, "targets": {name: array}}`.
    # A `rollout` problem may also name an `access_file`: its `load_samples()` returns the windows of
    # each split, `{"train": [...], "val": [...], "test": [...][, "ood": [...]]}`, each window
    # `{"data_in", "data_out", "scalars", "dt"[, "static_fields"][, "meta"]}`, and replaces the_well
    # and window-archive access (`autosim problem new` writes such a file for a rollout problem).
    protocol: str = "rollout"
    entry_function: str = "predict"
    input_names: list[str] = field(default_factory=list)
    output_names: list[str] = field(default_factory=list)
    access_file: str = ""
    # `predict` only: extra training splits of the access code (for example an earlier and a later
    # period) on which an admitted program is fitted once each, so its fitted parameters can be
    # compared across them (refit mode of `autosim_eval/predict_eval.py`). Empty: no refits.
    refit_splits: list[str] = field(default_factory=list)
    # `predict` only: held-out splits of the access code on which a refit is also scored, per refit split
    # (for example {"train_p1": ["val_p2"], "train_p2": ["val_p1"]}: each period's fit scored on the
    # other period's validation examples). The refit child receives their inputs only.
    refit_scoring: dict = field(default_factory=dict)
    # `predict` only: unscored outputs the entry function also returns, each with the per-example shape of
    # a declared target (for example {"y_sd": "y"} for a predictive standard deviation). RMSE ignores
    # them; problem and goal metrics read them. With extra outputs the entry function returns a dict.
    extra_outputs: dict = field(default_factory=dict)
    # Rollout channels named p or pressure. Retain the spatial mean when it has physical meaning.
    pressure_mode: str = "gauge"

    def protocol_record(self) -> Optional[dict]:
        """The protocol as the seed and the knowledge base record it, or None for `rollout`.

        Validates the declaration and raises ValueError on an unknown protocol or an incomplete
        `predict` declaration, so a problem never runs under a protocol it did not declare."""
        return problem_protocol_record(self)

    def __post_init__(self) -> None:
        if not self.well_dataset_name:
            self.well_dataset_name = self.problem_id
        if self.pressure_mode not in ("gauge", "absolute"):
            raise ValueError(f"{self.problem_id}: pressure_mode must be 'gauge' or 'absolute', got {self.pressure_mode!r}")
        n = self.n_scored_fields
        if n is not None and (n < 1 or (self.field_names and n > len(self.field_names))):
            raise ValueError(f"{self.problem_id}: n_scored_fields must be between 1 and the number of field_names "
                             f"({len(self.field_names)}), got {n}")

    def well_base(self) -> str:
        """The the_well root this dataset is read from (`data_root`, else "": no data location)."""
        return self.data_root or ""

    def description(self) -> Optional[str]:
        """`description_text`, else `<app_dir>/descriptions/<id>.md`, else None."""
        if self.description_text is not None:
            return self.description_text
        if not self.app_dir:
            return None
        path = pathlib.Path(self.app_dir) / "descriptions" / f"{self.problem_id}.md"
        return path.read_text() if path.exists() else None

    def rubric(self) -> Optional[dict]:
        """The application rubric (`<app_dir>/rubrics/<id>.json`), or None."""
        if not self.app_dir:
            return None
        path = pathlib.Path(self.app_dir) / "rubrics" / f"{self.problem_id}.json"
        if not path.exists():
            return None
        import json  # noqa: PLC0415 - only applications carry rubric files

        raw = json.loads(path.read_text())
        if not isinstance(raw, dict):
            raise ValueError(f"{path}: a rubric file holds one JSON object")
        unknown = set(raw) - {"components", "cheatSignatures", "notes"}
        if unknown:
            raise ValueError(f"{path}: unknown rubric keys {sorted(unknown)}")
        return {
            "components": [str(c) for c in raw.get("components", [])],
            "cheatSignatures": [str(c) for c in raw.get("cheatSignatures", [])],
            "notes": str(raw.get("notes", "")),
        }

    def metric_profile(self) -> Optional[dict]:
        """The profile handed to the dataset's metric hook, or None without `metric_kind`.

        Paths are resolved here, in the trusted process, so the hook never needs the registry."""
        if not self.metric_kind:
            return None
        root = os.path.join(self.well_base(), self.well_dataset_name)
        data_dir = os.path.join(root, "data", "valid")
        profile = {
            "kind": self.metric_kind,
            "datasetId": self.problem_id,
            "appDir": self.app_dir,
            "datasetRoot": root,
            "dataDir": data_dir,
            "trainFile": os.path.join(data_dir, "train.hdf5"),
        }
        clash = sorted(set(self.metric_options) & (set(profile) | {"nScoredFields"}))
        if clash:
            raise ValueError(f"{self.problem_id}: metric_options reuse profile keys {clash}")
        profile.update(self.metric_options)
        return profile

    def scoring_profile(self) -> dict:
        """Dataset-declared scoring policy handed to the comparison harness's ``score_splits``.

        A dict rather than kwargs so a seed-baked harness that predates a policy simply never reads
        the key. Consumers must treat an absent key as "off"."""
        profile = {
            "excludeStaticZeroCells": bool(self.exclude_static_zero_cells),
            "constraintIdentities": [dict(i) for i in self.constraint_identities],
        }
        if self.pressure_mode != "gauge":
            profile["pressureMode"] = self.pressure_mode
        # Present only when declared, so every other dataset's profile is unchanged. The harness
        # ignores it; the eval runner reads it (`autosim_eval/metric_hooks.py`).
        hook = self.metric_profile()
        if hook is not None:
            profile["metricHook"] = hook
        if self.app_dir:
            # Retained case curves of an application dataset cover the scored channels and cells,
            # as the scorer does (`autosim_eval/rollout_artifact.py`).
            profile["scopedCaseCurves"] = True
        if self.retained_cases:
            profile["retainedCases"] = [list(p) for p in self.retained_cases]
        return profile


# The registry: every dataset of the application directories loaded below, keyed by id.
BUILTIN: dict[str, ProblemSpec] = {}


# ---------------------------------------------------------------------------
# Application directories (`AUTOSIM_APP_DIR`).
#
# An application keeps its datasets outside this repository: a directory inside the application's
# own repository that this module loads at import time into `BUILTIN`, so every consumer of the
# registry (seed generation, the eval parent, observation tools, the media renderer) sees the
# application's datasets without a change of this repository. Layout (docs/applications.md):
#
#   <app dir>/__init__.py            NAME (str) and problems(registry) -> iterable of ProblemSpec
#   <app dir>/descriptions/<id>.md   agent-facing description
#   <app dir>/rubrics/<id>.json      rubric {components, cheatSignatures, notes}
#   <app dir>/references/<id>.py|jl  optional reference sources (the seed's `references` channel);
#                                    `references/manifest.json` lists several per dataset
#   <app dir>/metrics/<kind>.py|json optional metric hook named by `ProblemSpec.metric_kind`
#   <app dir>/render/<kind>.py       optional media renderer named by `ProblemSpec.render_kind`
#
# The directory holds code and text, never data. The data stay under the dataset's data root,
# which the eval and agent sandboxes hide like every other dataset root. With the variable unset
# nothing below runs and the registry is empty.

APP_DIR_ENV = "AUTOSIM_APP_DIR"

def _git(directory: str, *args: str) -> Optional[str]:
    import subprocess  # noqa: PLC0415

    try:
        out = subprocess.run(["git", "-C", directory, *args], capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


@dataclass
class Application:
    """One loaded application directory."""

    name: str
    dir: str
    module: object
    datasets: list[str] = field(default_factory=list)

    def repository(self) -> Optional[str]:
        """Top level of the Git repository holding the directory, or None outside Git."""
        return _git(self.dir, "rev-parse", "--show-toplevel") or None

    def data_roots(self) -> list[str]:
        """The declared data roots of this application's datasets (`data_root`), in order."""
        roots: list[str] = []
        for pid in self.datasets:
            spec = BUILTIN.get(pid)
            root = getattr(spec, "data_root", None) if spec is not None else None
            if root and root not in roots:
                roots.append(str(root))
        return roots

    def dataset_roots(self) -> dict:
        """The resolved data location of each dataset, `<data root>/<well_dataset_name>`,
        so the record names where the data came from even when no `data_root` is declared."""
        out: dict = {}
        for pid in self.datasets:
            spec = BUILTIN.get(pid)
            if spec is not None:
                out[pid] = os.path.join(spec.well_base(), spec.well_dataset_name)
        return out

    def provenance(self) -> dict:
        """The application as the seed records it: directory, datasets, their declared data roots,
        resolved data locations and display names. `run.json` records the Git state and the content
        hash of the directory at run time (`src/config/application.ts`)."""
        return {
            "name": self.name,
            "dir": self.dir,
            "datasets": list(self.datasets),
            "dataRoots": self.data_roots(),
            "datasetRoots": self.dataset_roots(),
            "displayNames": {pid: BUILTIN[pid].display_name for pid in self.datasets
                             if pid in BUILTIN and getattr(BUILTIN[pid], "display_name", "")},
        }


APPLICATIONS: list[Application] = []


def application_dirs(value: Optional[str] = None) -> list[str]:
    """The application directories named by `AUTOSIM_APP_DIR` (os.pathsep-separated), resolved."""
    raw = os.environ.get(APP_DIR_ENV, "") if value is None else value
    out: list[str] = []
    for p in raw.split(os.pathsep):
        if p.strip():
            resolved = str(pathlib.Path(p.strip()).expanduser().resolve())
            if resolved not in out:
                out.append(resolved)
    return out


def load_application(path: str, registry: Optional[dict] = None) -> Application:
    """Import one application directory and return it with its ProblemSpecs registered.

    Refuses loudly (ValueError) on a missing directory, a missing `NAME` or `problems`, a value that
    is not a ProblemSpec, metric options that reuse a profile key, both `access_code` and
    `access_file`, or an id that already exists: an application never shadows another
    application's dataset."""
    import hashlib  # noqa: PLC0415
    import importlib.util  # noqa: PLC0415
    import sys  # noqa: PLC0415

    target = BUILTIN if registry is None else registry
    root = pathlib.Path(path).expanduser().resolve()
    init = root / "__init__.py"
    if not init.is_file():
        raise ValueError(f"{APP_DIR_ENV}: {root} is not an application directory (no __init__.py)")
    modname = "autosim_app_" + hashlib.sha1(str(root).encode()).hexdigest()[:12]
    spec = importlib.util.spec_from_file_location(modname, init, submodule_search_locations=[str(root)])
    if spec is None or spec.loader is None:
        raise ValueError(f"{APP_DIR_ENV}: cannot import {init}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[modname] = module
    spec.loader.exec_module(module)
    name = getattr(module, "NAME", None)
    problems = getattr(module, "problems", None)
    if not isinstance(name, str) or not name or not callable(problems):
        raise ValueError(f"{APP_DIR_ENV}: {init} must define NAME (str) and problems(registry)")
    app = Application(name=name, dir=str(root), module=module)
    this = sys.modules[__name__]
    added: dict[str, ProblemSpec] = {}
    for problem in problems(this):
        if not isinstance(problem, ProblemSpec):
            raise ValueError(f"application {name}: problems() returned {type(problem).__name__}, "
                             "expected registry.ProblemSpec")
        pid = problem.problem_id
        if pid in target or pid in added:
            raise ValueError(f"application {name}: dataset id {pid!r} is already registered")
        if not problem.app_dir:
            problem.app_dir = str(root)
        problem.metric_profile()  # refuses metric options that reuse a profile key
        if problem.access_code and problem.access_file:
            raise ValueError(f"application {name}: {pid}: set access_code or access_file, not both")
        if problem.protocol_record() is not None or problem.access_file:  # refuses an unknown protocol
            access = root / problem.access_file
            if not access.is_file():
                raise ValueError(f"application {name}: {pid}: access_file {problem.access_file!r} "
                                 f"is not a file of {root}")
        added[pid] = problem
    if not added:
        raise ValueError(f"application {name}: problems() registered no dataset")
    target.update(added)
    app.datasets.extend(added)
    return app


def load_applications(value: Optional[str] = None, registry: Optional[dict] = None) -> list[Application]:
    """Load every directory of `AUTOSIM_APP_DIR` (or `value`) into the registry, in order."""
    return [load_application(p, registry) for p in application_dirs(value)]


def application_for(dataset_id: str) -> Optional[Application]:
    """The loaded application that registered `dataset_id`, or None."""
    for app in APPLICATIONS:
        if dataset_id in app.datasets:
            return app
    return None


def application_sandbox_roots() -> list[str]:
    """Paths hidden from candidate programs and agents on behalf of the loaded applications: each
    application directory, the Git repository that holds it (an application repository may keep
    Git-ignored raw data beside its code), and every data root its datasets declare."""
    roots: list[str] = []
    for app in APPLICATIONS:
        for r in [app.dir, app.repository(), *app.data_roots()]:
            if r and r not in roots:
                roots.append(r)
    return roots


APPLICATIONS.extend(load_applications())
