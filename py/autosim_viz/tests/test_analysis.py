"""Tests for dataset-agnostic analysis helpers (autosim_viz.analysis)."""

from __future__ import annotations

import numpy as np
import pytest

from autosim_viz import analysis as aa
from autosim_viz.config import load_catalog
from autosim_viz.run import open_run

from fixtures import make_explanation_run, make_notebook_run, make_paper_run


@pytest.mark.parametrize("maker", [make_paper_run, make_notebook_run, make_explanation_run])
def test_analysis_helpers_render_across_run_generations(tmp_path, maker):
    root = maker(tmp_path / "run")
    run = open_run(root, key="wave", label="Wave run")
    best = run.best()
    assert best is not None
    other = aa.default_compare_id(run, best)

    assert aa.hero_header(run) is not None
    assert aa.mechanism_impact_summary(run)
    fig, order, curve = aa.lineage_nav_tree_figure(run, selected_a=best, selected_b=other, click_target="a")
    assert fig is not None and len(order) == len(run.ordered) and curve == len(fig.data) - 1
    assert aa.selection_status_strip(run, best, other) is not None
    assert aa.unified_agreement_view(run, best, other) is not None
    assert aa.comparison_banner(run, best, other) is not None
    df, key_map = aa.comparison_metrics_data(run, best, other, include_all=False)
    assert not df.empty and len(key_map) == len(df)
    y_key = next(iter(key_map.values()))
    assert aa.all_versions_metric_plot(run, "iteration", y_key, selected_a=best, selected_b=other) is not None
    assert aa.all_versions_metric_plot(run, "programLines", y_key, selected_a=best, selected_b=other) is not None
    assert aa.comparison_equations_view(run, best, other) is not None
    for mode in ("equations", "by_term", "file"):
        assert aa.equations_and_mapping_view(run, best, mode=mode) is not None
    for style in ("side-by-side", "unified"):
        assert aa.code_and_diff_view(run, best, other, style=style) is not None


def test_dataset_description_override_and_cleaning(tmp_path):
    root = make_explanation_run(tmp_path / "run")
    (tmp_path / "runs.toml").write_text(
        '[[run]]\nkey = "wave"\nlabel = "Wave"\npath = "run"\n'
        'dataset_description = "Observed 1D damped oscillation trajectories over 8 steps."\n'
    )
    catalog = load_catalog(tmp_path / "runs.toml")
    entry = catalog.entry("wave")
    assert entry.dataset_description == "Observed 1D damped oscillation trajectories over 8 steps."
    run = catalog.reload("wave")
    top, _ = aa._dataset_description(run, override=entry.dataset_description)
    assert top == "Observed 1D damped oscillation trajectories over 8 steps."

    # Post-hoc confidence wording is stripped when deriving from dataset prose
    cleaned = aa._clean_prose_sentences(
        "With very high confidence, this is a 2D reaction-diffusion grid over [-1,1]^2. "
        "s001 achieves RMSE 0.03."
    )
    assert "With very high confidence" not in cleaned
    assert "s001" not in cleaned
    assert "reaction-diffusion" in cleaned


def test_case_identity_and_missing_cases(tmp_path):
    from autosim_viz import components as av
    from autosim_viz.run import Clip

    run = open_run(make_explanation_run(tmp_path / "run"), key="wave", label="Wave")
    a, b = "wave-s003", "wave-s002"
    va, vb = run.versions[a], run.versions[b]
    # KB media clips: the id comes from the file name, the label was made by the loader.
    assert va.clips[0].case_id == "case-0" and va.clips[0].generated_label
    assert aa.case_key(va.clips[0]) == "case-0"
    # A recorded label of the same id matches a loader-made one; two recorded labels must agree.
    assert aa.same_case("case-0", "case-0|Validation sample 1")
    assert not aa.same_case("case-0|first", "case-0|second")
    assert not aa.same_case("case-0", "case-1") and not aa.same_case("label|x", "case-0")

    # Same case on both sides: one option, the same choices after a swap.
    assert list(aa.case_choices(run, a, b).values()) == ["case-0"]
    assert list(aa.case_choices(run, b, a).values()) == ["case-0"]

    # B records another case only: both cases are offered, each marked, and never substituted.
    other = va.clips[0].video.parent / "case-1.mp4"
    other.write_bytes(b"\x00")
    vb.clips = [Clip(label="Validation trajectory 2", video=other, case_id="case-1", generated_label=True)]
    choices = aa.case_choices(run, a, b)
    assert list(choices.values()) == ["case-0", "case-1"]
    assert any("only Model A" in label for label in choices) and any("only Model B" in label for label in choices)
    assert aa.clip_for_case(vb, "case-0") is None and aa.clip_for_case(va, "case-1") is None
    assert set(aa.case_choices(run, b, a).values()) == set(choices.values())
    assert aa.unified_agreement_view(run, a, b, case="case-1") is not None

    # The player keeps a missing side as a placeholder, and needs at least one clip file.
    assert av.synced_clips_page([("Model A", None)]) is None
    assert av.synced_clips_page([("Model A", va.clips[0].video), ("Model B", None)], "case", state_key="k") is not None


def test_clip_state_key_is_swap_stable_and_scoped(tmp_path):
    run = open_run(make_explanation_run(tmp_path / "run"), key="wave-run-key", label="Wave")
    other_run = open_run(make_explanation_run(tmp_path / "other"), key="wave-run-key", label="Wave")
    key = aa.clip_state_key(run, "wave-s003", "wave-s002", "case-0")
    assert key == aa.clip_state_key(run, "wave-s002", "wave-s003", "case-0")  # swap A <-> B
    assert key == aa.clip_state_key(run, "wave-s003", "wave-s001", "case-0")  # another candidate, same case
    assert key != aa.clip_state_key(run, "wave-s003", "wave-s002", "case-1")  # another case
    assert key != aa.clip_state_key(other_run, "wave-s003", "wave-s002", "case-0")  # another run directory
    run.versions["wave-s001"].dataset = "another_dataset"
    assert key != aa.clip_state_key(run, "wave-s003", "wave-s001", "case-0")  # another dataset
    recorded = run.versions["wave-s002"].clips[0]
    recorded.label = "Recorded trajectory"
    recorded.generated_label = False
    generated_key = aa.clip_state_key(run, "wave-s003", "wave-s002", "case-0")
    assert generated_key == aa.clip_state_key(run, "wave-s002", "wave-s003", aa.case_key(recorded))
    # No run key, dataset or path is written into the browser's storage.
    digest = key.split(":", 1)[1]
    assert key.startswith("autosim-clip-time:") and all(ch in "0123456789abcdef" for ch in digest)


def test_term_counts_and_evidence_note_share_the_term_table(tmp_path):
    import shutil
    from pathlib import Path

    from autosim_viz import mapping as am

    root = make_paper_run(tmp_path / "run")
    shutil.copytree(Path(__file__).resolve().parent / "data" / "analysis-content", root / am.CONTENT_DIR)
    run = open_run(root, key="wave", label="Wave")
    _, rows = am.comparison_rows(run, ["wave-s002", "wave-s001"])
    terms = aa.term_comparison(run, "wave-s002", "wave-s001")
    assert not terms["unmapped"] and len(terms["changed"]) + len(terms["same"]) == len(rows)
    assert terms["added"] + terms["removed"] + terms["modified"] == len(terms["changed"]) > 0
    note = aa.comparison_evidence_note(run, "wave-s002", "wave-s001")
    assert f"{len(terms['changed'])} of {len(rows)} mapped terms changed" in note
    assert "A direct parent/child step." in note and "require a matched experiment" in note
    banner = aa.comparison_banner(run, "wave-s002", "wave-s001").text
    assert aa.TERM_COMPARISON_ANCHOR in banner and aa.objective_context(run) in banner
    equations = aa.comparison_equations_view(run, "wave-s002", "wave-s001").text
    assert aa.TERM_COMPARISON_ANCHOR in equations
    assert "Source &amp; Diff" in equations or "Source & Diff" in equations

    # Swapping keeps the counts (added and removed trade places) and the direction of the score sentence.
    swapped = aa.term_comparison(run, "wave-s001", "wave-s002")
    assert len(swapped["changed"]) == len(terms["changed"])
    assert (swapped["added"], swapped["removed"]) == (terms["removed"], terms["added"])

    # A model without a mapping: no count is made up, and no term is called added.
    missing = aa.term_comparison(run, "wave-s003", "wave-s001")
    assert missing["unmapped"] == ["wave-s003"] and not missing["changed"]
    note = aa.comparison_evidence_note(run, "wave-s003", "wave-s001")
    assert "requires a mapping" in note and "multiple search steps or branches" in note
    assert "Added in A" not in aa.comparison_equations_view(run, "wave-s003", "wave-s001").text


def test_missing_held_out_result_is_stated(tmp_path, monkeypatch):
    run = open_run(make_explanation_run(tmp_path / "run"), key="wave", label="Wave")
    real_metric, real_keys = run.metric, run.metric_keys
    monkeypatch.setattr(run, "metric", lambda vid, key: 0.25 if (key == "testRmse" and vid == "wave-s003") else (None if key == "testRmse" else real_metric(vid, key)))
    monkeypatch.setattr(run, "metric_keys", lambda min_versions=2: [*real_keys(min_versions=min_versions), "testRmse"])
    df, key_map = aa.comparison_metrics_data(run, "wave-s003", "wave-s002")
    row = df[df["Metric"] == "Held-out test RMSE"].iloc[0]
    label_a, label_b = run.versions["wave-s003"].label, run.versions["wave-s002"].label
    assert row[f"A ({label_a})"] == "0.25" and row[f"B ({label_b})"] == aa.NO_RESULT and row["Change B→A"] == "—"
    assert key_map["Held-out test RMSE"] == "testRmse"
    assert "Held-out test RMSE is reported separately" in aa.objective_context(run)


def test_rollouts_npz_viewer_2d_and_1d(tmp_path):
    root = make_explanation_run(tmp_path / "run")
    (root / "rollouts").mkdir()
    run = open_run(root, key="wave", label="Wave")
    vid_a, vid_b = "wave-s003", "wave-s002"
    rng = np.random.default_rng(0)

    # 2D fields: (T=6, H=16, W=16, C=2)
    truth2 = rng.uniform(0, 1, size=(6, 16, 16, 2)).astype(np.float32)
    np.savez_compressed(
        root / "rollouts" / f"{vid_a}.npz",
        truth_0=truth2,
        pred_0=truth2 + 0.01,
        field_names=np.array(["A", "B"]),
        frame_dtype=np.array("float32"),
    )
    np.savez_compressed(
        root / "rollouts" / f"{vid_b}.npz",
        truth_0=truth2 + 1,
        pred_0=truth2 + 1.05,
        truth_1=truth2,
        pred_1=truth2 + 0.05,
        field_names=np.array(["A", "B"]),
        frame_dtype=np.array("float16"),
    )
    unmatched = aa.rollout_npz_figure(run, vid_a, vid_b, case=0)
    assert unmatched is not None and not unmatched.layout.meta["includes_model_b"]
    fig2 = aa.rollout_npz_figure(run, vid_a, vid_b, case=0, case_b=1)
    assert fig2 is not None and len(fig2.data) == 4 and fig2.layout.meta["includes_model_b"]

    # 1D profile: (T=6, X=32, C=2)
    truth1 = rng.uniform(0, 1, size=(6, 32, 2)).astype(np.float32)
    np.savez_compressed(
        root / "rollouts" / f"{vid_a}.npz",
        truth_0=truth1,
        pred_0=truth1 + 0.02,
        field_names=np.array(["T", "S"]),
        frame_dtype=np.array("float16"),
    )
    np.savez_compressed(
        root / "rollouts" / f"{vid_b}.npz",
        truth_0=truth1,
        pred_0=truth1 + 0.08,
        field_names=np.array(["T", "S"]),
        frame_dtype=np.array("float16"),
    )
    fig1 = aa.rollout_npz_figure(run, vid_a, vid_b, case=0)
    assert fig1 is not None and len(fig1.data) == 5


def test_rollouts_npz_attempt_keyed_object_fields_and_0d(tmp_path):
    """Real evaluator rollouts use <simId>@<attempt8>.npz, object field_names, and carried per-step RMSE."""
    from autosim_viz.config import catalog_from_paths
    from autosim_viz.summary import step_curves

    root = make_paper_run(tmp_path / "run")
    (root / "rollouts").mkdir()
    (root / "rollouts" / "rejected").mkdir()
    rng = np.random.default_rng(1)
    # 0D time-series: (T=10, F=2)
    truth0 = rng.uniform(0, 1, size=(10, 2)).astype(np.float16)
    pred_a = (truth0.astype(np.float32) + 0.01).astype(np.float16)
    pred_b = (truth0.astype(np.float32) + 0.05).astype(np.float16)
    # Rejected subdir must never shadow an admitted rollout.
    np.savez_compressed(root / "rollouts" / "rejected" / "wave-s003@bad00000.npz", truth_0=truth0 + 9, pred_0=truth0 + 9)
    np.savez_compressed(
        root / "rollouts" / "wave-s003@a1b2c3d4.npz",
        truth_0=truth0,
        pred_0=pred_a,
        truth_1=truth0,
        pred_1=pred_a,
        n_samples=np.int64(2),
        field_names=np.array(["x", "y"], dtype=object),
        frame_dtype=np.array("float16"),
        val_per_step_rmse=np.linspace(0.01, 0.03, 10, dtype=np.float64),
        val_per_step_rmse_0=np.linspace(0.01, 0.03, 10, dtype=np.float32),
        error_vmax_c=np.array([0.04, 0.04], dtype=np.float32),
    )
    np.savez_compressed(
        root / "rollouts" / "wave-s002@deadbeef.npz",
        truth_0=truth0,
        pred_0=pred_b,
        n_samples=np.int64(1),
        field_names=np.array(["x", "y"], dtype=object),
        frame_dtype=np.array("float16"),
        val_per_step_rmse=np.linspace(0.05, 0.09, 10, dtype=np.float64),
    )

    cat = catalog_from_paths([root / "kb.sqlite"])
    assert len(cat.entries) == 1 and cat.entries[0].path == root
    run = cat.load(cat.keys[0])
    assert aa.find_rollout_npz(run, "wave-s003") == root / "rollouts" / "wave-s003@a1b2c3d4.npz"
    info = aa.inspect_rollout_npz(run, "wave-s003")
    assert info is not None and info["n_samples"] == 2 and info["n_steps"] == 10 and info["n_channels"] == 2 and info["ndim"] == 2
    fig0 = aa.rollout_npz_figure(run, "wave-s003", "wave-s002", case=0, channel=1)
    assert fig0 is not None and len(fig0.data) == 5 and fig0.layout.meta["includes_model_b"]
    # Step curves come from carried float64/float32 arrays, never recomputed from fp16 frames.
    curves = step_curves(run, "wave-s003")
    assert "mean over validation cases" in curves and len(curves["mean over validation cases"]) == 10
    assert aa.unified_agreement_view(run, "wave-s003", "wave-s002", case_idx=0, channel=1) is not None


def test_rollouts_npz_singleton_spatial_and_all_nan_2d(tmp_path):
    """Degenerate [T, 1, 1, F] series render as time-series curves, and all-NaN 2D frames stay finite."""
    import math

    root = make_explanation_run(tmp_path / "run")
    (root / "rollouts").mkdir()
    run = open_run(root, key="wave", label="Wave")
    vid_a, vid_b = "wave-s003", "wave-s002"
    rng = np.random.default_rng(3)

    # Singleton spatial grid [T=8, H=1, W=1, F=2] -> time-series scatter plot, ndim=2
    truth_s = rng.uniform(0, 1, size=(8, 1, 1, 2)).astype(np.float32)
    np.savez_compressed(
        root / "rollouts" / f"{vid_a}.npz",
        truth_0=truth_s,
        pred_0=truth_s + 0.02,
        field_names=np.array(["level", "rate"]),
        frame_dtype=np.array("float32"),
    )
    np.savez_compressed(
        root / "rollouts" / f"{vid_b}.npz",
        truth_0=truth_s,
        pred_0=truth_s + 0.06,
        field_names=np.array(["level", "rate"]),
        frame_dtype=np.array("float32"),
    )
    info = aa.inspect_rollout_npz(run, vid_a)
    assert info is not None and info["ndim"] == 2 and info["n_channels"] == 2
    fig_s = aa.rollout_npz_figure(run, vid_a, vid_b, case=0, channel=0)
    assert fig_s is not None and len(fig_s.data) == 5 and fig_s.layout.xaxis.title.text == "Forecast step"

    # All-NaN 2D frame must not produce NaN colorscale bounds
    nan2 = np.full((4, 6, 6, 1), np.nan, dtype=np.float32)
    np.savez_compressed(root / "rollouts" / f"{vid_a}.npz", truth_0=nan2, pred_0=nan2, frame_dtype=np.array("float32"))
    fig_nan = aa.rollout_npz_figure(run, vid_a, None, case=0)
    assert fig_nan is not None
    assert all(math.isfinite(tr.zmin) and math.isfinite(tr.zmax) for tr in fig_nan.data)


def test_dataset_field_names_and_direction_none(tmp_path):
    """dataset_field_names reads both fields and fieldNames; direction 'none' maps to 'neutral'."""
    import json

    from autosim_viz.summary import metric_direction

    root = make_paper_run(tmp_path / "run")
    folder = root / "problem" / "wave" / "metrics"
    folder.mkdir(parents=True)
    (folder / "goal.json").write_text(json.dumps({
        "schema": "autosim-metrics/1",
        "metrics": [{"name": "valGoalSpread", "title": "spread", "direction": "none", "builtin": False}],
    }))
    run = open_run(root)
    assert run.metric_directions.get("valGoalSpread") == "neutral"
    assert metric_direction(run, "valGoalSpread") == "neutral"
    run.datasets = [{"id": "wave", "fields": ["u", "v"]}]
    assert run.dataset_field_names("wave") == ["u", "v"]
    run.datasets = [{"id": "wave", "fieldNames": ["temp", "salinity"]}]
    assert run.dataset_field_names("wave") == ["temp", "salinity"]


def test_hero_header_renders_explicit_held_out_statuses(tmp_path):
    """Hero KPI 4 and trust badge distinguish scored_fitted, scored_unfitted fallback, failed, and not_run."""
    import json
    import sqlite3

    for status, fallback, reason, val, expected_badge, expected_body in (
        ("scored_fitted", False, None, 0.12, "Held-out: scored (fitted)", "0.12 (fitted)"),
        ("scored_unfitted", True, "admissionHorizon missing", 0.34, "Held-out: unfitted fallback", "0.34 (unfitted fallback)"),
        ("scored_unfitted", False, "candidate defines no fit()", 0.25, "Held-out: scored (unfitted)", "0.25 (unfitted)"),
        ("failed", False, "test rollout diverged", None, "Held-out: failed", "test rollout diverged"),
        ("not_run", False, "dataset has no test split", None, "Held-out: not run", "dataset has no test split"),
    ):
        root = make_paper_run(tmp_path / f"run-{status}-{fallback}")
        conn = sqlite3.connect(root / "kb.sqlite")
        mv = {
            "heldOutTest::test::held-out": {
                "value": val,
                "valid": status == "scored_fitted" or (status == "scored_unfitted" and not fallback),
                "ratioVsTruth": None,
                "note": json.dumps({"status": status, "fitFallback": fallback, "reason": reason}),
            }
        }
        metrics = {"valRmse": 0.1, "trainRmse": 0.05}
        if val is not None:
            metrics["testRmse"] = val
        conn.execute(
            "UPDATE simulations SET metrics = ?, metricValues = ? WHERE id = 'wave-s003'",
            (json.dumps(metrics), json.dumps(mv)),
        )
        conn.commit()
        conn.close()
        run = open_run(root, key="wave", label="Wave")
        assert "heldOutTest" not in run.metric_keys(min_versions=1)
        html = aa.hero_header(run).text
        assert expected_badge in html, (status, html)
        assert expected_body in html, (status, html)
