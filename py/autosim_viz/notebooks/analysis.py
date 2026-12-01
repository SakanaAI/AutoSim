"""AutoSim Analysis Notebook: dataset-first header, persistent half-page Search Lineage Tree +
Discovery Overview split, Visual & Quantitative default tab, interactive row-driven Compare
(A vs B) 2D all-versions plot, dedicated Equations / Math & Code / Source & Diff tabs,
bottom-folded setup criteria, and reactive Python/agent workbench.

    autosim viz ui <run-dir>
    autosim viz ui <run-dir> --edit
    marimo run  py/autosim_viz/notebooks/analysis.py -- --run <run-dir>
    marimo edit --watch py/autosim_viz/notebooks/analysis.py -- --run <run-dir>
"""

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="full", app_title="AutoSim Scientific Analysis")


@app.cell(hide_code=True)
async def _():
    import sys
    from pathlib import Path

    import marimo as mo
    import pandas as pd
    import plotly.express as px

    _nb_dir = Path(mo.notebook_dir() or ".").resolve()
    _py_root = _nb_dir.parents[1] if len(_nb_dir.parents) > 1 else _nb_dir
    if (_py_root / "autosim_viz").is_dir() and str(_py_root) not in sys.path:
        sys.path.insert(0, str(_py_root))

    import autosim_viz.analysis as aa
    import autosim_viz.components as av
    import autosim_viz.discoveries as ad
    import autosim_viz.parameters as ap
    from autosim_viz.notebook import open_runs

    catalog = await open_runs(mo)
    if catalog is None or not catalog.entries:
        run_picker = None
        single_run_key = None
        refresh = None
        _top = mo.callout(
            mo.md("Start with `autosim viz ui <run-dir>` or `marimo run analysis.py -- --run <run-dir>`."),
            kind="warn",
        )
    elif len(catalog.entries) == 1:
        run_picker = None
        single_run_key = catalog.entries[0].key
        refresh = mo.ui.refresh(options=["30s", "1m", "5m"], label="Reload")
        _top = mo.hstack([refresh], justify="end", align="center")
    else:
        options = aa.clean_run_picker_options(catalog)
        requested = mo.query_params().get("run")
        default_label = next((lbl for lbl, k in options.items() if k == requested), next(iter(options)))
        run_picker = mo.ui.dropdown(options, value=default_label, label="Dataset / Run")
        single_run_key = None
        refresh = mo.ui.refresh(options=["30s", "1m", "5m"], label="Reload")
        _top = mo.hstack([run_picker, refresh], justify="start", align="center", gap=1.5, wrap=True)
    _top
    return Path, aa, ad, ap, av, catalog, mo, pd, px, refresh, run_picker, single_run_key, sys


@app.cell(hide_code=True)
def _(aa, ap, catalog, mo, refresh, run_picker, single_run_key):
    active_run_key = run_picker.value if run_picker is not None else single_run_key
    if catalog is None or active_run_key is None:
        run = None
        entry_desc = ""
        tracking = None
        mappings = {}
        _hero = mo.md("")
    else:
        refresh.value
        run = catalog.reload(active_run_key)
        entry_desc = getattr(catalog.entry(active_run_key), "dataset_description", "") or ""
        tracking = ap.load_tracking(run)
        mappings = aa._load_all_mappings(run)
        _hero = aa.hero_header(run, dataset_description=entry_desc)
    _hero
    return active_run_key, entry_desc, mappings, run, tracking


@app.cell(hide_code=True)
def _(active_run_key, mo):
    # Reset A/B selection pair cleanly whenever the dataset/run switches.
    _ = active_run_key
    get_pair, set_pair = mo.state(
        (mo.query_params().get("version"), mo.query_params().get("compare")),
        allow_self_loops=True,
    )
    tree_assign = mo.ui.radio(
        {"Model A (Focus)": "a", "Model B (Compare)": "b"},
        value="Model A (Focus)",
        inline=True,
        label="Tree click sets",
    )
    # The chosen validation case (a stable case key), kept across A/B swaps within one run.
    get_case, set_case = mo.state(None)
    return get_case, get_pair, set_case, set_pair, tree_assign


@app.cell(hide_code=True)
def _(aa, get_case, get_pair, mappings, mo, run, set_case, set_pair, tracking, tree_assign):
    # Persistent central navigation: left half Search Lineage Tree (selects A & B),
    # right half Discovery Overview & Key Mathematical Shifts. Never hidden.
    if run is None or not any(v.admitted for v in run.versions.values()):
        version_a, version_b = None, None
        swap_btn, reset_btn, tree_el = None, None, None
        _center = mo.md("_Waiting for the first evaluated model. Click **Reload** after iteration 1 finishes._") if run else mo.md("")
    else:
        raw_a, raw_b = get_pair()
        cand_a = run.resolve(raw_a) if raw_a else None
        version_a = cand_a if (cand_a and run.versions[cand_a].admitted) else run.best()
        cand_b = run.resolve(raw_b) if raw_b else None
        if cand_b and cand_b != version_a and run.versions[cand_b].admitted:
            version_b = cand_b
        else:
            version_b = aa.default_compare_id(run, version_a)

        def _select_pair(pair):
            if get_case() is None:
                current_cases = aa.case_choices(run, version_a, version_b)
                if current_cases:
                    set_case(next(iter(current_cases.values())))
            return set_pair(pair)

        def _on_tree_pick(vid, cur_a=version_a, cur_b=version_b, target=tree_assign.value, r=run):
            v = r.versions.get(vid)
            if v is None or not v.admitted:
                return
            if target == "a":
                if vid == cur_b:
                    _select_pair((vid, cur_a))
                else:
                    _select_pair((vid, cur_b))
            else:
                if vid == cur_a:
                    if cur_b is not None:
                        _select_pair((cur_b, vid))
                else:
                    _select_pair((cur_a, vid))

        # Bind interactive UI elements to non-underscore globals so Marimo dispatches click events.
        swap_btn = mo.ui.button(
            label="Swap A ↔ B",
            kind="neutral",
            disabled=(version_b is None),
            on_click=lambda _, a=version_a, b=version_b: _select_pair((b, a)) if b else None,
        )
        reset_btn = mo.ui.button(
            label="Best vs Parent",
            kind="neutral",
            on_click=lambda _: _select_pair((None, None)),
        )
        tree_el = aa.lineage_nav_tree(
            run,
            selected_a=version_a,
            selected_b=version_b,
            click_target=tree_assign.value,
            on_select=_on_tree_pick,
            tracking=tracking,
            mappings=mappings,
        )
        _status_el = aa.selection_status_strip(run, version_a, version_b, tracking=tracking, mappings=mappings)
        _card_style = {
            "border": "1px solid #d9e2ec",
            "borderRadius": "10px",
            "padding": "12px 14px",
            "background": "#ffffff",
            "minWidth": "0",
        }
        _left_card = mo.vstack(
            [
                mo.hstack(
                    [
                        mo.Html('<div class="v2-panel-title">Search Lineage Tree</div>'),
                        mo.hstack([swap_btn, reset_btn], justify="end", gap=0.4),
                    ],
                    justify="space-between",
                    align="center",
                    wrap=True,
                ),
                tree_assign,
                tree_el,
                _status_el,
            ],
            gap=0.35,
        ).style(_card_style)
        _right_card = mo.vstack(
            [
                mo.Html('<div class="v2-panel-title">Discovery Overview &amp; Key Mathematical Shifts</div>'),
                mo.md(aa.mechanism_impact_summary(run)),
            ],
            gap=0.45,
        ).style(_card_style)
        _center = mo.hstack([_left_card, _right_card], widths=[1, 1], gap=0.9, align="stretch")
    _center
    return reset_btn, swap_btn, tree_el, version_a, version_b


@app.cell(hide_code=True)
def _(mo):
    # Persistent 5-tab workspace (Visual & Quantitative on by default) and static tab controls.
    active_tab = mo.ui.tabs(
        {
            "Visual & Quantitative": mo.md(""),
            "Compare (A vs B)": mo.md(""),
            "Equations": mo.md(""),
            "Math & Code": mo.md(""),
            "Source & Diff": mo.md(""),
        },
        value="Visual & Quantitative",
    )
    scatter_x = mo.ui.radio(
        {"Search iteration": "iteration", "Code length (lines)": "programLines"},
        value="Search iteration",
        inline=True,
        label="X axis",
    )
    show_all_metrics = mo.ui.switch(value=False, label="Show all metrics")
    show_shared = mo.ui.switch(value=False, label="Include unchanged shared terms")
    math_code_mode = mo.ui.radio(
        {"Equations beside code": "by_term", "Annotated full source": "file"},
        value="Equations beside code",
        inline=True,
        label="Layout",
    )
    diff_style = mo.ui.radio(["side-by-side", "unified"], value="side-by-side", inline=True, label="Diff layout")
    active_tab
    return active_tab, diff_style, math_code_mode, scatter_x, show_all_metrics, show_shared


@app.cell(hide_code=True)
def _(aa, get_case, mo, run, set_case, version_a, version_b):
    # Validation case of A and B, matched by case identity; the choice survives swaps and pair changes.
    _opts = aa.case_choices(run, version_a, version_b) if (run and version_a) else {}
    _kept = next((lbl for lbl, k in _opts.items() if aa.same_case(k, get_case())), None)
    case_note = "" if (_kept or get_case() is None or not _opts) else "The case chosen before is not recorded by either model of this pair; showing the first case."
    case_picker = (
        mo.ui.dropdown(_opts, value=_kept or next(iter(_opts)), label="Validation case", on_change=set_case)
        if _opts
        else None
    )
    return case_note, case_picker


@app.cell(hide_code=True)
def _(aa, case_picker, mo, run, version_a):
    # Interactive controls for staged rollouts/*.npz (sample, channel, forecast step).
    _info = aa.inspect_rollout_npz(run, version_a) if (run is not None and version_a is not None) else None
    if _info is None:
        npz_sample_picker = None
        npz_channel_picker = None
        npz_step_slider = None
    else:
        if case_picker is None and _info["n_samples"] > 1:
            _s_opts = {f"Sample {i + 1}": i for i in _info["samples"]}
            npz_sample_picker = mo.ui.dropdown(_s_opts, value=next(iter(_s_opts)), label="Validation sample")
        else:
            npz_sample_picker = None
        if _info["n_channels"] > 1:
            _c_opts = {}
            for _i, _name in enumerate(_info["field_names"]):
                _lbl = _name if _name not in _c_opts else f"{_name} ({_i})"
                _c_opts[_lbl] = _i
            npz_channel_picker = mo.ui.dropdown(_c_opts, value=next(iter(_c_opts)), label="Field")
        else:
            npz_channel_picker = None
        if _info["ndim"] >= 3 and _info["n_steps"] > 1:
            npz_step_slider = mo.ui.slider(
                1,
                _info["n_steps"],
                step=1,
                value=_info["n_steps"],
                label="Forecast step",
                show_value=True,
            )
        else:
            npz_step_slider = None
    return npz_channel_picker, npz_sample_picker, npz_step_slider


@app.cell(hide_code=True)
def _(aa, mo, run, show_all_metrics, version_a, version_b):
    # Controls bound to current run & A/B selection: clickable comparison metrics table.
    if run is not None and version_a is not None:
        _cdf, compare_key_map = aa.comparison_metrics_data(run, version_a, version_b, include_all=show_all_metrics.value)
        compare_table = (
            mo.ui.table(
                _cdf,
                selection="single",
                initial_selection=[0],
                show_column_summaries=False,
                show_data_types=False,
                show_download=False,
                show_search=show_all_metrics.value,
                page_size=10,
            )
            if not _cdf.empty
            else None
        )
    else:
        compare_key_map = {}
        compare_table = None
    return compare_key_map, compare_table


@app.cell(hide_code=True)
def _(
    aa,
    active_tab,
    av,
    case_note,
    case_picker,
    compare_key_map,
    compare_table,
    diff_style,
    math_code_mode,
    mo,
    npz_channel_picker,
    npz_sample_picker,
    npz_step_slider,
    run,
    scatter_x,
    show_all_metrics,
    show_shared,
    version_a,
    version_b,
):
    if run is None or version_a is None:
        _panel = mo.md("")
    elif active_tab.value == "Visual & Quantitative":
        _items = []
        _controls = [
            c
            for c in (
                case_picker if (case_picker is not None and len(case_picker.options) > 1) else None,
                npz_sample_picker,
                npz_channel_picker,
                npz_step_slider,
            )
            if c is not None
        ]
        if _controls:
            _items.append(mo.hstack(_controls, justify="start", align="center", gap=1.2, wrap=True))
        if case_note:
            _items.append(mo.md(f"<small>{case_note}</small>"))
        _case = case_picker.value if case_picker is not None else None
        _case_idx = npz_sample_picker.value if npz_sample_picker is not None else 0
        _step = (npz_step_slider.value - 1) if npz_step_slider is not None else -1
        _channel = npz_channel_picker.value if npz_channel_picker is not None else 0
        _items.append(
            aa.unified_agreement_view(
                run,
                version_a,
                version_b,
                case_idx=_case_idx,
                case=_case,
                step=_step,
                channel=_channel,
            )
        )
        _panel = mo.vstack(_items, gap=0.5)
    elif active_tab.value == "Compare (A vs B)":
        _y_key = aa.primary_objective_key(run)
        if compare_table is not None and hasattr(compare_table.value, "empty") and not compare_table.value.empty:
            _sel_lbl = str(compare_table.value["Metric"].iloc[0])
            _y_key = compare_key_map.get(_sel_lbl, _y_key)
        _y_title = aa.friendly_metric_name(run, _y_key)
        # Let the table keep all four columns visible at desktop sizes and wrap the plot below it when needed.
        _left_metrics = mo.vstack(
            [
                mo.md("#### Metrics (A vs B)"),
                show_all_metrics,
                mo.md("<small>Click any row to change the Y-axis of the all-versions plot.</small>"),
                compare_table if compare_table is not None else mo.md("_No comparable numeric metrics recorded._"),
            ],
            gap=0.3,
        ).style({"minWidth": "min(100%, 650px)"})
        _right_plot = mo.vstack(
            [
                mo.md(f"#### All versions: {_y_title}"),
                scatter_x,
                aa.all_versions_metric_plot(
                    run,
                    x_key=scatter_x.value,
                    y_key=_y_key,
                    selected_a=version_a,
                    selected_b=version_b,
                ),
            ],
            gap=0.3,
        ).style({"minWidth": "min(100%, 460px)"})
        _panel = mo.vstack(
            [
                aa.comparison_banner(run, version_a, version_b),
                mo.hstack([_left_metrics, _right_plot], widths=[1, 1], gap=1.8, align="start", wrap=True),
                show_shared,
                aa.comparison_equations_view(run, version_a, version_b, show_shared=show_shared.value),
            ],
            gap=0.5,
        )
    elif active_tab.value == "Equations":
        _panel = aa.equations_and_mapping_view(run, version_a, mode="equations")
    elif active_tab.value == "Math & Code":
        _panel = mo.vstack(
            [math_code_mode, aa.equations_and_mapping_view(run, version_a, mode=math_code_mode.value)],
            gap=0.4,
        )
    else:
        _panel = mo.vstack(
            [
                diff_style,
                aa.code_and_diff_view(run, version_a, version_b, style=diff_style.value),
                av.folded("Development journal & rejected attempts", lambda r=run: av.journal_view(r)),
            ],
            gap=0.5,
        )
    _panel
    return


@app.cell(hide_code=True)
def _(aa, ad, av, entry_desc, mo, run, tracking, version_a):
    # Long setup/reference disclosures placed cleanly at the very bottom of the notebook.
    if run is None:
        _bottom = mo.md("")
    else:
        _folds = []
        _prob = aa.problem_details_view(run, dataset_description=entry_desc)
        if _prob is not None:
            _folds.append(_prob)
        _has_param_plot = (
            version_a is not None
            and tracking is not None
            and bool(tracking.parameters)
            and sum(1 for v in run.ordered if v.admitted and v.id in tracking.versions) >= 2
        )
        if _has_param_plot:
            _folds.append(
                av.folded(
                    "Continuous parameter influence across models (parallel coordinates)",
                    lambda r=run, va=version_a: aa.parameter_influence_view(r, selected_a=va) or mo.md(""),
                )
            )
        if ad.discoveries_text(run) is not None:
            _folds.append(
                av.folded(
                    "Original run discovery narrative (discoveries.md)",
                    lambda r=run: ad.discoveries_view(r),
                )
            )
        _bottom = mo.vstack(_folds, gap=0.3) if _folds else mo.md("")
    _bottom
    return


@app.cell(hide_code=True)
def _(aa, ap, av, run, version_a):
    # Export clean reactive DataFrames for the Scientist & Agent Workbench cell below.
    if run is None:
        metrics_df, mechanisms_df, params_df, step_curves_df = None, None, None, None
    else:
        metrics_df = run.metric_table()
        mechanisms_df, _, _ = aa.build_mechanism_matrix(run)
        params_df = ap.tracking_table(run, aa.primary_objective_key(run))
        step_curves_df = av.steps_table(run, version_a) if version_a else None
    return mechanisms_df, metrics_df, params_df, step_curves_df


@app.cell
def _(mechanisms_df, metrics_df, params_df, pd, px, run, step_curves_df, version_a, version_b):
    # Scientist & Agent Workbench (reactive: updates automatically when Model A / B changes)
    # Available objects: run, version_a, version_b, metrics_df, mechanisms_df, params_df, step_curves_df, pd, px
    # Examples:
    #   metrics_df[[run.objective_key, "valRmse"]].dropna()
    #   mechanisms_df
    #   step_curves_df.head()
    #   run.diff(version_a, version_b)
    #   run.kb.query("SELECT id, language, mcTier FROM simulations")
    None
    return


if __name__ == "__main__":
    app.run()
