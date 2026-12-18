import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.analysis_config import (
    working_copy_arguments,
)
from src.collapse import collapse_rows
from src.column_roles import code_span
from src.custom_categories import add_custom_categories
from src.dataset_io import (
    SUPPORTED_SUFFIXES,
    _render_reject,
    _render_warning,
    message_color,
)
from src.emojis import happy_emoji, sad_emoji
from src.export_labels import (
    EXPORT_METHODS,
    apply_export_labels,
    available_label_column,
)
from src.export_script import generate_script, get_effect_size_threshold_capture
from src.navigation import DESKTOP_APP_URL, data_extraction_available, render_top_menu
from src.table_session import clear_table_session, current_interpretation, current_read
from src.vis.correlation_matrix import (
    clicked_pair,
    correlation_matrix_plot,
    correlation_pages,
    explore_r_note,
    few_points_note,
)
from src.vis.dimension_facets import focus_facet_figure
from src.vis.dimension_reduction import dimension_reduction_plot
from src.vis.distribution_2d import (
    distribution_controls,
    feature_2d_distribution_plot,
    render_distribution_component_tables,
)
from src.vis.feature_comparison import (
    feature_comparison_plot,
)
from src.vis.feature_histogram import (
    feature_gmm_plot,
    feature_histogram_plot,
    render_histogram_summaries,
)
from src.vis.helpers import apply_plot_styling, log10_columns, log_negative_error
from src.vis.hierarchical_clustering import hierarchical_clustering_plot
from src.vis.phasor import (
    phasor_columns,
    phasor_plot,
    select_phasor_category,
)
from src.vis.plot_defaults import (
    DEFAULT_AXIS_LABEL_FONT_SIZE,
    DEFAULT_COLORMAP,
    DEFAULT_LEGEND_FONT_SIZE,
    DEFAULT_POINT_SIZE,
)
from src.widgets.analysis_widget_state import (
    derived_fit_control_keys,
    preserve_analysis_controls,
)
from src.widgets.classification_widgets import (
    CLASSIFIER_OPTIONS,
    classification_plot_widget,
    classification_result,
    classifier_hyperparams_widget,
    classifier_options_widget,
)
from src.widgets.custom_category_widgets import (
    custom_categories,
    custom_categories_button,
    custom_categories_widget,
    reset_custom_category_form,
    usable_custom_categories,
)
from src.widgets.encoding_state import (
    drop_varying_channels,
    dropped_channel_note,
)
from src.widgets.export_labels_widgets import export_labels_widget
from src.widgets.filter_widgets import filters_widget, selection_key
from src.widgets.multiselect_modes import ALL_LABEL, chosen_items
from src.widgets.plot_layout import (
    dimension_reduction_chart,
    figure_size_message,
    hierarchical_clustering_chart,
    phasor_chart,
    square_2d_plot,
)
from src.widgets.review_table_widget import (
    HANDOFF_KEY,
    applied_summary,
    configured_row_id,
    file_generation,
    ignored_columns,
    reset_upload_review,
    review_gate,
    show_review_toast,
)
from src.widgets.selection_widgets import (
    multi_feature_select_widget,
    select_feature,
    single_feature_select_widget,
    twod_single_feature_select_widget,
)
from src.widgets.visualization_widgets import (
    FACET_FOCUS_KEYS,
    HISTOGRAM_BIN_WIDTH_PREFIX,
    PICKER_COL_KEY,
    SEPARATION_KEYS,
    _compute_channel_harmonics,
    facet_chart_suffix,
    facet_click_focus,
    facet_focus_selection,
    get_visual_group_keys,
    histogram_bin_width_key,
    matrix_page_widget,
    phasor_category_widget,
    phasor_params_widget,
    plot_config_widget,
    reorder_x_axis_widget,
    tsne_hyperParams_widget,
    umap_hyperParams_widget,
    visual_encoding_channels_widget,
)

st.set_page_config(layout="wide", page_icon="📊")
render_top_menu(space_below="0.5rem")

# Preserve fit inputs as well as layout when a method hides their widgets.
# Otherwise a method switch can reset the fit and discard its saved export names.
# Views without point encodings hide the Shape/Opacity column picker too.
preserve_analysis_controls(st.session_state, (
    *SEPARATION_KEYS, *derived_fit_control_keys(st.session_state), PICKER_COL_KEY))
# GMM and other methods hide Bin Width; keep each feature's raw/log choices.
preserve_analysis_controls(st.session_state, tuple(
    key for key in st.session_state if key.startswith(HISTOGRAM_BIN_WIDTH_PREFIX)))

# Keep shared styling even when a module has no plot or styling widgets yet.
if "vis_df" not in st.session_state:
    st.session_state.vis_df = None
for state_key, default in (("plot_point_size", DEFAULT_POINT_SIZE),
                           ("plot_axis_label_size", DEFAULT_AXIS_LABEL_FONT_SIZE),
                           ("plot_legend_size", DEFAULT_LEGEND_FONT_SIZE),
                           ("plot_colormap", DEFAULT_COLORMAP),
                           ("plot_show_group_counts", False)):
    st.session_state[state_key] = st.session_state.get(state_key, default)

def _collect_categorical_filters(categorical_cols, df):
    """Read categorical filter selections from session state.

    Expand exclusion selections with the widget's chosen_items helper. None means
    unrestricted; an empty list exports as isin([]), keeping no rows.
    """
    filters = {}
    categories_to_filter = [c for c in categorical_cols if c in df.columns and df[c].nunique() > 1]
    for cat in categories_to_filter:
        sel = st.session_state.get(selection_key(cat), [ALL_LABEL])
        chosen = chosen_items(sel, df[cat].unique().tolist())
        if chosen is not None:
            filters[cat] = list(chosen)
    return filters

def _collect_numerical_filters():
    """Read numerical filter conditions from session state."""
    num_filters = []
    i = 0
    while True:
        feat = st.session_state.get(f"num_filter_feature_{i}")
        if feat is None or feat == "None":
            break
        op = st.session_state.get(f"num_filter_operator_{i}_{feat}", ">")
        thresh = st.session_state.get(f"num_filter_threshold_{i}_{feat}")
        if thresh is not None:
            num_filters.append((feat, op, float(thresh)))
        if not st.session_state.get(f"add_another_num_filter_{i}", False):
            break
        i += 1
    return num_filters

def _distribution_options(selected_x, selected_y):
    """Snapshot settings that change FD computations, excluding display category."""
    suffix = f"{selected_x}_{selected_y}"
    return dict(
        log_x=st.session_state.get(f"log_x_2d_{suffix}", False),
        log_y=st.session_state.get(f"log_y_2d_{suffix}", False),
        marginal_plot_type=st.session_state.get(f"marginal_plot_type_selector_{suffix}", "None"),
        fit_regression=st.session_state.get(f"fit_regression_2d_{suffix}", False),
        fit_gmm=st.session_state.get(f"fit_gmm_2d_{suffix}", False),
        max_components=int(st.session_state.get("fit_gmm_max_components", 3)),
        min_weight_threshold=float(st.session_state.get("fit_gmm_min_weight_threshold", .1)),
    )


def _matrix_setup(rows, collapse_by, color_by, separate_by):
    """What an Explore mode cell's r rests on besides its pair and group: the upload, the
    filtered rows and the grouping. The opened plot repeats that r only while all hold."""
    return (file_generation(), collapse_by, tuple(color_by), separate_by,
            int(pd.util.hash_pandas_object(rows, index=False).sum()))


def _export_script_button(method, uploaded_file, categorical_cols, color_by, opacity_by, shape_by, separate_by, subcolor_by, delimiter=",", **extra_params):
    """Render the export-as-script download button with full state collection."""
    state = {
        "csv_filename": uploaded_file.name if uploaded_file else "data.csv",
        # Reuse the detected separator without reading the upload again.
        "delimiter": delimiter,
        # Export the applied review's configured ID. A blank name lets the script
        # generate the same row IDs instead of requiring a generated column in the file.
        "unique_row_id_col": configured_row_id(),
        "method": method,
        "categorical_filters": _collect_categorical_filters(categorical_cols, st.session_state.vis_df) if st.session_state.vis_df is not None else {},
        "numerical_filters": _collect_numerical_filters(),
        "color_by": color_by if color_by else [],
        "opacity_by": opacity_by,
        "shape_by": shape_by,
        "separate_by": separate_by,
        "subcolor_by": subcolor_by,
        "categorical_cols": list(categorical_cols) if categorical_cols else [],
        # Match the app's coercion skip set and removal of ignored columns.
        "ignored_cols": ignored_columns(),
        "analysis_columns": st.session_state.get("analysis_columns"),
        # The script creates these itself, after pruning to the file's analysis columns.
        "custom_categories": custom_categories(st.session_state, file_generation()),
        "point_size": st.session_state.plot_point_size,
        "axis_label_size": st.session_state.plot_axis_label_size,
        "legend_size": st.session_state.plot_legend_size,
        "colormap": st.session_state.plot_colormap,
        "show_group_counts": st.session_state.get("plot_show_group_counts", False),
    }

    mp = {}
    if method == "Feature Comparison":
        sv = extra_params.get("selected_var") or st.session_state.get("_fc_selected_var")
        es_method = extra_params.get("effect_size_method", st.session_state.get("_fc_effect_size", "None"))
        key_suffix = f"_{sv}_{'_'.join(color_by)}_{separate_by or ''}" if sv else ""
        custom_order = {}
        if st.session_state.vis_df is not None and sv:
            from src.widgets.visualization_widgets import get_visual_group_keys
            try:
                session_key_sep, session_key_cmp = get_visual_group_keys(
                    st.session_state.vis_df, sv, color_by, separate_by
                )
                if session_key_sep in st.session_state:
                    custom_order["separate_groups"] = list(st.session_state[session_key_sep])
                if session_key_cmp in st.session_state:
                    custom_order["compare_groups"] = list(st.session_state[session_key_cmp])
            except Exception:
                pass
        overlay = st.session_state.get(f"comparison_overlay{key_suffix}", "None")
        mp = {
            "selected_var": sv,
            "effect_size_method": es_method,
            "mean_or_median": extra_params.get("mean_or_median"),
            "statistical_test": extra_params.get("statistical_test", "None"),
            "log_y": st.session_state.get(f"log_y{key_suffix}", False),
            "overlay": overlay,
            "connect_means": st.session_state.get(f"connect_means{key_suffix}", False),
            "effect_size_threshold": get_effect_size_threshold_capture(st.session_state, es_method, sv, separate_by),
            # "A vs B" labels from comparison_pair_widget; None → all pairs
            "selected_pairs": list(st.session_state["compare_pairs"]) if "compare_pairs" in st.session_state else None,
            "custom_order": custom_order if custom_order else None,
            "collapse_by": extra_params.get("collapse_by"),
        }
    elif method == "Feature Histogram":
        sv = extra_params.get("selected_var") or st.session_state.get("_fh_selected_var")
        histogram_log_x = extra_params.get(
            "log_x", st.session_state.get(f"log_x_hist_{sv}", False) if sv else False)
        width_key = histogram_bin_width_key(sv, histogram_log_x) if sv else None
        bin_width = st.session_state.get(width_key) if width_key else None
        mp = {
            "selected_var": sv,
            "log_x": histogram_log_x,
            "apply_gmm": extra_params.get("apply_gmm", False),
            "intersection_threshold": st.session_state.get("intersection_threshold", False),
            "bin_width": float(bin_width) if bin_width is not None else None,
            "gmm_max_components": int(st.session_state.get("fit_gmm_max_components", 3)),
            "gmm_min_weight_threshold": float(st.session_state.get("fit_gmm_min_weight_threshold", 0.1)),
        }
    elif method == "2D Feature Distribution":
        sx = extra_params.get("selected_x")
        sy = extra_params.get("selected_y")
        mp = {
            "selected_x": sx,
            "selected_y": sy,
            "collapse_by": extra_params.get("collapse_by"),
            "log_x": st.session_state.get(f"log_x_2d_{sx}_{sy}", False) if sx and sy else False,
            "log_y": st.session_state.get(f"log_y_2d_{sx}_{sy}", False) if sx and sy else False,
            "marginal_plot_type": st.session_state.get(f"marginal_plot_type_selector_{sx}_{sy}", "None") if sx and sy else "None",
            "fit_regression": st.session_state.get(f"fit_regression_2d_{sx}_{sy}", False) if sx and sy else False,
            "fit_gmm_2d": st.session_state.get(f"fit_gmm_2d_{sx}_{sy}", False) if sx and sy else False,
            "gmm_max_components": int(st.session_state.get("fit_gmm_max_components", 3)),
            "gmm_min_weight_threshold": float(st.session_state.get("fit_gmm_min_weight_threshold", 0.1)),
            "facet_focus": extra_params.get("facet_focus"),
        }
    elif method == "Phasor Plot":
        ch = extra_params.get("selected_channel")
        mp = {
            "selected_channel": ch,
            "phasor_harmonic": extra_params.get("phasor_harmonic"),
            "phasor_f": extra_params.get("phasor_f"),
            "phasor_category": extra_params.get("phasor_category"),
            "collapse_by": extra_params.get("collapse_by"),
        }
    elif method == "Dimension Reduction":
        mp = {
            "selected_features": extra_params.get("selected_features", []),
            "dr_method": extra_params.get("dr_method", "PCA"),
            "hyperParam_dict": extra_params.get("hyperParam_dict", {}),
            "facet_focus": extra_params.get("facet_focus"),
        }
    elif method == "Hierarchical Clustering":
        mp = {
            "selected_features": extra_params.get("selected_features", []),
            "linkage": extra_params.get("linkage", "ward"),
            "distance": extra_params.get("distance", "euclidean"),
            "collapse_by": extra_params.get("collapse_by"),
        }
    elif method == "Classification":
        classify_by = list(st.session_state.get("classify_by_multiselect", []))
        mp = {
            "selected_features": extra_params.get("selected_features", []),
            "classification_method": extra_params.get("classification_method"),
            "splits": extra_params.get("splits", 0.7),
            "sampling_method": extra_params.get("sampling_method", "None"),
            "class_weight": extra_params.get("class_weight", "None"),
            "threshold_method": extra_params.get("threshold_method", "None"),
            "classifier_params": extra_params.get("classifier_params", {}),
            "classify_by": classify_by,
            "classify_classes": extra_params.get("classify_classes", []),
            "group_by": extra_params.get("group_by"),
            "n_folds": extra_params.get("n_folds"),
        }

    state["method_params"] = mp
    state["derived_export"] = extra_params.get("derived_export")
    export_names_valid = extra_params.get("export_names_valid", True)

    @st.fragment
    def _render_export_button(state, method):
        script_text = generate_script(state) if export_names_valid else ""
        dataset_name = state["csv_filename"].rsplit(".", 1)[0]
        fname = f"{dataset_name}_{method.lower().replace(' ', '_')}_analysis.py"
        st.download_button(
            label="Export the entire analysis as a Python script",
            data=script_text,
            file_name=fname,
            mime="text/x-python",
            key=f"export_script_{method}",
            disabled=not export_names_valid,
        )

    _render_export_button(state, method)

multivar_methods = ["Dimension Reduction", "Hierarchical Clustering", "Classification"]
# Show Phasor Plot until a loaded frame rules it out. Loading below updates this
# availability and reruns if the method list needs to change.
_frame_loaded = st.session_state.get("vis_df") is not None
_show_phasor = bool(st.session_state.get("phasor_available")) or not _frame_loaded
univar_methods = ["Feature Comparison", "Feature Histogram"]
bivar_methods = ["2D Feature Distribution"]
if _show_phasor:
    bivar_methods.append("Phasor Plot")
col1, col2 = st.columns([0.4, 1])
col1 = col1.container(key="controls_panel")   # follows the scroll: navigation.render_top_menu
with col1:
    modules_row = st.container(horizontal=True)   # wraps instead of breaking words mid-way
    with modules_row:
        # The nav bar names the page; this group is headed "Modules" once, on the left.
        analysis_type = st.radio(
            "**Modules**",
            [
            "**Univariate**",
            "**Bivariate**",
            "**Multivariate**",
            ],
        )
    with modules_row:
        available_methods = (
            univar_methods
            if "Univariate" in analysis_type
            else bivar_methods
            if "Bivariate" in analysis_type
            else multivar_methods
        )
        method = st.radio(
            "Modules",
            available_methods,
            # Hidden, not collapsed: the label's space keeps both option lists on the same rows.
            label_visibility="hidden",
        )
    extraction_link = "/data_extraction" if data_extraction_available() else DESKTOP_APP_URL
    categorical_cols = []
    unique_row_id_col = ""
    row_id_label = "ID"
    uploaded_file = st.file_uploader(
        "Upload your table",
        # The label is read by assistive technology only; the dropzone explains itself.
        label_visibility="collapsed",
        # Kept in sync with SUPPORTED_SUFFIXES and dataset_io._diagnose_table.
        help="CSV, tab-, semicolon- or pipe-separated text (.tsv, .txt), Excel (.xlsx, .xlsm) "
             "or OpenDocument (.ods). The table must be a plain grid: column names on the first "
             "row, one row per data point, and — in a spreadsheet — on the first sheet.",
        type=[suffix.lstrip(".") for suffix in SUPPORTED_SUFFIXES],
        key="analysis_file_upload",
        on_change=reset_upload_review,
    )
    if uploaded_file is not None:
        # An upload replaces the table Data Extraction sent.
        st.session_state.pop(HANDOFF_KEY, None)
    elif (uploaded_file := st.session_state.get(HANDOFF_KEY)) is not None:
        # The dropzone stays empty, so name the table that is loaded.
        st.caption(f"Using {code_span(uploaded_file.name)} from Data Extraction. Upload a table to replace it.")
    decision = None
    df, feature_groups_dict, upload_complete, delimiter = None, None, False, ","
    try:
        if uploaded_file is None:
            clear_table_session(st.session_state)
        else:
            raw, _read_meta, delimiter, scope_warning, error_msg = current_read(
                st.session_state, uploaded_file, file_generation())
            if error_msg != "":
                _render_reject(error_msg, scope_warning)
            else:
                with col2:
                    decision = review_gate(uploaded_file, raw)
                if decision is None:
                    _render_warning(scope_warning)
                    st.session_state.vis_df = None
                    st.session_state.analysis_columns = None
                    reset_custom_category_form(st.session_state)
                    st.stop()
                args = working_copy_arguments(
                    decision["roles"], decision["groups"], decision["group_names"])
                categorical_cols = args["categorical_cols"]
                row_id_label = args["unique_row_id_col"] or "ID"
                # Above the reader's warnings, so the way back to review stays in view.
                summary_slot = st.container()
                df, feature_groups_dict, upload_complete, unique_row_id_col = current_interpretation(
                    st.session_state, uploaded_file, file_generation(), args, scope_warning)
                with summary_slot:
                    fix_row = applied_summary(decision, None if df is None else df.columns)
    except Exception as e:
        st.error(f"Failed to process the uploaded file: {e} {sad_emoji}")
        df, feature_groups_dict, upload_complete, delimiter = None, None, False, ","
    st.session_state.vis_df = df
    # Capture the analysis columns before plotting adds derived columns, for export parity.
    st.session_state.analysis_columns = list(df.columns) if df is not None else None
    # Resolve phasor availability from the current frame.
    _channel_harmonics = _compute_channel_harmonics(feature_groups_dict) if feature_groups_dict else {}
    st.session_state.phasor_available = any(
        harmonics for harmonics in _channel_harmonics.values())
    _phasor_now = st.session_state.phasor_available or df is None
    if _phasor_now != _show_phasor:
        st.rerun()

    if upload_complete:
        created = usable_custom_categories(
            st.session_state, file_generation(), df, categorical_cols, unique_row_id_col)
        with fix_row or summary_slot:    # beside Column roles; its form opens at the top of the right column
            custom_categories_button(len(created))
            if created:
                def table_with_created():
                    # The file as read plus the created columns: df has lost Ignored columns, wrote
                    # missing categories as N/A and may number its rows. Same rows in the same order.
                    made = add_custom_categories(df, created)
                    return raw.assign(**{d["name"]: made[d["name"]].to_numpy() for d in created}).to_csv(index=False)
                # A callable builds the CSV only on click; on every rerun it would cost seconds at 1M rows.
                st.download_button(
                    ":material/download:", table_with_created,
                    file_name=f"{Path(uploaded_file.name).stem}_with_categories.csv", mime="text/csv",
                    key="cc_download_button", type="tertiary", on_click="ignore",
                    help="Download the table with the categorical features created for this upload.")
        # A thin rule between the table's own lines and the feature pickers (33 px with its gaps).
        st.html("<hr style='margin:0; border:0; border-top:1px solid currentColor; opacity:0.2'>")
        if method == "2D Feature Distribution":
            # A clicked matrix cell: point the pickers at its pair before they render,
            # then leave the matrix.
            _pair = st.session_state.pop("_matrix_pair", None)
            if _pair:
                select_feature(feature_groups_dict, "2d_x", _pair[0], st.session_state)
                select_feature(feature_groups_dict, "2d_y", _pair[1], st.session_state)
                st.session_state["analysis_control_explore"] = False
            # Each view hides the other's controls; keep both sets for switching back.
            preserve_analysis_controls(st.session_state, tuple(
                key for key in st.session_state
                if key.startswith(("ms_", "marginal_plot_type_selector_", "fit_regression_"))))
            if st.toggle("Explore mode", key="analysis_control_explore",
                         help="Pick many features and see the correlation of every pair. "
                              "Click a cell to open that pair's plot; without a mouse, "
                              "switch Explore mode off and pick X and Y."):
                # The matrix is a view of this module under its own name from here on,
                # so the 2D plot's branches below skip it.
                method = "Correlation Matrix"
        if method in univar_methods:
            selected_var = single_feature_select_widget(feature_groups_dict, n_per_row=2)
            if method == "Feature Comparison":
                ef_col1, ef_col2 = st.columns(2)
                mean_or_median = None
                with ef_col1:
                    selected_effect_size_method = st.radio(
                        "Effect size method",
                        ["None", "Glass's Delta", "Absolute Cohen's d"],
                        index=0,
                        key="analysis_control_effect_size",
                    )
                with ef_col2:
                    if selected_effect_size_method != "None":
                        mean_or_median = st.radio("Mean or Median", ["Mean", "Median"], key="analysis_control_mean_or_median")
                statistical_test = st.radio("Statistical Comparison between Two Groups", ["None", "Independent t-test", "Welch's t-test"], index=0, key="analysis_control_statistical_test")

        elif method in bivar_methods:
            if "2D" in method:
                selected_x, selected_y = twod_single_feature_select_widget(feature_groups_dict, n_per_row=2)
            elif method == "Phasor Plot":
                selected_channel, selected_harmonic, f = phasor_params_widget(feature_groups_dict)
        elif method in multivar_methods or method == "Correlation Matrix":
            selected_features = multi_feature_select_widget(feature_groups_dict, n_per_row=2)
            if method == "Dimension Reduction":                
                dr_method = st.radio("Dimension Reduction Method", ["UMAP", "PCA", "t-SNE"], horizontal=True, key="analysis_control_dr_method")
                if dr_method == "UMAP":
                    hyperParam_dict = umap_hyperParams_widget()
                elif dr_method == "t-SNE":
                    hyperParam_dict = tsne_hyperParams_widget()
                else:
                    hyperParam_dict = {}
            elif method == "Hierarchical Clustering":
                distance = st.radio(
                    "Distance", ["Euclidean", "Correlation"], horizontal=True,
                    key="analysis_control_hc_distance",
                    help="- **Euclidean**: after a z-score per feature, rows are close when their "
                         "values are close.\n"
                         "- **Correlation**: each row is z-scored across the features too, so rows are "
                         "close when they rise and fall together, whatever their overall level. Use it "
                         "only when one factor lifts whole rows, such as sequencing depth or staining "
                         "amount over many features in one unit; for mixed measurements (lifetimes, "
                         "ratios, shapes) it discards how far a row sits from the rest.")
                linkage_method = st.radio(
                    "Linkage", ["Ward", "Average", "Complete"], horizontal=True,
                    key="analysis_control_hc_linkage",
                    help="- **Ward**: joins the two groups whose merge adds the least spread. Big "
                         "groups join last, so the top splits are between large groups.\n"
                         "- **Average**: the distance between two groups is the mean over all pairs of "
                         "their rows. Far-out rows join last, one at a time.\n"
                         "- **Complete**: the distance between two groups is the largest over all pairs "
                         "of their rows. Groups stay compact; only the most extreme rows join last.")
            elif method == "Classification":
                # Side by side, both halves stretch to the taller one and the radio spreads its
                # options over that height, so tops and bottoms line up. Flex stretch, not
                # height="stretch": when a narrow column wraps the settings below the radio,
                # each keeps its own height instead of overlapping the expander.
                st.html("<style>"
                        ".st-key-classifier_row{align-items:stretch}"
                        ".st-key-analysis_control_classifier{flex:1 1 auto}"
                        ".st-key-analysis_control_classifier .stRadio{height:100%;display:flex;flex-direction:column}"
                        ".st-key-analysis_control_classifier [data-testid='stRadioGroup']"
                        "{flex:1 1 auto;display:flex;flex-direction:column;justify-content:space-between}"
                        "</style>")
                with st.container(horizontal=True, key="classifier_row"):
                    with st.container():
                        classification_method = st.radio("Classifier", CLASSIFIER_OPTIONS, key="analysis_control_classifier")
                    params = st.container(gap=None)
                advanced_params = st.container()   # full width, below the classifier row
                classifier_params = classifier_hyperparams_widget(
                    classification_method, params, advanced_params)

with col2:
    if upload_complete:
        data_export_ready = False
        # Above the filters, which get its features; nothing is drawn until its button opens it.
        custom_categories_widget(
            df, categorical_cols, unique_row_id_col,
            {*raw.columns, unique_row_id_col}, file_generation())
        # A new frame, never the stored one. vis_df also feeds the export's filter
        # capture, so the created columns must be in it; analysis_columns stays the file's.
        st.session_state.vis_df = add_custom_categories(df, created)
        categorical_cols = [*categorical_cols, *(d["name"] for d in created)]
        # A band column describes its own source: see the two guards below.
        cut_from = {d["name"]: d["source"] for d in created if "cuts" in d}
        filtered_df = filters_widget(st.session_state.vis_df, categorical_cols)
        # Offer encoding controls supported by the selected plot.
        point_based = method not in ["Feature Histogram", "Classification", "Hierarchical Clustering",
                                     "Correlation Matrix"]
        color_based = method not in [ "Classification"]
        separate_by_available = method in ["Feature Comparison", "Feature Histogram", "Dimension Reduction", "Phasor Plot", "2D Feature Distribution", "Correlation Matrix"]
        # Feature Comparison preserves group identity on the x axis when subcolor is used.
        subcolor_available = method in ["Feature Comparison"]
        # Collapse averages replicate measurements within each color group; Phasor
        # draws those means over its cells instead of replacing them.
        collapse_available = method in ["Feature Comparison", "2D Feature Distribution", "Phasor Plot",
                                         "Hierarchical Clustering", "Correlation Matrix"]
        fig = None
        if not filtered_df.empty:
            # Explore mode shares the 2D plot's grouping, which picks its matrices, and keeps
            # the point controls in place, greyed out.
            explore = method == "Correlation Matrix"
            color_by, opacity_by, shape_by, separate_by, subcolor_by, collapse_by = visual_encoding_channels_widget(
                filtered_df, categorical_cols, color_based=color_based,
                point_based=point_based or explore, separate_by_available=separate_by_available,
                subcolor_available=subcolor_available, collapse_available=collapse_available,
                separate_by_mode={"Dimension Reduction": "facets", "Phasor Plot": "subplots",
                                  "2D Feature Distribution": "distribution",
                                  "Feature Histogram": "histogram",
                                  "Hierarchical Clustering": "heatmap",
                                  "Correlation Matrix": "distribution"}.get(method, "sections"),
                explore=explore,
            )
            if explore:
                opacity_by = shape_by = None
            # Keep any notices about channels dropped by collapse beside their controls.
            collapse_note = st.container()
            if method == "Feature Comparison":
                for _col in [*color_by, separate_by]:
                    if _col and cut_from.get(_col) == selected_var:
                        collapse_note.warning(
                            f"{code_span(_col)} holds ranges of {code_span(selected_var)} itself, so its "
                            f"groups differ in {code_span(selected_var)} by construction.")
            # Category selector and analysis controls precede the full-size plot.
            bivar_display_area = st.container() if method in bivar_methods else None

            # Use complete observations for means, counts, and every downstream model.
            selected_columns = []
            if method in univar_methods and selected_var != "Select":
                selected_columns = [selected_var]
            elif method == "2D Feature Distribution" and selected_x != "Select" and selected_y != "Select":
                selected_columns = [selected_x, selected_y]
            elif method == "Hierarchical Clustering":
                selected_columns = list(selected_features)
            # The rows Explore mode correlated, which the 2D plot then thins per pair.
            shown_df = filtered_df
            if selected_columns:
                filtered_df = filtered_df.dropna(subset=selected_columns)

            plot_df = filtered_df
            plot_row_id_col, plot_row_id_label = unique_row_id_col, row_id_label
            # Correlation Matrix pairs its features itself, so it drops no rows first. Its
            # replicate means are taken inside Color by and Separate by, as the opened 2D
            # plot takes them, so equal labels in two groups never merge.
            if collapse_by and (selected_columns or method == "Correlation Matrix") and not plot_df.empty:
                plot_df, plot_row_id_col, _varied = collapse_rows(
                    filtered_df, collapse_by, [*color_by, separate_by],
                    unique_row_id_col)
                plot_row_id_label = collapse_by
                _channels, _dropped = drop_varying_channels(
                    {"shape": shape_by, "opacity": opacity_by,
                     "subcolor": subcolor_by}, _varied)
                shape_by = _channels["shape"]
                opacity_by = _channels["opacity"]
                subcolor_by = _channels["subcolor"]
                with collapse_note:
                    for _role, _col in _dropped.items():
                        st.caption(dropped_channel_note(_role, collapse_by, _col))

            # Choose the result column after collapse and before fitting so a
            # previous annotation remains available as an input and in the CSV.
            label_column = (available_label_column(plot_df.columns, EXPORT_METHODS[method][0])
                            if method in EXPORT_METHODS else None)

            if method in univar_methods and selected_var != "Select":
                if len(filtered_df) > 0:
                    if method == "Feature Comparison":
                        # Share saved group-order keys with the controls below the plot.
                        session_key_sep, session_key_cmp = get_visual_group_keys(plot_df, selected_var, color_by, separate_by)

                        current_custom_order = {}
                        if session_key_sep in st.session_state:
                            current_custom_order['separate_groups'] = st.session_state[session_key_sep]
                        if session_key_cmp in st.session_state:
                            current_custom_order['compare_groups'] = st.session_state[session_key_cmp]

                        fig = feature_comparison_plot(
                            plot_df, unique_row_id_col=plot_row_id_col, selected_var=selected_var,
                            color_by=color_by, opacity_by=opacity_by, shape_by=shape_by,
                            separate_by=separate_by, colormap=st.session_state.plot_colormap,
                            effect_size_method=selected_effect_size_method,
                            mean_or_median=mean_or_median, statistical_test=statistical_test,
                            custom_order=current_custom_order, subcolor_by=subcolor_by,
                            row_id_label=plot_row_id_label, collapse_by=collapse_by,
                            source_df=filtered_df, source_row_id_col=unique_row_id_col,
                            source_row_id_label=row_id_label)

                    elif method == "Feature Histogram":
                        col_log, col_gmm = st.columns([0.15, 0.85])
                        with col_log:
                            log_x = st.checkbox("Log X", value=False, key=f"log_x_hist_{selected_var}")
                        with col_gmm:
                            apply_gmm = st.checkbox("Apply Gaussian Mixture Model", value=False, key="analysis_control_apply_gmm", help="Fit Gaussian Mixture Models\
                            for each separation category and color group on the selected feature with 1 to 5 components (fit on raw distribution, not on the histograms). \
                            Choose the one in which all the components are at least of x% weight and has the lowest BIC score. \
                            The default x% is 10%.")

                        # Log transform consistent with distribution_2d.py.
                        if log_x:
                            plot_df, _skipped_log = log10_columns(plot_df, [selected_var])
                            if _skipped_log:
                                st.error(log_negative_error(selected_var))
                                log_x = False
                        if apply_gmm:
                            fig, gmm_df = feature_gmm_plot(plot_df, selected_var, color_by, colormap=st.session_state.plot_colormap, log_x=log_x, separate_by=separate_by, label_column=label_column)
                            data_export_ready = True
                        else:
                            fig = feature_histogram_plot(plot_df, selected_var, color_by, colormap=st.session_state.plot_colormap, log_x=log_x, separate_by=separate_by)
                else:
                    st.write(f"No data available after removing rows with missing values {sad_emoji}")
            elif method in bivar_methods:
                if "2D" in method and selected_x != "Select" and selected_y != "Select":
                    if len(filtered_df) > 0:
                        fig, table_md, gmm_df = feature_2d_distribution_plot(
                            plot_df, unique_row_id_col=plot_row_id_col,
                            selected_x=selected_x, selected_y=selected_y, color_by=color_by,
                            shape_by=shape_by, opacity_by=opacity_by, colormap=st.session_state.plot_colormap,
                            row_id_label=plot_row_id_label, separate_by=separate_by,
                            analysis_options=_distribution_options(selected_x, selected_y),
                            label_column=label_column)
                        data_export_ready = _distribution_options(selected_x, selected_y)["fit_gmm"]
                    else:
                        st.write(f"No data available after removing rows with missing values {sad_emoji}")
                elif method == "Phasor Plot":
                    if selected_channel is not None and selected_harmonic is not None and f is not None:
                        g_col, s_col, _harmonic_label = phasor_columns(selected_channel, selected_harmonic)
                        if g_col not in filtered_df.columns or s_col not in filtered_df.columns:
                            st.error(f"Required phasor columns ({g_col}, {s_col}) not found in your data. {sad_emoji}")
                        elif filtered_df[[g_col, s_col]].dropna().empty:
                            st.info("No complete G/S observations remain after filtering.")
                        else:
                            fig, _ = phasor_plot(
                                filtered_df, unique_row_id_col=unique_row_id_col,
                                selected_channel=selected_channel,
                                color_by=color_by, shape_by=shape_by, opacity_by=opacity_by,
                                colormap=st.session_state.plot_colormap, f=f,
                                harmonic=selected_harmonic, row_id_label=row_id_label,
                                separate_by=separate_by, collapse_by=collapse_by)
                    else:
                        st.write("Your data does not contain the required features for phasor plot.")

            elif method == "Correlation Matrix":
                # One group's matrix at a time, holding the r values the 2D plot shows for it.
                _pages = correlation_pages(plot_df, color_by, separate_by)
                matrix_page = (matrix_page_widget(_pages, color_by, separate_by)
                               if color_by or separate_by else None)
                fig = correlation_matrix_plot(
                    plot_df, selected_features, _pages[matrix_page], page=matrix_page,
                    font_size=st.session_state.plot_axis_label_size - 2,
                    legend_size=st.session_state.plot_legend_size, collapse_by=collapse_by)

            elif method in multivar_methods:
                if method == "Dimension Reduction":
                    if len(selected_features) < 2:
                        st.write("Please select at least two features for dimension reduction methods like PCA or UMAP.")
                    else:
                        filtered_df = filtered_df[filtered_df[selected_features].notna().all(axis=1)]

                        if len(filtered_df) > 0:
                            try:
                                fig = dimension_reduction_plot(
                                    filtered_df, unique_row_id_col=unique_row_id_col,
                                    selected_features=selected_features,
                                    colored_by=color_by, opacity_by=opacity_by, shape_by=shape_by,
                                    colormap=st.session_state.plot_colormap, method=dr_method,
                                    hyperParam_dict=hyperParam_dict, row_id_label=row_id_label,
                                    separate_by=separate_by,
                                )
                            except Exception as e:
                                st.error(f"Dimension reduction failed: {e}. Check that selected features don't contain constant or all-NaN columns. {sad_emoji}")
                                fig = None
                        else:
                            st.write(f"No data available after removing rows with missing values {sad_emoji}")
                elif method == "Classification":
                    error_msg, df_classify, sampling_method, apply_class_weight, threshold_method, splits, split_by, n_folds = classifier_options_widget(
                        filtered_df,
                        categorical_cols,
                        selected_features=selected_features,
                        classifier=classification_method,
                        cut_from=cut_from,
                    )
                    if error_msg:
                        st.error(error_msg)
                    else:
                        error_msg, results = classification_result(
                            st.session_state, df_classify, classification_method, splits,
                            sampling_method, apply_class_weight, threshold_method, classifier_params,
                            group_by=split_by, n_folds=n_folds)
                        if error_msg:
                            st.error(f"{error_msg} {sad_emoji}")
                        else:
                            @st.fragment
                            def _render_classification_results(results):
                                # Reuse the fitted model for styling changes and
                                # keep the exported script's styling in sync.
                                classification_plot_widget(results, classification_method, threshold_method)
                                _export_script_button(method, uploaded_file, categorical_cols, color_by, opacity_by, shape_by, separate_by, subcolor_by,
                                                      delimiter=delimiter,
                                                      classification_method=classification_method, splits=splits,
                                                      sampling_method=sampling_method, class_weight=apply_class_weight,
                                                      threshold_method=threshold_method, classifier_params=classifier_params,
                                                      group_by=split_by, n_folds=n_folds,
                                                      selected_features=selected_features,
                                                      classify_classes=df_classify['classes'].unique().tolist())

                            _render_classification_results(results)
                elif method == "Hierarchical Clustering":
                    fig = hierarchical_clustering_plot(
                        plot_df, list(selected_features), color_by, linkage_method.lower(),
                        distance=distance.lower(), row_id_col=plot_row_id_col, row_id_label=plot_row_id_label,
                        colormap=st.session_state.plot_colormap,
                        font_size=st.session_state.plot_axis_label_size - 2,
                        legend_size=st.session_state.plot_legend_size,
                        show_counts=st.session_state.get("plot_show_group_counts", False))

            if fig is not None:
                if data_export_ready:
                    export_frame = gmm_df
                    fit_settings = dict(
                        max_components=st.session_state.get("fit_gmm_max_components", 3),
                        min_weight=st.session_state.get("fit_gmm_min_weight_threshold", .1))
                    if method == "Feature Histogram":
                        fit_settings.update(log_x=log_x, intersection=st.session_state.get("intersection_threshold", False))
                    else:
                        options = _distribution_options(selected_x, selected_y)
                        # Zero or negative values make 2D skip the requested log transform.
                        # Describe the scale actually used for these means.
                        fit_settings.update(
                            log_x=options["log_x"] and not (plot_df[selected_x] <= 0).any(),
                            log_y=options["log_y"] and not (plot_df[selected_y] <= 0).any())
                    export_context = dict(
                        dataset=(getattr(uploaded_file, "name", None), getattr(uploaded_file, "file_id", None)),
                        features=selected_columns, color_by=color_by, separate_by=separate_by,
                        collapse_by=collapse_by, fit=fit_settings,
                        categorical_filters=_collect_categorical_filters(categorical_cols, st.session_state.vis_df),
                        numerical_filters=_collect_numerical_filters())

                # Colormap, group counts and section-header sizes require rebuilding the
                # figure. Point and legend sizes can be restyled within the fragment.
                def _plot_build_params():
                    return (
                        st.session_state.plot_colormap,
                        st.session_state.get("plot_show_group_counts", False),
                        st.session_state.plot_axis_label_size,
                        # Its colour bar and the room above its legend are sized from the legend size.
                        st.session_state.plot_legend_size if method == "Hierarchical Clustering" else None,
                        _distribution_options(selected_x, selected_y)
                        if method == "2D Feature Distribution" else None,
                    )

                _build_params = _plot_build_params()

                @st.fragment
                def _render_plot_and_controls(base_fig, build_params):
                    # A colormap, group-count or axis-label change left base_fig stale.
                    # Rebuild before copying and drawing it (0.7 s at 200k points);
                    # Streamlit 1.64+ keeps the widgets this run has not rendered yet.
                    if _plot_build_params() != build_params:
                        st.rerun(scope="app")
                    # Styling mutates traces and adds legend entries; copy the base figure
                    # so fragment reruns do not accumulate those changes.
                    fig = go.Figure(base_fig)
                    phasor_category = None
                    component_tables = None
                    component_table_layout = None
                    display_table = table_md if method == "2D Feature Distribution" else None
                    if method == "2D Feature Distribution":
                        meta = fig.layout.meta if isinstance(fig.layout.meta, dict) else {}
                        if "gmm_component_tables" in meta:
                            # Every level's tables reach the editor; the grid shows them all.
                            component_tables = meta["gmm_component_tables"]
                            display_table = meta["distribution_statistics"]
                            if separate_by:
                                def component_table_layout(editor):
                                    return render_distribution_component_tables(
                                        component_tables, separate_by, editor)
                        distribution_controls(selected_x, selected_y)
                    if method == "Phasor Plot" and separate_by:
                        phasor_category = phasor_category_widget(
                            fig.layout.meta["phasor_categories"], separate_by)
                        select_phasor_category(fig, phasor_category)
                    # A promotion swaps slot contents before styling, so the main
                    # slot's points take the full size wherever they came from.
                    focus_key = FACET_FOCUS_KEYS.get(method)
                    facet_focus = None
                    if focus_key is not None:
                        facet_focus = facet_focus_selection(fig, focus_key)
                        focus_facet_figure(fig, facet_focus)
                    if method == "2D Feature Distribution" and facet_focus is not None:
                        # The main plot lists every panel's statistics; a promoted panel only its own.
                        display_table = meta["distribution_level_statistics"][facet_focus]
                    fig = apply_plot_styling(fig, st.session_state.plot_point_size, st.session_state.plot_axis_label_size, st.session_state.plot_legend_size)
                    if method == "Hierarchical Clustering":
                        # The bar legend's column titles follow the legend size.
                        fig.update_layout(legend_grouptitlefont_size=st.session_state.plot_legend_size)
                    if method == "Correlation Matrix":
                        # Its colour bar is the legend.
                        fig.update_coloraxes(colorbar_tickfont_size=st.session_state.plot_legend_size,
                                             colorbar_title_font_size=st.session_state.plot_legend_size)
                        # The names keep the size fitted to the feature count.
                        fig.update_xaxes(tickfont_size=fig.layout.meta["label_size"])
                        fig.update_yaxes(tickfont_size=fig.layout.meta["label_size"])
                    facet_event = None
                    # A chart past the server's message limit or the browser's string
                    # limit would only show a raw error; explain it and keep the controls.
                    # Explore mode draws one group's matrix whatever Separate by holds.
                    size_message = figure_size_message(
                        fig, separated=bool(separate_by) and method != "Correlation Matrix")
                    if size_message:
                        st.error(size_message)
                    elif method == "2D Feature Distribution":
                        if separate_by:
                            facet_event = dimension_reduction_chart(
                                fig,
                                key=f"plot_chart_2d_{method}{facet_chart_suffix(focus_key)}",
                                container_key="distribution_facet_plot",
                                meta_key="distribution_facet_layout",
                                on_select="rerun", selection_mode="points")
                        else:
                            square_2d_plot(fig, key=f"plot_chart_2d_{method}")
                    elif method == "Dimension Reduction":
                        facet_event = dimension_reduction_chart(
                            fig, key=f"plot_chart_{method}{facet_chart_suffix(focus_key)}",
                            on_select="rerun", selection_mode="points")
                    elif method == "Phasor Plot":
                        phasor_chart(fig, key=f"plot_chart_{method}")
                    elif method == "Correlation Matrix":
                        clickable = any(trace.type != "heatmap" for trace in fig.data)
                        # Above the matrix, which can run several screens down.
                        st.caption(
                            "Pearson r on "
                            + (f"the {code_span(collapse_by)} means; each pair uses the means"
                               if collapse_by else "untransformed values; each pair uses the rows")
                            + " where both features have values. "
                            + ("Click a cell to open that pair's plot." if clickable
                               else "Pick fewer features to make the cells clickable."))
                        _few = few_points_note(fig.layout.meta["fewest_pairs"])
                        if _few:
                            st.warning(_few)
                        # As wide as its column names need; a narrower panel scrolls sideways.
                        # Clickable cells show the pointer, not Plotly's drag crosshair.
                        _min_width = fig.layout.meta["min_width_px"]
                        _cursor = ".st-key-explore_matrix .nsewdrag{cursor:pointer}" if clickable else ""
                        st.html(f"<style>.st-key-explore_matrix{{overflow-x:auto}}"
                                f".st-key-explore_matrix>div{{min-width:{_min_width}px}}{_cursor}</style>")
                        with st.container(key="explore_matrix"):
                            _pair = clicked_pair(dimension_reduction_chart(
                                fig, key=f"plot_chart_{method}",
                                on_select="rerun", selection_mode="points"), selected_features)
                        if _pair:
                            # The pickers are already drawn; the next run sets them first.
                            # The fragment's last lines rerun the app for it.
                            st.session_state["_matrix_pair"] = _pair
                            st.session_state["_plot_needs_rebuild"] = True
                            # The opened plot repeats this cell's r while what it rests on holds.
                            st.session_state["_matrix_origin"] = (
                                *_pair, matrix_page,
                                _matrix_setup(shown_df.index, collapse_by, color_by, separate_by))
                            if separate_by:
                                # Open on the clicked group's own panel, named as the grid names it.
                                _value = plot_df[separate_by].iloc[_pages[matrix_page][0]]
                                _focus = FACET_FOCUS_KEYS["2D Feature Distribution"]
                                st.session_state[_focus] = "N/A" if pd.isna(_value) else str(_value)
                                st.session_state[f"{_focus}_column"] = separate_by
                    elif method == "Hierarchical Clustering":
                        hierarchical_clustering_chart(fig, key=f"plot_chart_{method}")
                    else:
                        st.plotly_chart(fig, width='stretch', key=f"plot_chart_{method}")
                    if method == "2D Feature Distribution":
                        # Opened from an Explore mode cell: repeat that cell's r and say why this
                        # plot's differs, until the pair (either way round), rows or grouping it
                        # rests on changes.
                        _origin = st.session_state.get("_matrix_origin")
                        if _origin and (set(_origin[:2]) != {selected_x, selected_y} or _origin[5] != _matrix_setup(
                                shown_df.index, collapse_by, color_by, separate_by)):
                            del st.session_state["_matrix_origin"]
                        elif _origin:
                            _logs = _distribution_options(selected_x, selected_y)
                            # The plot drops cells missing X or Y before averaging, so its means
                            # differ only where a cell of the clicked group has one but not both.
                            _apart = False
                            if collapse_by:
                                _rows = correlation_pages(shown_df, color_by, separate_by).get(
                                    _origin[4], slice(None))
                                _missing = shown_df[[selected_x, selected_y]].iloc[_rows].isna()
                                _apart = bool((_missing[selected_x] != _missing[selected_y]).any())
                            _note = explore_r_note(
                                _origin[2], _origin[3], collapse_by, _origin[4], averaged_apart=_apart,
                                logged=_logs["log_x"] or _logs["log_y"])
                            if _note:
                                st.caption(_note)
                    if method == "2D Feature Distribution" and display_table:
                        # Keyed for the style that shows its names as plain, coloured text.
                        with st.container(key="distribution_statistics"):
                            st.markdown(display_table, unsafe_allow_html=True)
                    if method == "Feature Histogram":
                        if data_export_ready and "gmm_component_tables" in fig.layout.meta:
                            component_tables = fig.layout.meta["gmm_component_tables"]

                            def component_table_layout(editor):
                                return render_histogram_summaries(fig, component_editor=editor)
                        else:
                            render_histogram_summaries(fig)
                    derived_export, export_names_valid = None, True
                    if data_export_ready:
                        has_assignments = label_column in export_frame and export_frame[label_column].notna().any()
                        # Reserve the tables above the shared name/download row.
                        names_area = st.container()
                        column_name_area = None
                        if has_assignments:
                            # The button keeps its full label; the name box takes the rest, or
                            # sits above it when the column is narrow.
                            name_row = st.container(horizontal=True, vertical_alignment="bottom")
                            column_name_area, download_area = name_row.container(), name_row.container(width="content")
                        with names_area:
                            derived_export, export_names_valid = export_labels_widget(
                                export_frame, label_column, method=method, context=export_context,
                                component_tables=component_tables, component_table_layout=component_table_layout,
                                column_name_container=column_name_area)
                        if has_assignments:
                            _, filename, download_label = EXPORT_METHODS[method]
                            csv_data = (apply_export_labels(export_frame, label_column, derived_export).to_csv(index=False)
                                        if export_names_valid else "")
                            with download_area:
                                st.download_button(label=download_label, data=csv_data, file_name=filename,
                                                   mime="text/csv", key=f"derived_data_{method}",
                                                   disabled=not export_names_valid)
                    if method == "Feature Comparison":
                        reorder_x_axis_widget(filtered_df, selected_var, color_by, separate_by)

                    # Plot styling widgets write to session state via key=, so
                    # Streamlit reruns on change.
                    # Explore mode's matrix is a way into the 2D plot: no styling of its own
                    # (it follows the font sizes set there) and no script export.
                    if method != "Correlation Matrix":
                        st.subheader("📊 Plot Styling")
                        show_colormap = len(color_by) > 0
                        plot_config_widget(point_based=point_based, show_colormap=show_colormap,
                                           show_count_toggle=show_colormap or method == "Feature Histogram" or (
                                               method in ("Dimension Reduction", "Phasor Plot", "2D Feature Distribution") and bool(separate_by)))

                    _extra = {"derived_export": derived_export, "export_names_valid": export_names_valid}
                    if method in univar_methods:
                        _extra["selected_var"] = selected_var
                        if method == "Feature Comparison":
                            _extra["effect_size_method"] = selected_effect_size_method
                            _extra["mean_or_median"] = mean_or_median
                            _extra["statistical_test"] = statistical_test
                            _extra["collapse_by"] = collapse_by
                        elif method == "Feature Histogram":
                            _extra["log_x"] = log_x
                            try:
                                _extra["apply_gmm"] = apply_gmm
                            except NameError:
                                _extra["apply_gmm"] = False
                    elif method in bivar_methods:
                        if "2D" in method:
                            _extra["selected_x"] = selected_x
                            _extra["selected_y"] = selected_y
                            _extra["collapse_by"] = collapse_by
                            _extra["facet_focus"] = facet_focus
                        elif method == "Phasor Plot":
                            _extra["selected_channel"] = selected_channel
                            _extra["phasor_harmonic"] = selected_harmonic
                            _extra["phasor_f"] = f
                            _extra["phasor_category"] = phasor_category
                            _extra["collapse_by"] = collapse_by
                    elif method == "Dimension Reduction":
                        _extra["selected_features"] = selected_features
                        _extra["dr_method"] = dr_method
                        _extra["hyperParam_dict"] = hyperParam_dict
                        _extra["facet_focus"] = facet_focus
                    elif method == "Hierarchical Clustering":
                        _extra["selected_features"] = list(selected_features)
                        _extra["linkage"] = linkage_method.lower()
                        _extra["distance"] = distance.lower()
                        _extra["collapse_by"] = collapse_by
                    if method != "Correlation Matrix":
                        _export_script_button(method, uploaded_file, categorical_cols, color_by, opacity_by, shape_by, separate_by, subcolor_by, delimiter=delimiter, **_extra)

                    # Requests raised by this run's widgets (the reorder flag, a palette
                    # pruned by plot_config_widget, a facet click) are known only here.
                    rebuild = (st.session_state.pop("_plot_needs_rebuild", False)
                               or _plot_build_params() != build_params)
                    # A click on the grid only changes which slot draws what, so
                    # it redraws the same figure rather than rebuilding it. Read
                    # it either way: the click is handled once, whoever reruns.
                    promoted = focus_key is not None and facet_click_focus(
                        fig, facet_event, focus_key)
                    if rebuild or promoted:
                        st.rerun(scope="app" if rebuild else "fragment")

                if bivar_display_area is not None:
                    with bivar_display_area:
                        _render_plot_and_controls(fig, _build_params)
                else:
                    _render_plot_and_controls(fig, _build_params)

        else:
            st.markdown(f"<h5 style='text-align: center; color: {message_color('#b91c1c', 'red')}'>No data available after filtering {sad_emoji}</h5>", unsafe_allow_html=True)

    elif uploaded_file is None:
        st.info("**Upload a dataset to get started**: your own table or one from "
                f"[Data Extraction]({extraction_link}). You'll check how its columns are read before any plot {happy_emoji}.")


# A closing review may trigger another rerun when method availability changes.
# Keep settings until every analysis widget has rendered, then resume normal cleanup.
st.session_state.pop("_review_preserve_controls", None)
# Show a save toast only now: a toast shown in a rerun-interrupted run unmounts unseen.
show_review_toast()
