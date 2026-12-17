import re

import streamlit as st
from streamlit_sortables import sort_items

from src.column_roles import code_span
from src.emojis import sad_emoji
from src.natural_sort import natural_tuple_sort
from src.vis.dimension_facets import as_facet_key, facet_focus_from_click
from src.vis.plot_defaults import (
    DEFAULT_AXIS_LABEL_FONT_SIZE,
    DEFAULT_COLORMAP,
    DEFAULT_LEGEND_FONT_SIZE,
    DEFAULT_POINT_SIZE,
)
from src.widgets.analysis_widget_state import (
    categorical_default,
    control_default,
    number_input_default,
    preserve_analysis_controls,
)
from src.widgets.encoding_state import (
    POINT_MODES,
    color_multiselect_label,
    initial_point_encoding,
    point_encoding_channels,
    prune_to_options,
    resolve_point_mode,
)
from src.widgets.laser_rate_widget import laser_rate_input

# Explicit keys preserve selections when labels or option lists change.
COLOR_BY_KEY = "vis_encoding_color_by"
POINT_MODE_KEY = "vis_encoding_point_mode"
_LAST_POINT_MODE_KEY = "vis_encoding_last_point_mode"
# 2D Feature Distribution and Phasor Plot share this Opacity | Shape mode.
FD_POINT_MODE_KEY = "vis_encoding_fd_point_mode"
_FD_LAST_POINT_MODE_KEY = "vis_encoding_fd_last_point_mode"
FD_POINT_MODES = ("opacity", "shape")

# Point encodings share a selection across point-based methods. Methods without
# this picker allow Streamlit to clear it through normal widget cleanup.
PICKER_COL_KEY = "vis_encoding_picker_col"
# Other point-based methods still offer an independent opacity picker.
OPACITY_BY_KEY = "vis_encoding_opacity_by"

# Collapse controls row aggregation and is not passed to get_point_visual_mappings.
COLLAPSE_BY_KEY = "vis_encoding_collapse_by"
# What Separate by and Color by do in Explore mode: one matrix per group, as the 2D plot
# fits one r per group.
_EXPLORE_GROUPING_HELP = ("One matrix per Separate by value and Color by group, holding the r "
                          "values the 2D plot shows for that group; pick one above the matrix. "
                          "Clear both for one matrix over every row.")
# Histogram owns its section choice independently of FC and FD.
HISTOGRAM_SEPARATE_BY_KEY = "vis_encoding_histogram_separate_by"
HISTOGRAM_BIN_WIDTH_PREFIX = "analysis_control_hist_bin_width_"

# Dimension Reduction owns its facet layout independently of FC's sections.
DR_SEPARATE_BY_KEY = "vis_encoding_dr_separate_by"
DR_FACET_KEYS = (DR_SEPARATE_BY_KEY,)
PHASOR_SEPARATE_BY_KEY = "vis_encoding_phasor_separate_by"
PHASOR_CATEGORY_KEY = "vis_encoding_phasor_category"
_PHASOR_CATEGORY_COLUMN_KEY = "vis_encoding_phasor_category_column"
_PHASOR_LAST_CATEGORY_KEY = "vis_encoding_phasor_last_category"
FD_SEPARATE_BY_KEY = "vis_encoding_fd_separate_by"
# Explore mode's matrix page, kept like the Phasor category while the matrix is hidden.
MATRIX_PAGE_KEY = "vis_encoding_matrix_page"
_MATRIX_PAGE_COLUMN_KEY = "vis_encoding_matrix_page_column"
_MATRIX_LAST_PAGE_KEY = "vis_encoding_matrix_last_page"
SEPARATION_KEYS = (*DR_FACET_KEYS, PHASOR_SEPARATE_BY_KEY, PHASOR_CATEGORY_KEY,
                   _PHASOR_CATEGORY_COLUMN_KEY, _PHASOR_LAST_CATEGORY_KEY,
                   MATRIX_PAGE_KEY, _MATRIX_PAGE_COLUMN_KEY, _MATRIX_LAST_PAGE_KEY,
                   FD_SEPARATE_BY_KEY, FD_POINT_MODE_KEY, _FD_LAST_POINT_MODE_KEY,
                   HISTOGRAM_SEPARATE_BY_KEY)

# Each grid remembers the panel it promoted into the main slot, and the click
# that promoted it. Plotly dims everything outside a selection and selection
# state cannot be written through Session State, so a handled click moves the
# chart key instead, remounting the chart without the selection.
FACET_FOCUS_KEYS = {"2D Feature Distribution": "vis_facet_focus_2d",
                    "Dimension Reduction": "vis_facet_focus_dr"}


def _facet_focus_block(fig):
    meta = fig.layout.meta
    return (meta.get("facet_focus") or {}) if isinstance(meta, dict) else {}


def facet_focus_selection(fig, state_key):
    """The promotion to draw: the stored one while this grid still offers it.

    A level a filter removed, or a different separation column, forgets it —
    two columns can share a value, so the level alone does not identify it.
    """

    block = _facet_focus_block(fig)
    keys = [as_facet_key(key) for key in block.get("keys") or []]
    focus = as_facet_key(st.session_state.get(state_key))
    if focus not in keys or st.session_state.get(f"{state_key}_column") != block.get("separate_by"):
        focus = None
    st.session_state[state_key] = focus
    st.session_state[f"{state_key}_column"] = block.get("separate_by")
    return focus


def facet_chart_suffix(state_key):
    """The handled-click counter that keeps a clicked chart from staying dimmed."""
    return f"_{st.session_state.get(f'{state_key}_nonce', 0)}"


def facet_click_focus(fig, event, state_key):
    """Store what a click asks of the grid. True when it must be drawn again.

    Clicking the promoted panel changes nothing and still redraws: the chart has
    to be remounted for Plotly to stop dimming everything the click left out.
    """

    selection = getattr(event, "selection", None) if event is not None else None
    points = (selection or {}).get("points") or []
    mark = tuple((point.get("curve_number"), point.get("point_index")) for point in points)
    if mark == st.session_state.get(f"{state_key}_click"):
        return False
    st.session_state[f"{state_key}_click"] = mark
    if not mark:
        return False
    st.session_state[state_key] = facet_focus_from_click(
        fig, selection, st.session_state.get(state_key))
    st.session_state[f"{state_key}_nonce"] = st.session_state.get(f"{state_key}_nonce", 0) + 1
    return True


def _retain_category(category_key, last_category_key):
    """A single-category view always keeps one category selected."""
    category = st.session_state.get(category_key)
    if category is None:
        st.session_state[category_key] = st.session_state.get(last_category_key)
    else:
        st.session_state[last_category_key] = category


def _category_widget(categories, separate_by, category_key, column_key, last_category_key,
                     label=None):
    """Select from plot-provided category order with state scoped to one method.

    ``separate_by`` identifies the grouping: a new one starts again from the first category.
    """
    if not categories:
        return None
    previous_column = st.session_state.get(column_key)
    category = st.session_state.get(category_key)
    if previous_column != separate_by or category not in categories:
        category = categories[0]
    st.session_state[category_key] = category
    st.session_state[last_category_key] = category
    st.session_state[column_key] = separate_by
    label = label or f"{separate_by} category"
    # A segment's label is Markdown, where a combined value such as ctrl::mouse::day1
    # draws ":mouse:" as an emoji; the dropdown shows every value as typed.
    if len(categories) <= 6 and not any(re.search(r":[\w+-]+:", str(c)) for c in categories):
        return st.segmented_control(
            label, categories, selection_mode="single", key=category_key,
            on_change=_retain_category, args=(category_key, last_category_key),
            width="stretch")
    return st.selectbox(label, categories, key=category_key,
                        on_change=_retain_category, args=(category_key, last_category_key))


def phasor_category_widget(categories, separate_by):
    """Switch the full-size Phasor view directly below the encoding controls."""
    return _category_widget(categories, separate_by, PHASOR_CATEGORY_KEY,
                            _PHASOR_CATEGORY_COLUMN_KEY, _PHASOR_LAST_CATEGORY_KEY)


def matrix_page_widget(pages, color_by, separate_by):
    """Pick which group's matrix Explore mode draws, named as the 2D plot names groups."""
    label = " × ".join(part for part in (separate_by, "::".join(color_by)) if part)
    # A label is Markdown: color_by [treatment, mouse, day] would draw ":mouse:" as an emoji.
    if re.search(r":[\w+-]+:", label):
        label = code_span(label)
    return _category_widget(list(pages), (separate_by, *color_by), MATRIX_PAGE_KEY,
                            _MATRIX_PAGE_COLUMN_KEY, _MATRIX_LAST_PAGE_KEY, label=label)


def _pruned_selectbox(label, options, key, **kwargs):
    """Preserve a keyed selection while clearing values absent from current options.

    Filters and grouping controls change these lists. Prune before rendering so
    Streamlit never receives a saved value that its selectbox cannot offer.
    """
    # Assigned on every run: a control coming back from hiding is drawn empty in the
    # browser, though its value still applies, unless this run assigns its key.
    st.session_state[key] = prune_to_options(st.session_state.get(key), options)
    return st.selectbox(label, options, index=None,
                        placeholder="Choose an option...", key=key, **kwargs)


def _picker_selectbox(label, options, **kwargs):
    """Select the column shared by the point-encoding modes."""
    return _pruned_selectbox(label, options, PICKER_COL_KEY, **kwargs)


# Native labels remain available to screen readers beneath the mode selector.
PICKER_LABELS = {mode: f"{mode.title()} by" for mode in POINT_MODES}


def _retain_point_mode(mode_key=POINT_MODE_KEY, last_mode_key=_LAST_POINT_MODE_KEY,
                       modes=POINT_MODES):
    """Restore the active segment before rendering if it was deselected."""
    selected = st.session_state.get(mode_key)
    last_mode = st.session_state.get(last_mode_key)
    mode = resolve_point_mode(selected if selected in modes else None,
                              last_mode if last_mode in modes else "shape")
    st.session_state[mode_key] = mode
    st.session_state[last_mode_key] = mode


def _initialize_point_mode(mode_key=POINT_MODE_KEY, last_mode_key=_LAST_POINT_MODE_KEY,
                           modes=POINT_MODES):
    """Seed the merged mode once, from another method's Opacity by when set, so clearing
    the picker cannot bring it back."""
    if mode_key not in st.session_state and last_mode_key not in st.session_state:
        # A present shared picker owns its value, including an explicit None.
        # Retained modes record earlier initialization even after widget cleanup.
        merged_initialized = any(key in st.session_state for key in (
            POINT_MODE_KEY, _LAST_POINT_MODE_KEY, FD_POINT_MODE_KEY, _FD_LAST_POINT_MODE_KEY))
        standalone_opacity = (st.session_state.get(OPACITY_BY_KEY)
                              if not merged_initialized and PICKER_COL_KEY not in st.session_state
                              else None)
        mode, column = initial_point_encoding(st.session_state.get(PICKER_COL_KEY), standalone_opacity)
        st.session_state[mode_key] = mode
        st.session_state[PICKER_COL_KEY] = column
    _retain_point_mode(mode_key, last_mode_key, modes)


def _encoding_columns(slots, merged_point_encoding):
    """Align merged point controls, with narrow-screen scrolling inside their row."""
    if not merged_point_encoding:
        return st.columns(len(slots))

    st.html("""
        <style>
        .st-key-vis_encoding_fc_row {
            max-width: 100%;
            min-width: 0;
            overflow-x: auto;
        }
        .st-key-vis_encoding_fc_row [data-testid="stHorizontalBlock"] {
            min-width: 44rem;
            flex-wrap: nowrap;
        }
        .st-key-vis_encoding_fc_row [data-testid="stColumn"] {
            min-width: 0;
        }
        .st-key-vis_encoding_point_selector [data-testid="stButtonGroup"]
        [role="radiogroup"] {
            flex-wrap: nowrap;
        }
        /* Streamlit 1.54 draws BaseWeb segment buttons; 1.66 draws React Aria ones. */
        .st-key-vis_encoding_point_selector [data-testid="stButtonGroup"]
        [data-testid^="stBaseButton-segmented_control"],
        .st-key-vis_encoding_point_selector [data-testid="stButtonGroup"]
        [data-variant="segmented_control"] {
            font-size: 0.875rem;
            height: 1.75rem;
            min-height: 1.75rem;
            padding: 0 0.375rem;
            flex-shrink: 0;
            white-space: nowrap;
        }
        .st-key-vis_encoding_point_selector [data-testid="stButtonGroup"]
        [data-testid^="stBaseButton-segmented_control"] p {
            font-size: 0.875rem;
            white-space: nowrap;
        }
        </style>
    """)
    with st.container(key="vis_encoding_fc_row"):
        return st.columns([1.4 if slot == "picker" else 1 for slot in slots],
                          vertical_alignment="bottom")


def comparison_overlay_widget(selected_var, color_by, separate_by, collapse_by):
    """Overlay picker: None, Boxplot, or SuperPlot when Collapse by is set."""
    suffix = f"_{selected_var}_{'_'.join(color_by)}_{separate_by or ''}"
    key = f"comparison_overlay{suffix}"
    options = ["None", "Boxplot"] + (["SuperPlot"] if collapse_by else [])
    if st.session_state.get(key) not in options:
        st.session_state[key] = "None"
    with st.container(horizontal=True, vertical_alignment="center", width="content", gap="small"):
        st.caption(
            "Overlay", width="content",
            help="Boxplot summarizes the main points. Select Collapse by to enable "
                 "SuperPlot: small original observations behind the replicate means, "
                 "with mean ± SEM across those replicate means. Statistical comparisons "
                 "continue to use the main points.")
        return st.selectbox(
            "Overlay", options, key=key, label_visibility="collapsed", width=160)


def visual_encoding_channels_widget(filtered_df, categorical_cols, color_based=True, point_based=True, separate_by_available=False, subcolor_available=False, collapse_available=False, separate_by_mode="sections", explore=False):
    """Choose visual mappings and grouping independently of point decorations.

    ``explore`` is 2D Feature Distribution's Explore mode: its matrices draw no points, so
    the point decorations stay on screen greyed out, and the grouping help describes pages.
    """
    preserve_analysis_controls(st.session_state, SEPARATION_KEYS)
    histogram = separate_by_mode == "histogram"
    point_based = point_based and not histogram
    # Histogram explores variability among individual units, never replicate means.
    collapse_available = collapse_available and not histogram
    # Retain fit grouping when another method hides its controls. This runs after
    # the dataset review gate, which owns control cleanup during initial review.
    if not color_based:
        preserve_analysis_controls(st.session_state, (COLOR_BY_KEY,))
    if not collapse_available:
        preserve_analysis_controls(st.session_state, (COLLAPSE_BY_KEY,))
    distribution = separate_by_mode == "distribution"
    heatmap = separate_by_mode == "heatmap"
    subplots = separate_by_mode == "subplots"
    two_modes = distribution or subplots
    merged_point_encoding = point_based and (subcolor_available or two_modes)
    # Public self-assignment interrupts cleanup while a widget is hidden. Mode
    # survives method changes; standalone opacity remains owned by other methods.
    if POINT_MODE_KEY in st.session_state:
        st.session_state[POINT_MODE_KEY] = st.session_state[POINT_MODE_KEY]
    if merged_point_encoding and OPACITY_BY_KEY in st.session_state:
        st.session_state[OPACITY_BY_KEY] = st.session_state[OPACITY_BY_KEY]

    present_categories = list(dict.fromkeys(
        category for category in categorical_cols if category in filtered_df.columns))
    category_counts = filtered_df[present_categories].nunique()
    if histogram:
        # All missing-value representations belong to one missing category.
        category_counts += filtered_df[present_categories].isna().any()
    available_categories = [category for category in present_categories
                            if category_counts[category] > 1]
    color_by = []
    opacity_by = shape_by = separate_by = subcolor_by = collapse_by = None
    facets = separate_by_mode == "facets"
    if subplots or distribution or histogram:
        separator_key = (HISTOGRAM_SEPARATE_BY_KEY if histogram else
                         FD_SEPARATE_BY_KEY if distribution else PHASOR_SEPARATE_BY_KEY)
        st.session_state[separator_key] = prune_to_options(
            st.session_state.get(separator_key), present_categories)
    if facets:
        # Filtering to a single level must not erase a valid layout choice.
        separate_by = []
        stored = st.session_state.get(DR_SEPARATE_BY_KEY, [])
        if isinstance(stored, str):
            stored = [stored]
        elif not isinstance(stored, list):
            stored = []
        pruned = list(dict.fromkeys(prune_to_options(stored, present_categories)))[:2]
        st.session_state[DR_SEPARATE_BY_KEY] = pruned

    retained_collapse = collapse_available and st.session_state.get(COLLAPSE_BY_KEY) in present_categories
    if not available_categories and not retained_collapse and not ((facets or subplots or distribution or histogram)
                                                                  and present_categories):
        return color_by, opacity_by, shape_by, separate_by, subcolor_by, collapse_by

    if not color_based:
        return color_by, opacity_by, shape_by, separate_by, subcolor_by, collapse_by

    # Feature Comparison and FD have one wider picker slot; other point methods
    # retain independent opacity and shape controls.
    slots = []
    if separate_by_available:
        slots.append("separate")
    slots.append("color")
    if collapse_available:
        slots.append("collapse")
    if point_based:
        if not merged_point_encoding:
            slots.append("opacity")
        slots.append("picker")
    cols = _encoding_columns(slots, merged_point_encoding)
    at = {name: index for index, name in enumerate(slots)}

    if "separate" in at:
        with cols[at["separate"]]:
            if facets:
                separate_by = st.multiselect(
                    "Separate by", present_categories, key=DR_SEPARATE_BY_KEY,
                    max_selections=2,
                    select_all=False,
                    help="Choose up to two categorical columns. One selected feature "
                         "creates one column of maps. With two, the first sets rows "
                         "and the second sets columns. "
                         "All panels share one embedding.",
                )
            elif subplots or distribution or histogram:
                separate_by = _pruned_selectbox(
                    "Separate by", present_categories, key=separator_key,
                    help=(_EXPLORE_GROUPING_HELP if explore else
                          "Show a separate histogram section for each category. "
                         "Histograms and GMM fits use individual observations within each "
                         "category and color group. The separation column cannot also be "
                         "used for Color by."
                         if histogram else
                         "Show one small map per value beside a full-size overview. "
                         "Statistical models are calculated within each category and "
                         "color group after any Collapse by aggregation. The separation "
                         "column cannot also be used for Color by or Collapse by."
                         if distribution else
                         "View one category at a time in a full-size plot. Other categories "
                         "remain visible as gray context points. The separation column "
                         "cannot also be used for Color by."))
            else:
                separate_by = _pruned_selectbox(
                    "Separate by", available_categories, key="analysis_control_separate_by")

    available_for_color = [cat for cat in available_categories
                           if facets or cat != separate_by]
    if subcolor_available and retained_collapse:
        # A one-level filter must not replace a held treatment group with the
        # still-varying replicate column, which would silently retire collapse.
        for cat in st.session_state.get(COLOR_BY_KEY, []):
            if cat in present_categories and cat != separate_by and cat not in available_for_color:
                available_for_color.append(cat)

    if histogram:
        # A still-present color column can become constant after filtering. Keep
        # the user's grouping instead of choosing a different column by default.
        held_colors = st.session_state.get(COLOR_BY_KEY, [])
        available_for_color.extend(cat for cat in present_categories
                                   if cat in held_colors and cat != separate_by
                                   and cat not in available_for_color)

    # Resolve grouping before the point-encoding control. Seed and prune through
    # session state only, avoiding duplicate-default warnings from the multiselect.
    default_color = categorical_default(available_for_color)
    if COLOR_BY_KEY not in st.session_state:
        st.session_state[COLOR_BY_KEY] = default_color
    # Assigned on every run, for the same reason as in _pruned_selectbox.
    effective_color = st.session_state[COLOR_BY_KEY] = prune_to_options(
        st.session_state[COLOR_BY_KEY], available_for_color, fallback=default_color,
    )

    # Color-grouping columns can also encode shape, subcolor, or opacity.
    # Only FC's section column is excluded from this shared option list.
    available_for_decoration = (available_categories if subplots or distribution
                                else available_for_color)

    point_mode = "shape"
    if point_based:
        with cols[at["picker"]]:
            if merged_point_encoding:
                mode_key = FD_POINT_MODE_KEY if two_modes else POINT_MODE_KEY
                last_mode_key = _FD_LAST_POINT_MODE_KEY if two_modes else _LAST_POINT_MODE_KEY
                modes = FD_POINT_MODES if two_modes else POINT_MODES
                _initialize_point_mode(mode_key, last_mode_key, modes)
                # Read the mode before Color by so its label changes in this run.
                with st.container(key="vis_encoding_point_selector", gap="xxsmall"):
                    point_mode = st.segmented_control(
                        "Point encoding", modes, selection_mode="single",
                        format_func=str.title, key=mode_key,
                        on_change=_retain_point_mode, args=(mode_key, last_mode_key, modes),
                        label_visibility="collapsed", disabled=explore,
                        help=("**Opacity** varies point transparency across ordered "
                             "categories. **Shape** changes the marker for each category. "
                             "The selected column follows the active mode; clear it to "
                             "turn point encoding off." if two_modes else
                             "**Opacity** varies point transparency across ordered "
                             "categories. "
                             "**Subcolor** gives each value one color across all "
                             "x-axis groups, useful for tracking donors within "
                             "treatments. **Shape** changes the marker for each "
                             "category. The selected column follows "
                             "the active mode; clear it to turn point encoding off."),
                    )
                    column = _picker_selectbox(
                        PICKER_LABELS[point_mode], available_for_decoration,
                        disabled=explore or point_mode == "subcolor" and not effective_color,
                        label_visibility="collapsed",
                    )
                    opacity_by, shape_by, subcolor_by = point_encoding_channels(
                        point_mode, column, bool(effective_color),
                    )
            else:
                shape_by = _picker_selectbox(PICKER_LABELS["shape"],
                                             available_for_decoration, disabled=explore)

    with cols[at["color"]]:
        color_by = st.multiselect(
            color_multiselect_label(merged_point_encoding, point_mode == "subcolor"),
            available_for_color,
            key=COLOR_BY_KEY,
            select_all=False,
            help=(_EXPLORE_GROUPING_HELP if explore else
                  "Groups that share a color. Histograms and GMM fits use individual "
                 "observations within each category and color group."
                 if histogram else
                 "Groups that share a color. Statistical models are calculated within "
                 "each category and color group after any Collapse by aggregation."
                 if distribution else
                 "Groups compared along the x axis. These groups set the color too, "
                 "unless Point encoding is set to Subcolor — then that column sets the "
                 "color and these only set the x positions."
                 if subcolor_available else "Groups that share a color."),
        )

    # Subcolor requires an active grouping, including after this run's multiselect change.
    if not color_by:
        subcolor_by = None

    # Grouping narrows Collapse by, never the reverse. Decoration columns remain
    # eligible: each survives collapse when constant within the replicate group.
    if "collapse" in at:
        available_for_collapse = [cat for cat in available_for_color if cat not in color_by]
        # Filtering to one replicate must not silently drop the replicate points.
        selected_collapse = st.session_state.get(COLLAPSE_BY_KEY)
        if (selected_collapse in present_categories and selected_collapse != separate_by
                and selected_collapse not in color_by
                and selected_collapse not in available_for_collapse):
            available_for_collapse.append(selected_collapse)
        with cols[at["collapse"]]:
            collapse_by = _pruned_selectbox(
                "Collapse by", available_for_collapse, COLLAPSE_BY_KEY,
                # Explore mode first: it also has the distribution layout.
                help=("One point per value of this column inside each Color by and Separate "
                     "by group, holding the MEAN of every feature over its cells; each "
                     "group's matrix then correlates its replicate means."
                     if explore else
                     "One point per value of this column within each category and color "
                     "group, holding the MEAN X and Y of cells with both measurements. "
                     "Marginal distributions, 2D GMM, Pearson r, and regression use "
                     "these replicate points. Log transforms apply after averaging."
                     if distribution else
                     "Draw one larger, white-ringed point per value of this column within "
                     "each color group, at the MEAN g and s of its cells, over the cells. "
                     "Each cell counts equally, so it is not the phasor of the pooled "
                     "photons. The cells stay as they are."
                     if subplots else
                     "One point per value of this column, inside each x group, holding "
                     "the MEAN of the cells it covers -- so the box, the mean line and "
                     "every statistic describe replicates (dishes, patients, images) "
                     "rather than cells. Pair it with Subcolor by on the same column to "
                     "trace one replicate across every group. The SuperPlot overlay "
                     "can show the original observations behind these replicate means "
                     "and add mean ± SEM bars without changing the statistical unit."
                     if subcolor_available else
                     "One heatmap column per value of this column within each color "
                     "group, holding the MEAN of every selected feature over its cells; "
                     "the clustering then compares these means."
                     if heatmap else
                     "One point per value of this column within each color group, "
                     "holding the MEAN X and Y of cells with both measurements. "
                     "Marginal distributions, 2D GMM, Pearson r, and regression "
                     "use these replicate points. Log transforms apply after averaging."),
            )

    if "opacity" in at:
        with cols[at["opacity"]]:
            opacity_by = _pruned_selectbox("Opacity by", available_for_decoration,
                                           OPACITY_BY_KEY, disabled=explore)

    return color_by, opacity_by, shape_by, separate_by, subcolor_by, collapse_by


def umap_hyperParams_widget():
    col1, col2 = st.columns(2)
    umap_hyperParams_dict = {}
    with col1:
        n_neighbors = st.number_input(
            "n_neighbors",
            value=number_input_default(st.session_state, "analysis_control_umap_neighbors", 15),
            step=5,
            format="%d",
            key="analysis_control_umap_neighbors",
        )
        umap_hyperParams_dict["n_neighbors"] = n_neighbors
    with col2:
        min_dist = st.number_input(
            "min_dist",
            value=number_input_default(st.session_state, "analysis_control_umap_min_dist", 0.1),
            step=0.1,
            key="analysis_control_umap_min_dist",
        )
        umap_hyperParams_dict["min_dist"] = min_dist
    umap_hyperParams_dict["parallel"] = st.checkbox(
        "Parallel", key="analysis_control_umap_parallel",
        help="Use every CPU core: several times faster on large tables. UMAP can "
             "only run in parallel without a fixed random seed, so the layout changes "
             "each time it is recomputed, and an exported script will not reproduce it exactly.",
    )

    return umap_hyperParams_dict

def tsne_hyperParams_widget():
    col1, col2 = st.columns(2)
    tsne_hyperParams_dict = {}
    with col1:
        perplexity = st.number_input("perplexity", value=number_input_default(st.session_state, "analysis_control_tsne_perplexity", 15), step=10, min_value=5, max_value=1000, key="analysis_control_tsne_perplexity")
        tsne_hyperParams_dict["perplexity"] = perplexity
    with col2:
        early_exaggeration = st.number_input("early_exaggeration", value=number_input_default(st.session_state, "analysis_control_tsne_exaggeration", 1), step=1, min_value=1, max_value=15, key="analysis_control_tsne_exaggeration")
        tsne_hyperParams_dict["early_exaggeration"] = early_exaggeration
    return tsne_hyperParams_dict

def comparison_pair_widget(available_pairs):
    pair_labels = []
    for pair in available_pairs:
        if isinstance(pair, tuple) and len(pair) == 2:
            label = f"{pair[0]} vs {pair[1]}"
        else:
            label = str(pair)
        pair_labels.append(label)

    label_to_pair = dict(zip(pair_labels, available_pairs))

    selected_labels = st.multiselect(
        "Select comparison pairs",
        pair_labels,
        default=control_default(st.session_state, "compare_pairs", pair_labels),
        key="compare_pairs"
    )

    selected_pairs = [label_to_pair[label] for label in selected_labels]
    return selected_pairs


def histogram_bin_width_key(selected_var, log_x=False):
    """Keep raw and log widths distinct for arbitrary feature names."""
    scale = "log10" if log_x else "raw"
    return f"{HISTOGRAM_BIN_WIDTH_PREFIX}{scale}_{selected_var}"


def histogram_bin_width_widget(x_data, key=None):
    """Choose the shared bin width once for all histogram panels."""
    from src.vis.feature_histogram import histogram_bin_edges, histogram_bin_settings

    edges, default_width, max_width = histogram_bin_settings(x_data)
    if default_width is None:
        return edges
    if key is not None and key in st.session_state:
        stored = st.session_state[key]
        if stored is None or not 0 < stored <= max_width:
            st.session_state[key] = default_width
    width = st.number_input(
        label="Bin Width", min_value=max_width / 10000, max_value=max_width,
        value=number_input_default(st.session_state, key, default_width),
        step=max_width * 3 / 50, format="%.10g", key=key)
    return histogram_bin_edges(x_data, width)

def gmm_hyperParams_widget():
    col3, col4 = st.columns(2)
    with col3:
        fit_gmm_max_components = st.slider("Max Components", min_value=2, max_value=5, value=control_default(st.session_state, "fit_gmm_max_components", 3), step=1, key="fit_gmm_max_components")
    with col4:
        fit_gmm_min_weight_threshold = st.slider("Min Weight Threshold", min_value=0.0, max_value=0.3, value=control_default(st.session_state, "fit_gmm_min_weight_threshold", 0.1), step=0.1, key="fit_gmm_min_weight_threshold")
    return fit_gmm_max_components, fit_gmm_min_weight_threshold

def _compute_channel_harmonics(feature_groups_dict):
    """Find phasor channels from numerical column names, independent of grouping.

    A harmonic is available only when BOTH its G and S coordinates are present
    with extraction-format names for the same channel. User-defined groups may
    split a pair across groups. Returns ``{channel: [harmonics...]}``; a channel
    with no complete pair has an empty list.
    """
    prefix = "Lifetime fit free_"
    features_by_channel = {}
    for features in feature_groups_dict.values():
        for column in features:
            if not column.startswith(prefix):
                continue
            channel, separator, feature = column[len(prefix):].rpartition(": ")
            if separator and channel:
                features_by_channel.setdefault(channel, set()).add(feature)

    return {
        channel: [harmonic for harmonic, suffix in ((1, "1st"), (2, "2nd"))
                  if {f"G({suffix})", f"S({suffix})"} <= features]
        for channel, features in features_by_channel.items()
    }


def phasor_params_widget(feature_groups_dict):
    channel_harmonics = _compute_channel_harmonics(feature_groups_dict)

    if len(channel_harmonics.keys()) > 1:
        selected_channel = st.selectbox("Channel", channel_harmonics.keys(), key="analysis_control_phasor_channel")
    elif len(channel_harmonics.keys()) == 1:
        selected_channel = next(iter(channel_harmonics.keys()))
    else:
        st.error(f"No available channels found for phasor plot {sad_emoji}")
        return None, None, None
    if not channel_harmonics.get(selected_channel):
        # A fit-free channel may have no complete pair even when another is plottable.
        st.error(f"No phasor harmonics available for {selected_channel}: both G and S coordinates are required. {sad_emoji}")
        return None, None, None
    selected_harmonic = st.selectbox(f"{selected_channel} harmonic No. ", channel_harmonics[selected_channel], key=f"analysis_control_phasor_harmonic_{selected_channel}")
    f = None
    if selected_channel is not None and selected_harmonic is not None:
        f = laser_rate_input("Laser repetition rate (**MHz**)", 0.08,
                             key="analysis_control_phasor_frequency", max_value_mhz=None)
    return selected_channel, selected_harmonic, f

def plot_config_widget(point_based=True, show_colormap=False, show_count_toggle=False):
    """Render plot styling controls bound directly to session state."""
    num_cols = 0
    if point_based:
        num_cols += 1
    num_cols += 2  # axis label size and legend size
    if show_colormap:
        num_cols += 1

    # Reassign on the rendering run so Streamlit sends saved values to remounted
    # browser widgets. Supplying values through state alone avoids default warnings.
    for state_key, default in (("plot_point_size", DEFAULT_POINT_SIZE),
                               ("plot_axis_label_size", DEFAULT_AXIS_LABEL_FONT_SIZE),
                               ("plot_legend_size", DEFAULT_LEGEND_FONT_SIZE),
                               ("plot_colormap", DEFAULT_COLORMAP),
                               ("plot_show_group_counts", False)):
        st.session_state[state_key] = st.session_state.get(state_key, default)

    cols = st.columns(num_cols)
    col_idx = 0

    # key= binds directly to session state.
    if point_based:
        with cols[col_idx]:
            st.number_input("Point Size", min_value=1, step=1, key="plot_point_size")
        col_idx += 1

    with cols[col_idx]:
        st.number_input("Axis Label Font Size", min_value=8, step=1, key="plot_axis_label_size")
    col_idx += 1

    with cols[col_idx]:
        st.number_input("Legend Font Size", min_value=8, step=1, key="plot_legend_size")
    col_idx += 1

    if show_colormap:
        colormap_options = [
            "tab10", "tab20", "colorblind", "Set1", "Set2", "Set3", "Pastel1", "Pastel2",
            "Accent", "viridis", "plasma", "inferno", "magma", "cividis"
        ]
        # Prune a saved palette before rendering the keyed selectbox.
        if st.session_state["plot_colormap"] not in colormap_options:
            st.session_state["plot_colormap"] = colormap_options[0]
        with cols[col_idx]:
            st.selectbox("Color Map", colormap_options,
                        key="plot_colormap",
                        help="Choose color palette for categorical data")

    # Optional toggle: append per-color-group sample size to legend entries
    if show_count_toggle:
        st.checkbox(
            "Show group counts (n) in legend",
            key="plot_show_group_counts",
            help="Append each color group's sample size to its legend entry, e.g. 'Control (n=42)'.",
        )

def get_custom_order_widget(items, key):
    if sort_items is None:
        st.warning("streamlit-sortables is not installed. Please install it to use this feature.")
        return items

    sorted_items = sort_items(items, key=key)
    return sorted_items

def get_visual_group_keys(filtered_df, selected_var, color_by, separate_by):
    """
    Constructs the session state keys for retrieving and storing custom order.
    Returns keys for separate groups and compare groups.
    """
    session_key_sep = f"custom_order_sep_{selected_var}_{'_'.join(color_by)}_{separate_by or ''}"
    session_key_cmp = f"custom_order_cmp_{selected_var}_{'_'.join(color_by)}_{separate_by or ''}"
    return session_key_sep, session_key_cmp

def reorder_x_axis_widget(filtered_df, selected_var, color_by, separate_by):
    """
    Renders the widget for reordering x-axis groups and updates session state.
    Use this function *after* plotting to allow the user to adjust the order for next render.
    """

    _session_key_sep, session_key_cmp = get_visual_group_keys(filtered_df, selected_var, color_by, separate_by)

    # Mount the component only when visible; a collapsed expander gives it zero height.
    show_order_config = st.checkbox("Reorder X-axis Groups", value=False, key="analysis_control_reorder_groups")

    if show_order_config:
        group_by_cols = color_by if color_by else []
        if not group_by_cols:
            temp_df_groups = ["all_data"]
        else:
            # The plot's group labels, built the same way as helpers._prepare_group_data.
            labels = filtered_df[group_by_cols[0]].astype(str)
            for column in group_by_cols[1:]:
                labels = labels + '::' + filtered_df[column].astype(str)
            temp_df_groups = labels.unique()

        cmp_groups = natural_tuple_sort(temp_df_groups, delimiter='::')

        # Retain the saved relative order and append newly available groups.
        if session_key_cmp in st.session_state:
            stored = st.session_state[session_key_cmp]
            cmp_groups = [g for g in stored if g in cmp_groups] + [g for g in cmp_groups if g not in stored]

        version_key = f"sort_version_{'_'.join(color_by)}"
        if version_key not in st.session_state:
            st.session_state[version_key] = 0

        st.write(f"**Reorder Groups ({', '.join(color_by) if color_by else 'All Data'})**")

        # Use version in key to force re-mount when confirmed
        widget_key = f"sort_cmp_{'_'.join(color_by)}_{st.session_state[version_key]}"
        new_cmp_order = get_custom_order_widget(cmp_groups, key=widget_key)

        if st.button("Confirm Reordering"):
            if new_cmp_order:
                st.session_state[session_key_cmp] = new_cmp_order
                # Increment version to force re-render next time
                st.session_state[version_key] += 1
            # Defer the rebuild until the fragment's remaining widgets have registered.
            st.session_state["_plot_needs_rebuild"] = True
