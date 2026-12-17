import re

import streamlit as st

from src.widgets.multiselect_modes import (
    ALL_LABEL,
    EXCEPT_LABEL,
    chosen_items,
    normalize_mode_selection,
)

"""
This module contains functions to create single and multiple selection widgets.
"""

def reset_other_menus(selected_menu, menus):
    selected_value = st.session_state.get(selected_menu, "Select")
    if selected_value != "Select":
        for menu in menus:
            if menu != selected_menu:
                st.session_state[menu] = "Select"
        st.session_state.selected_menu = selected_menu


def feature_display_to_column(feature_list, feature_group):
    """Split at the first _, . or : when the group identifies the shared prefix.

    Mixed/renamed groups and empty, duplicate or reserved suffixes retain full names
    so real columns remain selectable.
    """
    parts = [re.split(r"[_.:]\s*", col, maxsplit=1) for col in feature_list]
    if (parts and all(len(part) == 2 for part in parts)
            and parts[0][0] and feature_group.startswith(parts[0][0])
            and all(prefix == parts[0][0] and suffix
                    and suffix not in ("Select", ALL_LABEL, EXCEPT_LABEL)
                    for prefix, suffix in parts)
            and len({suffix for _, suffix in parts}) == len(parts)):
        return {suffix: col for col, (_, suffix) in zip(feature_list, parts)}
    return {col: col for col in feature_list}


def resolve_pending_selection(feature_groups_dict, key_prefix, session_state=None,
                              excluded_feature=None):
    """Return an axis's selected column before rendering, or "Select" if invalid.

    Read each group's keyed selection to choose the grid or expander layout.
    Validate against current options, excluding the x selection for y.
    """
    if session_state is None:
        session_state = st.session_state
    for feature_group, feature_list in feature_groups_dict.items():
        stored = session_state.get(f"{key_prefix}_menu_{feature_group}", "Select")
        if stored == "Select":
            continue
        display_to_col = feature_display_to_column(
            feature_list, feature_group)
        if stored in display_to_col and display_to_col[stored] != excluded_feature:
            return display_to_col[stored]
    return "Select"

def select_feature(feature_groups_dict, key_prefix, column, session_state):
    """Point one axis's pickers at ``column``, as choosing it by hand would.

    Call before the pickers render. The first group holding the column takes its
    label; every other group returns to "Select".
    """
    found = False
    for feature_group, feature_list in feature_groups_dict.items():
        labels = [] if found else [
            label for label, col in feature_display_to_column(feature_list, feature_group).items()
            if col == column]
        found = found or bool(labels)
        session_state[f"{key_prefix}_menu_{feature_group}"] = labels[0] if labels else "Select"


def single_feature_select_widget(feature_groups_dict, n_per_row=2, key_prefix="",
                                 excluded_feature=None):
    """Render mutually exclusive feature pickers with ``n_per_row`` groups per row."""

    menus = []
    for feature_group in feature_groups_dict:
        menus.append(f"{key_prefix}_menu_{feature_group}")

    selected_var = "Select"
    feature_groups = list(feature_groups_dict.keys())

    num_groups = len(feature_groups)
    num_rows = (num_groups + n_per_row - 1) // n_per_row  # Ceiling division

    for row in range(num_rows):
        start_idx = row * n_per_row
        end_idx = min(start_idx + n_per_row, num_groups)

        # Wraps to one picker per line when the column is narrow; bottom-aligned so the
        # dropdowns line up when one label takes two lines.
        row_container = st.container(horizontal=True, vertical_alignment="bottom")

        for i, col_idx in enumerate(range(start_idx, end_idx)):
            feature_group = feature_groups[col_idx]
            menu_key = f"{key_prefix}_menu_{feature_group}"
            # Group labels may differ from column prefixes; use the column mapping.
            display_to_col = feature_display_to_column(
                feature_groups_dict[feature_group], feature_group)
            display_list = [label for label, column in display_to_col.items()
                            if column != excluded_feature]
            with row_container:
                current_selection = st.selectbox(
                    f"{feature_group}",
                    ["Select"] + display_list,
                    index=0,
                    key=menu_key,
                    on_change=reset_other_menus,
                    args=(menu_key, menus)
                )

                if current_selection != "Select":
                    selected_var = display_to_col[current_selection]

    return selected_var

def _axis_select_block(feature_groups_dict, axis_name, key_prefix, n_per_row=2,
                       excluded_feature=None):
    """Render an axis picker and return its selected column, or "Select".

    Show an unselected grid inline; place a selected grid in an expander named
    for the full column. The expander mounts collapsed: ``expanded`` sets its
    initial state, so a fresh container is needed to close it after a change.
    """
    pending = resolve_pending_selection(
        feature_groups_dict, key_prefix, excluded_feature=excluded_feature)

    if pending == "Select":
        st.write(f"**Select the {axis_name}-axis feature:** ")
        return single_feature_select_widget(
            feature_groups_dict, n_per_row=n_per_row, key_prefix=key_prefix,
            excluded_feature=excluded_feature)

    with st.expander(f"{axis_name.upper()}-axis — {pending}", expanded=False):
        return single_feature_select_widget(
            feature_groups_dict, n_per_row=n_per_row, key_prefix=key_prefix,
            excluded_feature=excluded_feature)


def twod_single_feature_select_widget(feature_groups_dict, n_per_row=2):
    selected_x = _axis_select_block(
        feature_groups_dict, "x", "2d_x", n_per_row)

    if selected_x != "Select":
        # Keep labels based on complete groups; exclude x only from y's options.
        selected_y = _axis_select_block(
            feature_groups_dict, "y", "2d_y", n_per_row,
            excluded_feature=selected_x)
    else:
        selected_y = "Select"

    return selected_x, selected_y

def multi_feature_select_widget(feature_groups_dict, n_per_row=2):

    selected_features = []
    feature_groups = list(feature_groups_dict.keys())

    num_groups = len(feature_groups)
    num_rows = (num_groups + n_per_row - 1) // n_per_row  # Ceiling division

    for row in range(num_rows):
        start_idx = row * n_per_row
        end_idx = min(start_idx + n_per_row, num_groups)

        # Wraps to one picker per line when the column is narrow; bottom-aligned so the
        # dropdowns line up when one label takes two lines.
        row_container = st.container(horizontal=True, vertical_alignment="bottom")

        for i, col_idx in enumerate(range(start_idx, end_idx)):
            feature_group = feature_groups[col_idx]
            # Resolve display labels through the same mapping as the single picker.
            display_to_col = feature_display_to_column(
                feature_groups_dict[feature_group], feature_group)
            feature_list = list(display_to_col.keys())
            key = f"ms_{feature_group}"

            with row_container:
                if len(feature_list) > 1:
                    options = [ALL_LABEL, EXCEPT_LABEL] + feature_list
                    default = [ALL_LABEL] if feature_group != "Uncategorized Features" else []
                else:
                    options = feature_list
                    default = feature_list
                # Assigned on every run: picks kept while another view hid this picker are
                # drawn empty in the browser, though they still apply, unless this run assigns them.
                st.session_state[key] = st.session_state.get(key, default)
                # The callback keeps "All" exclusive and preserves additive exclusions.
                selected = st.multiselect(
                    f"{feature_group}",
                    options=options,
                    key=key,
                    on_change=normalize_mode_selection,
                    args=(key,),
                    # Streamlit's own "Select all" would pick both sentinels too, leaving "Except: every feature".
                    select_all=False,
                    help=f'Select one or more columns corresponding to {feature_group} features. '
                         f'Pick "{EXCEPT_LABEL}" together with a few to use all the others.'
                )
                # None selects every feature; [] selects none, including the uncategorized default.
                chosen = chosen_items(selected, feature_list)
                if chosen is None:
                    chosen = feature_list
                selected_features.extend(display_to_col[name] for name in chosen)

    return selected_features
