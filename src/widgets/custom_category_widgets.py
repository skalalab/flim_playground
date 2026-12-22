"""Create categorical columns in Data Analysis: a button under the column summary, and the
form it opens above the filters.

The created columns are plain data in Session State, kept for one upload; the page adds
them to its table with custom_categories.add_custom_categories before the filters.
"""
import hashlib

import numpy as np
import pandas as pd
import streamlit as st

from src.column_roles import code_span, plain_number
from src.custom_categories import add_custom_categories, band_labels, parse_cuts
from src.natural_sort import natural_tuple_sort
from src.widgets.multiselect_modes import ALL_LABEL, EXCEPT_LABEL

STATE_KEY = "custom_categories"
_OPEN = "custom_categories_open"
_FORM_GEN = "_cc_form_gen"
_FORM_FILE = "_cc_form_file"
_ERROR = "_cc_error"
_CHANGED = "_cc_changed"
_DELETED = "_cc_deleted"
_FROM_COLUMNS, _FROM_NUMBER = "Categorical feature(s)", "A numerical feature"
# The filters read the first two as modes; Classification reads the last as every other class.
_RESERVED = (ALL_LABEL, EXCEPT_LABEL, "the rest")
# A closed section draws no form; its widgets keep what they hold until it opens again.
_KEPT = {"persist_state": "page"}


def custom_categories(state, gen):
    """The created columns of the upload that `gen` (the review's file generation) names."""
    entry = state.get(STATE_KEY)
    return list(entry["definitions"]) if entry and entry["gen"] == gen else []


def _store(state, gen, definitions):
    state[STATE_KEY] = {"gen": gen, "definitions": list(definitions)}


def _numeric_columns(df, row_id_col):
    return [column for column in df.columns
            if column != row_id_col and pd.api.types.is_numeric_dtype(df[column])]


def usable_custom_categories(state, gen, df, categorical_cols, row_id_col):
    """Return the created features the table can still hold, removing the others.

    The column review can set a source to Ignore or change its role, and without a Row ID
    the table numbers its rows under a name a feature may already have. The notice goes
    in front of the review's own toast: a toast shows only its first 104 characters.
    """
    definitions = custom_categories(state, gen)
    categorical = set(categorical_cols) & set(df.columns)
    numeric = set(_numeric_columns(df, row_id_col))
    kept, notices = [], []
    for definition in definitions:
        is_cut = "cuts" in definition
        sources = [definition["source"]] if is_cut else definition["sources"]
        lost = [source for source in sources if source not in (numeric if is_cut else categorical)]
        if definition["name"] in df.columns:    # adding it would replace the table's own
            reason = "the table now uses that name"
        elif lost:
            reason = (f"{', '.join(map(code_span, lost))} {'is' if len(lost) == 1 else 'are'} no longer "
                      f"{'Numerical' if is_cut else 'Categorical'}")
        else:
            kept.append(definition)
            continue
        notices.append(f"Removed {code_span(definition['name'])}: {reason}.")
    if notices:
        _store(state, gen, kept)
        # Shown by the page's show_review_toast(), after any rerun the closing review makes.
        state["_review_toast"] = " ".join([*notices, state.get("_review_toast", "")]).strip()
    return kept


def reset_custom_category_form(state):
    """Empty the form by giving its widgets new keys; created columns are not touched.

    The page calls this while the review gate is open: Streamlit keeps a hidden form's
    values through the gate's st.stop() while the browser shows its boxes empty. The
    section closes too, so the form is not the first thing drawn when analysis comes back.
    """
    state[_FORM_GEN] = state.get(_FORM_GEN, 0) + 1
    state.pop(_ERROR, None)
    state[_OPEN] = False


def _key(state, *parts):
    """A form widget's key. No part may be file or typed text: review preservation
    recognises analysis controls by how a key ends."""
    return "_".join(["cc", str(state.get(_FORM_GEN, 0)), *map(str, parts)])


def _sources_digest(sources):
    return hashlib.md5("\x1f".join(sources).encode(), usedforsecurity=False).hexdigest()[:8]


def _band_key(state, cuts, band):
    # Keyed by its bounds: a text box keeps its old text when only its default changes.
    bounds = ["min", *cuts, "max"]
    return _key(state, repr(bounds[band]), repr(bounds[band + 1]), "band")


def _group_rows(state, sources):
    """The (name, values) of the group rows up to the last filled one.

    A row emptied between filled ones stays, empty: ending at it would stop drawing the
    rows below it, which still hold their groups.
    """
    digest, rows = _sources_digest(sources), []
    while _key(state, digest, len(rows), "group") in state:    # every row drawn so far
        rows.append(((state[_key(state, digest, len(rows), "group")] or "").strip(),
                     list(state.get(_key(state, digest, len(rows), "values")) or [])))
    while rows and not any(rows[-1]):
        rows.pop()
    return rows


def _is_number_form(state):
    return state.get(_key(state, "kind"), _FROM_COLUMNS) == _FROM_NUMBER


def _started(state):
    """Whether the form holds a choice yet; an untouched form is told nothing is missing."""
    if _is_number_form(state):
        return bool((state.get(_key(state, "cuts")) or "").strip())
    sources = list(state.get(_key(state, "sources")) or [])
    # One feature with no group yet is where that form starts: the line above its rows says what to do.
    return len(sources) > 1 or bool(sources and _group_rows(state, sources))


def _draft(state):
    """The definition the form holds, without its name: (definition, error)."""
    if _is_number_form(state):
        source = state.get(_key(state, "feature"))
        if source is None:
            return None, "This table has no numerical feature to split."
        cuts, error = parse_cuts(state.get(_key(state, "cuts")) or "")
        if error:
            return None, error
        labels = [(state.get(_band_key(state, cuts, band)) or "").strip() or automatic
                  for band, automatic in enumerate(band_labels(cuts))]
        return {"source": source, "cuts": cuts, "labels": labels}, _reserved_error(labels, "range")

    sources = list(state.get(_key(state, "sources")) or [])
    if not sources:
        return None, "Pick at least one feature."
    groups = {}
    for name, values in _group_rows(state, sources):
        if not name and not values:
            continue
        if not name:
            # Names the whole group: one value alone reads as a value left without a group.
            return None, f"The group with {_some(values)} has no name. Name it, or clear its values."
        if not values:
            return None, f"Pick the values of the group {code_span(name)}."
        # Rows sharing a name are one group.
        groups.setdefault(name, []).extend(values)
    if len(sources) == 1 and not groups:
        return None, "No group yet. Name one and pick its values."
    return {"sources": sources, "groups": groups}, _reserved_error(groups, "group")


def _reserved_error(names, kind):
    taken = [name for name in names if name in _RESERVED]
    return (f"{code_span(taken[0])} has a meaning of its own in the app. Choose another {kind} name."
            if taken else "")


def _checked(state, df):
    """The form's definition, the rows each of its values would hold, and what stops Create.

    The one check behind the message the form shows while it is filled and behind Create.
    A form that is filled in soundly but gives every row one value returns its counts with
    the problem and no definition.
    """
    definition, error = _draft(state)
    if error:
        return None, None, error
    columns = [definition["source"]] if "cuts" in definition else definition["sources"]
    counts = add_custom_categories(df[columns], [{**definition, "name": "_"}])["_"].value_counts()
    if len(counts) == 1:
        # The app offers no filter or Color by for one value, so the feature would show nowhere.
        if "cuts" in definition:
            remedy = " Split at a number between the feature's min and max."
        elif definition["groups"]:
            remedy = " Leave some values out of the group, or name a second group."
        else:
            remedy = ""
        return None, counts, f"Every row would be {code_span(counts.index[0])}, with nothing to compare.{remedy}"
    return definition, counts, ""


def _create(gen, taken_names, df):
    """Create's callback: validate on the click, so the text box it commits is included."""
    state = st.session_state
    definition, _, error = _checked(state, df)
    name = (state.get(_key(state, "name")) or "").strip()
    definitions = custom_categories(state, gen)
    if not error and not name:
        error = "Type a name for the new categorical feature."
    if not error and (name in taken_names or any(d["name"] == name for d in definitions)):
        error = f"{code_span(name)} is already in this table. Choose another name."
    if error:
        state[_ERROR] = error
        return
    _store(state, gen, [*definitions, {"name": name, **definition}])
    reset_custom_category_form(state)    # which also closes the section
    state.pop(_DELETED, None)
    state[_CHANGED] = True


def _delete(gen, name):
    state = st.session_state
    definitions = custom_categories(state, gen)
    position = next((at for at, definition in enumerate(definitions) if definition["name"] == name), None)
    if position is None:    # a second click that arrived after the first one's rerun
        return
    # Kept until the next Create or Delete, or another upload: Undo is the only way back.
    state[_DELETED] = {"gen": gen, "position": position, "definition": definitions.pop(position)}
    _changed(state, gen, definitions)


def _undo(gen):
    state = st.session_state
    deleted = state.pop(_DELETED, None)
    if not deleted or deleted["gen"] != gen:
        return
    definitions = custom_categories(state, gen)
    definitions.insert(deleted["position"], deleted["definition"])
    _changed(state, gen, definitions)


def _changed(state, gen, definitions):
    _store(state, gen, definitions)
    state[_CHANGED] = True


def _collapse():
    st.session_state[_OPEN] = False


def _show():
    # Opens only: as a toggle, the second click of a double-click closed the form again.
    st.session_state[_OPEN] = True


def custom_categories_button(count):
    """All the page shows of the section while it is closed: a button beside Column roles.

    Like that button, it opens its form in the right column. There the form is above the
    filters, which get its features, and takes no room while it is closed. The row of the
    left column also holds the page's download icon once a feature exists, so the number
    created is in the tooltip: with it in the label the row wrapped.
    """
    made = f" {count} created so far; open to delete one." if count else ""
    st.button("➕ Categorical feature", key="cc_open_button", on_click=_show,
              help="Create a categorical feature: merge values of one, combine several, or split a "
                   "Numerical feature into ranges. It joins the filters and Color by for this "
                   f"upload.{made}")


def _some(items, most=4):
    """The first few names as literal text, and how many more there are."""
    more = f" and {len(items) - most:,} more" if len(items) > most else ""
    return ", ".join(map(code_span, items[:most])) + more


def _summary(definition):
    """A created feature's list row: its definition, long lists shortened. No Edit shows it again."""
    name = code_span(definition["name"])
    if "cuts" in definition:
        # Written as the range names write them, never rounded or with an exponent.
        cuts = ", ".join(np.format_float_positional(cut, trim="-") for cut in definition["cuts"])
        ranges = _some(list(dict.fromkeys(definition["labels"])))
        return f"{name}: {code_span(definition['source'])} split at {cuts} into {ranges}"
    sources = " + ".join(map(code_span, definition["sources"]))
    groups = [f"{code_span(group)} = {_some(values)}" for group, values in definition["groups"].items()]
    if not groups:
        return f"{name}: {sources} combined"
    more = f"; and {len(groups) - 3:,} more groups" if len(groups) > 3 else ""
    return f"{name}: {sources}, with {'; '.join(groups[:3])}{more}"


def _preview(counts):
    """How many values the feature would have, and the rows of the first few."""
    names = natural_tuple_sort(counts.index.tolist())
    shown = ", ".join(f"{code_span(name)} ({counts[name]:,} row{'s' if counts[name] != 1 else ''})"
                      for name in names[:6])
    more = f" and {len(names) - 6:,} more" if len(names) > 6 else ""
    return f"{len(names):,} values: {shown}{more}."


def _columns_form(state, df, columns):
    sources = st.multiselect("Merge values of", columns, key=_key(state, "sources"), **_KEPT)
    if not sources:
        return
    # What the rows are for, above them. Never inside the name box: "optional" there read as a
    # name that may stay empty.
    if len(sources) == 1:
        st.caption("Provide a group name to a subset of values (unnamed values keep their own name).")
    else:
        st.caption("Each combination of their values becomes a value. Provide a group name to a subset of "
                   f"combinations (unnamed combinations are named as {code_span('::'.join(sources))}).")
    values = df[sources[0]]
    for column in sources[1:]:
        values = values + "::" + df[column]
    offered = natural_tuple_sort(values.unique().tolist())
    digest = _sources_digest(sources)
    # Read every row before drawing any: a row offers what the other rows have not taken.
    picked = [row_values for _, row_values in _group_rows(state, sources)] + [[]]
    for row, _ in enumerate(picked):
        taken = {value for other, row_values in enumerate(picked) if other != row for value in row_values}
        name_slot, values_slot = st.columns([1, 3])
        labels = "visible" if row == 0 else "collapsed"
        name_slot.text_input("Group name", key=_key(state, digest, row, "group"),
                             placeholder="e.g. healthy", label_visibility=labels, **_KEPT)
        values_slot.multiselect(
            "Values in the group", [value for value in offered if value not in taken],
            key=_key(state, digest, row, "values"), label_visibility=labels, **_KEPT,
            help="Values in no group keep their own name. Groups with the same name are one group.")


def _number_form(state, df, features):
    if not features:
        st.caption("This table has no numerical feature to split.")
        return
    feature_slot, cuts_slot = st.columns(2)
    feature = feature_slot.selectbox("Numerical feature", features, key=_key(state, "feature"), **_KEPT)
    text = cuts_slot.text_input(
        "Split at (one or more numbers)", key=_key(state, "cuts"), placeholder="e.g. 2.5 or 2.5, 3", **_KEPT,
        help="Separate several numbers with commas, spaces or semicolons: 2.5, 3 gives three ranges.")
    values = df[feature]
    st.caption(f"{code_span(feature)}: min {plain_number(values.min())} · "
               f"median {plain_number(values.median())} · max {plain_number(values.max())}")
    cuts, error = parse_cuts(text or "")
    if error:
        return
    names = band_labels(cuts)
    slots = st.columns(min(len(names), 4))
    for band, automatic in enumerate(names):
        # Labelled by its range, which a typed name would otherwise leave nowhere on screen.
        slots[band % len(slots)].text_input(
            f"Name for {code_span(automatic)}", value=automatic, key=_band_key(state, cuts, band), **_KEPT)
    st.info("Plots and filters order ranges by name: start a typed name with a number "
            "(1 low, 2 high) to set its place. Two ranges given the same name are merged.")


@st.fragment
def custom_categories_widget(df, categorical_cols, row_id_col, taken_names, gen):
    """Draw the open section. A fragment, so filling the form does not rebuild the plot.

    `df` is the table before any created feature and `taken_names` every name a new one
    may not take. Create, Delete and Undo change Session State and rerun the page. Closed,
    it draws nothing: the filters below it stay at the top of their column.
    """
    state = st.session_state
    if state.get(_FORM_FILE) != gen:
        # Another upload: the section starts closed and its form empty, as the created features do.
        reset_custom_category_form(state)
        state[_FORM_FILE] = gen
    if state.get(_OPEN):
        _section(state, df, categorical_cols, row_id_col, taken_names, gen)
    if state.pop(_CHANGED, False):
        st.rerun(scope="app")


def _section(state, df, categorical_cols, row_id_col, taken_names, gen):
    created = custom_categories(state, gen)
    with st.container(border=True):
        # 8 px between the lines and the form: the 40 px lines are 40 px apart, and the usual
        # 16 px gap put the name's label 48 px below "Create from".
        top = st.container(gap="xsmall")
        # One tight block: each of these lines holds a button or a radio, whose own height
        # spaces them; the usual gap between elements on top of it read as empty rows.
        with top.container(gap=None):
            deleted = state.get(_DELETED)
            gap = min(deleted["position"], len(created)) if deleted and deleted["gen"] == gen else None
            for position, definition in enumerate([*created, None]):
                if position == gap:
                    # In the deleted row's place: the rows below stay where they were, so the second
                    # click of a double-click cannot land on the next row's Delete.
                    with st.container(horizontal=True, vertical_alignment="center"):
                        st.markdown(f"Deleted {code_span(deleted['definition']['name'])}.")
                        st.button("Undo", key="cc_undo_button", type="tertiary", on_click=_undo, args=(gen,))
                if definition:
                    with st.container(horizontal=True, vertical_alignment="center"):
                        st.markdown(_summary(definition))
                        st.button("🗑️ Delete", key=f"cc_delete_{_sources_digest([definition['name']])}_button",
                                  type="tertiary", on_click=_delete, args=(gen, definition["name"]))
            with st.container(horizontal=True, vertical_alignment="center"):
                # One line with its two choices; the radio keeps the same label, hidden.
                st.caption("Create from", width="content")
                kind = st.radio("Create from", [_FROM_COLUMNS, _FROM_NUMBER], horizontal=True,
                                key=_key(state, "kind"), label_visibility="collapsed", **_KEPT)
        with top.container():
            # First, so the feature is named before its values are worked out (the user's order).
            st.text_input("Name the new categorical feature", key=_key(state, "name"), **_KEPT)
            if kind == _FROM_COLUMNS:
                _columns_form(state, df, [column for column in categorical_cols if column in df.columns])
            else:
                _number_form(state, df, _numeric_columns(df, row_id_col))
        refused = state.pop(_ERROR, "")
        definition, counts, problem = _checked(state, df)
        # One place for what the form would make or still needs: quiet while it is
        # filled, an error once Create was pressed with it.
        if definition:
            st.caption(_preview(counts))
        elif problem == refused or counts is not None:
            # Refused by Create, or a sound form whose every row gets one value: Create
            # would refuse that, so it is an error at once rather than a warning first.
            st.error(problem)
        elif _started(state):
            st.caption(problem)
        with st.container(horizontal=True, vertical_alignment="center"):
            # Always enabled: a disabled button would swallow the click that commits the last text box.
            st.button("Create", key="cc_create_button", type="primary", on_click=_create,
                      args=(gen, frozenset(taken_names), df))
            # Right beside Create: the open section can be taller than the window, with its
            # header out of reach.
            st.button(":material/expand_less:", key="cc_collapse_button", type="tertiary",
                      help="Collapse this section", on_click=_collapse)
        if refused and refused != problem:    # the form is sound: Create refused the name
            st.error(refused)
