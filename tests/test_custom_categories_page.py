"""The "Create categorical features" section on the real Data Analysis page.

A created column must behave like a categorical column of the file (filters, Color by,
Separate by, Collapse by, Classify by, export) without changing the stored table, last
for one upload, and leave the page as it was while the section is closed: its button
sits beside Column roles and its form opens above the filters.
"""
import io
import sys
from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
import toml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import dataset_io

_PAGE = str(Path(__file__).resolve().parents[1] / "pages" / "data_analysis.py")
_SECTION = "➕ Categorical feature"
_NAME = "Name the new categorical feature"
_DELETE = "🗑️ Delete"
_SPLIT = "Split at (one or more numbers)"


class _Upload:
    def __init__(self, name):
        self.name = name


def _frame():
    """Two treatments x three days x two dishes, four cells each; tau runs 2.0 to 2.3."""
    rows = []
    for treatment in ("DMSO", "Drug"):
        for day in ("Day 2", "Day 5", "Day 10"):
            for dish in ("D1", "D2"):
                for cell in range(4):
                    rows.append({
                        "cell_id": f"{treatment}_{day}_{dish}_{cell}",
                        "treatment": treatment, "day": day, "dish": dish,
                        "tau": 2.0 + 0.1 * cell,
                        "intensity": 100.0 + len(rows),
                    })
    return pd.DataFrame(rows)


@pytest.fixture
def page(monkeypatch, isolated_config_paths):
    """The real page on a table whose columns match a saved profile, so analysis opens.

    `source["frame"]` can be swapped for another upload; `source["scripts"]` collects the
    state handed to the script generator.
    """
    from src import export_script
    from src.widgets import selection_widgets

    source = {"frame": _frame(), "name": "cells.csv", "scripts": [], "features": ["tau", "intensity"]}
    isolated_config_paths[1].write_text(toml.dumps({"current_profile": "p", "profiles": {"p": {
        "unique_row_id_col": "cell_id", "categorical_cols": ["treatment", "day", "dish"],
        "all_numerical_features": ["tau", "intensity"],
        "feature_groups": {"Uncategorized Features": ["tau", "intensity"]}}}}), encoding="utf-8")

    seen = [None]
    def uploader(*_args, **kwargs):
        signature = (source["name"], source["frame"].to_json())
        if signature != seen[0]:
            seen[0] = signature
            kwargs["on_change"]()
        return _Upload(source["name"])

    monkeypatch.setattr(st, "file_uploader", uploader)
    monkeypatch.setattr(dataset_io, "read_table", lambda _u: (source["frame"].copy(), {}, ",", "", ""))
    # The feature dropdowns are not under test; the form, the filters and the plots are real.
    monkeypatch.setattr(selection_widgets, "single_feature_select_widget", lambda *a, **k: "tau")
    monkeypatch.setattr(selection_widgets, "multi_feature_select_widget",
                        lambda *a, **k: list(source["features"]))
    monkeypatch.setattr(export_script, "generate_script",
                        lambda state: source["scripts"].append(state) or "# analysis")
    return source


def _open(page):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(_PAGE)
    at.run(timeout=90)
    assert not at.exception, [e.value for e in at.exception]
    return at


def _run(at):
    at.run(timeout=90)
    assert not at.exception, [e.value for e in at.exception]
    return at


def _widget(at, kind, label, index=0):
    matches = [w for w in getattr(at, kind) if w.label == label]
    assert len(matches) > index, f"no {kind} {label!r} #{index}: {[w.label for w in getattr(at, kind)]}"
    return matches[index]


def _keyed(at, kind, key):
    return next(w for w in getattr(at, kind) if w.key == key)


def _section(at):
    """The section's button; its tooltip gains the number created."""
    return _keyed(at, "button", "cc_open_button")


def _is_open(at):
    """Whether the form is drawn: closed, the section is its button alone."""
    return any(w.label == _NAME for w in at.text_input)


def _show(at):
    """Open the section with its button, as the user does, unless it is open."""
    if not _is_open(at):
        _section(at).click()
        _run(at)
    return at


def _captions(at):
    return [str(c.value) for c in at.caption]


def _undo_buttons(at):
    return [b for b in at.button if b.label == "Undo"]


def _in_order(block):
    """Every element under `block`, top to bottom."""
    for child in block.children.values():
        if hasattr(child, "children"):
            yield from _in_order(child)
        else:
            yield child


def _comes_before(at, caption, label):
    """Whether the caption holding `caption` is drawn above the first widget labelled `label`."""
    elements = list(_in_order(at.main))
    above = next(at for at, element in enumerate(elements)
                 if element.type == "caption" and caption in str(element.value))
    below = next(at for at, element in enumerate(elements) if getattr(element, "label", None) == label)
    return above < below


def _create(at, name):
    _widget(at, "text_input", _NAME).set_value(name)
    _run(at)
    _widget(at, "button", "Create").click()
    return _run(at)


def _merge(at, name, sources, groups=()):
    """Fill the categorical form: one (group name, values) row at a time, then Create."""
    _widget(_show(at), "multiselect", "Merge values of").set_value(list(sources))
    _run(at)
    for row, (group, values) in enumerate(groups):
        _widget(at, "text_input", "Group name", row).set_value(group)
        _widget(at, "multiselect", "Values in the group", row).set_value(list(values))
        _run(at)
    return _create(at, name)


def _cut(at, name, cuts, feature="tau"):
    _widget(_show(at), "radio", "Create from").set_value("A numerical feature")
    _run(at)
    _widget(at, "selectbox", "Numerical feature").set_value(feature)
    _widget(at, "text_input", _SPLIT).set_value(cuts)
    _run(at)
    return _create(at, name)


def _created(at):
    return [d["name"] for d in at.session_state["custom_categories"]["definitions"]]


def _filter_labels(at):
    return [w.label for w in at.multiselect if w.label.startswith("Select ")]


# ---------------------------------------------------------------------------
# Unused, the page is as it was
# ---------------------------------------------------------------------------

def test_the_closed_section_is_the_only_thing_the_page_gains(page):
    at = _open(page)
    # The button alone, and no form: the count comes with the first feature.
    assert (_section(at).label, _is_open(at)) == (_SECTION, False)
    assert _section(at).help.startswith("Create a categorical feature:") and "created" not in _section(at).help
    # On the row of Column roles, so it adds no row of its own.
    keys = [getattr(element, "key", None) for element in _in_order(at.main)]
    assert keys.index("cc_open_button") == keys.index("review_reopen") + 1
    assert _filter_labels(at) == ["Select treatment(s)", "Select day(s)", "Select dish(s)"]
    assert _keyed(at, "multiselect", "vis_encoding_color_by").options == ["treatment", "day", "dish"]
    assert not at.warning and not at.error
    # The stored table is the one handed to the plots: nothing was copied or added.
    assert at.session_state.vis_df is at.session_state["_table_session"].interpretation[0]


# ---------------------------------------------------------------------------
# A created column is an ordinary categorical column
# ---------------------------------------------------------------------------

def test_a_merged_column_is_offered_in_the_filters_and_color_by(page):
    at = _show(_open(page))
    assert _is_open(at)
    at = _merge(at, "arm", ["treatment"], [("control", ["DMSO"])])

    assert at.session_state["custom_categories"]["definitions"] == [
        {"name": "arm", "sources": ["treatment"], "groups": {"control": ["DMSO"]}}]
    assert "Select arm(s)" in _filter_labels(at)
    assert sorted(_widget(at, "multiselect", "Select arm(s)").options) == sorted(
        ["control", "Drug", "All", "Except:"])
    assert "arm" in _keyed(at, "multiselect", "vis_encoding_color_by").options
    # Creating closes the section again and empties the form for the next column.
    assert not _is_open(at)
    assert _widget(_show(at), "text_input", _NAME).value == ""


def test_a_filter_on_a_created_column_reaches_the_exported_script(page):
    at = _merge(_open(page), "arm", ["treatment"], [("control", ["DMSO"])])
    _widget(at, "multiselect", "Select arm(s)").set_value(["control"])
    _run(at)

    state = page["scripts"][-1]
    assert state["categorical_filters"] == {"arm": ["control"]}
    assert state["custom_categories"] == [
        {"name": "arm", "sources": ["treatment"], "groups": {"control": ["DMSO"]}}]
    # The script reads the file's columns and creates the rest itself.
    assert "arm" not in state["analysis_columns"]


def test_two_columns_combine_into_one_usable_for_separate_and_collapse(page):
    at = _merge(_open(page), "replicate", ["day", "dish"])

    assert at.session_state["custom_categories"]["definitions"] == [
        {"name": "replicate", "sources": ["day", "dish"], "groups": {}}]
    assert "Day 2::D1" in _widget(at, "multiselect", "Select replicate(s)").options
    assert "replicate" in _keyed(at, "selectbox", "analysis_control_separate_by").options
    assert "replicate" in _keyed(at, "selectbox", "vis_encoding_collapse_by").options


def test_a_number_is_cut_into_bands_with_editable_names(page):
    at = _show(_open(page))
    _widget(at, "radio", "Create from").set_value("A numerical feature")
    _run(at)
    _widget(at, "text_input", _SPLIT).set_value("2.1")
    _run(at)
    _widget(at, "text_input", "Name for `> 2.1`").set_value("2 high")
    at = _create(at, "tau band")

    assert at.session_state["custom_categories"]["definitions"] == [
        {"name": "tau band", "source": "tau", "cuts": [2.1], "labels": ["<= 2.1", "2 high"]}]
    assert sorted(set(at.session_state.vis_df["tau band"])) == ["2 high", "<= 2.1"]


def test_emptying_a_group_row_keeps_the_rows_below_it(page):
    at = _show(_open(page))
    _widget(at, "multiselect", "Merge values of").set_value(["day"])
    _run(at)
    for row, (group, values) in enumerate([("early", ["Day 2"]), ("mid", ["Day 5"]), ("late", ["Day 10"])]):
        _widget(at, "text_input", "Group name", row).set_value(group)
        _widget(at, "multiselect", "Values in the group", row).set_value(values)
        _run(at)

    _widget(at, "text_input", "Group name", 1).set_value("")     # the form's way to take a group out
    _widget(at, "multiselect", "Values in the group", 1).set_value([])
    at = _run(at)

    assert _widget(at, "text_input", "Group name", 2).value == "late"
    at = _create(at, "phase")
    assert at.session_state["custom_categories"]["definitions"] == [
        {"name": "phase", "sources": ["day"], "groups": {"early": ["Day 2"], "late": ["Day 10"]}}]


def test_the_form_previews_the_values_and_their_rows(page):
    at = _show(_open(page))
    _widget(at, "multiselect", "Merge values of").set_value(["treatment"])
    _run(at)
    _widget(at, "text_input", "Group name").set_value("control")
    _widget(at, "multiselect", "Values in the group").set_value(["DMSO"])
    at = _run(at)

    assert "2 values: `Drug` (24 rows), `control` (24 rows)." in _captions(at)


def test_create_reruns_the_whole_page_so_the_filters_get_the_feature(page, monkeypatch):
    # AppTest runs every script in full; in a browser the section is a fragment and reruns
    # alone, so only the request itself shows that it asks for the page.
    scopes, rerun = [], st.rerun
    monkeypatch.setattr(st, "rerun", lambda *args, **kwargs: (scopes.append(kwargs.get("scope")),
                                                              rerun(*args, **kwargs)))
    _merge(_open(page), "arm", ["treatment"], [("control", ["DMSO"])])
    assert "app" in scopes


def test_changing_the_cut_points_renames_the_bands_they_changed(page):
    at = _show(_open(page))
    _widget(at, "radio", "Create from").set_value("A numerical feature")
    _run(at)
    _widget(at, "text_input", _SPLIT).set_value("2.1")
    _run(at)
    assert _widget(at, "text_input", "Name for `<= 2.1`").value == "<= 2.1"

    _widget(at, "text_input", _SPLIT).set_value("2.2")
    _run(at)
    # A kept name here would label the rows up to 2.2 as "<= 2.1".
    assert _widget(at, "text_input", "Name for `<= 2.2`").value == "<= 2.2"
    assert _widget(at, "text_input", "Name for `> 2.2`").value == "> 2.2"


# ---------------------------------------------------------------------------
# What Create refuses
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name, sources, groups", [
    ("day", ["treatment"], [("control", ["DMSO"])]),          # a column of the file
    ("cell_id", ["treatment"], [("control", ["DMSO"])]),      # the Row ID
    ("", ["treatment"], [("control", ["DMSO"])]),             # no name
    ("copy", ["treatment"], []),                              # one column and no group: a copy
    ("arm", ["treatment"], [("All", ["DMSO"])]),              # the filters' own word
    ("arm", ["treatment"], [("the rest", ["DMSO"])]),         # Classification's own word
    ("arm", ["treatment"], [("everyone", ["DMSO", "Drug"])]), # one value: nothing to compare
])
def test_create_refuses_with_a_reason_and_creates_nothing(page, name, sources, groups):
    at = _merge(_open(page), name, sources, groups)
    assert at.error, "no reason shown"
    # Said once: the form's message line turns into the error, it does not repeat it.
    assert str(at.error[0].value) not in _captions(at)
    assert "custom_categories" not in at.session_state or _created(at) == []


def test_a_name_already_created_is_refused(page):
    at = _merge(_open(page), "arm", ["treatment"], [("control", ["DMSO"])])
    at = _merge(at, "arm", ["day", "dish"])
    assert at.error and _created(at) == ["arm"]


def test_a_split_that_leaves_every_row_in_one_range_is_refused(page):
    at = _cut(_open(page), "all low", "99")          # every tau is below 99
    assert any("`<= 99`" in str(e.value) for e in at.error), [str(e.value) for e in at.error]
    assert "custom_categories" not in at.session_state


# ---------------------------------------------------------------------------
# What the section tells the user
# ---------------------------------------------------------------------------

def test_the_closed_line_counts_the_created_features(page):
    at = _merge(_open(page), "arm", ["treatment"], [("control", ["DMSO"])])
    assert (_section(at).label, _is_open(at)) == (_SECTION, False)
    assert "1 created" in _section(at).help


def test_the_collapse_button_closes_the_section_and_keeps_the_half_filled_form(page):
    at = _show(_open(page))
    _widget(at, "multiselect", "Merge values of").set_value(["treatment"])
    _run(at)

    collapse = _keyed(at, "button", "cc_collapse_button")
    assert collapse.label == ":material/expand_less:"      # the arrow alone; its tooltip names it
    collapse.click()
    at = _run(at)

    assert not _is_open(at)
    _run(at)                                               # closed for more than one run
    assert _widget(_show(at), "multiselect", "Merge values of").value == ["treatment"]


def test_the_button_opens_the_form_at_the_top_of_the_right_column(page):
    at = _show(_open(page))
    labels = [getattr(element, "label", None) for element in _in_order(at.main)]
    # After everything in the left column and above the filters, which get its features;
    # the name is asked for first.
    assert (labels.index("Statistical Comparison between Two Groups") < labels.index(_NAME)
            < labels.index("Merge values of") < labels.index("Select treatment(s)"))

    # It opens only: the second click of a double-click must not close the form again.
    _section(at).click()
    assert _is_open(_run(at))


def test_another_upload_starts_with_the_section_closed_and_its_form_empty(page):
    at = _show(_open(page))
    _widget(at, "text_input", _NAME).set_value("half typed")
    _run(at)

    page["name"] = "next_experiment.csv"
    at = _run(at)

    assert not _is_open(at)
    assert _widget(_show(at), "text_input", _NAME).value == ""


def test_the_list_shows_each_whole_definition(page):
    at = _merge(_open(page), "arm", ["treatment"], [("control", ["DMSO"])])
    at = _show(_cut(at, "tau band", "2.1"))

    rows = [str(m.value) for m in at.markdown]
    # Values and range names are file or typed text inside Markdown: each in a code span.
    assert any(all(part in row for part in ("`arm`", "`treatment`", "`control`", "`DMSO`"))
               for row in rows), rows
    assert any(all(part in row for part in ("`tau band`", "`tau`", "2.1", "`<= 2.1`", "`> 2.1`"))
               for row in rows), rows


def test_an_untouched_form_asks_for_nothing(page):
    at = _show(_open(page))
    assert not any("Pick at least one" in caption for caption in _captions(at))

    _widget(at, "radio", "Create from").set_value("A numerical feature")
    at = _run(at)
    assert not any("at least one number" in caption for caption in _captions(at))
    assert not at.error


def test_the_form_names_a_mistyped_split_before_create(page):
    at = _show(_open(page))
    _widget(at, "radio", "Create from").set_value("A numerical feature")
    _run(at)
    _widget(at, "text_input", _SPLIT).set_value("abc")
    at = _run(at)

    assert any("numbers separated by commas" in caption for caption in _captions(at)), _captions(at)
    assert not at.error


def test_a_split_outside_the_features_range_is_an_error_before_create(page):
    at = _show(_open(page))
    _widget(at, "radio", "Create from").set_value("A numerical feature")
    _run(at)
    _widget(at, "text_input", _SPLIT).set_value("99")          # every tau is below 99
    at = _run(at)

    # Create would refuse it, so it is an error from the start, not a warning first.
    assert any("`<= 99`" in str(e.value) and "min and max" in str(e.value) for e in at.error), \
        [str(e.value) for e in at.error]
    assert not at.warning
    # How ranges are ordered and merged is set apart from the boxes it explains.
    assert any("order ranges by name" in str(i.value) for i in at.info), [str(i.value) for i in at.info]


def test_the_form_names_a_reserved_group_name_before_create(page):
    at = _show(_open(page))
    _widget(at, "multiselect", "Merge values of").set_value(["treatment"])
    _run(at)
    _widget(at, "text_input", "Group name").set_value("All")
    _widget(at, "multiselect", "Values in the group").set_value(["DMSO"])
    at = _run(at)

    assert any("`All`" in caption and "group name" in caption for caption in _captions(at)), _captions(at)
    assert not at.error


def test_with_one_feature_the_rule_sits_above_the_group_rows(page):
    at = _show(_open(page))
    assert _widget(at, "radio", "Create from").options == ["Categorical feature(s)", "A numerical feature"]
    # The words sit beside the two choices as text; the radio keeps the same label, hidden.
    assert _comes_before(at, "Create from", "Create from")
    _widget(at, "multiselect", "Merge values of").set_value(["treatment"])
    at = _run(at)

    rule = "Provide a group name to a subset of values (unnamed values keep their own name)."
    assert _captions(at).count(rule) == 1
    assert _comes_before(at, rule, "Group name")
    # Nothing is wrong yet, so the message line below the rows stays empty until Create is pressed.
    assert not any("No group yet" in caption for caption in _captions(at)) and not at.error


def test_a_group_with_values_and_no_name_is_asked_for_its_name(page):
    at = _show(_open(page))
    _widget(at, "multiselect", "Merge values of").set_value(["day", "dish"])
    at = _run(at)
    # With several features a group is optional; the name of a group that holds values is not.
    assert "optional" not in _widget(at, "text_input", "Group name").placeholder
    hint = "Provide a group name to a subset of combinations (unnamed combinations are named as `day::dish`)."
    assert any(hint in caption for caption in _captions(at)), _captions(at)
    assert _comes_before(at, hint, "Group name")

    _widget(at, "multiselect", "Values in the group").set_value(["Day 2::D1", "Day 2::D2"])
    at = _run(at)
    # The whole group is named, so the line does not read as one value left without a group.
    assert any("`Day 2::D1`, `Day 2::D2`" in caption and "has no name" in caption
               for caption in _captions(at)), _captions(at)


def test_a_group_that_holds_every_value_is_an_error_before_create(page):
    at = _show(_open(page))
    _widget(at, "multiselect", "Merge values of").set_value(["treatment"])
    _run(at)
    _widget(at, "text_input", "Group name").set_value("everyone")
    _widget(at, "multiselect", "Values in the group").set_value(["DMSO", "Drug"])
    at = _run(at)

    assert any("`everyone`" in str(e.value) and "nothing to compare" in str(e.value) for e in at.error), \
        [str(e.value) for e in at.error]
    assert not at.warning


def test_the_form_names_a_reserved_range_name_before_create(page):
    at = _show(_open(page))
    _widget(at, "radio", "Create from").set_value("A numerical feature")
    _run(at)
    _widget(at, "text_input", _SPLIT).set_value("2.1")
    _run(at)
    _widget(at, "text_input", "Name for `> 2.1`").set_value("the rest")
    at = _run(at)

    assert any("`the rest`" in caption and "range name" in caption for caption in _captions(at)), _captions(at)


# ---------------------------------------------------------------------------
# The stored table, deletion, a new upload, the column review
# ---------------------------------------------------------------------------

def test_the_stored_table_never_gains_the_created_column(page):
    at = _merge(_open(page), "arm", ["treatment"], [("control", ["DMSO"])])

    stored = at.session_state["_table_session"].interpretation[0]
    assert list(stored.columns) == ["cell_id", "treatment", "day", "dish", "tau", "intensity"]
    assert stored["treatment"].tolist() == _frame()["treatment"].tolist()
    assert "arm" in at.session_state.vis_df.columns
    assert at.get("plotly_chart")


@pytest.mark.parametrize("kind, key, value", [
    ("multiselect", "vis_encoding_color_by", ["replicate"]),
    ("selectbox", "analysis_control_separate_by", "replicate"),
    ("selectbox", "vis_encoding_collapse_by", "replicate"),
])
def test_deleting_a_column_that_plots_and_filters_use_leaves_the_page_running(page, kind, key, value):
    at = _merge(_open(page), "replicate", ["day", "dish"])
    _widget(at, "multiselect", "Select replicate(s)").set_value(
        ["Day 2::D1", "Day 2::D2", "Day 5::D1"])
    _run(at)
    _keyed(at, kind, key).set_value(value)
    at = _run(at)
    assert at.get("plotly_chart")

    _widget(_show(at), "button", _DELETE).click()
    at = _run(at)

    assert _created(at) == []
    assert "Select replicate(s)" not in _filter_labels(at)
    assert "replicate" not in at.session_state.vis_df.columns
    assert at.get("plotly_chart")


def test_delete_keeps_the_section_open_and_undo_puts_the_feature_back(page):
    at = _merge(_open(page), "pair", ["treatment", "day"])
    at = _merge(at, "arm", ["treatment"], [("control", ["DMSO"])])
    at = _show(_merge(at, "replicate", ["day", "dish"]))

    _widget(at, "button", _DELETE, 1).click()              # the middle row: arm
    at = _run(at)

    assert _created(at) == ["pair", "replicate"]
    # The section must not close under the user's hand; its button counts what is left.
    assert _is_open(at) and "2 created" in _section(at).help
    # The Undo line takes the row's place, so the row below does not move under the pointer.
    lines = [str(m.value) for m in at.markdown]
    place = [next(at for at, line in enumerate(lines) if line.startswith(start))
             for start in ("`pair`", "Deleted `arm`", "`replicate`")]
    assert place == sorted(place), lines

    _undo_buttons(at)[0].click()
    at = _run(at)

    # Back in its place, with its groups.
    assert at.session_state["custom_categories"]["definitions"] == [
        {"name": "pair", "sources": ["treatment", "day"], "groups": {}},
        {"name": "arm", "sources": ["treatment"], "groups": {"control": ["DMSO"]}},
        {"name": "replicate", "sources": ["day", "dish"], "groups": {}}]
    assert "Select arm(s)" in _filter_labels(at)
    assert _is_open(at)
    assert not _undo_buttons(at)


def test_undo_is_offered_until_the_next_feature_is_created(page):
    at = _merge(_open(page), "arm", ["treatment"], [("control", ["DMSO"])])
    _widget(_show(at), "button", _DELETE).click()
    at = _run(at)
    assert _undo_buttons(at)

    at = _merge(at, "replicate", ["day", "dish"])
    assert not _undo_buttons(_show(at))


def test_undo_does_not_follow_to_another_upload(page):
    at = _merge(_open(page), "arm", ["treatment"], [("control", ["DMSO"])])
    _widget(_show(at), "button", _DELETE).click()
    _run(at)

    page["name"] = "next_experiment.csv"
    at = _run(at)

    assert not _undo_buttons(_show(at))
    assert _section(at).label == _SECTION


def test_deleting_the_class_column_leaves_classification_running(page):
    at = _merge(_open(page), "arm", ["treatment"], [("control", ["DMSO"])])
    at.radio[0].set_value("**Multivariate**")
    _run(at)
    at.radio[1].set_value("Classification")
    _run(at)
    _keyed(at, "multiselect", "classify_by_multiselect").set_value(["arm"])
    _run(at)

    _widget(_show(at), "button", _DELETE).click()
    at = _run(at)

    assert _created(at) == []
    assert "arm" not in _keyed(at, "multiselect", "classify_by_multiselect").options


def test_another_upload_starts_without_created_columns(page):
    at = _merge(_open(page), "arm", ["treatment"], [("control", ["DMSO"])])
    assert "Select arm(s)" in _filter_labels(at)

    page["name"] = "next_experiment.csv"
    at = _run(at)

    assert "Select arm(s)" not in _filter_labels(at)
    assert "arm" not in at.session_state.vis_df.columns


def test_created_columns_outlast_a_reopened_review_and_the_form_does_not(page):
    at = _merge(_open(page), "arm", ["treatment"], [("control", ["DMSO"])])
    _widget(_show(at), "text_input", _NAME).set_value("half typed")
    _run(at)

    _keyed(at, "button", "review_reopen").click()
    _run(at)
    _keyed(at, "button", "review_cancel").click()
    at = _run(at)

    assert "Select arm(s)" in _filter_labels(at)
    # The review closed the section; opened again, its form is empty.
    assert not _is_open(at)
    assert _widget(_show(at), "text_input", _NAME).value == ""


def test_a_created_feature_gives_way_when_the_table_takes_its_name(page):
    at = _merge(_open(page), "Row number", ["treatment"], [("control", ["DMSO"])])
    _keyed(at, "button", "review_reopen").click()
    _run(at)
    gen = at.session_state["_review_editor_gen"]
    # With no Row ID the rows are numbered under "Row number".
    _keyed(at, "selectbox", f"review_role_{gen}_cell_id").set_value("Categorical")
    _run(at)
    _keyed(at, "button", "review_use").click()
    at = _run(at)

    assert _created(at) == []
    assert at.session_state.vis_df["Row number"].nunique() == len(_frame())
    assert any("Row number" in str(toast.value)[:104] for toast in at.toast), [str(t.value) for t in at.toast]


def test_a_created_column_is_removed_with_its_source_and_the_toast_says_so_first(page):
    at = _merge(_open(page), "arm", ["treatment"], [("control", ["DMSO"])])
    _keyed(at, "button", "review_reopen").click()
    _run(at)
    gen = at.session_state["_review_editor_gen"]
    _keyed(at, "selectbox", f"review_role_{gen}_treatment").set_value("Ignore")
    _run(at)
    _keyed(at, "button", "review_use").click()
    at = _run(at)

    assert _created(at) == []
    assert "Select arm(s)" not in _filter_labels(at)
    toasts = [str(t.value) for t in at.toast]
    assert any(t.startswith("Removed") and "arm" in t[:104] and "treatment" in t[:104]
               for t in toasts), toasts


# ---------------------------------------------------------------------------
# A band column describes its own source
# ---------------------------------------------------------------------------

def _classify_by_band(page, features):
    """Classify by a band cut from tau; returns the page and the scripts exported before."""
    page["features"] = features
    at = _cut(_open(page), "tau band", "2.1")
    at.radio[0].set_value("**Multivariate**")
    _run(at)
    at.radio[1].set_value("Classification")
    _run(at)
    before = len(page["scripts"])
    _keyed(at, "multiselect", "classify_by_multiselect").set_value(["tau band"])
    return _run(at), before


def test_classification_is_blocked_while_the_class_was_cut_from_an_input(page):
    at, before = _classify_by_band(page, ["tau", "intensity"])

    errors = [str(e.value) for e in at.error]
    assert any("tau band" in e and "tau" in e for e in errors), errors
    assert not any("Running" in str(m.value) for m in at.markdown)
    # Nothing was trained, so no result is on offer to export.
    assert page["scripts"][before:] == []


def test_classification_runs_when_the_source_feature_is_not_an_input(page):
    at, before = _classify_by_band(page, ["intensity"])

    assert not at.error, [str(e.value) for e in at.error]
    running = next(str(m.value) for m in at.markdown if "Running" in str(m.value))
    # Class names are file or typed values inside Markdown: "<= 2.1" must stay literal.
    assert "to classify between: `" in running, running
    assert [state["method"] for state in page["scripts"][before:]] == ["Classification"]


def test_feature_comparison_warns_when_its_groups_were_cut_from_the_plotted_feature(page):
    at = _cut(_open(page), "tau band", "2.1")
    assert not at.warning

    _keyed(at, "multiselect", "vis_encoding_color_by").set_value(["tau band"])
    at = _run(at)

    warnings = [str(w.value) for w in at.warning]
    assert any("tau band" in w and "tau" in w for w in warnings), warnings


def test_the_download_icon_shows_beside_the_button_once_a_feature_is_created(page):
    def after_button(at):
        elements = list(_in_order(at.main))
        keys = [getattr(element, "key", None) for element in elements]
        return elements[keys.index("cc_open_button") + 1]

    at = _open(page)
    assert after_button(at).type != "download_button"
    at = _merge(at, "arm", ["treatment"], [("control", ["DMSO"])])
    icon = after_button(at)
    assert (icon.type, icon.proto.label) == ("download_button", ":material/download:")


def test_the_download_is_the_file_as_read_plus_the_created_column(page, monkeypatch, isolated_config_paths):
    # No Row ID, an Ignored column and a missing category: the analysis table differs from the file in all three.
    frame = _frame().drop(columns="cell_id").assign(note="x")
    frame.loc[0, "dish"] = None
    page["frame"] = frame
    isolated_config_paths[1].write_text(toml.dumps({"current_profile": "p", "profiles": {"p": {
        "unique_row_id_col": "", "categorical_cols": ["treatment", "day", "dish"],
        "all_numerical_features": ["tau", "intensity"], "ignored_cols": ["note"],
        "feature_groups": {"Uncategorized Features": ["tau", "intensity"]}}}}), encoding="utf-8")
    downloads = {}
    real = st.download_button
    def recording(label, data, *args, **kwargs):
        downloads[kwargs.get("key")] = (data, kwargs.get("file_name"))
        return real(label, data, *args, **kwargs)
    monkeypatch.setattr(st, "download_button", recording)

    at = _merge(_open(page), "arm", ["treatment"], [("control", ["DMSO"])])
    _widget(at, "multiselect", "Select treatment(s)").set_value(["Drug"])
    _run(at)
    data, file_name = downloads["cc_download_button"]
    table = pd.read_csv(io.StringIO(data()))
    assert file_name == "cells_with_categories.csv"
    assert list(table.columns) == [*frame.columns, "arm"]
    assert len(table) == len(frame)    # every row, whatever the filters hold
    assert pd.isna(table.loc[0, "dish"])
    assert table["arm"].tolist() == frame["treatment"].replace({"DMSO": "control"}).tolist()


def test_a_table_and_each_module_it_draws_count_once(page):
    """The progress counts (src/stats.py): reruns and redraws are not more tables."""
    from src import stats

    def counted():   # without the time-of-day flag, which depends on when the suite runs
        return [{name: n for name, n in day.items() if name != "late"} for day in stats.load().values()]

    at = _open(page)                       # Feature Comparison draws tau at once
    assert [t.value for t in at.toast if "First look" in t.value], "the first analysis is announced"
    _run(_run(at))
    assert counted() == [{"analyses": 1, "modules": {"Feature Comparison": 1}}]
    page["name"] = "second.csv"            # a new upload
    page["frame"] = _frame().assign(tau=lambda frame: frame["tau"] + 1)
    _run(_run(at))
    assert counted() == [{"analyses": 2, "modules": {"Feature Comparison": 2}}]
