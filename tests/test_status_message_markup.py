"""User-supplied names and values remain literal in Markdown status messages. Code spans
protect interpolated content while deliberate message formatting remains intact.
"""
import re

import pandas as pd
import plotly.graph_objects as go
import pytest

from src.column_roles import (
    ROLE_CATEGORICAL,
    ROLE_NUMERICAL,
    ROLE_ROW_ID,
    code_span,
    enforce_role_invariants,
)
from src.dataset_io import review_blocking_reason
from src.widgets import review_table_widget as gate
from src.widgets.encoding_state import dropped_channel_note

# Names a scientist can plausibly type or export, each carrying Markdown that would
# change or eat the text around it.
MARKUP_NAMES = ("*note*", "__x__", "a_b_c", "[note](x)", "cell`id", "#1", "a*b")

_SPAN = re.compile(r"(`+)(?:.*?)\1", re.DOTALL)


def _prose(message):
    """The message with every code span removed: what Markdown can still interpret."""
    return _SPAN.sub("", message)


def _carries_no_loose_markup(message):
    """No emphasis or link character survives outside a code span."""
    return not set(_prose(message)) & set("*_[]`")


@pytest.fixture
def acw(tmp_path, monkeypatch):
    from src import analysis_config as module

    monkeypatch.setattr(module, "_ANALYSIS_CONFIG_PATH", tmp_path / "analysis_config.toml")
    module.st.session_state.pop("current_profile", None)
    return module


# ------------------------------------------------------------------------- code_span

@pytest.mark.parametrize("name", MARKUP_NAMES)
def test_a_span_holds_the_name_exactly_as_spelled(name):
    span = code_span(name)
    assert name in span
    assert _prose(span) == ""          # the whole thing is inside the span


def test_a_name_containing_backticks_gets_a_longer_fence():
    """One backtick would end the span early and spill the rest into the prose."""
    assert code_span("a`b") == "``a`b``"
    assert code_span("a``b") == "```a``b```"


def test_a_name_that_begins_or_ends_with_a_backtick_is_padded():
    """CommonMark strips one leading and one trailing space, so the padding is invisible."""
    assert code_span("`id") == "`` `id ``"
    assert code_span("id`") == "`` id` ``"


def test_an_empty_value_still_makes_a_valid_span():
    """A pair of backticks with nothing between them is not a span at all."""
    assert code_span("") == "` `"


def test_a_non_string_value_is_accepted():
    """Cell values arrive as whatever the column holds."""
    assert code_span(7) == "`7`"


# ------------------------------------------------- the messages that carry file content

@pytest.mark.parametrize("name", MARKUP_NAMES)
def test_the_row_id_reason_spans_both_the_column_and_the_repeated_value(name):
    """It interpolates a column name *and* a raw cell value -- the only message that
    quotes data rather than a header."""
    df = pd.DataFrame({name: ["__x__", "__x__", "c3"],
                       "treatment": ["DMSO", "PD-L1", "DMSO"],
                       "Area": [301.2, 288.5, 340.2]})
    roles = {name: ROLE_ROW_ID, "treatment": ROLE_CATEGORICAL, "Area": ROLE_NUMERICAL}

    message = review_blocking_reason(df, roles)

    assert code_span(name) in message
    assert code_span("__x__") in message
    assert _carries_no_loose_markup(message), message


def test_the_row_id_reason_spans_the_name_in_its_other_two_branches():
    """Empty-everywhere and blank-in-some-rows quote the column but no value."""
    for column in ([None, None, None], ["a", None, "c"]):
        df = pd.DataFrame({"*note*": column, "Area": [1.0, 2.0, 3.0]})
        message = review_blocking_reason(df, {"*note*": ROLE_ROW_ID,
                                              "Area": ROLE_NUMERICAL})
        assert code_span("*note*") in message, message
        assert _carries_no_loose_markup(message), message


def test_the_comma_decimal_note_spans_its_column_for_the_gate():
    """The gate formats the shared decimal hint for Markdown; reader warnings use plain
    text.
    """
    from src.dataset_io import _comma_decimal_hint

    df = pd.DataFrame({"cell_id": ["a", "b"], "*val*": ["1,5", "2,5"]})
    # The gate's caller asks for spans; the reader's default keeps the plain quotes that
    # `_as_html` escapes, since a backtick there would just be a backtick on screen.
    assert code_span("*val*") in _comma_decimal_hint(df, mark=code_span)
    assert "'*val*'" in _comma_decimal_hint(df)


def test_the_one_role_per_column_notice_spans_both_names():
    """Two column names in one sentence, from the table's own dropdowns."""
    roles = {"*keeps*": ROLE_ROW_ID, "__loses__": ROLE_ROW_ID}
    _roles, _groups, notices = enforce_role_invariants(
        roles, {}, numeric_cols=set(),
        previous_roles={"*keeps*": ROLE_ROW_ID, "__loses__": ROLE_CATEGORICAL})

    assert notices
    assert code_span("*keeps*") in notices[0]
    assert code_span("__loses__") in notices[0]
    assert _carries_no_loose_markup(notices[0]), notices[0]


def test_the_duplicate_group_warning_spans_the_typed_name():
    gate.st.session_state._review_group_names = ["*lifetime*"]
    message = gate._group_name_error("*lifetime*")
    assert code_span("*lifetime*") in message
    assert _carries_no_loose_markup(message), message


def test_the_ungrouped_marker_warning_spans_the_marker():
    from src.column_roles import NO_GROUP

    gate.st.session_state._review_group_names = []
    message = gate._group_name_error(NO_GROUP)
    assert code_span(NO_GROUP) in message
    assert _carries_no_loose_markup(message), message


@pytest.mark.parametrize("name", MARKUP_NAMES)
def test_the_profile_errors_span_the_profile_name(acw, name):
    """Profile names are typed into the Save-as box, so they are user text too."""
    for message in (acw.rename_profile(name, "other"), acw.delete_profile(name)):
        assert code_span(name) in message
        assert _carries_no_loose_markup(message), message


def test_the_already_exists_error_spans_the_new_name(acw):
    roles = {"cell_id": ROLE_ROW_ID, "Area": ROLE_NUMERICAL}
    acw.save_working_copy("pdl1", roles, {})
    acw.save_working_copy("*taken*", roles, {})

    message = acw.rename_profile("pdl1", "*taken*")

    assert code_span("*taken*") in message
    assert _carries_no_loose_markup(message), message


@pytest.mark.parametrize("name", MARKUP_NAMES)
def test_the_thin_group_warning_spans_its_group_and_its_section(name, monkeypatch):
    """Group and section labels come from file values and must display literally."""
    from src.vis import feature_comparison

    captured = []
    monkeypatch.setattr(feature_comparison.st, "warning", lambda text, **kw: captured.append(text))
    df = pd.DataFrame({"grp": ["ctrl", "ctrl", name], "Area": [1.0, 2.0, 3.0]})

    feature_comparison._add_effect_size_annotations(
        go.Figure(), df, "Area", ["ctrl", name], "grp", [("ctrl", name)], "black",
        selected_pairs=[("ctrl", name)], statistical_test="Independent t-test",
        section_label=name)

    assert captured, "the thin-group notice did not fire"
    assert code_span(name) in captured[0]
    assert _carries_no_loose_markup(captured[0]), captured[0]


def test_the_skipped_pair_warning_spans_its_groups(monkeypatch):
    """A pair with an empty group is named in a warning; its labels are file values."""
    from src.vis import feature_comparison

    captured = []
    monkeypatch.setattr(feature_comparison.st, "warning", lambda text, **kw: captured.append(text))
    df = pd.DataFrame({"grp": ["ctrl"] * 3, "Area": [1.0, 2.0, 3.0]})

    feature_comparison._add_effect_size_annotations(
        go.Figure(), df, "Area", ["ctrl", "a::mouse::b"], "grp", [("ctrl", "a::mouse::b")], "black",
        selected_pairs=[("ctrl", "a::mouse::b")], effect_size_method="Glass's Delta")

    skipped = [text for text in captured if text.startswith("Skipping pair")]
    assert skipped, captured
    assert code_span("a::mouse::b") in skipped[0] and "::" not in _prose(skipped[0]), skipped[0]


@pytest.mark.parametrize("name", MARKUP_NAMES)
def test_the_dropped_channel_note_spans_both_of_its_columns(name):
    """The collapse note names the replicate column and the one it swallowed."""
    note = dropped_channel_note("shape", name, "__cell_line__")

    assert code_span(name) in note and code_span("__cell_line__") in note
    # Preserve the intentional Shape by emphasis; inspect only the interpolated content.
    prose = _prose(note).replace("**Shape by**", "")
    assert not set(prose) & set("*_[]`"), prose


# A combination such as ctrl::mouse::day1 holds ":mouse:", which Streamlit draws as an emoji.
EMOJI_VALUE = "Drug::rat::Day 10"


def _conflicting_filters_app():
    import pandas as pd
    import streamlit as st

    from src.widgets.filter_widgets import filters_widget

    st.session_state.setdefault("treatment_multiselect", ["DMSO"])
    st.session_state.setdefault("arm_multiselect", ["Drug::rat::Day 10"])
    filters_widget(pd.DataFrame({
        "treatment": ["DMSO", "DMSO", "Drug", "Drug"],
        "arm": ["DMSO::mouse::Day 2", "DMSO::mouse::Day 3", "Drug::rat::Day 10", "Drug::rat::Day 11"],
    }), ["treatment", "arm"])


def test_the_deselected_notice_spans_its_values():
    """Filter values come from the file or a created column and must display literally."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_function(_conflicting_filters_app).run()

    assert not at.exception
    notice = next(str(m.value) for m in at.markdown if "Deselected" in str(m.value))
    assert code_span(EMOJI_VALUE) in notice or code_span("DMSO") in notice, notice
    assert "::" not in _prose(notice), notice


def test_a_filter_cause_spans_its_values():
    """The cause named in the notice ("no rows with arm = ...") holds values too."""
    from src.widgets.filter_widgets import describe_selection
    from src.widgets.multiselect_modes import EXCEPT_LABEL

    assert describe_selection("arm", [EMOJI_VALUE]) == f"arm = {code_span(EMOJI_VALUE)}"
    assert describe_selection("arm", [EXCEPT_LABEL, EMOJI_VALUE]) == f"arm ≠ {code_span(EMOJI_VALUE)}"


def test_the_pearson_line_spans_its_group():
    """Without Separate by the group label is still a file value inside Markdown."""
    import streamlit as st

    from src.vis.distribution_2d import feature_2d_distribution_plot

    st.session_state.update(plot_point_size=5, plot_axis_label_size=18, plot_legend_size=16)
    df = pd.DataFrame({
        "cell_id": [str(i) for i in range(12)],
        "x": [float(i) for i in range(12)],
        "y": [float(i) * 2 + (i % 3) for i in range(12)],
        "arm": [EMOJI_VALUE, "DMSO::mouse::Day 2"] * 6,
    })

    _fig, statistics, _ = feature_2d_distribution_plot(
        df, unique_row_id_col="cell_id", selected_x="x", selected_y="y",
        color_by=["arm"])

    # Inside its colour span, the group is still one code span.
    assert re.search(rf"\*\*<span style='color:[^']*'>{re.escape(code_span(EMOJI_VALUE))}</span>:\*\* Pearson r",
                     statistics), statistics
    assert "::" not in _prose(statistics), statistics


# --------------------------------------------- the markup that is ours and must survive

def test_the_at_the_cap_message_keeps_its_deliberate_bold(acw):
    """Escaping user content preserves the message's own bold section label."""
    roles = {"cell_id": ROLE_ROW_ID, "Area": ROLE_NUMERICAL}
    for i in range(acw.MAX_PROFILES):
        acw.save_working_copy(f"p{i}", roles, {})

    message = acw.save_working_copy("one too many", roles, {})

    assert f"**{acw.MANAGE_LABEL}**" in message, message


# ------------------------------------------------------------- line breaks

def test_a_blank_line_cannot_end_the_span():
    """CommonMark ends a code span at a blank line; the rest would then render as markup."""
    span = code_span("blank\n\nline<img src=x onerror=alert(1)>")

    assert "\n" not in span and "\r" not in span
    assert "blank line<img src=x onerror=alert(1)>" in span
    assert _prose(span) == ""


# ------------------------------------------------- classification per-class table

SCORES = {"n": 3, "precision": 1.0, "recall": 0.5, "specificity": 1.0, "youdens_j": 0.5, "f1_score": 0.6667}


def test_per_class_rows_carry_the_header_each_class_and_the_average():
    """One source of rows for the app table, the exported report, and their parity test."""
    from src.classify import per_class_metric_rows

    rows = per_class_metric_rows({"accuracy": 1.0, "per_class": {"a": SCORES, "b": SCORES}})

    assert rows[0] == ["Class", "N", "Precision", "Recall", "Specificity", "Youden's J", "F1 Score"]
    assert rows[1] == ["a", "3", "1.0000", "0.5000", "1.0000", "0.5000", "0.6667"]
    assert rows[-1] == ["Average", "3.00", "1.0000", "0.5000", "1.0000", "0.5000", "0.6667"]
    assert len(per_class_metric_rows({"accuracy": 1.0, "per_class": {"a": SCORES}})) == 2


def test_class_names_stay_literal_in_the_per_class_table():
    """The table is HTML for st.html: class values are escaped, and nothing is Markdown."""
    from src.classify import create_per_class_metrics_table

    hostile = "a|b `c` [d](e)\n\nf"
    metrics = {"accuracy": 1.0, "per_class": {"<img src=x onerror=alert(1)>": SCORES, hostile: SCORES}}

    table = create_per_class_metrics_table(metrics, "F1 Score")

    assert "<img" not in table
    assert "&lt;img src=x onerror=alert(1)&gt;" in table
    assert f">{hostile}<" in table                  # literal in HTML; only Markdown would parse it
    assert "|" not in table.replace(hostile, "")    # no Markdown table left anywhere
    # The tuned metric is marked on its heading, every class cell, and the Average cell.
    assert table.count('class="fp-tuned"') == 1 + len(metrics["per_class"]) + 1
    assert 'class="fp-tuned"' not in create_per_class_metrics_table(metrics, "None")


def test_a_classification_error_is_shown_as_one_literal_span(install_page_table):
    """run_classification writes plain text that names the split column: `cost ($)` three
    times was drawn as a formula between its dollar signs."""
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    frame = pd.DataFrame({"cell_id": [f"c{i}" for i in range(40)],
                          "treatment": ["A", "B"] * 20,
                          "cost ($)": ["low"] * 20 + ["high"] * 20,
                          "feature_x": [float(i % 7) for i in range(40)],
                          "feature_y": [float(i % 5) for i in range(40)]})
    install_page_table(frame, {"Uncategorized Features": ["feature_x", "feature_y"]})
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "pages" / "data_analysis.py"))

    def run():
        at.run(timeout=90)
        assert not at.exception, [e.value for e in at.exception]

    run()
    for choose in (lambda: at.radio[0].set_value("**Multivariate**"),
                   lambda: at.radio[1].set_value("Classification"),
                   lambda: at.multiselect(key="ms_Uncategorized Features").set_value(["All"]),
                   lambda: at.multiselect(key="classify_by_multiselect").set_value(["treatment"]),
                   lambda: at.selectbox(key="analysis_control_split_by").set_value("cost ($)"),
                   # Two values leave one to train on, so tuning refuses and names the column.
                   lambda: at.selectbox(key="analysis_control_threshold_method").set_value("Balanced Accuracy")):
        choose()
        run()

    (shown,) = [str(box.value) for box in at.error]
    assert shown.count("cost ($)") == 3 and "$" not in _prose(shown)
