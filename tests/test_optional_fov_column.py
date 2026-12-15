"""The FOV column is optional and never invented; a present one is an ordinary
categorical, stringified and "N/A"-filled like any other.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import dataset_io


def test_a_numeric_fov_column_is_a_label_not_a_duplicated_feature():
    """A numeric FOV column must be a label, and must appear exactly once."""
    # The FOV column is also listed as categorical, as a legacy profile's FOV is read.
    cats = ["well"]

    df = pd.DataFrame({"row": ["a", "b"], "well": [1, 2], "feat": [0.1, 0.2]})
    fixed, _warning, error = dataset_io.check_and_fix_df(df, cats, "row")
    assert error == ""
    out, groups, _w, _e = dataset_io.get_features(fixed, cats, "row")

    assert not out.columns.duplicated().any()
    assert list(out.columns) == ["row", "well", "feat"]
    assert groups == {"Uncategorized Features": ["feat"]}
    assert out["well"].tolist() == ["1", "2"]  # a label, not a measurement


def _no_fov_frame():
    return pd.DataFrame({"cell_id": ["a", "b"], "treatment": ["ctrl", "drug"],
                         "Lifetime fit_ch1: T1": [0.4, 0.5]})


def test_get_features_keeps_a_fov_less_frame():
    """No FOV column is a valid analysis, not a KeyError in the prune."""
    out, groups, _w, error = dataset_io.get_features(
        _no_fov_frame(), ["treatment"], "cell_id")
    assert error == ""
    assert list(out.columns) == ["cell_id", "treatment", "Lifetime fit_ch1: T1"]


def test_get_features_keeps_a_present_fov_column_exactly_once():
    """The FOV column is retained exactly once."""
    df = _no_fov_frame()
    df["image_name"] = ["f1", "f2"]
    out, _g, _w, _e = dataset_io.get_features(
        df, ["treatment", "image_name"], "cell_id")
    assert list(out.columns).count("image_name") == 1


def test_blank_fov_cells_read_na_like_every_other_categorical():
    df = pd.DataFrame({"cell_id": ["a", "b"], "image_name": ["f1", None],
                       "feat": [1.0, 2.0]})
    fixed, _warning, _error = dataset_io.check_and_fix_df(
        df, ["image_name"], "cell_id")
    assert fixed["image_name"].tolist() == ["f1", "N/A"]


def test_a_fov_column_blank_in_every_row_is_dropped_and_named():
    """The empty-column rule already handles it; there is no FOV special case."""
    df = pd.DataFrame({"cell_id": ["a", "b"], "image_name": [None, None],
                       "feat": [1.0, 2.0]})
    fixed, warning, error = dataset_io.check_and_fix_df(
        df, ["image_name"], "cell_id")
    assert error == ""
    assert "image_name" not in fixed.columns
    assert "image_name" in warning and "all empty" in warning


def test_a_column_the_numeric_rule_rejects_is_named_not_silently_dropped():
    """25% non-numeric, so the 1% rule leaves it as text -- and the prune cuts it."""
    df = pd.DataFrame({"cell_id": list("abcd"),
                       "mostly_num": ["1", "2", "3", "oops"],
                       "Lifetime fit_ch1: T1": [1.0, 2.0, 3.0, 4.0]})
    out, _groups, warning, error = dataset_io.get_features(
        df, [], "cell_id")
    assert error == ""
    assert "mostly_num" not in out.columns
    assert "mostly_num" in warning and "not analysed" in warning


def test_the_prune_warning_is_singular_for_exactly_one_dropped_column():
    df = pd.DataFrame({"cell_id": ["a", "b"], "text_col": ["x", "y"],
                       "Lifetime fit_ch1: T1": [1.0, 2.0]})
    _out, _groups, warning, _error = dataset_io.get_features(
        df, [], "cell_id")
    assert "Warning: 1 column was not analysed: text_col.\n" in warning


def test_the_prune_warning_truncates_and_pluralizes_past_five_dropped_columns():
    bad_cols = {f"bad{i}": ["x", "y"] for i in range(7)}
    df = pd.DataFrame({"cell_id": ["a", "b"], **bad_cols,
                       "Lifetime fit_ch1: T1": [1.0, 2.0]})
    _out, _groups, warning, _error = dataset_io.get_features(
        df, [], "cell_id")
    assert "Warning: 7 columns were not analysed: " in warning
    assert "and 2 more." in warning


def test_a_datetime_column_is_named_too():
    """Dates are deliberately skipped from numeric coercion, then pruned."""
    df = pd.DataFrame({"cell_id": ["a", "b"],
                       "acquired": pd.to_datetime(["2026-01-01", "2026-01-02"]),
                       "Lifetime fit_ch1: T1": [1.0, 2.0]})
    _out, _groups, warning, _error = dataset_io.get_features(
        df, [], "cell_id")
    assert "acquired" in warning


def test_nothing_is_reported_when_the_prune_drops_nothing():
    df = pd.DataFrame({"cell_id": ["a", "b"], "treatment": ["ctrl", "drug"],
                       "Lifetime fit_ch1: T1": [1.0, 2.0]})
    _out, _groups, warning, _error = dataset_io.get_features(
        df, ["treatment"], "cell_id")
    assert "not analysed" not in warning


def test_point_traces_build_without_a_customdata_column():
    import plotly.graph_objects as go

    from src.vis.helpers import add_interleaved_points_trace

    df = pd.DataFrame({"x": [1.0, 2.0, 3.0], "y": [1.0, 2.0, 3.0],
                       "cell_id": ["a", "b", "c"],
                       "_color_group": ["g", "g", "g"]})
    grouped = [(("g", None, None), df)]
    fig = go.Figure()
    add_interleaved_points_trace(
        fig=fig, grouped=grouped, color_map={"g": "#1f77b4"},
        shape_map=None, opacity_map=None, axis_labels=["x", "y"],
        text_col="cell_id",
        hovertemplate="<b>%{text}</b>",
    )
    assert len(fig.data) >= 1
    assert all(trace.customdata is None for trace in fig.data)


def test_the_point_plots_render_without_a_fov_column():
    """Point plots carry no FOV hover line and no customdata."""
    from src.vis.distribution_2d import feature_2d_distribution_plot
    from src.vis.feature_comparison import feature_comparison_plot

    df = pd.DataFrame({
        "cell_id": [f"c{i}" for i in range(12)],
        "treatment": ["ctrl", "drug"] * 6,
        "Lifetime fit_ch1: T1": [0.4, 0.5, 0.6, 0.45, 0.55, 0.65] * 2,
        "Lifetime fit_ch1: T2": [2.0, 2.2, 2.4, 2.1, 2.3, 2.5] * 2,
    })

    fig = feature_comparison_plot(
        df, unique_row_id_col="cell_id",
        selected_var="Lifetime fit_ch1: T1", color_by=["treatment"])
    assert fig is not None
    # Plotly displays dangling customdata references literally, so inspect hover
    # templates as well as checking that each figure builds.
    for trace in fig.data:
        assert trace.customdata is None
        hovertemplate = trace.hovertemplate or ""
        assert "<b>fov:</b>" not in hovertemplate
        assert "<b>Image:</b>" not in hovertemplate

    fig2, _table, _gmm = feature_2d_distribution_plot(
        df, unique_row_id_col="cell_id",
        selected_x="Lifetime fit_ch1: T1", selected_y="Lifetime fit_ch1: T2",
        color_by=["treatment"])
    assert fig2 is not None
    for trace in fig2.data:
        assert trace.customdata is None
        hovertemplate = trace.hovertemplate or ""
        assert "<b>fov:</b>" not in hovertemplate
        assert "<b>Image:</b>" not in hovertemplate


def test_fresh_visit_shows_phasor_plot(monkeypatch):
    """Before upload, the page offers Phasor Plot and the expected univariate methods."""
    from streamlit.testing.v1 import AppTest

    page = str(Path(__file__).resolve().parents[1] / "pages" / "data_analysis.py")
    at = AppTest.from_file(page)
    at.run(timeout=90)
    assert not at.exception
    assert at.radio[1].options == ["Feature Comparison", "Feature Histogram"]

    at.radio[0].set_value("**Bivariate**")
    at.run(timeout=90)
    assert not at.exception
    assert "Phasor Plot" in at.radio[1].options


def test_phasor_hides_when_loaded_feature_groups_lack_a_complete_gs_pair(monkeypatch, install_page_table):
    """A loaded frame with G but no matching S hides Phasor Plot."""
    from streamlit.testing.v1 import AppTest

    df = pd.DataFrame({
        "cell_id": ["a", "b", "c", "d"], "treatment": ["ctrl", "drug", "ctrl", "drug"],
        "feat1": [0.1, 0.2, 0.3, 0.4], "feat2": [1.0, 1.1, 1.2, 1.3],
        "Lifetime fit free_ch1: G(1st)": [0.1, 0.2, 0.3, 0.4],
    })
    feature_groups = {
        "Uncategorized Features": ["feat1", "feat2"],
        "Lifetime fit free_ch1": ["Lifetime fit free_ch1: G(1st)"],
    }
    install_page_table(df, feature_groups, "cell_id", ",")

    page = str(Path(__file__).resolve().parents[1] / "pages" / "data_analysis.py")
    at = AppTest.from_file(page)
    at.run(timeout=90)
    assert not at.exception
    at.radio[0].set_value("**Bivariate**")
    at.run(timeout=90)
    assert not at.exception
    assert "Phasor Plot" not in at.radio[1].options
    assert at.session_state["phasor_available"] is False


def test_phasor_shows_when_loaded_feature_groups_have_a_complete_gs_pair(monkeypatch, install_page_table):
    """A complete G/S pair for one harmonic makes the channel plottable."""
    from streamlit.testing.v1 import AppTest

    df = pd.DataFrame({
        "cell_id": ["a", "b", "c", "d"], "treatment": ["ctrl", "drug", "ctrl", "drug"],
        "feat1": [0.1, 0.2, 0.3, 0.4], "feat2": [1.0, 1.1, 1.2, 1.3],
        "Lifetime fit free_ch1: G(1st)": [0.1, 0.2, 0.3, 0.4],
        "Lifetime fit free_ch1: S(1st)": [0.4, 0.3, 0.2, 0.1],
    })
    feature_groups = {
        "Uncategorized Features": ["feat1", "feat2"],
        "Lifetime fit free_ch1": ["Lifetime fit free_ch1: G(1st)", "Lifetime fit free_ch1: S(1st)"],
    }
    install_page_table(df, feature_groups, "cell_id", ",")

    page = str(Path(__file__).resolve().parents[1] / "pages" / "data_analysis.py")
    at = AppTest.from_file(page)
    at.run(timeout=90)
    assert not at.exception
    at.radio[0].set_value("**Bivariate**")
    at.run(timeout=90)
    assert not at.exception
    assert "Phasor Plot" in at.radio[1].options
    assert at.session_state["phasor_available"] is True


def test_transition_rerun_fires_once_and_then_settles(monkeypatch, install_page_table):
    """A change in phasor availability triggers at most one rerun; settled state triggers none."""
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    install_page_table(_no_fov_frame(), {"Uncategorized Features": ["Lifetime fit_ch1: T1"]}, "cell_id", ",")

    rerun_calls = []
    real_rerun = st.rerun
    def counting_rerun(*a, **k):
        rerun_calls.append(1)
        return real_rerun(*a, **k)
    monkeypatch.setattr(st, "rerun", counting_rerun)

    page = str(Path(__file__).resolve().parents[1] / "pages" / "data_analysis.py")
    at = AppTest.from_file(page)
    at.run(timeout=90)
    assert not at.exception
    assert len(rerun_calls) <= 1
    settled_options = at.radio[1].options
    assert settled_options == ["Feature Comparison", "Feature Histogram"]

    calls_after_settling = len(rerun_calls)
    at.run(timeout=90)
    assert not at.exception
    assert len(rerun_calls) == calls_after_settling
    assert at.radio[1].options == settled_options


def test_extraction_shaped_table_has_ordinary_fov_category_and_needs_no_rerun(monkeypatch, install_page_table):
    """A complete G/S pair matches the preload default, needs no rerun, and treats image_name as an ordinary category."""
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    df = pd.DataFrame({
        "cell_id": ["a", "b", "c", "d"], "image_name": ["f1", "f1", "f2", "f2"],
        "treatment": ["ctrl", "drug", "ctrl", "drug"],
        "Lifetime fit free_ch1: G(1st)": [0.1, 0.2, 0.3, 0.4],
        "Lifetime fit free_ch1: S(1st)": [0.4, 0.3, 0.2, 0.1],
    })
    feature_groups = {"Lifetime fit free_ch1": [
        "Lifetime fit free_ch1: G(1st)", "Lifetime fit free_ch1: S(1st)"]}
    install_page_table(df, feature_groups, "cell_id", ",")

    rerun_calls = []
    real_rerun = st.rerun
    def counting_rerun(*a, **k):
        rerun_calls.append(1)
        return real_rerun(*a, **k)
    monkeypatch.setattr(st, "rerun", counting_rerun)

    page = str(Path(__file__).resolve().parents[1] / "pages" / "data_analysis.py")
    at = AppTest.from_file(page)
    at.run(timeout=90)
    assert not at.exception
    assert rerun_calls == []
    assert at.radio[1].options == ["Feature Comparison", "Feature Histogram"]
    assert at.session_state._review_roles["image_name"] == "categorical"
