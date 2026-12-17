"""Explore mode of 2D Feature Distribution: Pearson r of the picked features, and the
cell click that opens a pair's plot.

`pairwise_pearson` must give each pair's Pearson r over the rows where both features
have finite values, as `DataFrame.corr()` means it, without pandas' per-pair loop.
The reference is `np.corrcoef` on each pair's shared rows: pandas itself drifts on
badly scaled columns, and gives ±inf rather than NaN for a constant like 0.1.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import streamlit as st
import toml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import dataset_io
from src.feature_labels import format_feature_label
from src.vis import correlation_matrix
from src.vis.correlation_matrix import clicked_pair, correlation_matrix_plot, pairwise_pearson
from src.widgets.selection_widgets import feature_display_to_column, select_feature
from src.widgets.visualization_widgets import COLLAPSE_BY_KEY, FD_SEPARATE_BY_KEY

_PAGE = str(Path(__file__).resolve().parents[1] / "pages" / "data_analysis.py")


def _edge_frame(rows=400, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=rows)
    b = 0.6 * a + rng.normal(size=rows)
    b[rng.random(rows) < 0.2] = np.nan
    c = rng.normal(size=rows) - 0.3 * a
    c[[3, 7]] = [np.inf, -np.inf]
    # Constant only where `partner` has values, varying where it is missing.
    partner = rng.normal(size=rows)
    partner[rows // 2:] = np.nan
    on_shared = np.where(np.arange(rows) < rows // 2, 5.0, rng.normal(size=rows))
    one = np.full(rows, np.nan)
    one[10] = 4.0
    counts = pd.array(rng.integers(0, 9, size=rows), dtype="Int64")
    counts[rng.random(rows) < 0.1] = pd.NA
    return pd.DataFrame({
        "a": a, "b": b, "c": c, "constant": np.full(rows, 0.1),
        "partner": partner, "on_shared": on_shared, "one": one, "counts": counts,
        "big": 1e6 + 1e-3 * (a + rng.normal(size=rows)),
        "label": ["x"] * rows,     # a categorical column the matrix never reads
    })


def _reference(frame, features):
    out = pd.DataFrame(np.nan, index=features, columns=features)
    for first in features:
        for second in features:
            x = frame[first].to_numpy(dtype=float, na_value=np.nan)
            y = frame[second].to_numpy(dtype=float, na_value=np.nan)
            keep = np.isfinite(x) & np.isfinite(y)
            x, y = x[keep], y[keep]
            if len(x) >= 2 and np.ptp(x) > 0 and np.ptp(y) > 0:
                out.loc[first, second] = np.corrcoef(x, y)[0, 1]
    return out


_FEATURES = ["a", "b", "c", "constant", "partner", "on_shared", "one", "counts", "big"]


def test_pairwise_pearson_matches_each_pairs_shared_rows():
    frame = _edge_frame()
    got = pairwise_pearson(frame, _FEATURES)
    want = _reference(frame, _FEATURES)
    assert list(got.index) == _FEATURES and list(got.columns) == _FEATURES
    assert np.array_equal(np.isnan(got.to_numpy()), np.isnan(want.to_numpy())), (
        got.isna().astype(int) - want.isna().astype(int))
    np.testing.assert_allclose(got.to_numpy(), want.to_numpy(), atol=1e-9, equal_nan=True)


def test_constants_and_single_values_are_blank_never_infinite():
    got = pairwise_pearson(_edge_frame(), _FEATURES)
    assert got.loc["constant"].isna().all()
    assert got.loc["one"].isna().all()
    assert np.isnan(got.loc["on_shared", "partner"])
    assert np.isfinite(got.loc["on_shared", "a"])     # it varies over all rows
    assert np.isfinite(got.loc["big", "a"])           # a tiny spread on a large value is real
    assert np.isfinite(got.to_numpy()[~np.isnan(got.to_numpy())]).all()


def test_row_chunks_do_not_change_the_result():
    frame = _edge_frame(rows=1000, seed=3)
    whole = pairwise_pearson(frame, _FEATURES, chunk_rows=10_000)
    chunked = pairwise_pearson(frame, _FEATURES, chunk_rows=37)
    np.testing.assert_allclose(chunked.to_numpy(), whole.to_numpy(), atol=1e-12, equal_nan=True)


def test_a_row_subset_equals_correlating_those_rows_alone():
    frame = _edge_frame(rows=600, seed=5)
    rows = np.flatnonzero(np.random.default_rng(2).random(len(frame)) < 0.4)
    alone = pairwise_pearson(frame.iloc[rows].reset_index(drop=True), _FEATURES)
    subset = pairwise_pearson(frame, _FEATURES, rows=rows, chunk_rows=29)
    np.testing.assert_allclose(subset.to_numpy(), alone.to_numpy(), atol=1e-12, equal_nan=True)


def test_the_frame_is_left_as_it_was():
    frame = _edge_frame()
    before = frame.copy()
    pairwise_pearson(frame, _FEATURES)
    pd.testing.assert_frame_equal(frame, before)


def test_features_sharing_a_display_label_keep_their_own_rows():
    pair = ["Lifetime_nadh: t1", "SPCImage_nadh: t1"]
    assert format_feature_label(pair[0]) == format_feature_label(pair[1])
    rng = np.random.default_rng(1)
    frame = pd.DataFrame({pair[0]: rng.normal(size=50), pair[1]: rng.normal(size=50),
                          "area": rng.normal(size=50)})
    fig = correlation_matrix_plot(frame, [*pair, "area"])
    heatmap, _points = fig.data
    # The categories are the real names, so the two rows stay apart even though they print alike.
    assert list(heatmap.y) == list(heatmap.x) == [*pair, "area"]
    # The printed names are aliases; "area" prints as it is.
    assert dict(fig.layout.yaxis.labelalias) == {c: format_feature_label(c) for c in pair}
    assert not fig.layout.annotations           # one matrix, no panel titles


def _wide_frame(count):
    rng = np.random.default_rng(6)
    return pd.DataFrame(rng.normal(size=(40, count)), columns=[f"f{i:03d}" for i in range(count)])


@pytest.mark.parametrize("count, size", [
    (6, 22),        # few features keep the requested size
    (30, 13),       # the names shrink so every column still has its own
    (40, 10),       # down to the smallest size
    (41, 10),       # past it the browser leaves names out
])
def test_names_shrink_to_fit_before_any_is_skipped(count, size):
    """Plotly names every category that has 1.2 font sizes of room, at the drawn size."""
    fig = correlation_matrix_plot(_wide_frame(count), [f"f{i:03d}" for i in range(count)], font_size=22)
    assert fig.layout.meta["label_size"] == size
    for axis in (fig.layout.xaxis, fig.layout.yaxis):
        assert axis.tickmode == "auto" and axis.tickfont.size == size
    # Every column has its room on a plot as narrow as the assumed one, down to the smallest size.
    assert count > 40 or correlation_matrix.PLOT_WIDTH_PX / count >= 1.2 * size
    # A row is as tall as its name, so every row is named up to 90 features.
    plot_px = fig.layout.height - fig.layout.margin.t - 40 - int(4 * size * 0.6)    # "f000"
    assert plot_px / count >= 1.2 * size
    # The page gives the chart this width and scrolls sideways when its panel is narrower,
    # so every column is named too, whatever the feature count.
    assert (fig.layout.meta["min_width_px"] - int(4 * size * 0.6) - 130) / count >= 1.2 * size


_GRID_FEATURES = ["tau", "intensity", "area"]


def _grid_frame():
    frame = _frame()
    frame["area"] += np.random.default_rng(4).normal(size=len(frame))
    return frame


def test_each_panel_correlates_only_its_own_rows():
    frame = _grid_frame()
    fig = correlation_matrix_plot(frame, _GRID_FEATURES, ["treatment"], "day")
    panels = [("Day 2", "DMSO"), ("Day 2", "Drug"), ("Day 5", "DMSO"), ("Day 5", "Drug")]
    heatmaps, points = fig.data[::2], fig.data[1::2]
    assert len(heatmaps) == len(panels)
    for trace, hidden, (day, treatment) in zip(heatmaps, points, panels):
        rows = frame[(frame["day"] == day) & (frame["treatment"] == treatment)]
        np.testing.assert_allclose(np.array(trace.z, dtype=float),
                                   rows[_GRID_FEATURES].corr().to_numpy(), atol=1e-12)
        assert f"{day} · {treatment}" in hidden.hovertemplate
        assert (hidden.xaxis, hidden.yaxis) == (trace.xaxis, trace.yaxis)
    # Separate-by levels run down the rows, Color-by groups across the columns.
    assert [(t.xaxis, t.yaxis) for t in heatmaps] == [("x", "y"), ("x2", "y2"), ("x3", "y3"), ("x4", "y4")]
    assert fig.layout.yaxis.domain[0] > fig.layout.yaxis3.domain[1]
    assert fig.layout.xaxis.domain[1] < fig.layout.xaxis2.domain[0]


def test_counts_join_the_panel_titles_on_request():
    frame = _grid_frame()
    plain = correlation_matrix_plot(frame, _GRID_FEATURES, ["treatment"], None)
    counted = correlation_matrix_plot(frame, _GRID_FEATURES, ["treatment"], None, show_counts=True)
    assert [a.text for a in plain.layout.annotations] == ["DMSO", "Drug"]
    assert [a.text for a in counted.layout.annotations] == ["DMSO (n=12)", "Drug (n=12)"]


def test_the_title_says_what_the_points_are():
    frame = _grid_frame()
    assert correlation_matrix_plot(frame, _GRID_FEATURES).layout.title.text == "Correlation matrix"
    fig = correlation_matrix_plot(frame, _GRID_FEATURES, collapse_by="dish", within=["treatment", None])
    assert fig.layout.title.text == "Correlation matrix of means per dish within treatment"
    fig = correlation_matrix_plot(frame, _GRID_FEATURES, collapse_by="<b>dish</b>")
    assert fig.layout.title.text == "Correlation matrix of means per &lt;b&gt;dish&lt;/b&gt;"


def test_file_values_in_titles_are_escaped():
    frame = _grid_frame()
    frame["treatment"] = frame["treatment"].replace({"Drug": "<b>x</b>"})
    fig = correlation_matrix_plot(frame, _GRID_FEATURES, ["treatment"], None)
    assert "&lt;b&gt;x&lt;/b&gt;" in [a.text for a in fig.layout.annotations]
    assert "<b>x</b>" not in fig.data[1].hovertemplate + fig.data[3].hovertemplate


def test_a_click_names_the_cell_under_it():
    """The hidden points lie in the heatmap's row order, so a point's index is its cell."""
    fig = correlation_matrix_plot(_grid_frame(), _GRID_FEATURES)
    heatmap, points = fig.data
    assert heatmap.hoverinfo == "skip" and points.marker.opacity == 0
    # The axes end at the cells' edges, so the nearest hidden point is the cell under the pointer.
    assert fig.layout.xaxis.range == (-0.5, 2.5) and fig.layout.yaxis.range == (2.5, -0.5)
    r = np.array(heatmap.z, dtype=float)
    for index in range(9):
        row, column = divmod(index, 3)
        assert (points.y[index], points.x[index]) == (heatmap.y[row], heatmap.x[column])
        assert points.customdata[index] == r[row, column]

    class Event:
        def __init__(self, index=None):
            # What Streamlit reports for a selected point: its own x and y.
            self.selection = {"points": [] if index is None else [
                {"curve_number": 1, "point_index": index, "x": points.x[index], "y": points.y[index]}]}

    assert clicked_pair(Event(5), _GRID_FEATURES) == ("area", "intensity")   # row 1, column 2
    assert clicked_pair(Event(4), _GRID_FEATURES) is None                    # the diagonal
    assert clicked_pair(Event(), _GRID_FEATURES) is None
    assert clicked_pair(None, _GRID_FEATURES) is None
    # A selection left from before a feature was removed never names another pair.
    assert clicked_pair(Event(8), ["tau", "intensity"]) is None              # area's diagonal
    assert clicked_pair(Event(5), ["tau", "intensity"]) is None
    assert clicked_pair(Event(3), ["intensity", "tau"]) == ("tau", "intensity")


def test_a_matrix_too_large_to_click_keeps_its_own_hover(monkeypatch):
    monkeypatch.setattr(correlation_matrix, "CLICKABLE_CELLS", 8)
    (heatmap,) = correlation_matrix_plot(_grid_frame(), _GRID_FEATURES).data
    assert "%{z:.3f}" in heatmap.hovertemplate


def test_select_feature_sets_one_group_and_clears_the_rest():
    groups = {"NADH": ["nadh_tau", "nadh_a1"], "FAD": ["fad_tau"], "Other": ["area"]}
    state = {"2d_x_menu_NADH": "tau", "2d_x_menu_Other": "area"}
    select_feature(groups, "2d_x", "fad_tau", state)
    assert state == {"2d_x_menu_NADH": "Select", "2d_x_menu_FAD": "fad_tau",
                     "2d_x_menu_Other": "Select"}
    select_feature(groups, "2d_x", "nadh_a1", state)
    # The picker's own label for the column, whatever shortening its group applies.
    (label,) = [label for label, column in feature_display_to_column(groups["NADH"], "NADH").items()
                if column == "nadh_a1"]
    assert state["2d_x_menu_NADH"] == label and state["2d_x_menu_FAD"] == "Select"


# --- The page -------------------------------------------------------------------------

_PICKS = "ms_Uncategorized Features"
_X_MENU = "2d_x_menu_Uncategorized Features"
_Y_MENU = "2d_y_menu_Uncategorized Features"
_COLOR = "vis_encoding_color_by"
_PICKER = "vis_encoding_picker_col"
_SEPARATE = FD_SEPARATE_BY_KEY
_COLLAPSE = COLLAPSE_BY_KEY
_ALL_PAIRS = "analysis_control_explore"
_EXPORT = "Export the entire analysis as a Python script"


class _Upload:
    def __init__(self, name):
        self.name = name


def _frame():
    rows = []
    for treatment in ("DMSO", "Drug"):
        for day in ("Day 2", "Day 5"):
            for cell in range(6):
                rows.append({"cell_id": f"{treatment}_{day}_{cell}", "treatment": treatment,
                             "day": day, "dish": f"D{cell % 2 + 1}",
                             "tau": 2.0 + 0.1 * cell + (treatment == "Drug"),
                             "intensity": 100.0 + 3 * cell, "area": 50.0 + (cell % 3)})
    return pd.DataFrame(rows)


@pytest.fixture
def page(monkeypatch, isolated_config_paths):
    """The real page on a table matching a saved profile, so analysis opens at once."""
    from src import export_script

    frame = _frame()
    features = ["tau", "intensity", "area"]
    isolated_config_paths[1].write_text(toml.dumps({"current_profile": "p", "profiles": {"p": {
        "unique_row_id_col": "cell_id", "categorical_cols": ["treatment", "day", "dish"],
        "all_numerical_features": features,
        "feature_groups": {"Uncategorized Features": features}}}}), encoding="utf-8")
    seen = []

    def uploader(*_args, **kwargs):
        if not seen:
            seen.append(True)
            kwargs["on_change"]()
        return _Upload("cells.csv")

    monkeypatch.setattr(st, "file_uploader", uploader)
    monkeypatch.setattr(dataset_io, "read_table", lambda _u: (frame.copy(), {}, ",", "", ""))
    monkeypatch.setattr(export_script, "generate_script", lambda state: "# analysis")


def _run(at):
    at.run(timeout=90)
    assert not at.exception, [e.value for e in at.exception]
    return at


def _open(group, method):
    from streamlit.testing.v1 import AppTest

    at = _run(AppTest.from_file(_PAGE))
    return _choose(at, group, method)


def _open_matrix():
    at = _open("**Bivariate**", "2D Feature Distribution")
    at.toggle(key=_ALL_PAIRS).set_value(True)
    return _run(at)


def _choose(at, group, method):
    at.radio[0].set_value(group)
    _run(at)
    at.radio[1].set_value(method)
    return _run(at)


def _heatmaps(at):
    (chart,) = at.get("plotly_chart")
    traces = json.loads(chart.proto.spec)["data"]
    assert {trace["type"] for trace in traces} == {"heatmap", "scatter"}
    return [trace for trace in traces if trace["type"] == "scatter"]


def _title(at):
    (chart,) = at.get("plotly_chart")
    return json.loads(chart.proto.spec)["layout"]["title"]["text"]


def _exports(at):
    return [b for b in at.get("download_button") if b.proto.label == _EXPORT]


def _shown(widget):
    """What the browser is told to show. A control that comes back keeps its value on the
    server either way; the browser draws it empty unless this run sends the value."""
    proto = widget.proto
    assert proto.set_value
    return list(proto.raw_values) if hasattr(proto, "raw_values") else proto.raw_value


def _keys(at, kind):
    return {w.key for w in getattr(at, kind)}


def test_the_matrix_correlates_only_the_picked_features(page):
    at = _open_matrix()
    # Uncategorized features start unpicked.
    assert not at.get("plotly_chart")
    assert any("at least two features" in str(m.value) for m in at.markdown)

    at.multiselect(key=_PICKS).set_value(["tau", "area"])
    _run(at)
    (points,) = _heatmaps(at)
    assert points["y"] == ["tau", "tau", "area", "area"]
    assert any("Pearson r" in str(c.value) for c in at.caption)
    assert not _exports(at)
    # No styling section and no script export: the matrix is a way into the 2D plot.
    assert not any(w.label == "Axis Label Font Size" for w in at.number_input)
    assert not any("Plot Styling" in str(h.value) for h in at.subheader)


def test_explore_mode_greys_out_the_2d_grouping_and_collapses_inside_it(page):
    at = _open("**Bivariate**", "2D Feature Distribution")
    at.selectbox(key=_SEPARATE).set_value("day")
    _run(at)
    at.toggle(key=_ALL_PAIRS).set_value(True)
    _run(at)
    at.multiselect(key=_PICKS).set_value(["tau", "intensity", "area"])
    _run(at)
    # Still on screen with their values, and off; Collapse by alone is live.
    assert at.multiselect(key=_COLOR).value == ["treatment"] and at.multiselect(key=_COLOR).disabled
    assert at.selectbox(key=_SEPARATE).value == "day" and at.selectbox(key=_SEPARATE).disabled
    assert at.selectbox(key=_PICKER).disabled
    assert not at.selectbox(key=_COLLAPSE).disabled
    (points,) = _heatmaps(at)                   # one matrix over all 24 cells
    assert "<b>n:</b> 24<br>" in points["hovertemplate"]
    assert _title(at) == "Correlation matrix"
    # As in the 2D plot, the grouping columns cannot also be the replicate.
    assert at.selectbox(key=_COLLAPSE).options == ["dish"]

    # Dish D1 exists under both treatments and both days. Its means are taken inside the
    # greyed-out treatment and day, as the opened plot takes them, and the title says so.
    at.selectbox(key=_COLLAPSE).set_value("dish")
    _run(at)
    (points,) = _heatmaps(at)
    assert "<b>n:</b> 8<br>" in points["hovertemplate"]
    assert _title(at) == "Correlation matrix of means per dish within treatment, day"

    # Switching off brings the 2D plot's own choices back, on screen too.
    at.toggle(key=_ALL_PAIRS).set_value(False)
    _run(at)
    assert at.multiselect(key=_COLOR).value == _shown(at.multiselect(key=_COLOR)) == ["treatment"]
    assert at.selectbox(key=_SEPARATE).value == _shown(at.selectbox(key=_SEPARATE)) == "day"
    assert at.selectbox(key=_COLLAPSE).value == _shown(at.selectbox(key=_COLLAPSE)) == "dish"
    assert not at.multiselect(key=_COLOR).disabled and not at.selectbox(key=_SEPARATE).disabled


def test_grouping_hidden_by_another_method_comes_back_on_screen(page):
    at = _open("**Univariate**", "Feature Comparison")
    at.multiselect(key=_COLOR).set_value(["day"])
    _run(at)
    at.selectbox(key=_COLLAPSE).set_value("dish")
    _run(at)
    _choose(at, "**Multivariate**", "Classification")
    assert not {_COLOR} & _keys(at, "multiselect")
    _choose(at, "**Univariate**", "Feature Comparison")
    assert _shown(at.multiselect(key=_COLOR)) == ["day"]
    assert _shown(at.selectbox(key=_COLLAPSE)) == "dish"


def test_the_switch_keeps_the_2d_settings_and_the_matrix_picks(page):
    at = _open("**Bivariate**", "2D Feature Distribution")
    at.selectbox(key=_X_MENU).set_value("tau")
    _run(at)
    at.selectbox(key=_Y_MENU).set_value("intensity")
    _run(at)
    at.multiselect(key=_COLOR).set_value(["day"])
    _run(at)
    at.selectbox(key=_PICKER).set_value("treatment")
    _run(at)

    at.toggle(key=_ALL_PAIRS).set_value(True)
    _run(at)
    assert _X_MENU not in _keys(at, "selectbox")
    at.multiselect(key=_PICKS).set_value(["tau", "area"])
    _run(at)
    at.toggle(key=_ALL_PAIRS).set_value(False)
    _run(at)
    assert at.selectbox(key=_X_MENU).value == "tau"
    assert at.selectbox(key=_Y_MENU).value == "intensity"
    assert at.multiselect(key=_COLOR).value == ["day"]
    assert at.selectbox(key=_PICKER).value == "treatment"
    assert len(_exports(at)) == 1

    at.toggle(key=_ALL_PAIRS).set_value(True)
    _run(at)
    assert at.multiselect(key=_PICKS).value == ["tau", "area"]

    # The picks reach the other methods that take many features, filled in there too.
    at.toggle(key=_ALL_PAIRS).set_value(False)
    _run(at)
    _choose(at, "**Multivariate**", "Dimension Reduction")
    assert _shown(at.multiselect(key=_PICKS)) == at.multiselect(key=_PICKS).value == ["tau", "area"]


def test_a_clicked_cell_opens_that_pairs_plot(page):
    at = _open_matrix()
    at.multiselect(key=_PICKS).set_value(["tau", "intensity", "area"])
    _run(at)
    # What the chart's click leaves for the next run: x is the column, y the row.
    at.session_state["_matrix_pair"] = ("area", "tau")
    _run(at)
    assert at.toggle(key=_ALL_PAIRS).value is False
    assert at.selectbox(key=_X_MENU).value == "area"
    assert at.selectbox(key=_Y_MENU).value == "tau"
    # The Color by the matrix hid is drawn filled in, as the plot is coloured.
    assert _shown(at.multiselect(key=_COLOR)) == at.multiselect(key=_COLOR).value == ["treatment"]
    (chart,) = at.get("plotly_chart")
    assert "heatmap" not in {trace["type"] for trace in json.loads(chart.proto.spec)["data"]}
    assert len(_exports(at)) == 1
    # Back to the matrix, with the same features picked.
    at.toggle(key=_ALL_PAIRS).set_value(True)
    _run(at)
    assert at.multiselect(key=_PICKS).value == ["tau", "intensity", "area"]
    assert len(_heatmaps(at)) == 1
