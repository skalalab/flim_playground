"""Hierarchical Clustering: z-scores, linkage, tree geometry and the clustered heatmap."""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest
from streamlit.testing.v1 import AppTest

from src.vis import hierarchical_clustering as hc
from src.widgets import visualization_widgets as vw

# The four cells of the 2026-12-15 lesson; its hand-worked heights anchor the docs chapter.
TOY = pd.DataFrame({
    "cell": ["1", "2", "3", "4"],
    "treatment": ["ctrl", "ctrl", "drug", "drug"],
    "mouse": ["m1", "m2", "m1", "m2"],
    "NADH tm": [850., 870., 1020., 990.],
    "FAD tm": [1900., 1850., 1500., 1550.],
    "redox": [0.62, 0.65, 0.48, 0.50],
    "area": [410., 395., 380., 420.],
})
FEATURES = ["NADH tm", "FAD tm", "redox", "area"]


def _merged_sets(Z, n):
    members = {i: {i} for i in range(n)}
    merged = []
    for i, (a, b, _, _) in enumerate(Z):
        members[n + i] = members[int(a)] | members[int(b)]
        merged.append(members[n + i])
    return merged


@pytest.mark.parametrize("method, heights", [
    ("ward", [0.99, 2.34, 4.19]),
    ("complete", [0.99, 2.34, 3.67]),
    ("average", [0.99, 2.34, 3.21]),
])
def test_lesson_table_gives_the_hand_worked_heights(method, heights):
    result = hc.cluster_matrix(TOY[FEATURES].to_numpy(), method)
    Z = result["row_linkage"]
    assert np.round(Z[:, 2], 2).tolist() == heights
    assert _merged_sets(Z, 4)[:2] == [{0, 1}, {2, 3}]


def test_z_scores_use_the_sample_sd():
    z = hc.cluster_matrix(TOY[FEATURES].to_numpy(), "ward")["z"]
    # Lesson Step 2: NAD(P)H tm has mean 932.5 and SD 85 (n - 1).
    assert np.round(z[:, 0], 2).tolist() == [-0.97, -0.74, 1.03, 0.68]


def test_features_are_clustered_too():
    result = hc.cluster_matrix(TOY[FEATURES].to_numpy(), "ward")
    # FAD tm and redox rise and fall together (r = 0.97); NADH tm is their mirror image.
    first = _merged_sets(result["feature_linkage"], 4)[0]
    assert first == {1, 2}
    assert sorted(result["feature_order"]) == [0, 1, 2, 3]


def plot(frame=TOY, features=FEATURES, color_by=("treatment",), method="ward", distance="euclidean"):
    return hc.hierarchical_clustering_plot(
        frame, list(features), list(color_by), method, distance=distance,
        row_id_col="cell", row_id_label="cell", colormap="tab10")


def heat_rows(fig):
    return [t for t in fig.data if t.type == "heatmap" and "feature" in (t.meta or {})]


def bars(fig):
    return {t.meta["bar"]: t for t in fig.data if t.type == "heatmap" and "bar" in (t.meta or {})}


def test_one_bar_per_color_by_column_lines_up_with_the_heatmap_columns():
    fig = plot(color_by=["treatment", "mouse"])
    rows = heat_rows(fig)
    order = list(rows[0].text[0])
    assert sorted(order) == ["1", "2", "3", "4"]
    assert all(list(row.x) == [0, 1, 2, 3] for row in rows)
    by_cell = TOY.set_index("cell")
    assert set(bars(fig)) == {"treatment", "mouse"}
    for column, bar in bars(fig).items():
        assert list(bar.x) == [0, 1, 2, 3]
        assert list(bar.text[0]) == [by_cell.loc[cell, column] for cell in order]


def test_color_by_columns_do_not_change_the_clustering():
    orders = [list(heat_rows(plot(color_by=columns))[0].text[0])
              for columns in ([], ["treatment"], ["mouse"], ["treatment", "mouse"])]
    assert all(order == orders[0] for order in orders)


def test_features_sharing_a_display_label_stay_separate_rows():
    frame = TOY.rename(columns={"NADH tm": "Lifetime_nadh: t1", "FAD tm": "SPCImage_nadh: t1"})
    fig = plot(frame, ["Lifetime_nadh: t1", "SPCImage_nadh: t1", "redox", "area"])
    assert sorted(row.meta["feature"] for row in heat_rows(fig)) == sorted(
        ["Lifetime_nadh: t1", "SPCImage_nadh: t1", "redox", "area"])
    assert len({row.y[0] for row in heat_rows(fig)}) == 4


def test_every_bar_value_keeps_its_legend_entry_after_styling():
    from src.vis.helpers import apply_plot_styling

    fig = apply_plot_styling(plot(color_by=["treatment", "mouse"]), 8, 14, 12)
    entries = [t for t in fig.data if t.showlegend]
    assert {(t.legendgroup, t.name) for t in entries} == {
        ("treatment", "ctrl"), ("treatment", "drug"), ("mouse", "m1"), ("mouse", "m2")}
    assert all(t.marker.size == 12 for t in entries)


def test_hover_shows_each_cell_id_with_its_raw_value():
    row = next(t for t in heat_rows(plot()) if t.meta["feature"] == "NADH tm")
    assert dict(zip(row.text[0], row.customdata[0])) == {
        "1": 850., "2": 870., "3": 1020., "4": 990.}
    assert "%{text}" in row.hovertemplate and "%{customdata" in row.hovertemplate


def _with(column, values):
    frame = TOY.copy()
    frame[column] = values
    return frame


@pytest.mark.parametrize("frame, features, named", [
    (_with("redox", [0.62, np.inf, 0.48, 0.50]), FEATURES, "redox"),
    (_with("area", [0.1] * 4), FEATURES, "area"),
    # Finite values whose z-score is not: the SD overflows to inf or NaN, or underflows to 0.
    (_with("NADH tm", [850., 870., 1020., 1e200]), FEATURES, "NADH tm"),
    (_with("NADH tm", [850., 870., 1.7e308, 1.7e308]), FEATURES, "NADH tm"),
    (_with("NADH tm", [1e-200, 2e-200, 3e-200, 4e-200]), FEATURES, "NADH tm"),
    (TOY, ["redox"], None),
    (TOY.iloc[:1], FEATURES, None),
])
def test_unclusterable_input_is_refused_with_a_reason(frame, features, named):
    message = hc.clustering_refusal(frame[features].to_numpy(dtype=float), features, budget=10**9)
    assert message
    if named:
        assert named in message


def test_a_table_within_budget_is_not_refused():
    values = TOY[FEATURES].to_numpy()
    assert hc.clustering_refusal(values, FEATURES, budget=hc.distance_bytes(4)) == ""
    assert hc.clustering_refusal(values, FEATURES, budget=hc.distance_bytes(4) - 1)


@pytest.mark.parametrize("method", ["average", "complete"])
def test_over_budget_refuses_before_any_distance_is_computed(monkeypatch, method):
    def no_linkage(*args, **kwargs):
        raise AssertionError("linkage ran past the budget")

    monkeypatch.setattr(hc, "memory_budget_bytes", lambda hosted: 100)
    monkeypatch.setattr(hc, "linkage", no_linkage)
    # Values no other test clusters, so nothing cached can answer.
    frame = _with("area", [412., 397., 382., 422.])
    assert plot(frame, method=method) is None
    # The refusal is not cached: with memory free again, the same rows cluster.
    monkeypatch.undo()
    assert plot(frame, method=method) is not None


def test_a_drawn_chart_survives_a_later_drop_in_free_memory(monkeypatch):
    # A styling change reruns the page; the cached tree must not be refused then.
    frame = _with("area", [411., 396., 381., 421.])
    assert plot(frame, method="average") is not None
    monkeypatch.setattr(hc, "memory_budget_bytes", lambda hosted: 100)
    assert plot(frame, method="average") is not None


def test_ward_needs_no_memory_budget(monkeypatch):
    # Ward works from the table itself, with no distances between rows: no row limit, online too.
    monkeypatch.setattr(hc, "memory_budget_bytes", lambda hosted: 100)
    assert plot(_with("area", [413., 398., 383., 423.]), method="ward") is not None


def test_tree_segments_draw_each_merge_between_its_children():
    # Leaves 0 and 1 merge at 1, then leaf 2 joins them at 2; drawn order is 2, 0, 1.
    Z = np.array([[0, 1, 1.0, 2], [2, 3, 2.0, 3]])
    x, y = hc.tree_segments(Z, [2, 0, 1])
    assert x == [1, 1, 2, 2, None, 0, 0, 1.5, 1.5, None]
    assert y == [0, 1, 1, 0, None, 0, 2, 2, 1, None]


PAGE = str(Path(__file__).resolve().parents[1] / "pages" / "data_analysis.py")


@pytest.fixture
def page(install_page_table):
    frame = pd.DataFrame({"cell_id": [f"c{i}" for i in range(8)],
                          "treatment": ["A", "B"] * 4,
                          "dish": ["d1", "d1", "d2", "d2"] * 2,
                          "feature_x": [1., 2., 4., 3., 5., 7., 6., 8.],
                          "feature_y": [8., 4., 5., 7., 2., 6., 1., 3.]})
    install_page_table(frame, {"Uncategorized Features": ["feature_x", "feature_y"]}, "cell_id", ",")


def _open_method(**state):
    at = AppTest.from_file(PAGE).run(timeout=90)
    at.radio[0].set_value("**Multivariate**").run(timeout=90)
    at.radio[1].set_value("Hierarchical Clustering")
    at.session_state["ms_Uncategorized Features"] = ["feature_x", "feature_y"]
    for key, value in state.items():
        at.session_state[key] = value
    at.run(timeout=90)
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_page_draws_the_heatmap_with_linkage_and_no_separate_by(page):
    at = _open_method()
    assert at.get("plotly_chart"), [e.value for e in at.error] + [i.value for i in at.info]
    # The page's own chart, after styling and the fragment's copy, still carries the legend's
    # pixel drop: without it the browser script that keeps the legend off the bar does nothing.
    assert '"legend_top_px"' in at.get("plotly_chart")[0].proto.spec
    assert "hierarchical_clustering_plot" in at.get("html")[-1].proto.body
    assert "Linkage" in [radio.label for radio in at.radio]
    labels = [w.label for w in (*at.multiselect, *at.selectbox)]
    assert "Separate by" not in labels and "Shape by" not in labels
    # Color by defaults to treatment, so its legend can carry group counts.
    assert "plot_show_group_counts" in [box.key for box in at.checkbox]


def test_collapse_by_clusters_replicate_means(page, monkeypatch):
    seen = {}

    def capture(frame, features, color_by, method, **kwargs):
        seen.update(frame=frame, method=method, label=kwargs["row_id_label"])
        return go.Figure()

    monkeypatch.setattr(hc, "hierarchical_clustering_plot", capture)
    _open_method(**{vw.COLOR_BY_KEY: ["treatment"], vw.COLLAPSE_BY_KEY: "dish",
                    "analysis_control_hc_linkage": "Average"})
    # 2 dishes x 2 treatments, each the mean of its two cells.
    assert len(seen["frame"]) == 4
    assert seen["label"] == "dish"
    assert seen["method"] == "average"


def test_heatmap_rows_and_columns_fill_their_panels_without_padding():
    # Autorange pads for the feature tree's lines, which left a blank band above and below the rows.
    fig = plot(color_by=["treatment"])
    heat = heat_rows(fig)[0]
    y_axis = fig.layout["yaxis" + heat.yaxis[1:]]
    x_axis = fig.layout["xaxis" + heat.xaxis[1:]]
    assert list(y_axis.range) == [3.5, -0.5]
    assert list(x_axis.range) == [-0.5, 3.5]


def test_the_heatmap_is_sent_as_compact_arrays():
    # Lists of Python floats cost about 70 bytes a cell (45 MB at 14k cells x 46 features)
    # and Plotly checks them one by one; binary arrays keep a redraw near 0.3 s.
    import plotly.io as pio

    # Many features, so the trees (one point per row) weigh little against the cells.
    rows, features = 1000, [f"f{i}" for i in range(40)]
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(rng.normal(size=(rows, len(features))), columns=features)
    frame["cell"] = [f"c{i}" for i in range(rows)]
    fig = hc.hierarchical_clustering_plot(frame, features, [], "ward",
                                          row_id_col="cell", row_id_label="cell")
    bytes_per_cell = len(pio.to_json(fig, validate=False)) / (rows * len(features))
    assert bytes_per_cell < 30, bytes_per_cell


# The second lesson's genes: B and D are A and C sequenced 8x deeper, +3 on every gene in log2.
GENES = np.array([[6, 5, 3, 2], [9, 8, 6, 5], [4, 3, 5, 4], [7, 6, 8, 7]], dtype=float)


def _first_two_merges(Z):
    return {frozenset(m) for m in _merged_sets(Z, 4)[:2]}


@pytest.mark.parametrize("method", ["ward", "average", "complete"])
def test_correlation_groups_cells_by_pattern_not_by_level(method):
    by_level = hc.cluster_matrix(GENES, method)["row_linkage"]
    by_pattern = hc.cluster_matrix(GENES, method, distance="correlation")["row_linkage"]
    assert _first_two_merges(by_level) == {frozenset({0, 2}), frozenset({1, 3})}
    assert _first_two_merges(by_pattern) == {frozenset({0, 1}), frozenset({2, 3})}
    assert np.allclose(by_pattern[:2, 2], 0, atol=1e-9)


def test_correlation_leaves_the_feature_tree_and_the_colours_alone():
    # Features are already compared by correlation; the heatmap keeps one z-score per feature.
    euclidean = hc.cluster_matrix(TOY[FEATURES], "ward")
    correlation = hc.cluster_matrix(TOY[FEATURES], "ward", distance="correlation")
    assert np.array_equal(euclidean["feature_linkage"], correlation["feature_linkage"])
    assert np.array_equal(euclidean["z"], correlation["z"])


def test_correlation_needs_three_features():
    values = TOY[FEATURES[:2]].to_numpy()
    assert "three features" in hc.clustering_refusal(values, FEATURES[:2], distance="correlation")
    assert hc.clustering_refusal(values, FEATURES[:2]) == ""
    assert plot(features=FEATURES[:2], distance="correlation") is None


_OTHERS = np.array([[0.1, 0.7, 1.3], [0.2, 0.4, 1.1], [0.3, 0.9, 1.6], [0.6, 0.2, 0.4]])


@pytest.mark.parametrize("values", [
    np.array([[0., 0, 0], [1, 2, 3], [-1, -2, -3], [2, 1, 0], [-2, -1, 0]]),
    # At the column means only to within rounding, so its z-scores are about 1e-16, not 0.
    np.vstack([_OTHERS.mean(axis=0), _OTHERS]),
])
def test_correlation_refuses_rows_flat_across_the_features(values):
    features = ["a", "b", "c"]
    message = hc.clustering_refusal(values, features, distance="correlation")
    assert "1 row" in message and "Euclidean" in message
    assert hc.clustering_refusal(values, features) == ""


def test_each_color_by_column_takes_the_next_colours_of_the_palette():
    fig = plot(color_by=["treatment", "mouse"])
    swatches = {(t.legendgroup, t.name): t.marker.color for t in fig.data
                if t.type == "scatter" and t.legendgroup}
    tab10 = list(hc.create_color_map(range(4), overlap_point=False, colormap="tab10").values())
    assert [swatches[k] for k in [("treatment", "ctrl"), ("treatment", "drug"),
                                  ("mouse", "m1"), ("mouse", "m2")]] == tab10
    for column, bar in bars(fig).items():
        assert [c for _, c in bar.colorscale[::2]] == [v for (g, _), v in swatches.items() if g == column]


def test_a_bar_colour_scale_ends_at_exactly_one_for_every_category_count():
    # plotly.js drops a scale whose last stop is not exactly 1; 49 * (1/49) is not.
    for n in range(1, 2001):
        scale = hc._stepped_colorscale(["#000"] * n)
        assert (scale[0][0], scale[-1][0]) == (0, 1), n


def test_page_offers_distance_above_linkage_with_a_bullet_per_option(page, monkeypatch):
    seen = {}

    def capture(frame, features, color_by, method, **kwargs):
        seen.update(distance=kwargs["distance"])
        return go.Figure()

    monkeypatch.setattr(hc, "hierarchical_clustering_plot", capture)
    at = _open_method(**{"analysis_control_hc_distance": "Correlation"})
    labels = [radio.label for radio in at.radio]
    assert labels.index("Distance") == labels.index("Linkage") - 1
    assert seen["distance"] == "correlation"
    # Explained in the "?" tooltip like the app's other controls, one bullet per option.
    for label, options in (("Distance", ["Euclidean", "Correlation"]), ("Linkage", ["Ward", "Average", "Complete"])):
        radio = at.radio[labels.index(label)]
        assert not radio.proto.captions
        assert [line.split("**")[1] for line in radio.help.splitlines()] == options
    # No caption under the chart (the user's call, 2026-12-15).
    assert not [c.value for c in at.caption if "features, z-scored" in c.value]


def test_cell_tree_sits_on_the_heatmap_with_the_bars_below():
    fig = plot(color_by=["treatment", "mouse"])

    def domain(trace):
        return fig.layout["yaxis" + trace.yaxis[1:]].domain

    tree, heat, bar = fig.data[0], heat_rows(fig)[0], bars(fig)
    assert domain(tree)[0] > domain(heat)[1]
    assert domain(bar["treatment"])[1] < domain(heat)[0]
    assert domain(bar["mouse"])[1] < domain(bar["treatment"])[0]


def test_cell_labels_go_under_the_lowest_bar():
    fig = plot(color_by=["treatment"])
    labelled = [axis for name, axis in fig.layout.to_plotly_json().items()
                if name.startswith("xaxis") and axis.get("showticklabels")]
    assert len(labelled) == 1 and labelled[0]["ticktext"] == ["1", "2", "3", "4"]
    lowest = min(fig.layout[name].domain[0] for name in fig.layout.to_plotly_json() if name.startswith("yaxis"))
    assert fig.layout["yaxis" + bars(fig)["treatment"].yaxis[1:]].domain[0] == lowest


def test_long_feature_and_color_by_names_widen_the_margin_instead_of_being_cut():
    fig = plot(color_by=["treatment"])
    for trace in (heat_rows(fig)[0], bars(fig)["treatment"]):
        assert fig.layout["yaxis" + trace.yaxis[1:]].automargin is True


def _many_rows(rows=60, wells=60):
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(rng.normal(size=(rows, 3)), columns=["a", "b", "c"])
    frame["cell"] = [f"c{i}" for i in range(rows)]
    frame["well"] = [f"well {i % wells}" for i in range(rows)]
    return hc.hierarchical_clustering_plot(frame, ["a", "b", "c"], ["well"], "ward", row_id_col="cell",
                                           row_id_label="cell")


@pytest.mark.parametrize("fig", [plot(color_by=[]), plot(color_by=["treatment", "mouse"]), _many_rows()],
                         ids=["no bars, cell labels", "two bars, cell labels", "60-value legend"])
def test_z_colour_bar_heads_the_right_margin_with_the_legend_directly_under_it(fig):
    # The bar hangs from the plot's top edge, the one position that does not move with the plot
    # height: placed from the plot's bottom, it was left on the heatmap in Chrome (2026-12-15).
    bar, legend = fig.layout.coloraxis.colorbar, fig.layout.legend
    assert bar.orientation == "h" and bar.lenmode == "pixels" and bar.tickangle == 0
    # Paper references: Chrome misplaced a container-referenced horizontal bar and its title.
    assert (bar.xref, bar.yref) == (None, None)
    assert (bar.x, bar.xanchor, bar.y, bar.yanchor) == (1.02, "left", 1, "top")
    # The legend starts under the bar's numbers (49 px at size 10, 70 at 18 in Chrome).
    plot_px = fig.layout.height - fig.layout.margin.t - fig.layout.margin.b
    drop_px = (1 - legend.y) * plot_px
    assert legend.yanchor == "top" and drop_px > bar.ypad + 2.63 * bar.tickfont.size + 23
    # That fraction is right at this height only. Expanded, Streamlit redraws at the window's
    # height, so the figure carries the drop in pixels for the browser to turn into a fraction.
    assert fig.layout.meta["legend_top_px"] == pytest.approx(drop_px)
    # Plotly caps the legend at the plot height, so it overhangs the plot by at most its drop.
    # A bottom margin that deep means it never pushes the margin, which is what unsettled the layout.
    assert fig.layout.margin.b >= drop_px


def test_the_chart_widget_keeps_the_legend_drop_when_the_height_changes():
    # In Chrome, 2026-12-16: expanding a figure taller than the window put the legend on the bar's
    # numbers (-24 px at legend size 18), and a shorter figure left a gap. With the script the gap
    # is the same normal, expanded and back, for 2 and 60 legend entries.
    import inspect

    from src.widgets import plot_layout
    source = inspect.getsource(plot_layout.hierarchical_clustering_chart)
    assert "meta?.legend_top_px" in source and "'legend.y'" in source and "_size.h" in source


def test_the_bottom_margin_holds_the_cell_labels():
    # Long enough to need more than the room the lowered legend already reserves.
    labelled = plot(TOY.assign(cell=[f"a much longer cell label {i}" for i in range(4)]), color_by=[])
    assert labelled.layout.margin.b > _many_rows().layout.margin.b + 20


def test_colour_limit_is_the_99th_percentile_of_the_absolute_z_scores():
    # The user's choice, 2026-12-15: a fixed +-4 left few-row tables (Collapse-by means) pale.
    fig = plot()
    z = hc.cluster_matrix(TOY[FEATURES], "ward")["z"]
    limit = np.percentile(np.abs(z), 99)
    assert fig.layout.coloraxis.cmax == pytest.approx(limit) and fig.layout.coloraxis.cmin == pytest.approx(-limit)
    assert list(fig.layout.coloraxis.colorbar.tickvals) == pytest.approx([-limit, 0, limit])


def test_one_extreme_cell_does_not_wash_out_the_colours():
    values = np.random.default_rng(0).normal(size=(300, 3))
    values[0] = 60.0
    z = hc.cluster_matrix(values, "ward")["z"]
    # The extreme row sits near z = 17; the limit follows the other 299 rows instead.
    assert hc.color_limit(z) == pytest.approx(np.percentile(np.abs(z[1:]), 99), rel=0.05)
    assert hc.color_limit(z) < np.abs(z).max() / 10


def test_group_counts_go_into_the_bar_legend_when_asked():
    frame = TOY.assign(treatment=["ctrl", "ctrl", "ctrl", "drug"])
    def names(show_counts):
        fig = hc.hierarchical_clustering_plot(frame, FEATURES, ["treatment"], "ward", row_id_col="cell",
                                              row_id_label="cell", show_counts=show_counts)
        return [t.name for t in fig.data if t.type == "scatter" and t.legendgroup == "treatment"]
    assert names(False) == ["ctrl", "drug"]
    assert [n.split("<br>")[0] for n in names(True)] == ["ctrl", "drug"]
    assert ["n=3" in names(True)[0], "n=1" in names(True)[1]] == [True, True]


def test_page_exports_its_clustering_settings(page, monkeypatch):
    from src import export_script

    seen = {}

    def capture_export(state):
        seen["state"] = state
        return "# captured analysis"

    monkeypatch.setattr(export_script, "generate_script", capture_export)
    # The fixture has two features, too few for correlation, so stand in for the chart.
    monkeypatch.setattr(hc, "hierarchical_clustering_plot", lambda *args, **kwargs: go.Figure())
    _open_method(**{vw.COLOR_BY_KEY: ["treatment"], vw.COLLAPSE_BY_KEY: "dish",
                    "analysis_control_hc_linkage": "Average", "analysis_control_hc_distance": "Correlation"})
    assert seen["state"]["method"] == "Hierarchical Clustering"
    assert seen["state"]["method_params"] == {"selected_features": ["feature_x", "feature_y"],
                                              "linkage": "average", "distance": "correlation",
                                              "collapse_by": "dish"}


def test_colour_bar_text_takes_the_legend_size_and_stays_inside_its_box():
    bar = hc.hierarchical_clustering_plot(TOY, FEATURES, [], "ward", row_id_col="cell", row_id_label="cell",
                                          font_size=22, legend_size=14).layout.coloraxis.colorbar
    assert (bar.tickfont.size, bar.title.font.size) == (14, 14)
    # The end numbers are centred on the bar's ends; the side pad keeps the figure's edge off them.
    assert bar.xpad >= 1.4 * 14 and bar.len - 2 * bar.xpad >= 110


def test_the_colour_scale_and_hover_name_it_z_score():
    fig = plot()
    assert fig.layout.coloraxis.colorbar.title.text == "Z score"
    assert "Z score" in heat_rows(fig)[0].hovertemplate
