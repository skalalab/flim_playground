"""The Hierarchical Clustering export draws the tree, heatmap and bars the app draws."""
import runpy

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from chart_theme_checks import assert_canvas_holds_everything

from src.collapse import collapse_rows
from src.export_script import generate_script
from src.export_script.mpl_helpers import create_color_map
from src.vis import hierarchical_clustering as hc

FEATURES = ["f1", "f2", "f3", "f4"]


def _frame():
    rng = np.random.default_rng(3)
    frame = pd.DataFrame(rng.normal(size=(14, 4)) * [1, 10, 100, 0.1], columns=FEATURES)
    frame.insert(0, "cell_id", [f"cell{i}" for i in range(14)])
    frame["treatment"] = ["ctrl", "drug", "drug10"] * 4 + ["ctrl", "drug"]
    frame["dish"] = ["d1", "d2"] * 7
    frame["keep"] = ["yes"] * 13 + ["no"]
    frame.loc[3, "f2"] = np.nan
    return frame


def _expected(frame):
    """The rows the app clusters: the filter, then the selected features' missing values."""
    return frame[frame["keep"] == "yes"].dropna(subset=FEATURES)


def _state(method="ward", distance="euclidean", color_by=("treatment",), collapse_by=None, counts=False):
    return {
        "method": "Hierarchical Clustering", "csv_filename": "data.csv", "unique_row_id_col": "cell_id",
        "categorical_cols": ["treatment", "dish", "keep"], "categorical_filters": {"keep": ["yes"]},
        "numerical_filters": [], "color_by": list(color_by), "shape_by": None, "opacity_by": None,
        "separate_by": None, "show_group_counts": counts, "point_size": 6,
        "axis_label_size": 12, "legend_size": 10, "colormap": "tab10",
        "method_params": {"selected_features": FEATURES, "linkage": method, "distance": distance,
                          "collapse_by": collapse_by},
    }


def _run(tmp_path, monkeypatch, state, frame=None):
    (_frame() if frame is None else frame).to_csv(tmp_path / "data.csv", index=False)
    path = tmp_path / "analysis.py"
    path.write_text(generate_script(state), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(plt, "show", lambda: None)
    try:
        return runpy.run_path(str(path))
    finally:
        plt.close("all")


@pytest.mark.parametrize("method, distance", [("ward", "euclidean"), ("average", "correlation"),
                                              ("complete", "euclidean")])
def test_the_script_draws_the_apps_tree_and_heatmap(tmp_path, monkeypatch, method, distance):
    ns = _run(tmp_path, monkeypatch, _state(method, distance))
    app = hc.cluster_matrix(_expected(_frame())[FEATURES].to_numpy(), method, distance)
    assert np.allclose(ns["result"]["row_linkage"], app["row_linkage"])
    assert np.allclose(ns["result"]["feature_linkage"], app["feature_linkage"])
    drawn = ns["heat_ax"].images[0]
    assert np.allclose(drawn.get_array(), app["z"][app["row_order"]][:, app["feature_order"]].T)
    limit = hc.color_limit(app["z"])
    assert drawn.get_clim() == pytest.approx((-limit, limit))
    assert_canvas_holds_everything(ns["fig"])


def test_collapse_by_clusters_the_apps_replicate_means_and_labels_them(tmp_path, monkeypatch):
    ns = _run(tmp_path, monkeypatch, _state(collapse_by="dish"))
    means, label_col, _ = collapse_rows(_expected(_frame()), "dish", ["treatment", None], "cell_id")
    assert len(ns["df"]) == len(means) == 6
    app = hc.cluster_matrix(means[FEATURES].to_numpy(), "ward")
    assert np.allclose(ns["result"]["row_linkage"], app["row_linkage"])
    # Six columns, so the cells are labelled under the lowest bar, in leaf order.
    labels = [t.get_text() for t in ns["bar_axes"][-1].get_xticklabels()]
    assert labels == list(means[label_col].astype(str).to_numpy()[app["row_order"]])


def test_bars_continue_the_palette_and_count_their_columns(tmp_path, monkeypatch):
    ns = _run(tmp_path, monkeypatch, _state(color_by=("treatment", "dish"), counts=True))
    palette = list(create_color_map(range(5), "tab10", alpha=1.0).values())
    swatches = [(text.get_text(), handle.get_facecolor()) for text, handle
                in zip(ns["legend"].get_texts(), ns["legend"].legend_handles) if handle.get_visible()]
    # The app's natural_key puts values holding a number first; the filter and a missing
    # value leave 7 and 5 cells in the dishes.
    assert [label for label, _ in swatches] == ["drug10\nn=4", "ctrl\nn=4", "drug\nn=4", "d1\nn=7", "d2\nn=5"]
    assert [tuple(color) for _, color in swatches] == pytest.approx([tuple(c) for c in palette])


def test_an_unclusterable_selection_stops_with_the_apps_reason(tmp_path, monkeypatch):
    frame = _frame().assign(f3=5.0)
    with pytest.raises(SystemExit, match="the same value in every row"):
        _run(tmp_path, monkeypatch, _state(), frame)


def test_the_colour_bar_heads_the_right_margin_with_the_legend_directly_under_it(tmp_path, monkeypatch):
    ns = _run(tmp_path, monkeypatch, _state(color_by=("treatment", "dish")))
    ns["fig"].canvas.draw()
    renderer = ns["fig"].canvas.get_renderer()
    bar, legend = ns["color_ax"].get_tightbbox(renderer), ns["legend"].get_window_extent()
    assert ns["color_ax"].get_title() == "Z score"
    # Right of the feature tree, top level with the cell tree's, and at the legend's text size.
    assert bar.x0 > ns["feature_ax"].get_window_extent().x1
    assert bar.y1 == pytest.approx(ns["tree_ax"].get_window_extent().y1, abs=1)
    labels = ns["color_bar"].ax.get_xticklabels()
    assert {label.get_fontsize() for label in labels} == {ns["LEGEND_SIZE"]}
    # The legend starts under the bar's numbers, at their left edge, and never touches them.
    assert 0 < bar.y0 - legend.y1 < 15
    assert legend.x0 == pytest.approx(bar.x0, abs=1)
