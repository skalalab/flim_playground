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
from src.vis.correlation_matrix import (
    clicked_pair,
    correlation_matrix_plot,
    correlation_pages,
    explore_r_note,
    few_points_note,
    pairwise_pearson,
    replicate_codes,
)
from src.vis.gmm_tables import gmm_group_title
from src.widgets.selection_widgets import feature_display_to_column, select_feature
from src.widgets.visualization_widgets import (
    COLLAPSE_BY_KEY,
    FD_SEPARATE_BY_KEY,
    MATRIX_PAGE_KEY,
)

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


def test_counts_are_each_pairs_shared_finite_rows():
    frame = _edge_frame()
    r, n = pairwise_pearson(frame, _FEATURES, counts=True)
    pd.testing.assert_frame_equal(r, pairwise_pearson(frame, _FEATURES))
    finite = {f: np.isfinite(frame[f].to_numpy(dtype=float, na_value=np.nan)) for f in _FEATURES}
    for first in _FEATURES:
        for second in _FEATURES:
            assert n.loc[first, second] == (finite[first] & finite[second]).sum()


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
    # so every column is named too, while the square cells can still grow that wide.
    assert (fig.layout.meta["min_width_px"] - int(4 * size * 0.6)) / count >= 1.2 * size


def test_the_chart_is_no_wider_than_its_square_cells_can_use():
    """The cells are square and stop growing at 1,200 px, so more width would be blank."""
    fig = correlation_matrix_plot(_wide_frame(200), [f"f{i:03d}" for i in range(200)])
    assert fig.layout.meta["min_width_px"] == 1200 + int(4 * 10 * 0.6)      # the cells, then "f000"


_GRID_FEATURES = ["tau", "intensity", "area"]


def _grid_frame():
    frame = _frame()
    frame["area"] += np.random.default_rng(4).normal(size=len(frame))
    return frame


@pytest.mark.parametrize("collapse", [False, True])
@pytest.mark.parametrize("color_by, separate_by", [
    (["treatment"], "day"), (["treatment", "day"], None), ([], "day"), (["treatment"], None)])
def test_each_page_holds_the_r_values_the_2d_plot_shows(monkeypatch, color_by, separate_by, collapse):
    """The rule Explore mode keeps: a page's cell is the r the opened plot prints for that
    group, missing category values included, which the 2D plot groups as 'N/A' or 'nan'.
    Under Collapse by, each pair's means are taken over the rows holding both, as the page's
    2D path drops rows missing X or Y before averaging."""
    from src.collapse import collapse_rows
    from src.vis import distribution_2d
    frame = _grid_frame()
    frame["treatment"] = frame["treatment"].astype(object)
    frame.loc[[0, 1, 13], "treatment"] = np.nan
    frame.loc[[2, 3, 20], "day"] = np.nan
    # Gaps that differ between features, so a dish holds some features on rows lacking others.
    frame.loc[[4, 9], "area"] = np.nan
    frame.loc[[5, 16], "tau"] = np.nan
    frame.loc[[7], "intensity"] = np.nan
    codes = None
    if collapse:
        # Three dishes per group, so the means' r is not ±1 by construction.
        frame["dish"] = [f"D{i % 3}" for i in range(len(frame))]
        codes = replicate_codes(frame, "dish", [*color_by, separate_by])
    fits = []
    original = distribution_2d.distribution_fit_groups

    def spy(*args, **kwargs):
        result = original(*args, **kwargs)
        fits.extend(result[0])
        return result

    monkeypatch.setattr(distribution_2d, "distribution_fit_groups", spy)
    pages = correlation_pages(frame, color_by, separate_by)
    for x, y in [("tau", "area"), ("intensity", "area")]:
        fits.clear()
        shown, row_id = frame.dropna(subset=[x, y]), "cell_id"
        if collapse:
            shown, row_id, _varied = collapse_rows(shown, "dish", [*color_by, separate_by], "cell_id")
        distribution_2d.feature_2d_distribution_plot(
            shown, row_id, x, y, color_by=color_by, separate_by=separate_by, analysis_options={})
        names = [gmm_group_title(fit["category"], fit["color_group"]) if separate_by and color_by
                 else fit["category"] if separate_by else fit["color_group"] if color_by else None
                 for fit in fits]
        # Same groups in the same order; a group with no row holding both is no line of
        # the plot, and its page has no r for the pair.
        fitted = dict(zip(names, fits))
        assert names == [name for name in pages if name in fitted]
        assert {"N/A", "nan"} & {part for name in pages for part in str(name).replace("::", " × ").split(" × ")}
        for name, rows in pages.items():
            fig = correlation_matrix_plot(frame, _GRID_FEATURES, rows, replicates=codes)
            r = np.array(fig.data[0].z, dtype=float)[_GRID_FEATURES.index(y), _GRID_FEATURES.index(x)]
            fit = fitted.get(name)
            if fit and fit["pearson"]:
                assert r == pytest.approx(fit["pearson"][0], abs=1e-12)
            else:
                assert np.isnan(r)


def test_replicate_means_are_taken_per_pair_over_rows_holding_both():
    """Against pandas: for each pair, drop rows missing either, average per replicate, correlate."""
    rng = np.random.default_rng(7)
    rows = 400
    frame = pd.DataFrame(rng.normal(size=(rows, 4)), columns=list("abcd"))
    frame["dish"] = rng.integers(0, 12, rows).astype(str).astype(object)
    frame.loc[rng.random(rows) < 0.05, "dish"] = np.nan      # its own replicate, as in collapse_rows
    for column in "abcd":
        frame.loc[rng.random(rows) < 0.25, column] = np.nan
    # A dish holding a and b only on separate rows has no (a, b) mean at all.
    frame.loc[len(frame)] = {"a": 1.0, "dish": "lone"}
    frame.loc[len(frame)] = {"b": 2.0, "dish": "lone"}
    take = np.arange(0, len(frame), 2).tolist() + [len(frame) - 1]
    codes = replicate_codes(frame, "dish", [])
    r, n = pairwise_pearson(frame, list("abcd"), rows=take, chunk_rows=37, counts=True,
                            replicates=codes)
    page = frame.iloc[take]
    for x in "abcd":
        for y in "abcd":
            if x == y:
                continue
            means = page.dropna(subset=[x, y]).groupby("dish", dropna=False)[[x, y]].mean()
            assert n.at[x, y] == len(means), (x, y)
            assert r.at[x, y] == pytest.approx(means[x].corr(means[y]), abs=1e-12), (x, y)


def test_the_title_says_what_r_runs_over():
    frame = _grid_frame()
    title = correlation_matrix_plot(frame, _GRID_FEATURES).layout.title.text
    assert title == "Correlation matrix across 24 rows"
    pages = correlation_pages(frame, ["treatment"], "day")
    fig = correlation_matrix_plot(frame, _GRID_FEATURES, pages["Day 5 × Drug"], page="Day 5 × Drug")
    assert fig.layout.title.text == "Correlation matrix across 6 rows in Day 5 × Drug"
    frame["dish"] = [f"D{i % 3}" for i in range(len(frame))]
    codes = replicate_codes(frame, "dish", [])
    fig = correlation_matrix_plot(frame, _GRID_FEATURES, collapse_by="dish", replicates=codes)
    assert fig.layout.title.text == "Correlation matrix across 3 dish means"
    fig = correlation_matrix_plot(frame, _GRID_FEATURES, [0, 1, 2], page="<b>x</b>",
                                  collapse_by="<b>dish</b>", replicates=codes)
    assert fig.layout.title.text == ("Correlation matrix across 3 &lt;b&gt;dish&lt;/b&gt; means"
                                     " in &lt;b&gt;x&lt;/b&gt;")


def test_the_colour_bar_lies_above_the_cells_and_takes_no_width():
    fig = correlation_matrix_plot(_grid_frame(), _GRID_FEATURES, legend_size=30)
    bar = fig.layout.coloraxis.colorbar
    assert (bar.orientation, bar.x, bar.xanchor, bar.y, bar.yanchor) == ("h", 0, "left", 1, "bottom")
    # Its row grows with its numbers' size.
    small = correlation_matrix_plot(_grid_frame(), _GRID_FEATURES, legend_size=12)
    assert fig.layout.margin.t - small.layout.margin.t == (3 * 30) - (3 * 12)


def test_the_fewest_shared_points_lead_to_a_note():
    frame = _grid_frame()
    frame.loc[:20, "area"] = np.nan          # area shares 3 rows with the others
    frame.loc[0, "intensity"] = np.nan
    # A flat feature on 2 rows has no r, so its pairs are left out of the count.
    frame["flat"] = np.where(frame.index < 2, 1.0, np.nan)
    fig = correlation_matrix_plot(frame, [*_GRID_FEATURES, "flat"])
    assert fig.layout.meta["fewest_pairs"] == 3
    assert fig.layout.title.text == "Correlation matrix across up to 24 rows"
    assert few_points_note(None) is None and few_points_note(10) is None
    assert few_points_note(2) == "Some pairs share only 2 points, and any 2 points give r = ±1."
    assert few_points_note(4) == ("Some pairs share only 4 points. With 4 points, any r between "
                                  "−0.95 and 0.95 is not significant (two-sided p ≥ 0.05).")
    # The limit is where a two-sided Pearson test on that many points crosses p = 0.05.
    from scipy import stats
    for n in (3, 4, 9):
        limit = float(few_points_note(n).split(" and ")[1].split(" ")[0])
        t = limit * np.sqrt(n - 2) / np.sqrt(1 - limit ** 2)
        assert 2 * stats.t.sf(t, n - 2) == pytest.approx(0.05, abs=0.006)


@pytest.mark.parametrize("name", ["*note*", "a_b_c", "cell`id", "ctrl::mouse::d1"])
def test_the_explore_r_note_says_why_the_plots_r_differs(name):
    from src.column_roles import code_span
    assert explore_r_note(0.5, 4.0, name, name, logged=True) == (
        f"In Explore mode this pair had r = 0.50 over 4 {code_span(name)} means in {code_span(name)}, "
        "without Log X or Log Y.")
    assert explore_r_note(-0.2581, 14101, None, logged=True) == (
        "In Explore mode this pair had r = -0.26 over 14,101 rows, without Log X or Log Y.")
    # Nothing set them apart, or the cell had no r: the plot's own r says it all.
    assert explore_r_note(0.5, 4, None, "Day 2 × DMSO") is None
    assert explore_r_note(None, 4, None, logged=True) is None
    assert explore_r_note(float("nan"), 4, None, logged=True) is None


def test_a_click_names_the_cell_under_it():
    """The hidden points lie in the heatmap's row order, so a point's index is its cell."""
    fig = correlation_matrix_plot(_grid_frame(), _GRID_FEATURES)
    heatmap, points = fig.data
    assert heatmap.hoverinfo == "skip" and points.marker.opacity == 0
    # The axes end at the cells' edges, so the nearest hidden point is the cell under the pointer.
    assert fig.layout.xaxis.range == (-0.5, 2.5) and fig.layout.yaxis.range == (2.5, -0.5)
    # Square cells: equal units on both axes, the roomier one giving up its far side
    # instead of stretching its cells (ranges kept, so clicks still land on their cell).
    assert fig.layout.yaxis.scaleanchor == "x" and fig.layout.yaxis.scaleratio == 1
    assert fig.layout.xaxis.constrain == fig.layout.yaxis.constrain == "domain"
    assert (fig.layout.xaxis.constraintoward, fig.layout.yaxis.constraintoward) == ("left", "top")
    r = np.array(heatmap.z, dtype=float)
    for index in range(9):
        row, column = divmod(index, 3)
        assert (points.y[index], points.x[index]) == (heatmap.y[row], heatmap.x[column])
        assert list(points.customdata[index]) == [r[row, column], 24]
    # The hover names the column as X and the row as Y, as the click opens them.
    assert points.hovertemplate.startswith("X: %{x}<br>Y: %{y}<br>")

    class Event:
        def __init__(self, index=None):
            # What Streamlit reports for a selected point: its own x, y and customdata.
            self.selection = {"points": [] if index is None else [
                {"curve_number": 1, "point_index": index, "x": points.x[index], "y": points.y[index],
                 "customdata": list(points.customdata[index])}]}

    assert clicked_pair(Event(5), _GRID_FEATURES) == ("area", "intensity", r[1, 2], 24)
    # What the browser really sends: a typed-array row, which arrives as {"0": r, "1": n}.
    packed = Event(5)
    packed.selection["points"][0]["customdata"] = {"0": r[1, 2], "1": 24}
    assert clicked_pair(packed, _GRID_FEATURES) == ("area", "intensity", r[1, 2], 24)
    assert clicked_pair(Event(4), _GRID_FEATURES) is None                    # the diagonal
    assert clicked_pair(Event(), _GRID_FEATURES) is None
    assert clicked_pair(None, _GRID_FEATURES) is None
    # A selection left from before a feature was removed never names another pair.
    assert clicked_pair(Event(8), ["tau", "intensity"]) is None              # area's diagonal
    assert clicked_pair(Event(5), ["tau", "intensity"]) is None
    assert clicked_pair(Event(3), ["intensity", "tau"])[:2] == ("tau", "intensity")


def test_a_matrix_too_large_to_click_keeps_its_own_hover(monkeypatch):
    monkeypatch.setattr(correlation_matrix, "CLICKABLE_CELLS", 8)
    (heatmap,) = correlation_matrix_plot(_grid_frame(), _GRID_FEATURES).data
    assert "%{z:.2f}" in heatmap.hovertemplate and "%{customdata:,}" in heatmap.hovertemplate
    assert np.array(heatmap.customdata).tolist() == [[24] * 3] * 3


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


def _pair_counts(at):
    """Each cell's n, which the hidden points carry beside r (Plotly 6 packs the array)."""
    import base64
    (chart,) = at.get("plotly_chart")
    packed = json.loads(chart.proto.spec)["data"][1]["customdata"]
    rows, columns = (int(size) for size in packed["shape"].split(","))
    values = np.frombuffer(base64.b64decode(packed["bdata"]), dtype=packed["dtype"])
    return set(values.reshape(rows, columns)[:, 1].tolist())


def _title(at):
    (chart,) = at.get("plotly_chart")
    return json.loads(chart.proto.spec)["layout"]["title"]["text"]


def _subtitle(at):
    (chart,) = at.get("plotly_chart")
    return json.loads(chart.proto.spec)["layout"]["title"]["subtitle"]["text"]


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
    assert _subtitle(at) == "Click a cell to open the 2D plot of its two features"
    assert not _exports(at)
    # No styling section and no script export: the matrix is a way into the 2D plot.
    assert not any(w.label == "Axis Label Font Size" for w in at.number_input)
    assert not any("Plot Styling" in str(h.value) for h in at.subheader)


def test_explore_mode_draws_one_matrix_per_2d_group(page):
    at = _open("**Bivariate**", "2D Feature Distribution")
    at.selectbox(key=_SEPARATE).set_value("day")
    _run(at)
    at.toggle(key=_ALL_PAIRS).set_value(True)
    _run(at)
    at.multiselect(key=_PICKS).set_value(["tau", "intensity", "area"])
    _run(at)
    # The 2D plot's grouping stays live and picks the matrix; only the point controls are off.
    assert at.multiselect(key=_COLOR).value == ["treatment"] and not at.multiselect(key=_COLOR).disabled
    assert at.selectbox(key=_SEPARATE).value == "day" and not at.selectbox(key=_SEPARATE).disabled
    assert at.selectbox(key=_PICKER).disabled
    assert "One matrix per Separate by value" in at.multiselect(key=_COLOR).help
    assert "One matrix per Separate by value" in at.selectbox(key=_SEPARATE).help
    assert "group's matrix then correlates" in at.selectbox(key=_COLLAPSE).help
    pages = at.button_group(key=MATRIX_PAGE_KEY)
    assert pages.label == "day × treatment"
    assert pages.options == ["Day 2 × DMSO", "Day 2 × Drug", "Day 5 × DMSO", "Day 5 × Drug"]
    assert len(_heatmaps(at)) == 1 and _pair_counts(at) == {6}
    assert _title(at) == "Correlation matrix across 6 rows in Day 2 × DMSO"
    pages.set_value("Day 5 × Drug")
    _run(at)
    assert _title(at) == "Correlation matrix across 6 rows in Day 5 × Drug"
    # As in the 2D plot, the grouping columns cannot also be the replicate.
    assert at.selectbox(key=_COLLAPSE).options == ["dish"]

    # Dish D1 exists under both treatments and both days; its means are taken in each group.
    at.selectbox(key=_COLLAPSE).set_value("dish")
    _run(at)
    assert _pair_counts(at) == {2}
    assert _title(at) == "Correlation matrix across 2 dish means in Day 5 × Drug"
    # Two means are few enough for the page to say how large r can be by chance.
    assert any("Some pairs share only 2 points" in str(w.value) for w in at.warning)
    # What a cell does is said under the title, not in a caption.
    assert _subtitle(at) == "Click a cell to open the 2D plot of its two features"
    assert not any("Pearson r on" in str(c.value) for c in at.caption)

    # No grouping: one matrix over every row, and no picker.
    at.selectbox(key=_COLLAPSE).set_value(None)
    at.selectbox(key=_SEPARATE).set_value(None)
    at.multiselect(key=_COLOR).set_value([])
    _run(at)
    assert MATRIX_PAGE_KEY not in {w.key for w in at.button_group}
    assert _pair_counts(at) == {24}
    assert _title(at) == "Correlation matrix across 24 rows"

    # Switching off brings the 2D plot's own choices back.
    at.multiselect(key=_COLOR).set_value(["treatment"])
    _run(at)
    at.toggle(key=_ALL_PAIRS).set_value(False)
    _run(at)
    assert at.multiselect(key=_COLOR).value == _shown(at.multiselect(key=_COLOR)) == ["treatment"]
    assert not at.selectbox(key=_PICKER).disabled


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


def test_explore_mode_counts_as_2d_feature_distribution(page, monkeypatch):
    """The progress view counts modules by name, and the matrix is a view of the 2D plot."""
    from src import navigation, stats
    monkeypatch.setattr(navigation, "data_extraction_available", lambda: True)
    at = _open_matrix()
    at.multiselect(key=_PICKS).set_value(["tau", "intensity", "area"])
    _run(at)
    (day,) = stats.load().values()
    assert day["modules"] == {"2D Feature Distribution": 1}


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
    # A cell's r taken under other rows or grouping is dropped, never repeated.
    at.session_state["_matrix_origin"] = ("area", "tau", 0.5, 24, "DMSO", "another setup")
    _run(at)
    assert "_matrix_origin" not in at.session_state
    assert not any("In Explore mode" in str(c.value) for c in at.caption)
    # Back to the matrix, with the same features picked.
    at.toggle(key=_ALL_PAIRS).set_value(True)
    _run(at)
    assert at.multiselect(key=_PICKS).value == ["tau", "intensity", "area"]
    assert len(_heatmaps(at)) == 1


def test_the_opened_plot_repeats_the_cells_r_only_where_it_differs(page, monkeypatch):
    clicks = [("area", "tau", 0.5, 12)]      # one click, on the cell X = area, Y = tau
    monkeypatch.setattr(correlation_matrix, "clicked_pair", lambda _event, _features: clicks.pop() if clicks else None)
    at = _open_matrix()
    at.multiselect(key=_PICKS).set_value(["tau", "intensity", "area"])
    _run(at)
    assert at.selectbox(key=_X_MENU).value == "area" and at.selectbox(key=_Y_MENU).value == "tau"
    # The cell's group is one the plot fits on its own, whose line shows the same r.
    assert at.session_state["_matrix_origin"][4] == "DMSO"
    assert not any("In Explore mode" in str(c.value) for c in at.caption)
    # Logs set the plot's r apart, so the note says what the cell had.
    at.checkbox(key="log_x_2d_area_tau").check()
    _run(at)
    note = "In Explore mode this pair had r = 0.50 over 12 rows in `DMSO`, without Log X or Log Y."
    assert any(str(c.value) == note for c in at.caption)
    # Another grouping gives other groups: the note goes for good.
    at.multiselect(key=_COLOR).set_value(["day"])
    _run(at)
    assert not any("In Explore mode" in str(c.value) for c in at.caption)
    assert "_matrix_origin" not in at.session_state


def test_collapsed_pages_average_each_pair_over_rows_holding_both(page, monkeypatch):
    frame = _frame()
    drug_d1 = (frame["treatment"] == "Drug") & (frame["dish"] == "D1")
    # Drug's D1 holds tau only on its Day 5 rows and area only on its Day 2 rows.
    frame.loc[drug_d1 & (frame["day"] == "Day 5"), "area"] = np.nan
    frame.loc[drug_d1 & (frame["day"] == "Day 2"), "tau"] = np.nan
    monkeypatch.setattr(dataset_io, "read_table", lambda _u: (frame.copy(), {}, ",", "", ""))
    clicks = []
    monkeypatch.setattr(correlation_matrix, "clicked_pair", lambda _event, _features: clicks.pop() if clicks else None)
    at = _open_matrix()
    at.selectbox(key=_COLLAPSE).set_value("dish")
    at.multiselect(key=_PICKS).set_value(["tau", "intensity", "area"])
    _run(at)
    at.button_group(key=MATRIX_PAGE_KEY).set_value("Drug")
    _run(at)
    # As in the 2D plot, D1 gives tau and area no mean: that pair shares one dish, the rest two.
    assert _pair_counts(at) == {1, 2}
    assert _title(at) == "Correlation matrix across 2 dish means in Drug"
    # The cell and the plot average the same rows, so opening it adds no note.
    clicks.append(("area", "intensity", 0.5, 2))
    _run(at)
    assert at.session_state["_matrix_origin"][4] == "Drug"
    assert not any("In Explore mode" in str(c.value) for c in at.caption)


def test_a_log_the_plot_cannot_take_adds_no_note(page, monkeypatch):
    frame = _frame()
    frame["area"] = -frame["area"].abs()      # no positive value: Log X skips area, so the plot's r stays the cell's
    monkeypatch.setattr(dataset_io, "read_table", lambda _u: (frame.copy(), {}, ",", "", ""))
    clicks = [("area", "tau", 0.5, 12)]
    monkeypatch.setattr(correlation_matrix, "clicked_pair", lambda _event, _features: clicks.pop() if clicks else None)
    at = _open_matrix()
    at.multiselect(key=_PICKS).set_value(["tau", "intensity", "area"])
    _run(at)
    at.checkbox(key="log_x_2d_area_tau").check()
    _run(at)
    assert not any("In Explore mode" in str(c.value) for c in at.caption)
    at.checkbox(key="log_y_2d_area_tau").check()
    _run(at)
    assert any("In Explore mode" in str(c.value) for c in at.caption)


def test_the_2d_log_warning_sits_between_the_controls_and_the_plot(page, monkeypatch):
    frame = _frame()
    frame.loc[0, "area"] = 0.0
    monkeypatch.setattr(dataset_io, "read_table", lambda _u: (frame.copy(), {}, ",", "", ""))
    at = _open("**Bivariate**", "2D Feature Distribution")
    at.selectbox(key=_X_MENU).set_value("area")
    _run(at)
    at.selectbox(key=_Y_MENU).set_value("tau")
    _run(at)
    at.checkbox(key="log_x_2d_area_tau").check()
    _run(at)
    order = []
    for element in at.main:
        if getattr(element, "key", None) == "log_x_2d_area_tau":
            order.append("control")
        elif "leaves out 1 row(s)" in str(getattr(element, "value", "")):
            order.append("warning")
        elif getattr(element, "key", None) == "plot_point_size":
            order.append("styling")
    assert order == ["control", "warning", "styling"]


def test_a_clicked_cell_opens_its_separate_by_panel(page, monkeypatch):
    clicks = []
    monkeypatch.setattr(correlation_matrix, "clicked_pair", lambda _event, _features: clicks.pop() if clicks else None)
    at = _open("**Bivariate**", "2D Feature Distribution")
    at.selectbox(key=_SEPARATE).set_value("day")
    at.selectbox(key=_X_MENU).set_value("tau")
    _run(at)
    at.selectbox(key=_Y_MENU).set_value("intensity")
    _run(at)
    # The overview lists every group's statistics.
    assert _statistics_days(at) == {"Day 2", "Day 5"}
    at.toggle(key=_ALL_PAIRS).set_value(True)
    _run(at)
    at.multiselect(key=_PICKS).set_value(["tau", "intensity", "area"])
    _run(at)
    at.button_group(key=MATRIX_PAGE_KEY).set_value("Day 5 × Drug")
    _run(at)
    clicks.append(("area", "tau", 0.5, 6))
    _run(at)
    # The 2D plot promotes the clicked group's panel, not the overview of every day,
    # and lists only that panel's statistics.
    (chart,) = at.get("plotly_chart")
    assert json.loads(chart.proto.spec)["layout"]["meta"]["facet_focus"]["applied"] == "Day 5"
    assert _statistics_days(at) == {"Day 5"}


def _statistics_days(at):
    lines = [line for m in at.markdown for line in str(m.value).splitlines() if "Pearson r =" in line]
    assert lines
    return {day for line in lines for day in ("Day 2", "Day 5") if f"`{day}` ×" in line}
