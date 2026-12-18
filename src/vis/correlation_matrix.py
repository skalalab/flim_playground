"""Explore mode of 2D Feature Distribution: Pearson r of every picked feature pair.

`pairwise_pearson` is pure; `correlation_matrix_plot` draws it with one hidden point per
cell, and `clicked_pair` reads the pair a click on one selected. The view has no export.
"""
import html
import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

from src.column_roles import code_span
from src.feature_labels import format_feature_label
from src.natural_sort import natural_tuple_sort

from .dimension_facets import category_panel_rows
from .gmm_tables import gmm_group_title
from .helpers import hover_field
from .plot_defaults import WEBGL_POINT_THRESHOLD, get_context_theme_color


def replicate_codes(frame, collapse_by, slot_cols):
    """One code per row naming its Collapse by replicate, grouped as ``collapse_rows`` groups.

    The key is ``collapse_by`` plus the distinct ``slot_cols`` present, with missing values
    their own group, so equal labels in two Color by or Separate by groups stay apart.
    """
    keys = list(dict.fromkeys(column for column in [collapse_by, *slot_cols]
                              if column and column in frame.columns))
    return frame.groupby(keys, sort=False, observed=True, dropna=False).ngroup().to_numpy()


def pairwise_pearson(frame, features, rows=None, chunk_rows=None, counts=False, replicates=None):
    """Pearson r of every feature pair over the rows where both are finite.

    The pairs of ``DataFrame.corr()``, from masked matrix products summed over row
    chunks: pandas' per-pair loop took 170 s at 1M rows x 200 features, and one wide
    float copy costs gigabytes. ``rows`` (positions) limits it to one panel's rows.
    NaN where a pair shares fewer than two rows or either feature is constant on them.
    ``counts=True`` also returns each pair's number of shared rows, as a second frame.

    ``replicates`` (one code per frame row, from ``replicate_codes``) correlates replicate
    means instead, each pair's means taken over the rows holding both features, as the 2D
    plot takes them after dropping rows missing X or Y. Counts are then replicates.
    """
    # Float columns are read as views; only each chunk is copied.
    columns = [series.to_numpy() if series.dtype == np.float64
               else series.to_numpy(dtype=float, na_value=np.nan)
               for series in (frame[feature] for feature in features)]
    take = np.arange(len(frame)) if rows is None else np.asarray(rows)
    if replicates is not None:
        # Each replicate's rows together, so its means are complete before the next starts.
        codes = np.asarray(replicates)[take]
        order = np.argsort(codes, kind="stable")
        take, codes = take[order], codes[order]
    # About 80 MB per chunk array, however many features.
    chunk_rows = chunk_rows or max(1, 10_000_000 // max(len(features), 1))

    def chunks(positions):
        for start in range(0, len(positions), chunk_rows):
            part = positions[start:start + chunk_rows]
            values = np.column_stack([column[part] for column in columns])
            yield values, np.isfinite(values)    # pandas counts ±inf as missing too

    count = len(features)
    total, present = np.zeros(count), np.zeros(count)
    for values, valid in chunks(take):
        total += np.where(valid, values, 0.0).sum(axis=0)
        present += valid.sum(axis=0)
    # Centred first, so the sums below cannot cancel on a large value with a small spread.
    centre = np.divide(total, present, out=np.zeros(count), where=present > 0)
    shared, sums, squares, products = (np.zeros((count, count)) for _ in range(4))
    if replicates is None:
        for values, valid in chunks(take):
            mask = valid.astype(float)
            centred = np.where(valid, values - centre, 0.0)
            # The inputs are finite; macOS Accelerate raises stray FP flags on any matmul.
            with np.errstate(all="ignore"):
                shared += mask.T @ mask
                sums += centred.T @ mask              # [i, j]: x_i summed where i and j are finite
                squares += (centred ** 2).T @ mask
                products += centred.T @ centred
    else:
        # The same four sums, over replicate means instead of rows. Memory stays one pair matrix.
        # shortcut: one pass over the pairs per replicate (8 s at 10,000 replicates of 200
        # features, 17 s at 5,000 of 1,000, measured 2026-12-17); add up the replicates
        # without gaps in one matrix product if such tables come up.
        for replicate in np.split(take, np.flatnonzero(np.diff(codes)) + 1):
            held, summed = np.zeros((count, count)), np.zeros((count, count))
            for values, valid in chunks(replicate):
                mask = valid.astype(float)
                with np.errstate(all="ignore"):
                    held += mask.T @ mask                                  # rows holding both
                    summed += np.where(valid, values - centre, 0.0).T @ mask
            # [i, j]: the replicate's mean of x_i over rows holding x_j too, the 2D plot's
            # mean X for that pair; the transpose is its mean Y. No such row, no point.
            has = held > 0
            means = np.divide(summed, held, out=np.zeros((count, count)), where=has)
            shared += has
            sums += means
            squares += means ** 2
            products += means * means.T
    with np.errstate(divide="ignore", invalid="ignore"):
        spread = squares - sums ** 2 / shared   # [i, j]: x_i's spread on the pair's rows
        r = (products - sums * sums.T / shared) / np.sqrt(spread * spread.T)
    # Relative, not zero: a constant such as 0.1 centres to rounding noise.
    flat = spread <= 1e-10 * squares
    r[(shared < 2) | flat | flat.T] = np.nan
    r = pd.DataFrame(np.clip(r, -1, 1), index=list(features), columns=list(features))
    if counts:
        return r, pd.DataFrame(shared.round().astype(np.int64), index=r.index, columns=r.columns)
    return r


MAX_MATRIX_CELLS = 1_000_000    # one 1,000-feature matrix
# shortcut: past this the matrix draws without its click layer, which sends two names per
# cell; send cell positions instead if larger matrices need the click.
CLICKABLE_CELLS = 100_000
MIN_LABEL_PX = 10       # feature names shrink to this before any is skipped
# Below this many shared points the page notes how large r can be by chance: at 10,
# |r| must still pass 0.63 to reach p < 0.05.
FEW_POINTS = 10
# The server never learns the chart's width, so the name size is fitted to a narrow plot.
# The browser then decides which names fit the real one: a wider plot only gains room.
PLOT_WIDTH_PX = 480
NAME_PITCH = 1.2        # Plotly names a category when it has this many font sizes of room


def correlation_pages(frame, color_by=(), separate_by=None):
    """Row positions of each Separate-by level x Color-by group, as the 2D plot fits them.

    Built as `distribution_2d` builds its groups, so each page's r is the r the opened plot
    prints for that group: Color-by values joined by '::', missing ones 'N/A' under
    Separate by (else 'nan'), and a level for missing Separate-by values. Returns
    ``{label: positions}`` in plot order for the groups that have rows, labelled as the
    plot's statistics name them (a level alone without Color by, where the plot appends
    "× all_data"); ``{None: every row}`` without grouping.
    """
    color_by = list(color_by)
    levels = category_panel_rows(frame, separate_by, color_by)
    if not color_by:
        return dict(levels)
    columns = frame[color_by]
    if separate_by:
        columns = columns.astype(str).where(columns.notna(), "N/A")
    color = columns[color_by[0]].astype(str)
    for column in color_by[1:]:
        color = color + "::" + columns[column].astype(str)
    color = color.to_numpy()
    groups = natural_tuple_sort(pd.unique(color), delimiter="::")
    pages = {}
    for level, rows in levels:
        for group in groups:
            positions = rows[color[rows] == group]
            if len(positions):
                pages[gmm_group_title(level, group)] = positions
    return pages


def correlation_matrix_plot(frame, features, rows=None, *, page=None, font_size=12,
                            legend_size=18, collapse_by=None, replicates=None):
    """One heatmap of Pearson r over ``rows`` (positions; every row when None).

    ``page`` names those rows' group in the title. With ``replicates`` (see
    ``pairwise_pearson``) r runs over replicate means, which the title counts and calls
    ``collapse_by`` means. ``legend_size`` is the colour bar's text size, which sets the room
    above the cells. Returns None after a message when there is nothing to draw.
    """
    if len(features) < 2:
        st.write("Please select at least two features for the correlation matrix.")
        return None
    cells = len(features) ** 2
    if cells > MAX_MATRIX_CELLS:
        st.info(f"A matrix of {len(features):,} features would draw {cells:,} cells, over the "
                f"{MAX_MATRIX_CELLS:,} a chart can hold. Pick fewer features.")
        return None
    # Categories are the escaped column names, which hover shows: two columns can share a
    # display label (Lifetime_nadh: t1 and SPCImage_nadh: t1), and Plotly merges equal ones.
    names = [html.escape(str(feature)) for feature in features]
    labels = [format_feature_label(feature) for feature in features]
    # Fit before skipping: the names shrink until every column has room for its own, and
    # each row is as tall as its name. Only past MIN_LABEL_PX are names left out.
    label_size = max(MIN_LABEL_PX, min(font_size, int(PLOT_WIDTH_PX / len(features) / NAME_PITCH)))
    height = min(max(int(NAME_PITCH * label_size + 2) * len(features), 300), 1200)
    clickable = cells <= CLICKABLE_CELLS
    points = go.Scattergl if cells >= WEBGL_POINT_THRESHOLD else go.Scatter

    count_rows = len(frame) if rows is None else len(rows)
    if replicates is not None:
        count_rows = len(np.unique(np.asarray(replicates)[slice(None) if rows is None else rows]))
    r, n = pairwise_pearson(frame, features, rows=rows, counts=True, replicates=replicates)
    # Only pairs that have an r: blank ones say nothing to note.
    with_r = np.isfinite(r.to_numpy()) & ~np.eye(len(features), dtype=bool)
    fewest = int(n.to_numpy()[with_r].min()) if with_r.any() else None
    # The column first: a click opens it as X, and the row as Y.
    where = "X: %{x}<br>Y: %{y}<br>"
    fig = go.Figure()
    if clickable:
        fig.add_trace(go.Heatmap(z=r.to_numpy(), x=names, y=names, coloraxis="coloraxis",
                                 hoverongaps=False, hoverinfo="skip"))
        # Plotly cannot select a heatmap cell, so one hidden point per cell, in row
        # order, takes the hover and the click, and carries the cell's r and n.
        fig.add_trace(points(
            x=np.tile(names, len(names)), y=np.repeat(names, len(names)),
            customdata=np.column_stack([r.to_numpy().ravel(), n.to_numpy().ravel()]),
            mode="markers", marker_opacity=0, showlegend=False,
            hovertemplate=(where + hover_field("r", "%{customdata[0]:.2f}")
                           + hover_field("n", "%{customdata[1]:,}") + "<extra></extra>")))
    else:
        fig.add_trace(go.Heatmap(
            z=r.to_numpy(), x=names, y=names, coloraxis="coloraxis", hoverongaps=False,
            customdata=n.to_numpy(),
            hovertemplate=(where + hover_field("r", "%{z:.2f}")
                           + hover_field("n", "%{customdata:,}") + "<extra></extra>")))

    theme_color = get_context_theme_color()
    # Automatic ticks: the browser names as many features as the drawn size has room for,
    # and names the rest as a dragged zoom spreads them out. The names stay the categories
    # (two columns can share a display label); the alias only changes what is printed.
    axis = {"type": "category", "tickmode": "auto", "showgrid": False, "automargin": True,
            "tickfont": {"color": theme_color, "size": label_size},
            "labelalias": {name: label for name, label in zip(names, labels) if name != label}}
    # Fixed to the cells' edges, first row on top: the hidden points would pad an
    # automatic range, leaving a blank border where a click lands on the wrong cell.
    edges = [-0.5, len(features) - 0.5]
    # Square cells: equal units on both axes. The roomier axis gives up its far side (the
    # height is fitted to the rows, the width to the panel) instead of stretching its cells.
    fig.update_xaxes(**axis, tickangle=-90, range=edges, constrain="domain", constraintoward="left")
    fig.update_yaxes(**axis, range=edges[::-1], scaleanchor="x", scaleratio=1,
                     constrain="domain", constraintoward="top")
    # The rotated x labels sit under the matrix; reserve their length so they do not
    # squeeze the plot (labels hold markup such as <sub>, which takes no width).
    label_px = int(max(len(re.sub(r"<[^>]+>", "", label)) for label in labels) * label_size * 0.6)
    # The title says what r runs over; "up to" when some pair shares fewer rows than there
    # are. One line with the group (Plotly never wraps a title), the hint a second.
    count = ("up to " if fewest is not None and fewest < count_rows else "") + f"{count_rows:,}"
    heading = ("Correlation matrix across "
               + (f"{count} {html.escape(str(collapse_by))} means" if collapse_by else f"{count} rows")
               + (f" in {html.escape(str(page))}" if page is not None else ""))
    # Under the title, where it is read first: what a cell does.
    hint = ("Click a cell to open the 2D plot of its two features" if clickable
            else "Pick fewer features to make the cells clickable")
    title_px = 64
    # The colour bar lies flat between the title and the cells, from the plot's left edge,
    # so a matrix wider than its panel never scrolls its key out of view.
    bar_px = 14 + round(3 * legend_size) + 10      # the bar, its "r" above and numbers below
    fig.update_layout(
        title={"text": heading, "font": {"color": theme_color},
               "subtitle": {"text": hint, "font": {"color": theme_color, "size": 14}}},
        # The page's shared styling resets tick fonts; it reads the fitted size back from here.
        # ...and gives the chart the width at which every column has room for its name:
        # the columns at the rows' pitch, then the row names. No wider than the square cells
        # can use: their side stops at the capped height, and more width would be blank.
        meta={"label_size": label_size, "fewest_pairs": fewest, "clickable": clickable,
              "min_width_px": min(int(NAME_PITCH * label_size + 2) * len(features), height) + label_px},
        height=height + 40 + label_px + title_px + bar_px,
        margin={"t": 20 + title_px + bar_px},
        # No cutoff: the nearest hidden point is the cell under the pointer.
        hoverdistance=-1,
        coloraxis={"cmin": -1, "cmax": 1, "cmid": 0, "colorscale": "RdBu_r",
                   "colorbar": {"title": {"text": "r", "side": "top",
                                          "font": {"color": theme_color, "size": legend_size}},
                                "tickfont": {"color": theme_color, "size": legend_size}, "orientation": "h",
                                # Longer as its numbers grow, so they never turn on their side.
                                "lenmode": "pixels", "len": max(240, 12 * legend_size), "thickness": 14,
                                "x": 0, "xanchor": "left", "y": 1, "yanchor": "bottom", "ypad": 6}})
    return fig


def few_points_note(fewest):
    """A warning when some pair's r rests on fewer than FEW_POINTS points, else None.

    It names the range of r that two-sided Pearson tests leave at p >= 0.05 for that count.
    """
    if fewest is None or fewest >= FEW_POINTS:
        return None
    if fewest == 2:
        return "Some pairs share only 2 points, and any 2 points give r = ±1."
    t = stats.t.ppf(0.975, fewest - 2)
    limit = t / np.sqrt(fewest - 2 + t ** 2)
    # 3 points give 0.997, which two decimals would round to 1.
    shown = f"{limit:.2f}" if limit < 0.995 else f"{limit:.3f}"
    return (f"Some pairs share only {fewest} points. With {fewest} points, any r between "
            f"−{shown} and {shown} is not significant (two-sided p ≥ 0.05).")


def explore_r_note(r, n, collapse_by, page=None, logged=False):
    """For a 2D plot opened from a matrix cell: the cell's r, when the plot's differs.

    The cell's group, rows and means are the ones the plot uses, so the two differ only
    when the plot took a log, which the matrix never does (``logged``: a log actually
    applied). None otherwise, or when the cell had no r.
    """
    if r is None or not np.isfinite(r) or not logged:
        return None
    points = f"{int(n):,} {code_span(collapse_by)} means" if collapse_by else f"{int(n):,} rows"
    where = f" in {code_span(page)}" if page is not None else ""
    return f"In Explore mode this pair had r = {r:.2f} over {points}{where}, without Log X or Log Y."


def clicked_pair(event, features):
    """``(x, y, r, n)`` of the cell a chart click selected, or None.

    Only the hidden points can be selected, and each carries its cell's two names and its
    r and n. A selection can outlive a change of features (the diagonal opens nothing, so
    it stays selected), which is why the names are read and never the point's position.
    """
    selection = getattr(event, "selection", None) if event is not None else None
    points = (selection or {}).get("points") or []
    if not points:
        return None
    by_name = {html.escape(str(feature)): feature for feature in features}
    x, y = by_name.get(points[0].get("x")), by_name.get(points[0].get("y"))
    if x is None or y is None or x == y:
        return None
    data = points[0].get("customdata")
    # The browser reports a row of the packed array as a typed array, which reaches
    # Python as {"0": r, "1": n} rather than a list.
    if isinstance(data, dict):
        data = [data.get("0"), data.get("1")]
    r, n = data if data is not None and len(data) == 2 else (None, None)
    return x, y, r, n
