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
from plotly.subplots import make_subplots

from src.feature_labels import format_feature_label
from src.natural_sort import natural_tuple_sort

from .helpers import hover_field
from .plot_defaults import WEBGL_POINT_THRESHOLD, get_context_theme_color


def pairwise_pearson(frame, features, rows=None, chunk_rows=None):
    """Pearson r of every feature pair over the rows where both are finite.

    The pairs of ``DataFrame.corr()``, from masked matrix products summed over row
    chunks: pandas' per-pair loop took 170 s at 1M rows x 200 features, and one wide
    float copy costs gigabytes. ``rows`` (positions) limits it to one panel's rows.
    NaN where a pair shares fewer than two rows or either feature is constant on them.
    """
    # Float columns are read as views; only each chunk is copied.
    columns = [series.to_numpy() if series.dtype == np.float64
               else series.to_numpy(dtype=float, na_value=np.nan)
               for series in (frame[feature] for feature in features)]
    take = np.arange(len(frame)) if rows is None else np.asarray(rows)
    # About 80 MB per chunk array, however many features.
    chunk_rows = chunk_rows or max(1, 10_000_000 // max(len(features), 1))

    def chunks():
        for start in range(0, len(take), chunk_rows):
            positions = take[start:start + chunk_rows]
            values = np.column_stack([column[positions] for column in columns])
            yield values, np.isfinite(values)    # pandas counts ±inf as missing too

    count = len(features)
    total, present = np.zeros(count), np.zeros(count)
    for values, valid in chunks():
        total += np.where(valid, values, 0.0).sum(axis=0)
        present += valid.sum(axis=0)
    # Centred first, so the sums below cannot cancel on a large value with a small spread.
    centre = np.divide(total, present, out=np.zeros(count), where=present > 0)
    shared, sums, squares, products = (np.zeros((count, count)) for _ in range(4))
    for values, valid in chunks():
        mask = valid.astype(float)
        centred = np.where(valid, values - centre, 0.0)
        # The inputs are finite; macOS Accelerate raises stray FP flags on any matmul.
        with np.errstate(all="ignore"):
            shared += mask.T @ mask
            sums += centred.T @ mask              # [i, j]: x_i summed where i and j are finite
            squares += (centred ** 2).T @ mask
            products += centred.T @ centred
    with np.errstate(divide="ignore", invalid="ignore"):
        spread = squares - sums ** 2 / shared   # [i, j]: x_i's spread on the pair's rows
        r = (products - sums * sums.T / shared) / np.sqrt(spread * spread.T)
    # Relative, not zero: a constant such as 0.1 centres to rounding noise.
    flat = spread <= 1e-10 * squares
    r[(shared < 2) | flat | flat.T] = np.nan
    return pd.DataFrame(np.clip(r, -1, 1), index=list(features), columns=list(features))


MAX_MATRIX_CELLS = 1_000_000    # one 1,000-feature matrix, or fewer features in more panels
# shortcut: past this the matrix draws without its click layer, which sends two names per
# cell; send cell positions instead if larger matrices need the click.
CLICKABLE_CELLS = 100_000
MIN_LABEL_PX = 10       # feature names shrink to this before any is skipped
# The server never learns the chart's width, so the name size is fitted to a narrow plot.
# The browser then decides which names fit the real one: a wider plot only gains room.
PLOT_WIDTH_PX = 480
NAME_PITCH = 1.2        # Plotly names a category when it has this many font sizes of room


def correlation_panels(frame, color_by=(), separate_by=None):
    """Row positions of each Separate-by level x Color-by group, in plot order.

    Labels follow the other plots: Color-by values as text joined by '::', missing
    ones included; Separate-by levels without missing values. Returns
    ``(sections, groups, panels)`` with ``panels[(section, group)]`` the positions of
    a combination that has rows; ``[None]`` stands for an absent channel.
    """
    color = None
    if color_by:
        color = frame[color_by[0]].astype(str)
        for column in color_by[1:]:
            color = color + "::" + frame[column].astype(str)
    sections = natural_tuple_sort(frame[separate_by].dropna().unique()) if separate_by else [None]
    groups = natural_tuple_sort(color.unique(), delimiter="::") if color_by else [None]
    panels = {}
    for section in sections:
        in_section = (np.ones(len(frame), dtype=bool) if section is None
                      else (frame[separate_by] == section).to_numpy())
        for group in groups:
            rows = in_section if group is None else in_section & (color == group).to_numpy()
            if rows.any():
                panels[(section, group)] = np.flatnonzero(rows)
    return sections, groups, panels


def correlation_matrix_plot(frame, features, color_by=(), separate_by=None, *,
                            show_counts=False, font_size=12, collapse_by=None, within=()):
    """One heatmap of Pearson r per Separate-by level (rows) x Color-by group (columns).

    ``collapse_by`` and ``within`` only word the title: ``frame`` already holds those means.
    Returns None after a message when there is nothing to draw.
    """
    if len(features) < 2:
        st.write("Please select at least two features for the correlation matrix.")
        return None
    sections, groups, panels = correlation_panels(frame, color_by, separate_by)
    if len(features) ** 2 * len(panels) > MAX_MATRIX_CELLS:
        st.info(f"{len(panels):,} matrices of {len(features):,} features would draw "
                f"{len(features) ** 2 * len(panels):,} cells, over the "
                f"{MAX_MATRIX_CELLS:,} a chart can hold. Pick fewer features or groups.")
        return None
    # Categories are the escaped column names, which hover shows: two columns can share a
    # display label (Lifetime_nadh: t1 and SPCImage_nadh: t1), and Plotly merges equal ones.
    names = [html.escape(str(feature)) for feature in features]
    labels = [format_feature_label(feature) for feature in features]
    n_rows, n_cols = len(sections), len(groups)
    panel_px = PLOT_WIDTH_PX // n_cols
    # Fit before skipping: the names shrink until every column has room for its own, and
    # each row is as tall as its name. Only past MIN_LABEL_PX are names left out.
    label_size = max(MIN_LABEL_PX, min(font_size, int(panel_px / len(features) / NAME_PITCH)))
    single_px = min(max(int(NAME_PITCH * label_size + 2) * len(features), 300), 1200)
    row_px = max(200, single_px // n_cols)
    split = bool(color_by or separate_by)
    cells = len(features) ** 2 * len(panels)
    clickable = cells <= CLICKABLE_CELLS
    points = go.Scattergl if cells >= WEBGL_POINT_THRESHOLD else go.Scatter

    def title(section, group):
        parts = [str(part) for part in (section, group) if part is not None]
        count = len(panels.get((section, group), ()))
        return html.escape(" · ".join(parts)) + (f" (n={count})" if show_counts else "")

    titles = [title(section, group) for section in sections for group in groups]
    gap_px = 3 * font_size + 10 if split else 0
    height = n_rows * row_px + (n_rows - 1) * gap_px
    fig = make_subplots(rows=n_rows, cols=n_cols, shared_xaxes=True, shared_yaxes=True,
                        subplot_titles=titles if split else None,
                        horizontal_spacing=0.02 if n_cols > 1 else 0,
                        vertical_spacing=gap_px / height if n_rows > 1 else 0)
    for i, section in enumerate(sections):
        for j, group in enumerate(groups):
            rows = panels.get((section, group))
            if rows is None:
                continue
            r = pairwise_pearson(frame, features, rows=rows)
            where = titles[i * n_cols + j] + "<br>" if split else ""
            def hover(value):
                return (where + "%{y}<br>%{x}<br>" + hover_field("r", "%{" + value + ":.3f}")
                        + hover_field("n", str(len(rows))) + "<extra></extra>")

            fig.add_trace(go.Heatmap(
                z=r.to_numpy(), x=names, y=names, coloraxis="coloraxis", hoverongaps=False,
                **(dict(hoverinfo="skip") if clickable else dict(hovertemplate=hover("z")))),
                row=i + 1, col=j + 1)
            if clickable:
                # Plotly cannot select a heatmap cell, so one hidden point per cell, in row
                # order, takes the hover and the click.
                fig.add_trace(points(
                    x=np.tile(names, len(names)), y=np.repeat(names, len(names)),
                    customdata=r.to_numpy().ravel(), mode="markers", marker_opacity=0,
                    showlegend=False, hovertemplate=hover("customdata")),
                    row=i + 1, col=j + 1)

    theme_color = get_context_theme_color()
    # Automatic ticks: the browser names as many features as the drawn size has room for,
    # and names the rest as a dragged zoom spreads them out. The names stay the categories
    # (two columns can share a display label); the alias only changes what is printed.
    axis = dict(type="category", tickmode="auto", showgrid=False, automargin=True,
                tickfont=dict(color=theme_color, size=label_size),
                labelalias={name: label for name, label in zip(names, labels) if name != label})
    # Fixed to the cells' edges, first row on top: the hidden points would pad an
    # automatic range, leaving a blank border where a click lands on the wrong cell.
    edges = [-0.5, len(features) - 0.5]
    fig.update_xaxes(**axis, tickangle=-90, range=edges)
    fig.update_yaxes(**axis, range=edges[::-1])
    fig.update_annotations(font_color=theme_color)
    # The rotated x labels sit under the matrices; reserve their length so they do not
    # squeeze the plot (labels hold markup such as <sub>, which takes no width).
    label_px = int(max(len(re.sub(r"<[^>]+>", "", label)) for label in labels) * label_size * 0.6)
    # The title says what the points are: the greyed-out grouping still shapes the means.
    grouping = ", ".join(html.escape(str(column)) for column in within if column)
    heading = "Correlation matrix" + (
        f" of means per {html.escape(str(collapse_by))}" + (f" within {grouping}" if grouping else "")
        if collapse_by else "")
    title_px = 40
    fig.update_layout(
        title={"text": heading, "font": {"color": theme_color}},
        # The page's shared styling resets tick fonts; it reads the fitted size back from here.
        # ...and gives the chart the width at which every column has room for its name:
        # the columns at the rows' pitch, the row names, the colour bar.
        meta=dict(label_size=label_size,
                  min_width_px=n_cols * int(NAME_PITCH * label_size + 2) * len(features) + label_px + 130),
        height=height + gap_px + 40 + label_px + title_px, margin=dict(t=gap_px + 20 + title_px),
        # No cutoff: the nearest hidden point is the cell under the pointer.
        hoverdistance=-1,
        coloraxis=dict(cmin=-1, cmax=1, cmid=0, colorscale="RdBu", reversescale=True,
                       colorbar=dict(title=dict(text="r", font=dict(color=theme_color)),
                                     tickfont=dict(color=theme_color))))
    return fig


def clicked_pair(event, features):
    """The (x, y) features of the cell a chart click selected, or None.

    Only the hidden points can be selected, and each carries its cell's two names. A
    selection can outlive a change of features (the diagonal opens nothing, so it stays
    selected), which is why the names are read and never the point's position.
    """
    selection = getattr(event, "selection", None) if event is not None else None
    points = (selection or {}).get("points") or []
    if not points:
        return None
    by_name = {html.escape(str(feature)): feature for feature in features}
    x, y = by_name.get(points[0].get("x")), by_name.get(points[0].get("y"))
    return None if x is None or y is None or x == y else (x, y)
