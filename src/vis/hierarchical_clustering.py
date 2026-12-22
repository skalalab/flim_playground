"""Hierarchical Clustering: a z-score heatmap ordered by trees over its rows and its features.

`cluster_matrix` and `tree_segments` are Streamlit-free, so a later export can paste them.
"""
import hashlib
import html
import threading

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from scipy.cluster.hierarchy import leaves_list, linkage

from src.column_roles import code_span
from src.feature_labels import format_feature_label
from src.natural_sort import natural_key
from src.navigation import data_extraction_available
from src.table_budget import format_bytes, memory_budget_bytes

from .helpers import create_color_map, format_group_label, hover_field
from .plot_defaults import get_context_theme_color


def cluster_matrix(values, method, distance="euclidean"):
    """Z-score each column (sample SD), then cluster the rows and the columns.

    ``method`` linkage ('ward', 'average' or 'complete') on Euclidean distance. With
    ``distance='correlation'`` each row is z-scored across the columns too before the rows
    are compared: Euclidean distance is then sqrt(2(p-1)(1-r)), so rows are ranked by their
    correlation and Ward still applies. Columns are compared by correlation either way.
    """
    values = np.asarray(values, dtype=float)
    z = (values - values.mean(axis=0)) / values.std(axis=0, ddof=1)
    rows = z
    if distance == "correlation":
        rows = (z - z.mean(axis=1, keepdims=True)) / z.std(axis=1, ddof=1, keepdims=True)
    if method == "ward":
        from src.ward_numba import ward_linkage   # numba compiles on the first Ward fit
        row_linkage = ward_linkage(rows)          # no table of distances between rows
    else:
        row_linkage = linkage(rows, method, metric="euclidean")
    feature_linkage = linkage(z.T, method, metric="euclidean")
    return {"z": z, "row_linkage": row_linkage, "feature_linkage": feature_linkage,
            "row_order": leaves_list(row_linkage), "feature_order": leaves_list(feature_linkage)}


def tree_segments(Z, order):
    """Line coordinates of a dendrogram whose leaves sit at 0..n-1 in ``order``.

    One bracket per merge, from each child's position and height up to the merge
    height, ``None`` between brackets. Built from Z's rows in turn, with no recursion.
    """
    n = len(Z) + 1
    position = {leaf: float(i) for i, leaf in enumerate(order)}
    height = dict.fromkeys(range(n), 0.0)
    x, y = [], []
    for i, (a, b, merge_height, _) in enumerate(Z):
        a, b = int(a), int(b)
        x += [position[a], position[a], position[b], position[b], None]
        y += [height[a], merge_height, merge_height, height[b], None]
        position[n + i] = (position[a] + position[b]) / 2
        height[n + i] = merge_height
    return x, y


def color_limit(z):
    """The colours span +- this: the 99th percentile of |z|, so 1% of values take the end colours.

    Fitted to the table, as a fixed +-4 left few-row tables pale (no z can pass (n-1)/sqrt(n))
    and one extreme row cannot stretch it (the user's choice, 2026-12-15).
    """
    return float(np.percentile(np.abs(z), Z_COLOR_PERCENTILE))


def distance_bytes(n):
    """Peak bytes of average or complete linkage on n rows: the distances, nn_chain's copy, a mask."""
    return int(8.5 * n * (n - 1))


def clustering_refusal(values, features, budget=None, distance="euclidean"):
    """Why these rows cannot be clustered within ``budget`` bytes, or "" when they can.

    ``budget=None`` skips the memory check.
    """
    if len(features) < 2:
        return "Select at least two features to cluster."
    if distance == "correlation" and len(features) < 3:
        return ("Correlation distance needs at least three features: with two, every pair of "
                "rows comes out either identical or opposite. Add a feature or use Euclidean distance.")
    if len(values) < 2:
        return "Clustering needs at least two rows. Widen the filters."
    non_finite = [f for f, ok in zip(features, np.isfinite(values).all(axis=0)) if not ok]
    if non_finite:
        return (f"Infinite or missing values in {', '.join(map(code_span, non_finite))}. "
                "Deselect the feature or filter those rows out.")
    # max == min, not a zero SD: a column of 0.1s has an SD of about 1e-17.
    flat = [f for f, low, high in zip(features, values.min(axis=0), values.max(axis=0)) if low == high]
    if flat:
        return (f"{', '.join(map(code_span, flat))}: the same value in every row, so no z-score. "
                "Deselect the feature.")
    # The SD squares each deviation: near 1e200 that overflows to inf, near 1e-200 it underflows to 0.
    with np.errstate(over="ignore", invalid="ignore"):
        sd = values.std(axis=0, ddof=1)
    extreme =[f for f, s in zip(features, sd) if not np.isfinite(s) or s == 0]
    if extreme:
        return (f"{', '.join(map(code_span, extreme))}: values too large or too small for a z-score. "
                "Deselect the feature or filter those rows out.")
    if distance == "correlation":
        z = (values - values.mean(axis=0)) / sd
        # A spread under 1e-9 SD is rounding, which the second z-score would blow up into a pattern.
        level = int((np.ptp(z, axis=1) <= 1e-9).sum())
        if level:
            return (f"{level:,} row{'s' if level > 1 else ''} with the same z-score on every feature, "
                    "so no correlation with any other row. Filter them out or use Euclidean distance.")
    return "" if budget is None else budget_refusal(len(values), budget)


def budget_refusal(n, budget):
    """Why n rows' distances do not fit in ``budget`` bytes, or "" when they do."""
    if distance_bytes(n) <= budget:
        return ""
    return (f"Clustering {n:,} rows needs about {format_bytes(distance_bytes(n))} "
            f"for the distances between them, more than the {format_bytes(budget)} it may use now. "
            "Average replicates with Collapse by, or filter to fewer rows.")


Z_COLOR_PERCENTILE = 99     # see color_limit; clustering uses the unclipped z
LABELLED_COLUMNS = 50       # shortcut: assumes an ~800 px wide plot; past this, IDs only in hover
_FIT_LOCK = threading.Lock()   # one budget check and fit at a time, so two visitors cannot both pass


class _OverBudget(Exception):
    pass


@st.cache_data(show_spinner="Clustering…", max_entries=8, ttl=600)
def _cluster_for(digest, shape, _values, method, distance):
    if method == "ward":
        # Memory grows with the table itself, so no budget and no row limit, online included
        # (the user's decision, 2026-12-15).
        return cluster_matrix(_values, method, distance)
    # Checked only on a miss, so a styling rerun never refuses a tree already drawn;
    # a raise is not cached, so the next try checks again.
    with _FIT_LOCK:
        refusal = budget_refusal(shape[0], memory_budget_bytes(hosted=not data_extraction_available()))
        if refusal:
            raise _OverBudget(refusal)
        return cluster_matrix(_values, method, distance)


def _cached_cluster(values, method, distance):
    """cluster_matrix, keyed on every value: Streamlit hashes only a sample past 500,000 elements."""
    values = np.ascontiguousarray(values, dtype=float)
    digest = hashlib.blake2b(values.tobytes(), digest_size=16).hexdigest()
    return _cluster_for(digest, values.shape, values, method, distance)


def _stepped_colorscale(colors):
    # Divide, never multiply by 1/n: 49 * (1/49) is 0.9999999999999999, and plotly.js
    # drops a scale that does not end at exactly 1.
    n = len(colors)
    return [pair for i, color in enumerate(colors) for pair in ((i / n, color), ((i + 1) / n, color))]


def hierarchical_clustering_plot(frame, features, color_by, method, *, distance="euclidean",
                                 row_id_col, row_id_label, colormap="tab10", font_size=12,
                                 legend_size=18, show_counts=False):
    """Clustered z-score heatmap: cell tree, heatmap with the feature tree beside it, one bar per Color-by column.

    Color-by columns only label the columns; they take no part in the clustering.
    Returns None after a message when the rows cannot be clustered.
    """
    values = frame[features].to_numpy(dtype=float, na_value=np.nan)
    problem = clustering_refusal(values, features, distance=distance)
    if not problem:
        try:
            result = _cached_cluster(values, method, distance)
        except _OverBudget as refusal:
            problem = str(refusal)
    if problem:
        st.info(problem)
        return None
    z, rows, columns = result["z"], result["row_order"], result["feature_order"]
    n, p = z.shape
    xs = np.arange(n)
    ids = np.array([html.escape(str(v)) for v in frame[row_id_col].to_numpy()[rows]], dtype=object)
    theme_color = get_context_theme_color()

    k = len(color_by)
    bar_px, row_px = max(14, font_size + 4), max(14, font_size + 6)
    # Cell tree, heatmap, then the Color-by bars: the tree's leaves land on the cells themselves.
    heat_row, last_row = 2, k + 2
    heights = [120, max(200, p * row_px)] + [bar_px] * k
    gap_px = 4
    plot_px = sum(heights) + gap_px * (k + 1)
    fig = make_subplots(rows=k + 2, cols=2, shared_xaxes=True, row_heights=heights,
                        column_widths=[0.88, 0.12], horizontal_spacing=0.005,
                        vertical_spacing=gap_px / plot_px,
                        specs=[[{}, None], [{}, {}]] + [[{}, None]] * k)
    line = dict(color=theme_color, width=1)

    tree_x, tree_y = tree_segments(result["row_linkage"], rows)
    fig.add_trace(go.Scatter(x=tree_x, y=tree_y, mode="lines", line=line, hoverinfo="skip",
                             showlegend=False), row=1, col=1)
    fig.update_yaxes(range=[0, result["row_linkage"][:, 2].max() * 1.03], title_text="height",
                     row=1, col=1)

    bar_labels = {column: frame[column].astype(object).where(frame[column].notna(), "N/A")
                          .astype(str).to_numpy() for column in color_by}
    bar_categories = {column: sorted(set(labels), key=natural_key) for column, labels in bar_labels.items()}
    # One palette run over every bar, so each column takes the colours after the previous one's.
    colors = create_color_map([(column, category) for column in color_by
                               for category in bar_categories[column]],
                              overlap_point=False, colormap=colormap)
    for i, column in enumerate(color_by):
        labels, categories = bar_labels[column], bar_categories[column]
        codes = pd.Categorical(labels, categories=categories).codes[rows]
        text = np.array([html.escape(v) for v in labels[rows]], dtype=object)
        fig.add_trace(go.Heatmap(
            z=codes[None, :], x=xs, y=[0], text=text[None, :], customdata=ids[None, :],
            colorscale=_stepped_colorscale([colors[column, c] for c in categories]),
            zmin=-0.5, zmax=len(categories) - 0.5, showscale=False, meta={"bar": column},
            hovertemplate=(hover_field(row_id_label, "%{customdata}")
                           + hover_field(column, "%{text}") + "<extra></extra>")),
            row=3 + i, col=1)
        fig.update_yaxes(tickvals=[0], ticktext=[html.escape(str(column))], row=3 + i, col=1)
        for category in categories:
            # The shape apply_plot_styling treats as a legend ghost, so it resizes and keeps each one.
            fig.add_trace(go.Scatter(
                x=[None], y=[None], mode="markers", showlegend=True,
                name=format_group_label(html.escape(category), int((labels == category).sum()), show_counts),
                legendgroup=column, legendgrouptitle_text=html.escape(str(column)),
                marker=dict(symbol="square", color=colors[column, category], size=12), hoverinfo="skip"),
                row=1, col=1)

    # 2D float32 arrays, never lists: Plotly then sends binary and skips checking each of
    # the n x p numbers (2.8 s and 45 MB a redraw at 14k cells x 46 features, as lists).
    # float32 keeps 7 significant digits; hover shows those, never as an exponent.
    z32, raw32 = z[rows].astype(np.float32), values[rows].astype(np.float32)
    for position, f in enumerate(columns):
        fig.add_trace(go.Heatmap(
            z=z32[None, :, f], x=xs, y=[position], text=ids[None, :], customdata=raw32[None, :, f],
            coloraxis="coloraxis", meta={"feature": features[f]},
            hovertemplate=(hover_field(row_id_label, "%{text}") + hover_field(features[f], "%{customdata:.7~r}")
                           + hover_field("Z score", "%{z:.2f}") + "<extra></extra>")),
            row=heat_row, col=1)
    labels = []
    for f in columns:
        label = format_feature_label(features[f])
        # Recognised labels carry intended markup (<sub>); a plain name from the file is escaped.
        labels.append(html.escape(label) if label == features[f] else label)
    # An explicit reversed range: autorange pads for the feature tree's lines.
    fig.update_yaxes(tickvals=list(range(p)), ticktext=labels, range=[p - 0.5, -0.5],
                     row=heat_row, col=1)

    feature_x, feature_y = tree_segments(result["feature_linkage"], columns)
    fig.add_trace(go.Scatter(x=feature_y, y=feature_x, mode="lines", line=line, hoverinfo="skip",
                             showlegend=False), row=heat_row, col=2)
    fig.update_xaxes(range=[0, result["feature_linkage"][:, 2].max() * 1.05], showticklabels=False,
                     row=heat_row, col=2)
    fig.update_yaxes(matches=f"y{heat_row}", showticklabels=False, row=heat_row, col=2)

    label_columns = n <= LABELLED_COLUMNS
    fig.update_xaxes(range=[-0.5, n - 0.5], showticklabels=False, row=None, col=1)
    if label_columns:
        fig.update_xaxes(showticklabels=True, tickvals=list(xs), ticktext=list(ids), tickangle=-90,
                         row=last_row, col=1)
    fig.update_xaxes(showgrid=False, zeroline=False, ticks="", tickfont_color=theme_color,
                     title_font_color=theme_color)
    fig.update_yaxes(showgrid=False, zeroline=False, ticks="", tickfont_color=theme_color,
                     title_font_color=theme_color)
    # Long feature and Color-by names widen the left margin instead of being cut at its 80 px.
    fig.update_yaxes(automargin=True, row=None, col=1)
    label_px = int(max(len(i) for i in ids) * font_size * 0.6) if label_columns else 0
    limit = color_limit(z)
    # The z colour bar heads the right margin and the Color-by legend follows directly under it, so
    # the bar's title and numbers take the legend size. The bar hangs from the plot's top edge
    # (y=1), the one position that does not move with the plot height.
    # Plotly draws the title above the bar's box, so the pad lowers a large one into the figure.
    pad_px = max(0, round(0.92 * legend_size - 17))
    # From the plot's top edge to under the numbers: 49 px at size 10 and 70 at 18 in Chrome.
    scale_px = pad_px + round(2.63 * legend_size) + 23
    side_px = round(1.5 * legend_size)
    # Plotly caps the legend at the plot height, so a legend lowered by legend_top_px runs at most
    # that far past the plot's bottom. With a bottom margin that deep it never pushes the margin.
    # Without it, a legend taller than the plot kept pushing: Plotly's passes never settled and
    # left the colour bar on the heatmap.
    legend_top_px = scale_px + 8
    bottom_px = max(label_px + 12, legend_top_px + 4)
    fig.update_layout(
        height=plot_px + 10 + bottom_px, margin=dict(t=10, b=bottom_px),
        # legend.y below is right at this height only: hierarchical_clustering_chart reads the
        # drop here and recomputes the fraction in the browser, where fullscreen changes the height.
        meta=dict(legend_top_px=legend_top_px),
        showlegend=bool(color_by),
        legend=dict(y=1 - legend_top_px / plot_px, yanchor="top",
                    font_color=theme_color, grouptitlefont_color=theme_color),
        coloraxis=dict(cmin=-limit, cmax=limit, colorscale="RdBu", reversescale=True,
                       colorbar=dict(title=dict(text="Z score", side="top",
                                                font=dict(color=theme_color, size=legend_size)),
                                     tickfont=dict(color=theme_color, size=legend_size), orientation="h",
                                     # The end numbers are centred on the bar's ends: the side pad
                                     # keeps them inside the bar's box, so the figure's edge cannot
                                     # cut the right one.
                                     lenmode="pixels", len=max(110, 6 * legend_size) + 2 * side_px,
                                     thickness=14, tickangle=0, xpad=side_px, ypad=pad_px,
                                     x=1.02, xanchor="left", y=1, yanchor="top",
                                     tickvals=[-limit, 0, limit],
                                     ticktext=[f"−{limit:.2f}", "0", f"{limit:.2f}"])))
    return fig
