import html
import warnings

import numpy as np
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings(action='ignore', category=FutureWarning, module='sklearn.utils.deprecation')
# umap hides this (ParametricUMAP needs TensorFlow; plain UMAP does not) inside catch_warnings, which another
# visitor's thread can undo mid-import; a standing filter survives that.
warnings.filterwarnings(action='ignore', message='The umap.parametric_umap package requires', module='umap.parametric_umap')
import threading

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from .dimension_facets import (
    dimension_facet_groups,
    dimension_facet_layout,
    dimension_ranges,
    normalize_dimension_categories,
)
from .helpers import (
    add_interleaved_points_trace,
    get_point_visual_mappings,
    hover_field,
    point_trace_class,
)
from .plot_defaults import (
    PANEL_CONTEXT_ALPHA,
    PANEL_CONTEXT_COLOR,
    get_context_theme_color,
)


def reduce_dimensions(X, method="UMAP", hyperParam_dict=None, n_components=2, random_state=42):
    """Standardize and embed: named coordinates, and PCA's explained variance in percent.

    Pure, so exported scripts paste it; the app calls it through the cached,
    locked ``dimension_reduction`` wrapper below.
    """
    hyperParam_dict = hyperParam_dict or {}
    parallel = hyperParam_dict.get('parallel', False)
    exp_var = None
    # Standardize features before dimensionality reduction.
    X_std = StandardScaler().fit_transform(X)
    if method == "PCA":
        # Seeded like UMAP/t-SNE below: svd_solver="auto" can pick the randomized
        # solver on larger inputs, which varies between reruns unless seeded.
        pca = PCA(n_components=n_components, random_state=random_state)
        principal_components = pca.fit_transform(X_std)
        df = pd.DataFrame(principal_components, columns=["PC1", "PC2"])
        exp_var = pca.explained_variance_ratio_ * 100
    elif method == "UMAP":
        # Importing UMAP compiles numerical routines; defer it until needed.
        import numba
        import umap
        from joblib import cpu_count

        umap_neighbors = hyperParam_dict.get('n_neighbors', 15)
        umap_min_dist = hyperParam_dict.get('min_dist', 0.1)
        # umap-learn runs on one thread whenever it has a seed, so a parallel run
        # goes unseeded and its layout changes from one computation to the next.
        # joblib's count honours a container's CPU quota, which numba's default
        # (n_jobs=-1) ignores; numba rejects more threads than its pool holds.
        reducer = umap.UMAP(n_neighbors=umap_neighbors, min_dist=umap_min_dist,
                            metric='euclidean', n_components=n_components,
                            random_state=None if parallel else random_state,
                            n_jobs=min(cpu_count(), numba.config.NUMBA_NUM_THREADS)
                            if parallel else 1)
        df = pd.DataFrame(reducer.fit_transform(X_std), columns=["UMAP1", "UMAP2"])
    elif method == "t-SNE":
        perplexity = hyperParam_dict.get('perplexity', 15)
        early_exaggeration = hyperParam_dict.get('early_exaggeration', 12)
        tsne = TSNE(n_components=n_components, perplexity=perplexity,
                    early_exaggeration=early_exaggeration, random_state=random_state)
        df = pd.DataFrame(tsne.fit_transform(X_std), columns=["t-SNE1", "t-SNE2"])
    return df, exp_var


def dimension_axis_titles(coordinates, exp_var):
    """Axis titles: the embedding's column names, with PCA's explained variance appended."""
    titles = [str(column) for column in coordinates.columns[:2]]
    if exp_var is not None:
        titles = [f"{title}({variance:.2f}%)" for title, variance in zip(titles, exp_var)]
    return titles


# Process-wide, not per session: UMAP calls numba parallel functions, and numba's
# default workqueue threading layer aborts the whole process when two threads enter
# them at once, seeded or not, so two sessions running UMAP together would crash it.
_DR_LOCK = threading.Lock()


@st.cache_data(max_entries=8)
def dimension_reduction(X, n_components=2, method="UMAP", hyperParam_dict={}, random_state=42):
    with _DR_LOCK:
        return reduce_dimensions(X, method, hyperParam_dict, n_components, random_state)

def dimension_reduction_plot(df, unique_row_id_col, fov_name_col, selected_features, colored_by=None, opacity_by=None, shape_by=None, colormap="tab10", method="UMAP", hyperParam_dict=None, row_id_label="ID", separate_by=None):
    """Show one global embedding beside optional categorical highlight maps."""
    # Only measurements determine the cache key. Display controls and metadata do
    # not move coordinates, and category levels come from complete observations.
    df = df.dropna(subset=selected_features)
    if df.empty:
        raise ValueError("No complete observations remain for dimension reduction.")
    groups = dimension_facet_groups(df, separate_by)
    colored_by = [colored_by] if isinstance(colored_by, str) else list(colored_by or [])
    coordinates, exp_var = dimension_reduction(
        df[selected_features], n_components=2, method=method,
        hyperParam_dict=hyperParam_dict or {},
    )
    df_reduced = normalize_dimension_categories(
        df.reset_index(drop=True), [*colored_by, shape_by, opacity_by, *groups["separate_by"]],
    )
    # Internal axis columns must not overwrite an uploaded identifier or category.
    axis_columns = []
    for label in ("_dr_x", "_dr_y"):
        while label in df_reduced.columns:
            label += "_"
        axis_columns.append(label)
    df_reduced[axis_columns] = coordinates.iloc[:, :2].to_numpy()
    # Traces are built with row positions as their labels, so panels select points
    # by position: np.isin on string IDs compares element by element (minutes at
    # 600k cells). Every drawn trace gets the identifiers back for its hover.
    row_column = "_dr_row"
    while row_column in df_reduced.columns:
        row_column += "_"
    df_reduced[row_column] = np.arange(len(df_reduced))
    identifiers = df_reduced[unique_row_id_col].to_numpy()
    axis_titles = dimension_axis_titles(coordinates, exp_var)
    x_range, y_range = dimension_ranges(*coordinates.iloc[:, :2].to_numpy().T)
    composition = dimension_facet_layout(groups, x_range, y_range)

    group_column = "unique_color_group"
    while group_column in df_reduced.columns:
        group_column += "_"
    grouped, color_map, shape_map, opacity_map, _ = get_point_visual_mappings(
        df_reduced, color_by=colored_by, shape_by=shape_by, opacity_by=opacity_by,
        group_col_name=group_column, overlap_point=True, colormap=colormap,
    )
    show_counts = st.session_state.get("plot_show_group_counts", False)
    # Build the global interleave once, then subset its traces for every panel.
    # This retains per-point encodings and draw order, with one shared legend.
    overview = go.Figure()
    hover = hover_field(row_id_label, "%{text}")
    if fov_name_col is not None:
        hover += hover_field(fov_name_col, "%{customdata}")
    add_interleaved_points_trace(
        fig=overview, grouped=grouped, color_map=color_map, shape_map=shape_map,
        opacity_map=opacity_map, axis_labels=axis_columns, text_col=row_column,
        customdata_col=fov_name_col, hovertemplate=hover, show_counts=show_counts,
    )
    displayed_points = len(df) * (1 + len(groups["panels"]))
    scatter_cls = point_trace_class(displayed_points)
    fig = go.Figure()
    trace_rows = {}  # Overview trace index -> its points' row positions.
    for index, trace in enumerate(overview.data):
        if trace.text is None:  # Shape/opacity legend swatches contain no points.
            fig.add_trace(trace)
        else:
            rows = trace_rows[index] = np.asarray(trace.text, dtype=int)
            spec = trace.to_plotly_json()
            spec.pop("type")
            spec["text"] = identifiers[rows]
            # The slot a trace was built into is what a promotion trades on.
            spec["meta"] = dict(facet_role="points", facet_slot=0)
            fig.add_trace(scatter_cls(**spec, xaxis="x", yaxis="y"))

    theme_color = get_context_theme_color()
    for index, panel in enumerate([composition["overview"], *composition["panels"]], 1):
        suffix = "" if index == 1 else str(index)
        xaxis, yaxis = f"x{suffix}", f"y{suffix}"
        small = index > 1
        for dimension, bounds, domain, anchor, title in (
                ("x", x_range, panel["x_domain"], yaxis, axis_titles[0]),
                ("y", y_range, panel["y_domain"], xaxis, axis_titles[1])):
            fig.update_layout(**{f"{dimension}axis{suffix}": dict(
                domain=domain, anchor=anchor, range=bounds, matches=dimension if small else None,
                title=dict(text=None if small else title, font=dict(color=theme_color)),
                tickfont=dict(color=theme_color), showticklabels=not small,
                showgrid=False, zeroline=False,
                showline=True, linecolor="black", linewidth=1, mirror=False,
                ticks="" if small else None,
            )})
        if not small:
            continue
        slot = index - 1
        mask = panel["mask"]
        if (~mask).any():
            context = df_reduced.loc[~mask]
            fig.add_trace(scatter_cls(
                x=context[axis_columns[0]], y=context[axis_columns[1]],
                xaxis=xaxis, yaxis=yaxis, mode="markers", name="Other groups",
                marker=dict(color=PANEL_CONTEXT_COLOR, opacity=PANEL_CONTEXT_ALPHA),
                hoverinfo="skip", showlegend=False,
                meta=dict(facet_role="context", facet_slot=slot),
            ))
        mask = np.asarray(mask, dtype=bool)
        for trace_index, rows in trace_rows.items():
            keep = mask[rows]
            if not keep.any():
                continue
            trace = overview.data[trace_index]
            spec = trace.to_plotly_json()
            spec.pop("type")
            # Read original arrays: to_plotly_json may serialize numeric arrays.
            for field in ("x", "y", "customdata"):
                value = getattr(trace, field)
                if value is not None:
                    spec[field] = np.asarray(value)[keep]
            spec["text"] = identifiers[rows[keep]]
            for field in ("symbol", "opacity"):
                value = getattr(trace.marker, field)
                if np.ndim(value):  # A single style already covers the kept points.
                    spec["marker"][field] = np.asarray(value)[keep]
            spec.update(xaxis=xaxis, yaxis=yaxis, showlegend=False,
                        meta=dict(facet_role="points", facet_slot=slot))
            fig.add_trace(scatter_cls(**spec))

    if groups["panels"]:
        # A matrix cell is named by its row and column, so only a single-column
        # grid gives a panel a label of its own for a promotion to rewrite.
        slot_labels = [None] * len(composition["panels"])
        for slot, panel in enumerate(composition["panels"], 1):
            if len(groups["separate_by"]) == 2 and panel["row"] == 0:
                label = panel["values"][-1]
                fig.add_annotation(
                    x=sum(panel["x_domain"]) / 2, y=panel["y_domain"][1],
                    xref="paper", yref="paper", text=html.escape(str(label)),
                    showarrow=False, xanchor="center", yanchor="bottom", yshift=4,
                    font=dict(color=theme_color, size=14),
                )
            if panel["col"] == groups["ncols"] - 1:
                if len(groups["separate_by"]) == 1:
                    slot_labels[slot - 1] = len(fig.layout.annotations)
                fig.add_annotation(
                    x=panel["x_domain"][1], y=sum(panel["y_domain"]) / 2,
                    xref="paper", yref="paper", text=html.escape(str(panel["values"][0])),
                    showarrow=False, xanchor="left", yanchor="middle", xshift=6,
                    font=dict(color=theme_color, size=14),
                )
        # Promotion writes into this one; it is created empty so the annotation
        # count and indices stay frozen for the resize script.
        fig.add_annotation(
            x=.5, y=1., xref="paper", yref="paper", text="", showarrow=False,
            xanchor="center", yanchor="top", yshift=-4,
            font=dict(color=theme_color, size=14),
            bgcolor=("rgba(255,255,255,0.75)" if theme_color == "black"
                     else "rgba(30,30,30,0.75)"))
        fig.update_layout(height=round(1000 * composition["plot_height"] + 160),
                          margin=dict(l=80, r=140, t=70, b=90),
                          # Reserve the legend's measured height below the axis
                          # title, independent of the embedding/grid height.
                          legend=dict(orientation="h", yref="container", y=0,
                                      yanchor="bottom", xref="paper", x=0,
                                      groupclick="togglegroup"))
    else:
        fig.update_layout(legend=dict(groupclick="togglegroup"))
    # Streamlit's theme pads axes by 8 px. Touching facets need their lines on
    # the domain edges so neighboring points cannot paint over the boundaries.
    fig.update_layout(hovermode="closest", margin=dict(pad=0, autoexpand=True),
                      xaxis=dict(automargin="height"), yaxis=dict(automargin=False))
    # Canonical domains also let the native chart fit the whole composition in
    # fullscreen without changing the linked coordinate ranges.
    facet_focus = {} if not groups["panels"] else {"facet_focus": {
        "layout_key": "dimension_reduction_layout",
        "separate_by": groups["separate_by"],
        "keys": [tuple(panel["values"]) for panel in composition["panels"]],
        "labels": [html.escape(" · ".join(map(str, panel["values"])))
                   for panel in composition["panels"]],
        "axes": [["x", "y"], *([f"x{index + 2}", f"y{index + 2}"]
                               for index in range(len(composition["panels"])))],
        "slot_labels": slot_labels if groups["panels"] else [],
        # Dimension Reduction draws no title of its own for a promotion to augment.
        "title": fig.layout.title.text or "",
        "stamp_annotation": len(fig.layout.annotations) - 1,
        "applied": None,
    }}
    fig.update_layout(meta={**facet_focus, "dimension_reduction_layout": {
        "plot_height": composition["plot_height"],
        "axes": {name: list(fig.layout[name].domain) for name in fig.layout
                 if name.startswith(("xaxis", "yaxis"))},
        "annotations": [{"x": item.x, "y": item.y,
                         "xref": item.xref, "yref": item.yref}
                        for item in fig.layout.annotations],
    }})
    return fig
