"""Background-correction calibration for QPI channels.

One settings row, then two rows: a per-FOV box plot of the background next to the cells
(``qpi.strip_check``) to pick a FOV from with that FOV's cell dry masses beside it, then that FOV as pictures (original, fitted
surface, corrected). Every number comes
from the two cached wrappers in ``src/fov_extraction.py``, so a settings change recomputes
once per FOV and re-picking costs nothing. The widget renders no button: the page's single
Confirm reads the returned settings.
"""
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from matplotlib import colormaps
from matplotlib.colors import Normalize

from src.fov_extraction import corrected_qpi_image, qpi_fov_diagnostics
from src.qpi import (
    BACKGROUND_DEGREES,
    DEFAULT_BACKGROUND,
    KEPT_FRACTION_WARNING,
    NEGATIVE_INTERIOR_WARNING_PCT,
    cell_dry_masses,
)
from src.vis.plot_defaults import get_context_theme_color

_METHOD_LABELS = {"none": "skip", "polynomial": "polynomial", "inpainting": "inpainting"}
# The app's primary red (.streamlit/config.toml): the picked FOV wears it in every chart, as the
# chosen radio and the slider do, so what the rows below show is marked where it was picked.
_ACCENT = "#FF4B4B"
_MEDIAN_TRACE = 2   # the box plot's click targets: after the all-FOV boxes and the picked one
# Streamlit always shows Plotly's toolbar across the figure's top-right; a title sitting
# on the plot area, with the top margin above it left free, never runs under it.
_TITLE_BELOW_TOOLBAR = dict(x=0, xref="paper", y=1, yref="paper", yanchor="bottom", pad=dict(b=8))


def _settings_controls(channel_name, defaults):
    """The recipe row; returns ``{"method", "degree", "expand_pct"}``.

    A horizontal container, not columns: the method radio takes its own width so its three
    options stay on one line, and a control that no longer fits moves down whole.
    """
    degree, expand_pct = None, 0.0
    with st.container(horizontal=True):
        method = st.radio(
            "Background", list(_METHOD_LABELS), index=list(_METHOD_LABELS).index(defaults["method"]),
            format_func=_METHOD_LABELS.get, horizontal=True, key=f"qpi_method_{channel_name}", width="content",
            help="Polynomial: a robust-clipped surface through the background pixels. Inpainting: fill the cell regions from the surrounding fringes, then smooth. Skip: subtract nothing, for images already corrected.",
        )
        if method == "polynomial":
            default_degree = defaults["degree"] if defaults["degree"] in BACKGROUND_DEGREES else DEFAULT_BACKGROUND["degree"]
            degree = st.selectbox("Degree", BACKGROUND_DEGREES, index=BACKGROUND_DEGREES.index(default_degree),
                                  key=f"qpi_degree_{channel_name}", width=110,
                                  help="Higher degrees follow curved illumination; cell-shaped bumps in the background surface picture mean it is bending into cells.")
        if method != "none":
            expand_pct = st.number_input("Grow mask by (% area)", min_value=0.0, max_value=100.0,
                                         value=float(defaults["expand_pct"]), step=5.0,
                                         key=f"qpi_expand_{channel_name}", width=200,
                                         help="Widen the foreground mask (or the cell mask, without one) by this share of its area, so cell edges and halos stay out of the background.")
    return {"method": method, "degree": degree, "expand_pct": float(expand_pct)}


def _theme_axes(fig, color):
    """Axis titles and ticks follow the theme, the way ``apply_plot_styling`` does elsewhere."""
    fig.update_xaxes(title_font_color=color, tickfont_color=color)
    fig.update_yaxes(title_font_color=color, tickfont_color=color)


def _titled(fig, title, subtitle, color):
    """Both charts' shared frame: a bold title with a quiet subtitle, theme-coloured text, no fill."""
    fig.update_layout(
        title=dict(text=f"<b>{title}</b>", font=dict(color=color, size=14), **{**_TITLE_BELOW_TOOLBAR, "pad": dict(b=38)},
                   subtitle=dict(text=subtitle, font=dict(color=color, size=12))),   # the pad leaves the subtitle room above the plot
        margin=dict(l=40, r=10, t=60, b=40), height=336, plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
    )
    _theme_axes(fig, color)
    return fig


def _fov_box_plot(fov_names, stats, color, picked):
    """Per-FOV box of the check pixels in nm from precomputed percentiles; the medians are the click targets."""
    x = list(range(1, len(fov_names) + 1))

    def boxes(indices, line_color):
        return go.Box(
            x=[x[i] for i in indices], lowerfence=[stats[i][0] for i in indices], q1=[stats[i][1] for i in indices],
            median=[stats[i][2] for i in indices], q3=[stats[i][3] for i in indices], upperfence=[stats[i][4] for i in indices],
            fillcolor="rgba(0,0,0,0)", line=dict(color=line_color, width=1.5), hoverinfo="skip", showlegend=False,
        )

    fig = go.Figure([boxes(range(len(x)), color), boxes([picked], _ACCENT)])   # the picked box drawn over its plain one
    fig.add_trace(go.Scatter(
        x=x, y=[s[2] for s in stats], mode="markers", showlegend=False, customdata=fov_names,
        marker=dict(size=[12 if i == picked else 9 for i in range(len(x))], color=[_ACCENT if i == picked else color for i in range(len(x))]),
        hovertemplate="%{customdata}<br>median %{y:.1f} nm<br>click to view<extra></extra>",
    ))
    fig.add_hline(y=0, line_dash="dot", line_color=color, line_width=1)
    fig.update_layout(
        xaxis=dict(title="FOV", tickmode="array", tickvals=x, ticktext=[f"<b>{i}</b>" if i == picked + 1 else str(i) for i in x]),
        yaxis=dict(title="OPD (nm)", zeroline=False),
    )
    return _titled(fig, "OPD of unseen background near cells after correction", "Click a dot to view that FOV", color)


def _cell_mass_histogram(masses_pg, fov_number, color):
    """The picked FOV's cell dry masses, with their mean marked and in the title."""
    mean = float(np.mean(masses_pg))
    fig = go.Figure(go.Histogram(x=masses_pg, marker_color=color, opacity=0.35, hovertemplate="%{x} pg: %{y} cells<extra></extra>"))
    fig.add_vline(x=mean, line_dash="dot", line_color=_ACCENT, line_width=2)
    fig.update_layout(xaxis=dict(title="Dry mass (pg)"), yaxis=dict(title="Cells"), bargap=0.08)
    return _titled(fig, f"Cell dry mass, <span style='color:{_ACCENT}'>FOV {fov_number}</span>",
                   f"Mean {mean:.1f} pg (dotted) · {len(masses_pg)} cells", color)


def _opd_picture(image_nm, norm):
    """One OPD image in nm as RGBA for ``st.image``: blue low, red high.

    A picture rather than a heatmap: three full-size arrays per rerun are megabytes of chart data.
    """
    return colormaps["RdBu_r"](norm(image_nm), bytes=True)


def _colour_bar(half, color, key):
    """The pictures' colour scale as a slim static strip, in plotly so its type matches the charts'."""
    stops = np.linspace(0, 1, 11)
    scale = [[float(t), "rgb({}, {}, {})".format(*colormaps["RdBu_r"](t, bytes=True)[:3])] for t in stops]   # the pictures' own map
    values = np.linspace(-half, half, 256)
    fig = go.Figure(go.Heatmap(z=[values], x=values, y=[0], colorscale=scale, zmin=-half, zmax=half, showscale=False, hoverinfo="skip"))
    fig.update_layout(height=58, margin=dict(l=12, r=12, t=6, b=30), plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                      xaxis=dict(ticks="outside", ticklen=4, tickcolor=color, ticksuffix=" nm", showgrid=False, zeroline=False),
                      yaxis=dict(visible=False))
    _theme_axes(fig, color)
    st.plotly_chart(fig, config={"staticPlot": True}, key=key)


def _image_row(raw_um, surface_um, corrected_um, exclusion, method, fov_title, key, color):
    """The picked FOV as pictures: what came in, what is subtracted, what is left.

    All three share one range balanced around zero (white), so a colour is the same OPD in
    each. It starts at the 99th percentile of the background pixels' distance from zero in the
    pictures, so the background's structure fills the colours and cells beyond it take the end
    colour. The automatic value is part of the slider's key: a new field or recipe starts again from it.
    """
    panels = [("Corrected", corrected_um)]
    if method != "none":  # nothing was subtracted: the original is the corrected image and the surface is blank
        panels = [("Original", raw_um), ("Background surface", surface_um)] + panels
    shown = np.abs(np.concatenate([image[np.isfinite(image)] for _, image in panels])) * 1e3
    if shown.size == 0:
        return
    background = np.abs(np.concatenate([image[~exclusion & np.isfinite(image)] for _, image in panels])) * 1e3
    bound = max(int(np.ceil(shown.max())), 1)
    auto = min(max(int(np.ceil(np.percentile(background if background.size else shown, 99))), 1), bound)
    st.markdown(f"**{fov_title}: OPD images**", text_alignment="center")
    with st.container(horizontal=True, vertical_alignment="bottom", gap="large"):
        half = st.slider("Colour range (± nm)", 1, bound, auto, key=f"{key}_{auto}", width=280,
                         help="One range for the three pictures, balanced around zero (white). It starts where 99 % of the background falls inside it; values beyond it, such as cell centres, take the end colours.")
        _colour_bar(half, color, f"{key}_bar")
    norm = Normalize(-half, half)
    for col, (name, image_um) in zip(st.columns(3), panels):
        col.image(_opd_picture(image_um * 1e3, norm), width="stretch", caption=name)


def choose_background_widget(metadata_df, metadata_dict, fov_name_col, channel_name):
    """Render the calibration block for one QPI channel; ``("", settings)`` or ``(error_msg, None)``."""
    constants = metadata_dict[channel_name]["qpi"]
    defaults = metadata_dict[channel_name].get("background_defaults", DEFAULT_BACKGROUND)
    settings = _settings_controls(channel_name, defaults)
    # Draft choices survive hidden widgets and recalibration without confirming
    # the recipe or changing the last saved metadata record.
    metadata_dict[channel_name]["background_defaults"] = dict(settings)
    column = f"{channel_name}_channel"  # the plane Step 1 picked for every FOV; absent for a 2D image
    plane = int(metadata_df[column].iloc[0]) if column in metadata_df else -1
    args = (constants["opd_unit"], settings["method"], settings["degree"], settings["expand_pct"], plane)
    fov_names = metadata_df[fov_name_col].astype(str).tolist()
    image_paths = metadata_df[f"{channel_name}_QPI (2D)"].tolist()
    mask_paths = metadata_df[f"{channel_name}_Mask"].tolist()
    foreground_column = f"{channel_name}_Foreground mask"   # optional: absent when no suffix was given for it
    if foreground_column in metadata_df:
        foreground_paths = metadata_df[foreground_column].tolist()
    else:
        foreground_paths = [None] * len(image_paths)
        st.caption("No foreground mask was given, so the background is taken from outside the cell mask. Cells the segmentation skipped then count as background.")
    stats, diags = [], []
    for image_path, mask_path, foreground_path in zip(image_paths, mask_paths, foreground_paths):
        error_msg, diag = qpi_fov_diagnostics(image_path, mask_path, *args, foreground_path)
        if error_msg:
            return error_msg, None
        stats.append(diag["strip_percentiles_nm"])
        diags.append(diag)
    unchecked = [name for name, s in zip(fov_names, stats) if np.isnan(s[2])]
    if unchecked:
        st.caption(f"No box for {', '.join(unchecked)}: too little background is left once the pixels next to the mask are set aside.")
    # Row 1: the per-FOV box plot with the picked FOV's cell masses beside it, so the pick and
    # what it reads sit together. Row 2: that FOV's original, surface and corrected images.
    # The pick is read from the chart's stored selection before the chart is drawn, so the
    # picked box can wear the accent. Clamp: the chart key does not include the CSV, so a pick
    # kept from a table with more FOVs would otherwise index past the end of this one.
    chart_key = f"qpi_fov_plot_{channel_name}"
    stored = st.session_state.get(chart_key)
    points = [p for p in (stored["selection"]["points"] if stored else []) if p.get("curve_number") == _MEDIAN_TRACE]
    picked = min(int(points[0]["point_index"]), len(diags) - 1) if points else 0
    color = get_context_theme_color()   # black in light mode, white in dark, as every chart in src/vis
    row = st.container(horizontal=True)
    plot_col, mass_col = row.container(), row.container()
    with plot_col:
        st.plotly_chart(_fov_box_plot(fov_names, stats, color, picked), on_select="rerun", selection_mode="points", key=chart_key)
    fov_title = f"FOV {picked + 1} ({fov_names[picked]})"
    error_msg, result = corrected_qpi_image(image_paths[picked], mask_paths[picked], *args, foreground_paths[picked])
    if error_msg:
        return error_msg, None
    corrected, surface, exclusion, mask, _ = result
    with mass_col:
        masses = cell_dry_masses(corrected, mask, constants["pixel_size_um"], constants["alpha_um3_per_pg"]) if constants.get("pixel_size_um") else np.array([])
        masses = masses[np.isfinite(masses)]
        if masses.size:
            st.plotly_chart(_cell_mass_histogram(masses, picked + 1, color), key=f"qpi_mass_hist_{channel_name}")
        else:
            st.caption(f"{fov_title} has no cell with a dry mass to show.")
    # Only the polynomial clips anything; the other methods report a kept fraction of 1.0.
    if diags[picked]["kept_fraction"] < KEPT_FRACTION_WARNING:
        st.warning(f"{fov_title}: the fit kept only {100 * diags[picked]['kept_fraction']:.0f} % of the background pixels, below {100 * KEPT_FRACTION_WARNING:.0f} %. The surface may sit too low, inflating masses; try a lower degree, or grow the mask more.")
    if diags[picked]["neg_interior_pct"] > NEGATIVE_INTERIOR_WARNING_PCT:
        st.warning(f"{fov_title}: {diags[picked]['neg_interior_pct']:.0f} % of the pixels inside the cells read below zero, above {NEGATIVE_INTERIOR_WARNING_PCT:.0f} %. The surface sits above the cells, lowering masses; check that the masks cover every cell, or try another method.")
    _image_row(corrected + surface, surface, corrected, exclusion, settings["method"], fov_title, f"qpi_range_{channel_name}_{picked}", color)
    return "", settings
