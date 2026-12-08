"""Background-correction calibration for QPI channels.

One settings row, then two rows: a per-FOV box plot of the corrected background to pick a
FOV from with that FOV's readouts beside it, then that FOV as pictures (original, fitted
surface, corrected). Every number comes
from the two cached wrappers in ``src/fov_extraction.py``, so a settings change recomputes
once per FOV and re-picking costs nothing. The widget renders no button: the page's single
Confirm reads the returned settings.
"""
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from matplotlib import colormaps
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.figure import Figure

from src.fov_extraction import corrected_qpi_image, qpi_fov_diagnostics
from src.qpi import BACKGROUND_DEGREES, DEFAULT_BACKGROUND, KEPT_FRACTION_WARNING
from src.vis.plot_defaults import get_context_theme_color

_METHOD_LABELS = {"none": "already corrected", "polynomial": "polynomial surface", "inpainting": "inpainting"}
# Streamlit always shows Plotly's toolbar across the figure's top-right; a title sitting
# on the plot area, with the top margin above it left free, never runs under it.
_TITLE_BELOW_TOOLBAR = dict(x=0, xref="paper", y=1, yref="paper", yanchor="bottom", pad=dict(b=8))


def _settings_controls(channel_name, defaults):
    """The recipe row; returns ``{"method", "degree", "expand_pct"}``."""
    cols = st.columns([1.6, 1, 1])
    with cols[0]:
        method = st.radio(
            "Background", list(_METHOD_LABELS), index=list(_METHOD_LABELS).index(defaults["method"]),
            format_func=_METHOD_LABELS.get, horizontal=True, key=f"qpi_method_{channel_name}",
            help="Polynomial: a robust-clipped surface through the background pixels. Inpainting: fill the cell regions from the surrounding fringes, then smooth. Already corrected: subtract nothing.",
        )
    degree = None
    with cols[1]:
        if method == "polynomial":
            default_degree = defaults["degree"] if defaults["degree"] in BACKGROUND_DEGREES else DEFAULT_BACKGROUND["degree"]
            degree = st.selectbox("Degree", BACKGROUND_DEGREES, index=BACKGROUND_DEGREES.index(default_degree),
                                  key=f"qpi_degree_{channel_name}",
                                  help="Higher degrees follow curved illumination; cell-shaped bumps in the background surface picture mean it is bending into cells.")
    with cols[2]:
        expand_pct = 0.0
        if method != "none":
            expand_pct = st.number_input("Grow mask by (% area)", min_value=0.0, max_value=100.0,
                                         value=float(defaults["expand_pct"]), step=5.0,
                                         key=f"qpi_expand_{channel_name}",
                                         help="Widen the foreground mask (or the cell mask, without one) by this share of its area, so cell edges and halos stay out of the background.")
    return {"method": method, "degree": degree, "expand_pct": float(expand_pct)}


def _theme_axes(fig, color):
    """Axis titles and ticks follow the theme, the way ``apply_plot_styling`` does elsewhere."""
    fig.update_xaxes(title_font_color=color, tickfont_color=color)
    fig.update_yaxes(title_font_color=color, tickfont_color=color)


def _fov_box_plot(fov_names, stats, color):
    """Per-FOV box of the corrected background in nm from precomputed percentiles; medians are clickable."""
    fig = go.Figure()
    x = list(range(1, len(fov_names) + 1))
    fig.add_trace(go.Box(
        x=x, lowerfence=[s[0] for s in stats], q1=[s[1] for s in stats], median=[s[2] for s in stats],
        q3=[s[3] for s in stats], upperfence=[s[4] for s in stats], name="background", showlegend=False,
        hoverinfo="skip", marker_color=color, line_color=color,
    ))
    fig.add_trace(go.Scatter(
        x=x, y=[s[2] for s in stats], mode="markers", marker=dict(size=9, color="crimson"), name="median",
        customdata=fov_names, hovertemplate="%{customdata}<br>median %{y:.2f} nm<extra></extra>", showlegend=False,
    ))
    fig.add_hline(y=0, line_dash="dot", line_color=color)
    fig.update_layout(
        title=dict(text="Corrected background per FOV", font=dict(color=color, size=13), **_TITLE_BELOW_TOOLBAR),
        xaxis=dict(title="FOV", tickmode="array", tickvals=x, ticktext=[str(i) for i in x]),
        yaxis=dict(title="OPD (nm)"), margin=dict(l=40, r=10, t=60, b=40), height=340,
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
    )
    _theme_axes(fig, color)
    return fig


def _numbers(diag, method):
    """Readouts for the picked FOV: a surface too low (fit kept) or too high (negative interiors).

    The box plot already shows the background median and spread per FOV; the rim negatives
    are expected edge halos, so neither is repeated here. The caller renders the kept-fraction
    warning below the row, where the message has the full width. Only the polynomial method
    fits anything: the others report a hard-coded 1.0, so showing them a confident 100 % would
    claim a check that never ran.
    """
    if method == "polynomial":
        st.metric("Fit kept", f"{100 * diag['kept_fraction']:.0f} %", delta=f"{diag['rounds']} rounds", delta_color="off",
                  help=f"Background pixels inside the clip after the last round. Below {100 * KEPT_FRACTION_WARNING:.0f} % the surface may sit too low, inflating masses.")
    st.metric("Negative pixels", f"{diag['neg_interior_pct']:.1f} %",
              help="Below-zero pixels inside cells, two rings in from every cell edge. More than a few percent means the surface sits above the cells.")


def _opd_norm(low, high):
    """OPD in nm -> 0..1 for the red-blue map: white stays at zero while zero lies inside the range."""
    return TwoSlopeNorm(0.0, low, high) if low < 0 < high else Normalize(low, high)


def _opd_picture(image_nm, norm):
    """One OPD image in nm as RGBA for ``st.image``: blue low, red high.

    A picture rather than a heatmap: three full-size arrays per rerun are megabytes of chart data.
    """
    return colormaps["RdBu_r"](norm(image_nm), bytes=True)


def _colour_bar(norm, color):
    """The pictures' colour scale with value ticks; matplotlib draws it so the ticks follow the norm."""
    fig = Figure(figsize=(5, 0.25))
    bar = fig.colorbar(ScalarMappable(norm=norm, cmap="RdBu_r"), cax=fig.add_subplot(), orientation="horizontal")
    bar.set_label("OPD (nm)", color=color)
    bar.ax.tick_params(colors=color)
    bar.outline.set_edgecolor(color)
    st.pyplot(fig, transparent=True)


def _image_row(raw_um, surface_um, corrected_um, method, fov_title, key, color):
    """The picked FOV as pictures: what came in, what is subtracted, what is left.

    All three share the range picked on the slider, so a colour is the same OPD in each. The
    slider's bounds and its default (the 99th percentile of the original's absolute values)
    come from the original alone, so the scale holds still while the recipe changes.
    """
    shown = np.abs(raw_um[np.isfinite(raw_um)]) * 1e3
    if shown.size == 0:
        return
    bound = max(int(np.ceil(shown.max())), 1)
    limit = min(max(int(round(np.percentile(shown, 99))), 1), bound)
    st.caption(f"{fov_title}: OPD images")
    range_col, bar_col = st.columns(2, vertical_alignment="center")
    low, high = range_col.slider("Colour range (nm)", -bound, bound, (-limit, limit), key=key,
                                 help="Narrow the range to raise the contrast; values outside it take the end colours. White stays at zero while zero is inside the range.")
    norm = _opd_norm(low, max(high, low + 1))
    with bar_col:
        _colour_bar(norm, color)
    panels = [("Corrected", corrected_um)]
    if method != "none":  # nothing was subtracted: the original is the corrected image and the surface is blank
        panels = [("Original", raw_um), ("Background surface", surface_um)] + panels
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
        stats.append(diag["bg_percentiles_after_nm"])
        diags.append(diag)
    color = get_context_theme_color()
    # Row 1: the per-FOV box plot with the picked FOV's readouts beside it, so the pick and
    # what it reads sit together. Row 2: that FOV's original, surface and corrected images.
    # The readouts take their own width so their labels never cut short; the plot takes the rest.
    row = st.container(horizontal=True)
    plot_col, stats_col = row.container(), row.container(width="content")
    with plot_col:
        event = st.plotly_chart(_fov_box_plot(fov_names, stats, color), on_select="rerun", selection_mode="points", key=f"qpi_fov_plot_{channel_name}")
    picked = 0
    if event and event.selection and event.selection.points:
        # Clamp: the chart key does not include the CSV, so a pick kept from a table with
        # more FOVs would otherwise index past the end of this one.
        picked = min(int(event.selection.points[0]["point_index"]), len(diags) - 1)
    with stats_col:
        _numbers(diags[picked], settings["method"])
    if diags[picked]["kept_fraction"] < KEPT_FRACTION_WARNING:
        st.warning(f"The fit kept only {100 * diags[picked]['kept_fraction']:.0f} % of the background pixels, below {100 * KEPT_FRACTION_WARNING:.0f} %. The surface may sit too low, inflating masses; try a lower degree, or grow the mask more.")

    error_msg, result = corrected_qpi_image(image_paths[picked], mask_paths[picked], *args, foreground_paths[picked])
    if error_msg:
        return error_msg, None
    corrected, surface, _, _, _ = result
    fov_title = f"FOV {picked + 1} ({fov_names[picked]})"
    _image_row(corrected + surface, surface, corrected, settings["method"], fov_title, f"qpi_range_{channel_name}_{picked}", color)
    return "", settings
