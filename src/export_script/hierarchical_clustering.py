"""Hierarchical Clustering export: its builder."""
from src.export_script.mpl_helpers import create_color_map, widen_to_fit
from src.export_script.skeleton import (
    MethodSpec,
    _extract_module_source,
    _extract_source,
    prepare_rows,
)


def _build_hierarchical_clustering(state: dict) -> str:
    from src import ward_numba
    from src.column_roles import code_span
    from src.feature_labels import format_feature_label
    from src.natural_sort import natural_key
    from src.vis.helpers import _palette_rgb, format_group_label
    from src.vis.hierarchical_clustering import (
        LABELLED_COLUMNS,
        Z_COLOR_PERCENTILE,
        cluster_matrix,
        clustering_refusal,
        color_limit,
        tree_segments,
    )

    collapsed = bool(state.get("method_params", {}).get("collapse_by"))
    # The app's own clustering, tree geometry, colour limit and refusals, so the script
    # draws the tree the app drew; Ward is the app's numba linkage, with no distance table.
    helpers = (_extract_module_source(ward_numba) + "\n"
               + _extract_source(code_span, clustering_refusal, cluster_matrix, tree_segments,
                                 color_limit, natural_key, _palette_rgb, create_color_map,
                                 format_group_label, format_feature_label, widen_to_fit)
               + f"\nZ_COLOR_PERCENTILE = {Z_COLOR_PERCENTILE!r}\nLABELLED_COLUMNS = {LABELLED_COLUMNS!r}\n")
    # The app removes the selected features' missing values, then collapses replicates.
    rows = prepare_rows(state, "\ndf = df.dropna(subset=SELECTED_FEATURES).copy()\n", (), "")
    label_col = "_label_col" if collapsed else "ROW_ID_COL"
    return helpers + rows + f"""
# ============================================================
# Hierarchical Clustering
# ============================================================
LABEL_COL = {label_col}
values = df[SELECTED_FEATURES].to_numpy(dtype=float)
_problem = clustering_refusal(values, SELECTED_FEATURES, distance=DISTANCE)
if _problem:
    raise SystemExit(_problem)
result = cluster_matrix(values, LINKAGE, DISTANCE)
z, rows, columns = result["z"], result["row_order"], result["feature_order"]
n, p = z.shape
limit = color_limit(z)

# The app's panels, in pixels at 100 per inch: cell tree, heatmap, one bar per Color-by column.
font_size = AXIS_LABEL_SIZE - 2
bar_px, row_px = max(14, font_size + 4), max(14, font_size + 6)
heights = [120, max(200, p * row_px)] + [bar_px] * len(COLOR_BY)
fig = plt.figure(figsize=(10, sum(heights) / 100))
grid = fig.add_gridspec(len(heights), 2, height_ratios=heights, width_ratios=[0.88, 0.12],
                        hspace=4 * len(heights) / sum(heights), wspace=0.01,
                        left=0, right=1, bottom=0, top=1)
tree_ax = fig.add_subplot(grid[0, 0])
heat_ax = fig.add_subplot(grid[1, 0], sharex=tree_ax)
feature_ax = fig.add_subplot(grid[1, 1], sharey=heat_ax)
bar_axes = [fig.add_subplot(grid[2 + i, 0], sharex=tree_ax) for i in range(len(COLOR_BY))]

tree_x, tree_y = tree_segments(result["row_linkage"], rows)
tree_ax.plot(np.array(tree_x, dtype=float), np.array(tree_y, dtype=float), color="black", linewidth=1)
tree_ax.set_ylim(0, result["row_linkage"][:, 2].max() * 1.03)
tree_ax.set_ylabel("height", fontsize=AXIS_LABEL_SIZE)

# Colours clip at +-limit; the clustering used the unclipped z-scores.
image = heat_ax.imshow(z[rows][:, columns].T, aspect="auto", cmap="RdBu_r", vmin=-limit, vmax=limit,
                       interpolation="nearest")
heat_ax.set_yticks(range(p))
heat_ax.set_yticklabels([format_feature_label(SELECTED_FEATURES[f], engine="mpl") for f in columns])

feature_x, feature_y = tree_segments(result["feature_linkage"], columns)
feature_ax.plot(np.array(feature_y, dtype=float), np.array(feature_x, dtype=float), color="black", linewidth=1)
feature_ax.set_xlim(0, result["feature_linkage"][:, 2].max() * 1.05)

# One palette run over every bar, so each column takes the colours after the previous one's.
bar_labels = {{column: df[column].astype(object).where(df[column].notna(), "N/A").astype(str).to_numpy()
              for column in COLOR_BY}}
bar_categories = {{column: sorted(set(labels), key=natural_key) for column, labels in bar_labels.items()}}
colors = create_color_map([(column, category) for column in COLOR_BY for category in bar_categories[column]],
                          COLORMAP, alpha=1.0)
legend_handles = []
for bar_ax, column in zip(bar_axes, COLOR_BY):
    labels, categories = bar_labels[column], bar_categories[column]
    codes = pd.Categorical(labels, categories=categories).codes[rows]
    bar_ax.imshow(codes[None, :], aspect="auto", interpolation="nearest", vmin=-0.5,
                  vmax=len(categories) - 0.5,
                  cmap=ListedColormap([colors[column, category] for category in categories]))
    bar_ax.set_yticks([0])
    bar_ax.set_yticklabels([column])
    legend_handles.append(Patch(visible=False, label=column))   # the column's heading
    legend_handles += [Patch(facecolor=colors[column, category],
                             label=format_group_label(category, int((labels == category).sum()),
                                                      SHOW_GROUP_COUNTS, engine="mpl"))
                       for category in categories]

for panel_ax in fig.axes:
    panel_ax.tick_params(length=0, labelsize=font_size)
    for spine in panel_ax.spines.values():
        spine.set_visible(False)
tree_ax.tick_params(labelbottom=False)
feature_ax.tick_params(labelbottom=False, labelleft=False)
bottom_ax = bar_axes[-1] if bar_axes else heat_ax
for panel_ax in [heat_ax, *bar_axes]:
    panel_ax.tick_params(labelbottom=panel_ax is bottom_ax and n <= LABELLED_COLUMNS)
if n <= LABELLED_COLUMNS:
    bottom_ax.set_xticks(range(n))
    bottom_ax.set_xticklabels(df[LABEL_COL].astype(str).to_numpy()[rows], rotation=90)

# The z colour bar heads the right margin beside the cell tree, at the legend's text size, and
# the Color-by legend follows directly under it, as in the app.
fig.canvas.draw()
renderer = fig.canvas.get_renderer()
width, height = fig.get_size_inches()
# Long enough that the three numbers never touch at a large legend size.
color_ax = fig.add_axes([1, 0.5, max(1.1, 0.08 * LEGEND_SIZE) / width, 0.14 / height])
color_bar = fig.colorbar(image, cax=color_ax, orientation="horizontal")
color_bar.set_ticks([-limit, 0, limit])
color_bar.set_ticklabels([f"\u2212{{limit:.2f}}", "0", f"{{limit:.2f}}"])
color_bar.ax.tick_params(labelsize=LEGEND_SIZE, length=0)
color_bar.outline.set_visible(False)
color_ax.set_title("Z score", fontsize=LEGEND_SIZE)
# Placed by what is drawn, title and numbers included: its left edge just right of the feature
# tree, its top level with the cell tree's.
drawn = color_ax.get_tightbbox(renderer).transformed(fig.transFigure.inverted())
position = color_ax.get_position()
color_ax.set_position([position.x0 + feature_ax.get_position().x1 + 0.06 / width - drawn.x0,
                       position.y0 + 1 - drawn.y1, position.width, position.height])

legend = None
if legend_handles:
    # Anchored to the bar's axes, so widening the canvas carries it along.
    drawn = color_ax.get_tightbbox(renderer).transformed(color_ax.transAxes.inverted())
    legend = heat_ax.legend(handles=legend_handles, loc="upper left",
                            bbox_to_anchor=(drawn.x0, drawn.y0 - 0.5), bbox_transform=color_ax.transAxes,
                            frameon=False, fontsize=LEGEND_SIZE, borderaxespad=0)
    for text, handle in zip(legend.get_texts(), legend_handles):
        if not handle.get_visible():
            text.set_fontweight("bold")
widen_to_fit(fig, fit_height=True)
"""


def _config_lines(state: dict) -> list[str]:
    mp = state.get("method_params", {})
    lines = [
        f"SELECTED_FEATURES = {mp.get('selected_features', [])!r}",
        f"DISTANCE = {mp.get('distance', 'euclidean')!r}"
        "  # 'euclidean', or 'correlation': each row is also z-scored across the features",
        f"LINKAGE = {mp.get('linkage', 'ward')!r}  # 'ward', 'average' or 'complete'",
    ]
    if mp.get("collapse_by"):
        lines += [f"COLLAPSE_BY = {mp['collapse_by']!r}  # one heatmap column per value within each "
                  "Color-by group, holding the MEAN of its cells",
                  "SEPARATE_BY = None  # Hierarchical Clustering has no Separate by"]
    return lines


SPEC = MethodSpec(
    name="Hierarchical Clustering",
    build=_build_hierarchical_clustering,
    config_lines=_config_lines,
    imports=lambda state: ["from matplotlib.colors import ListedColormap",
                           "from matplotlib.patches import Patch",
                           "from scipy.cluster.hierarchy import leaves_list, linkage"],
    # numba runs the app's Ward linkage; joblib counts the cores it may use.
    packages=lambda state: {"scipy", "numba", "joblib"},
    # The canvas fits its own legend and colour bar before the shared save.
    footer=lambda state: "",
)
