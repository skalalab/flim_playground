"""Execute standalone FD exports to verify separation-grid and saved-data parity."""

import runpy

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from chart_theme_checks import (
    assert_canvas_holds_everything,
    assert_theme_axes,
    assert_theme_title,
)
from scipy.stats import gaussian_kde

from src.export_script import generate_script


def _state(*, separate_by="day", marginal="gaussian fit",
           regression=True, gmm=False, collapse=False, logged=False):
    return {
        "csv_filename": "distribution.csv",
        "unique_row_id_col": "cell_id",
        "method": "2D Feature Distribution",
        "categorical_filters": {},
        "numerical_filters": [],
        "color_by": ["treatment"],
        "shape_by": "cell_line",
        "opacity_by": "dose",
        "separate_by": separate_by,
        "point_size": 5,
        "axis_label_size": 12,
        "legend_size": 10,
        "show_group_counts": True,
        "colormap": "tab10",
        "categorical_cols": ["treatment", "cell_line", "dose", "day", "dish"],
        "method_params": {
            "selected_x": "feature_x",
            "selected_y": "feature_y",
            "marginal_plot_type": marginal,
            "fit_regression": regression,
            "fit_gmm_2d": gmm,
            "gmm_max_components": 2,
            "gmm_min_weight_threshold": 0.1,
            "collapse_by": "dish" if collapse else None,
            "log_x": logged,
            "log_y": logged,
        },
    }


def _source():
    rows = []
    for day, slope, shift in [("Day 10", -3, 200), ("Day 2", 2, 5), (None, 1, 40)]:
        for treatment, offset in [("ctrl", 0), ("drug", 2)]:
            for i in range(6):
                for cell in range(2):
                    x = 1.0 + i + cell * 0.2 + offset
                    rows.append({
                        "cell_id": f"row-{len(rows)}", "image_name": "image",
                        "day": day, "treatment": treatment, "dish": f"dish{i}",
                        "cell_line": "A" if cell else "B",
                        "dose": "low" if cell else "high",
                        "feature_x": x, "feature_y": slope * x + shift,
                        "metadata": f"meta-{len(rows)}",
                    })
    for col in ["feature_x", "feature_y"]:
        missing = rows[0].copy()
        missing.update(cell_id=f"missing-{col}", **{col: np.nan})
        rows.append(missing)
    return pd.DataFrame(rows)


def _run(tmp_path, monkeypatch, state, source, *, save=False):
    tmp_path.mkdir(parents=True, exist_ok=True)
    source.to_csv(tmp_path / state["csv_filename"], index=False)
    script = generate_script(state)
    compile(script, "analysis.py", "exec")
    if save:
        assert "SAVE_DERIVED_DATA = False" in script
        script = script.replace("SAVE_DERIVED_DATA = False", "SAVE_DERIVED_DATA = True")
    path = tmp_path / "analysis.py"
    path.write_text(script, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    try:
        return runpy.run_path(str(path))
    finally:
        plt.close("all")


def _points(ax):
    return [collection for collection in ax.collections if len(collection.get_offsets())]


def _foreground(ax):
    return [collection for collection in _points(ax)
            if not (np.isscalar(collection.get_alpha()) and collection.get_alpha() == 0.25)]


def _offsets(ax, *, foreground=True):
    collections = _foreground(ax) if foreground else [
        collection for collection in _points(ax)
        if np.isscalar(collection.get_alpha()) and collection.get_alpha() == 0.25]
    return sum(len(collection.get_offsets()) for collection in collections)


def test_grid_retains_global_encodings_and_draws_each_levels_points_and_fits(
    tmp_path, monkeypatch, capsys
):
    from sklearn.linear_model import LinearRegression

    fit_rows = []
    original_fit = LinearRegression.fit

    def record_fit(self, x, y, **kwargs):
        fit_rows.append(len(x))
        return original_fit(self, x, y, **kwargs)

    monkeypatch.setattr(LinearRegression, "fit", record_fit)
    ns = _run(tmp_path, monkeypatch, _state(), _source())
    assert sorted(fit_rows) == [12] * 6
    assert len(ns["df"]) == 72
    assert set(ns["color_map"]) == {"ctrl", "drug"}
    assert set(ns["shape_map"]) == {"A", "B"}
    assert ns["opacity_map"] == {"high": 0.3, "low": 1.0}
    assert ns["BASE_ALPHA"] == 0.8
    assert _offsets(ns["ax_main"]) == 72
    assert _offsets(ns["ax_main"], foreground=False) == 0
    assert all(collection.get_sizes().tolist() == [25]
               for collection in _foreground(ns["ax_main"]))
    assert {alpha for collection in _foreground(ns["ax_main"])
            for alpha in collection.get_alpha()} == {0.3, 1.0}
    levels = [level for level, _positions in ns["distribution_panels"]]
    assert levels == ["Day 2", "Day 10", "N/A"]
    for level, panel_ax in zip(levels, ns["facet_axes"]):
        assert _offsets(panel_ax) == 24
        assert _offsets(panel_ax, foreground=False) == 48
        context = [collection for collection in _points(panel_ax)
                   if np.isscalar(collection.get_alpha()) and collection.get_alpha() == 0.25]
        assert context[0].get_facecolors()[0, :3] == pytest.approx(
            matplotlib.colors.to_rgb("#b8b8b8"))
        assert all(collection.get_sizes().tolist() == [9]
                   for collection in _foreground(panel_ax))
        regressions = [line for line in panel_ax.lines if line.get_gid() == "regression"]
        assert len(regressions) == 2
        assert all(line.get_linestyle() == "-" for line in regressions)
        assert all(line.get_linewidth() == 1 for line in regressions)
    assert not [line for line in ns["ax_main"].lines if line.get_gid() == "regression"]
    labels = [text.get_text() for text in ns["ax_main"].get_legend().get_texts()]
    assert labels[:2] == ["ctrl\nn=36", "drug\nn=36"]
    slopes = {round(np.polyfit(line.get_xdata(), line.get_ydata(), 1)[0])
              for panel_ax in ns["facet_axes"]
              for line in panel_ax.lines if line.get_gid() == "regression"}
    assert slopes == {-3, 2, 1}
    output = capsys.readouterr().out
    assert output.count("Pearson r=") == 6
    for level in levels:
        for treatment in ("ctrl", "drug"):
            assert f"{level} × {treatment}" in output
    svg = (tmp_path / "2d_feature_distribution.svg").read_text(encoding="utf-8")
    assert all(level in svg for level in levels)


def test_panel_levels_are_natural_and_missing_values_form_their_own_panel(tmp_path, monkeypatch):
    ns = _run(tmp_path, monkeypatch, _state(), _source())
    assert [level for level, _positions in ns["distribution_panels"]] == [
        "Day 2", "Day 10", "N/A"]
    assert len(ns["facet_axes"]) == 3


def test_marginals_describe_the_whole_dataset_on_the_overview_only(tmp_path, monkeypatch):
    source = _source()
    ns = _run(tmp_path, monkeypatch, _state(), source)
    assert len(ns["fig"].axes) == 6  # overview, two strips, three panels
    ns["fig"].canvas.draw()
    main_box = ns["ax_main"].get_window_extent()
    top_box = ns["ax_top"].get_window_extent()
    right_box = ns["ax_right"].get_window_extent()
    assert main_box.width == pytest.approx(main_box.height, abs=0.5)
    assert top_box.x0 == pytest.approx(main_box.x0, abs=0.5)
    assert top_box.x1 == pytest.approx(main_box.x1, abs=0.5)
    assert right_box.y0 == pytest.approx(main_box.y0, abs=0.5)
    assert right_box.y1 == pytest.approx(main_box.y1, abs=0.5)
    assert len(ns["ax_top"].lines) == len(ns["ax_right"].lines) == 2
    # Those four lines are the only artists on the strips, so this covers every
    # density curve: each carries the app's opacity=0.7 (_plot_marginal_density).
    assert {line.get_alpha() for line in [*ns["ax_top"].lines, *ns["ax_right"].lines]} == {0.7}
    # Regression and density curves are both solid, as in the app; their roles
    # identify which curves belong on the marginal strips.
    for panel_ax in ns["facet_axes"]:
        assert not [line for line in panel_ax.lines
                    if line.get_gid() == "marginal"]
    complete = source.dropna(subset=["feature_x", "feature_y"])
    for index, treatment in enumerate(["ctrl", "drug"]):
        group = complete[complete["treatment"] == treatment]
        xline, yline = ns["ax_top"].lines[index], ns["ax_right"].lines[index]
        np.testing.assert_allclose(
            xline.get_ydata(), gaussian_kde(group["feature_x"])(xline.get_xdata()))
        np.testing.assert_allclose(
            yline.get_xdata(), gaussian_kde(group["feature_y"])(yline.get_ydata()))
    assert ns["ax_main"].get_xlim() != ns["ax_main"].get_ylim()


@pytest.mark.parametrize("logged", [False, True])
def test_collapse_keeps_reused_replicates_distinct_by_category_before_logs(
    tmp_path, monkeypatch, logged
):
    source = _source()
    ns = _run(tmp_path, monkeypatch, _state(collapse=True, logged=logged), source)
    assert len(ns["df"]) == 36
    expected = source.dropna(subset=["feature_x", "feature_y"]).copy()
    expected["day"] = expected["day"].fillna("N/A")
    keys = ["dish", "treatment", "day"]
    expected = expected.groupby(keys)[["feature_x", "feature_y"]].mean().sort_index()
    if logged:
        expected = np.log10(expected + 1e-6)
    actual = ns["df"].set_index(keys)[expected.columns].sort_index()
    pd.testing.assert_frame_equal(actual, expected)
    assert ns["SHAPE_BY"] is ns["OPACITY_BY"] is None
    assert not ns["shape_map"] and not ns["opacity_map"]
    assert len(ns["distribution_results"]) == 6
    assert all(len(result["positions"]) == 6 for result in ns["distribution_results"])
    assert _offsets(ns["ax_main"]) == 36
    assert all(_offsets(panel_ax) == 12 for panel_ax in ns["facet_axes"])
    if logged:
        assert ns["ax_main"].get_xlabel() == "log₁₀(feature_x)"
        assert ns["ax_main"].get_ylabel() == "log₁₀(feature_y)"


def test_two_logs_print_one_warning_with_each_features_count(tmp_path, monkeypatch, capsys):
    source = _source()
    complete = source.dropna(subset=["feature_x", "feature_y"]).index
    source.loc[complete[:3], "feature_x"] = 0.0
    source["feature_y"] = source["feature_y"].abs() + 1
    source.loc[complete[2:4], "feature_y"] = -1.0
    ns = _run(tmp_path, monkeypatch, _state(logged=True), source)
    assert len(ns["df"]) == len(complete) - 4
    out = capsys.readouterr().out
    assert out.count("WARNING: Log") == 1
    assert "leaves out 4 row(s) with zero or negative values: 3 in feature_x, 2 in feature_y (1 in both)." in out


def _gmm_source():
    rng = np.random.default_rng(730)
    source = _source().dropna(subset=["feature_x", "feature_y"]).copy()
    for positions in source.groupby(source["day"].fillna("N/A")).groups.values():
        for treatment in ["ctrl", "drug"]:
            selected = [i for i in positions if source.loc[i, "treatment"] == treatment]
            for i, position in enumerate(selected):
                center = 2 if i < 6 else 15
                source.loc[position, ["feature_x", "feature_y"]] = (
                    [center, center * 2] + rng.normal(0, 0.06, 2))
    return source


@pytest.mark.parametrize("collapse,logged", [(False, False), (True, False), (True, True)])
def test_gmm_csv_contains_all_categories_and_qualified_labels_with_only_local_ellipses(
    tmp_path, monkeypatch, capsys, collapse, logged
):
    source = _gmm_source()
    state = _state(gmm=True, collapse=collapse, logged=logged)
    ns = _run(tmp_path, monkeypatch, state, source, save=True)
    saved = pd.read_csv(tmp_path / "2D_gmm_data.csv", keep_default_na=False)
    assert len(saved) == (36 if collapse else 72)
    assert set(saved["day"]) == {"Day 2", "Day 10", "N/A"}
    assert all(label.startswith(f"{day}::{treatment}_group")
               for day, treatment, label in saved[["day", "treatment", "2D_GMM_group"]].itertuples(index=False))
    assert not any(column.startswith("_color_group") for column in saved)
    assert not any(column.startswith("__distribution") for column in saved)
    assert not ns["ax_main"].patches
    assert all(len(panel_ax.patches) == 4 for panel_ax in ns["facet_axes"])
    assert all(patch.get_linewidth() == 1
               for panel_ax in ns["facet_axes"] for patch in panel_ax.patches)
    assert all(len(result["components"]) == 2 for result in ns["distribution_results"])
    output = capsys.readouterr().out
    assert "Day 10 ×" in output and "N/A ×" in output
    assert "Weight" in output and "Component" in output
    expected = source.copy()
    expected["day"] = expected["day"].fillna("N/A")
    if collapse:
        expected = expected.groupby(["dish", "treatment", "day"], sort=False)[["feature_x", "feature_y"]].mean().reset_index()
    if logged:
        expected[["feature_x", "feature_y"]] = np.log10(expected[["feature_x", "feature_y"]] + 1e-6)
    keys = ["dish", "treatment", "day"] if collapse else ["cell_id"]
    pd.testing.assert_frame_equal(
        saved.set_index(keys)[["feature_x", "feature_y"]].sort_index(),
        expected.set_index(keys)[["feature_x", "feature_y"]].sort_index(),
    )


def test_sparse_and_constant_groups_keep_points_and_available_marginal_with_notices(
    tmp_path, monkeypatch, capsys
):
    source = _source()
    source = source[source["day"].notna()].copy()
    source.loc[(source["day"] == "Day 2") & (source["treatment"] == "ctrl"), "feature_y"] = 7
    drug = (source["day"] == "Day 2") & (source["treatment"] == "drug")
    source = source.drop(source[drug].index[1:])
    ns = _run(tmp_path, monkeypatch, _state(gmm=True), source, save=True)
    assert _offsets(ns["ax_main"]) == len(ns["df"])
    # Both strips describe the whole dataset, where the Day 2 flattening of ctrl's
    # Y and the single remaining Day 2 drug row leave every colour group varying.
    assert len(ns["ax_top"].lines) == 2 and len(ns["ax_right"].lines) == 2
    assert not ns["ax_main"].lines and not ns["ax_main"].patches
    day_2 = ns["facet_axes"][[level for level, _ in ns["distribution_panels"]].index("Day 2")]
    assert not day_2.lines and not day_2.patches
    output = capsys.readouterr().out
    assert "constant X or Y" in output and "fewer than two observations" in output
    assert "Day 10 ×" in output
    saved = pd.read_csv(tmp_path / "2D_gmm_data.csv")
    assert saved.loc[saved["day"] == "Day 2", "2D_GMM_group"].isna().all()


def test_no_color_by_uses_one_population_and_opaque_color_mapping(tmp_path, monkeypatch):
    state = _state()
    state.update(color_by=[], shape_by=None, opacity_by=None)
    ns = _run(tmp_path, monkeypatch, state, _source())
    assert set(ns["color_map"]) == {"all_data"}
    assert len(ns["distribution_results"]) == 3
    foreground = _foreground(ns["ax_main"])
    assert _offsets(ns["ax_main"]) == 72
    assert all(collection.get_alpha() == 0.8 for collection in foreground)
    assert [text.get_text() for text in ns["ax_main"].get_legend().get_texts()] == [
        "all_data\nn=72"]


def test_internal_group_columns_preserve_uploaded_names_and_categories(tmp_path, monkeypatch):
    source = _gmm_source().rename(columns={"feature_x": "_color_group", "day": "_color_group_"})
    source["_color_group__"] = "original metadata"
    state = _state(gmm=True, separate_by="_color_group_")
    state["categorical_cols"] = ["_color_group_" if col == "day" else col for col in state["categorical_cols"]]
    state["method_params"]["selected_x"] = "_color_group"
    ns = _run(tmp_path, monkeypatch, state, source, save=True)
    saved = pd.read_csv(tmp_path / "2D_gmm_data.csv", keep_default_na=False)
    np.testing.assert_allclose(saved["_color_group"], source["_color_group"])
    assert saved["_color_group_"].tolist() == source["_color_group_"].fillna("N/A").tolist()
    assert saved["_color_group__"].tolist() == ["original metadata"] * len(source)
    assert "_color_group___" not in saved
    assert [level for level, _positions in ns["distribution_panels"]] == [
        "Day 2", "Day 10", "N/A"]


@pytest.mark.parametrize("separator,match", [
    (["day"], "Separate by must be one"),
    ("missing", "Separate by must be one"),
    ("treatment", "cannot also be used for Color by"),
])
def test_invalid_separators_fail_before_collapse(tmp_path, monkeypatch, separator, match):
    with pytest.raises(ValueError, match=match):
        _run(tmp_path, monkeypatch, _state(separate_by=separator, collapse=True), _source())


@pytest.mark.parametrize("marginal", ["gaussian fit", "boxplot", "violin", "None"])
def test_each_marginal_mode_executes_in_a_standalone_script(tmp_path, monkeypatch, marginal):
    state = _state(marginal=marginal, regression=False)
    ns = _run(tmp_path, monkeypatch, state, _source())
    assert len(ns["fig"].axes) == (4 if marginal == "None" else 6)
    assert "from src." not in generate_script(state)


def test_unseparated_export_emits_none_separator_and_uses_fd_point_alpha(tmp_path, monkeypatch):
    state = _state(separate_by=None)
    state.update(shape_by=None, opacity_by=None)
    ns = _run(tmp_path, monkeypatch, state, _source())
    assert ns["SEPARATE_BY"] is None
    assert ns["facet_axes"] == []
    assert {collection.get_alpha() for collection in _points(ns["ax_main"])} == {0.8}


@pytest.mark.parametrize("separate_by", [None, "day"])
def test_export_follows_the_app_chart_theme(tmp_path, monkeypatch, separate_by):
    """The main block has horizontal gridlines and no frame; marginals are bare; only the
    small panels carry the app's left and bottom axis lines."""
    ns = _run(tmp_path / "run", monkeypatch, _state(separate_by=separate_by), _source())
    assert_theme_axes(ns["ax_main"])
    for marginal in (ns["ax_top"], ns["ax_right"]):
        assert_theme_axes(marginal, grid_axis=None)
    for panel in ns["facet_axes"]:
        assert_theme_axes(panel, grid_axis=None, lines=("left", "bottom"))
    # The title sits above the top marginal, not between it and the main axes.
    assert_theme_title(ns["fig"]._suptitle if separate_by else ns["ax_top"]._left_title)
    if not separate_by:
        ns["fig"].canvas.draw()
        legend = ns["ax_main"].get_legend()
        assert legend.get_window_extent().x0 >= ns["ax_right"].get_window_extent().x1
        assert {tuple(handle.get_sizes()) for handle in legend.legend_handles} == {(10 ** 2,)}


@pytest.mark.parametrize("marginal", ["None", "gaussian fit", "boxplot", "violin"])
@pytest.mark.parametrize("axis_size,legend_size", [(24, 18), (48, 24)])
def test_the_canvas_holds_the_legend_beside_the_marginal(
        tmp_path, monkeypatch, marginal, axis_size, legend_size):
    """tight_layout cannot move the marginal grid, so the legend ran off the canvas."""
    state = _state(separate_by=None, marginal=marginal)
    state.update(axis_label_size=axis_size, legend_size=legend_size)
    ns = _run(tmp_path / "run", monkeypatch, state, _source())
    assert_canvas_holds_everything(ns["fig"])
    if marginal != "None":
        main, top, right = [ns[key].get_position() for key in ("ax_main", "ax_top", "ax_right")]
        assert top.y0 == pytest.approx(main.y1)
        assert right.x0 == pytest.approx(main.x1)
