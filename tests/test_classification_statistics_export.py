"""Classification exports report every app metric without changing the analysis."""

import re
import runpy
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from src.classify import (
    calculate_metrics,
    overall_metric_rows,
    per_class_metric_rows,
    plot_confusion_matrix,
    plot_feature_importance,
    plot_roc_curve,
    run_classification,
)
from src.dataset_io import check_and_fix_df
from src.export_script import generate_script


@pytest.fixture(params=[
    ("Random Forest", ["control_A", "drug B"], "None", "None", "None",
     {"n_estimators": 50, "max_depth": 3}, None),
    ("Logistic Regression", ["control_A", "drug B", "3"], "F1 Score",
     "Oversampling", "Balanced", {"C": .1, "solver": "lbfgs"}, None),
    ("SVM", ["drug B", "the rest"], "Balanced Accuracy", "None", "Balanced",
     {"kernel": "rbf", "C": .5}, None),
    ("Gradient Boosting", ["control_A", "drug B", "3"], "None", "None", "None",
     {"n_estimators": 40, "max_depth": 2, "learning_rate": .15}, None),
    ("Logistic Regression", ["control_A", "drug B"], "F1 Score", "None", "None",
     {"C": .5, "solver": "lbfgs"}, 4),
    ("Random Forest", ["control_A", "drug B", "3"], "Balanced Accuracy", "Oversampling",
     "None", {"n_estimators": 30, "max_depth": 3}, 3),
], ids=["binary", "multiclass-tuned", "one-versus-rest-tuned", "gradient-boosting",
        "grouped-leave-one-out-tuned", "grouped-k-fold-tuned"])
def classification_case(request, tmp_path, monkeypatch, capsys):
    method, selected_classes, threshold, sampling, weight, parameters, n_folds = request.param
    group_by = "patient" if n_folds else None
    rng = np.random.default_rng(512)
    counts = [100, 70, 40]
    source = pd.DataFrame({
        "id": [f"cell{i}" for i in range(sum(counts))],
        "target": np.repeat(["control_A", "drug B", "3"], counts),
        "x": rng.normal(size=sum(counts)) + np.repeat([0., .65, 1.4], counts),
        "y": rng.normal(size=sum(counts)),
        "z": rng.normal(size=sum(counts)) * 2,
        # Four patients, each holding every class.
        "patient": [f"P{i % 4}" for i in range(sum(counts))],
    })
    csv_path = tmp_path / "data.csv"
    source.to_csv(csv_path, index=False)
    # Both analyses start from the same saved bytes, including parsed floats.
    app_frame = pd.read_csv(csv_path, index_col=False, low_memory=False)
    app_frame, _, error = check_and_fix_df(app_frame, ["target", "patient"], "id")
    assert not error
    app_frame["classes"] = app_frame["target"]
    if "the rest" in selected_classes:
        app_frame["classes"] = app_frame["classes"].where(
            app_frame["classes"] == selected_classes[0], "the rest")
    else:
        app_frame = app_frame[app_frame["classes"].isin(selected_classes)]
    error, expected = run_classification(
        app_frame[["x", "y", "z", *([group_by] if group_by else []), "classes"]], method, .7, sampling,
        weight, threshold, classifier_params=parameters, random_state=42, group_by=group_by,
        n_folds=n_folds)
    assert not error, error
    state = {
        "method": "Classification", "csv_filename": "data.csv",
        "unique_row_id_col": "id",
        "categorical_cols": ["target", "patient"], "axis_label_size": 16, "legend_size": 11,
        "method_params": {
            "selected_features": ["x", "y", "z"], "classification_method": method,
            "classify_by": ["target"], "classify_classes": selected_classes,
            "splits": .7, "sampling_method": sampling, "class_weight": weight,
            "threshold_method": threshold, "classifier_params": parameters,
            "group_by": group_by, "n_folds": n_folds,
        },
    }
    script = generate_script(state)
    assert not re.search(r"^\s*(?:from|import) src(?:\.|\b)", script, re.MULTILINE)
    path = tmp_path / "analysis.py"
    path.write_text(script, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(plt, "show", lambda: None)
    capsys.readouterr()
    try:
        namespace = runpy.run_path(str(path))
        output = capsys.readouterr().out
        yield expected, namespace, output, state, tmp_path
    finally:
        plt.close("all")


def _table_rows(text):
    """Read visible cells from the app's Markdown/HTML and plain console tables."""
    rows = []
    for line in text.splitlines():
        if not line.strip().startswith("|"):
            continue
        cells = [re.sub(r"<[^>]+>", "", cell).replace("**", "").strip()
                 for cell in line.strip().strip("|").split("|")]
        if all(set(cell) <= {"-", ":"} for cell in cells):
            continue
        rows.append(cells)
    return rows


def _pixels(fig):
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba()).copy()


def test_export_reports_every_value_shown_in_the_app_metric_tables(classification_case):
    expected, _, output, _, _ = classification_case
    metrics = expected["metrics"]
    overall = overall_metric_rows(expected)
    table = per_class_metric_rows(metrics)

    assert "Youden's J" in output, "The export must report the app's per-class Youden's J"
    # Overall, per-class and (grouped runs) per-group tables, cell for cell as in the app.
    assert _table_rows(output) == overall + table + (expected["per_group"] or [])
    # Each table's header is followed by a |---| line, so pasted output renders as Markdown.
    lines = [line.strip() for line in output.splitlines()]
    headers = [i for i, line in enumerate(lines)
               if line.startswith("|") and not (i and lines[i - 1].startswith("|"))]
    assert len(headers) == 2 + bool(expected["per_group"])
    assert all(set(lines[i + 1]) <= set("|-") for i in headers), [lines[i:i + 2] for i in headers]
    assert [row[0] for row in overall[1:4]] == ["Balanced Accuracy", "Accuracy", "AUC"]
    assert "<span" not in output and "**" not in output
    assert len(table) == len(metrics["per_class"]) + 2  # Header, classes, full Average row.


def test_reporting_preserves_model_outputs_and_saved_figures(classification_case):
    expected, namespace, _, state, directory = classification_case
    for key in ("X_train", "X_test"):
        pd.testing.assert_frame_equal(namespace[key], expected[key])
    for key in ("y_train", "y_test"):
        pd.testing.assert_series_equal(namespace[key], expected[key])
    np.testing.assert_array_equal(namespace["y_pred"], expected["y_pred"])
    np.testing.assert_allclose(namespace["y_score"], expected["y_score"], rtol=1e-12, atol=1e-12)
    if expected["threshold_values"] is None:
        assert namespace["threshold_values"] is None
    else:
        np.testing.assert_array_equal(namespace["threshold_values"], expected["threshold_values"])
    assert namespace["metrics"]["per_class"] == expected["metrics"]["per_class"]
    np.testing.assert_array_equal(namespace["metrics"]["confusion_matrix"],
                                  expected["metrics"]["confusion_matrix"])

    styles = dict(axis_label_size=state["axis_label_size"], legend_size=state["legend_size"])
    app_roc = plot_roc_curve(expected["y_test"], expected["y_score"], **styles,
                              metrics=expected["metrics"], threshold_value=expected["threshold_values"],
                              folds=expected["folds"])
    app_cm = plot_confusion_matrix(expected["y_test"], expected["y_pred"], **styles)
    assert len(namespace["fig_roc"].axes[0].lines) == len(app_roc.axes[0].lines)
    for actual, reference in zip(namespace["fig_roc"].axes[0].lines, app_roc.axes[0].lines):
        np.testing.assert_array_equal(actual.get_xydata(), reference.get_xydata())
        assert actual.get_label() == reference.get_label()
    np.testing.assert_array_equal(namespace["fig_cm"].axes[0].images[0].get_array(),
                                  app_cm.axes[0].images[0].get_array())
    # Both paths render Classification with Matplotlib, so every pixel can match.
    np.testing.assert_array_equal(_pixels(namespace["fig_roc"]), _pixels(app_roc))
    np.testing.assert_array_equal(_pixels(namespace["fig_cm"]), _pixels(app_cm))
    saved = {"roc_curve.svg", "confusion_matrix.svg"}
    if hasattr(expected["classifier"], "feature_importances_"):
        np.testing.assert_array_equal(namespace["actual_clf"].feature_importances_,
                                      expected["classifier"].feature_importances_)
        app_fi = plot_feature_importance(
            expected["classifier"], expected["X_train"].columns,
            axis_label_size=styles["axis_label_size"])
        np.testing.assert_array_equal(
            [patch.get_width() for patch in namespace["fig_fi"].axes[0].patches],
            [patch.get_width() for patch in app_fi.axes[0].patches])
        np.testing.assert_array_equal(_pixels(namespace["fig_fi"]), _pixels(app_fi))
        saved.add("feature_importance.svg")
    assert {path.name for path in directory.glob("*.svg")} == saved
    assert all("<svg" in (directory / name).read_text(encoding="utf-8") for name in saved)


def test_export_keeps_the_app_matplotlib_default_font():
    """The app draws Classification with Matplotlib's defaults, so its script sets no font."""
    state = {
        "method": "Classification", "csv_filename": "data.csv",
        "unique_row_id_col": "id",
        "categorical_cols": ["target"], "axis_label_size": 16, "legend_size": 11,
        "method_params": {
            "selected_features": ["x", "y", "z"], "classification_method": "Random Forest",
            "classify_by": ["target"], "classify_classes": ["control_A", "drug B"],
            "splits": .7, "sampling_method": "None", "class_weight": "None",
            "threshold_method": "None", "classifier_params": {"n_estimators": 50},
        },
    }
    assert "font.family" not in generate_script(state)


def test_confusion_matrix_shows_and_shades_the_share_of_each_true_label():
    y_test = np.repeat(["big", "small"], [2000, 10])
    y_pred = np.repeat(["big", "small", "big", "small"], [1500, 500, 1, 9])
    fig = plot_confusion_matrix(y_test, y_pred)
    ax = fig.axes[0]
    texts = [text.get_text() for text in ax.texts]
    assert texts == ["75.0%", "n = 1,500", "25.0%", "n = 500", "10.0%", "n = 1", "90.0%", "n = 9"]
    np.testing.assert_allclose(ax.images[0].get_array(), [[.75, .25], [.1, .9]])
    assert ax.images[0].get_clim() == (0, 1)   # one colour scale, whatever the class sizes
    plt.close(fig)


@pytest.mark.parametrize("class_count", [2, 3, 4, 5, 8])
@pytest.mark.parametrize("legend_size", [8, 18, 40])
def test_confusion_matrix_text_follows_the_font_size_until_it_fills_the_square(class_count, legend_size):
    y = np.repeat([f"c{i}" for i in range(class_count)], 10_000)   # all correct: "100.0%" is the widest share
    fig = plot_confusion_matrix(y, y, legend_size=legend_size)
    fig.canvas.draw()
    ax = fig.axes[0]
    square = ax.get_window_extent().width / class_count
    assert max(text.get_window_extent().width for text in ax.texts) < square
    if legend_size == 8:   # small enough to fit everywhere, so nothing shrinks it further
        assert ax.texts[0].get_fontsize() == 8
    plt.close(fig)


def test_grouped_roc_is_the_mean_of_the_folds_curves():
    # Fold 0 ranks 3 of its 4 pairs right and fold 1 only 2: areas 0.75 and 0.50.
    y_test = np.array(["a", "a", "b", "b"] * 2)
    score = np.array([.9, .6, .7, .2, .125, .075, .175, .025])
    y_score = np.column_stack([score, 1 - score])
    y_pred = np.where(score > .5, "a", "b")
    folds = np.repeat([0, 1], 4)

    def drawn(*args, **kwargs):
        fig = plot_roc_curve(*args, **kwargs)
        plt.close(fig)
        return fig.axes[0]

    def legend(*args, **kwargs):
        return [text.get_text() for text in drawn(*args, **kwargs).get_legend().get_texts()]

    # A Series with a shuffled index, as run_classification returns it.
    ax = drawn(pd.Series(y_test, index=range(8, 0, -1)), y_score, folds=folds,
               metrics=calculate_metrics(y_test, y_pred))
    assert ax.get_legend().get_texts()[0].get_text() == "a (AUC = 0.62 ± 0.18)"
    fpr, tpr = ax.lines[0].get_xydata().T
    np.testing.assert_allclose(np.interp([.25, .75], fpr, tpr), [.25, 1])   # (0.5 + 0) / 2, (1 + 1) / 2
    assert (fpr[0], tpr[0]) == (0, 0)
    assert np.trapezoid(tpr, fpr) == pytest.approx(.625, abs=.001)
    assert len(ax.collections) == 1   # the SD band only: no operating point beside the mean curve
    assert len(drawn(y_test, y_score, metrics=calculate_metrics(y_test, y_pred)).collections) == 1   # the point only
    # One curve of the same rows pooled ranks only 9 of 16 pairs right.
    assert legend(y_test, y_score)[0] == "a (AUC = 0.56)"

    # Three classes: the legend's means average to the table's one-vs-rest AUC.
    rng = np.random.default_rng(0)
    y_test = np.tile(["a", "b", "c"], 40)
    y_score = rng.dirichlet([1, 1, 1], 120) + .3 * (y_test[:, None] == ["a", "b", "c"])
    y_score /= y_score.sum(axis=1, keepdims=True)
    folds = np.repeat([0, 1], 60)
    labels = legend(y_test, y_score, folds=folds)[:3]
    means = [float(re.fullmatch(r"[abc] \(AUC=(\S+) ± \S+\)", label)[1]) for label in labels]
    table = overall_metric_rows({"y_test": y_test, "y_pred": y_test, "y_score": y_score, "folds": folds})
    assert np.mean(means) == pytest.approx(float(table[3][1].split(" ± ")[0]), abs=.005)


@pytest.mark.parametrize("names", [["a", "b"], ["control", "treated"], ["a long treatment name", "b", "c"]])
def test_roc_legend_stays_inside_the_plot(names):
    y_test = np.tile(names, 40)
    y_score = np.random.default_rng(0).dirichlet(np.ones(len(names)), len(y_test))
    for folds in (None, np.repeat([0, 1], len(y_test) // 2)):
        fig = plot_roc_curve(y_test, y_score, axis_label_size=24, legend_size=18, folds=folds)
        fig.canvas.draw()
        ax = fig.axes[0]
        legend, plot = ax.get_legend(), ax.get_window_extent()
        assert plot.x0 <= legend.get_window_extent().x0 and legend.get_window_extent().x1 <= plot.x1
        if names == ["a", "b"] and folds is None:   # fits as it is, so it keeps the chosen size
            assert legend.get_texts()[0].get_fontsize() == 18
        plt.close(fig)


def test_axis_font_size_sets_the_tick_labels_and_legend_font_size_does_not():
    y = np.repeat(["a", "b"], 20)
    score = np.linspace(0, 1, 40)
    model = SimpleNamespace(feature_importances_=np.array([.7, .3]))
    for legend_size in (8, 30):
        for fig in (plot_roc_curve(y, np.column_stack([1 - score, score]), axis_label_size=16, legend_size=legend_size),
                    plot_confusion_matrix(y, y, axis_label_size=16, legend_size=legend_size),
                    plot_feature_importance(model, ["f1", "f2"], axis_label_size=16)):
            ax = fig.axes[0]
            assert ax.xaxis.label.get_fontsize() == 16
            # 2 points under the axis titles, as in every other method
            assert {label.get_fontsize() for label in [*ax.get_xticklabels(), *ax.get_yticklabels()]} == {14}
            plt.close(fig)


@pytest.mark.parametrize("names, tilted", [(["a", "b", "c"], False), (["2DG", "Antimycin", "Cyanide", "IAA", "control"], True)])
def test_long_class_names_tilt_instead_of_running_together(names, tilted):
    y = np.repeat(names, 10)
    fig = plot_confusion_matrix(y, y, axis_label_size=24, legend_size=18)
    labels = fig.axes[0].get_xticklabels()
    assert [label.get_text() for label in labels] == sorted(names)
    assert {label.get_rotation() for label in labels} == {45.0 if tilted else 0.0}
    assert {label.get_fontsize() for label in labels} == {22}   # the size set in the app is kept
    plt.close(fig)


def test_many_feature_names_stay_inside_their_rows():
    model = SimpleNamespace(feature_importances_=np.linspace(1, 0, 60))
    fig = plot_feature_importance(model, [f"Lifetime fit_nadh: g{i}" for i in range(60)], axis_label_size=24)
    fig.canvas.draw()
    boxes = [label.get_window_extent() for label in fig.axes[0].get_yticklabels()]
    assert all(upper.y0 >= lower.y1 for upper, lower in zip(boxes, boxes[1:]))
    plt.close(fig)
