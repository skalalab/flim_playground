"""Streamlit draws each visitor's page in its own thread: one visitor's classification
plots must never pick up another's bars, titles or axis settings."""

import threading
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.classify import plot_confusion_matrix, plot_feature_importance, plot_roc_curve


def _draw_and_check(features, y_test, y_score, y_pred, problems):
    model = SimpleNamespace(feature_importances_=np.linspace(1, 0, len(features)))
    fi = plot_feature_importance(model, features)
    roc = plot_roc_curve(y_test, y_score)
    cm = plot_confusion_matrix(y_test, y_pred)
    try:
        (fi_ax,) = fi.axes
        if len(fi_ax.patches) != len(features) or not fi_ax.yaxis_inverted():
            problems.append(f"feature importance: {len(fi_ax.patches)} bars, inverted={fi_ax.yaxis_inverted()}")
        for name, fig, title in (("roc", roc, "ROC Curve"), ("confusion", cm, "Confusion Matrix")):
            ax = fig.axes[0]
            if ax.patches or ax.get_title() != title or ax.yaxis_inverted() != (name == "confusion"):
                problems.append(f"{name}: {len(ax.patches)} stray bars, title {ax.get_title()!r}")
    finally:
        for fig in (fi, roc, cm):
            plt.close(fig)


def test_plots_drawn_at_the_same_time_stay_separate():
    rng = np.random.default_rng(0)
    y_test = pd.Series(np.repeat(["A", "B"], 50))
    y_score = np.column_stack([rng.random(100), np.zeros(100)])
    y_score[:, 1] = 1 - y_score[:, 0]
    y_pred = np.where(y_score[:, 0] > .5, "A", "B")
    features = [f"feature {i}" for i in range(40)]
    problems, start = [], threading.Barrier(8)

    def visitor():
        start.wait()
        for _ in range(15):
            _draw_and_check(features, y_test, y_score, y_pred, problems)

    threads = [threading.Thread(target=visitor) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not problems, problems[:5]
