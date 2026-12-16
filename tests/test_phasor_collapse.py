"""Phasor Collapse by draws each replicate's mean g and s over its cells, in the app and export."""
import runpy

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import streamlit as st

from src.export_script import generate_script
from src.vis import helpers, phasor

G = "Lifetime fit free_ch1: G(1st)"
S = "Lifetime fit free_ch1: S(1st)"


def frame():
    rng = np.random.default_rng(0)
    rows = []
    for day in ["Day 1", "Day 2"]:
        for image in ["i1", "i2"]:
            # i1 holds both treatments, so it gives one mean per color group.
            for treatment in (["ctrl", "drug"] if image == "i1" else ["ctrl"]):
                for _ in range(5):
                    rows.append({"id": f"c{len(rows)}", "day": day, "image": image,
                                 "treatment": treatment,
                                 G: rng.uniform(.2, .8), S: rng.uniform(.1, .4)})
    rows.append(dict(rows[0], id="incomplete", **{S: np.nan}))
    return pd.DataFrame(rows)


def expected(df, keys):
    return (df.dropna(subset=[G, S]).groupby(keys)[[G, S]].mean()
            .sort_values(G).to_numpy())


@pytest.fixture(autouse=True)
def session():
    st.session_state.clear()
    yield
    st.session_state.clear()


def replicates(fig):
    return [t for t in fig.data if isinstance(t.meta, dict)
            and t.meta.get("superplot_role") == "replicate" and t.visible is not False]


def drawn(traces):
    xy = np.concatenate([np.column_stack([t.x, t.y]) for t in traces])
    return xy[np.argsort(xy[:, 0])]


@pytest.mark.parametrize("theme", ["black", "white"])
def test_means_sit_over_their_cells_one_per_replicate_and_color(theme, monkeypatch):
    monkeypatch.setattr(phasor, "get_context_theme_color", lambda: theme)
    data = frame()
    fig, _ = phasor.phasor_plot(data, "id", "ch1", color_by=["treatment"],
                                collapse_by="image")
    means = replicates(fig)
    np.testing.assert_allclose(drawn(means), expected(data, ["image", "treatment"]))
    assert fig.data[-1] is means[-1], "means are drawn last, over the cells"
    cells = {t.legendgroup: t.marker.color for t in fig.data if t.showlegend}
    for trace in means:
        assert trace.legendgroup in cells and not trace.showlegend
        assert trace.marker.color == cells[trace.legendgroup].rsplit(",", 1)[0] + ", 1.0)"
        assert trace.marker.line.color == theme
        assert all(label.endswith("(n=10)") for label in trace.text)  # 5 cells on each day
    styled = helpers.apply_plot_styling(fig, 6, 14, 12)
    assert {t.marker.size for t in replicates(styled)} == {9}


def test_separated_view_shows_only_the_selected_categorys_means():
    data = frame()
    fig, _ = phasor.phasor_plot(data, "id", "ch1", color_by=["treatment"],
                                separate_by="day", collapse_by="image")
    for day in ["Day 1", "Day 2"]:
        phasor.select_phasor_category(fig, day)
        np.testing.assert_allclose(drawn(replicates(fig)),
                                   expected(data[data["day"] == day], ["image", "treatment"]))


def test_no_collapse_draws_no_means():
    fig, _ = phasor.phasor_plot(frame(), "id", "ch1", color_by=["treatment"])
    assert not replicates(fig)


def _state(**overrides):
    state = {
        "csv_filename": "phasor.csv", "unique_row_id_col": "id",
        "method": "Phasor Plot", "categorical_filters": {}, "numerical_filters": [],
        "color_by": ["treatment"], "opacity_by": None, "shape_by": None,
        "separate_by": None, "point_size": 5, "axis_label_size": 12, "legend_size": 10,
        "show_group_counts": False, "colormap": "tab10",
        "categorical_cols": ["day", "image", "treatment"],
        "method_params": {"selected_channel": "ch1", "phasor_harmonic": 1,
                          "phasor_f": 0.08, "phasor_category": None,
                          "collapse_by": "image"},
    }
    state.update(overrides)
    return state


def _export_means(tmp_path, monkeypatch, state):
    data = frame()
    data.to_csv(tmp_path / "phasor.csv", index=False)
    path = tmp_path / "analysis.py"
    path.write_text(generate_script(state), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    try:
        ns = runpy.run_path(str(path))
        ringed = [c for c in ns["ax"].collections
                  if len(c.get_edgecolor()) and np.allclose(c.get_edgecolor()[0], (0, 0, 0, 1))]
        assert len(ringed) == 1
        xy = ringed[0].get_offsets()
        return data, np.asarray(xy)[np.argsort(np.asarray(xy)[:, 0])]
    finally:
        plt.close("all")


def test_export_draws_the_apps_means(tmp_path, monkeypatch):
    data, xy = _export_means(tmp_path, monkeypatch, _state())
    np.testing.assert_allclose(xy, expected(data, ["image", "treatment"]))


def test_export_draws_the_active_categorys_means(tmp_path, monkeypatch):
    state = _state(separate_by="day")
    state["method_params"]["phasor_category"] = "Day 2"
    data, xy = _export_means(tmp_path, monkeypatch, state)
    np.testing.assert_allclose(xy, expected(data[data["day"] == "Day 2"], ["image", "treatment"]))


def test_export_without_collapse_is_unchanged():
    state = _state()
    state["method_params"].pop("collapse_by")
    assert "COLLAPSE_BY" not in generate_script(state)
