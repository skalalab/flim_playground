"""Created categorical features: a column built in Data Analysis from file columns.

Merging values of one column, combining several columns, or cutting a number into
bands. The same function runs in the app and, pasted, in the exported script.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.custom_categories import add_custom_categories, band_labels, parse_cuts

from src.natural_sort import natural_tuple_sort


def _table():
    return pd.DataFrame({
        "cell_id": ["c1", "c2", "c3", "c4", "c5", "c6"],
        "patient": ["P01", "P02", "H01", "H02", "X9", "N/A"],
        "day": ["Day 2", "Day 2", "Day 5", "Day 5", "Day 10", "Day 10"],
        "tau": [2.5, 2.6, 3.0, 3.4, np.nan, 1.0],
    })


def _created(definition):
    return add_custom_categories(_table(), [definition])[definition["name"]].tolist()


def test_merged_values_take_the_group_name_and_the_rest_keep_their_own():
    assert _created({"name": "cohort", "sources": ["patient"], "groups": {
        "patient": ["P01", "P02"], "healthy": ["H01", "H02"]}}) == [
        "patient", "patient", "healthy", "healthy", "X9", "N/A"]


def test_several_columns_without_groups_give_their_combination():
    assert _created({"name": "arm", "sources": ["patient", "day"], "groups": {}}) == [
        "P01::Day 2", "P02::Day 2", "H01::Day 5", "H02::Day 5", "X9::Day 10", "N/A::Day 10"]


def test_combinations_are_joined_in_the_order_the_columns_were_picked():
    assert _created({"name": "arm", "sources": ["day", "patient"], "groups": {}})[0] == "Day 2::P01"


def test_groups_merge_combinations_of_several_columns():
    assert _created({"name": "arm", "sources": ["patient", "day"], "groups": {
        "late": ["X9::Day 10", "N/A::Day 10"]}}) == [
        "P01::Day 2", "P02::Day 2", "H01::Day 5", "H02::Day 5", "late", "late"]


def test_a_value_equal_to_a_cut_point_goes_to_the_lower_band():
    assert _created({"name": "band", "source": "tau", "cuts": [2.5, 3.0],
                     "labels": ["low", "mid", "high"]}) == [
        "low", "mid", "mid", "high", "N/A", "low"]


def test_bands_sharing_a_name_become_one_group():
    assert _created({"name": "range", "source": "tau", "cuts": [2.5, 3.0],
                     "labels": ["outside", "inside", "outside"]}) == [
        "outside", "inside", "inside", "outside", "N/A", "outside"]


def test_created_values_are_always_text():
    # A real NaN crashes the filters' sort, and a bool column would be offered as a number.
    table = add_custom_categories(_table(), [
        {"name": "band", "source": "tau", "cuts": [2.5], "labels": ["<= 2.5", "> 2.5"]},
        {"name": "cohort", "sources": ["patient"], "groups": {"patient": ["P01"]}}])
    for column in ("band", "cohort"):
        assert all(type(value) is str for value in table[column])


def test_the_given_table_is_left_as_it_was():
    table = _table()
    before = table.copy()
    created = add_custom_categories(table, [
        {"name": "cohort", "sources": ["patient"], "groups": {"patient": ["P01"]}}])
    assert created is not table
    assert list(created.columns) == [*before.columns, "cohort"]
    pd.testing.assert_frame_equal(table, before)


def test_no_definitions_returns_the_same_table():
    table = _table()
    assert add_custom_categories(table, []) is table


@pytest.mark.parametrize("cuts, want", [
    ([2.5], ["<= 2.5", "> 2.5"]),
    ([2.5, 3.0], ["<= 2.5", "> 2.5, <= 3", "> 3"]),
    ([-3.0, -2.0], ["<= -3.0", "> -3.0, <= -2.0", "> -2.0"]),
    ([0.000005], ["<= 0.000005", "> 0.000005"]),
])
def test_automatic_band_names(cuts, want):
    assert band_labels(cuts) == want


@pytest.mark.parametrize("cuts", [
    [2.5], [2.0, 3.0], [0.0], [-3.0, -2.0], [-2.0, 3.0], [-1.5, 0.0, 2.0],
    [0.000005, 0.00001], [1000.0, 20000.0], [-10.0, -2.0, -1.0], [0.1, 0.25, 1.0, 10.0, 100.0],
])
@pytest.mark.parametrize("delimiter", ["::", "_"])
def test_automatic_band_names_sort_from_low_to_high_like_any_category(cuts, delimiter):
    # Plots sort with "::" and the filters with "_"; neither may reorder the bands.
    names = band_labels(cuts)
    assert natural_tuple_sort(list(reversed(names)), delimiter=delimiter) == names


@pytest.mark.parametrize("text, want", [
    ("2.5, 3.0", [2.5, 3.0]),
    ("3, 2.5, 3", [2.5, 3.0]),
    ("2.5 3", [2.5, 3.0]),
    ("2.5; 3;4", [2.5, 3.0, 4.0]),
    (" 7 ", [7.0]),
])
def test_cut_points_are_read_sorted_and_without_repeats(text, want):
    cuts, error = parse_cuts(text)
    assert (cuts, error) == (want, "")
    # A numpy float would print as np.float64(2.5) in the exported script.
    assert all(type(cut) is float for cut in cuts)


@pytest.mark.parametrize("text", ["", "  ", "abc", "2.5, x", "inf", "nan"])
def test_unusable_cut_points_are_refused_with_a_reason(text):
    cuts, error = parse_cuts(text)
    assert cuts == [] and error


def test_a_list_row_names_the_first_four_values_of_a_group_and_counts_the_rest():
    from src.widgets.custom_category_widgets import _summary

    row = _summary({"name": "arm", "sources": ["patient"],
                    "groups": {"healthy": [f"H{number}" for number in range(1, 8)]}})
    assert "`H4`" in row and "`H5`" not in row and "and 3 more" in row


# ---------------------------------------------------------------------------
# The exported script creates the same columns, before its filters
# ---------------------------------------------------------------------------

def _run_exported_script(tmp_path, monkeypatch, table, **state):
    import runpy

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src.export_script import generate_script

    state = {"csv_filename": "synth.csv", "unique_row_id_col": "cell_id", "fov_name_col": None,
             "method": "Feature Histogram", "categorical_filters": {}, "numerical_filters": [],
             "color_by": [], "opacity_by": None, "shape_by": None, "separate_by": None,
             "point_size": 5, "axis_label_size": 12, "legend_size": 10, "colormap": "tab10",
             "categorical_cols": [], "method_params": {"selected_var": "tau"}, **state}
    table.to_csv(tmp_path / state["csv_filename"], index=False)
    (tmp_path / "analysis.py").write_text(generate_script(state), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    try:
        return runpy.run_path(str(tmp_path / "analysis.py"))
    finally:
        plt.close("all")


def test_the_exported_script_creates_the_columns_before_it_filters(tmp_path, monkeypatch):
    # Two treatments x three days, ten cells each, tau from 2.0 to 2.9 in every group.
    rows = [{"cell_id": f"{treatment}_{day}_{cell}", "treatment": treatment, "day": day,
             "tau": 2.0 + 0.1 * cell}
            for treatment in ("DMSO", "Drug") for day in ("Day 2", "Day 5", "Day 10")
            for cell in range(10)]
    definitions = [
        {"name": "arm", "sources": ["treatment", "day"],
         "groups": {"late drug": ["Drug::Day 5", "Drug::Day 10"]}},
        {"name": "band", "source": "tau", "cuts": [2.5], "labels": ["<= 2.5", "> 2.5"]},
    ]
    ns = _run_exported_script(
        tmp_path, monkeypatch, pd.DataFrame(rows),
        categorical_cols=["treatment", "day", "arm", "band"],
        analysis_columns=["cell_id", "treatment", "day", "tau"],
        custom_categories=definitions,
        categorical_filters={"arm": ["DMSO::Day 2", "late drug"]})

    kept = ns["df"]
    assert kept["arm"].value_counts().to_dict() == {"late drug": 20, "DMSO::Day 2": 10}
    # 2.0 to 2.5 is six cells of each ten; a value equal to the cut point stays low.
    assert kept["band"].value_counts().to_dict() == {"<= 2.5": 18, "> 2.5": 12}
    # The script's own copy of the definitions is what a user edits.
    assert ns["CUSTOM_CATEGORIES"] == definitions


def test_a_script_without_created_columns_has_no_section_for_them(tmp_path, monkeypatch):
    rows = [{"cell_id": f"c{i}", "treatment": "DMSO" if i % 2 else "Drug", "tau": 2.0 + 0.01 * i}
            for i in range(40)]
    ns = _run_exported_script(tmp_path, monkeypatch, pd.DataFrame(rows),
                              categorical_cols=["treatment"])
    assert "add_custom_categories" not in ns and "CUSTOM_CATEGORIES" not in ns
