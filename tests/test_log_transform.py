"""log10_columns: the one log transform the app and its exported scripts share."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.vis.distribution_2d import feature_2d_distribution_plot
from src.vis.helpers import log10_columns, log_dropped_note


def test_log10_columns_drops_rows_without_a_log_and_skips_columns_without_a_positive_value():
    df = pd.DataFrame({"a": [1.0, 10.0, 5.0, 2.0], "b": [-1.0, 2.0, 0.0, 4.0],
                       "c": [0.0, -1.0, 0.0, -3.0], "d": [0.0, 1.0, 2.0, 3.0]})
    out, skipped, dropped = log10_columns(df, ["a", "b", "c"])
    assert skipped == ["c"]
    assert dropped == {"b": 2}, "a zero would become -6, an outlier in every statistic"
    np.testing.assert_allclose(out["a"], np.log10(np.array([10.0, 2.0]) + 1e-6))
    np.testing.assert_allclose(out["b"], np.log10(np.array([2.0, 4.0]) + 1e-6))
    assert out["c"].tolist() == [-1.0, -3.0], "a skipped column keeps its scale and drops no rows"
    assert out["d"].tolist() == [1.0, 3.0], "a column not asked for is left untransformed"
    assert df["b"].tolist() == [-1.0, 2.0, 0.0, 4.0], "the input frame is left untouched"


def test_two_logs_with_no_row_positive_in_both_never_empty_the_frame():
    df = pd.DataFrame({"a": [1.0, -1.0], "b": [-1.0, 1.0]})
    out, skipped, dropped = log10_columns(df, ["a", "b"])
    assert (len(out), skipped, dropped) == (1, ["b"], {"a": 1})


def test_a_row_bad_in_both_features_counts_for_each_but_is_removed_once():
    df = pd.DataFrame({"a": [0.0, -1.0, 1.0, 2.0], "b": [1.0, 0.0, -2.0, 3.0]})
    out, _, dropped = log10_columns(df, ["a", "b"])
    assert (len(out), dropped) == (1, {"a": 2, "b": 2})
    assert log_dropped_note(dropped, len(df) - len(out)) == (
        "Log leaves out 3 row(s) with zero or negative values: 2 in a, 2 in b (1 in both).")
    assert log_dropped_note({"a": 1, "b": 1}, 2).endswith("1 in a, 1 in b.")
    assert log_dropped_note({"a": 2}) == "Log of a leaves out 2 row(s) with zero or negative values."


def test_log10_columns_with_nothing_to_transform_returns_the_frame_and_no_report():
    df = pd.DataFrame({"a": [1.0, 10.0]})
    out, skipped, dropped = log10_columns(df, [])
    assert skipped == [] and dropped == {}
    pd.testing.assert_frame_equal(out, df)


@pytest.mark.parametrize("x, label, shown", [
    ([-1., 2., 3., 0., 5., 6.], "log₁₀(x)", {"D1": [2., 3.], "D2": [5., 6.]}),
    ([-1., -2., -3., 0., -5., -6.], "x", None),
])
def test_2d_panels_hold_their_own_rows_after_the_log_drops_some(x, label, shown):
    df = pd.DataFrame({"id": list("abcdef"), "x": x, "y": [1., 2., 4., 3., 5., 7.],
                       "day": ["D1"] * 3 + ["D2"] * 3})
    fig, _, result = feature_2d_distribution_plot(
        df, "id", "x", "y", separate_by="day", analysis_options={"log_x": True})
    assert fig.layout.xaxis.title.text == label
    if shown is None:
        assert len(result) == 6
        assert tuple(fig.layout.meta["log_messages"]) == (["x"], {}, 0)
        return
    assert len(result) == 4
    assert tuple(fig.layout.meta["log_messages"]) == ([], {"x": 2}, 2)
    for axis, values in zip(("x4", "x5"), shown.values()):
        points = [v for t in fig.data if t.xaxis == axis and t.mode == "markers"
                  and (t.meta or {}).get("facet_role") != "context" and t.x is not None
                  for v in t.x if v is not None]
        np.testing.assert_allclose(sorted(points), np.log10(np.array(values) + 1e-6))
