from contextlib import nullcontext
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import src.fov_extraction as fov_module
import src.widgets.lifetime_widgets as lifetime_widgets
from src.fit_helper import irf_shift


@pytest.mark.parametrize("shift", [np.nan, np.inf, -np.inf, "not-a-number", True])
def test_irf_shift_rejects_non_finite_or_non_numeric_shift(shift):
    irf = np.array([0.0, 1.0, 0.0, 0.0])

    with pytest.raises(ValueError, match="finite number"):
        irf_shift(irf, shift)


def test_choose_shift_widget_rejects_any_failed_shift_fit(monkeypatch):
    results = {
        "shift": np.array([0.5, np.nan]),
        "decay_id": ["fov1", "fov2"],
    }
    metadata_df = pd.DataFrame({"image_name": ["fov1", "fov2"]})
    metadata_dict = {
        "duration": 12.5,
        "time_bins": 4,
        "decay_input_type": "Decay (3/4D)",
        "channels_shift": {"ch1": "fit"},
        "fix_shift": True,
        "fitting_algo": "WLS",
        "ch1": {
            "num_components": 1,
            "start": 0,
            "end": 4,
            "fixed_lifetimes": {},
        },
    }

    monkeypatch.setattr(
        lifetime_widgets,
        "choose_shift_fit",
        lambda *args, **kwargs: ("", results),
    )
    monkeypatch.setattr(
        lifetime_widgets,
        "display_shift_data_widget",
        lambda *args, **kwargs: pytest.fail("invalid shifts must be rejected before display"),
    )
    monkeypatch.setattr(
        lifetime_widgets.st,
        "number_input",
        lambda *args, value, **kwargs: value,
    )

    error_msg, shift_data = lifetime_widgets.choose_shift_widget(
        metadata_df,
        metadata_dict,
        "image_name",
        "ch1",
    )

    assert "failed" in error_msg.lower()
    assert "fov2" in error_msg
    assert "correct acquisition channel" in error_msg.lower()
    assert shift_data is None


def test_choose_shift_widget_keeps_finite_shift_results(monkeypatch):
    results = {
        "shift": np.array([0.5, 1.5]),
        "decay_id": ["fov1", "fov2"],
    }
    metadata_df = pd.DataFrame({"image_name": ["fov1", "fov2"]})
    metadata_dict = {
        "duration": 12.5,
        "time_bins": 4,
        "decay_input_type": "Decay (3/4D)",
        "channels_shift": {"ch1": "fit"},
        "fix_shift": True,
        "fitting_algo": "WLS",
        "ch1": {
            "num_components": 1,
            "start": 0,
            "end": 4,
            "fixed_lifetimes": {},
        },
    }

    def optimize(*args, **kwargs):
        assert args[5] == "Decay (3/4D)", "the input type follows the algorithm: there is no fitting mode"
        return "", results

    monkeypatch.setattr(lifetime_widgets, "choose_shift_fit", optimize)
    monkeypatch.setattr(lifetime_widgets, "display_shift_data_widget", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        lifetime_widgets.st,
        "number_input",
        lambda *args, value, **kwargs: value,
    )

    error_msg, shift_data = lifetime_widgets.choose_shift_widget(
        metadata_df,
        metadata_dict,
        "image_name",
        "ch1",
    )

    assert error_msg == ""
    assert shift_data == pytest.approx(1.0)


def _widget_shift(monkeypatch, shifts, decay_ids, input_type, fix_shift):
    """choose_shift_widget's answer for given per-curve shifts, with the Shift box left at its default."""
    results = {"shift": np.array(shifts), "decay_id": decay_ids}
    metadata_dict = {
        "duration": 12.5, "time_bins": 4, "decay_input_type": input_type, "channels_shift": {"ch1": "fit"},
        "fix_shift": fix_shift, "fitting_algo": "MLE",
        "ch1": {"num_components": 1, "start": 0, "end": 4, "fixed_lifetimes": {}},
    }
    monkeypatch.setattr(lifetime_widgets, "choose_shift_fit", lambda *args, **kwargs: ("", results))
    monkeypatch.setattr(lifetime_widgets, "display_shift_data_widget", lambda *args, **kwargs: None)
    monkeypatch.setattr(lifetime_widgets.st, "number_input", lambda *args, value, **kwargs: value)
    error_msg, shift_data = lifetime_widgets.choose_shift_widget(pd.DataFrame({"image_name": ["fov1", "fov2"]}), metadata_dict, "image_name", "ch1")
    assert error_msg == ""
    return shift_data


@pytest.mark.parametrize("pair, step", [((1.2, 1.4), 13), ((-1.2, -1.4), -13), ((4.1, 4.3), 42), ((0.7, 0.7), 7), ((2.6, 2.7), 26)])
def test_a_median_of_shift_steps_is_applied_as_the_step_it_is(monkeypatch, pair, step):
    """Shifts are 0.1-bin steps and irf_shift applies int(shift * 10). In floating point the median of
    1.2 and 1.4 is 1.2999999999999998, which would be applied as step 12. A median between two
    neighbouring steps (2.6 and 2.7) still goes to the one nearer zero.
    """
    shift = _widget_shift(monkeypatch, pair, ["fov1", "fov2"], "Decay (3/4D)", fix_shift=True)
    assert int(shift * 10) == step


def test_each_files_median_of_shift_steps_is_applied_as_the_step_it_is(monkeypatch):
    shifts = _widget_shift(monkeypatch, [1.2, 1.4, 4.1, 4.3], ["fov1_0", "fov1_1", "fov2_0", "fov2_1"], "Decay (2D)", fix_shift=False)
    assert [int(shift * 10) for shift in shifts] == [13, 42]


def test_choose_shift_widget_rejects_empty_shift_results(monkeypatch):
    results = {"shift": np.array([]), "decay_id": []}
    metadata_df = pd.DataFrame({"image_name": ["fov1"]})
    metadata_dict = {
        "duration": 12.5,
        "time_bins": 4,
        "decay_input_type": "Decay (3/4D)",
        "channels_shift": {"ch1": "fit"},
        "fix_shift": True,
        "fitting_algo": "WLS",
        "ch1": {
            "num_components": 1,
            "start": 0,
            "end": 4,
            "fixed_lifetimes": {},
        },
    }

    monkeypatch.setattr(
        lifetime_widgets,
        "choose_shift_fit",
        lambda *args, **kwargs: ("", results),
    )
    monkeypatch.setattr(
        lifetime_widgets,
        "display_shift_data_widget",
        lambda *args, **kwargs: pytest.fail("empty shifts must be rejected before display"),
    )

    error_msg, shift_data = lifetime_widgets.choose_shift_widget(
        metadata_df,
        metadata_dict,
        "image_name",
        "ch1",
    )

    assert "no decay curves" in error_msg.lower()
    assert shift_data is None


def test_choose_shift_widget_rejects_fov_without_matching_decay(monkeypatch):
    results = {"shift": np.array([0.5]), "decay_id": ["fov1_0"]}
    metadata_df = pd.DataFrame({"image_name": ["fov1", "fov2"]})
    metadata_dict = {
        "duration": 12.5,
        "time_bins": 4,
        "decay_input_type": "Decay (2D)",
        "channels_shift": {"ch1": "fit"},
        "fix_shift": False,
        "fitting_algo": "WLS",
        "ch1": {
            "num_components": 1,
            "start": 0,
            "end": 4,
            "fixed_lifetimes": {},
        },
    }

    monkeypatch.setattr(
        lifetime_widgets,
        "choose_shift_fit",
        lambda *args, **kwargs: ("", results),
    )
    monkeypatch.setattr(lifetime_widgets, "display_shift_data_widget", lambda *args, **kwargs: None)

    error_msg, shift_data = lifetime_widgets.choose_shift_widget(
        metadata_df,
        metadata_dict,
        "image_name",
        "ch1",
    )

    assert "fov2" in error_msg
    assert "no matching decay" in error_msg.lower()
    assert shift_data is None


def test_extract_lifetime_features_rejects_nan_metadata_shift(monkeypatch):
    metadata = pd.Series(
        {
            "image_name": "fov1",
            "time_bins": 4,
            "duration": 12.5,
            "laser_rate": 0.08,
            "ch1_shift": np.nan,
        }
    )
    monkeypatch.setattr(
        fov_module,
        "get_decay_curves",
        lambda *args, **kwargs: ("", {"fov1_1": np.ones(4)}),
    )
    monkeypatch.setattr(
        fov_module,
        "get_irf",
        lambda *args, **kwargs: ("", np.array([0.0, 1.0, 0.0, 0.0])),
    )
    monkeypatch.setattr(
        fov_module,
        "extract_fit_free_results",
        lambda *args, **kwargs: ("", {"fov1_1": {"feature": 1.0}}),
    )
    monkeypatch.setattr(fov_module.st, "empty", lambda: _DummyContainer())
    monkeypatch.setattr(fov_module.st, "progress", lambda *args, **kwargs: _DummyProgress())

    error_msg, result = fov_module.extract_lifetime_features(
        metadata,
        channel_name="ch1",
        input_type="Decay (2D)",
        fit=False,
        fit_free=True,
        fov_col_name="image_name",
        calibration_method="IRF",
    )

    assert "invalid shift" in error_msg.lower()
    assert "fov1" in error_msg
    assert result.empty


class _DummyContainer:
    def container(self):
        return nullcontext()

    def empty(self):
        return None


class _DummyProgress:
    def progress(self, value):
        return None


def test_standard_calibration_ignores_stale_shift_column(monkeypatch):
    metadata = pd.Series(
        {
            "image_name": "fov1",
            "time_bins": 4,
            "duration": 12.5,
            "laser_rate": 0.08,
            "ch1_shift": np.nan,
        }
    )
    monkeypatch.setattr(
        fov_module,
        "get_decay_curves",
        lambda *args, **kwargs: ("", {"fov1_1": np.ones(4)}),
    )
    monkeypatch.setattr(
        fov_module,
        "get_irf",
        lambda *args, **kwargs: pytest.fail("standard-only calibration does not need an IRF shift"),
    )
    monkeypatch.setattr(
        fov_module,
        "extract_fit_free_results",
        lambda *args, **kwargs: ("", {"fov1_1": {"feature": 1.0}}),
    )
    monkeypatch.setattr(fov_module.st, "empty", lambda: _DummyContainer())
    monkeypatch.setattr(fov_module.st, "progress", lambda *args, **kwargs: _DummyProgress())

    error_msg, result = fov_module.extract_lifetime_features(
        metadata,
        channel_name="ch1",
        input_type="Decay (2D)",
        fit=False,
        fit_free=True,
        fov_col_name="image_name",
        calibration_method="Fluorescence Lifetime Standard",
        fluorescence_lifetime_standard_image=np.ones((2, 2, 4)),
        fluorescence_lifetime_standard_lifetime=4.0,
        fluorescence_lifetime_standard_time_axis=2,
    )

    assert error_msg == ""
    assert result.loc["fov1_1", "feature"] == pytest.approx(1.0)


def test_prefitted_fit_with_standard_calibration_does_not_require_shift(monkeypatch):
    metadata = pd.Series(
        {
            "image_name": "fov1",
            "time_bins": 4,
            "duration": 12.5,
            "laser_rate": 0.08,
            "ch1_shift": np.nan,
            "ch1_num_components": 1,
        }
    )
    monkeypatch.setattr(
        fov_module,
        "get_decay_curves",
        lambda *args, **kwargs: ("", {"fov1_1": np.ones(4)}),
    )
    monkeypatch.setattr(
        fov_module,
        "get_irf",
        lambda *args, **kwargs: pytest.fail("prefitted results and standard calibration do not need an IRF shift"),
    )
    monkeypatch.setattr(
        fov_module,
        "extract_spcimage_fit_results",
        lambda *args, **kwargs: ("", pd.DataFrame({"fit_feature": [2.0]}, index=["fov1_1"])),
    )
    monkeypatch.setattr(
        fov_module,
        "extract_fit_free_results",
        lambda *args, **kwargs: ("", {"fov1_1": {"fit_free_feature": 1.0}}),
    )
    monkeypatch.setattr(fov_module.st, "empty", lambda: _DummyContainer())
    monkeypatch.setattr(fov_module.st, "progress", lambda *args, **kwargs: _DummyProgress())

    error_msg, result = fov_module.extract_lifetime_features(
        metadata,
        channel_name="ch1",
        input_type="Decay (3/4D) pixel-prefitted",
        fit=True,
        fit_free=True,
        fov_col_name="image_name",
        calibration_method="Fluorescence Lifetime Standard",
        fluorescence_lifetime_standard_image=np.ones((2, 2, 4)),
        fluorescence_lifetime_standard_lifetime=4.0,
        fluorescence_lifetime_standard_time_axis=2,
    )

    assert error_msg == ""
    assert result.loc["fov1_1", "fit_feature"] == pytest.approx(2.0)
    assert result.loc["fov1_1", "fit_free_feature"] == pytest.approx(1.0)


def _shift_axis_ticks(monkeypatch, shifts, method):
    """The ticks on the y axis of the shift plot that display_shift_data_widget hands to Streamlit."""
    shown = []
    monkeypatch.setattr(lifetime_widgets.st, "plotly_chart", lambda fig, **kwargs: shown.append(fig))
    n = len(shifts)
    results = {
        "shift": np.array(shifts, dtype=float), "decay_id": [f"fov{i}" for i in range(n)], "decay_curves": [np.ones(4)] * n,
        "amp1": np.ones(n), "t1": np.ones(n), "offset": np.zeros(n), "irf": np.ones(4),
    }
    lifetime_widgets.display_shift_data_widget(results, "ch1", method, num_components=1)
    axis = shown[0].layout.yaxis
    assert axis.tickmode in (None, "linear") and axis.dtick is not None, "the tick spacing is left to Plotly"
    low, high = axis.range
    first = math.ceil((low - axis.tick0) / axis.dtick - 1e-9)
    last = math.floor((high - axis.tick0) / axis.dtick + 1e-9)
    return [round(axis.tick0 + k * axis.dtick, 6) for k in range(first, last + 1)]


@pytest.mark.parametrize("shifts, method, ticks", [
    ([6.3, 6.4, 6.4, 6.5], "fit", [6.3, 6.4, 6.5]),      # a fitted shift moves in 0.1-bin steps: no 6.35 or 6.45
    ([6.4, 6.4, 6.4], "fit", [6.4]),                      # one level is one tick, not a padded axis full of them
    ([-2.7, -2.6], "fit", [-2.7, -2.6]),
    ([6, 7, 7], "fit free", [6, 7]),                      # cross-correlation gives whole bins
    ([6, 6], "fit free", [6]),
])
def test_the_shift_axis_has_ticks_only_where_a_shift_can_be(monkeypatch, shifts, method, ticks):
    assert _shift_axis_ticks(monkeypatch, shifts, method) == ticks


@pytest.mark.parametrize("shifts, method, step", [([-3.0, 8.0], "fit", 0.1), ([0.3, 1.2], "fit", 0.1), ([0, 40], "fit free", 1), ([-200, 300], "fit free", 1)])
def test_a_wide_spread_of_shifts_gets_few_ticks_that_are_still_steps(monkeypatch, shifts, method, step):
    ticks = _shift_axis_ticks(monkeypatch, shifts, method)
    assert 3 <= len(ticks) <= 10
    assert all(abs(tick / step - round(tick / step)) < 1e-6 for tick in ticks)
    assert ticks[0] <= min(shifts) and ticks[-1] >= max(shifts)   # every point lies between two labelled ticks
