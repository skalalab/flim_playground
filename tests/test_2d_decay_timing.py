"""2D decay tables: the laser rate and bin width set the bins in one period (N).

Writers pad each row with zeros to a power of two (625 bins as 1024 columns), so every
decay file of a channel shares one column count L >= N, the IRF and lifetime standard
have L values too, and every reader keeps the first N.
"""

import numpy as np
import pandas as pd
import pytest
import tifffile

from src import file_io
from src.decay_io import decay_2d_time_axis
from src.widgets import metadata_widgets as mw


@pytest.mark.parametrize(("rate_ghz", "width_ps", "bins", "duration"), [
    (0.05, 32.0, 625, 20.0),
    (0.08, 48.828125, 256, 12.5),
    (0.08, 48.83, 255, 12.45165),          # a width rounded up loses the last bin
    (0.08, 48.5, 257, 12.4645),            # rounded down: 257.73 bins fit in one period
    (0.1, 26.041667, 384, 10.000000128),   # 10 ns / 384 typed to six decimals: 383.999995 keeps 384
    (0.04, 2.0, 12500, 25.0),              # an exact large count gains no bin
    (0.1, 1.220703125, 8192, 10.0),
    (0.05, 100.0, 200, 20.0),
])
def test_bins_in_one_period_round_down(rate_ghz, width_ps, bins, duration):
    assert decay_2d_time_axis(rate_ghz, width_ps) == (bins, pytest.approx(duration))


def _padded(rows, columns, bins=625):
    decays = np.zeros((rows, columns))
    bins = min(bins, columns)
    decays[:, :bins] = np.exp(-np.arange(bins) / 100) * 1000
    return decays


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.setattr(file_io, "get_fov_name_col", lambda: "image_name")
    mw._scan_2d_decay_files.clear()
    return tmp_path


def _fov_df(folder, columns_per_fov):
    paths = []
    for i, columns in enumerate(columns_per_fov):
        path = folder / f"fov{i}.csv"
        np.savetxt(path, _padded(3, columns), delimiter=",")
        paths.append(str(path))
    return pd.DataFrame({"image_name": [f"fov{i}" for i in range(len(paths))], "NADH_Decay": paths})


def _step_one(fov_df, time_bins=625, duration=20.0):
    return mw.check_assign_channel_widget(
        fov_df, {"ch1": "NADH"}, "Decay (2D)", {"ch1": "FLIM"}, {"ch1": ["Lifetime fit"]},
        duration=duration, time_bins=time_bins,
    )


def test_step_one_keeps_one_period_and_records_the_padded_length(folder):
    err, fov_df = _step_one(_fov_df(folder, [1024, 1024]))
    assert err == ""
    assert fov_df["time_bins"].eq(625).all()
    assert fov_df["duration"].eq(20.0).all()
    assert fov_df["NADH_decay_columns"].eq(1024).all()


def test_step_one_refuses_unequal_column_counts_across_fovs(folder):
    err, _ = _step_one(_fov_df(folder, [1024, 1000]))
    assert "fov1.csv has 1000 columns" in err and "fov0.csv has 1024" in err


def test_step_one_refuses_files_shorter_than_one_period(folder):
    err, _ = _step_one(_fov_df(folder, [512, 512]))
    assert "512 columns, fewer than the 625 bins" in err


def test_step_one_names_the_separator_when_files_read_as_one_column(folder):
    np.savetxt(folder / "fov0.csv", _padded(3, 1024), delimiter="\t")
    fov_df = pd.DataFrame({"image_name": ["fov0"], "NADH_Decay": [str(folder / "fov0.csv")]})
    err, _ = _step_one(fov_df)
    assert "read as one column" in err and "commas" in err


def test_step_one_refuses_an_irf_of_another_length(folder):
    fov_df = _fov_df(folder, [1024, 1024])
    irf_path = folder / "irf.csv"
    np.savetxt(irf_path, _padded(1, 625)[0], delimiter=",")  # one period, but not the decays' length
    fov_df["NADH_IRF"] = str(irf_path)
    err, _ = _step_one(fov_df)
    assert "has 625 values, but the decays have 1024 each" in err


def test_step_one_refuses_a_period_of_fewer_than_ten_bins(folder):
    err, _ = _step_one(_fov_df(folder, [1024]), time_bins=4, duration=0.128)
    assert "only 4 bins" in err


def test_readers_keep_one_period_of_the_decays_irf_and_standard(folder):
    _, fov_df = _step_one(_fov_df(folder, [1024, 1024]))
    irf_path = folder / "irf.csv"
    np.savetxt(irf_path, _padded(1, 1024)[0], delimiter=",")
    standard_path = folder / "standard.tif"
    tifffile.imwrite(standard_path, np.ones((4, 4, 1024), dtype=np.float32), photometric="minisblack")
    fov_df["NADH_IRF"] = str(irf_path)
    fov_df["NADH_Fluorescence Lifetime Standard"] = str(standard_path)

    err, curves = file_io.get_decay_curves(fov_df, "Decay (2D)", "NADH", 625, shift=False)
    assert err == "" and len(curves) == 6
    assert {len(curve) for curve in curves.values()} == {625}
    err, irf = file_io.get_irf(fov_df, "NADH", 625)
    assert err == "" and irf.shape == (625,)
    err, (standard, axis) = file_io.get_lifetime_standard(fov_df, "NADH", 625)
    assert err == "" and standard.shape == (4, 4, 625) and axis == 2


def test_readers_refuse_files_whose_length_differs_from_step_one(folder):
    _, fov_df = _step_one(_fov_df(folder, [1024, 1024]))
    np.savetxt(fov_df["NADH_Decay"].iloc[1], _padded(3, 1000), delimiter=",")  # replaced after Step 1
    err, _ = file_io.get_decay_curves(fov_df, "Decay (2D)", "NADH", 625, shift=False)
    assert "fov1.csv has 1000 columns" in err

    irf_path = folder / "irf.csv"
    np.savetxt(irf_path, _padded(1, 625)[0], delimiter=",")  # one period, but not the decays' length
    fov_df["NADH_IRF"] = str(irf_path)
    err, _ = file_io.get_irf(fov_df, "NADH", 625)
    assert "has 625 values, but the decays have 1024 each" in err


def test_readers_refuse_a_standard_holding_one_period_but_not_the_decays_length(folder):
    _, fov_df = _step_one(_fov_df(folder, [1024, 1024]))
    standard_path = folder / "standard.tif"
    tifffile.imwrite(standard_path, np.ones((4, 4, 625), dtype=np.float32), photometric="minisblack")
    fov_df["NADH_Fluorescence Lifetime Standard"] = str(standard_path)
    err, _ = file_io.get_lifetime_standard(fov_df, "NADH", 625)
    assert "has no axis of 1024 values" in err


def test_a_ptu_reference_matches_a_2d_channel_whose_width_is_typed_in_full():
    from src.decay_io import PtuTiming

    reference = PtuTiming(256, 256 * 0.0390625, 0.1)  # 100 MHz, 39.0625 ps
    for width, error in [(39.0625, ""), (39.063, "time bins mismatch")]:
        bins, duration = decay_2d_time_axis(0.1, width)
        row = pd.Series({"time_bins": bins, "duration": duration, "laser_rate": 0.1})
        message = file_io._validate_reference_timing(reference, row, bins, "IRF")
        assert (error in message) if error else message == ""


def _inputs(extractors):
    import streamlit as st

    from src.widgets.metadata_widgets import lifetime_data_config_widget

    st.session_state["returned"] = lifetime_data_config_widget({"ch1": extractors}, "Decay (2D)")


@pytest.mark.parametrize("extractors", [["Lifetime fit"], ["Lifetime fit free"]])
def test_step_one_keeps_the_full_width_and_returns_the_rate_only_for_fit_free(isolated_config_paths, extractors):
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_function(_inputs, args=(extractors,)).run()
    width = app.number_input(key="2D_decay_bin_width")
    assert width.proto.format == "%g"  # every stored digit shows
    width.set_value(48.828125)
    app.number_input(key="2D_decay_laser_rate_mhz").set_value(80.0).run()
    duration, time_bins, rate = app.session_state["returned"]
    assert (time_bins, duration) == (256, pytest.approx(12.5))
    assert rate == (pytest.approx(0.08) if "Lifetime fit free" in extractors else None)
