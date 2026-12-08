"""QPI through folder preparation, calibration, and automatic feature export.

Synthetic data only: PTU decays on a 2x3 grid stand in for FLIM, 64x64 wavefront TIFFs for
QPI. The real fixture is exercised by test_qpi_fixture_acceptance.py.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tifffile
from qpi_fixtures import (
    CELL1_MASS_PG,
    CONSTANTS,
    FLIM_INPUT,
    QPI_INPUT,
    flim_channel,
    qpi_channel,
    qpi_metadata_rows,
    write_config,
    write_flim_fov,
    write_irf,
    write_qpi_fov,
)
from streamlit.testing.v1 import AppTest
from test_data_extraction_real_dataset import (
    _button,
    _refresh_after_rerun,
)
from test_ptu_references import write_reference

from src.file_io import load_image
from src.fov_extraction import corrected_qpi_image, extract_intensity_features, fov_extraction
from src.metadata import background_columns, pending_calibration, prepare_extraction
from src.qpi import DEFAULT_BACKGROUND
from src.widgets import metadata_widgets as mw

PAGE = str(Path(__file__).resolve().parents[1] / "pages" / "data_extraction.py")


def _open_step1(folder):
    app = AppTest.from_file(PAGE).run(timeout=60)
    assert not app.exception, [e.value for e in app.exception]
    app.text_input(key="fov_metadata_folder_path").set_value(str(folder)).run(timeout=60)
    assert not app.exception, [e.value for e in app.exception]
    return app


def _export_metadata(app):
    app.button(key="prepare_extraction_button").click().run(timeout=60)
    assert not app.exception, [e.value for e in app.exception]
    _refresh_after_rerun(app)
    return pd.read_csv(app.session_state["prepared_extraction"].metadata_path)


# ---- Folder preparation: grids are compared per modality --------------------------

def test_step1_accepts_flim_and_qpi_channels_on_different_grids(tmp_path, monkeypatch):
    folder = tmp_path / "data"
    folder.mkdir()
    write_irf(folder)
    for name in ("fov1", "fov2"):
        write_flim_fov(folder, name, grid=(2, 3))
        write_qpi_fov(folder, name, shape=(64, 64))
    write_config(tmp_path, monkeypatch, [flim_channel("ch1"), qpi_channel("QPI")])
    app = _open_step1(folder)
    assert not app.error, [e.value for e in app.error]
    assert not [s for s in app.selectbox if (s.key or "").endswith("_channel_selectbox")]   # one detector, a 2D image
    rows = _export_metadata(app)
    assert rows["image_name"].tolist() == ["fov1", "fov2"]
    assert rows["fov_dimensions"].tolist() == ["(2, 3)", "(2, 3)"]
    assert rows["fov_dimensions_QPI"].tolist() == ["(64, 64)", "(64, 64)"]
    assert rows["QPI_imaging_modality"].eq("QPI").all()
    assert rows["QPI_input_type"].eq(QPI_INPUT).all()
    assert rows["QPI_pixel_size_um"].eq(0.275).all()
    assert rows["QPI_opd_unit"].eq("m").all()
    assert rows["QPI_alpha_um3_per_pg"].eq(0.181818).all()
    assert rows["QPI_Dry-mass statistics"].all() and rows["QPI_Spatial texture"].all()
    assert rows[f"QPI_{QPI_INPUT}"].str.endswith("_WaveFront.tiff").all()
    assert not [c for c in rows if c.startswith("QPI_bg_")]        # no recipe before Step 2


def test_step1_rejects_two_qpi_channels_on_different_grids(tmp_path, monkeypatch):
    folder = tmp_path / "data"
    folder.mkdir()
    for name in ("fov1", "fov2"):
        write_qpi_fov(folder, name, shape=(64, 64))
        write_qpi_fov(folder, name, shape=(48, 48), image_suffix="_Phase.tiff", mask_suffix="_Phase_cellpose.tiff")
    write_config(tmp_path, monkeypatch, [
        qpi_channel("QPI"), qpi_channel("Phase", image_suffix="_Phase.tiff", mask_suffix="_Phase_cellpose.tiff")])
    app = _open_step1(folder)
    errors = [e.value for e in app.error]
    assert any("QPI channels" in e and "Phase (48, 48)" in e and "QPI (64, 64)" in e for e in errors), errors


def test_step1_rejects_two_flim_channels_on_different_grids(tmp_path, monkeypatch):
    folder = tmp_path / "data"
    folder.mkdir()
    write_irf(folder)
    for name in ("fov1", "fov2"):
        write_flim_fov(folder, name, grid=(2, 3), decay_suffix="a.ptu", mask_suffix="a_mask.tif")
        write_flim_fov(folder, name, grid=(2, 4), decay_suffix="b.ptu", mask_suffix="b_mask.tif")
    write_config(tmp_path, monkeypatch, [
        flim_channel("A", decay_suffix="a.ptu", mask_suffix="a_mask.tif"),
        flim_channel("B", decay_suffix="b.ptu", mask_suffix="b_mask.tif")])
    app = _open_step1(folder)
    errors = [e.value for e in app.error]
    assert any("FLIM channels" in e and "A (2, 3)" in e and "B (2, 4)" in e for e in errors), errors


def test_check_raw_intensity_data_reads_the_named_image_column(tmp_path):
    wavefront, mask_path, _ = write_qpi_fov(tmp_path, "fov1")
    fov_df = pd.DataFrame({"image_name": ["fov1"], f"QPI_{QPI_INPUT}": [str(wavefront)], "QPI_Mask": [str(mask_path)]})
    mw._scan_intensity_images.clear()
    err, (dims, planes, previews) = mw.check_raw_intensity_data(fov_df, "QPI", image_file_type=QPI_INPUT)
    assert err == "" and dims == (64, 64) and planes == [-1] and previews is None      # a 2D image: nothing to pick
    err, _ = mw.check_raw_intensity_data(fov_df, "QPI")          # the default column is the intensity one
    assert "Intensity (2D) image path not found" in err


def _write_bad_masks(folder, mask):
    """Masks every modality refuses, keyed by the start of the error each one gets."""
    paths = {name: folder / f"{name}_mask.tiff" for name in ("binary", "float", "negative")}
    tifffile.imwrite(paths["binary"], mask > 0)
    tifffile.imwrite(paths["float"], mask.astype(np.float32) + 0.5)       # whole-number floats are cast instead
    tifffile.imwrite(paths["negative"], np.where(mask == 2, -2, mask.astype(np.int32)))
    return {
        f"Error: Mask image {paths['binary']} is 1-bit black and white": paths["binary"],
        f"Error: Mask image {paths['float']} holds float32 values that are not whole numbers": paths["float"],
        f"Error: Mask image {paths['negative']} has negative labels": paths["negative"],
    }


def test_a_whole_number_float_mask_reads_as_its_integer_labels(tmp_path):
    wavefront, mask_path, mask = write_qpi_fov(tmp_path, "fov1")
    image = tmp_path / "intensity.tiff"                                     # Intensity images are never negative
    tifffile.imwrite(image, tifffile.imread(wavefront) - tifffile.imread(wavefront).min())
    float_mask = tmp_path / "float_mask.tiff"
    tifffile.imwrite(float_mask, mask.astype(np.float32))
    fov_df = pd.DataFrame({"image_name": ["fov1"], "ch1_Intensity (2D)": [str(image)], "ch1_Mask": [str(float_mask)]})
    err, _ = mw.check_raw_intensity_data(fov_df, "ch1")
    assert err == ""                                                        # Step 1 accepts it
    features = {}
    for path in (mask_path, float_mask):                                    # and extraction reads it as the uint16 labels
        row = pd.Series({"image_name": "fov1", "ch1_Intensity (2D)": str(image), "ch1_Mask": str(path)})
        err, dfs = extract_intensity_features(row, "ch1", "image_name", "Intensity (2D)", ["Intensity morphology", "Intensity texture"], [])
        assert err == "", err
        features[path] = pd.concat(dfs, axis=1)
    assert list(features[float_mask].index) == ["fov1_1", "fov1_2"]
    pd.testing.assert_frame_equal(features[float_mask], features[mask_path])


@pytest.mark.parametrize("input_type", [FLIM_INPUT, "Decay (3/4D) pixel-prefitted"])
def test_every_flim_mask_meets_the_image_channels_mask_rule(tmp_path, input_type):
    # A prefitted fit-only channel reads no decay in Step 1, so only the mask check sees its mask.
    write_flim_fov(tmp_path, "fov1", grid=(2, 3))
    mask = np.zeros((2, 3), dtype=np.uint16)
    mask[0, :2], mask[1, 2] = 1, 2
    transposed = tmp_path / "transposed_mask.tiff"
    tifffile.imwrite(transposed, np.ones((3, 2), dtype=np.uint16))
    cases = _write_bad_masks(tmp_path, mask)
    if input_type == FLIM_INPUT:      # only a decay channel has data whose size Step 1 knows
        cases[f"Error: decay file {tmp_path / 'fov1.ptu'} and mask image {transposed} have different shapes: (2, 3) != (3, 2)"] = transposed
    extractors = ["Lifetime fit free"] if input_type == FLIM_INPUT else ["Lifetime fit"]
    for expected, mask_path in cases.items():
        fov_df = pd.DataFrame({"image_name": ["fov1"], "ch1_Decay": [str(tmp_path / "fov1.ptu")], "ch1_Mask": [str(mask_path)]})
        err, result = mw.check_assign_channel_widget(fov_df, {"ch1": "ch1"}, input_type, {"ch1": "FLIM"}, {"ch1": extractors})
        assert err.startswith(expected) and result is None, err


@pytest.mark.parametrize(("image_file_type", "label"), [("Intensity (2D)", "Intensity"), (QPI_INPUT, "QPI")])
def test_check_raw_intensity_data_errors_name_the_image_kind(tmp_path, image_file_type, label):
    wavefront, mask_path, mask = write_qpi_fov(tmp_path, "fov1")
    stack, short_mask, absent = tmp_path / "stack.tiff", tmp_path / "short_mask.tiff", tmp_path / "absent.tiff"
    tifffile.imwrite(stack, np.stack([mask, mask]), imagej=True, metadata={"axes": "ZYX"})
    tifffile.imwrite(short_mask, mask[:-1])
    complex_image = tmp_path / "complex.tiff"
    tifffile.imwrite(complex_image, mask.astype(np.complex64))
    binary_image = tmp_path / "binary.tiff"
    tifffile.imwrite(binary_image, mask > 0)          # 1-bit, as thresholded masks are saved; it once crashed granularity
    zero_one = tmp_path / "zero_one.tiff"
    tifffile.imwrite(zero_one, (mask > 0).astype(np.uint16))      # the same mask saved as 16-bit, as in Lauren's FITC files
    image = tmp_path / "image.tiff"
    tifffile.imwrite(image, mask.astype(np.float32) + 1)          # valid for both kinds: positive, more than two values
    bad_masks = _write_bad_masks(tmp_path, mask)
    cases = {
        **{prefix: (image, path) for prefix, path in bad_masks.items()},
        f"Error: {label} image {zero_one} holds no values other than 0 and 1": (zero_one, mask_path),
        f"Error: {label} image {stack} has extra axes besides Y and X: depth (Z×2)": (stack, mask_path),
        f"Error: {label} image {complex_image} holds complex numbers. Save a real-valued image.": (complex_image, mask_path),
        f"Error: {label} image {binary_image} is 1-bit black and white": (binary_image, mask_path),
        f"Error: {label} image {image} and mask image {short_mask} have different shapes": (image, short_mask),
        f"Error reading {label} image: {absent}": (absent, mask_path),
    }
    if label == "Intensity":      # QPI path differences are signed; the wavefront's are, and QPI accepts it above
        cases[f"Error: Intensity image {wavefront} has negative values (lowest -"] = (wavefront, mask_path)
    for expected, (image, mask_file) in cases.items():
        fov_df = pd.DataFrame({"image_name": ["fov1"], f"ch1_{image_file_type}": [str(image)], "ch1_Mask": [str(mask_file)]})
        mw._scan_intensity_images.clear()
        err, dims = mw.check_raw_intensity_data(fov_df, "ch1", image_file_type=image_file_type)
        assert err.startswith(expected) and dims is None, err


PLANES = np.stack([np.full((8, 9), k + 1, dtype=np.uint8) for k in range(3)])     # plane k holds k + 1


@pytest.mark.parametrize(("data", "kwargs"), [
    (PLANES, {"imagej": True, "metadata": {"axes": "CYX"}}),
    (np.moveaxis(PLANES, 0, -1), {"photometric": "rgb"}),          # interleaved RGB: YXS
    (PLANES, {"photometric": "minisblack"}),                       # no axis labels: QYX
], ids=["CYX", "YXS", "QYX"])
def test_an_image_stack_reads_and_scans_one_plane(tmp_path, data, kwargs):
    image, mask, empty, flat, single = (tmp_path / f"{name}.tif" for name in ("stack", "mask", "empty", "flat", "single"))
    tifffile.imwrite(image, data, **kwargs)
    tifffile.imwrite(mask, np.ones((8, 9), dtype=np.uint16))
    for plane in range(3):
        assert np.all(load_image(image, plane) == plane + 1)
    np.testing.assert_array_equal(load_image(image), tifffile.imread(image))      # -1: the whole file, as before
    with pytest.raises(ValueError, match="has no plane 4"):
        load_image(image, 3)

    def check(*images):
        mw._scan_intensity_images.clear()
        return mw.check_raw_intensity_data(pd.DataFrame({
            "image_name": [f"fov{i + 1}" for i in range(len(images))],
            "ch1_Intensity (2D)": [str(path) for path in images], "ch1_Mask": [str(mask)] * len(images)}), "ch1")

    err, (dims, planes, previews) = check(image)
    assert (err, dims, planes) == ("", (8, 9), [0, 1, 2]) and [p.max() for p in previews] == [1, 2, 3]
    tifffile.imwrite(empty, 0 * data, **kwargs)                    # a FOV with no signal in any plane, as for decays
    assert check(image, empty)[0] == "1 field(s) of view have entirely zero Intensity images (empty.tif). Please check the data."
    tifffile.imwrite(flat, PLANES[0])                              # one pick serves every FOV, so plane counts must match
    assert check(image, flat)[0].startswith("Inconsistent fov dimensions found for channel ch1")
    tifffile.imwrite(single, PLANES[:1])                           # shaped metadata keeps the size-1 axis: QYX
    assert all(check(*fovs)[0].startswith("Inconsistent fov dimensions found for channel ch1")   # its pick is 0, a 2D image's -1
               for fovs in ((flat, single), (single, flat)))


def test_intensity_texture_reads_the_picked_plane(tmp_path):
    _, mask_path, mask = write_qpi_fov(tmp_path, "fov1")
    image = tmp_path / "stack.tif"
    plane = np.where(mask > 0, 10, 1).astype(np.uint16)
    tifffile.imwrite(image, np.stack([plane, 3 * plane]), imagej=True, metadata={"axes": "CYX"})
    rows = pd.DataFrame([{"image_name": "fov1", "red_Intensity (2D)": str(image), "red_Mask": str(mask_path), "red_channel": 1}])
    texture = {"input_type": "Intensity (2D)", "imaging_modality": "Intensity-only", "selected_feature_extractors": ["Intensity texture"]}
    err, info = prepare_extraction(rows, {"red": texture}, fov_name_col="image_name", unique_cell_id_col="cell_id")
    assert err == "", err
    fov_extraction.clear()
    err, features = fov_extraction(rows.iloc[0], info)
    assert err == "" and features.loc["fov1_1", "Intensity texture_red: intensity_sum"] == 3 * 10 * 256    # cell 1: 16 x 16


def test_step1_picks_one_qpi_plane_for_calibration_and_extraction(tmp_path, monkeypatch):
    folder = tmp_path / "data"
    folder.mkdir()
    for name, (lit3, lit4) in (("fov1", (1, 0)), ("fov2", (0, 1))):
        wavefront, _, _ = write_qpi_fov(folder, name)
        image = tifffile.imread(wavefront)
        # Planes 3 and 4 have signal in one FOV each, so both are offered whichever FOV Step 1
        # reads first; plane 5 is empty in both, so it is not.
        planes = [2 * image, image, lit3 * image, lit4 * image, 0 * image]
        tifffile.imwrite(wavefront, np.stack(planes), imagej=True, metadata={"axes": "CYX"})
    write_config(tmp_path, monkeypatch, [qpi_channel("QPI")])
    app = _open_step1(folder)
    picker = app.selectbox(key="QPI_channel_selectbox")
    assert (picker.label, list(picker.options)) == ("Select the channel for QPI image", ["1", "2", "3", "4"])
    assert [image.proto.imgs[0].caption for image in app.get("image")] == ["ch 1 \u2705", "ch 2", "ch 3", "ch 4"]   # no photon totals
    picker.set_value(2).run(timeout=60)
    assert _export_metadata(app)["QPI_channel"].eq(1).all()
    # Step 2 previews plane 2, the 2D fixture itself: its background near -40 nm and its cells 200 nm
    # above it set the pictures' default range (plane 1 holds twice the values).
    half = next(s for s in app.slider if s.label == "Colour range (± nm)").value
    assert 50 < half < 90                                                       # the background's reach; plane 1 doubles it
    _button(app, "Confirm calibration for each channel").click().run(timeout=120)
    _refresh_after_rerun(app)
    _button(app, "Start extraction").click().run(timeout=300)
    _refresh_after_rerun(app)
    assert not app.error, [e.value for e in app.error]
    features = pd.read_csv(next(folder.glob("single_cell_features_*.csv")), index_col=0)
    assert features.loc["fov1_1", "Dry-mass statistics_QPI: dry_mass_pg"] == pytest.approx(CELL1_MASS_PG, rel=0.02)


def test_flim_detector_picker_keeps_its_label_and_photon_captions(tmp_path, monkeypatch):
    folder = tmp_path / "data"
    folder.mkdir()
    write_irf(folder)
    for name in ("fov1", "fov2"):
        data = np.zeros((1, 2, 3, 3, 32), dtype=np.uint16)          # (T, Y, X, detector, bins)
        for detector in range(3):
            data[0, :, :, detector, 4 + detector] = detector + 1   # detector d: d + 1 photons per pixel
        write_reference(folder / f"{name}.ptu", data)
        tifffile.imwrite(folder / f"{name}_mask.tif", np.ones((2, 3), dtype=np.uint8))
    write_config(tmp_path, monkeypatch, [flim_channel("ch1")])
    app = _open_step1(folder)
    picker = app.selectbox(key="ch1_channel_selectbox")
    assert (picker.label, list(picker.options)) == ("Select the channel for ch1 decay", ["1", "2", "3"])
    assert [image.proto.imgs[0].caption for image in app.get("image")] == [
        "ch 1 \u2705 \u2014 6 photons", "ch 2 \u2014 12 photons", "ch 3 \u2014 18 photons"]
    picker.set_value(2).run(timeout=60)
    assert _export_metadata(app)["ch1_channel"].eq(1).all()


# ---- pending calibration -----------------------------------------------------

def test_background_columns_and_pending_with_a_flim_channel():
    assert background_columns("QPI") == ["QPI_bg_method", "QPI_bg_degree", "QPI_bg_expand_pct"]
    rows = pd.DataFrame({"image_name": ["fov1"]})
    settings = {"channels_shift": {"ch1": "fit free"}, "channels_background": ["QPI"], "QPI": {}}
    assert pending_calibration(rows, settings) == (["ch1"], ["QPI"])
    rows["ch1_shift"] = 0.0
    assert pending_calibration(rows, settings) == ([], ["QPI"])
    for col in background_columns("QPI"):
        rows[col] = DEFAULT_BACKGROUND[col.removeprefix("QPI_bg_")]
    # Output columns alone cannot replace the explicit session decision.
    assert pending_calibration(rows, settings) == ([], ["QPI"])
    settings["QPI"]["background"] = dict(DEFAULT_BACKGROUND)
    assert pending_calibration(rows, settings) == ([], [])
    rows = rows.drop(columns=["QPI_bg_expand_pct"])
    assert pending_calibration(rows, settings) == ([], ["QPI"])


# ---- extraction --------------------------------------------------------------

def _extraction_inputs(tmp_path, monkeypatch, names=("fov1",), recipe=DEFAULT_BACKGROUND, extractors=None):
    folder = tmp_path / "data"
    folder.mkdir(exist_ok=True)
    for name in names:
        write_qpi_fov(folder, name)
    extractors = extractors or ["Intensity morphology", "Dry-mass statistics", "Spatial texture"]
    rows = qpi_metadata_rows(folder, list(names), recipe=recipe, extractors=extractors)
    err, info = prepare_extraction(
        rows, {"QPI": {"input_type": QPI_INPUT, "imaging_modality": "QPI",
                       "selected_feature_extractors": extractors, "qpi": dict(CONSTANTS)}},
        fov_name_col="image_name", unique_cell_id_col="cell_id",
    )
    if not err and recipe is not None:
        info["QPI"]["background"] = dict(recipe)
    assert err == "", err
    from src import fov_extraction as fe
    fe.fov_extraction.clear()
    fe.corrected_qpi_image.clear()
    fe.qpi_fov_diagnostics.clear()
    return folder, rows, info


def test_extraction_emits_all_three_qpi_groups(tmp_path, monkeypatch):
    _, rows, info = _extraction_inputs(tmp_path, monkeypatch)
    err, features = fov_extraction(rows.iloc[0], info)
    assert err == "", err
    assert features.index.tolist() == ["fov1_1", "fov1_2"]
    assert features.index.name == "cell_id"
    dry = [c for c in features if c.startswith("Dry-mass statistics_QPI: ")]
    texture = [c for c in features if c.startswith("Spatial texture_QPI: ")]
    morph = [c for c in features if c.startswith("Intensity morphology_QPI: ")]
    assert (len(dry), len(texture), len(morph)) == (7, 3, 7)
    assert {"QPI_centroid_x", "QPI_centroid_y", "image_name"} <= set(features)
    assert features.loc["fov1_1", "Intensity morphology_QPI: area"] == 256
    assert features.loc["fov1_1", "Dry-mass statistics_QPI: dry_mass_pg"] == pytest.approx(CELL1_MASS_PG, rel=0.02)
    # 200 nm of OPD over one pixel: 0.2 um / 0.181818 um^3/pg = 1.1 pg/um^2
    assert features.loc["fov1_1", "Dry-mass statistics_QPI: mass_density_pg_per_um2"] == pytest.approx(0.2 / 0.181818, rel=0.02)
    assert features["Dry-mass statistics_QPI: dry_mass_evenness"].between(0.99, 1.0).all()
    # The diagnostics wrapper sees the same correction: the -40 nm plane is gone afterwards.
    from src.fov_extraction import qpi_fov_diagnostics
    err, diag = qpi_fov_diagnostics(rows.iloc[0]["QPI_QPI (2D)"], rows.iloc[0]["QPI_Mask"], "m",
                                    "polynomial", 4, 15.0)
    assert err == "", err
    assert abs(diag["strip_percentiles_nm"][2]) < 1.0


def test_extraction_without_a_recipe_fails_the_fov(tmp_path, monkeypatch):
    _, rows, info = _extraction_inputs(tmp_path, monkeypatch, recipe=None)
    err, features = fov_extraction(rows.iloc[0], info)
    assert "Background correction settings for QPI are missing" in err
    assert features.empty


def _with_intensity_channel(folder, rows, info, extractors):
    """Add an Intensity-only channel over the wavefront that shares the QPI mask."""
    row = rows.iloc[0].copy()
    row["red_Intensity (2D)"] = str(folder / "fov1_WaveFront.tiff")
    row["red_Mask"] = row["QPI_Mask"]
    row["red_input_type"] = "Intensity (2D)"
    row["red_imaging_modality"] = "Intensity-only"
    info = dict(info)
    info["channel_names"] = ["QPI", "red"]
    info["red"] = {"input_type": "Intensity (2D)", "imaging_modality": "Intensity-only",
                   "selected_feature_extractors": list(extractors), "input_suffixes": {}}
    return row, info


@pytest.mark.parametrize("step", ["get_intensity_morphology_features", "get_intensity_texture_features", "get_qpi_features"])
def test_a_failing_channel_step_fails_the_fov(tmp_path, monkeypatch, step):
    folder, rows, info = _extraction_inputs(tmp_path, monkeypatch)
    row, info = _with_intensity_channel(folder, rows, info, ["Intensity morphology", "Intensity texture"])
    monkeypatch.setattr(f"src.fov_extraction.{step}", lambda *a, **k: ("Error: boom", pd.DataFrame()))
    err, features = fov_extraction(row, info)
    assert err == "Error: boom"
    assert features.empty


def test_an_unreadable_mask_fails_the_fov_by_name(tmp_path, monkeypatch):
    _, rows, info = _extraction_inputs(tmp_path, monkeypatch)
    _failing_once(monkeypatch, "_cellpose")
    err, features = fov_extraction(rows.iloc[0], info)
    assert "mask" in err and "fov1_WaveFront_cellpose.tiff" in err and "Host is down" in err
    assert features.empty


def test_extraction_rejects_an_unknown_modality(tmp_path, monkeypatch):
    _, rows, info = _extraction_inputs(tmp_path, monkeypatch)
    info["QPI"]["imaging_modality"] = "Holography"
    err, features = fov_extraction(rows.iloc[0], info)
    assert "Unknown imaging modality 'Holography'" in err and features.empty


@pytest.mark.parametrize("shared_mask", [True, False])
def test_extraction_dedups_morphology_across_channels_sharing_a_mask(tmp_path, monkeypatch, shared_mask):
    folder, rows, info = _extraction_inputs(tmp_path, monkeypatch)
    # A second, intensity-only channel over the same wavefront file.
    other_mask = folder / "fov1_other_cellpose.tiff"
    tifffile.imwrite(other_mask, tifffile.imread(folder / "fov1_WaveFront_cellpose.tiff"))
    row = rows.iloc[0].copy()
    row["red_Intensity (2D)"] = str(folder / "fov1_WaveFront.tiff")
    row["red_Mask"] = row["QPI_Mask"] if shared_mask else str(other_mask)
    row["red_input_type"] = "Intensity (2D)"
    row["red_imaging_modality"] = "Intensity-only"
    row["red_Intensity morphology"] = True
    info = dict(info)
    info["channel_names"] = ["QPI", "red"]
    info["red"] = {"input_type": "Intensity (2D)", "imaging_modality": "Intensity-only",
                   "selected_feature_extractors": ["Intensity morphology"], "input_suffixes": {}}
    err, features = fov_extraction(row, info)
    assert err == "", err
    red_morph = [c for c in features if c.startswith("Intensity morphology_red: ")]
    assert len(red_morph) == (0 if shared_mask else 7)
    assert len([c for c in features if c.startswith("Intensity morphology_QPI: ")]) == 7


def _move_cell_pixels(folder, delta_um):
    """Rewrite fov1's wavefront with only its cell pixels moved (the fit removes a whole-image offset)."""
    wavefront = folder / "fov1_WaveFront.tiff"
    image = tifffile.imread(wavefront).astype(np.float64)
    mask = tifffile.imread(folder / "fov1_WaveFront_cellpose.tiff")
    image[mask > 0] += delta_um * 1e-6
    tifffile.imwrite(wavefront, image.astype(np.float32))


def test_an_overwritten_image_is_re_extracted_without_a_rescan(tmp_path, monkeypatch):
    folder, rows, info = _extraction_inputs(tmp_path, monkeypatch)
    err, before = fov_extraction(rows.iloc[0], info)
    assert err == "", err
    _move_cell_pixels(folder, 0.1)                           # 200 nm -> 300 nm cells
    err, fresh = fov_extraction(rows.iloc[0], info)          # nothing cleared, no rescan
    assert err == "", err
    col = "Dry-mass statistics_QPI: dry_mass_pg"
    assert (fresh[col] / before[col]).gt(1.3).all()


def test_an_overwritten_mask_is_re_extracted_without_a_rescan(tmp_path, monkeypatch):
    folder, rows, info = _extraction_inputs(tmp_path, monkeypatch)
    err, before = fov_extraction(rows.iloc[0], info)
    assert err == "", err
    assert before.index.tolist() == ["fov1_1", "fov1_2"]
    mask_path = folder / "fov1_WaveFront_cellpose.tiff"
    mask = tifffile.imread(mask_path)
    mask[mask == 2] = 0                                      # cell 2 segmented away
    tifffile.imwrite(mask_path, mask)
    err, fresh = fov_extraction(rows.iloc[0], info)
    assert err == "", err
    assert fresh.index.tolist() == ["fov1_1"]


def test_the_calibration_preview_follows_an_overwritten_image(tmp_path, monkeypatch):
    folder, rows, _ = _extraction_inputs(tmp_path, monkeypatch)
    from src.fov_extraction import qpi_fov_diagnostics
    args = (rows.iloc[0]["QPI_QPI (2D)"], rows.iloc[0]["QPI_Mask"], "m", "polynomial", 4, 15.0)
    err, before = qpi_fov_diagnostics(*args)
    assert err == "", err
    assert before["neg_interior_pct"] < 10
    _move_cell_pixels(folder, -0.5)                          # cells now sit below the background
    err, after = qpi_fov_diagnostics(*args)
    assert err == "", err
    assert after["neg_interior_pct"] > 90


def _failing_once(monkeypatch, path_fragment):
    """Make the first image or mask read of a matching path raise, as a dropped network share would."""
    from src import file_io
    from src import fov_extraction as fe
    real = fe.load_image
    failed = []

    def flaky(path, channel=-1):
        if not failed and path_fragment in str(path):
            failed.append(path)
            raise OSError("Host is down")
        return real(path, channel)

    monkeypatch.setattr(fe, "load_image", flaky)
    monkeypatch.setattr(file_io, "load_image", flaky)      # masks read through file_io.load_mask
    return failed


def test_a_failed_read_is_retried_on_the_next_run(tmp_path, monkeypatch):
    _, rows, info = _extraction_inputs(tmp_path, monkeypatch)
    monkeypatch.setattr("src.fov_extraction.st.error", lambda msg: None)
    failed = _failing_once(monkeypatch, "_cellpose")
    err, _ = fov_extraction(rows.iloc[0], info)
    assert err and failed
    err, features = fov_extraction(rows.iloc[0], info)       # same files, nothing cleared
    assert err == "", err
    assert "Dry-mass statistics_QPI: dry_mass_pg" in features


def test_a_failed_correction_is_retried_on_the_next_run(tmp_path, monkeypatch):
    _, rows, _ = _extraction_inputs(tmp_path, monkeypatch)
    from src.fov_extraction import corrected_qpi_image
    args = (rows.iloc[0]["QPI_QPI (2D)"], rows.iloc[0]["QPI_Mask"], "m", "polynomial", 4, 15.0)
    failed = _failing_once(monkeypatch, "_WaveFront.tiff")
    err, _ = corrected_qpi_image(*args)
    assert "Host is down" in err and failed
    err, result = corrected_qpi_image(*args)
    assert err == "", err
    assert result is not None


# ---- Calibration ------------------------------------------------------------------

def _open_calibration(folder):
    app = _open_step1(folder)
    _export_metadata(app)
    assert not app.exception, [e.value for e in app.exception]
    return app


def _qpi_only_dataset(tmp_path, monkeypatch, names=("fov1", "fov2")):
    folder = tmp_path / "data"
    folder.mkdir()
    for name in names:
        write_qpi_fov(folder, name)
    write_config(tmp_path, monkeypatch, [qpi_channel("QPI")])
    return folder


def test_step2_morphology_only_skips_background_calibration(tmp_path, monkeypatch):
    folder = tmp_path / "data"
    folder.mkdir()
    write_qpi_fov(folder, "fov1")
    extractors = ["Intensity morphology"]
    write_config(tmp_path, monkeypatch, [qpi_channel("QPI", extractors=extractors)])
    app = _open_calibration(folder)
    assert not app.error, [e.value for e in app.error]
    assert not [r for r in app.radio if r.key == "qpi_method_QPI"]
    assert not [t for t in app.text_input if "Foreground" in t.label]             # nothing fits a background, so no foreground mask is asked for
    assert not app.get("plotly_chart")
    assert not app.exception, [e.value for e in app.exception]
    assert not app.error, [e.value for e in app.error]
    assert not set(background_columns("QPI")) & set(app.session_state["prepared_extraction"].metadata_df.columns)
    features = pd.read_csv(next(folder.glob("single_cell_features_*.csv")), index_col=0)
    assert len(features) == 2
    assert features.loc["fov1_1", "Intensity morphology_QPI: area"] == 256
    assert features.loc["fov1_2", "Intensity morphology_QPI: area"] == 400
    assert not any(c.startswith(("Dry-mass statistics_", "Spatial texture_")) for c in features)


def test_step2_invalid_background_pixels_preserve_preview_and_cell_masses(tmp_path, monkeypatch):
    folder = _qpi_only_dataset(tmp_path, monkeypatch, names=("fov1",))
    wavefront = folder / "fov1_WaveFront.tiff"
    image = tifffile.imread(wavefront)
    image[0, :3] = [np.nan, np.inf, -np.inf]
    tifffile.imwrite(wavefront, image)

    app = _open_calibration(folder)
    assert not app.error, [e.value for e in app.error]
    charts = [json.loads(chart.proto.spec) for chart in app.get("plotly_chart")]
    assert np.isfinite(np.asarray(charts[0]["data"][0]["median"], dtype=float)).all()
    assert len(app.get("image")) == 3                                          # the pictures still draw
    _button(app, "Confirm calibration for each channel").click().run(timeout=120)
    _refresh_after_rerun(app)
    _button(app, "Start extraction").click().run(timeout=60)
    _refresh_after_rerun(app)
    assert not app.exception, [e.value for e in app.exception]
    assert not app.error, [e.value for e in app.error]
    features = pd.read_csv(next(folder.glob("single_cell_features_*.csv")), index_col=0)
    masses = features["Dry-mass statistics_QPI: dry_mass_pg"]
    assert len(features) == 2 and np.isfinite(masses).all()
    assert masses.loc["fov1_1"] == pytest.approx(CELL1_MASS_PG, rel=0.02)
    assert masses.loc["fov1_2"] == pytest.approx(CELL1_MASS_PG * 400 / 256, rel=0.02)


def test_step2_qpi_only_corrects_background_and_extracts(tmp_path, monkeypatch):
    folder = _qpi_only_dataset(tmp_path, monkeypatch)
    app = _open_calibration(folder)
    assert not app.error, [e.value for e in app.error]
    assert not [b for b in app.button if b.label in ("Optimize for Shifts", "Calibrate channels", "Correct background")]
    assert not [c for c in app.checkbox if c.label == "Fix the Shift"]           # no FLIM pending
    assert app.session_state["prepared_extraction"].choosing_shift is True                          # QPI-only opens the block without a gate button
    assert app.radio(key="qpi_method_QPI").value == "polynomial"
    assert app.selectbox(key="qpi_degree_QPI").value == 4
    assert app.number_input(key="qpi_expand_QPI").value == 15.0
    assert not [w for w in app.warning if "kept" in w.value]                    # kept fraction is fine on synthetic data
    titles = [json.loads(chart.proto.spec)["layout"]["title"] for chart in app.get("plotly_chart")[:2]]   # the third is the colour bar
    assert "unseen background" in titles[0]["text"] and "Click a dot" in titles[0]["subtitle"]["text"]
    assert "FOV 1" in titles[1]["text"] and titles[1]["subtitle"]["text"].startswith("Mean ")   # the picked FOV's cell masses
    assert not app.get("metric")                                                # fit kept and negative pixels only warn
    # The picked FOV as pictures: what came in, what is subtracted, what is left.
    assert [image.proto.imgs[0].caption for image in app.get("image")] == ["Original", "Background surface", "Corrected"]
    half = next(s for s in app.slider if s.label == "Colour range (± nm)").value   # one range for all three, ± around zero
    assert 50 < half < 90                                                       # 99 % of the background near -40 nm fits inside
    _button(app, "Confirm calibration for each channel").click().run(timeout=120)
    _refresh_after_rerun(app)
    saved = app.session_state["prepared_extraction"].metadata_df
    for col, expected in zip(background_columns("QPI"), ("polynomial", 4, 15.0, 0)):
        assert saved[col].eq(expected).all(), col
    assert [b for b in app.button if b.label == "Start extraction"]
    _button(app, "Go back and correct background").click().run(timeout=120)
    _refresh_after_rerun(app)
    assert not set(background_columns("QPI")) & set(app.session_state["prepared_extraction"].metadata_df.columns)
    assert app.radio(key="qpi_method_QPI").value == "polynomial"                  # the block is open again
    app.radio(key="qpi_method_QPI").set_value("none").run(timeout=120)
    assert not [s for s in app.selectbox if s.key == "qpi_degree_QPI"]           # degree only for polynomial
    assert not app.warning                                                      # "none" reports a kept fraction of 1.0
    # Nothing was subtracted, so there is no surface to show and the original is the corrected image.
    assert [image.proto.imgs[0].caption for image in app.get("image")] == ["Corrected"]
    _button(app, "Confirm calibration for each channel").click().run(timeout=120)
    _refresh_after_rerun(app)
    saved = app.session_state["prepared_extraction"].metadata_df
    assert saved["QPI_bg_method"].eq("none").all() and saved["QPI_bg_degree"].isna().all()
    _button(app, "Start extraction").click().run(timeout=300)
    _refresh_after_rerun(app)
    assert not app.error, [e.value for e in app.error]
    features = pd.read_csv(next((folder).glob("single_cell_features_*.csv")))
    assert len(features) == 4                                                   # 2 FOVs x 2 cells
    assert "Dry-mass statistics_QPI: dry_mass_pg" in features
    assert "Spatial texture_QPI: radial_mass_index" in features
    assert "Intensity morphology_QPI: area" in features
    # "none" leaves the -40 nm plane in place, so the masses come out low but finite.
    assert np.isfinite(features["Dry-mass statistics_QPI: dry_mass_pg"]).all()


@pytest.mark.parametrize("method", ["polynomial", "none"])
def test_recalibration_preserves_nondefault_qpi_controls(tmp_path, monkeypatch, method):
    folder = _qpi_only_dataset(tmp_path, monkeypatch, names=("fov1",))
    app = _open_calibration(folder)
    if method == "none":
        app.radio(key="qpi_method_QPI").set_value(method).run(timeout=120)
    else:
        app.selectbox(key="qpi_degree_QPI").set_value(6)
        app.number_input(key="qpi_expand_QPI").set_value(30.0).run(timeout=120)
    _button(app, "Confirm calibration for each channel").click().run(timeout=120)
    _refresh_after_rerun(app)
    prepared = app.session_state["prepared_extraction"]
    saved = prepared.metadata_path.read_bytes()
    _button(app, "Go back and correct background").click().run(timeout=120)
    _refresh_after_rerun(app)
    assert app.radio(key="qpi_method_QPI").value == method
    if method == "polynomial":
        assert app.selectbox(key="qpi_degree_QPI").value == 6
        assert app.number_input(key="qpi_expand_QPI").value == 30.0
    assert not prepared.can_extract
    assert "background" not in prepared.settings["QPI"]
    assert prepared.metadata_path.read_bytes() == saved


def test_unconfirmed_qpi_controls_survive_switching_steps(tmp_path, monkeypatch):
    folder = _qpi_only_dataset(tmp_path, monkeypatch, names=("fov1",))
    app = _open_calibration(folder)
    app.radio(key="qpi_method_QPI").set_value("inpainting").run(timeout=120)
    app.number_input(key="qpi_expand_QPI").set_value(30.0).run(timeout=120)
    prepared = app.session_state["prepared_extraction"]
    saved = prepared.metadata_path.read_bytes()
    app.radio[0].set_value("**Categorical** (e.g. treatment, day)").run(timeout=120)
    app.radio[0].set_value("**Numerical** (e.g. lifetime, morphology)").run(timeout=120)
    assert not app.exception, [e.value for e in app.exception]
    assert app.radio(key="qpi_method_QPI").value == "inpainting"
    assert app.number_input(key="qpi_expand_QPI").value == 30.0
    assert not prepared.can_extract
    assert "background" not in prepared.settings["QPI"]
    assert prepared.metadata_path.read_bytes() == saved


def test_step2_renders_only_the_pending_channels(tmp_path, monkeypatch):
    """A CSV with the FLIM shift present and no QPI recipe must not rerun any shift fit."""
    folder = tmp_path / "data"
    folder.mkdir()
    write_irf(folder)
    for name in ("fov1", "fov2"):
        write_flim_fov(folder, name)
        write_qpi_fov(folder, name)
    write_config(tmp_path, monkeypatch, [flim_channel("ch1"), qpi_channel("QPI")])
    app = _open_step1(folder)
    _export_metadata(app)
    app.session_state["prepared_extraction"].metadata_df["ch1_shift"] = 0.0

    def _boom(*args, **kwargs):
        raise AssertionError("shift optimization must not run for a calibrated channel")

    monkeypatch.setattr("src.widgets.lifetime_widgets.choose_shift_fit_free", _boom)
    monkeypatch.setattr("src.widgets.lifetime_widgets.choose_shift_fit", _boom)
    app.run(timeout=120)
    assert not app.exception, [e.value for e in app.exception]
    assert not app.error, [e.value for e in app.error]
    assert not [c for c in app.checkbox if c.label == "Fix the Shift"]
    assert not [b for b in app.button if b.label in ("Optimize for Shifts", "Calibrate channels", "Correct background")]
    assert app.session_state["prepared_extraction"].choosing_shift is True                          # opened without a gate button
    assert [r for r in app.radio if r.key == "qpi_method_QPI"]
    assert len(app.get("plotly_chart")) == 3                  # the box plot, the cell masses and the colour bar; no shift plot
    # Titles, axis titles and ticks follow the theme on every chart. AppTest reports
    # no browser theme, so the helper returns the dark colour.
    for chart in app.get("plotly_chart"):
        layout = json.loads(chart.proto.spec)["layout"]
        axes = [key for key in layout if key.startswith(("xaxis", "yaxis"))]
        assert len(axes) >= 2, axes
        for key in axes:
            assert layout[key]["title"]["font"]["color"] == "white", (key, layout[key])
            assert layout[key]["tickfont"]["color"] == "white", (key, layout[key])
        if "title" in layout:
            assert layout["title"]["font"]["color"] == layout["title"]["subtitle"]["font"]["color"] == "white", layout["title"]
    _button(app, "Confirm calibration for each channel").click().run(timeout=120)
    _refresh_after_rerun(app)
    saved = app.session_state["prepared_extraction"].metadata_df
    assert saved["ch1_shift"].eq(0.0).all()                                     # untouched
    assert set(background_columns("QPI")) <= set(saved.columns)
    assert [b for b in app.button if b.label == "Go back and recalibrate"]
    _button(app, "Start extraction").click().run(timeout=300)
    _refresh_after_rerun(app)
    assert not app.error, [e.value for e in app.error]
    features = pd.read_csv(next(folder.glob("single_cell_features_*.csv")))
    assert "Lifetime fit free_ch1: G(1st)" in features
    assert "Dry-mass statistics_QPI: dry_mass_pg" in features


def test_step2_labels_when_both_are_pending(tmp_path, monkeypatch):
    folder = tmp_path / "data"
    folder.mkdir()
    write_irf(folder)
    for name in ("fov1", "fov2"):
        write_flim_fov(folder, name)
        write_qpi_fov(folder, name)
    write_config(tmp_path, monkeypatch, [flim_channel("ch1"), qpi_channel("QPI")])
    app = _open_calibration(folder)
    assert [c for c in app.checkbox if c.label == "Fix the Shift"]
    _button(app, "Calibrate channels").click().run(timeout=300)
    assert not app.exception, [e.value for e in app.exception]
    assert not app.error, [e.value for e in app.error]                          # the fit-free shift on this PTU is known to succeed (test_ptu_reference_workflow)
    assert [r for r in app.radio if r.key == "qpi_method_QPI"]
    assert [b for b in app.button if b.label == "Confirm calibration for each channel"]
    assert len(app.get("plotly_chart")) >= 2                  # the QPI box plot plus the ch1 shift plot
    # Each channel's block sits in its own open expander so a finished channel can be
    # collapsed to make room for the others; the single Confirm stays outside them.
    settings = next(e for e in app.expander if e.label == "Metadata settings")
    nested = {e.label for e in settings.get("expander")}
    blocks = {e.label: e for e in app.expander if e.label != settings.label and e.label not in nested}
    assert set(blocks) == {"ch1: shift calibration", "QPI: background correction"}
    assert all(e.proto.expanded for e in blocks.values())
    assert [r for r in blocks["QPI: background correction"].radio if r.key == "qpi_method_QPI"]
    assert blocks["ch1: shift calibration"].get("plotly_chart")
    assert not [b for e in blocks.values() for b in e.button if b.label == "Confirm calibration for each channel"]
    assert not [m for m in app.markdown if m.value == "**QPI**: background correction"]     # the label replaces the heading


def test_step2_keeps_a_channel_pending_when_its_image_cannot_be_read(tmp_path, monkeypatch):
    """An unreadable wavefront shows an error; Confirm then writes no recipe and the block stays open."""
    folder = _qpi_only_dataset(tmp_path, monkeypatch)
    app = _open_calibration(folder)
    (folder / "fov2_WaveFront.tiff").write_bytes(b"not a tiff")
    mw.clear_folder_scan_caches()
    app.run(timeout=120)
    assert any("fov2_WaveFront.tiff" in e.value for e in app.error), [e.value for e in app.error]
    _button(app, "Confirm calibration for each channel").click().run(timeout=120)
    _refresh_after_rerun(app)
    assert not set(background_columns("QPI")) & set(app.session_state["prepared_extraction"].metadata_df.columns)
    assert app.session_state["prepared_extraction"].choosing_shift is True                          # still pending, block reopened
    assert not [b for b in app.button if b.label == "Start extraction"]
    assert any("fov2_WaveFront.tiff" in e.value for e in app.error)


def test_opd_picture_keeps_zero_white_and_survives_invalid_pixels():
    from matplotlib.colors import Normalize

    from src.widgets.qpi_widgets import _opd_picture

    image = np.array([[-10.0, 0.0, 40.0], [np.nan, np.inf, 5.0]])
    rgba = _opd_picture(image, Normalize(-20.0, 20.0))                          # the page's range is balanced around zero
    assert rgba.dtype == np.uint8 and rgba.shape == (2, 3, 4)
    assert rgba[0, 1, :3].min() > 240 and rgba[1, 0, 3] == 0                    # zero is white, NaN transparent
    assert rgba[0, 0, 2] > rgba[0, 0, 0] and rgba[0, 2, 0] > rgba[0, 2, 2]      # negative blue, positive red
    assert (rgba[1, 1] == rgba[0, 2]).all()                                     # above the range takes the end colour


# ---- foreground mask: the background is what lies outside it -----------------

_FOREGROUND_KEY = "QPI_QPI (2D)_Foreground mask_suffix"
_FALLBACK_NOTE = "No foreground mask was given"


def _dataset_with_foreground(tmp_path, monkeypatch, foreground_shape=None):
    """One FOV with a third, unsegmented cell; its 1-bit foreground mask covers all three."""
    folder = tmp_path / "data"
    folder.mkdir()
    wavefront, _, mask = write_qpi_fov(folder, "fov1")
    unmasked = np.zeros(mask.shape, dtype=bool)
    unmasked[44:60, 4:20] = True
    image = tifffile.imread(wavefront)
    image[unmasked] += 150e-9
    tifffile.imwrite(wavefront, image)
    foreground = unmasked | (mask > 0)
    tifffile.imwrite(folder / "fov1_foreground.tiff", foreground if foreground_shape is None else np.ones(foreground_shape, dtype=bool))
    write_config(tmp_path, monkeypatch, [qpi_channel("QPI", foreground_suffix="_foreground.tiff")])
    return folder, foreground


def test_step2_foreground_mask_sets_the_background(tmp_path, monkeypatch):
    folder, foreground = _dataset_with_foreground(tmp_path, monkeypatch)
    app = _open_calibration(folder)
    assert not app.error, [e.value for e in app.error]
    assert app.text_input(key=_FOREGROUND_KEY).label == "Foreground mask (optional)"
    metadata = app.session_state["prepared_extraction"].metadata_df
    assert metadata["QPI_Foreground mask"].tolist() == [str(folder / "fov1_foreground.tiff")]
    assert not [c for c in app.caption if _FALLBACK_NOTE in c.value]
    row = metadata.iloc[0]
    recipe = ("m", "polynomial", 4, 0.0, -1)
    _, (_, _, exclusion, _, _) = corrected_qpi_image(row["QPI_QPI (2D)"], row["QPI_Mask"], *recipe, row["QPI_Foreground mask"])
    assert np.array_equal(exclusion, foreground)                                # the 1-bit file is read, and its outside is the background
    _, (_, _, from_cells, _, _) = corrected_qpi_image(row["QPI_QPI (2D)"], row["QPI_Mask"], *recipe)
    assert from_cells.sum() < foreground.sum()                                  # the cell mask alone leaves the third cell in it
    _button(app, "Confirm calibration for each channel").click().run(timeout=120)
    _refresh_after_rerun(app)
    _button(app, "Start extraction").click().run(timeout=60)
    _refresh_after_rerun(app)
    assert not app.exception, [e.value for e in app.exception]
    assert not app.error, [e.value for e in app.error]
    features = pd.read_csv(next(folder.glob("single_cell_features_*.csv")), index_col=0)
    assert features.loc["fov1_1", "Dry-mass statistics_QPI: dry_mass_pg"] == pytest.approx(CELL1_MASS_PG, rel=0.02)


def test_step2_empty_foreground_suffix_falls_back_to_the_cell_mask(tmp_path, monkeypatch):
    folder = tmp_path / "data"
    folder.mkdir()
    write_qpi_fov(folder, "fov1")
    write_config(tmp_path, monkeypatch, [qpi_channel("QPI", foreground_suffix="")])
    app = _open_calibration(folder)
    assert not app.error, [e.value for e in app.error]
    assert app.text_input(key=_FOREGROUND_KEY).value == ""                      # offered, and allowed to stay empty
    assert "QPI_Foreground mask" not in app.session_state["prepared_extraction"].metadata_df.columns
    assert [c for c in app.caption if _FALLBACK_NOTE in c.value]                # the block says where the background came from


def test_step2_foreground_mask_of_another_size_is_refused(tmp_path, monkeypatch):
    folder, _ = _dataset_with_foreground(tmp_path, monkeypatch, foreground_shape=(32, 32))
    app = _open_calibration(folder)
    assert any("foreground mask has shape (32, 32)" in e.value for e in app.error), [e.value for e in app.error]
    assert not [b for b in app.button if b.label == "Start extraction"]
