"""Step 1 answers its image and mask checks from a TIFF's header and a few rows where those settle
them, 8 files at a time, instead of reading every pixel: 3 GB of whole-file reads took minutes on
the lab share. The verdicts are those of a whole read."""
import time

import numpy as np
import pandas as pd
import pytest
import tifffile

from src import file_io
from src.file_io import MaskError, load_mask, peek_image, read_mask_shape
from src.widgets import metadata_widgets as mw

PIXELS = np.arange(64 * 16, dtype=np.uint16).reshape(64, 16)       # row r holds 16r .. 16r + 15
IMAGE = np.full((64, 16), 300, dtype=np.uint16)                    # a measured image: no 0 or 1 anywhere
ZERO_ONE = (np.indices(IMAGE.shape).sum(axis=0) % 2).astype(np.uint16)      # a thresholded mask saved as 16-bit


@pytest.mark.parametrize(("pixels", "kwargs", "axes"), [
    (PIXELS, {}, "YX"),
    (PIXELS, {"byteorder": ">"}, "YX"),                                  # ImageJ's byte order
    (PIXELS.astype(np.float32) - 500, {}, "YX"),
    (np.stack([PIXELS, PIXELS + 1, PIXELS + 2]), {"metadata": {"axes": "CYX"}, "photometric": "minisblack"}, "CYX"),
    (np.stack([PIXELS, PIXELS + 1, PIXELS + 2], axis=-1).astype(np.uint8), {"photometric": "rgb"}, "YXS"),
], ids=["2D", "big-endian", "float", "planes", "interleaved"])
def test_a_peek_reads_the_header_and_the_middle_rows_of_every_plane(tmp_path, pixels, kwargs, axes):
    path = tmp_path / "image.tif"
    tifffile.imwrite(path, pixels, **kwargs)
    shape, peeked_axes, rows = peek_image(path)
    y = axes.index("Y")
    assert (shape, peeked_axes) == (pixels.shape, axes)
    np.testing.assert_array_equal(rows, np.take(pixels, range(28, 36), axis=y))
    assert peek_image(path, rows=0)[2].size == 0


@pytest.mark.parametrize(("pixels", "kwargs"), [
    (PIXELS, {"compression": "zlib"}),
    (PIXELS > 500, {}),                    # 1-bit
    (PIXELS.astype(np.complex64), {}),
], ids=["compressed", "1-bit", "complex"])
def test_a_peek_leaves_every_other_file_to_a_whole_read(tmp_path, pixels, kwargs):
    path = tmp_path / "image.tif"
    tifffile.imwrite(path, pixels, **kwargs)
    assert peek_image(path) is None
    assert peek_image(tmp_path / "t1.asc") is None


def test_step1_takes_an_unsigned_masks_shape_from_its_header(tmp_path, monkeypatch):
    path = tmp_path / "mask.tiff"
    tifffile.imwrite(path, np.ones((8, 9), dtype=np.uint16))
    monkeypatch.setattr(file_io, "load_mask", lambda path: pytest.fail("the mask was read whole"))
    assert read_mask_shape(path) == (8, 9)


def test_a_masks_shape_follows_the_one_mask_rule(tmp_path):
    labels = np.zeros((8, 9), dtype=np.uint16)
    labels[1:3, 1:4], labels[5:7, 4:8] = 1, 2
    cases = {                                                    # name -> (pixels, the refusal's wording or None)
        "labels": (labels, None),
        "compressed": (labels, None),
        "whole_float": (labels.astype(np.float32), None),        # cast to integers, not refused
        "binary": (labels > 0, "is 1-bit black and white"),
        "fraction": (labels.astype(np.float32) + 0.5, "values that are not whole numbers"),
        "negative": (np.where(labels == 2, -2, labels.astype(np.int32)), "has negative labels"),
        "stack": (np.stack([labels, labels]), "is not a 2D array"),
    }

    def outcome(read, path):
        try:
            return read(path)
        except MaskError as e:
            return str(e)

    for name, (pixels, refusal) in cases.items():
        path = tmp_path / f"{name}.tiff"
        tifffile.imwrite(path, pixels, compression="zlib" if name == "compressed" else None)
        shape = outcome(read_mask_shape, path)
        assert shape == outcome(lambda p: load_mask(p).shape, path), name
        assert shape == (8, 9) if refusal is None else refusal in shape, name


def _scan(pixels, tmp_path, monkeypatch):
    """Step 1's image check of one file: ``(error_msg, files it had to read whole)``."""
    image = tmp_path / "fov1.tif"
    tifffile.imwrite(image, pixels)
    whole_reads, read_whole = [], mw.read_image_axes
    monkeypatch.setattr(mw, "read_image_axes", lambda path: whole_reads.append(path) or read_whole(path))
    mw._scan_intensity_images.clear()
    err, scan = mw._scan_intensity_images((str(image),), image_label="Intensity")
    assert err or scan == ([pixels.shape], [-1], None)
    return err, whole_reads


def test_step1_checks_a_measured_unsigned_image_without_reading_it_whole(tmp_path, monkeypatch):
    assert _scan(IMAGE, tmp_path, monkeypatch) == ("", [])


DARK_BAND = IMAGE.copy()
DARK_BAND[20:44] = 0                                             # no signal in the rows a peek reads


@pytest.mark.parametrize(("pixels", "refusal"), [
    (ZERO_ONE, "holds no values other than 0 and 1"),
    (ZERO_ONE.astype(np.uint8), "holds no values other than 0 and 1"),
    (DARK_BAND, None),
    (np.zeros_like(IMAGE), None),                                # an empty 2D image is not a mask
    (np.vstack([ZERO_ONE[:63], np.full((1, 16), 2, dtype=np.uint16)]), None),      # its only other value is in the last row
], ids=["mask", "8-bit mask", "dark band", "zeros", "late value"])
def test_step1_reads_an_image_whole_when_its_middle_rows_do_not_settle_it(tmp_path, monkeypatch, pixels, refusal):
    err, whole_reads = _scan(pixels, tmp_path, monkeypatch)
    assert refusal in err if refusal else err == ""
    assert whole_reads == [str(tmp_path / "fov1.tif")]


STACK = np.stack([IMAGE, IMAGE + 5, IMAGE + 9])
DARK_PLANE = STACK.copy()
DARK_PLANE[1] = 0                                                # an unused detector


@pytest.mark.parametrize(("pixels", "fast_for"), [
    (IMAGE, {"Intensity", "QPI"}),
    (IMAGE.astype(np.float32), {"QPI"}),                         # an Intensity float could hold a negative in any row
    (IMAGE.astype(np.float32) - 300.5, {"QPI"}),                 # signed path differences; negative Intensity is refused
    (IMAGE.astype(np.int16) - 301, {"QPI"}),
    (np.where(np.indices(IMAGE.shape)[1] == 3, np.nan, IMAGE).astype(np.float32), {"QPI"}),
    (STACK, {"Intensity", "QPI"}),
    (np.moveaxis(STACK, 0, -1).astype(np.uint8), {"Intensity", "QPI"}),     # interleaved (Y, X, S)
    (DARK_PLANE, set()),
    (ZERO_ONE, set()),
    (DARK_BAND, set()),
], ids=["uint", "float", "negative float", "negative int", "NaN", "planes", "interleaved", "dark plane", "mask", "dark band"])
@pytest.mark.parametrize("image_label", ["Intensity", "QPI"])
def test_a_peek_settles_only_what_a_whole_read_would_and_says_the_same(tmp_path, monkeypatch, pixels, fast_for, image_label):
    paths = (str(tmp_path / "fov1.tif"), str(tmp_path / "fov2.tif"))
    for path in paths:
        tifffile.imwrite(path, pixels, photometric="rgb" if pixels.dtype == np.uint8 else "minisblack")
    whole_reads, read_whole = [], mw.read_image_axes
    monkeypatch.setattr(mw, "read_image_axes", lambda path: whole_reads.append(path) or read_whole(path))

    def scan():
        mw._scan_intensity_images.clear()
        err, result = mw._scan_intensity_images(paths, image_label=image_label)
        return err, result and (result[0], result[1], None if result[2] is None else result[2].tolist())

    peeked = scan()
    # The first FOV of a stack feeds the thumbnails, so it is read whole whatever its type.
    expected_whole = [paths[0]] * (pixels.ndim == 3 or image_label not in fast_for) + [paths[1]] * (image_label not in fast_for)
    if not peeked[0]:                                            # a refusal stops at the first FOV
        assert sorted(whole_reads) == expected_whole, whole_reads      # threads finish in any order
    monkeypatch.setattr(mw, "peek_image", lambda path: None)
    assert peeked == scan()


def test_masks_are_reported_in_path_order_and_the_first_bad_one_is_named(tmp_path):
    shapes = [(8, 9), (4, 5), (6, 7), (2, 3), (5, 5)]
    paths = []
    for i, shape in enumerate(shapes):
        paths.append(str(tmp_path / f"mask{i}.tiff"))
        tifffile.imwrite(paths[-1], np.ones(shape, dtype=np.uint16))
    mw._scan_masks.clear()
    assert mw._scan_masks(tuple(paths)) == ("", shapes)
    for i in (3, 1):                                             # two bad masks: the earlier path is the one reported
        tifffile.imwrite(paths[i], np.ones(shapes[i], dtype=np.int16) * -1)
    mw._scan_masks.clear()
    err, result = mw._scan_masks(tuple(paths))
    assert err.startswith(f"Error: Mask image {paths[1]} has negative labels") and result is None


def test_step1_refuses_a_truncated_image_and_a_truncated_mask(tmp_path):
    image, mask = tmp_path / "fov1.tif", tmp_path / "fov1_mask.tif"
    tifffile.imwrite(image, IMAGE)
    tifffile.imwrite(mask, np.ones(IMAGE.shape, dtype=np.uint16))
    fov_df = pd.DataFrame({"image_name": ["fov1"], "ch1_Intensity (2D)": [str(image)], "ch1_Mask": [str(mask)]})
    for path, expected in ((image, f"Error reading Intensity image: {image}"), (mask, f"Error reading mask image: {mask}")):
        whole = path.read_bytes()
        path.write_bytes(whole[:-100])                           # the header is intact; the last pixels are missing
        mw._scan_intensity_images.clear()
        mw._scan_masks.clear()
        err, _ = mw.check_raw_intensity_data(fov_df, "ch1")
        assert err.startswith(expected), err
        path.write_bytes(whole)
    mw._scan_intensity_images.clear()
    mw._scan_masks.clear()
    assert mw.check_raw_intensity_data(fov_df, "ch1")[0] == ""


def test_the_folder_listing_finds_files_in_nested_subfolders(tmp_path):
    folder = tmp_path / "data"
    (folder / "images" / "control").mkdir(parents=True)
    (folder / "masks").mkdir()
    for name in ("fov1", "fov2"):
        (folder / "images" / "control" / f"{name}_i.tif").touch()
        (folder / "masks" / f"{name}_m.tif").touch()
    (folder / "fov_metadata_1_i.tif").touch()                     # the app's own outputs are never inputs
    mw.load_list_data_from_folder_widget.clear()
    found = mw.load_list_data_from_folder_widget(str(folder), {"ch1_Intensity (2D)": "_i.tif", "ch1_Mask": "_m.tif"})
    assert found == {name: {"ch1_Intensity (2D)": str(folder / "images" / "control" / f"{name}_i.tif"),
                            "ch1_Mask": str(folder / "masks" / f"{name}_m.tif")} for name in ("fov1", "fov2")}


def test_decay_files_are_read_eight_at_a_time_and_reported_in_path_order(monkeypatch):
    """The earlier bad file is named though a later one fails first, and the first FOV alone is summed."""
    decays = {f"fov{i}.sdt": np.zeros((2, 4, 4, 8), dtype=np.uint16) for i in range(6)}
    decays["fov0.sdt"][0, 1, 1, 3] = 7
    decays["fov2.sdt"][1, 0, 0, 0] = 1
    started = []

    def read(path, channel=-1):
        started.append(path)
        if path == "fov3.sdt":
            time.sleep(0.2)                                      # still running when fov5 fails
            return f"Error reading {path}", None
        if path == "fov5.sdt":
            return f"Error reading {path}", None
        return "", (decays[path], 1)

    monkeypatch.setattr(mw, "read_decay_with_frames", read)
    monkeypatch.setattr(mw, "read_decay_metadata", lambda path: ("", 12.5))
    paths, labels = tuple(decays), tuple(path[:-4] for path in decays)
    mw._scan_decay_files.clear()
    assert mw._scan_decay_files(paths, labels) == ("Error reading fov3.sdt", None)
    assert set(started) == set(paths)                            # the five after fov0 were in flight at once

    for path in ("fov3.sdt", "fov5.sdt"):
        decays[path][0, 2, 2, 2] = 1
    monkeypatch.setattr(mw, "read_decay_with_frames", lambda path, channel=-1: ("", (decays[path], 1)))
    mw._scan_decay_files.clear()
    err, scan = mw._scan_decay_files(paths, labels)
    assert err == "" and scan.empty_fov_labels == ["fov1", "fov4"]
    assert scan.channel_has_signal.tolist() == [True, True]
    np.testing.assert_array_equal(scan.preview_images, decays["fov0.sdt"].sum(axis=-1))
    mw._scan_decay_files.clear()


@pytest.mark.parametrize(("suffix", "budget_reads", "at_once"), [
    (".sdt", 3, 3),      # as many as half the free memory holds
    (".sdt", 0.5, 1),    # never fewer than one
    (".sdt", 100, 8),    # never more than FILES_AT_ONCE
    (".PTU", 100, 1),    # on the share a .ptu read waits on the network, so more at once only add memory
])
def test_decay_files_are_read_as_many_at_once_as_memory_holds(monkeypatch, suffix, budget_reads, at_once):
    """The first file is read alone; its decoded size times DECAY_CHECK_PEAK sizes the rest."""
    data = np.ones((1, 2, 2, 4), dtype=np.uint16)
    reading, counts = set(), {}

    def read(path, channel=-1):
        reading.add(path)
        counts[path] = len(reading)
        time.sleep(0.05)
        reading.discard(path)
        return "", (data, 1)

    monkeypatch.setattr(mw, "read_decay_with_frames", read)
    monkeypatch.setattr(mw, "read_decay_metadata", lambda path: ("", 12.5))
    monkeypatch.setattr(mw, "memory_budget_bytes",
                        lambda hosted: int(budget_reads * mw.DECAY_CHECK_PEAK * data.nbytes))
    paths = tuple(f"fov{i}{suffix}" for i in range(12))
    mw._scan_decay_files.clear()
    assert mw._scan_decay_files(paths, tuple(p[:-4] for p in paths))[0] == ""
    assert counts[paths[0]] == 1 and max(counts.values()) == at_once
    mw._scan_decay_files.clear()
