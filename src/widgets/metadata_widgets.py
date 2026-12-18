import errno
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import streamlit as st
import tifffile

from src.config import (
    FOREGROUND_MASK_HELP,
    get_default_2D_decay_bin_width,
    get_default_file_suffixes,
    get_default_laser_rate,
    get_fov_name_col,
    get_spc_output_suffix,
)
from src.decay_io import (
    clear_ptu_reference_cache,
    decay_2d_time_axis,
    read_decay_metadata,
    read_decay_with_frames,
)
from src.emojis import sad_emoji
from src.file_io import MaskError, get_irf, peek_image, read_image_axes, read_mask_shape
from src.table_budget import memory_budget_bytes
from src.widgets.analysis_widget_state import control_default, number_input_default
from src.widgets.laser_rate_widget import bin_width_input, laser_rate_input


def load_data_suffix_widget(input_types, selected_channels, selected_ch_num_components, selected_feature_extractors):
    """Collect per-channel file suffixes and report missing or conflicting entries."""
    actual_file_suffix = {}
    error_lines = []
    t1_suffix_list = []
    mask_suffix_list = {}
    if any("prefitted" in input_type for input_type in input_types.values()):
        spc_output_suffix = get_spc_output_suffix()
    for i, (channel_key, channel_name) in enumerate(selected_channels.items()):
        input_type = input_types[channel_key]
        file_suffixes = get_default_file_suffixes(channel_key, input_type, selected_feature_extractors[channel_key])
        if len(file_suffixes) == 0:
            return "", f"No file suffixes found for {channel_name} {sad_emoji}"
        else:
            actual_file_suffix[channel_name] = file_suffixes

        st.subheader(f"File suffixes: {channel_name}")
        # Wraps to the next line when the column is too narrow to show a whole file name.
        suffix_row = st.container(horizontal=True)
        for j, (file_type, default_suffix) in enumerate(list(actual_file_suffix[channel_name].items())):
            optional = file_type == "Foreground mask"
            with suffix_row:
                # only show the help message for the first file type of the first channel
                if i == 0 and j == 0:
                    help_msg = "The filenames are expected to have *exactly* two parts: *image_name + suffix*. All files from the same image should share the **same** image_name, with the only difference being the suffix."
                elif i == 0 and "prefitted" in input_type and file_type == "SPCImage t1":
                    help_msg = f"For other SPCImage output files (e.g. a1, t2), the suffixes are automatically generated based on the provided t1 suffix by replacing {spc_output_suffix['t1']} to get the others."
                elif optional:
                    help_msg = FOREGROUND_MASK_HELP
                else:
                    help_msg = None
                suffix_key = f"{channel_name}_{input_type}_{file_type}_suffix"
                # Restored keys carry the value; a default too would warn about duplication.
                suffix = st.text_input(f"{file_type} (optional)" if optional else f"{file_type}", control_default(st.session_state, suffix_key, default_suffix), key=suffix_key, help=help_msg)
                if suffix == "" and optional:
                    del actual_file_suffix[channel_name][file_type]  # the folder scan then asks for no such file
                elif suffix == "":
                    error_lines.append(f"Please provide a suffix for {file_type} in {channel_name}")
                else:
                    actual_file_suffix[channel_name][file_type] = suffix
            # Collect only entered suffixes for cross-channel checks; missing values
            # are already reported and must not count as duplicates.
            if suffix != "":
                if file_type == "SPCImage t1":
                    t1_suffix_list.append(suffix)
                elif file_type == "Mask":
                    mask_suffix_list[channel_name] = suffix
        if "prefitted" in input_type and not error_lines: # write the spc outputs' suffixes for this channel
            if channel_name in selected_ch_num_components and selected_ch_num_components[channel_name] != 0:
                num_components = selected_ch_num_components[channel_name]
                # t1 is already provided, so no need to generate the others
                if num_components == 1:
                    continue
                elif num_components == 2:
                    needed_suffix = ["a1", "t2"]
                elif num_components == 3:
                    needed_suffix = ["a1", "a2", "t2", "t3"]
                for key in needed_suffix:
                    actual_file_suffix[channel_name][key] = actual_file_suffix[channel_name]["SPCImage t1"].replace(spc_output_suffix["t1"], spc_output_suffix[key])

    # Check entered t1 suffixes for cross-channel duplicates.
    if len(set(t1_suffix_list)) != len(t1_suffix_list):
        error_lines.append(f"Duplicate t1 suffixes found: {t1_suffix_list}")

    # output info message for channels that share the same mask suffix
    mask_suffix_seen = {}
    for channel_name, mask_suffix in mask_suffix_list.items():
        if mask_suffix not in mask_suffix_seen:
            mask_suffix_seen[mask_suffix] = [channel_name]
        else:
            mask_suffix_seen[mask_suffix].append(channel_name)
    for mask_suffix, channel_names in mask_suffix_seen.items():
        if len(channel_names) > 1:
            st.info(f"Channels {channel_names} share the same mask suffix: {mask_suffix}")

    # Combine the collected problems into one de-duplicated, line-separated
    # message (blank line between items so st.error renders them on separate rows).
    error_msg = "\n\n".join(f"{line} {sad_emoji}" for line in dict.fromkeys(error_lines))

    actual_file_suffix_dict = {}
    for channel_name, file_suffix_dict in actual_file_suffix.items():
        for file_type, file_suffix in file_suffix_dict.items():
            actual_file_suffix_dict[f"{channel_name}_{file_type}"] = file_suffix
    return actual_file_suffix_dict, error_msg

def _permission_denied_message(folder_path, err):
    """Explain a folder-listing failure, with platform-specific guidance when relevant.

    Permission and privacy restrictions can both block access. Add the macOS
    volume-access hint only for the matching platform and error/path signals.
    """
    msg = (
        f"⛔ **Permission denied** reading **{folder_path}**.\n\n"
        "Your account doesn't have permission to list this folder. If it's on a "
        "shared or network drive, check that you're connected and authorized to access it."
    )
    # On macOS, EPERM or a /Volumes path prompts guidance about volume access.
    if sys.platform == "darwin" and (
        getattr(err, "errno", None) == errno.EPERM or str(folder_path).startswith("/Volumes/")
    ):
        app = "FLIM Playground" if getattr(sys, "frozen", False) else "the terminal or IDE you launched it from"
        msg += (
            f"\n\n**On macOS**, {app} needs permission to read network or removable volumes. "
            "Enable it under System Settings → Privacy & Security → Full Disk Access, "
            "then fully quit and reopen it."
        )
    elif sys.platform == "win32":
        msg += (
            "\n\n**On Windows**, check the folder's permissions, or whether Controlled Folder "
            "Access (Windows Security → Ransomware protection) is blocking access to it."
        )
    return msg

@st.cache_data
def load_list_data_from_folder_widget(folder_path, file_suffix, num_cols=3, reference_suffixes=()):
    """Scan and display each FOV's files, keyed by image name.

    Per-FOV filenames must equal image_name + suffix. IRF and lifetime-standard
    files are shared across the dataset and matched by suffix alone.
    Additional reference_suffixes identify inactive references to exclude,
    without requiring those files to be present.
    """

    valid_image_groups = {}

    # Single recursive scan to get all files

    path = Path(folder_path)

    # Probe folder access before rglob, which can suppress OS errors and make
    # an unreadable folder appear empty.
    if not path.exists():
        st.warning(f"Folder does not exist: **{folder_path}**. Please check the path.")
        return {}
    if not path.is_dir():
        st.warning(f"This path is not a folder: **{folder_path}**.")
        return {}
    try:
        os.listdir(folder_path)
    except PermissionError as e:
        st.error(f"{_permission_denied_message(folder_path, e)} {sad_emoji}")
        return {}
    except OSError as e:
        st.error(f"⛔ Could not read folder **{folder_path}**: {e} {sad_emoji}")
        return {}

    # os.walk learns what is a file from each folder's listing; asking per file (rglob + is_file) took 12 s for 377 files on the lab share.
    # Sorted so FOV order does not depend on the filesystem's listing order (hashed on ext4, newest-first on tmpfs).
    all_files = sorted(os.path.join(dirpath, name) for dirpath, _, names in os.walk(path) for name in names
                       if not name.startswith(("fov_metadata", "single_cell_features")))
    if len(all_files) == 0:
        st.warning(f"No files found in folder: **{folder_path}**.")
        return {}

    files_by_name = {}  # exact filename -> list of file paths
    files_by_suffix = {}  # suffix -> list of file paths

    for file_path in all_files:
        filename = os.path.basename(file_path)

        if filename not in files_by_name:
            files_by_name[filename] = []
        files_by_name[filename].append(file_path)

        for suffix in set(file_suffix.values()) | set(reference_suffixes):
            if filename.endswith(suffix):
                if suffix not in files_by_suffix:
                    files_by_suffix[suffix] = []
                files_by_suffix[suffix].append(file_path)

    # Calibration files can share the decay extension, but are never FOVs.
    reference_keys = {key for key in file_suffix
                      if key.endswith(("_IRF", "_Fluorescence Lifetime Standard"))}
    reference_files = {file for key in reference_keys
                       for file in files_by_suffix.get(file_suffix[key], [])}
    reference_files.update(file for suffix in reference_suffixes
                           for file in files_by_suffix.get(suffix, []))
    image_search_suffix = next((suffix for key, suffix in file_suffix.items()
                                if key not in reference_keys), None)
    if image_search_suffix is None:
        st.warning("No per-FOV file suffix provided.")
        return {}
    image_files = files_by_suffix.get(image_search_suffix, [])
    image_names = []
    for file in image_files:
        name = os.path.basename(file).removesuffix(image_search_suffix)
        # The discovery suffix may be a mask. Exclude its FOV too if another
        # per-FOV input (e.g. its decay) is an identified calibration file.
        if any(candidate in reference_files
               for key, suffix in file_suffix.items() if key not in reference_keys
               for candidate in files_by_name.get(name + suffix, [])):
            continue
        image_names.append(name)
    if len(image_names) == 0:
        st.warning(f"No image files found with suffix: **{image_search_suffix}**.")
        return {}

    # for each image name, build a widget card with the image name and the files that belong to it
    num_images = len(image_names)
    num_cols = min(num_cols, num_images)
    rows = (num_images + num_cols - 1) // num_cols

    if num_images > 0:
        # Keyed so the shared stylesheet can level this heading with the step selector.
        with st.container(key="fov_heading_metadata"):
            st.markdown("##### :green[Fields of view:] \n")

    for row in range(rows):
        cols = st.columns(num_cols)
        for col_idx in range(num_cols):
            img_idx = row * num_cols + col_idx
            if img_idx >= num_images:
                break
            image_name = image_names[img_idx]
            image_group = {}
            missing_keys = []
            duplicate_keys = []
            # get the list of files that belong to this image
            for key, suffix in file_suffix.items():
                # Exact match for per-FOV files; suffix-only for IRF and Fluorescence Lifetime Standard (global per dataset)
                if key not in reference_keys:
                    filename = image_name + suffix
                    matched_files = files_by_name.get(filename, [])
                else:
                    matched_files = files_by_suffix.get(suffix, [])

                if len(matched_files) != 1:
                    if len(matched_files) > 1:
                        duplicate_keys.append(key)
                    else:
                        missing_keys.append(key)
                else:
                    image_group[key] = matched_files[0]


            with cols[col_idx]:
                with st.container(border=True):
                    st.markdown(f"**{image_name}**")
                    if missing_keys or duplicate_keys:
                        st.write("❌ Missing or duplicate files:")
                        for key in missing_keys:
                            if key not in reference_keys:
                                st.write(f"- Missing {key}: {image_name + file_suffix[key]}")
                            else:
                                st.write(f"- Missing {key} with suffix: {file_suffix[key]}")
                        for key in duplicate_keys:
                            if key not in reference_keys:
                                st.write(f"- Duplicate {key}: {image_name + file_suffix[key]}")
                            else:
                                st.write(f"- Duplicate {key} with suffix: {file_suffix[key]}")

                    else:
                        st.write("✅ All files found.")


            if missing_keys == [] and duplicate_keys == []:
                valid_image_groups[image_name] = image_group

    return valid_image_groups

def preview_metadata_widget(metadata_df, num_cols=3):
    """
    Display the feature groups to be extracted.
    """
    if len(metadata_df) > num_cols:
        st.write(metadata_df.head(num_cols))
    else:
        st.write(metadata_df)



# Cache validation by the columns each check reads. Channel assignments
# mutate fov_df between calls and must not invalidate other channels' scans.


def _column_values(fov_df, column_name):
    """Return a column as a hashable tuple, preserving missing values.

    ``tolist`` converts numpy scalars for faster cache hashing. Keep NaNs as
    missing paths so readers can report them without attempting a "nan" file.
    """
    return tuple(fov_df[column_name].tolist())


def _fov_labels(fov_df):
    """Return FOV labels as strings for errors and fast cache hashing.

    Stringifying also avoids generic hashing of numpy integer index values.
    """
    fov_name_col = get_fov_name_col()
    source = fov_df[fov_name_col] if fov_name_col in fov_df.columns else fov_df.index
    return tuple(str(label) for label in source)


def _files_by_group_msg(header, label, mapping, title=None):
    """Spell out which files share each value: one group per distinct value, with
    the basenames listed two per line underneath. A group is titled
    "{label} {value}" unless ``title(value)`` supplies its own wording."""
    msg = header
    for value, files in mapping.items():
        group = title(value) if title else f"{label} {value}"
        msg += f"- {group} ({len(files)} file(s)):\n"
        basenames = [os.path.basename(f) for f in files]
        for i in range(0, len(basenames), 2):
            msg += f"  - {', '.join(basenames[i : i + 2])}\n"
    return msg


class _DecayScan(NamedTuple):
    """What reading the decay files tells us, before any channel-specific
    interpretation. Built by _scan_decay_files, read by check_raw_decay_data."""

    shape_list: list
    shape_to_files: dict
    laser_rep_time_list: list
    laser_rep_time_to_files: dict
    empty_fov_labels: list
    channel_has_signal: object  # (C,) bool array, or None if no 4D FOV was read
    preview_images: object  # (C, Y, X) float64 photon counts of the first 4D FOV, or None
    frames_to_files: dict  # n_frames -> decay paths whose repeated frames were summed (n > 1 only)


# Files Step 1 reads at once. On the lab share the gain stopped at 8, and 16 or 32 had runs that
# stalled for 5-20 s (scripts/step1_bench, 2026-11-30); locally the count made no difference.
FILES_AT_ONCE = 8
# One _check_decay peaks at 3.0-3.1x the decoded data: an .sdt is opened twice, plus the lit mask.
DECAY_CHECK_PEAK = 3


def _check_decay(decay_path, preview_path):
    """One decay file for ``_scan_decay_files``: ``(error_msg, (shape, n_frames, laser_rep_time,
    lit, preview, nbytes))``.

    Reduced to what the scan keeps, because ``_each_file`` holds a finished result until the
    files before it finish: ``lit`` says which detectors of a 4D decay have photons (None for
    3D), ``preview`` is the (C, Y, X) float64 photon totals, kept only for ``preview_path``, and
    ``nbytes`` is the decoded size.
    """
    error_msg, result = read_decay_with_frames(decay_path)
    if error_msg != "":
        return error_msg, None
    decay_data, n_frames = result
    error_msg, laser_rep_time = read_decay_metadata(decay_path)
    if error_msg != "":
        return error_msg, None
    lit = preview = None
    if decay_data.ndim == 4:
        lit = decay_data.any(axis=(1, 2, 3))
        if decay_path == preview_path:
            preview = np.sum(decay_data, axis=-1, dtype=np.float64)
    return "", (decay_data.shape, n_frames, laser_rep_time, lit, preview, decay_data.nbytes)


def _decay_checks(decay_paths):
    """``_check_decay`` for every path in path order: the first alone, because its decoded size
    decides how many of the rest fit in memory at once."""
    if not decay_paths:
        return
    first = _check_decay(decay_paths[0], decay_paths[0])
    yield first
    if first[0] != "":
        return
    if any(Path(path).suffix.lower() == ".ptu" for path in decay_paths):
        # A .ptu is big and uncompressed: on the lab share the network is the limit (58 files,
        # 1.3 GB: 74 s one at a time, 53-75 s eight at once), so more at once only adds memory.
        at_once = 1
    else:
        # Step 1 runs only in the desktop app; the online demo has no Data Extraction.
        per_read = max(1, DECAY_CHECK_PEAK * first[1][-1])
        at_once = max(1, min(FILES_AT_ONCE, memory_budget_bytes(hosted=False) // per_read))
    yield from _each_file(_check_decay, decay_paths[1:], None, at_once=at_once)


@st.cache_data(show_spinner="Reading decay files...")
def _scan_decay_files(decay_paths, fov_labels):
    """Read decay files and return ``(error_msg, _DecayScan | None)``.

    Cache by file paths and FOV labels, without channel-specific state, so
    channels sharing multi-detector files reuse one decode. Channel assignment and channel-specific
    messages belong in ``check_raw_decay_data``.
    """
    shape_list = []
    shape_to_files = {}  # shape -> list of decay file paths
    laser_rep_time_list = []
    laser_rep_time_to_files = {}  # laser_rep_time -> list of decay file paths
    empty_fov_labels = []
    channel_has_signal = None  # set on first 4D decay; used if all FOVs agree on 4D shape
    preview_images = None  # (C, Y, X) intensity of the first 4D FOV, for the channel preview
    frames_to_files = {}  # n_frames -> decay paths whose repeated frames were summed (n > 1 only)
    for decay_path, fov_label, (error_msg, result) in zip(decay_paths, fov_labels, _decay_checks(decay_paths)):
        if error_msg != "":
            return error_msg, None
        shape, n_frames, laser_rep_time, lit, preview, _ = result
        if n_frames > 1:
            frames_to_files.setdefault(n_frames, []).append(decay_path)
        shape_list.append(shape)
        shape_to_files.setdefault(shape, []).append(decay_path)
        laser_rep_time_list.append(laser_rep_time)
        laser_rep_time_to_files.setdefault(laser_rep_time, []).append(decay_path)

        # Only aggregate when this row matches the first row's shape (avoids
        # resizing channel_has_signal if later files differ in channel count).
        if len(shape) == 4 and shape == shape_list[0]:
            if channel_has_signal is None:
                channel_has_signal = np.zeros(shape[0], dtype=bool)
                preview_images = preview  # this is the first FOV, the only one _check_decay sums
            if not lit.any():
                empty_fov_labels.append(fov_label)
            else:
                channel_has_signal |= lit

    return "", _DecayScan(
        shape_list=shape_list,
        shape_to_files=shape_to_files,
        laser_rep_time_list=laser_rep_time_list,
        laser_rep_time_to_files=laser_rep_time_to_files,
        empty_fov_labels=empty_fov_labels,
        channel_has_signal=channel_has_signal,
        preview_images=preview_images,
        frames_to_files=frames_to_files,
    )


def check_raw_decay_data(fov_df, channel_name):
    """Interpret cached decay data for one channel.

    Return ``(error_msg, available_channels, shape, laser_rep_time, preview_images)``.
    On success, ``shape`` is (Y, X, T) for both 3D and 4D inputs. Preview images
    are (C, Y, X) photon totals for the first FOV, or None for 3D inputs/errors.

    Keep this wrapper uncached so assignments reuse ``_scan_decay_files`` without
    rereading files for any channel.
    """
    decay_column_name = f"{channel_name}_Decay"
    mask_column_name = f"{channel_name}_Mask"
    if decay_column_name not in fov_df.columns:
        return "Error: No decay data found. Please check the data.", [], None, None, None
    # The mask is read after the decay checks, by _scan_masks; its paths are not decay-scan cache inputs.
    if mask_column_name not in fov_df.columns:
        return "Error: No mask data found. Please check the data.", [], None, None, None

    error_msg, scan = _scan_decay_files(
        _column_values(fov_df, decay_column_name), _fov_labels(fov_df)
    )
    if error_msg != "":
        return error_msg, [], None, None, None
    if len(scan.shape_list) == 0:
        return f"Error: No {channel_name} decay files to check.", [], None, None, None

    if len(set(scan.shape_list)) > 1:
        return _files_by_group_msg(
            f"Inconsistent decay data shapes found for {channel_name} decay: \n",
            "Shape",
            scan.shape_to_files,
        ), [], None, None, None
    if len(set(scan.laser_rep_time_list)) > 1:
        return _files_by_group_msg(
            f"Inconsistent laser rep time found for {channel_name} decay: \n",
            "Laser rep time",
            scan.laser_rep_time_to_files,
        ), [], None, None, None

    # CYXT or YXT
    shape = scan.shape_list[0]
    laser_rep_time = scan.laser_rep_time_list[0]
    if len(shape) in (3, 4):  # every FOV shares this shape, so each mask must match its (Y, X)
        decay_paths = _column_values(fov_df, decay_column_name)
        error_msg = _mask_size_error(fov_df, channel_name, "decay file", decay_paths, [shape[-3:-1]] * len(decay_paths))
        if error_msg != "":
            return error_msg, [], None, None, None
    if len(shape) == 3:
        # single channel per file: nothing to assign, so nothing to preview
        return "", [-1], shape, laser_rep_time, None
    elif len(shape) == 4:
        if len(scan.empty_fov_labels) > 0:
            listed = ", ".join(scan.empty_fov_labels)
            return (
                f"{len(scan.empty_fov_labels)} field(s) of view have entirely zero "
                f"{channel_name} decay data ({listed}). Please check the data."
            ), [], None, None, None
        # Each FOV has signal, so at least one channel is available for assignment.
        non_zero_channels = [c for c in range(shape[0]) if scan.channel_has_signal[c]]
        return "", non_zero_channels, shape[1:], laser_rep_time, scan.preview_images
    # Preserve the error return structure for unexpected dimensions.
    return (
        f"Error: Unexpected {channel_name} decay data shape {shape}. "
        "Expected 3 or 4 dimensions."
    ), [], None, None, None


def decay_frame_warning(fov_df, channel_names):
    """Return a Step 1 warning naming the decay files whose repeated frames were
    summed into one image, or "" when every file held a single frame.

    Reads the cached scans, so it costs nothing after ``check_raw_decay_data``.
    Channels sharing a multi-detector file contribute the same paths, listed once.
    """
    frames_to_paths = {}
    for channel_name in channel_names:
        decay_column_name = f"{channel_name}_Decay"
        if decay_column_name not in fov_df.columns:
            continue
        error_msg, scan = _scan_decay_files(_column_values(fov_df, decay_column_name), _fov_labels(fov_df))
        if error_msg != "":
            continue
        for n_frames, paths in scan.frames_to_files.items():
            frames_to_paths.setdefault(n_frames, set()).update(paths)
    if not frames_to_paths:
        return ""
    num_files = sum(len(paths) for paths in frames_to_paths.values())
    header = (
        f"{num_files} decay file(s) contain multiple frames. Frames were summed into a single "
        "decay per field of view. If these are genuine time-lapse acquisitions, split them into "
        "one file per time point before extraction:\n"
    )
    return _files_by_group_msg(
        header, None, {n: sorted(paths) for n, paths in sorted(frames_to_paths.items())},
        title=lambda n_frames: f"{n_frames} frames",
    )


def _count_2d_decay_columns(decay_path):
    """``(error_detail, columns)`` from a 2D decay CSV's first row; extraction reads the rest."""
    try:
        return "", pd.read_csv(decay_path, header=None, nrows=1).shape[1]
    except Exception as e:
        return f"{decay_path}: {e}", None


@st.cache_data(show_spinner="Reading 2D decay files...")
def _scan_2d_decay_files(decay_paths):
    """Return ``(error_detail, columns)``: the column count every 2D decay CSV shares.

    The caller adds channel context to errors.
    """
    first = None
    for path, (error_detail, columns) in zip(decay_paths, _each_file(_count_2d_decay_columns, decay_paths)):
        if error_detail != "":
            return error_detail, None
        if first is None:
            first = (path, columns)
        elif columns != first[1]:
            return f"{path} has {columns} columns, but {first[0]} has {first[1]}", None
    if first is None:
        return "no decay files to check", None
    return "", first[1]


def check_raw_2D_decay_data(fov_df, channel_name, time_bins):
    """Return ``(error_msg, columns)``: every FOV's decay CSV has the same column count, at
    least ``time_bins``, the bins in one laser period. Later columns are zero padding."""
    decay_column_name = f"{channel_name}_Decay"
    if decay_column_name not in fov_df.columns:
        return f"Error: Decay data path not found for {channel_name}", None
    error_detail, columns = _scan_2d_decay_files(_column_values(fov_df, decay_column_name))
    if error_detail != "":
        return f"Error in the decay data for {channel_name}: {error_detail}", None
    if columns == 1:  # read with commas, as extraction reads them
        return f"Error: The decay files for {channel_name} read as one column. Separate the values in each row with commas.", None
    if columns < time_bins:
        return (f"Error: The decay files for {channel_name} have {columns} columns, fewer than the "
                f"{time_bins} bins in one laser period. Check the laser rate and bin width."), None
    return "", columns


@st.cache_data(show_spinner=False)
def _check_text_irf(irf_path, channel_name, time_bins, columns):
    """``get_irf``'s error for a text IRF of a 2D decay channel, cached like the scans above."""
    row = pd.Series({f"{channel_name}_IRF": irf_path, f"{channel_name}_decay_columns": columns})
    return get_irf(row, channel_name, time_bins)[0]


def _each_file(check, paths, *args, at_once=FILES_AT_ONCE):
    """``check(path, *args)`` for every path, in path order, ``at_once`` files at a time.

    On a network drive a file costs round trips more than data, so they overlap: 369 header
    reads took 19 s one at a time on the lab share and 3 s like this. A caller that stops at
    an error leaves the files not yet started unread. Up to ``at_once`` whole reads are in
    memory at once, and finished results wait for the files before them, so a check returns
    only what its scan keeps, never the pixels.
    """
    with ThreadPoolExecutor(at_once) as pool:
        yield from pool.map(lambda path: check(path, *args), paths)


def _passes_from_peek(image_path, image_label, preview_path):
    """``(dims, lit, None)`` when a TIFF's header and middle rows already pass every check of
    ``_check_image``; None when its whole read must decide, refusals included.

    Settled: the header rules out complex and 1-bit pixels and gives the axes; a value other than
    0 and 1 in the rows rules out a thresholded mask; signal in every plane's rows gives ``lit``.
    Left to the whole read: a negative Intensity value, which can sit in any row unless the type
    is unsigned (QPI path differences are signed, so QPI takes any type); a plane dark in its
    rows; and the preview stack, whose planes feed the thumbnails. A new check that needs every
    pixel has to be added here as a reason to return None.
    """
    peek = peek_image(image_path)
    if peek is None:
        return None
    shape, axes, pixels = peek
    extra = [axis for axis in axes if axis not in "YX"]
    if (image_label == "Intensity" and pixels.dtype.kind != "u" or len(axes) - len(extra) != 2 or len(extra) > 1
            or extra and (extra[0] not in "CSIQ" or image_path == preview_path)):
        return None
    planes = np.moveaxis(pixels, axes.index(extra[0]), 0) if extra else pixels[np.newaxis]
    lit = planes.reshape(len(planes), -1).any(axis=1)
    if not lit.all() or not ((pixels != 0) & (pixels != 1)).any():
        return None
    return tuple(shape[axes.index(axis)] for axis in extra + [axis for axis in axes if axis not in extra]), lit, None


def _check_image(image_path, image_label, preview_path):
    """One image for ``_scan_intensity_images``: ``(error_msg, (dims, lit, planes))``.

    ``dims`` is its (planes, Y, X), or (Y, X) for a 2D image; ``lit`` says which planes have
    signal; ``planes`` are kept only for ``preview_path``, and only when it is a stack.
    """
    try:
        passed = _passes_from_peek(image_path, image_label, preview_path)
        if passed:
            return "", passed
        image_data, axes = read_image_axes(image_path)
    except Exception as e:
        return f"Error reading {image_label} image: {image_path}: {e}", None
    if np.iscomplexobj(image_data):  # no single intensity or OPD to measure
        return f"Error: {image_label} image {image_path} holds complex numbers. Save a real-valued image.", None
    if image_data.dtype == bool:  # a thresholded mask; bool arithmetic also crashes the texture features
        return (f"Error: {image_label} image {image_path} is 1-bit black and white, so it holds no measured values. "
                "Select the original image, not a thresholded mask."), None
    low, high = image_data.min(), image_data.max()
    if low == 0 and high == 1 and ((image_data == 0) | (image_data == 1)).all():  # the same mask saved as 8/16-bit or float
        return (f"Error: {image_label} image {image_path} holds no values other than 0 and 1, so it is a thresholded "
                "mask, not measured values. Select the original image."), None
    if image_label == "Intensity" and low < 0:  # texture takes fractions of a cell's intensity; QPI path differences are signed
        return (f"Error: Intensity image {image_path} has negative values (lowest {float(low):g}). Intensity features "
                "need values of 0 or more: use the raw image, or clip it at 0."), None
    extra = [(axis, size) for axis, size in zip(axes, image_data.shape) if axis not in "YX"]
    if len(extra) > 1 or any(axis not in "CSIQ" for axis, _ in extra):
        listed = ", ".join(f"{tifffile.TIFF.AXES_NAMES.get(axis, axis)} ({axis}×{size})" for axis, size in extra)
        return (f"Error: {image_label} image {image_path} has extra axes besides Y and X: {listed}. "
                "Save a 2D image, or a stack whose only extra axis is channels."), None
    planes = np.moveaxis(image_data, axes.index(extra[0][0]), 0) if extra else image_data[np.newaxis]
    if planes.ndim != 3:
        return f"Error: {image_label} image {image_path} is not a 2D array", None
    return "", (planes.shape if extra else image_data.shape, planes.reshape(len(planes), -1).any(axis=1),
                planes if extra and image_path == preview_path else None)


@st.cache_data(show_spinner="Reading images...")
def _scan_intensity_images(intensity_paths, image_label):
    """Check that each image is 2D or a stack of planes; ``_scan_masks`` checks the masks.

    A stack keeps one axis besides Y and X once tifffile drops size-1 axes: C, S, or the
    unlabelled I/Q. ``image_label``
    ("Intensity" or "QPI") names the image in errors. Return
    ``(error_msg, (dimension_list, available_planes, preview_images))`` with file-specific
    errors: the (planes, Y, X) of every FOV, or the (Y, X) of a 2D image, which is read whole and
    so must not match a one-plane stack; the planes with signal in any FOV, as for decay
    detectors ([-1] for a 2D image); and the first FOV's planes (None for a 2D image). As
    for decay files, a stack with no signal in any plane is an error.
    """
    dimension_list = []
    empty_images = []
    plane_has_signal = preview_images = None
    checked = _each_file(_check_image, intensity_paths, image_label, intensity_paths[0] if intensity_paths else None)
    for image_path, (error_msg, result) in zip(intensity_paths, checked):
        if error_msg != "":
            return error_msg, None
        dims, lit, planes = result
        dimension_list.append(dims)
        if planes is not None and len(dimension_list) == 1:  # the first FOV's planes feed the thumbnails
            preview_images, plane_has_signal = planes, np.zeros(len(planes), dtype=bool)
        if plane_has_signal is not None and (dims if len(dims) == 3 else (1, *dims)) == dimension_list[0]:
            if not lit.any():
                empty_images.append(image_path)
            plane_has_signal |= lit
    if plane_has_signal is None:
        return "", (dimension_list, [-1], None)
    if empty_images:
        listed = ", ".join(os.path.basename(str(path)) for path in empty_images)
        return f"{len(empty_images)} field(s) of view have entirely zero {image_label} images ({listed}). Please check the data.", None
    # Every FOV has signal, so a plane is always offered; planes empty in every FOV are not, as for decay detectors.
    available_planes = [p for p, signal in enumerate(plane_has_signal) if signal]
    return "", (dimension_list, available_planes, preview_images)


def _check_mask(mask_path):
    """One mask for ``_scan_masks``: ``(error_msg, shape)``."""
    try:
        return "", read_mask_shape(mask_path)
    except MaskError as e:
        return f"Error: {e}", None
    except Exception as e:
        return f"Error reading mask image: {mask_path}: {e}", None


@st.cache_data(show_spinner="Reading masks...")
def _scan_masks(mask_paths):
    """Step 1's side of ``file_io.load_mask``, the mask rule extraction reads with, for every
    channel that has a mask whatever its modality.

    Return ``(error_msg, shapes)``: each FOV's (Y, X) in path order, for the callers that
    know their data's size.
    """
    shapes = []
    for error_msg, shape in _each_file(_check_mask, mask_paths):
        if error_msg != "":
            return error_msg, None
        shapes.append(shape)
    return "", shapes


def check_raw_mask_data(fov_df, channel_name):
    """Apply ``_scan_masks`` to the channel's ``{channel}_Mask`` column; ``(error_msg, shapes)``."""
    mask_column_name = f"{channel_name}_Mask"
    if mask_column_name not in fov_df.columns:
        return f"Error: Mask path not found for {channel_name}", None
    return _scan_masks(_column_values(fov_df, mask_column_name))


def _mask_size_error(fov_df, channel_name, data_label, data_paths, data_shapes):
    """The first FOV whose mask's (Y, X) differs from its data's, as an error; "" when all match."""
    error_msg, mask_shapes = check_raw_mask_data(fov_df, channel_name)
    if error_msg != "":
        return error_msg
    mask_paths = _column_values(fov_df, f"{channel_name}_Mask")
    for data_path, data_shape, mask_path, mask_shape in zip(data_paths, data_shapes, mask_paths, mask_shapes):
        if tuple(data_shape) != tuple(mask_shape):
            return f"Error: {data_label} {data_path} and mask image {mask_path} have different shapes: {tuple(data_shape)} != {tuple(mask_shape)}"
    return ""


def check_raw_intensity_data(fov_df, channel_name, image_file_type="Intensity (2D)"):
    """Validate one image channel (intensity or QPI wavefront, 2D or a stack) against its mask.

    ``image_file_type`` names the path column, ``{channel}_{image_file_type}``. The image checks
    are axes, shape and values: no complex, 1-bit or 0-and-1-only image, and no negative
    Intensity values (QPI path differences are signed); the mask meets ``_scan_masks``' rule
    and the image's (Y, X).
    Return ``(error_msg, (dims, available_planes, preview_images))``: the (Y, X) every FOV
    shares, the planes Step 1 may offer ([-1] for a 2D image) and the first FOV's planes.
    """
    intensity_column_name = f"{channel_name}_{image_file_type}"
    mask_column_name = f"{channel_name}_Mask"
    if intensity_column_name not in fov_df.columns:
        return f"Error: {image_file_type} image path not found for {channel_name}", None
    if mask_column_name not in fov_df.columns:
        return f"Error: Mask path not found for {channel_name}", None

    intensity_paths = _column_values(fov_df, intensity_column_name)
    image_label = image_file_type.removesuffix(" (2D)")
    error_msg, scan = _scan_intensity_images(intensity_paths, image_label=image_label)
    if error_msg != "":
        return error_msg, None
    dimension_list, available_planes, preview_images = scan
    error_msg = _mask_size_error(fov_df, channel_name, f"{image_label} image", intensity_paths, [dims[-2:] for dims in dimension_list])
    if error_msg != "":
        return error_msg, None

    if len(set(dimension_list)) > 1:
        return f"Inconsistent fov dimensions found for channel {channel_name}. Please check the data.", None
    elif len(dimension_list) == 0:
        return f"No fov dimensions found for channel {channel_name}. Please check the data.", None
    else:
        return "", (dimension_list[0][-2:], available_planes, preview_images)

def clear_folder_scan_caches():
    """Clear folder listing and all raw-data caches for the Rescan folder action.

    Clear readers and derived results that depend on their files. The
    check_raw_* wrappers are uncached.
    """
    load_list_data_from_folder_widget.clear()
    _scan_decay_files.clear()
    _scan_2d_decay_files.clear()
    _check_text_irf.clear()
    _scan_intensity_images.clear()
    _scan_masks.clear()
    clear_ptu_reference_cache()
    # The shift caches key on metadata paths, so replacing a reference in place
    # otherwise leaves the old shifts visible. The extraction caches also key on each
    # file's size and mtime and refresh on their own; clearing them here frees memory.
    from src.choose_shift import choose_shift_fit, choose_shift_fit_free
    from src.fov_extraction import (
        corrected_qpi_image,
        fov_extraction,
        qpi_fov_diagnostics,
    )

    choose_shift_fit.clear()
    choose_shift_fit_free.clear()
    fov_extraction.clear()
    corrected_qpi_image.clear()
    qpi_fov_diagnostics.clear()

def _inconsistent_selected(x):
    return f"Inconsistent {x} found for the selected channels. Please check the data."


def _none_selected(x):
    return f"No {x} found for the selected channels. Please check the data."


def _to_display_image(intensity_image, high_percentile=99.5):
    """Photon counts -> 8-bit grayscale for st.image, stretched from 0 to a percentile.

    Clipping at a high percentile rather than the max stops a handful of hot pixels from
    crushing the rest of the image to black. The floor stays at 0, not the minimum,
    because zero photons genuinely means no signal.
    """
    vmax = np.percentile(intensity_image, high_percentile)
    if vmax <= 0:  # a channel whose signal is all in the tail, or nothing at all
        vmax = intensity_image.max()
    if vmax <= 0:
        return np.zeros(intensity_image.shape, dtype=np.uint8)
    return (np.clip(intensity_image / vmax, 0, 1) * 255).astype(np.uint8)


def _render_channel_preview(fov_df, preview_images, available_channels, selected_channel, photons=True):
    """Thumbnails of every non-zero channel in the first FOV, so the channel assigned
    above can be checked against what the data actually looks like.

    Each channel is stretched independently so a dim one stays legible; the photon total
    in each caption carries the relative-brightness cue that independent stretching drops.
    Image planes pass ``photons=False``: their values need not be photons.
    """
    if preview_images is None:
        return  # 3D decay, or a read error check_raw_decay_data has already reported
    fov_name_col = get_fov_name_col()
    fov_label = fov_df.iloc[0][fov_name_col] if fov_name_col in fov_df.columns else fov_df.index[0]
    st.caption(f"First FOV: {fov_label}")
    preview_cols = st.columns(len(available_channels))
    for j, channel_no in enumerate(available_channels):
        if channel_no >= preview_images.shape[0]:
            continue
        intensity_image = preview_images[channel_no]
        with preview_cols[j]:
            # A channel can be all-zero in this FOV yet have signal in a later one, since
            # channel_has_signal ORs across FOVs: that shows up as black, "0 photons".
            marker = " \u2705" if channel_no == selected_channel else ""
            st.image(
                _to_display_image(intensity_image),
                width="stretch",
                caption=f"ch {channel_no + 1}{marker}" + (f" \u2014 {intensity_image.sum():,.0f} photons" if photons else ""),
            )


def _pick_channel(fov_df, channel_name, available_channels, preview_images, file_kind):
    """Write ``{channel}_channel``: the only available channel, or the one picked in the
    selectbox decay detectors and image planes share, above first-FOV thumbnails.

    ``file_kind`` ("decay" or "image") ends the label. Only decay thumbnails show photon
    totals, because image values need not be photons.
    """
    if len(available_channels) == 1:
        fov_df[f"{channel_name}_channel"] = available_channels[0]
        return
    human_readable_channel_nos = [channel_no + 1 for channel_no in available_channels]
    human_readable_channel_no = st.selectbox(f"Select the channel for {channel_name} {file_kind}", human_readable_channel_nos, key=f"{channel_name}_channel_selectbox")
    fov_df[f"{channel_name}_channel"] = human_readable_channel_no - 1
    _render_channel_preview(fov_df, preview_images, available_channels, human_readable_channel_no - 1, photons=file_kind == "decay")


def check_assign_channel_widget(fov_df, selected_channels, flim_decay_input_type, imaging_modalities, selected_ch_feature_extractors, duration=None, time_bins=None):
    error_msg = ""
    time_bins_list = []
    laser_rep_time_list = []
    fov_dimensions = {}  # imaging modality -> [(dims, channel_name)]; grids are compared within a modality only
    checked_decay_channels = []  # 3/4D channels whose decay files passed the raw-data check
    num_cols = len(selected_channels)
    cols = st.columns(num_cols)
    has_flim = has_3_4D_decay = has_intensity_only = False
    for i, (channel_key, channel_name) in enumerate(selected_channels.items()):
        imaging_modality = imaging_modalities[channel_key]
        if f"{channel_name}_Mask" in fov_df.columns:  # one mask rule for every modality, even one Step 1 reads no data for
            error_msg, _ = check_raw_mask_data(fov_df, channel_name)
            if error_msg != "":
                return error_msg, None
        if imaging_modality in ("Intensity-only", "QPI"):
            has_intensity_only = True
            image_file_type = "Intensity (2D)" if imaging_modality == "Intensity-only" else "QPI (2D)"
            error_msg, result = check_raw_intensity_data(fov_df, channel_name, image_file_type=image_file_type)
            if error_msg == "":
                dims, available_planes, preview_images = result
                fov_dimensions.setdefault(imaging_modality, []).append((dims, channel_name))
                with cols[i]:
                    _pick_channel(fov_df, channel_name, available_planes, preview_images, "image")
            else:
                return error_msg, None
        elif imaging_modality == "FLIM":
            if "prefitted" in flim_decay_input_type:
                feature_extractors = selected_ch_feature_extractors[channel_key]
                if "Lifetime fit" in feature_extractors and len(feature_extractors) == 1:
                    has_flim = False
                else:
                    has_flim = True
            else:
                has_flim = True

            if has_flim:
                decay_col_name = f"{channel_name}_Decay"
                if decay_col_name not in fov_df.columns:
                    return "Error: File paths for decay data are not provided.", None
                if flim_decay_input_type == "Decay (2D)":
                    if time_bins is None:
                        return "Error: Enter a laser rate above 0 MHz.", None
                    if time_bins < 10:
                        return (f"Error: One laser period holds only {time_bins} bins; at least 10 are needed. "
                                "Check the laser rate and bin width."), None
                    fov_df["duration"] = duration
                    error_msg, columns = check_raw_2D_decay_data(fov_df, channel_name, time_bins)
                    if error_msg != "":
                        return error_msg, None
                    time_bins_list.append(time_bins)
                    # The readers check every file against it and keep the first time_bins values.
                    fov_df[f"{channel_name}_decay_columns"] = columns
                    if f"{channel_name}_IRF" in fov_df.columns:
                        for irf_path in fov_df[f"{channel_name}_IRF"].dropna().unique():
                            # prepare_extraction checks a PTU IRF's timing from its header.
                            if Path(irf_path).suffix.lower() != ".ptu":
                                error_msg = _check_text_irf(str(irf_path), channel_name, time_bins, columns)
                                if error_msg != "":
                                    return error_msg, None
                else: # 3/4D decay
                    has_3_4D_decay = True
                    with cols[i]:
                        error_msg, available_channels, shape, laser_rep_time, preview_images = check_raw_decay_data(fov_df, channel_name)
                        if error_msg == "":
                            _pick_channel(fov_df, channel_name, available_channels, preview_images, "decay")
                            time_bins_list.append(shape[-1])
                            fov_dimensions.setdefault("FLIM", []).append((shape[:-1], channel_name))
                            laser_rep_time_list.append(laser_rep_time)
                            checked_decay_channels.append(channel_name)
                        else:
                            return error_msg, None
        else:
            return f"Error: Unknown imaging modality '{imaging_modality}' for {channel_name}.", None

    if len(set(time_bins_list)) > 1:
        return _inconsistent_selected("time bins"), None
    elif len(time_bins_list) == 0:
        if has_flim:
            return _none_selected("time bins"), None
    else:
        fov_df["time_bins"] = time_bins_list[0]

    if len(set(laser_rep_time_list)) > 1:
        return _inconsistent_selected("laser rep time"), None
    elif len(laser_rep_time_list) == 0:
         # in 2d decay, the laser rep time is given by the user, so no way to check it here
        if has_3_4D_decay:
            return _none_selected("laser rep time"), None
    else:
        fov_df["duration"] = laser_rep_time_list[0]

    # Grids must agree within a modality; channels of different modalities may differ
    # (the neutrophil fixture pairs 256² FLIM with 552² QPI). Nothing downstream reads
    # these columns; they document the acquisition.
    for modality, entries in fov_dimensions.items():
        if len({dims for dims, _ in entries}) > 1:
            listed = ", ".join(f"{name} {dims}" for dims, name in entries)
            return f"Inconsistent fov spatial dimensions found for the {modality} channels: {listed}. Please check the data.", None
        column = "fov_dimensions" if modality == "FLIM" else f"fov_dimensions_{modality}"
        # Store as string to avoid hashing issues in caching
        fov_df[column] = [str(entries[0][0])] * len(fov_df)
    if not fov_dimensions and (has_intensity_only or has_3_4D_decay):
        return _none_selected("fov dimensions"), None

    # One notice below the channel row: files whose repeated frames were summed,
    # listed once even when channels share a multi-detector file.
    frame_warning = decay_frame_warning(fov_df, checked_decay_channels)
    if frame_warning:
        st.warning(frame_warning)

    return error_msg, fov_df

def lifetime_data_config_widget(selected_feature_extractors, input_type):
    fit_free = False
    duration = time_bins = laser_rate = None
    for _, extractors in selected_feature_extractors.items():
        if "Lifetime fit free" in extractors:
            fit_free = True
    if input_type == "Decay (2D)":
        cols = st.columns(2)
        with cols[0]:
            laser_rate = laser_rate_input("Laser rate **(MHz)**", get_default_laser_rate(input_type), key="2D_decay_laser_rate")
        with cols[1]:
            bin_width = bin_width_input("Bin width **(ps)**", get_default_2D_decay_bin_width(), key="2D_decay_bin_width")
        if laser_rate > 0:
            time_bins, duration = decay_2d_time_axis(laser_rate, bin_width)
        if not fit_free:
            laser_rate = None  # The page reads a rate as fit-free being on.
    else:
        if fit_free:
            default_laser_rate = get_default_laser_rate(input_type)
            laser_rate = laser_rate_input("Laser rate **(MHz)**", default_laser_rate, key="laser_rate")
    return duration, time_bins, laser_rate
