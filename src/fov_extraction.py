import numpy as np
import pandas as pd
import streamlit as st
from phasorpy import lifetime, phasor
from scipy import ndimage
from skimage.measure import regionprops

from src.cell_texture import granularity, mass_displacement, radial_distribution
from src.config import FIT_FREE_BACKGROUND_METHODS
from src.decay_io import read_decay
from src.file_io import (
    file_identity,
    get_decay_curves,
    get_irf,
    get_lifetime_standard,
    input_file_identities,
    load_image,
    load_mask,
)
from src.fit import fit_curves
from src.fit_helper import (
    create_progress_callback,
    forward_pass,
    irf_shift,
    reduced_chi_square,
)
from src.qpi import (
    DRY_MASS_SUFFIXES,
    SPATIAL_TEXTURE_SUFFIXES,
    cell_features,
    correct_background,
    diagnostics,
    strip_check,
    to_um,
)


def get_offset(decay_curve):
    """Estimate background as the mean of the last 10% of decay bins.

    The late-time tail is assumed to contain flat background after fluorescence decays.
    """
    tail_bins_percentile = 90  # tail = bins from the 90% mark onward (last 10%)

    total_bins = len(decay_curve)
    tail_start_bin = int(total_bins * tail_bins_percentile / 100)

    # Mean of the last 10% of bins
    tail_segment = decay_curve[tail_start_bin:]
    tail_mean = np.mean(tail_segment)

    return tail_mean

def get_prerise_offset(decay_curve):
    """Estimate background as the median of the bins before the decay rises.

    Port of FLIMKit's ``estimate_bg`` (flimkit/FLIM/fit_tools.py): the median of
    ``decay[:peak - 5]``, the bins that stop 5 short of the peak. When the peak is in
    the first 10 bins, fewer than 5 qualify and the last 30 bins are used instead.
    Never below 0, so a low-count decay whose pre-rise bins are mostly 0 gives 0.
    """
    end = max(0, int(np.argmax(decay_curve)) - 5)
    region = decay_curve[:end] if end >= 5 else decay_curve[-30:]
    return max(float(np.median(region)), 0.0)

def extract_texture_features_from_arrays(intensity_image, mask, fov_name, feature_prefix):
    """Per-cell intensity-texture features, cropping each ROI to its bounding box.

    Cropping avoids a full-frame morphological opening per cell. Pad by twice
    the largest granularity radius to cover erosion followed by dilation and
    preserve full-frame results. Reapply the cell mask to exclude neighboring cells.
    """
    # As qpi.to_um does: signed integers wrap in granularity's subtraction, float16 crashes the opening.
    intensity_image = np.asarray(intensity_image, dtype=np.float64)
    granularity_values = [1, 3, 5, 7]
    radial_distribution_values = [1, 2, 3, 4]
    pad = 2 * max(granularity_values)

    mask_ids = np.unique(mask)
    mask_ids = mask_ids[mask_ids != 0]

    # One bbox slice per label (indexed by label-1); None for absent labels.
    bbox_slices = ndimage.find_objects(mask.astype(np.intp))
    height, width = mask.shape

    single_cell_texture_features_fov = {}
    for mask_id in mask_ids:
        bbox = bbox_slices[mask_id - 1]
        if bbox is None:
            continue
        y0 = max(bbox[0].start - pad, 0)
        y1 = min(bbox[0].stop + pad, height)
        x0 = max(bbox[1].start - pad, 0)
        x1 = min(bbox[1].stop + pad, width)
        sub_mask = mask[y0:y1, x0:x1] == mask_id
        cell_image = intensity_image[y0:y1, x0:x1] * sub_mask

        cell_id = f"{fov_name}_{mask_id}"
        feats = {}
        feats[f"{feature_prefix}intensity_sum"] = np.sum(cell_image)
        for n in granularity_values:
            feats[f"{feature_prefix}granularity_{n}"] = granularity(cell_image, n)
        for ring_number in radial_distribution_values:
            feats[f"{feature_prefix}radial_distribution_ring{ring_number}"] = radial_distribution(cell_image, ring_number)
        feats[f"{feature_prefix}mass_displacement"] = mass_displacement(cell_image)
        single_cell_texture_features_fov[cell_id] = feats

    return pd.DataFrame.from_dict(single_cell_texture_features_fov, orient="index")

def get_intensity_texture_features(metadata, channel_name, fov_col_name, mask, input_type):
    feature_prefix = f"Intensity texture_{channel_name}: "
    fov_name = metadata[fov_col_name]
    # get the intensity image from the metadata
    if input_type == "Intensity (2D)":
        try:
            intensity_image = load_image(metadata[f"{channel_name}_Intensity (2D)"], int(metadata.get(f"{channel_name}_channel", -1)))
        except Exception as e:
            return f"Error reading the {channel_name} intensity image: {metadata[f'{channel_name}_Intensity (2D)']}: {e}", pd.DataFrame()
    elif "Decay (3/4D)" in input_type:
        try:
            decay_path = metadata[f"{channel_name}_Decay"]
            channel_no = metadata[f"{channel_name}_channel"]
            error_msg, decay = read_decay(decay_path, channel_no)
            if error_msg != "":
                return error_msg, pd.DataFrame()
            if len(decay.shape) != 3:
                return f"Error: {channel_name} decay file is not a 3D array", pd.DataFrame()
        except Exception as e:
            return f"Error reading the {channel_name} decay file: {metadata[f'{channel_name}_Decay']}: {e}", pd.DataFrame()
        intensity_image = np.sum(decay, axis=-1)
    else:
        return f"Error: Unsupported input type '{input_type}' for intensity texture features on {channel_name}.", pd.DataFrame()
    if intensity_image.shape != mask.shape:
        return f"Error: {channel_name} intensity image has a different shape than the mask: {intensity_image.shape} != {mask.shape}", pd.DataFrame()
    single_cell_texture_features_fov = extract_texture_features_from_arrays(intensity_image, mask, fov_name, feature_prefix)
    return "", single_cell_texture_features_fov

def get_intensity_morphology_features(metadata, channel_name, fov_col_name, mask):
    # get mask morphology features
    feature_prefix = f"Intensity morphology_{channel_name}: "
    mask_morphology_features = ["area", "perimeter", "solidity", "eccentricity", "major_axis_length", "minor_axis_length", "circularity"]

    mask_props = regionprops(label_image=mask)  # file_io.load_mask has made it integer labels

    fov_name = metadata[fov_col_name]
    single_cell_morph_features_fov = {}
    for region in mask_props:
        cell_id = f"{fov_name}_{region.label}"
        if cell_id not in single_cell_morph_features_fov:
            single_cell_morph_features_fov[cell_id] = {}
        # regionprops centroids use (row, column), corresponding to (y, x).
        single_cell_morph_features_fov[cell_id][f'{channel_name}_centroid_x'] = region.centroid[1]
        single_cell_morph_features_fov[cell_id][f'{channel_name}_centroid_y'] = region.centroid[0]
        perimeter = region.perimeter  # regionprops recomputes it on every access
        for feature in mask_morphology_features:
            # Indexing resolves axis-length aliases that RegionProperties iteration omits.
            if feature == "circularity":
                # Not a regionprops property at all — derived from two that are.
                value = 4 * np.pi * region.area / perimeter**2 if perimeter > 0 else 0
            elif feature == "perimeter":
                value = perimeter
            else:
                value = region[feature]
            single_cell_morph_features_fov[cell_id][f"{feature_prefix}{feature}"] = value
    single_cell_morph_features_fov = pd.DataFrame.from_dict(single_cell_morph_features_fov, orient='index')
    return "", single_cell_morph_features_fov

def _without_failures(cached, *args):
    """Call a cached ``(error_msg, result)`` function and drop a failure from its cache.

    A read that fails once, say on a dropped network share, is then retried on the next
    run instead of being served from the cache until a rescan.
    """
    result = cached(*args)
    if result[0]:
        cached.clear(*args)
    return result


# max_entries bounds the memory: each entry holds four full-resolution arrays (~6 MB at 552²,
# ~80 MB at 2048²). The diagnostics cache below stays unbounded; it holds small dicts.
@st.cache_data(show_spinner="Correcting QPI background...", max_entries=4)
def _corrected_qpi_image_cached(wavefront_path, mask_path, opd_unit, method, degree, expand_pct, channel, input_files, foreground_path=None):
    """Body of ``corrected_qpi_image``; ``input_files`` is every input file's identity on disk."""
    try:
        image = load_image(wavefront_path, channel)
    except Exception as e:  # noqa: BLE001
        return f"Error reading the QPI image {wavefront_path}: {e}", None
    try:
        mask = load_mask(mask_path)
    except Exception as e:  # noqa: BLE001
        return f"Error reading the mask file {mask_path}: {e}", None
    if image.ndim != 2 or image.shape != mask.shape:
        return f"Error: QPI image {wavefront_path} has shape {image.shape} but its mask has shape {mask.shape}", None
    foreground = None
    if foreground_path is not None:
        # Not load_mask: a foreground mask marks one region, so 1-bit black and white is its usual form.
        try:
            foreground = load_image(foreground_path) > 0
        except Exception as e:  # noqa: BLE001
            return f"Error reading the foreground mask {foreground_path}: {e}", None
        if foreground.shape != image.shape:
            return f"Error: QPI image {wavefront_path} has shape {image.shape} but its foreground mask has shape {foreground.shape}", None
    settings = {"method": method, "degree": degree, "expand_pct": expand_pct}
    try:
        corrected, surface, exclusion, info = correct_background(to_um(image, opd_unit), mask, settings, foreground)
    except (TypeError, ValueError) as e:
        return f"Error: Background correction failed for {wavefront_path}: {e}", None
    return "", (corrected, surface, exclusion, mask, info)


def _qpi_input_files(wavefront_path, mask_path, foreground_path):
    return tuple(file_identity(path) for path in (wavefront_path, mask_path, foreground_path) if path is not None)


def corrected_qpi_image(wavefront_path, mask_path, opd_unit, method, degree, expand_pct, channel=-1, foreground_path=None):
    """Load one QPI FOV and correct its background.

    ``foreground_path`` is the optional foreground mask whose outside is the background;
    without it the cell mask's outside is. ``(error_msg, (corrected_um, surface_um, exclusion,
    mask, info))``. Cached on the paths and their size and mtime, the unit, the four settings and the plane: everything it
    reads, so the calibration preview and the extraction share one computation per FOV and
    an overwritten file is read again without a rescan. Failures are not kept.
    """
    files = _qpi_input_files(wavefront_path, mask_path, foreground_path)
    return _without_failures(_corrected_qpi_image_cached, wavefront_path, mask_path, opd_unit, method, degree, expand_pct, channel, files, foreground_path)


corrected_qpi_image.clear = _corrected_qpi_image_cached.clear   # Rescan and tests clear through the public name


@st.cache_data(show_spinner="Checking the background next to the cells...")
def _qpi_fov_diagnostics_cached(wavefront_path, mask_path, opd_unit, method, degree, expand_pct, channel, input_files, foreground_path=None):
    """Body of ``qpi_fov_diagnostics``; same key as ``_corrected_qpi_image_cached``."""
    error_msg, result = corrected_qpi_image(wavefront_path, mask_path, opd_unit, method, degree, expand_pct, channel, foreground_path)
    if error_msg:
        return error_msg, None
    corrected, surface, exclusion, mask, info = result
    settings = {"method": method, "degree": degree, "expand_pct": expand_pct}
    return "", {**diagnostics(corrected, mask, info), "strip_percentiles_nm": strip_check(corrected + surface, exclusion, settings)}


def qpi_fov_diagnostics(wavefront_path, mask_path, opd_unit, method, degree, expand_pct, channel=-1, foreground_path=None):
    """Calibration readouts for one FOV (``qpi.diagnostics`` plus ``qpi.strip_check``); ``(error_msg, dict)``.

    Same key as ``corrected_qpi_image``, which it calls, so the arrays are computed once; the
    strip check builds one more surface.
    """
    files = _qpi_input_files(wavefront_path, mask_path, foreground_path)
    return _without_failures(_qpi_fov_diagnostics_cached, wavefront_path, mask_path, opd_unit, method, degree, expand_pct, channel, files, foreground_path)


qpi_fov_diagnostics.clear = _qpi_fov_diagnostics_cached.clear


def get_qpi_features(corrected_um, mask, fov_name, channel_name, constants, selected_feature_extractors):
    """Per-cell Dry-mass statistics and Spatial texture columns for one QPI channel.

    ``corrected_um`` is the background-corrected OPD in micrometres; ``constants`` holds the
    channel's ``pixel_size_um`` and ``alpha_um3_per_pg``. Shaped like
    ``get_intensity_texture_features``: ``(error_msg, DataFrame)`` indexed by
    ``"{fov_name}_{label}"``. Pixels are selected by label, never by multiplying with the
    mask, so signed values survive (the texture helpers infer cells from pixels > 0).
    """
    groups = [("Dry-mass statistics", DRY_MASS_SUFFIXES), ("Spatial texture", SPATIAL_TEXTURE_SUFFIXES)]
    groups = [(name, suffixes) for name, suffixes in groups if name in selected_feature_extractors]
    if not groups:
        return "", pd.DataFrame()
    if corrected_um.shape != mask.shape:
        return f"Error: {channel_name} wavefront image has a different shape than the mask: {corrected_um.shape} != {mask.shape}", pd.DataFrame()
    try:
        per_cell = cell_features(corrected_um, mask, constants["pixel_size_um"], constants["alpha_um3_per_pg"])
    except (KeyError, TypeError, ValueError) as e:
        return f"Error computing QPI features for {channel_name}: {e}", pd.DataFrame()
    if not per_cell:
        return _NO_CELLS_IN_MASK, pd.DataFrame()
    rows = {
        f"{fov_name}_{label}": {
            f"{name}_{channel_name}: {suffix}": feats[suffix]
            for name, suffixes in groups for suffix in suffixes
        }
        for label, feats in per_cell.items()
    }
    return "", pd.DataFrame.from_dict(rows, orient="index")

_NO_CELLS_IN_MASK = "Error: No cells found in the mask"


def _shifted_irf_missing(channel_name):
    return f"Error: Shifted IRF is not provided for {channel_name}"


def _invalid_total_amp_warning(cell_id):
    return f"Warning: {cell_id} has an invalid total amplitude (fit failed or zero signal); derived lifetimes set to NaN. "


def _read_fail_msg(channel_name, comp, path, e):
    return f"Error: failed to read the {channel_name} {comp} file: {path}: {e}"


def _shape_mismatch_msg(channel_name, comp, shape, mask_shape):
    return f"Error: {channel_name} {comp} file has a different shape than the mask file: {shape} != {mask_shape}"


def _load_masked_component(metadata, channel_name, comp, column, mask):
    """Load an SPCImage component, mask zero (thresholded/background) pixels to NaN,
    and check its shape against the mask. Returns (error_msg, masked_array);
    error_msg is "" on success."""
    try:
        arr = load_image(metadata[column])
        arr = np.ma.masked_array(arr, mask=arr == 0, fill_value=np.nan)
    except Exception as e:
        return _read_fail_msg(channel_name, comp, metadata[column], e), None
    if mask.shape != arr.shape:
        return _shape_mismatch_msg(channel_name, comp, arr.shape, mask.shape), None
    return "", arr


def extract_spcimage_fit_results(metadata, channel_name, num_components, fov_colname):

    if num_components > 3 or num_components < 1:
        return f"Error: {num_components} are not yet supported. ", pd.DataFrame()

    fit_feature_prefix = f"Lifetime fit_{channel_name}: "
    intensity_images = {}

    try:
        mask = load_mask(metadata[f"{channel_name}_Mask"])
    except Exception as e:
        return _read_fail_msg(channel_name, "mask", metadata[f"{channel_name}_Mask"], e), pd.DataFrame()

    err, t1 = _load_masked_component(metadata, channel_name, "t1", f"{channel_name}_SPCImage t1", mask)
    if err:
        return err, pd.DataFrame()

    intensity_images[f"{fit_feature_prefix}t1"] = t1

    if num_components >= 2:
        err, a1 = _load_masked_component(metadata, channel_name, "a1", f"{channel_name}_a1", mask)
        if err:
            return err, pd.DataFrame()
        err, t2 = _load_masked_component(metadata, channel_name, "t2", f"{channel_name}_t2", mask)
        if err:
            return err, pd.DataFrame()

        intensity_images[f"{fit_feature_prefix}a1"] = a1
        intensity_images[f"{fit_feature_prefix}t2"] = t2
        if num_components == 2:
            intensity_images[f"{channel_name}_a2"] = 100 - a1

    if num_components == 3:
        err, a2 = _load_masked_component(metadata, channel_name, "a2", f"{channel_name}_a2", mask)
        if err:
            return err, pd.DataFrame()
        err, t3 = _load_masked_component(metadata, channel_name, "t3", f"{channel_name}_t3", mask)
        if err:
            return err, pd.DataFrame()

        intensity_images[f"{fit_feature_prefix}a2"] = a2
        intensity_images[f"{fit_feature_prefix}t3"] = t3
        intensity_images[f"{channel_name}_a3"] = 100 - a1 - a2

    # Emit mean lifetimes only for multiple components; for one component both equal t1.
    if num_components >= 2:
        if num_components == 2:
            tm = (a1 / 100 * t1) + ((100 - a1) / 100 * t2)
            alpha1 = a1 / 100.0
            alpha2 = (100.0 - a1) / 100.0
            tm_iw = (alpha1 * (t1 ** 2) + alpha2 * (t2 ** 2)) / tm
        else:
            tm = (a1 / 100 * t1) + (a2 / 100 * t2) + ((100 - a1 - a2) / 100 * t3)
            alpha1 = a1 / 100.0
            alpha2 = a2 / 100.0
            alpha3 = (100.0 - a1 - a2) / 100.0
            tm_iw = (alpha1 * (t1 ** 2) + alpha2 * (t2 ** 2) + alpha3 * (t3 ** 2)) / tm

        intensity_images[f"{fit_feature_prefix}tm"] = tm
        intensity_images[f"{fit_feature_prefix}tm_iw"] = tm_iw

    # Get unique region labels from the mask (excluding background label 0)
    unique_labels = np.unique(mask)
    unique_labels = unique_labels[unique_labels != 0]

    if len(unique_labels) == 0:
        return _NO_CELLS_IN_MASK, pd.DataFrame()

    image_name = metadata[fov_colname]
    single_cell_features_img = {}

    # Calculate mean intensity for each region and each intensity image
    for region_label in unique_labels:
        cell_id = f"{image_name}_{region_label}"
        single_cell_features_img[cell_id] = {}

        for prop_name, intensity_image in intensity_images.items():
            region_mask = (mask == region_label)
            region_intensities = intensity_image[region_mask]
            mean_intensity = np.ma.average(region_intensities)
            # Convert masked array to regular array with NaN for masked values
            mean_intensity = np.nan if np.ma.is_masked(mean_intensity) else float(mean_intensity)
            single_cell_features_img[cell_id][prop_name] = mean_intensity

    single_cell_fit_features_fov = pd.DataFrame(single_cell_features_img).T
    if single_cell_fit_features_fov.empty:
        return _NO_CELLS_IN_MASK, pd.DataFrame()

    return "", single_cell_fit_features_fov

def extract_fit_results(channel_name, decay_curves, results, num_components, shifted_irf, time_axis, start, end, fixed_lifetimes=None):
    """
    Return channel fit warnings and per-cell feature dictionaries.

    Args:
        channel_name: channel label used in feature-column names
        decay_curves: dict of cell_id -> decay curve
        results: fitting result dictionary from fit_curves
        num_components: number of fitting components
        shifted_irf: the shifted IRF used for fitting
        time_axis: time axis array
        start: start time gate index
        end: end time gate index
        fixed_lifetimes: dict of fixed lifetime values
    """
    single_cell_features_fov = {}
    fit_feature_prefix = f"Lifetime fit_{channel_name}: "
    num_fixed = sum(1 for v in (fixed_lifetimes or {}).values() if v is not None and v > 0)
    num_free_params = num_components * 2 + 1 - num_fixed  # k amps + k taus + offset, minus fixed
    warning_msg = ""
    # Report an all-zero IRF once per channel; its fit parameters are NaN.
    irf_degenerate = shifted_irf is not None and not np.any(shifted_irf)
    if irf_degenerate:
        warning_msg += f"Channel {channel_name}: IRF is all zeros — lifetime fit features set to NaN. "
    for i, cell_id in enumerate(decay_curves.keys()):
        if cell_id not in single_cell_features_fov:
            single_cell_features_fov[cell_id] = {}
        # Raw amplitudes and offsets use uncategorized feature names.
        single_cell_features_fov[cell_id][f"{channel_name}_amp1"] = results["amp1"][i]
        single_cell_features_fov[cell_id][f"{fit_feature_prefix}t1"] = results["t1"][i] * 1000  # Convert to ps
        single_cell_features_fov[cell_id][f"{channel_name}_offset"] = results["offset"][i]
        # Compute reduced chi-square from fitted curve
        fitted_curve = forward_pass(
            amp1=results["amp1"][i], t1=results["t1"][i], offset=results["offset"][i],
            shifted_irf=shifted_irf, time_axis=time_axis,
            amp2=results["amp2"][i] if num_components > 1 else None,
            t2=results["t2"][i] if num_components > 1 else None,
            amp3=results["amp3"][i] if num_components > 2 else None,
            t3=results["t3"][i] if num_components > 2 else None,
        )
        single_cell_features_fov[cell_id][f"{channel_name}_reduced_chi_square"] = reduced_chi_square(
            fitted_curve, decay_curves[cell_id], start, end, num_free_params
        )
        if num_components == 2:
            single_cell_features_fov[cell_id][f"{channel_name}_amp2"] = results["amp2"][i]
            single_cell_features_fov[cell_id][f"{fit_feature_prefix}t2"] = results["t2"][i] * 1000  # Convert to ps
            # Calculate alpha values
            amp1, amp2 = results["amp1"][i], results["amp2"][i]
            total_amp = amp1 + amp2
            # Fractions and derived lifetimes require a finite, nonzero total amplitude.
            if not np.isfinite(total_amp) or total_amp == 0:
                if not irf_degenerate:
                    warning_msg += _invalid_total_amp_warning(cell_id)
                continue
            alpha1 = amp1 / total_amp
            alpha2 = amp2 / total_amp
            a1_pct = alpha1 * 100
            single_cell_features_fov[cell_id][f"{fit_feature_prefix}a1"] = a1_pct
            single_cell_features_fov[cell_id][f"{channel_name}_a2"] = 100 - a1_pct
            # Calculate means in ns, then convert output lifetimes to ps.
            t1_val = results["t1"][i]
            t2_val = results["t2"][i]
            tm_ns = alpha1 * t1_val + alpha2 * t2_val
            single_cell_features_fov[cell_id][f"{fit_feature_prefix}tm"] = tm_ns * 1000
            single_cell_features_fov[cell_id][f"{fit_feature_prefix}tm_iw"] = (
                ((alpha1 * (t1_val ** 2) + alpha2 * (t2_val ** 2)) / tm_ns) * 1000 if tm_ns != 0 else 0.0
            )

        elif num_components == 3:
            single_cell_features_fov[cell_id][f"{channel_name}_amp2"] = results["amp2"][i]
            single_cell_features_fov[cell_id][f"{fit_feature_prefix}t2"] = results["t2"][i] * 1000  # Convert to ps
            single_cell_features_fov[cell_id][f"{channel_name}_amp3"] = results["amp3"][i]
            single_cell_features_fov[cell_id][f"{fit_feature_prefix}t3"] = results["t3"][i] * 1000  # Convert to ps
            # Calculate alpha values for 3 components
            amp1, amp2, amp3 = results["amp1"][i], results["amp2"][i], results["amp3"][i]
            total_amp = amp1 + amp2 + amp3
            # Fractions and derived lifetimes require a finite, nonzero total amplitude.
            if not np.isfinite(total_amp) or total_amp == 0:
                if not irf_degenerate:
                    warning_msg += _invalid_total_amp_warning(cell_id)
                continue
            alpha1 = amp1 / total_amp
            alpha2 = amp2 / total_amp
            alpha3 = amp3 / total_amp
            a1_pct = alpha1 * 100
            a2_pct = alpha2 * 100
            single_cell_features_fov[cell_id][f"{fit_feature_prefix}a1"] = a1_pct
            single_cell_features_fov[cell_id][f"{fit_feature_prefix}a2"] = a2_pct
            single_cell_features_fov[cell_id][f"{channel_name}_a3"] = 100 - a1_pct - a2_pct
            t1_val = results["t1"][i]
            t2_val = results["t2"][i]
            t3_val = results["t3"][i]
            # Calculate mean lifetime for 3 components (in original units, not converted)
            tm_ns = alpha1 * t1_val + alpha2 * t2_val + alpha3 * t3_val
            single_cell_features_fov[cell_id][f"{fit_feature_prefix}tm"] = tm_ns * 1000
            # Calculate intensity weighted average lifetime for 3 components (in original units, not converted)
            single_cell_features_fov[cell_id][f"{fit_feature_prefix}tm_iw"] = (
                ((alpha1 * (t1_val ** 2) + alpha2 * (t2_val ** 2) + alpha3 * (t3_val ** 2)) / tm_ns) * 1000 if tm_ns != 0 else 0.0
            )

    return warning_msg, single_cell_features_fov

def get_raw_phasor(decay_curve, h, w, time_axis=None, full_period=False):
    # Decays with no positive total (possible without clipping) have undefined phasor coordinates.
    total = np.sum(decay_curve)
    if total <= 0:
        return np.nan, np.nan
    # the truncated time axis case
    if not full_period:
        g_raw = np.dot(np.transpose(decay_curve) , np.cos(h*w*time_axis)) / total
        s_raw = np.dot(np.transpose(decay_curve) , np.sin(h*w*time_axis)) / total
    else:
        _, g_raw, s_raw = phasor.phasor_from_signal(decay_curve, harmonic=h)
    return g_raw, s_raw

def extract_fit_free_results(channel_name, decay_curves, laser_rate, duration, calibration_method, shifted_irf=None,fluorescence_lifetime_standard_image=None, fluorescence_lifetime_standard_lifetime=None, fluorescence_lifetime_standard_time_axis=None, background_method="Tail mean"):
    """Return an error and per-cell calibrated phasor features for a channel.

    ``background_method`` is one of ``config.FIT_FREE_BACKGROUND_METHODS``.
    """
    if background_method not in FIT_FREE_BACKGROUND_METHODS:
        return f"Error: unknown fit-free background {background_method!r} for {channel_name}", pd.DataFrame()
    if len(decay_curves) == 0:
        return f"Error: No decay curves found for {channel_name}", pd.DataFrame()

    fit_free_feature_prefix = f"Lifetime fit free_{channel_name}: "
    single_cell_features_fov = {}

    # Pre-calculate time_axis and w for reuse across all decay curves
    time_axis = None
    w = 2*np.pi*laser_rate
    full_period = np.isclose(laser_rate * duration, 1.0, rtol=1e-5, atol=1e-5)
    if not full_period:
        # Use the first decay curve to determine time_bins
        first_decay_curve = next(iter(decay_curves.values()))
        time_bins = len(first_decay_curve)
        period = duration / time_bins
        time_axis = np.linspace(0, (time_bins - 1) * period, time_bins, dtype=np.float64)

    if calibration_method == "Fluorescence Lifetime Standard":
        if fluorescence_lifetime_standard_time_axis is None:
            return "Error: Fluorescence lifetime standard time axis is not provided", pd.DataFrame()
        try:
            if not full_period:
                phi = w * time_axis
                ref_mean, ref_real, ref_imag = phasor.phasor_from_signal(fluorescence_lifetime_standard_image, axis=fluorescence_lifetime_standard_time_axis, sample_phase=phi, use_fft=False)
                # Explicit sample phases include the harmonic; PhasorPy
                # requires harmonic=1 when sample_phase is supplied.
                ref_mean_2nd, ref_real_2nd, ref_imag_2nd = phasor.phasor_from_signal(
                    fluorescence_lifetime_standard_image,
                    axis=fluorescence_lifetime_standard_time_axis,
                    sample_phase=2 * phi, harmonic=1, use_fft=False,
                )
            else:
                ref_mean, ref_real, ref_imag = phasor.phasor_from_signal(fluorescence_lifetime_standard_image, axis=fluorescence_lifetime_standard_time_axis)
                ref_mean_2nd, ref_real_2nd, ref_imag_2nd = phasor.phasor_from_signal(
                    fluorescence_lifetime_standard_image,
                    axis=fluorescence_lifetime_standard_time_axis, harmonic=2,
                )
        except Exception as e:
            return f"Error calculating the phasor of fluorescence lifetime standard: {e}", pd.DataFrame()
    else:
        if shifted_irf is not None:
            # calculate the phasor of irf
            g_irf, s_irf = get_raw_phasor(shifted_irf, h=1,  w=w, time_axis=time_axis, full_period=full_period)
            g_irf_2nd, s_irf_2nd = get_raw_phasor(shifted_irf, h=2,  w=w, time_axis=time_axis, full_period=full_period)
        else:
            return _shifted_irf_missing(channel_name), pd.DataFrame()
    for cell_id, decay_curve in decay_curves.items():
        if cell_id not in single_cell_features_fov:
            single_cell_features_fov[cell_id] = {}

        # Negative bins stay: clipping noise around zero adds counts and biases the phasor.
        if background_method == "Tail mean":
            decay_curve = decay_curve - get_offset(decay_curve)
        elif background_method == "Pre-rise median":
            decay_curve = decay_curve - get_prerise_offset(decay_curve)

        # Calculate raw phasor coordinates.
        g_raw, s_raw = get_raw_phasor(decay_curve, h=1, w=w, time_axis=time_axis, full_period=full_period)
        g_raw_2nd, s_raw_2nd = get_raw_phasor(decay_curve, h=2, w=w, time_axis=time_axis, full_period=full_period)

        if calibration_method == "Fluorescence Lifetime Standard":
            # PhasorPy expects MHz; laser_rate is in GHz for the ns time axis.
            G, S = lifetime.phasor_calibrate(g_raw, s_raw, ref_mean, ref_real, ref_imag, frequency=laser_rate * 1000, lifetime=fluorescence_lifetime_standard_lifetime)
            G_2nd, S_2nd = lifetime.phasor_calibrate(g_raw_2nd, s_raw_2nd, ref_mean_2nd, ref_real_2nd, ref_imag_2nd, frequency=laser_rate * 1000, lifetime=fluorescence_lifetime_standard_lifetime, harmonic=2)
        else:
            G, S = phasor.phasor_divide(g_raw, s_raw, g_irf, s_irf)
            G_2nd, S_2nd = phasor.phasor_divide(g_raw_2nd, s_raw_2nd, g_irf_2nd, s_irf_2nd)

        phi = np.arctan2(S, G)
        mod = np.sqrt(G**2 + S**2)
        tau_phase = 1/w * np.tan(phi)
        if mod > 0 and mod < 1:
            tau_mod = 1/w * np.sqrt(1/mod**2 - 1)
        else:
            tau_mod = np.nan
        single_cell_features_fov[cell_id][f"{fit_free_feature_prefix}G(1st)"] = G
        single_cell_features_fov[cell_id][f"{fit_free_feature_prefix}S(1st)"] = S
        single_cell_features_fov[cell_id][f"{fit_free_feature_prefix}Tau_phase"] = tau_phase
        single_cell_features_fov[cell_id][f"{fit_free_feature_prefix}Tau_mod"] = tau_mod
        single_cell_features_fov[cell_id][f"{fit_free_feature_prefix}G(2nd)"] = G_2nd
        single_cell_features_fov[cell_id][f"{fit_free_feature_prefix}S(2nd)"] = S_2nd

    return "", single_cell_features_fov

def extract_intensity_sum_2d(channel_name, decay_curves, single_cell_features_fov):
    intensity_sum_feature_name = f"Intensity texture_{channel_name}: intensity_sum"
    for _, cell_id in enumerate(decay_curves.keys()):
        single_cell_features_fov[cell_id][intensity_sum_feature_name] = np.sum(decay_curves[cell_id])
    return single_cell_features_fov


def extract_lifetime_features(metadata, channel_name, input_type, fit, fit_free, fov_col_name, calibration_method=None, fluorescence_lifetime_standard_image=None, fluorescence_lifetime_standard_lifetime=None, fluorescence_lifetime_standard_time_axis=None, fixed_lifetimes=None, background_method="Tail mean"):
    need_to_fit = False
    shifted_irf = None
    shift_required = (
        (fit and "prefitted" not in input_type)
        or (fit_free and calibration_method != "Fluorescence Lifetime Standard")
    )

    if "prefitted" not in input_type or fit_free:
        time_bins = metadata["time_bins"]
        duration = metadata["duration"]
        # get the decay curves and irf
        error_msg, decay_curves = get_decay_curves(metadata, input_type, channel_name, time_bins, shift=False)
        if error_msg != "":
            return error_msg, pd.DataFrame()

        shift_col = f"{channel_name}_shift"
        if shift_required and shift_col in metadata.index:
            error_msg, irf = get_irf(metadata, channel_name, time_bins)
            if error_msg != "":
                return error_msg, pd.DataFrame()
            raw_shift = metadata[shift_col]
            try:
                shifted_irf = irf_shift(irf, raw_shift)
            except ValueError:
                fov_name = metadata.get(fov_col_name, "unknown")
                return (
                    f"Error: Invalid shift for channel {channel_name} in {fov_col_name} {fov_name}: "
                    f"{raw_shift!r}. Re-run shift optimization and confirm calibration.",
                    pd.DataFrame(),
                )
        elif shift_required:
            fov_name = metadata.get(fov_col_name, "unknown")
            return f"Error: Shift column {shift_col} is missing for {fov_col_name} {fov_name}.", pd.DataFrame()
    if fit:
        try:
            num_components = metadata[f"{channel_name}_num_components"]
        except Exception as e:
            return f"Error: Number of components not found for {channel_name}: {e}", pd.DataFrame()
        if "prefitted" not in input_type:
            try:
                fitting_algo = metadata["fitting_algo"]
                start = metadata[f"{channel_name}_start"]
                end = metadata[f"{channel_name}_end"]
            except Exception as e:
                return f"Error: Fitting algorithm or start or end not found for {channel_name}: {e}", pd.DataFrame()
            need_to_fit = True
        else: # prefitted
            error_msg, single_cell_fit_features_fov = extract_spcimage_fit_results(metadata, channel_name, num_components, fov_col_name)
            if error_msg != "":
                return error_msg, pd.DataFrame()

    channel_container = st.empty()
    with channel_container.container():
        if "prefitted" not in input_type or fit_free:
            st.info(f"Extracting Lifetime Features (fitting/fit free) for {channel_name}: for {len(decay_curves)} cells...")
        channel_progress = st.progress(0)

    channel_progress_callback = create_progress_callback(channel_progress)
    if need_to_fit:
        results = fit_curves(duration, time_bins, list(decay_curves.values()), shifted_irf, num_components, fitting_algo, start=start, end=end, fixed_lifetimes=fixed_lifetimes, _progress_callback=channel_progress_callback)
        period = duration / time_bins
        time_axis = np.linspace(0, (time_bins - 1) * period, time_bins, dtype=np.float64)
        warning_msg, single_cell_fit_features_fov = extract_fit_results(channel_name, decay_curves, results, num_components, shifted_irf, time_axis, start, end, fixed_lifetimes)
        if warning_msg != "":
            st.warning(warning_msg)
        # convert to dataframe
        single_cell_fit_features_fov = pd.DataFrame.from_dict(single_cell_fit_features_fov, orient='index')
    channel_container.empty()  # Remove both text and progress bar when done
    if fit_free:
        try:
            laser_rate = metadata["laser_rate"]
        except (KeyError, TypeError):
            return "Error: laser_rate not found in metadata. Set it in the Numerical step before preparing extraction.", pd.DataFrame()
        if calibration_method is None:
            return f"Error: Calibration method is not provided for {channel_name}", pd.DataFrame()
        error_msg, single_cell_fit_free_features_fov = extract_fit_free_results(channel_name, decay_curves, laser_rate, duration, calibration_method, shifted_irf, fluorescence_lifetime_standard_image, fluorescence_lifetime_standard_lifetime, fluorescence_lifetime_standard_time_axis, background_method=background_method)
        if error_msg != "":
            return error_msg, pd.DataFrame()
        single_cell_fit_free_features_fov = pd.DataFrame.from_dict(single_cell_fit_free_features_fov, orient='index')
    if fit and fit_free:
        return "", pd.concat([single_cell_fit_features_fov, single_cell_fit_free_features_fov], axis=1)
    elif fit:
        return "", single_cell_fit_features_fov
    elif fit_free:
        return "", single_cell_fit_free_features_fov
    else:
        return "Error: Neither lifetime fit nor fit free analysis was requested.", pd.DataFrame()


def extract_intensity_features(metadata, channel_name, fov_col_name, input_type,
                                selected_feature_extractors, extracted_morphology_masks):
    """Extract intensity morphology and/or texture features for a channel.

    Return ``(error_msg, feature_dfs)``. Any failure, from a read to an extractor, is
    the caller's to report, and it fails the whole FOV rather than thinning its table.
    """
    int_morph = "Intensity morphology" in selected_feature_extractors
    int_texture = "Intensity texture" in selected_feature_extractors
    feature_dfs = []

    if not (int_morph or int_texture):
        return "", feature_dfs

    # Decay (2D) has one cell per CSV row and no mask. Its only intensity feature
    # is intensity_sum, computed from the same per-cell curves as lifetime features.
    if input_type == "Decay (2D)":
        if int_texture:
            error_msg, decay_curves = get_decay_curves(
                metadata, input_type, channel_name, metadata["time_bins"], shift=False)
            if error_msg != "":
                return error_msg, feature_dfs
            cells = {cell_id: {} for cell_id in decay_curves}
            cells = extract_intensity_sum_2d(channel_name, decay_curves, cells)
            feature_dfs.append(pd.DataFrame.from_dict(cells, orient="index"))
        return "", feature_dfs

    try:
        mask = load_mask(metadata[f"{channel_name}_Mask"])
    except Exception as e:
        return _read_fail_msg(channel_name, "mask", metadata[f"{channel_name}_Mask"], e), feature_dfs

    if int_morph:
        # Avoid re-extracting morphology if the same mask file was already processed
        if metadata[f"{channel_name}_Mask"] not in extracted_morphology_masks:
            extracted_morphology_masks.append(metadata[f"{channel_name}_Mask"])
            error_msg, morph_df = get_intensity_morphology_features(metadata, channel_name, fov_col_name, mask)
            if error_msg != "":
                return error_msg, feature_dfs
            feature_dfs.append(morph_df)

    if int_texture:
        error_msg, texture_df = get_intensity_texture_features(metadata, channel_name, fov_col_name, mask, input_type)
        if error_msg != "":
            return error_msg, feature_dfs
        feature_dfs.append(texture_df)

    return "", feature_dfs

@st.cache_data(show_spinner="Extracting features...")
def _fov_extraction_cached(metadata, metadata_dict, input_files):
    """Body of ``fov_extraction``; ``input_files`` is every named file's identity on disk."""
    fov_col_name = metadata_dict["fov_name_col"]
    fov_name = metadata[fov_col_name]
    unique_cell_id_colname = metadata_dict["unique_cell_id_col"]
    # Collect DataFrames from each channel
    fov_feature_dfs = []
    extracted_morphology_masks = []

    for channel_name in metadata_dict["channel_names"]:
        input_type = metadata_dict[channel_name]["input_type"]
        imaging_modality = metadata_dict[channel_name]["imaging_modality"]
        selected_feature_extractors = metadata_dict[channel_name]["selected_feature_extractors"]
        if imaging_modality == "FLIM":  
            fit = "Lifetime fit" in selected_feature_extractors
            fit_free = "Lifetime fit free" in selected_feature_extractors
            background_method = metadata_dict.get("fit_free_background", "Tail mean")
            if fit_free:
                calibration_method = metadata_dict["fit_free_calibration_method"]
                if calibration_method == "Fluorescence Lifetime Standard":
                    error_msg, reference = get_lifetime_standard(metadata, channel_name, metadata["time_bins"])
                    if error_msg:
                        return error_msg, pd.DataFrame()
                    fluorescence_lifetime_standard_image, fluorescence_lifetime_standard_time_axis = reference
                    fluorescence_lifetime_standard_lifetime = metadata_dict["fluorescence_lifetime_standard_lifetime"]
                else:
                    fluorescence_lifetime_standard_image = None
                    fluorescence_lifetime_standard_lifetime = None
                    fluorescence_lifetime_standard_time_axis = None
            else:
                calibration_method = None
                fluorescence_lifetime_standard_image = None
                fluorescence_lifetime_standard_lifetime = None
                fluorescence_lifetime_standard_time_axis = None

            if fit or fit_free:
                fixed_lifetimes = metadata_dict[channel_name].get("fixed_lifetimes", {})
                error_msg, single_cell_lifetime_features = extract_lifetime_features(metadata, channel_name, input_type, fit, fit_free, fov_col_name, calibration_method, fluorescence_lifetime_standard_image=fluorescence_lifetime_standard_image, fluorescence_lifetime_standard_lifetime=fluorescence_lifetime_standard_lifetime, fluorescence_lifetime_standard_time_axis=fluorescence_lifetime_standard_time_axis, fixed_lifetimes=fixed_lifetimes, background_method=background_method)
                if error_msg != "":
                    return error_msg, pd.DataFrame()
                fov_feature_dfs.append(single_cell_lifetime_features)
            error_msg, intensity_dfs = extract_intensity_features(
                metadata, channel_name, fov_col_name, input_type,
                selected_feature_extractors, extracted_morphology_masks
            )
            if error_msg != "":
                return error_msg, pd.DataFrame()
            fov_feature_dfs.extend(intensity_dfs)
        elif imaging_modality == "Intensity-only":
            error_msg, intensity_dfs = extract_intensity_features(
                metadata, channel_name, fov_col_name, input_type,
                selected_feature_extractors, extracted_morphology_masks
            )
            if error_msg != "":
                return error_msg, pd.DataFrame()
            fov_feature_dfs.extend(intensity_dfs)
        elif imaging_modality == "QPI":
            # Morphology comes from the shared helper, so two channels over one mask
            # file still emit it once. Dry-mass features need the confirmed recipe.
            error_msg, intensity_dfs = extract_intensity_features(
                metadata, channel_name, fov_col_name, input_type,
                selected_feature_extractors, extracted_morphology_masks
            )
            if error_msg != "":
                return error_msg, pd.DataFrame()
            fov_feature_dfs.extend(intensity_dfs)
            if {"Dry-mass statistics", "Spatial texture"} & set(selected_feature_extractors):
                recipe = metadata_dict[channel_name].get("background")
                if recipe is None:
                    return f"Error: Background correction settings for {channel_name} are missing. Confirm calibration before extracting.", pd.DataFrame()
                constants = metadata_dict[channel_name]["qpi"]
                error_msg, corrected = corrected_qpi_image(
                    metadata[f"{channel_name}_QPI (2D)"], metadata[f"{channel_name}_Mask"], constants["opd_unit"],
                    recipe["method"], recipe["degree"], recipe["expand_pct"], int(metadata.get(f"{channel_name}_channel", -1)),
                    metadata.get(f"{channel_name}_Foreground mask"))
                if error_msg != "":
                    return error_msg, pd.DataFrame()
                corrected_um, _, _, mask, _ = corrected
                error_msg, qpi_df = get_qpi_features(corrected_um, mask, fov_name, channel_name, constants, selected_feature_extractors)
                if error_msg != "":
                    return error_msg, pd.DataFrame()
                fov_feature_dfs.append(qpi_df)
        else:
            return f"Error: Unknown imaging modality '{imaging_modality}' for {channel_name}", pd.DataFrame()

    # Combine all channel DataFrames in one operation
    single_cell_features_fov = pd.concat(fov_feature_dfs, axis=1) if fov_feature_dfs else pd.DataFrame()
    if not single_cell_features_fov.empty:
        single_cell_features_fov[fov_col_name] = fov_name
        single_cell_features_fov.index.name = unique_cell_id_colname
    else:
        return f"Error: No cells found in the {fov_name}", pd.DataFrame()

    return "", single_cell_features_fov


def fov_extraction(metadata, metadata_dict):
    """Extract single cell features from one fov; ``(error_msg, DataFrame)``.

    Cached on the row, the settings and each named file's size and mtime, so an overwritten
    mask, decay or reference is extracted again without a rescan. A failed FOV is not kept,
    so a transient read error is retried on the next run.
    """
    return _without_failures(_fov_extraction_cached, metadata, metadata_dict, input_file_identities(metadata))


fov_extraction.clear = _fov_extraction_cached.clear
