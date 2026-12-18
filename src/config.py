import os
import sys
import uuid
from pathlib import Path

import toml

BUILTIN_FEATURE_EXTRACTORS = (
    "Lifetime fit", "Lifetime fit free", "Intensity morphology",
    "Intensity texture", "Dry-mass statistics", "Spatial texture",
)


def get_persistent_dir() -> Path:
    """Return a writable config directory outside the bundled app payload.

    Use the directory beside a macOS .app, the XDG config directory under
    flim-playground on Linux, and the executable's directory otherwise.
    """
    exe = Path(sys.executable)
    if exe.parent.name == "MacOS" and exe.parent.parent.name == "Contents":
        return exe.parent.parent.parent.parent  # directory containing the .app
    if sys.platform.startswith("linux"):
        base = os.environ.get("XDG_CONFIG_HOME") or (Path.home() / ".config")
        return Path(base) / "flim-playground"
    return exe.parent  # Windows: beside the .exe


def _get_config_path() -> Path:
    """Use persistent storage for bundles and the project root for development."""
    if getattr(sys, '_MEIPASS', None):
        # main.py seeds defaults when the persistent config is missing.
        return get_persistent_dir() / "config.toml"
    else:
        return Path(__file__).resolve().parent.parent / "config.toml"

# Resolved once for the current runtime.
_CONFIG_PATH = _get_config_path()

def load_config(config_path: Path | None = None) -> dict:
    """Load and return the TOML configuration as a dict.

    Returns an empty dict if the file is missing or unparsable so that the
    calling code can supply sensible fall-backs.
    """
    path_to_load = _CONFIG_PATH if config_path is None else config_path
    try:
        return toml.load(path_to_load)
    except (FileNotFoundError, toml.TomlDecodeError):
        return {}

def save_config(cfg: dict, config_path: Path | None = None) -> None:
    """Persist *cfg* to disk, replacing the previous file only once the new one is complete.

    Write a temporary file beside the target, flush it to disk, then rename it over
    the old file. A crash, a kill, or a full disk midway leaves the previous
    configuration readable instead of a truncated file that loads as empty.
    """
    path_to_save = _CONFIG_PATH if config_path is None else config_path
    path_to_save.parent.mkdir(parents=True, exist_ok=True)
    temporary = path_to_save.with_name(f".{path_to_save.name}.{uuid.uuid4().hex}.tmp")
    try:
        # os.open applies the process umask like a plain write; mkstemp's 0600 would
        # hide the settings from other users of a shared install.
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
        with os.fdopen(descriptor, "w", encoding="utf-8") as fh:
            toml.dump(cfg, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(temporary, path_to_save)
    finally:
        temporary.unlink(missing_ok=True)

def name_survives_round_trip(name: str) -> bool:
    """Whether the TOML library preserves *name* as a table key through a save/load.

    Profile lookup requires the stored key to match the typed name exactly.
    Testing the library directly keeps validation aligned with its escaping rules.
    """
    try:
        return list(toml.loads(toml.dumps({name: {}}))) == [name]
    except (toml.TomlDecodeError, TypeError, ValueError):
        return False

# Spell out characters that would be hard to see in an error message.
_UNSTORABLE_CHAR_NAMES = {"\\": "a backslash", '"': "a double quote", "\t": "a tab",
                          "\n": "a line break", "\r": "a carriage return"}


def unstorable_name_error(name: str) -> str:
    """Explain a profile name's TOML round-trip failure, or return "".

    Shared by extraction and analysis profiles. Test individual characters with
    the same round trip to identify the cause when possible.
    """
    if name_survives_round_trip(name):
        return ""
    named = list(dict.fromkeys(
        _UNSTORABLE_CHAR_NAMES.get(ch) or (f"{ch!r}" if ch.isprintable()
                                           else "a control character")
        for ch in dict.fromkeys(name) if not name_survives_round_trip(ch)))
    if len(named) > 1:
        culprit = ", ".join(named[:-1]) + " or " + named[-1]
    else:
        culprit = named[0] if named else "that character"
    return (f"A profile name cannot contain {culprit}: the config file stores it as a "
            "section header and reads that character back escaped, so the profile could "
            "not be found again under the name you typed and the next save would write a "
            "second one. Pick another.")

def get_config_mtime(config_path: Path | None = None) -> float:
    """Return the config file's last-modified time, or ``0.0`` if it is missing.

    Open tabs can poll this value to detect configuration edits in other sessions.
    """
    path = _CONFIG_PATH if config_path is None else config_path
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0

# Extraction configuration format:
#   current_profile = "default"
#   [profiles.<name>]   # complete extraction settings
#
# Read current_profile from disk to keep this module Streamlit-free. main.py
# persists profile switches, creation, and deletion before rerunning.

def _migrate_extraction_config_to_profiles(cfg: dict) -> dict:
    """Wrap a flat extraction config under ``profiles.default``.

    Idempotent: a config that already has a ``profiles`` key is returned
    unchanged. An empty dict (missing/unparsable file) is left untouched so the
    caller can seed defaults. The new structure is built in memory and returned;
    the input is not mutated.
    """
    if "profiles" in cfg:
        return cfg
    if not cfg:
        return cfg
    # current_profile is metadata, not an extraction setting.
    default_profile = {k: v for k, v in cfg.items() if k != "current_profile"}
    return {"current_profile": "default", "profiles": {"default": default_profile}}

def _load_active_profile_cfg(config_path: Path | None = None) -> dict:
    """Return the active profile's extraction settings, or {} if absent."""
    cfg = _migrate_extraction_config_to_profiles(load_config(config_path))
    current = cfg.get("current_profile", "default")
    return cfg.get("profiles", {}).get(current, {})


def get_extraction_hints(config_path: Path | None = None) -> dict[str, list[str]]:
    """Read ordered upload hints from every extraction profile without saving.

    Missing ID/FOV settings use extraction defaults; explicit blanks add nothing.
    Built-in extractors remain available before the Configuration page has run.
    All names retain their exact spelling and their first-occurrence order.
    """
    cfg = _migrate_extraction_config_to_profiles(load_config(config_path))
    profiles = cfg.get("profiles") or {"default": {}}
    hints = {
        "id_hints": [],
        "categorical_hints": [],
        "extractor_hints": list(BUILTIN_FEATURE_EXTRACTORS),
        "channel_hints": [],
    }
    for profile in profiles.values():
        hints["id_hints"].append(profile.get("unique_cell_id_col", "cell_id"))
        hints["categorical_hints"].extend(profile.get("categorical_cols") or [])
        hints["categorical_hints"].append(profile.get("fov_name_col", "image_name"))
        hints["extractor_hints"].extend(profile.get("all_feature_extractors") or [])
        for i in range(profile.get("num_channels", 0)):
            channel_key = f"ch{i + 1}"
            channel = profile.get(channel_key, {})
            hints["channel_hints"].append(channel.get("channel_name", channel_key))
            for settings in channel.values():
                if isinstance(settings, dict):
                    hints["extractor_hints"].extend(
                        settings.get("selected_feature_extractors") or [])
    return {kind: list(dict.fromkeys(name for name in names if name))
            for kind, names in hints.items()}


def get_current_profile_name(config_path: Path | None = None) -> str:
    cfg = _migrate_extraction_config_to_profiles(load_config(config_path))
    return cfg.get("current_profile", "default")

def list_profiles(config_path: Path | None = None) -> list:
    cfg = _migrate_extraction_config_to_profiles(load_config(config_path))
    return list(cfg.get("profiles", {}).keys())

def set_current_profile(name: str, config_path: Path | None = None) -> None:
    """Switch the active profile, creating it (empty) if it does not exist."""
    cfg = _migrate_extraction_config_to_profiles(load_config(config_path))
    cfg.setdefault("profiles", {}).setdefault(name, {})
    cfg["current_profile"] = name
    save_config(cfg, config_path)

def create_profile(name: str, config_path: Path | None = None) -> None:
    """Create a new blank profile and make it current.

    The profile is stored empty; main.py seeds it with app defaults on render
    and persists those on the first "Update Configuration" click.
    """
    cfg = _migrate_extraction_config_to_profiles(load_config(config_path))
    cfg.setdefault("profiles", {})
    if name not in cfg["profiles"]:
        cfg["profiles"][name] = {}
    cfg["current_profile"] = name
    save_config(cfg, config_path)

def delete_profile(name: str, config_path: Path | None = None) -> None:
    """Delete a profile; if it was current, switch to the first remaining one.

    There is always at least one profile: deleting the last one recreates an
    empty ``default``.
    """
    cfg = _migrate_extraction_config_to_profiles(load_config(config_path))
    profiles = cfg.setdefault("profiles", {})
    profiles.pop(name, None)
    if cfg.get("current_profile") == name or cfg.get("current_profile") not in profiles:
        remaining = list(profiles.keys())
        if remaining:
            cfg["current_profile"] = remaining[0]
        else:
            profiles["default"] = {}
            cfg["current_profile"] = "default"
    save_config(cfg, config_path)

def get_unique_cell_id_col() -> str:
    cfg = _load_active_profile_cfg()
    return cfg.get("unique_cell_id_col", "cell_id")

def get_fov_name_col() -> str:
    cfg = _load_active_profile_cfg()
    return cfg.get("fov_name_col", "image_name")

def get_input_types(channel_keys: list) -> dict:
    cfg = _load_active_profile_cfg()
    input_types = {}
    for channel_key in channel_keys:
        input_types[channel_key] = cfg.get(channel_key, {}).get("input_type", None)
    return input_types

FOREGROUND_MASK_HELP = ("An image the size of the QPI image in which every non-zero pixel is not background: all cells, "
                        "including ones the cell mask leaves out, and debris. The background fit uses the pixels outside it. "
                        "Leave empty to take the background from outside the cell mask.")


def get_default_file_suffixes(channel_key: str, input_type: str, selected_feature_extractors: list) -> dict:
    cfg = _load_active_profile_cfg()
    filtered_file_suffixes = {}
    file_suffixes = cfg.get(channel_key, {}).get(input_type, {}).get("input_suffixes", {})
    if input_type == "QPI (2D)":  # a profile saved before the foreground mask existed has no entry for it
        file_suffixes = {**file_suffixes, "Foreground mask": file_suffixes.get("Foreground mask", "")}
    fit_free_calibration = cfg.get(input_type, {}).get("fit_free_calibration", "")
    for file_type in file_suffixes:
        # The foreground mask only feeds the background fit, which morphology alone never runs.
        if file_type == "Foreground mask" and not {"Dry-mass statistics", "Spatial texture"} & set(selected_feature_extractors):
            continue
        # Prefitted lifetime-only extraction does not need the raw decay.
        if file_type == "Decay" and "prefitted" in input_type and len(selected_feature_extractors) == 1 and "Lifetime fit" in selected_feature_extractors:
            continue
        if file_type == "Fluorescence Lifetime Standard" and not (
            "Lifetime fit free" in selected_feature_extractors and fit_free_calibration == "Fluorescence Lifetime Standard"
        ):
            continue
        # SPCImage t1 is used only by the lifetime-fit extractor.
        if file_type == "SPCImage t1" and "Lifetime fit" not in selected_feature_extractors:
            continue
        # An IRF is needed only for lifetime extraction that uses it for calibration.
        if file_type == "IRF" and (not any("Lifetime" in extractor for extractor in selected_feature_extractors) or 
                                        ("prefitted" in input_type and "Lifetime fit free" not in selected_feature_extractors)):
            continue
        if file_type == "IRF" and ("Lifetime fit" not in selected_feature_extractors or "prefitted" in input_type) and "Lifetime fit free" in selected_feature_extractors and fit_free_calibration == "Fluorescence Lifetime Standard":
            continue
        filtered_file_suffixes[file_type] = file_suffixes[file_type]
    return filtered_file_suffixes


def get_reference_file_suffixes(channel_key: str, input_type: str) -> dict:
    """Configured calibration files, including the currently inactive method."""
    cfg = _load_active_profile_cfg()
    suffixes = cfg.get(channel_key, {}).get(input_type, {}).get("input_suffixes", {})
    return {kind: suffix for kind, suffix in suffixes.items()
            if kind in ("IRF", "Fluorescence Lifetime Standard") and suffix}


def get_channel_names() -> dict:
    cfg = _load_active_profile_cfg()
    num_channels = cfg.get("num_channels", 0)
    channel_names = {}
    for i in range(num_channels):
        channel_key = f"ch{i+1}"
        channel_names[channel_key] = cfg.get(channel_key, {}).get("channel_name", channel_key)
    return channel_names

def get_spc_output_suffix() -> dict:
    cfg = _load_active_profile_cfg()
    spc_output_suffix = cfg.get("spc_output_suffix", {})
    return spc_output_suffix

def get_num_components(input_types: dict, channel_keys: list) -> dict:
    cfg = _load_active_profile_cfg()
    num_components = {}
    for channel_key in channel_keys:
        input_type = input_types[channel_key]
        num_components[channel_key] = cfg.get(channel_key, {}).get(input_type, {}).get("num_components", 0)
    return num_components

def get_selected_feature_extractors(input_types: dict, channel_keys: list) -> dict:
    cfg = _load_active_profile_cfg()
    selected_feature_extractors = {}
    for channel_key in channel_keys:
        input_type = input_types[channel_key]
        selected_feature_extractors[channel_key] = cfg.get(channel_key, {}).get(input_type, {}).get("selected_feature_extractors", [])
    return selected_feature_extractors

# A 2D decay table's period seeds the laser rate: 1 / 20 ns = 50 MHz.
DEFAULT_2D_DECAY_DURATION_NS = 20.0
DEFAULT_2D_DECAY_BIN_WIDTH_PS = 32.0

# Background estimate subtracted from each cell's decay before the phasor; the first is the default.
# "No correction", not "None": pandas reads "None" in the metadata CSV back as NaN.
FIT_FREE_BACKGROUND_METHODS = ("Tail mean", "Pre-rise median", "No correction")

def default_bin_width_ps(settings: dict) -> float:
    """Return the saved 2D decay bin width in ps, or a seed for a profile without one.

    Profiles saved before the bin width existed hold a duration and time-bin count.
    """
    if "bin_width_ps" in settings:
        return settings["bin_width_ps"]
    duration, time_bins = settings.get("duration"), settings.get("time_bins")
    if isinstance(duration, (int, float)) and isinstance(time_bins, int) and duration > 0 and time_bins > 0:
        return duration / time_bins * 1000
    return DEFAULT_2D_DECAY_BIN_WIDTH_PS

def get_default_2D_decay_bin_width() -> float:
    return default_bin_width_ps(_load_active_profile_cfg().get("Decay (2D)", {}))

def default_laser_rate(input_type: str, settings: dict) -> float:
    """Return the saved laser rate in GHz, or a seed for a profile without one.

    A 2D decay table has no header to read the rate from. A profile saved before
    the rate was always asked for holds one period's duration: the seed is 1 /
    duration, 50 MHz for the 20 ns default.
    """
    if "laser_rate" in settings:
        return settings["laser_rate"]
    if input_type == "Decay (2D)":
        duration = settings.get("duration", DEFAULT_2D_DECAY_DURATION_NS)
        if isinstance(duration, (int, float)) and duration > 0:
            return 1 / duration
    return 0.08

def get_default_laser_rate(input_type: str) -> float:
    cfg = _load_active_profile_cfg()
    return default_laser_rate(input_type, cfg.get(input_type, {}))

def get_decay_input_type() -> str:
    cfg = _load_active_profile_cfg()
    return cfg.get("flim_decay_input_type", "Decay (2D)")

def get_imaging_modality(channel_keys: list) -> dict:
    cfg = _load_active_profile_cfg()
    imaging_modality = {}
    for channel_key in channel_keys:
        imaging_modality[channel_key] = cfg.get(channel_key, {}).get("imaging_modality", "FLIM")
    return imaging_modality

def get_all_feature_extractors() -> list:
    cfg = _load_active_profile_cfg()
    return cfg.get("all_feature_extractors", [])

def get_categorical_cols() -> list:
    cfg = _load_active_profile_cfg()
    return cfg.get("categorical_cols", [])

def add_categorical_cols(names: list, config_path: Path | None = None) -> None:
    """Append *names* to the active profile's categorical columns and save immediately."""
    cfg = _migrate_extraction_config_to_profiles(load_config(config_path))
    profile = cfg.setdefault("profiles", {}).setdefault(cfg.get("current_profile", "default"), {})
    existing = profile.setdefault("categorical_cols", [])
    existing.extend(name for name in names if name not in existing)
    save_config(cfg, config_path)

def get_derived_features() -> list:
    """Return the active profile's derived-feature definitions.

    Each entry is a dict ``{"name": str, "expression": str, "operands": list[str]}``
    where ``expression`` uses positional aliases (A, B, …) mapped to ``operands``.
    Return an empty list when the profile defines none.
    """
    return _load_active_profile_cfg().get("derived_features", [])

def set_derived_features(derived_features: list, config_path: Path | None = None) -> None:
    """Persist the active profile's derived-feature list immediately.

    Changes survive reruns without waiting for "Update Configuration". Update
    only the active profile's ``derived_features`` key, preserving other settings.
    """
    cfg = _migrate_extraction_config_to_profiles(load_config(config_path))
    current = cfg.get("current_profile", "default")
    cfg.setdefault("profiles", {}).setdefault(current, {})
    cfg["profiles"][current]["derived_features"] = derived_features
    save_config(cfg, config_path)

def get_fit_free_calibration_method(input_type: str) -> tuple[str, float | str]:
    """Return ``(method, standard_lifetime)`` for the given input type.

    ``method`` is the fit-free calibration method (``""`` if unset).
    ``standard_lifetime`` is the reference lifetime (ns) when the method is
    "Fluorescence Lifetime Standard", otherwise ``""``.
    """
    cfg = _load_active_profile_cfg()
    method = cfg.get(input_type, {}).get("fit_free_calibration", "")
    if method == "Fluorescence Lifetime Standard":
        fluorescence_lifetime_standard_lifetime = cfg.get(input_type, {}).get("fluorescence_lifetime_standard_lifetime", "")
        return method, fluorescence_lifetime_standard_lifetime
    else:
        return method, ""

def get_fit_free_background(input_type: str) -> str:
    """Return the fit-free background method for the input type, Tail mean when unset."""
    cfg = _load_active_profile_cfg()
    return cfg.get(input_type, {}).get("fit_free_background", FIT_FREE_BACKGROUND_METHODS[0])

def get_fixed_lifetimes(channel_key: str, input_type: str) -> dict:
    """Return the fixed-lifetime dict for a channel/input_type pair.

    Keys are 't1', 't2', 't3'; values are float (ns) when fixed, or None when free.
    Returns an empty dict when no constraints are stored.
    """
    cfg = _load_active_profile_cfg()
    raw = cfg.get(channel_key, {}).get(input_type, {}).get("fixed_lifetimes", {})
    result = {}
    for key, val in raw.items():
        result[key] = float(val) if (val is not None and float(val) > 0) else None
    return result


# QPI dry-mass constants. Units and alpha default are shared with the Configuration page;
# src/qpi.py keeps its own OPD_TO_UM table (it imports no project modules) and a test pins them equal.
QPI_OPD_UNITS = ("m", "um", "nm")
QPI_ALPHA_DEFAULT = 0.181818
# The Configuration page's "Advanced: QPI constants", with the lab's camera as defaults.
# Pixel size (µm) = camera_pixel_um * camera_frame_px / wavefront_px / magnification.
QPI_ADVANCED_DEFAULTS = {"opd_unit": "m", "alpha_um3_per_pg": QPI_ALPHA_DEFAULT, "camera_pixel_um": 5.5,
                         "camera_frame_px": 2048, "wavefront_px": 680}


def get_qpi_constants(channel_key: str, input_type: str) -> dict:
    """Return the dry-mass constants stored for a QPI channel.

    ``{"pixel_size_um": float | None, "opd_unit": str | None, "alpha_um3_per_pg": float}``.
    The Configuration page derives the pixel size from the effective magnification and
    stores it; None means "not configured", which that page refuses to save. A unit outside
    QPI_OPD_UNITS also comes back None. Alpha defaults to 0.181818 µm³/pg.
    """
    raw = _load_active_profile_cfg().get(channel_key, {}).get(input_type, {})
    try:
        pixel_size = float(raw.get("pixel_size_um"))
    except (TypeError, ValueError):
        pixel_size = None
    if pixel_size is not None and not pixel_size > 0:
        pixel_size = None
    unit = raw.get("opd_unit")
    if unit not in QPI_OPD_UNITS:
        unit = None
    try:
        alpha = float(raw.get("alpha_um3_per_pg", QPI_ALPHA_DEFAULT))
    except (TypeError, ValueError):
        alpha = QPI_ALPHA_DEFAULT
    return {"pixel_size_um": pixel_size, "opd_unit": unit, "alpha_um3_per_pg": alpha}
