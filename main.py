import streamlit as st

from src.emojis import happy_emoji, sad_emoji, three_happy_emojis
from src.navigation import render_top_menu


def main():
    """Main function to run the Streamlit app."""
    st.set_page_config(layout="wide", page_icon="⚙️")

    render_top_menu()
    import sys
    from pathlib import Path

    def resource_path(rel: str) -> Path:
        """Return the absolute path to a bundled resource."""
        base = Path(getattr(sys, "_MEIPASS", Path(__file__).parent))
        return base / rel

    logo_file = resource_path("logo.png")
    deployed_url = "https://flim-playground.skala-lab-vault.org/"
    backup_url = "https://flim-playground.streamlit.app/"
    github_repo_url = "https://github.com/skalalab/flim_playground"
    doc_github_url = "https://skalalab.github.io/flim_playground_doc/"
    doc_extraction_url = "https://skalalab.github.io/flim_playground_doc/data_extraction.html"
    doc_analysis_url = "https://skalalab.github.io/flim_playground_doc/data_analysis.html"

    # Use the same active profile for the controls and configuration fields.
    from src.config import (
        BUILTIN_FEATURE_EXTRACTORS,
        FOREGROUND_MASK_HELP,
        QPI_ADVANCED_DEFAULTS,
        QPI_OPD_UNITS,
        _migrate_extraction_config_to_profiles,
        create_profile,
        delete_profile,
        get_current_profile_name,
        list_profiles,
        load_config,
        save_config,
        set_current_profile,
        unstorable_name_error,
    )
    from src.widgets.extraction_config_widgets import (
        channel_columns,
        forget_shared_flim_settings,
        render_shared_flim_settings,
    )

    MAX_PROFILES = 10
    full_cfg = _migrate_extraction_config_to_profiles(load_config())
    active = get_current_profile_name()

    # Keep the selector usable without a config file. Defaults are seeded below
    # and persisted on the first "Update Configuration" click.
    profiles = list_profiles() or [active]
    logo_col, welcome_col, profile_col = st.columns([1.5, 1.8, 3.5], vertical_alignment="center")
    with logo_col:
        st.image(str(logo_file), width="stretch")
    with welcome_col:
        st.markdown(
            f"**Welcome 👋 to [FLIM Playground]({doc_github_url})!** {three_happy_emojis}  \n"
            f"[**Data Extraction**]({doc_extraction_url}) pulls single-object features from raw microscopy data.  \n"
            f"[**Data Analysis**]({doc_analysis_url}) transforms tabular datasets into insights through visualization and statistical modeling."
        )
    with profile_col:
        st.markdown("#### ⚙️ Configuration")
        select_col, create_col = st.columns([1, 1], vertical_alignment="top")
        with select_col:
            # Streamlit identifies a keyed selectbox by its key alone, so after a
            # create or delete the browser would keep showing its old choice and
            # send it back on the next interaction. A fresh key resets it.
            selector_gen = st.session_state.setdefault("extraction_profile_selector_gen", 0)
            selected_profile = st.selectbox(
                "Profile",
                options=profiles,
                index=profiles.index(active) if active in profiles else 0,
                key=f"extraction_profile_selector_{selector_gen}",
                help="Select which extraction profile to configure. Each profile is an independent setup.",
            )
            if selected_profile and selected_profile != active:
                set_current_profile(selected_profile)  # persist immediately, before rerun
                st.rerun()
            # At least one extraction profile must remain.
            only_one = len(profiles) <= 1
            if st.button(
                "🗑️ Delete",
                key="delete_extraction_profile",
                disabled=only_one,
                help="Cannot delete the only profile" if only_one else f"Delete profile '{active}'",
            ):
                delete_profile(active)
                forget_shared_flim_settings(active)
                # Fresh selector identity: show the remaining active profile.
                st.session_state["extraction_profile_selector_gen"] = selector_gen + 1
                st.rerun()
        # New profiles start empty; rendering seeds their defaults.
        with create_col:
            at_max = len(profiles) >= MAX_PROFILES
            with st.form("create_extraction_profile_form", clear_on_submit=True, border=False):
                new_profile_name = st.text_input(
                    "New profile",
                    placeholder="e.g. experiment-B",
                    key="new_extraction_profile_name",
                    disabled=at_max,
                )
                create_clicked = st.form_submit_button(
                    "➕ Create",
                    disabled=at_max,
                    help=f"Maximum {MAX_PROFILES} profiles reached" if at_max else "Create a new blank profile",
                )
                if create_clicked and new_profile_name:
                    new_profile_name = new_profile_name.strip()
                    # Profile names must survive TOML serialization unchanged.
                    unstorable = unstorable_name_error(new_profile_name)
                    if unstorable:
                        st.error(f"{unstorable} {sad_emoji}")
                    elif new_profile_name and new_profile_name not in profiles:
                        create_profile(new_profile_name)
                        # Fresh selector identity: show the new profile instead
                        # of the browser's previous choice.
                        st.session_state["extraction_profile_selector_gen"] = selector_gen + 1
                        st.rerun()
                    elif new_profile_name in profiles:
                        st.error(f"'{new_profile_name}' already exists! {sad_emoji}")

    # Edit the active profile in place; "Update Configuration" saves the whole tree.
    full_cfg.setdefault("profiles", {}).setdefault(active, {})
    cfg = full_cfg["profiles"][active]
    error_msg = ""
    max_num_channels = 8
    all_flim_decay_input_types = ["Decay (3/4D)", "Decay (3/4D) pixel-prefitted", "Decay (2D)"]
    intensity_only_input_types = ["Intensity (2D)"]
    qpi_input_types = ["QPI (2D)"]
    all_available_categorical_cols = ["experiment", "patient_id", "day", "hour", "cell_type", "media", "dish", "cell_line", "treatment", "condition", "replicate"]
    spc_output_suffix = {"a1": "_a1[%].asc", "t1": "_t1.asc", "a2": "_a2[%].asc", "t2": "_t2.asc", "a3": "_a3[%].asc", "t3": "_t3.asc"}
    if "all_feature_extractors" not in cfg:
        cfg["all_feature_extractors"] = list(BUILTIN_FEATURE_EXTRACTORS)
    else:
        # Profiles saved before an extractor existed keep their old list, and Data
        # Analysis groups columns by this list: a missing name lands every column of
        # that extractor in Uncategorized Features. Append what is missing.
        for extractor in BUILTIN_FEATURE_EXTRACTORS:
            if extractor not in cfg["all_feature_extractors"]:
                cfg["all_feature_extractors"].append(extractor)

    # Seed missing extraction defaults.
    if "flim_decay_input_types" not in cfg:
        cfg["flim_decay_input_types"] = all_flim_decay_input_types

    if "categorical_cols" not in cfg:
        cfg["categorical_cols"] = all_available_categorical_cols

    if "spc_output_suffix" not in cfg:
        cfg["spc_output_suffix"] = spc_output_suffix

    if "flim_decay_input_type" not in cfg:
        cfg["flim_decay_input_type"] = all_flim_decay_input_types[0]

    # Intensity-only inputs are two-dimensional.
    intensity_only_input_type = intensity_only_input_types[0]
    cfg["intensity_only_input_type"] = intensity_only_input_type
    if intensity_only_input_type not in cfg:
        cfg[intensity_only_input_type] = {}

    # QPI inputs are two-dimensional wavefront images with a label mask.
    qpi_input_type = qpi_input_types[0]
    cfg["qpi_input_type"] = qpi_input_type
    if qpi_input_type not in cfg:
        cfg[qpi_input_type] = {}

    cols = st.columns(3)

    with cols[0]:
        cfg["num_channels"] = st.selectbox("Number of channels", list(range(1, max_num_channels + 1)), index=cfg.get("num_channels", 1) - 1, help="Number of channels you have in your data", key=f"num_channels_{active}")
    # Extraction requires both column names. A blank identifier header would be
    # read as an unnamed column and dropped when the exported table is uploaded.
    with cols[1]:
        cfg["unique_cell_id_col"] = st.text_input("Unique cell identifier column name", value=cfg.get("unique_cell_id_col", "cell_id"), help="Unique cell identifier column name", key=f"unique_cell_id_{active}").strip()
        if not cfg["unique_cell_id_col"]:
            error_msg = "Name the column holding cells."
            st.error(f"{error_msg} {sad_emoji}")
    with cols[2]:
        cfg["fov_name_col"] = st.text_input("FOV column name", value=cfg.get("fov_name_col", "image_name"), key=f"fov_name_{active}").strip()
        if not cfg["fov_name_col"]:
            error_msg = "Name the column holding fields of view."
            st.error(f"{error_msg} {sad_emoji}")

    st.subheader("Channels")
    n_channels = cfg["num_channels"]
    channel_cols = channel_columns(n_channels)
    channel_names = []
    invalid_channels = set()
    imaging_modalities = ["FLIM", "Intensity-only", "QPI"]
    for i in range(n_channels):
        with channel_cols[i]:
            channel_key = f"ch{i+1}"
            channel_cfg = cfg.setdefault(channel_key, {})
            default_name = channel_cfg.get("channel_name", f"Channel {i+1}")
            custom_channel_name = st.text_input(f"Channel {i+1} name", value=default_name, key=f"channel_name_{channel_key}_{active}")
            saved_modality = channel_cfg.get("imaging_modality", imaging_modalities[0])
            modality_index = imaging_modalities.index(saved_modality) if saved_modality in imaging_modalities else 0
            channel_cfg["imaging_modality"] = st.selectbox("Imaging modality", imaging_modalities, index=modality_index, key=f"imaging_modality_{channel_key}_{active}")
            if custom_channel_name in channel_names:
                error_msg = "Duplicate channel names found. Please change the names to be unique."
                st.error(f"{error_msg} {sad_emoji}")
                invalid_channels.add(channel_key)
                continue
            channel_names.append(custom_channel_name)
            channel_cfg["channel_name"] = custom_channel_name

    modalities = {cfg[f"ch{i+1}"]["imaging_modality"] for i in range(n_channels)}
    has_flim = "FLIM" in modalities
    flim_decay_input_type, fit_free_calibration = render_shared_flim_settings(cfg, active, has_flim)
    if has_flim and modalities & {"Intensity-only", "QPI"} and flim_decay_input_type == "Decay (2D)":
        error_msg = (
            "This configuration cannot mix 2D FLIM decays with intensity-only or QPI channels. "
            "Choose a 3/4D FLIM input format or change the channel modalities."
        )
        st.error(f"{error_msg} {sad_emoji}")

    # Seed the feature extractors supported by each input type.
    if "available_feature_extractors" not in cfg[flim_decay_input_type]:
        if flim_decay_input_type == "Decay (2D)":
            # 2D decays support intensity_sum through "Intensity texture";
            # morphology requires an image mask.
            cfg[flim_decay_input_type]["available_feature_extractors"] = ["Lifetime fit", "Lifetime fit free", "Intensity texture"]
        else:
            cfg[flim_decay_input_type]["available_feature_extractors"] = ["Lifetime fit", "Lifetime fit free", "Intensity morphology", "Intensity texture"]
    if "available_feature_extractors" not in cfg[intensity_only_input_type]:
        cfg[intensity_only_input_type]["available_feature_extractors"] = ["Intensity morphology", "Intensity texture"]
    if "available_feature_extractors" not in cfg[qpi_input_type]:
        cfg[qpi_input_type]["available_feature_extractors"] = ["Intensity morphology", "Dry-mass statistics", "Spatial texture"]

    # Ensure saved 2D configurations offer intensity_sum extraction.
    d2d = cfg.get("Decay (2D)", {})
    if "available_feature_extractors" in d2d and "Intensity texture" not in d2d["available_feature_extractors"]:
        d2d["available_feature_extractors"].append("Intensity texture")

    # Seed file types; the per-channel controls filter them by selected extractors.
    for input_type in all_flim_decay_input_types + intensity_only_input_types + qpi_input_types:
        if input_type not in cfg:
            cfg[input_type] = {}
        if "file_types" not in cfg[input_type]:
            if input_type == "Decay (3/4D)":
                cfg[input_type]["file_types"] = ["Decay", "IRF", "Mask",]
            elif input_type == "Decay (3/4D) pixel-prefitted":
                cfg[input_type]["file_types"] = ["Decay", "IRF", "Mask", "SPCImage t1"]
            elif input_type == "Decay (2D)":
                cfg[input_type]["file_types"] = ["Decay", "IRF"]
            elif input_type == "Intensity (2D)":
                cfg[input_type]["file_types"] = ["Intensity (2D)", "Mask"]
            elif input_type == "QPI (2D)":
                cfg[input_type]["file_types"] = ["QPI (2D)", "Mask", "Foreground mask"]
    if "Foreground mask" not in cfg["QPI (2D)"]["file_types"]:  # a profile saved before the foreground mask existed
        cfg["QPI (2D)"]["file_types"].append("Foreground mask")

    st.subheader("Extraction settings")
    channel_cols = channel_columns(n_channels)
    for i in range(n_channels):
        with channel_cols[i]:
            channel_key = f"ch{i+1}"
            if channel_key in invalid_channels:
                continue
            imaging_modality = cfg[channel_key]["imaging_modality"]
            if imaging_modality == "FLIM":
                input_type = flim_decay_input_type
            elif imaging_modality == "Intensity-only":
                input_type = intensity_only_input_type
            elif imaging_modality == "QPI":
                input_type = qpi_input_type
            else:
                # Without this, channel 1 left input_type unbound and later channels
                # silently inherited the previous channel's value.
                raise ValueError(f"Unknown imaging modality {imaging_modality!r} for {channel_key}")
            cfg[channel_key]["input_type"] = input_type
            if input_type not in cfg[channel_key]:
                cfg[channel_key][input_type] = {}

            custom_channel_name = cfg[channel_key]["channel_name"]
            available_feature_extractors = cfg[input_type]["available_feature_extractors"]
            selected_feature_extractors = st.multiselect(f"Extract feature types from {custom_channel_name}", available_feature_extractors, default= cfg[channel_key][input_type].get("selected_feature_extractors", []), key=f"{input_type}_{channel_key}_feature_extractors_{active}")
            cfg[channel_key][input_type]["selected_feature_extractors"] = selected_feature_extractors
            if len(selected_feature_extractors) == 0:
                error_msg = f"Please select at least one feature type for {custom_channel_name}. Or you can adjust the number of channels on the top. "
                st.error(f"{error_msg} {sad_emoji}")
                continue

            if "Lifetime fit" in selected_feature_extractors:
                num_components = st.number_input(f"Number of components for {custom_channel_name}", value=cfg[channel_key][input_type].get("num_components", 1), min_value=1, max_value=3, help="Number of components for the lifetime fit/fit free analysis", key=f"num_components_{channel_key}_{input_type}_{active}")
                cfg[channel_key][input_type]["num_components"] = num_components
                # Fixed lifetimes apply only to multicomponent fits performed here.
                if num_components > 1 and "prefitted" not in input_type:
                    if "fixed_lifetimes" not in cfg[channel_key][input_type]:
                        cfg[channel_key][input_type]["fixed_lifetimes"] = {}
                    fixed_lifetimes = cfg[channel_key][input_type]["fixed_lifetimes"]
                    # Pending widget edits take precedence over the saved values.
                    has_fixed_lifetime = any(
                        float(st.session_state.get(
                            f"{channel_key}_{input_type}_fixed_t{comp_i}_{active}",
                            fixed_lifetimes.get(f"t{comp_i}", 0.0),
                        ) or 0.0) > 0
                        for comp_i in range(1, num_components + 1)
                    )
                    with st.expander("Advanced: fixed lifetimes", expanded=has_fixed_lifetime):
                        st.caption("Fix lifetime components (ns) — set 0 to fit freely:")
                        fix_cols = st.columns(num_components)
                        for comp_i in range(1, num_components + 1):
                            t_key = f"t{comp_i}"
                            existing = fixed_lifetimes.get(t_key, 0.0) or 0.0
                            with fix_cols[comp_i - 1]:
                                fixed_val = st.number_input(
                                    f"Fix τ{comp_i} (ns)",
                                    value=float(existing),
                                    min_value=0.0,
                                    max_value=100.0,
                                    step=0.01,
                                    format="%.3f",
                                    key=f"{channel_key}_{input_type}_fixed_t{comp_i}_{active}",
                                    help=f"Set > 0 to fix τ{comp_i} to this value. 0 = free parameter."
                                )
                                fixed_lifetimes[t_key] = fixed_val if fixed_val > 0 else None
                else:
                    # Clear constraints for single-component or prefitted inputs.
                    cfg[channel_key][input_type]["fixed_lifetimes"] = {}
            # QPI constants sit where fixed lifetimes do for FLIM: the magnification up front
            # (required, no default), the rest in an Advanced expander. Extraction reads the
            # derived pixel_size_um.
            if imaging_modality == "QPI":
                qpi_cfg = cfg[channel_key][input_type]
                advanced = {name: qpi_cfg.get(name, default) for name, default in QPI_ADVANCED_DEFAULTS.items()}
                if advanced["opd_unit"] not in QPI_OPD_UNITS:
                    advanced["opd_unit"] = QPI_ADVANCED_DEFAULTS["opd_unit"]
                saved_mag = qpi_cfg.get("magnification")
                if not saved_mag and qpi_cfg.get("pixel_size_um"):   # profile saved when the pixel size was typed in
                    saved_mag = advanced["camera_pixel_um"] * advanced["camera_frame_px"] / advanced["wavefront_px"] / qpi_cfg["pixel_size_um"]
                magnification = st.number_input(
                    "Effective magnification (×)",
                    value=float(saved_mag) if saved_mag else None,
                    min_value=0.0, step=1.0, format="%g", placeholder="e.g. 60",
                    key=f"{channel_key}_{input_type}_magnification_{active}",
                    help="Objective × any extra tube-lens magnification (a 40× objective with a 1.5× tube lens is 60). Sets the pixel size. Required; no default.",
                )
                if not magnification:
                    error_msg = f"Enter the effective magnification for {custom_channel_name}."
                    st.error(f"{error_msg} {sad_emoji}")
                with st.expander("Advanced: QPI constants", expanded=advanced != QPI_ADVANCED_DEFAULTS):
                    formula = st.empty()   # filled below, once the sensor pixel size is read
                    const_row = st.container(horizontal=True)   # wraps instead of clipping the values
                    with const_row:
                        qpi_cfg["opd_unit"] = st.selectbox(
                            "OPD unit in file", list(QPI_OPD_UNITS),
                            index=QPI_OPD_UNITS.index(advanced["opd_unit"]),
                            format_func=lambda unit: unit.replace("u", "µ"),   # shown as µm; saved as "um"
                            key=f"{channel_key}_{input_type}_opd_unit_{active}",
                            help="The unit of the pixel values in the wavefront image. A cell adds about a hundred nanometres of path, so open one image: values around 1e-7 are m, around 0.1 are µm, around 100 are nm.",
                        )
                    with const_row:
                        qpi_cfg["alpha_um3_per_pg"] = st.number_input(
                            "α (µm³/pg)",
                            value=float(advanced["alpha_um3_per_pg"]),
                            min_value=0.001, step=0.001, format="%.6f",
                            key=f"{channel_key}_{input_type}_alpha_um3_per_pg_{active}",
                            help="Turns path difference into dry mass (the specific refractive increment). About 0.18 to 0.2 is usual for cells; the default is 1/5.5. Change it only to match the value another study used.",
                        )
                    with const_row:
                        qpi_cfg["camera_pixel_um"] = st.number_input(
                            "Sensor pixel (µm)",
                            value=float(advanced["camera_pixel_um"]),
                            min_value=0.01, step=0.1, format="%g",
                            key=f"{channel_key}_{input_type}_camera_pixel_um_{active}",
                            help="Width of one pixel on the camera's sensor; its specification sheet calls it pixel size or pixel pitch. It is not the size of a pixel in your image, which is worked out from this and the magnification.",
                        )
                    with const_row:
                        qpi_cfg["camera_frame_px"] = st.number_input(
                            "Camera frame width (pixels)",
                            value=int(advanced["camera_frame_px"]), min_value=1, step=1,
                            key=f"{channel_key}_{input_type}_camera_frame_px_{active}",
                            help="Width, in pixels, of the raw frame the camera records.",
                        )
                    with const_row:
                        qpi_cfg["wavefront_px"] = st.number_input(
                            "Wavefront width (pixels)",
                            value=int(advanced["wavefront_px"]), min_value=1, step=1,
                            key=f"{channel_key}_{input_type}_wavefront_px_{active}",
                            help="Width, in pixels, of the wavefront image made from one full camera frame. If your images were cropped afterwards, enter the width before cropping.",
                        )
                qpi_cfg["magnification"] = magnification or None
                at_camera_um = qpi_cfg["camera_pixel_um"] * qpi_cfg["camera_frame_px"] / qpi_cfg["wavefront_px"]
                qpi_cfg["pixel_size_um"] = at_camera_um / magnification if magnification else None
                formula.caption(
                    f"Pixel size = {qpi_cfg['camera_pixel_um']:g} µm × ({qpi_cfg['camera_frame_px']} ÷ {qpi_cfg['wavefront_px']}) ÷ "
                    + (f"{magnification:g} = {qpi_cfg['pixel_size_um']:.4f} µm" if magnification else "effective magnification"))
            if "input_suffixes" not in cfg[channel_key][input_type]:
                cfg[channel_key][input_type]["input_suffixes"] = {}

            st.subheader(f"File suffixes: {custom_channel_name}")
            for file_type in cfg[input_type]["file_types"]:
                if file_type == "Decay" and "prefitted" in input_type and len(selected_feature_extractors) == 1 and "Lifetime fit" in selected_feature_extractors:
                    continue
                # Skip t1 if no Lifetime fit extractors are selected
                if file_type == "SPCImage t1" and "Lifetime fit" not in selected_feature_extractors:
                    continue
                # Skip IRF if no Lifetime extractors OR if prefitted and no fit free extractors
                if file_type == "IRF" and (not any("Lifetime" in extractor for extractor in selected_feature_extractors) or 
                                          ("prefitted" in input_type and "Lifetime fit free" not in selected_feature_extractors)):
                    continue

                if file_type == "IRF" and ("Lifetime fit" not in selected_feature_extractors or "prefitted" in input_type) and "Lifetime fit free" in selected_feature_extractors and fit_free_calibration == "Fluorescence Lifetime Standard":
                    continue

                optional = file_type == "Foreground mask"
                # The foreground mask only feeds the background fit, which morphology alone never runs.
                if optional and not {"Dry-mass statistics", "Spatial texture"} & set(selected_feature_extractors):
                    continue
                cfg[channel_key][input_type]["input_suffixes"][file_type] = st.text_input(f"{file_type} (optional)" if optional else f"{file_type}", help=FOREGROUND_MASK_HELP if optional else None, value=cfg[channel_key][input_type]["input_suffixes"].get(file_type, ""), key=f"{channel_key}_{input_type}_{file_type}_{active}")

            # The standard's file suffix is specific to each channel.
            if "Lifetime fit free" in selected_feature_extractors and fit_free_calibration == "Fluorescence Lifetime Standard":
                cfg[channel_key][input_type]["input_suffixes"]["Fluorescence Lifetime Standard"] = st.text_input(
                    "Fluorescence lifetime standard file",
                    value=cfg[channel_key][input_type]["input_suffixes"].get("Fluorescence Lifetime Standard", ""),
                    key=f"{channel_key}_{input_type}_FluorescenceLifetimeStandard_{active}"
                )

    categorical_cols = st.multiselect("Categorical columns (type to add more)", cfg.get("categorical_cols", []), default=cfg.get("categorical_cols", []),  accept_new_options=True, key=f"categorical_cols_{active}")
    cfg["categorical_cols"] = categorical_cols

    # Show derived-feature controls by default when the profile defines any.
    from src.widgets.derived_features_widgets import (
        DERIVED_FEATURES_HELP,
        render_derived_features_widget,
    )
    if st.checkbox(
        "Derived features",
        value=bool(cfg.get("derived_features")),
        key=f"show_derived_features_{active}",
        help=DERIVED_FEATURES_HELP,
    ):
        render_derived_features_widget(cfg, active)

    # Show the update confirmation once, after the save-triggered rerun.
    if st.session_state.get("config_updated", False):
        st.success(f"Configuration updated! {happy_emoji}")
        st.session_state.config_updated = False

    if error_msg == "":
        update_config_button = st.button("Update Configuration")
        if update_config_button:
            # cfg references the active profile inside full_cfg.
            save_config(full_cfg)
            st.session_state.config_updated = True
            st.rerun()

    st.divider()
    st.markdown(
        f"[Documentation]({doc_github_url}) &nbsp;·&nbsp; "
        f"[GitHub Repo]({github_repo_url}) &nbsp;·&nbsp; "
        f"[Online demo]({deployed_url}) ([backup]({backup_url})) *(Data Analysis only)*"
    )

if __name__ == "__main__":
    main()
