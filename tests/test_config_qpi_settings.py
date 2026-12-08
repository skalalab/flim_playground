"""The Configuration page offers QPI as a modality: one required magnification, the rest Advanced.

Modelled on test_config_flim_settings.py. Saving is refused until a positive effective
magnification is given (no default). The pixel size extraction reads is derived from it and the
Advanced constants: sensor pixel x camera frame width / wavefront width / magnification.
"""
from pathlib import Path

import pytest
import toml
from streamlit.testing.v1 import AppTest

from src import config, qpi
from src.config import get_qpi_constants

_PAGE = str(Path(__file__).resolve().parents[1] / "main.py")
_RAW = "Decay (3/4D)"
_TABULAR = "Decay (2D)"
_QPI = "QPI (2D)"
_OLD_EXTRACTORS = ["Lifetime fit", "Lifetime fit free", "Intensity morphology", "Intensity texture"]
_NEW_EXTRACTORS = _OLD_EXTRACTORS + ["Dry-mass statistics", "Spatial texture"]
_QPI_EXTRACTORS = ["Intensity morphology", "Dry-mass statistics", "Spatial texture"]
_MAG = f"ch1_{_QPI}_magnification_default"
_CAMERA = f"ch1_{_QPI}_camera_pixel_um_default"
_FRAME = f"ch1_{_QPI}_camera_frame_px_default"
_WAVEFRONT = f"ch1_{_QPI}_wavefront_px_default"
_UNIT = f"ch1_{_QPI}_opd_unit_default"
_ALPHA = f"ch1_{_QPI}_alpha_um3_per_pg_default"
_PIXEL_AT_60 = 5.5 * 2048 / 680 / 60   # 0.2761 µm


def _profile(modalities=("QPI",), constants=None, flim_input_type=_RAW):
    """A saved profile predating QPI (four-name extractor list) with the given channels."""
    cfg = {"num_channels": len(modalities), "flim_decay_input_type": flim_input_type,
           "all_feature_extractors": list(_OLD_EXTRACTORS)}
    for i, modality in enumerate(modalities, 1):
        if modality == "QPI":
            settings = {"selected_feature_extractors": ["Intensity morphology", "Dry-mass statistics"]}
            settings.update(constants or {})
            cfg[f"ch{i}"] = {"channel_name": f"Channel {i}", "imaging_modality": "QPI",
                             "input_type": _QPI, _QPI: settings}
        else:
            kind = flim_input_type if modality == "FLIM" else "Intensity (2D)"
            cfg[f"ch{i}"] = {"channel_name": f"Channel {i}", "imaging_modality": modality, "input_type": kind,
                             **{k: {"selected_feature_extractors": ["Intensity texture"]}
                                for k in (_RAW, _TABULAR, "Intensity (2D)")}}
    return cfg


def _open(tmp_path, monkeypatch, profile):
    path = tmp_path / "config.toml"
    path.write_text(toml.dumps({"current_profile": "default", "profiles": {"default": profile}}), encoding="utf-8")
    monkeypatch.setattr(config, "_CONFIG_PATH", path)
    at = AppTest.from_file(_PAGE).run(timeout=30)
    assert not at.exception, [e.value for e in at.exception]
    return at, path


def _save_button(at):
    return next((b for b in at.button if b.label == "Update Configuration"), None)


def test_qpi_channel_offers_its_extractors_and_constants(tmp_path, monkeypatch):
    at, _ = _open(tmp_path, monkeypatch, _profile())
    selector = at.selectbox(key="imaging_modality_ch1_default")
    assert selector.options == ["FLIM", "Intensity-only", "QPI"]
    assert selector.value == "QPI"
    assert at.multiselect(key=f"{_QPI}_ch1_feature_extractors_default").options == _QPI_EXTRACTORS
    assert at.number_input(key=_MAG).value is None
    assert at.selectbox(key=_UNIT).value == "m"
    assert at.selectbox(key=_UNIT).options == ["m", "µm", "nm"]   # shown with the micro sign, saved as "um"
    assert at.number_input(key=_ALPHA).value == pytest.approx(0.181818)
    assert at.number_input(key=_CAMERA).value == 5.5
    assert at.number_input(key=_FRAME).value == 2048
    assert at.number_input(key=_WAVEFRONT).value == 680
    assert [(e.label, e.proto.expanded) for e in at.expander] == [("Advanced: QPI constants", False)]
    assert not [h for h in at.subheader if h.value == "Shared FLIM settings"]   # QPI alone needs no FLIM block
    assert [t for t in at.text_input if t.key == f"ch1_{_QPI}_{_QPI}_default"]   # wavefront suffix
    assert [t for t in at.text_input if t.key == f"ch1_{_QPI}_Mask_default"]
    assert at.text_input(key=f"ch1_{_QPI}_Foreground mask_default").label == "Foreground mask (optional)"


def test_update_configuration_needs_the_magnification(tmp_path, monkeypatch):
    at, path = _open(tmp_path, monkeypatch, _profile())
    assert _save_button(at) is None
    assert any("Channel 1" in e.value and "magnification" in e.value for e in at.error), [e.value for e in at.error]
    assert any("Pixel size = 5.5 µm × (2048 ÷ 680) ÷ effective magnification" in c.value for c in at.caption), [c.value for c in at.caption]
    at.number_input(key=_MAG).set_value(60.0).run()
    assert not at.error, [e.value for e in at.error]
    assert any("Pixel size = 5.5 µm × (2048 ÷ 680) ÷ 60 = 0.2761 µm" in c.value for c in at.caption), [c.value for c in at.caption]
    _save_button(at).click().run()
    saved = toml.load(path)["profiles"]["default"]
    assert saved["ch1"]["input_type"] == _QPI
    assert saved["ch1"][_QPI]["magnification"] == 60
    assert saved["ch1"][_QPI]["pixel_size_um"] == pytest.approx(_PIXEL_AT_60)
    assert saved["ch1"][_QPI]["pixel_size_um"] == pytest.approx(0.2761, abs=5e-5)
    assert {k: saved["ch1"][_QPI][k] for k in config.QPI_ADVANCED_DEFAULTS} == config.QPI_ADVANCED_DEFAULTS
    assert saved[_QPI]["available_feature_extractors"] == _QPI_EXTRACTORS
    assert saved[_QPI]["file_types"] == [_QPI, "Mask", "Foreground mask"]
    assert saved["qpi_input_type"] == _QPI
    assert get_qpi_constants("ch1", _QPI) == {
        "pixel_size_um": pytest.approx(_PIXEL_AT_60), "opd_unit": "m", "alpha_um3_per_pg": pytest.approx(0.181818)}


def test_zero_magnification_is_refused(tmp_path, monkeypatch):
    at, _ = _open(tmp_path, monkeypatch, _profile(constants={"magnification": 0.0, "pixel_size_um": 0.0}))
    assert _save_button(at) is None
    assert get_qpi_constants("ch1", _QPI)["pixel_size_um"] is None


def test_saved_constants_reopen_and_set_the_pixel_size(tmp_path, monkeypatch):
    at, path = _open(tmp_path, monkeypatch, _profile(constants={
        "magnification": 40.0, "opd_unit": "um", "alpha_um3_per_pg": 0.2,
        "camera_pixel_um": 6.5, "camera_frame_px": 1024, "wavefront_px": 256}))
    assert at.number_input(key=_MAG).value == 40
    assert at.selectbox(key=_UNIT).value == "um"
    assert at.number_input(key=_ALPHA).value == 0.2
    assert at.number_input(key=_CAMERA).value == 6.5
    assert at.number_input(key=_FRAME).value == 1024
    assert at.number_input(key=_WAVEFRONT).value == 256
    assert at.expander[0].proto.expanded   # non-default constants are not hidden
    _save_button(at).click().run()
    saved = toml.load(path)["profiles"]["default"]["ch1"][_QPI]
    assert saved["pixel_size_um"] == pytest.approx(6.5 * 1024 / 256 / 40)
    assert saved["opd_unit"] == "um"


def test_profile_saved_with_a_typed_pixel_size_reopens_at_its_magnification(tmp_path, monkeypatch):
    """Profiles from before the magnification field hold only pixel_size_um; extraction still reads it."""
    at, path = _open(tmp_path, monkeypatch, _profile(constants={"pixel_size_um": 0.275, "opd_unit": "m"}))
    assert get_qpi_constants("ch1", _QPI)["pixel_size_um"] == 0.275
    assert at.number_input(key=_MAG).value == pytest.approx(60.2353, abs=1e-4)   # what 0.275 µm corresponds to
    _save_button(at).click().run()
    assert toml.load(path)["profiles"]["default"]["ch1"][_QPI]["pixel_size_um"] == pytest.approx(0.275, rel=1e-12)


def test_saved_profiles_learn_the_new_extractor_names_on_render(tmp_path, monkeypatch):
    """A profile saved before QPI existed keeps its four-name list; the page appends the
    missing names so Data Analysis groups QPI columns instead of leaving them Uncategorized."""
    at, path = _open(tmp_path, monkeypatch, _profile(("FLIM",)))
    assert toml.load(path)["profiles"]["default"]["all_feature_extractors"] == _OLD_EXTRACTORS
    _save_button(at).click().run()
    saved = toml.load(path)["profiles"]["default"]
    assert saved["all_feature_extractors"] == _NEW_EXTRACTORS
    assert saved[_QPI]["available_feature_extractors"] == _QPI_EXTRACTORS   # seeded for every profile
    assert config.get_all_feature_extractors() == _NEW_EXTRACTORS


def test_two_d_decays_cannot_mix_with_qpi(tmp_path, monkeypatch):
    at, _ = _open(tmp_path, monkeypatch, _profile(
        ("FLIM", "QPI"), constants={"magnification": 60.0}, flim_input_type=_TABULAR))
    assert any("2D" in e.value and "QPI" in e.value for e in at.error), [e.value for e in at.error]
    assert _save_button(at) is None
    at.selectbox(key="flim_decay_input_type_default").set_value(_RAW).run()
    assert not at.error, [e.value for e in at.error]
    assert _save_button(at) is not None


def test_unit_lists_agree_between_config_and_module():
    assert tuple(config.QPI_OPD_UNITS) == qpi.OPD_UNITS
    assert set(config.QPI_OPD_UNITS) == set(qpi.OPD_TO_UM)
    assert config.QPI_ALPHA_DEFAULT == 0.181818
    assert config.QPI_ADVANCED_DEFAULTS == {
        "opd_unit": "m", "alpha_um3_per_pg": 0.181818, "camera_pixel_um": 5.5,
        "camera_frame_px": 2048, "wavefront_px": 680}
