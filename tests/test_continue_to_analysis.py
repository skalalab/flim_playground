"""Continue to Data Analysis: the Categorical step hands its combined table over as an upload."""
from pathlib import Path

import pytest
import toml
from streamlit.testing.v1 import AppTest

_ROOT = Path(__file__).resolve().parents[1]
_CATEGORICAL = "**Categorical** (e.g. treatment, day)"
_EMPTY_STATE = "Upload a dataset to get started"
_CONFIRM_REVIEW = "Use for this upload"
_FEATURES = ("cell_id,image_name,Lifetime fit_NADH: t1\n"
             "ctl_1_1,ctl_1,0.4\nctl_1_2,ctl_1,0.5\ndrug_1_1,drug_1,0.6\n")
# A whole-number column with two values over 40 rows: the review flags it as a likely code.
_WITH_A_CODE = "cell_id,image_name,Lifetime fit_NADH: t1,plate\n" + "".join(
    f"ctl_1_{i},ctl_1,{0.4 + i / 100},{i % 2 + 1}\n" for i in range(40))


def _run(app):
    app.run(timeout=120)
    assert not app.exception, [e.value for e in app.exception]
    return app


def _click(app, label):
    next(button for button in app.button if button.label == label).click()
    return _run(app)


def _export_combined(tmp_path, config_path, features=_FEATURES, slots=("ctl",), categories=("treatment",)):
    """Export a combined table in the Categorical step and return (app, its folder)."""
    config_path.write_text(toml.dumps({
        "current_profile": "exp",
        "profiles": {"exp": {
            "num_channels": 1,
            "flim_decay_input_type": "Decay (3/4D)",
            "categorical_cols": ["treatment"],
            "ch1": {"channel_name": "NADH", "input_type": "Decay (3/4D)"},
        }},
    }), encoding="utf-8")
    folder = tmp_path / "tables"
    folder.mkdir()
    (folder / "features.csv").write_text(features, encoding="utf-8")

    app = _run(AppTest.from_file(str(_ROOT / "main.py")))
    app.switch_page("pages/data_extraction.py")
    _run(app)
    app.radio[0].set_value(_CATEGORICAL)
    _run(app)
    app.text_input[0].set_value(str(folder))
    _run(app)
    app.multiselect[0].set_value(list(categories))
    _run(app)
    for category in categories:
        app.multiselect(key=f"slot_{category}").set_value(list(slots))
        _run(app)
    _click(app, "Confirm category mapping & export the combined dataset")
    return app, folder


def _continue_from_extraction(tmp_path, config_path, **export):
    """Export, click Continue, and return (app, exported file)."""
    app, folder = _export_combined(tmp_path, config_path, **export)
    # A second run: the export button is no longer pressed when Continue is clicked.
    _click(app, "Continue to Data Analysis")
    assert len(app.get("file_uploader")) == 1, "Continue should land on the Data Analysis page"
    # A browser stays where the script switched to; AppTest returns to the page it last requested.
    app.switch_page("pages/data_analysis.py")
    return app, next(folder.glob("*_combined.csv"))


def _info(app):
    return [info.value for info in app.info]


def _buttons(app):
    return [button.label for button in app.button]


def test_continue_opens_the_combined_table_in_data_analysis(tmp_path, isolated_config_paths):
    app, exported = _continue_from_extraction(tmp_path, isolated_config_paths[0])

    raw = app.session_state["_table_session"].read[0]
    assert list(raw["treatment"]) == ["ctl", "ctl", "drug"]
    assert any(exported.name in caption.value for caption in app.caption)
    assert not any(_EMPTY_STATE in text for text in _info(app))


def test_an_upload_replaces_the_table_from_extraction(tmp_path, isolated_config_paths):
    app, _exported = _continue_from_extraction(tmp_path, isolated_config_paths[0])

    app.get("file_uploader")[0].upload("mine.csv", b"sample,value\na,1\nb,2\n", "text/csv")
    _run(app)
    assert list(app.session_state["_table_session"].read[0].columns) == ["sample", "value"]
    assert _CONFIRM_REVIEW in _buttons(app), "an uploaded table still opens the column review"

    # Removing the upload returns to the empty page, not to the table from Data Extraction.
    app.get("file_uploader")[0].clear()
    _run(app)
    assert "_table_session" not in app.session_state
    assert any(_EMPTY_STATE in text for text in _info(app))


def test_continue_is_offered_only_for_the_mapping_on_screen(tmp_path, isolated_config_paths):
    app, _folder = _export_combined(tmp_path, isolated_config_paths[0])
    assert [button.label for button in app.button].count("Continue to Data Analysis") == 1

    # The export on disk holds the earlier labels, so Continue must not carry it.
    app.multiselect(key="slot_treatment").set_value(["1"])
    _run(app)
    assert "Continue to Data Analysis" not in [button.label for button in app.button]
    assert not app.success


def test_continue_skips_the_column_review_when_nothing_needs_checking(tmp_path, isolated_config_paths):
    app, _exported = _continue_from_extraction(tmp_path, isolated_config_paths[0])

    assert _CONFIRM_REVIEW not in _buttons(app)
    assert list(app.session_state["vis_df"]["treatment"]) == ["ctl", "ctl", "drug"]
    assert app.button(key="review_reopen"), "the review stays one click away"


@pytest.mark.parametrize("export", [
    {"slots": ()},                  # the category is exported empty, so it would be left out
    {"features": _WITH_A_CODE},     # a column the review flags as a doubtful guess
], ids=["ignored column", "flagged column"])
def test_continue_still_opens_the_column_review_when_a_column_needs_checking(
        tmp_path, isolated_config_paths, export):
    app, _exported = _continue_from_extraction(tmp_path, isolated_config_paths[0], **export)

    assert _CONFIRM_REVIEW in _buttons(app)
    assert app.session_state["vis_df"] is None


def test_a_typed_category_is_populated_and_added_to_the_profile(tmp_path, isolated_config_paths):
    app, folder = _export_combined(tmp_path, isolated_config_paths[0], categories=("treatment", "batch"))

    saved = toml.loads(isolated_config_paths[0].read_text(encoding="utf-8"))
    assert saved["profiles"]["exp"]["categorical_cols"] == ["treatment", "batch"]
    assert saved["profiles"]["exp"]["ch1"]["channel_name"] == "NADH", "the rest of the profile is kept"
    exported = next(folder.glob("*_combined.csv")).read_text(encoding="utf-8")
    assert exported.splitlines()[0].endswith("treatment,batch")
    assert app.multiselect[0].value == ["treatment", "batch"], "the typed name stays selected"


def test_a_typed_category_keeps_a_prepared_numeric_extraction(tmp_path, isolated_config_paths):
    app, _folder = _export_combined(tmp_path, isolated_config_paths[0])
    app.session_state["prepared_extraction"] = "prepared"
    app.multiselect[0].set_value(["treatment", "batch"])
    _run(app)
    _run(app)  # the run after the save is the one that compares the config identity
    assert app.session_state["prepared_extraction"] == "prepared"


def test_a_typed_category_cannot_replace_a_column_of_the_table(tmp_path, isolated_config_paths):
    app, _folder = _export_combined(tmp_path, isolated_config_paths[0])
    app.multiselect[0].set_value(["treatment", "Lifetime fit_NADH: t1"])
    _run(app)

    assert any("Lifetime fit_NADH: t1" in warning.value for warning in app.warning)
    assert "slot_Lifetime fit_NADH: t1" not in [multiselect.key for multiselect in app.multiselect]
    saved = toml.loads(isolated_config_paths[0].read_text(encoding="utf-8"))
    assert saved["profiles"]["exp"]["categorical_cols"] == ["treatment"]
