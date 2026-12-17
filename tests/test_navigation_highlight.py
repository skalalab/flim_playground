"""The navigation bar marks the page being rendered, read from the browser URL."""
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

_ROOT = str(Path(__file__).resolve().parents[1])

_MENU_SCRIPT = (
    "import sys\n"
    f"sys.path.insert(0, r'{_ROOT}')\n"
    "from src.navigation import render_top_menu\n"
    "render_top_menu()\n"
)

_PILL = "background-color:#fff"


def _highlighted_links(monkeypatch, url):
    from streamlit.runtime.context import ContextProxy
    from streamlit.testing.v1 import AppTest

    # AppTest has no browser session; stand in for the URL the frontend reports.
    monkeypatch.setattr(ContextProxy, "url", property(lambda self: url))
    at = AppTest.from_string(_MENU_SCRIPT).run(timeout=60)
    assert not at.exception, [e.value for e in at.exception]
    bars = [m.value for m in at.markdown if "background-color:#f0f0f0" in m.value]
    assert len(bars) == 1, "exactly one element is the navigation bar"
    links = re.findall(r"<a href='([^']*)' style='([^']*)'>([^<]*)</a>", bars[0])
    assert [label for _, _, label in links] == ["Home", "Data Extraction", "Data Analysis"]
    # Only the current page is bold; the other links read as plain links.
    assert [label for _, style, label in links if "font-weight:bold" in style] == \
        [label for _, style, label in links if _PILL in style]
    return [label for _, style, label in links if _PILL in style]


@pytest.mark.parametrize(("url", "expected"), [
    ("http://localhost:8501/data_extraction", "Data Extraction"),
    ("http://localhost:8501/data_analysis", "Data Analysis"),
    ("http://localhost:8501", "Home"),
    ("http://localhost:8501/", "Home"),
    # A deployment base path is not a page name: still the main page.
    ("https://example.org/flim", "Home"),
])
def test_current_page_link_is_highlighted(monkeypatch, url, expected):
    assert _highlighted_links(monkeypatch, url) == [expected]


def test_unknown_url_highlights_nothing(monkeypatch):
    assert _highlighted_links(monkeypatch, None) == []


def _bar_html(script):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_string(script).run(timeout=60)
    assert not at.exception, [e.value for e in at.exception]
    bars = [m.value for m in at.markdown if "background-color:#f0f0f0" in m.value]
    assert len(bars) == 1
    return bars[0]


def test_bar_touches_the_page_unless_a_page_asks_for_room():
    # Home keeps its bar flush; Data Extraction and Data Analysis pass space_below="0.5rem".
    assert "margin-bottom:0;" in _bar_html(_MENU_SCRIPT)
    with_room = _MENU_SCRIPT.replace("render_top_menu()", "render_top_menu(space_below='0.5rem')")
    assert "margin-bottom:0.5rem;" in _bar_html(with_room)


_INSTALL_URL = "https://github.com/skalalab/flim_playground#install"


def _single_page_bar(tmp_path, monkeypatch, url):
    """Render the bar the way Streamlit Cloud does: ``pages/data_analysis.py`` IS the app.

    Streamlit has no ``pages/`` directory beside that entrypoint, so it serves that
    one script at every path while the browser URL still names whatever was clicked.
    """
    from streamlit.runtime.context import ContextProxy
    from streamlit.testing.v1 import AppTest

    entry = tmp_path / "pages" / "data_analysis.py"
    entry.parent.mkdir()
    entry.write_text(_MENU_SCRIPT, encoding="utf-8")
    monkeypatch.setattr(ContextProxy, "url", property(lambda self: url))
    at = AppTest.from_file(str(entry)).run(timeout=60)
    assert not at.exception, [e.value for e in at.exception]
    bars = [m.value for m in at.markdown if "background-color:#f0f0f0" in m.value]
    assert len(bars) == 1, "exactly one element is the navigation bar"
    return bars[0]


def _page_links(bar):
    return re.findall(r"<a href='([^']*)' style='([^']*)'>([^<]*)</a>", bar)


def test_single_page_deployment_offers_only_the_page_it_serves(tmp_path, monkeypatch):
    bar = _single_page_bar(tmp_path, monkeypatch, "https://flim-playground.streamlit.app/")
    assert [label for _, _, label in _page_links(bar)] == ["Data Analysis"]
    assert "'/data_extraction'" not in bar, "no link to a page this deployment cannot serve"


def test_single_page_deployment_highlights_the_page_the_url_misnames(tmp_path, monkeypatch):
    # The deployed bug: /data_extraction renders Data Analysis, and the bar said
    # "Data Extraction" because it read the URL instead of what was served.
    bar = _single_page_bar(
        tmp_path, monkeypatch, "https://flim-playground.streamlit.app/data_extraction"
    )
    assert [label for _, style, label in _page_links(bar) if _PILL in style] == ["Data Analysis"]


def test_single_page_deployment_points_at_the_desktop_app(tmp_path, monkeypatch):
    bar = _single_page_bar(tmp_path, monkeypatch, "https://flim-playground.streamlit.app/")
    assert _INSTALL_URL in bar
    assert "Data Extraction: get the desktop app" in bar


def test_full_app_does_not_advertise_the_desktop_app():
    assert _INSTALL_URL not in _bar_html(_MENU_SCRIPT)


_AVAILABLE_SCRIPT = (
    "import sys\n"
    f"sys.path.insert(0, r'{_ROOT}')\n"
    "import streamlit as st\n"
    "from src.navigation import data_extraction_available\n"
    "st.text(str(data_extraction_available()))\n"
)


def _extraction_available(monkeypatch, url, entry=None):
    from streamlit.runtime.context import ContextProxy
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr(ContextProxy, "url", property(lambda self: url))
    if entry is None:
        at = AppTest.from_string(_AVAILABLE_SCRIPT).run(timeout=60)
    else:
        entry.parent.mkdir(exist_ok=True)
        entry.write_text(_AVAILABLE_SCRIPT, encoding="utf-8")
        at = AppTest.from_file(str(entry)).run(timeout=60)
    assert not at.exception, [e.value for e in at.exception]
    return at.text[0].value == "True"


def test_data_extraction_is_unavailable_only_on_the_single_page_deployment(tmp_path, monkeypatch):
    online = tmp_path / "pages" / "data_analysis.py"
    assert not _extraction_available(
        monkeypatch, "https://flim-playground.streamlit.app/", entry=online)
    # The desktop app and a local `streamlit run main.py` serve both pages.
    assert _extraction_available(monkeypatch, "http://localhost:8501/data_analysis")
    # AppTest reports no URL, so page tests exercise the deployment that has both.
    assert _extraction_available(monkeypatch, None, entry=online)


def _analysis_page(monkeypatch, url):
    from streamlit.runtime.context import ContextProxy
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr(ContextProxy, "url", property(lambda self: url))
    at = AppTest.from_file(str(Path(_ROOT) / "pages" / "data_analysis.py")).run(timeout=90)
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_online_upload_links_to_the_desktop_data_extraction(monkeypatch):
    at = _analysis_page(monkeypatch, "https://flim-playground.streamlit.app/")
    assert not any("another source" in w.label for w in at.checkbox)
    assert "_use_data_extraction" not in at.session_state.to_dict()
    assert _INSTALL_URL in at.info[0].value
    assert at.get("file_uploader")[0].proto.label == "Upload your table"


def test_full_app_upload_links_to_data_extraction(monkeypatch):
    at = _analysis_page(monkeypatch, None)
    assert not any("another source" in w.label for w in at.checkbox)
    assert "_use_data_extraction" not in at.session_state.to_dict()
    assert "[Data Extraction](/data_extraction)" in at.info[0].value
    assert at.info[0].value.startswith("**Upload a dataset to get started**: your own table or one from ")


_TROPHY = "href='/?progress=1'"


def test_the_trophy_appears_once_something_is_counted():
    from src import stats

    assert _TROPHY not in _bar_html(_MENU_SCRIPT), "a fresh install shows nothing new"
    stats.bump({"extractions": 1})
    bar = _bar_html(_MENU_SCRIPT)
    assert _TROPHY in bar and "target='_blank'" in bar, "a new tab, so the working tab keeps its table"
    # Still the three page links: the trophy is not one of them.
    assert [label for _, _, label in _page_links(bar)] == ["Home", "Data Extraction", "Data Analysis"]


def test_the_first_count_adds_the_trophy_to_the_bar_already_drawn():
    """Its pop-up would otherwise point at a trophy that only the next rerun draws."""
    counting = _MENU_SCRIPT + "from src.widgets.progress_widgets import count\ncount('a table', {'analyses': 1})\n"
    assert _TROPHY in _bar_html(counting)
    assert _TROPHY in _bar_html(counting), "and it stays on the next run, when nothing new is counted"


def test_single_page_deployment_has_no_trophy_and_no_progress_view(tmp_path, monkeypatch):
    from src import stats

    stats.bump({"extractions": 1})
    assert "🏆" not in _single_page_bar(tmp_path, monkeypatch, "https://flim-playground.streamlit.app/?progress=1")


def _progress_view(counted, url="http://localhost:8501/?progress=1", monkeypatch=None, year=None):
    """The view as the trophy opens it; ``counted`` is the file's text, a dict of days, or None."""
    import toml
    from streamlit.runtime.context import ContextProxy
    from streamlit.testing.v1 import AppTest

    from src import stats

    if counted is not None:
        stats._STATS_PATH.write_text(
            counted if isinstance(counted, str) else toml.dumps({"days": counted}), encoding="utf-8")
    if monkeypatch:
        monkeypatch.setattr(ContextProxy, "url", property(lambda self: url))
    at = AppTest.from_string(_MENU_SCRIPT + "import streamlit as st\nst.text('the page itself')\n")
    at.query_params["progress"] = "1"
    at.run(timeout=60)
    if year:
        at.button_group[0].set_value(year).run(timeout=60)
    assert not at.exception, [e.value for e in at.exception]
    assert not at.text, "the view replaces the page it was opened on"
    return at, "\n".join(block.proto.body for block in at.get("html"))


def test_the_progress_view_shows_only_what_has_happened():
    at, page = _progress_view({"2026-01-05": {
        "extractions": 2, "fovs": 12, "cells": 3400,
        "modules": {"Phasor Plot": 1, "A <b>renamed</b> module": 4}}})
    # No analysis was counted, so there is no Analyses total; nor a row for an unused module.
    assert {m.label: m.value for m in at.metric} == {
        "🔬 Extractions": "2", "🖼️ Fields of view": "12", "🧫 Cells": "3,400"}
    assert "Classification" not in page
    # The file's own names are text, never markup.
    assert "A &lt;b&gt;renamed&lt;/b&gt; module" in page and "<b>renamed" not in page
    assert "🌀 Phasor Plot" in page


def test_unearned_achievements_stay_hidden():
    from src import stats

    _, page = _progress_view({"2026-01-05": {"extractions": 1}})
    assert "🌅 First light" in page and f"🏅 1 / {len(stats.ACHIEVEMENTS)}" in page
    assert page.count("🔒") == len(stats.ACHIEVEMENTS) - 1
    for _, name, how, *_ in stats.ACHIEVEMENTS[1:]:
        assert name not in page and how not in page, f"{name} is told before it is earned"


def test_the_calendar_has_a_snake_and_stills_it_for_reduced_motion():
    _, page = _progress_view({"2026-01-05": {"extractions": 1}})
    assert page.count("fp-cal-snake") > 5 and "offset-path:path(" in page
    assert "prefers-reduced-motion:reduce){.fp-cal-snake{display:none}" in page
    assert "<svg" not in page and "<script" not in page, "st.html removes inline SVG, and no script is needed"


def test_year_buttons_appear_only_with_counts_older_than_the_calendar():
    from datetime import date, timedelta

    recent = (date.today() - timedelta(days=30)).isoformat()
    at, page = _progress_view({recent: {"extractions": 1}})
    assert not at.button_group and f"{date.today():%B %Y}" in page
    at, page = _progress_view({recent: {"extractions": 1}, "2024-03-08": {"extractions": 3}}, year="2024")
    assert at.button_group[0].options == ["Last 12 months", *sorted({recent[:4], "2024"}, reverse=True)]
    assert "Activity from January 2024 to December 2024: 3 counted on 1 day'" in page
    assert "Fri 8 Mar 2024: Extractions 3" in page


def test_the_progress_view_with_nothing_counted_or_an_unreadable_file():
    at, _ = _progress_view(None)
    assert any("Nothing counted yet" in i.value for i in at.info)
    at, _ = _progress_view("days = \n")
    assert any(w.value.startswith("Counting has stopped") and "stats.toml" in w.value for w in at.warning)
    assert not at.metric


def test_the_progress_tab_is_its_own_place_not_home(monkeypatch):
    at, _ = _progress_view({"2026-01-05": {"extractions": 1}}, monkeypatch=monkeypatch)
    bar = next(m.value for m in at.markdown if "background-color:#f0f0f0" in m.value)
    assert not _page_links(bar), "nothing is loaded in this tab, so a page link would open an empty page"
    # The trophy marks the place and no longer opens another copy of it.
    assert "aria-current='page'" in bar and _TROPHY not in bar
