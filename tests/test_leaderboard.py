"""The opt-in leaderboard: its client (src/leaderboard.py), the membership kept in stats.toml,
and the switch on the progress view.

No test reaches a real service. ``board`` stands in for it; without that fixture, any request
fails the test (``_isolated_stats`` in conftest.py).
"""
import html
import json
import re
from pathlib import Path

import pytest
import requests
from streamlit.testing.v1 import AppTest

from src import leaderboard, stats

_ROOT = str(Path(__file__).resolve().parents[1])
_VIEW = (
    "import sys\n"
    f"sys.path.insert(0, r'{_ROOT}')\n"
    "from src.widgets.progress_widgets import render_progress\n"
    "render_progress()\n"
)
_DELETED = "Your entry has been deleted."
_HELP = ("Turn on to join the leaderboard and view it. Turning it off deletes your entry. "
         "Turn it on again to rejoin.")
_OPT_IN = "Opt in to a public board: a nickname and four totals. Nothing is sent until you press Join."


def _answer(status, text):
    response = requests.Response()
    response.status_code, response._content = status, text.encode()
    return response


class Board:
    """Stands in for the service: keeps rows by id, records every request, and can be made to fail."""

    def __init__(self):
        self.sent = []          # (method, body), in order
        self.members = []       # the saved membership when each request arrived
        self.where = set()      # (url, timeout) of every request
        self.rows = {}
        self.fails = None       # an exception to raise, or a (status, text) to answer with

    def _handle(self, method, url, body, timeout):
        self.sent.append((method, body))
        self.members.append(stats.member())
        self.where.add((url, timeout))
        if isinstance(self.fails, Exception):
            raise self.fails
        if self.fails:
            return _answer(*self.fails)
        if method == "DELETE":
            self.rows.pop(body["id"], None)
            return _answer(200, '{"left": true}')
        self.rows[body["id"]] = body
        return _answer(200, json.dumps({"board": [
            {**{key: value for key, value in row.items() if key != "id"}, "you": row["id"] == body["id"]}
            for row in self.rows.values()]}))

    def post(self, url, json=None, timeout=None):
        return self._handle("POST", url, json, timeout)

    def delete(self, url, json=None, timeout=None):
        return self._handle("DELETE", url, json, timeout)

    @property
    def methods(self):
        return [method for method, _ in self.sent]


@pytest.fixture
def board(monkeypatch):
    service = Board()
    monkeypatch.setattr(requests, "post", service.post)
    monkeypatch.setattr(requests, "delete", service.delete)
    return service


@pytest.fixture
def counted():
    """Something counted: the switch is only offered once there is."""
    stats.bump({"extractions": 2, "cells": 3400})
    stats.bump({"analyses": 5})
    return stats.load()


def _run(at):
    at.run(timeout=60)
    assert not at.exception, [e.value for e in at.exception]
    return at


def _tab():
    """A trophy tab: its own session over the one stats file."""
    return _run(AppTest.from_string(_VIEW))


def _switch(at, on):
    at.toggle[0].set_value(on)
    return _run(at)


def _boards(at):
    """The HTML of each board on the page. The table is the app's own, not a Streamlit widget."""
    return [block.proto.body for block in at.get("html") if "<table class='fp-board'" in block.proto.body]


def _text(markup):
    """What a cell shows: its tags and its screen-reader-only words taken out."""
    return html.unescape(re.sub(r"<span class='fp-sr'>.*?</span>|<[^>]+>", "", markup)).strip()


def _drawn(at):
    """The board's rows as cell texts: [place, name, achievements, cells, extractions, analyses],
    or ["⋮", "N more"] where rows are left out."""
    (board,) = _boards(at)
    return [[_text(cell) for cell in re.findall(r"<td[^>]*>(.*?)</td>", row, re.S)]
            for row in re.findall(r"<tr[^>]*>(.*?)</tr>", board.split("<tbody>")[1], re.S)]


def _places(at):
    return [row[0] for row in _drawn(at)]


def _names(at):
    return [row[1] for row in _drawn(at)]


def _mine(at):
    """The names marked as the viewer's own: red and bold to the eye, "(you)" to a screen reader."""
    (board,) = _boards(at)
    assert re.search(r"\.fp-board-you td:nth-child\(2\)\{color:#[0-9a-f]{6};font-weight:700\}", board)
    return [_text(name) for name in re.findall(
        r"<tr class='fp-board-you'><td>[^<]*</td><td>(.*?)<span class='fp-sr'> \(you\)</span></td>", board)]


def _join(at, name):
    at.text_input[0].set_value(name)
    at.button[0].click()
    return _run(at)


def test_nothing_is_offered_before_anything_is_counted_or_with_an_unreadable_file():
    assert not _tab().toggle
    stats._STATS_PATH.write_text("days = \n")
    assert not _tab().toggle


def test_by_default_the_switch_is_off_and_nothing_is_sent(counted):
    """No ``board`` here: opening, counting, and switching on and off again must send nothing."""
    at = _tab()
    assert [(toggle.label, toggle.value, toggle.disabled) for toggle in at.toggle] == [("🌍 Leaderboard", False, False)]
    # The leaderboard is a section of its own: the switch's label is its title, at the page title's size.
    assert any(".st-key-leaderboard_title [data-testid='stWidgetLabel'] p{font-size:1.5rem;font-weight:700"
               in block.proto.body for block in at.get("html"))
    # A switch cannot be a heading, so one is there for a screen reader's list of sections.
    assert any("<h2 class='fp-sr'>Leaderboard</h2>" in block.proto.body for block in at.get("html"))
    assert not at.text_input and not _boards(at)
    assert [caption.value for caption in at.caption] == [_OPT_IN], "switched off, the section says what it is"
    assert at.toggle[0].help == _HELP
    stats.bump({"analyses": 1})
    _run(at)

    _switch(at, True)       # on shows exactly what would be sent, and sends nothing by itself
    assert (at.text_input[0].label, at.text_input[0].max_chars) == ("Nickname", 24)
    (told,) = [caption.value for caption in at.caption]
    achievements = len(stats.earned(stats.load()))
    assert f"🧫 Cells 3,400 · 🔬 Extractions 2 · 📈 Analyses 6 · 🏅 Achievements {achievements}" in told
    assert "never sends your data or file names" in told and "delete your entry" in told
    assert told.endswith("Turn the switch off at any time to delete your entry. "
                         f"If you move the app, move `{stats._STATS_PATH}` with it to keep your record.")

    _switch(at, False)
    assert not at.text_input and [caption.value for caption in at.caption] == [_OPT_IN] and not at.success
    assert stats.member() is None


def test_a_linux_install_is_not_told_to_move_the_file(counted, tmp_path, monkeypatch):
    """There the file lives in the per-user config folder, not beside the app, and must stay."""
    import sys

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    installed = tmp_path / "flim-playground" / "stats.toml"
    installed.parent.mkdir()
    stats._STATS_PATH.rename(installed)
    monkeypatch.setattr(stats, "_STATS_PATH", installed)
    told = _switch(_tab(), True).caption[0].value
    assert told.endswith("Turn the switch off at any time to delete your entry.") and "move" not in told


def test_joining_sends_exactly_the_six_agreed_fields_and_draws_the_board(counted, board):
    at = _switch(_tab(), True)
    assert board.sent == []
    _join(at, "  Teal   Duck ")
    member = stats.member()
    assert member["name"] == "Teal Duck" and re.fullmatch("[0-9a-f]{32}", member["id"]) and len(member) == 2
    totals = {"cells": 3400, "extractions": 2, "analyses": 5, "achievements": len(stats.earned(counted))}
    assert board.sent == [("POST", {"id": member["id"], "name": "Teal Duck", **totals})]
    assert board.where == {(leaderboard.URL, 10)}
    assert _drawn(at) == [["🥇", "Teal Duck", str(totals["achievements"]), "3,400", "2", "5"]]
    assert at.toggle[0].value is True and not at.text_input and not at.error
    assert _mine(at) == ["Teal Duck"]
    # Joined, the page says what the switch now does and where the viewer stands. The name is in the table.
    assert [caption.value for caption in at.caption] == ["Turning the switch off deletes your entry."]
    assert "<caption>Your place: <b>1</b> of 1</caption>" in _boards(at)[0]
    assert at.toggle[0].help == _HELP, "the same words beside the switch once joined"
    assert not at.dataframe, "no Streamlit table: its search, download and menus would act on the drawn rows only"


def test_rows_are_ranked_in_the_service_order_with_medals_for_the_first_three(counted, board):
    leaderboard.join("Wren", counted)
    row = {"cells": 1, "extractions": 1, "analyses": 1, "achievements": 1, "you": False}
    names = ["Teal", "Wren", "Ada", "🥇 Faker", "Fifth"]

    def ranks(you):
        board.fails = (200, json.dumps({"board": [{**row, "name": name, "you": name == you} for name in names]}))
        at = _tab()
        assert _names(at) == names
        return _places(at), _mine(at), re.findall(r"<caption>(.*?)</caption>", _boards(at)[0])
    # The place has its own column and the viewer's own name is red and bold. Neither is part of
    # a name's text, so a nickname cannot fake them.
    medals = ["🥇", "🥈", "🥉", "4", "5"]
    assert ranks("Wren") == (medals, ["Wren"], ["Your place: <b>2</b> of 5"])
    assert ranks("Fifth") == (medals, ["Fifth"], ["Your place: <b>5</b> of 5"])
    assert ranks("nobody: this entry is hidden") == (medals, [], ["5 on the board"])
    board.fails = (200, '{"board": []}')
    at = _tab()
    assert not _boards(at) and "Nobody is on the board yet." in [caption.value for caption in at.caption]

    # "Rank by" is a control of the app's own, so the places are worked out again for the new order.
    board.fails = (200, json.dumps({"board": [
        {**row, "name": name, "cells": cells, "you": name == "Fifth"} for cells, name in enumerate(names)]}))
    at = _tab()
    rank = at.button_group[0]
    assert (rank.label, rank.value) == ("Rank by", "achievements")
    assert [(option.content_icon, option.content) for option in rank.proto.options] == [
        ("🏅", "Achievements"), ("🧫", "Cells"), ("🔬", "Extractions"), ("📈", "Analyses")]
    assert re.findall(r"aria-sort='descending'>(.*?)<", _boards(at)[0]) == ["🏅"], "the ranked column says so"
    sent = len(board.sent)
    rank.set_value("cells")
    _run(at)
    assert _names(at) == names[::-1] and _places(at) == medals
    assert _mine(at) == ["Fifth"], "the colour moves with the person, the place stays with the row"
    assert "<caption>Your place: <b>1</b> of 5</caption>" in _boards(at)[0]
    assert len(board.sent) == sent, "re-ranking asks the service nothing"
    assert re.findall(r"aria-sort='descending'>(.*?)<", _boards(at)[0]) == ["🧫"]


def test_a_long_board_draws_the_first_five_the_viewer_with_neighbours_and_the_last_three(counted, board):
    from src.widgets.progress_widgets import _window

    def ranks(length, me=None):
        return [place + 1 for place in _window([{"you": place + 1 == me} for place in range(length)])]
    ends = [118, 119, 120]
    assert ranks(120, me=100) == [1, 2, 3, 4, 5, 99, 100, 101, *ends]
    assert ranks(120) == ranks(120, me=1) == ranks(120, me=4) == [1, 2, 3, 4, 5, *ends], "hidden, or in the top"
    assert ranks(120, me=5) == [1, 2, 3, 4, 5, 6, *ends]
    assert ranks(120, me=9) == [1, 2, 3, 4, 5, 8, 9, 10, *ends]
    assert ranks(120, me=117) == [1, 2, 3, 4, 5, 116, 117, *ends]
    assert ranks(120, me=120) == [1, 2, 3, 4, 5, *ends]
    # A marker for one left-out row would take that row's room, so the row is drawn.
    assert ranks(120, me=8) == [1, 2, 3, 4, 5, 6, 7, 8, 9, *ends]
    assert ranks(9) == list(range(1, 10)) and ranks(10) == [1, 2, 3, 4, 5, 8, 9, 10]
    assert [ranks(length) for length in (0, 1, 3)] == [[], [1], [1, 2, 3]]

    # On the page a marker row stands for the rows left out, and each rank is the real place.
    leaderboard.join("P100", counted)
    board.fails = (200, json.dumps({"board": [
        {"name": f"P{rank}", "achievements": 200 - rank, "cells": rank, "extractions": 1, "analyses": 1,
         "you": rank == 100} for rank in range(1, 121)]}))
    at = _tab()
    assert _places(at) == ["🥇", "🥈", "🥉", "4", "5", "⋮", "99", "100", "101", "⋮", "118", "119", "120"]
    assert _names(at) == ["P1", "P2", "P3", "P4", "P5", "93 more", "P99", "P100", "P101", "16 more",
                          "P118", "P119", "P120"]
    assert _drawn(at)[5] == ["⋮", "93 more"] and _drawn(at)[6] == ["99", "P99", "101", "99", "1", "1"]
    assert _mine(at) == ["P100"] and "<caption>Your place: <b>100</b> of 120</caption>" in _boards(at)[0]
    # Ranked by another total, the same view is cut from the new order: P100 is now 21st.
    at.button_group[0].set_value("cells")
    _run(at)
    assert _places(at) == ["🥇", "🥈", "🥉", "4", "5", "⋮", "20", "21", "22", "⋮", "118", "119", "120"]
    assert _names(at)[5:10] == ["14 more", "P101", "P100", "P99", "95 more"] and _mine(at) == ["P100"]
    assert "<caption>Your place: <b>21</b> of 120</caption>" in _boards(at)[0]


def test_rank_by_orders_by_one_total_and_keeps_people_level_on_it_in_the_service_order():
    from src.widgets.progress_widgets import _ranked

    rows = [{"name": name, "you": name == "Wren", "achievements": won, "cells": cells, "extractions": runs,
             "analyses": 0} for name, won, cells, runs in (
                ("Teal", 12, 100, 1), ("Wren", 9, 900, 1), ("Ada", 3, 500, 7), ("Bo", 2, 50, 1))]

    def shown(by):
        return [row["name"] for row in _ranked(rows, by)]
    assert shown("achievements") == ["Teal", "Wren", "Ada", "Bo"]
    assert shown("cells") == ["Wren", "Ada", "Teal", "Bo"]
    assert shown("extractions") == ["Ada", "Teal", "Wren", "Bo"]


def test_one_open_makes_one_request_across_reruns(counted, board):
    leaderboard.join("Teal", counted)
    at = _tab()
    _run(_run(at))
    stats.bump({"analyses": 1})
    _run(at)
    assert board.methods == ["POST", "POST"], "the join, then this tab's one refresh"
    assert [row[5] for row in _drawn(at)] == ["5"], "a tab left open keeps the board it fetched"
    _tab()
    assert board.methods == ["POST"] * 3 and board.sent[-1][1]["analyses"] == 6, "a newly opened tab refreshes once"


def test_an_older_tab_with_its_switch_off_does_not_remove_an_entry_joined_elsewhere(counted, board):
    older = _tab()                  # opened before joining: its switch is off
    before = older.toggle[0].key
    _join(_switch(_tab(), True), "Teal")
    joined = stats.member()
    _run(older)                     # pressing R, or any other rerun
    assert "DELETE" not in board.methods and stats.member() == joined
    assert older.toggle[0].value is True and _names(older) == ["Teal"]
    # A browser can send a switch's old state again, and the server cannot tell that from a
    # click. The entry's switch is therefore another widget than the one drawn before joining.
    assert older.toggle[0].key != before


def test_a_switch_removes_only_the_entry_it_was_drawn_for(counted, board):
    leaderboard.join("Teal", counted)
    stale = _tab()                  # shows the first entry's switch, on
    assert leaderboard.leave() and leaderboard.join("Teal", counted)[0]     # left and joined again elsewhere
    second = stats.member()["id"]
    _switch(stale, False)           # the first entry's switch going off: a late click, or an old one sent again
    assert stats.member()["id"] == second and board.methods.count("DELETE") == 1
    assert stale.toggle[0].value is True, "the tab now shows the second entry's own switch"
    _switch(stale, False)
    assert stats.member() is None and second not in board.rows


def test_a_tab_that_left_shows_an_entry_joined_in_another_tab(counted, board):
    leaderboard.join("Teal", counted)
    at = _switch(_tab(), False)
    assert [note.value for note in at.success] == [_DELETED]
    _join(_switch(_tab(), True), "Wren")
    sent = len(board.sent)
    _run(at)
    assert _names(at) == ["Wren"] and board.methods[sent:] == ["POST"]
    assert not at.info and not at.success, "neither 'can't be reached' nor the old 'deleted' line"


def test_joining_from_an_older_tab_keeps_the_first_entry(counted, board):
    first, second = _switch(_tab(), True), _switch(_tab(), True)     # both show the form
    _join(first, "Teal")
    joined = stats.member()
    _join(second, "Wren")
    # A second id would strand the first entry on the board with no key left to remove it.
    assert stats.member() == joined and list(board.rows) == [joined["id"]]
    assert [body["name"] for _, body in board.sent] == ["Teal", "Teal"]
    assert _names(second) == ["Teal"]


@pytest.mark.parametrize(("status", "why"), [(400, "nickname"), (409, "full"), (429, "minute"), (403, "refused")])
def test_a_refused_join_leaves_no_membership_and_says_why(counted, board, status, why):
    board.fails = (status, '{"error": "no"}')
    at = _join(_switch(_tab(), True), "Teal")
    assert stats.member() is None and board.methods == ["POST"]
    assert why in at.error[0].value and at.text_input, "the form stays, to try again"
    board.fails = None
    _join(at, "Teal")
    assert stats.member()["name"] == "Teal" and not at.error and _boards(at)


def test_joining_while_the_service_is_down_keeps_the_membership_for_the_next_open(counted, board):
    board.fails = requests.ConnectionError("down")
    at = _join(_switch(_tab(), True), "Teal")
    assert stats.member()["name"] == "Teal" and at.toggle[0].value is True
    assert "can't be reached" in at.info[0].value and not _boards(at)
    board.fails = None
    assert _names(_tab()) == ["Teal"]


@pytest.mark.parametrize("name", ["C:\\x", "   ", ""])
def test_a_nickname_that_cannot_be_kept_is_refused_and_the_counts_are_untouched(counted, name):
    """``C:\\x`` writes a file the toml library cannot read back, which would stop all counting."""
    before = stats._STATS_PATH.read_bytes()
    rows, why = leaderboard.join(name, counted)     # no ``board``: nothing may be sent either
    assert rows is None and "nickname" in why
    assert stats._STATS_PATH.read_bytes() == before and stats.member() is None
    stats.bump({"analyses": 1})
    assert stats.summary(stats.load())["analyses"] == 6, "counting goes on"


def test_a_count_after_joining_keeps_the_membership(counted, board):
    leaderboard.join("王文轩 🙂", counted)
    member = stats.member()
    assert member["name"] == "王文轩 🙂" and stats.load() == counted, "the counts do not see the membership"
    stats.bump({"analyses": 1})
    assert stats.member() == member and stats.summary(stats.load())["analyses"] == 6


def test_turning_the_switch_off_removes_the_entry_at_once(counted, board):
    leaderboard.join("Teal", counted)
    key = stats.member()["id"]
    at = _switch(_tab(), False)
    assert board.sent[-1] == ("DELETE", {"id": key}) and board.rows == {} and stats.member() is None
    assert board.members[-1] == {"id": key, "name": "Teal", "leaving": True}, "marked before asking"
    assert [note.value for note in at.success] == [_DELETED]
    assert (at.toggle[0].value, at.toggle[0].disabled) == (False, False) and not _boards(at)
    assert stats.load() == counted, "the person's own counts stay"
    sent = len(board.sent)
    _run(at)
    assert not _tab().success and len(board.sent) == sent, "opted out: later opens send nothing"

    # The whole title is the switch, so a stray click must cost one press and not the nickname.
    assert _switch(at, True).text_input[0].value == "Teal"
    at.button[0].click()
    _run(at)
    assert stats.member()["name"] == "Teal" and stats.member()["id"] != key and not at.success, (
        "opting back in is a new entry with a new id")


def test_a_choice_to_leave_that_cannot_be_saved_sends_nothing_and_says_so(counted, board, monkeypatch):
    leaderboard.join("Teal", counted)
    joined = stats.member()
    at = _tab()
    sent = len(board.sent)

    def read_only(table):
        raise PermissionError("stats.toml is read-only")
    monkeypatch.setattr(stats, "set_member", read_only)
    _switch(at, False)
    assert len(board.sent) == sent and stats.member() == joined
    assert "couldn't be saved" in at.error[0].value and "still on the leaderboard" in at.error[0].value
    assert at.toggle[0].value is True and _boards(at), "still a member, so the switch is back on"
    monkeypatch.undo()


@pytest.mark.parametrize("failure", [
    requests.ConnectionError("down"),
    (200, "<html>Wi-Fi login</html>"),      # a login page answering 200 is not a confirmation
    (503, "<html>error 1027</html>"),
    (200, '{"left": false}'),
    UnicodeDecodeError("utf-8", b"\xff", 0, 1, "a malformed redirect"),
])
def test_a_removal_the_service_did_not_confirm_keeps_the_key_and_is_retried(counted, board, failure):
    leaderboard.join("Teal", counted)
    key = stats.member()["id"]
    at = _tab()
    board.fails = failure
    _switch(at, False)
    assert stats.member() == {"id": key, "name": "Teal", "leaving": True}, "the id is the only key to the entry"
    assert "couldn't be deleted yet" in at.warning[0].value and not at.success and not _boards(at)
    assert (at.toggle[0].value, at.toggle[0].disabled, at.toggle[0].help) == (False, True, _HELP)

    del board.sent[:]
    _run(at)
    assert board.sent == [], "one try per open tab"
    stats.bump({"analyses": 1})
    assert leaderboard.sync(stats.load()) is None and leaderboard.join("Wren", stats.load())[0] is None
    assert board.sent == [], "no scores while the removal is pending"
    assert "couldn't be deleted yet" in _tab().warning[0].value
    assert board.sent == [("DELETE", {"id": key})] and stats.member()["leaving"] is True

    board.fails = None
    reopened = _tab()
    assert board.methods == ["DELETE", "DELETE"] and stats.member() is None and key not in board.rows
    assert [note.value for note in reopened.success] == [_DELETED] and not reopened.warning
    assert (reopened.toggle[0].value, reopened.toggle[0].disabled) == (False, False)


def test_a_bad_answer_never_raises_and_half_a_character_is_drawn(counted, board):
    leaderboard.join("Teal", counted)
    row = {"name": "x", "cells": 1, "extractions": 1, "analyses": 1, "achievements": 1, "you": False}
    for bad in [(200, "<html>"), (200, "[]"), (200, '{"board": 5}'), (200, '{"board": [5]}'),
                (200, json.dumps({"board": [{**row, "name": 5}]})),
                (200, json.dumps({"board": [{**row, "cells": "many"}]})),
                (200, '{"board": [{"name": "x"}]}'), (500, json.dumps({"board": [row]})),
                *[(200, json.dumps({"board": [{**row, "cells": cells}]})) for cells in (1e300, 10**30, -1, 1.5, True)],
                requests.Timeout("slow"), UnicodeDecodeError("utf-8", b"\xff", 0, 1, "a malformed redirect"),
                (200, json.dumps({"board": [{**row, "analyses": 10**30}]}))]:
        board.fails = bad
        assert leaderboard.sync(counted) is None, bad
    at = _tab()
    assert "can't be reached" in at.info[0].value and not _boards(at) and at.toggle[0].value is True
    assert stats.member()["name"] == "Teal", "an unreachable board is no reason to forget the entry"

    # The service removes half characters; a page cannot be sent with one in it anyway.
    board.fails = (200, json.dumps({"board": [{**row, "name": "abc\ud83d"}, {**row, "name": "<b>*x*</b>"}]}))
    at = _tab()
    assert _names(at) == ["abc?", "<b>*x*</b>"]
    # A stranger's nickname is text. The app draws the table itself, so it escapes every name.
    assert "<td>&lt;b&gt;*x*&lt;/b&gt;</td>" in _boards(at)[0] and "<b>*x*" not in _boards(at)[0]
