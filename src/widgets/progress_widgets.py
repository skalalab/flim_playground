"""The hidden progress view: totals, a year of activity with a snake in it, module counts
and achievements.

Opened from the trophy beside the version number (``navigation.render_top_menu``). It only
reads ``stats.toml``. The pages count through ``count`` below, which also announces what a
count earned.

The pictures are plain HTML and CSS: ``st.html`` removes inline SVG, and nothing here needs
a script.
"""
import hashlib
import html
import sys
from datetime import date, timedelta

import streamlit as st

from src import config, leaderboard, stats
from src.column_roles import code_span
from src.emojis import sad_emoji
from src.navigation import show_trophy
from src.vis.plot_defaults import get_context_theme_color

_TOTALS = (("🔬 Extractions", "extractions"), ("🖼️ Fields of view", "fovs"),
           ("🧫 Cells", "cells"), ("📈 Analyses", "analyses"))
_MODULE_EMOJI = {
    "Feature Comparison": "⚖️", "Feature Histogram": "📶", "2D Feature Distribution": "🎯",
    "Phasor Plot": "🌀", "Dimension Reduction": "🗺️", "Hierarchical Clustering": "🌳",
    "Classification": "🤖",
}
_ROLLING = "Last 12 months"

# Calendar geometry in px. The snake's path is a CSS path(), which has no relative units.
_CELL, _GAP = 13, 3
_STEP = _CELL + _GAP
_LEFT, _TOP = 32, 20                    # room for the weekday and month labels
_LOOP = 26                              # seconds from one pass of the snake to the next
_EATEN, _REGROW = 3.0, 1.2              # seconds a square stays empty, then takes to come back
_SEGMENTS = 5
# One blue, four steps, from the page's end of the ramp in either theme. The quietest step
# still clears 2:1 against the page, so one counted thing never reads as an empty square.
# The snake takes the palette's second hue.
_BLUES = {False: ("#84b9f3", "#338ced", "#1b64be", "#0e3d7e"), True: ("#1757ac", "#257de0", "#6aabf1", "#b6d5f8")}
_BAR = {False: "#257de0", True: "#338ced"}
_SNAKE_BODY, _SNAKE_HEAD = "#f47230", "#e2591a"


def count(key, counts, module=None):
    """Count once per launch (``stats.count_once``) and announce any achievement it earned."""
    earned = stats.count_once(key, counts, module)
    for emoji, name in earned:
        # The trophy is the icon: st.toast refuses some emoji as an icon, and none in the text.
        st.toast(f"{emoji} **{name}**", icon="🏆")
    if earned:
        show_trophy()   # the first count of all always earns one, and the bar has no trophy yet


def _day_line(day, counts):
    """One day in words, for a square's tooltip."""
    parts = [f"{label} {counts[key]:,}" for key, label in
             (("extractions", "Extractions"), ("analyses", "Analyses")) if counts.get(key)]
    parts += [f"{name} {n:,}" for name, n in counts["modules"].items() if n]
    return f"{day:%a} {day.day} {day:%b %Y}: " + (" · ".join(parts) or "nothing counted")


def _calendar(days, dark, year=None):
    """One square per day, weeks left to right from Monday down, and a snake that eats them.

    ``year`` draws that calendar year; without it, the 53 weeks ending today.
    """
    today = date.today()
    if year:
        first, last = date(year, 1, 1), min(date(year, 12, 31), today)
    else:
        first = last = None
    start = (first or today - timedelta(weeks=52)) - timedelta(days=(first or today).weekday())
    first, last = first or start, last or today
    weeks = (last - start).days // 7 + 1
    shown = [start + timedelta(days=offset) for offset in range((last - start).days + 1)]
    counted = [days.get(day.isoformat(), {"modules": {}}) for day in shown]
    busiest = max([stats.activity(counts) for counts in counted] + [1])
    # The snake drops in above the first week, goes down one week and up the next, and leaves
    # on the right, its whole length outside the box at both ends. A square is eaten on its turn.
    run = _SEGMENTS + 2
    path_steps = run + weeks * 7 - 1 + run

    squares = []
    for offset, (day, counts) in enumerate(zip(shown, counted)):
        if day < first:
            squares.append("<i class='fp-cal-none'></i>")      # the first week's days of the year before
            continue
        title = html.escape(_day_line(day, counts), quote=True)
        amount = stats.activity(counts)
        if not amount:
            squares.append(f"<i title='{title}'></i>")
            continue
        week, weekday = divmod(offset, 7)
        turn = run + week * 7 + (weekday if week % 2 == 0 else 6 - weekday)
        squares.append(f"<i class='fp-cal-l{min(3, (amount * 4 - 1) // busiest)}' title='{title}' "
                       f"style='animation-delay:{turn / path_steps * _LOOP - _LOOP:.2f}s'></i>")

    def centre(week, weekday):
        return _LEFT + week * _STEP + _CELL / 2, _TOP + weekday * _STEP + _CELL / 2
    drop = centre(0, 0)
    points = [(drop[0], drop[1] - run * _STEP)]
    for week in range(weeks):
        ends = (0, 6) if week % 2 == 0 else (6, 0)
        points += [centre(week, ends[0]), centre(week, ends[1])]
    points.append((points[-1][0] + run * _STEP, points[-1][1]))
    path = "M" + " L".join(f"{x:g},{y:g}" for x, y in points)
    lag = _LOOP / path_steps * 0.92                          # just under one square behind
    snake = "".join(
        f"<b class='fp-cal-snake{'' if part else ' fp-cal-head'}' style='animation-delay:{part * lag - _LOOP:.2f}s'></b>"
        for part in reversed(range(_SEGMENTS)))

    mondays = [start + timedelta(weeks=week) for week in range(weeks)]
    labels = "".join(
        f"<span style='left:{_LEFT + week * _STEP}px;top:0'>{mondays[week]:%b}</span>"
        for week in range(1, weeks) if mondays[week].month != mondays[week - 1].month)
    labels += "".join(
        f"<span style='left:0;top:{_TOP + weekday * _STEP - 1}px'>{name}</span>"
        for weekday, name in ((0, "Mon"), (2, "Wed"), (4, "Fri")))

    eye = "radial-gradient(circle at 74% {at}%, #fff 0 1.5px, transparent 1.9px)"
    style = (
        ".fp-cal-scroll{overflow-x:auto}"
        f".fp-cal{{position:relative;overflow:hidden;width:{_LEFT + weeks * _STEP + _GAP}px;height:{_TOP + 7 * _STEP}px}}"
        ".fp-cal span{position:absolute;font-size:12px;line-height:14px}"
        f".fp-cal-grid{{position:absolute;left:{_LEFT}px;top:{_TOP}px;display:grid;grid-auto-flow:column;"
        f"grid-template-rows:repeat(7,{_CELL}px);grid-auto-columns:{_CELL}px;gap:{_GAP}px}}"
        # --fp-cal-empty is the square with nothing in it: the text colour at a tenth.
        ".fp-cal-grid i{border-radius:3px;--fp-cal-empty:color-mix(in srgb,currentColor 10%,transparent);"
        "background:var(--fp-cal-empty)}"
        ".fp-cal-grid i.fp-cal-none{background:none}"
        + "".join(f".fp-cal-grid i.fp-cal-l{step}{{--fp-cal-day:{blue};background:{blue};"
                  f"animation:fp-cal-eat {_LOOP}s linear infinite}}" for step, blue in enumerate(_BLUES[dark])) +
        # A square's own loop begins when the head reaches it: empty at once, back a little later.
        f"@keyframes fp-cal-eat{{0%,{_EATEN / _LOOP * 100:.1f}%{{background:var(--fp-cal-empty)}}"
        f"{(_EATEN + _REGROW) / _LOOP * 100:.1f}%,100%{{background:var(--fp-cal-day)}}}}"
        f".fp-cal-snake{{position:absolute;left:0;top:0;width:{_CELL - 1}px;height:{_CELL - 1}px;border-radius:4px;"
        f"background:{_SNAKE_BODY};offset-path:path('{path}');offset-rotate:auto;"
        f"animation:fp-cal-crawl {_LOOP}s linear infinite}}"
        f".fp-cal-head{{width:{_CELL + 1}px;height:{_CELL + 1}px;border-radius:5px;"
        f"background:{eye.format(at=27)},{eye.format(at=73)},{_SNAKE_HEAD}}}"
        "@keyframes fp-cal-crawl{from{offset-distance:0%}to{offset-distance:100%}}"
        # Reduced motion: the calendar as it is, with no snake.
        "@media (prefers-reduced-motion:reduce){.fp-cal-snake{display:none}.fp-cal-grid i{animation:none!important}}")
    within = [stats.activity(counts) for day, counts in zip(shown, counted) if day >= first]
    active = sum(1 for amount in within if amount)
    label = html.escape(f"Activity from {first:%B %Y} to {last:%B %Y}: {sum(within):,} counted "
                        f"on {active} day{'' if active == 1 else 's'}", quote=True)
    return (f"<style>{style}</style><div class='fp-cal-scroll'><div class='fp-cal' role='img' aria-label='{label}'>"
            f"{labels}<div class='fp-cal-grid'>{''.join(squares)}</div>{snake}</div></div>")


def _module_bars(per_module, blue):
    """A name, a bar and a count per module used, most used first. Names from the file are escaped."""
    names = sorted(per_module, key=per_module.get, reverse=True)   # stable: ties keep the file's order
    full = max(10, *per_module.values())      # a first use is a short bar, not a full one
    rows = "".join(
        f"<span>{_MODULE_EMOJI.get(name, '🧪')} {html.escape(name)}</span>"
        f"<div title='Used in {per_module[name]:,} {'analysis' if per_module[name] == 1 else 'analyses'}'>"
        f"<i style='width:{per_module[name] / full * 100:.1f}%'></i></div><b>{per_module[name]:,}</b>"
        for name in names)
    style = (
        ".fp-bars{display:grid;grid-template-columns:max-content 1fr max-content;gap:8px 12px;align-items:center;"
        "max-width:640px}"
        ".fp-bars b{font-weight:400;font-variant-numeric:tabular-nums}"
        # Square at the baseline, rounded at the end that carries the value.
        f".fp-bars i{{display:block;height:16px;border-radius:0 4px 4px 0;background:{blue}}}")
    return (f"<style>{style}</style><div class='fp-bars' role='group' "
            f"aria-label='Analyses each module was used in'>{rows}</div>")


def _achievements(days):
    """Earned ones by emoji and name; the rest as locks, so what is left stays a surprise."""
    earned = stats.earned(days)
    chips = "".join(f"<span role='listitem' title='{html.escape(how, quote=True)}'>{emoji} {html.escape(name)}</span>"
                    for emoji, name, how, *_ in earned)
    hidden = len(stats.ACHIEVEMENTS) - len(earned)
    chips += "<span class='fp-won-not' aria-hidden='true'>🔒</span>" * hidden
    style = (
        ".fp-won-count{font-size:1rem;font-weight:600;margin:0 0 8px;padding:0}"
        ".fp-won{display:flex;flex-wrap:wrap;gap:8px}"
        ".fp-won span{padding:4px 12px;border-radius:999px;white-space:nowrap;"
        "background:color-mix(in srgb,currentColor 8%,transparent)}"
        ".fp-won .fp-won-not{opacity:.45}")
    label = f"Achievements: {len(earned)} of {len(stats.ACHIEVEMENTS)} earned, the rest hidden until earned"
    return (f"<style>{style}</style><h3 class='fp-won-count' aria-label='{label}'>"
            f"🏅 {len(earned)} / {len(stats.ACHIEVEMENTS)}</h3><div class='fp-won' role='list'>{chips}</div>")


def render_progress():
    st.set_page_config(page_title="Your progress", page_icon="🏆")   # the tab is not the Home tab
    st.html("<h2>🏆 Your progress</h2>")
    _counts()
    _leaderboard()


# A scoreboard left open in its tab keeps up with the work going on in the other one.
@st.fragment(run_every="15s")
def _counts():
    days = stats.load()
    if days is None:
        st.warning(f"Counting has stopped: {code_span(stats._STATS_PATH)} cannot be read. Rename it "
                   f"to keep a copy, or delete it, and counting starts again. {sad_emoji}")
        return
    if not days:
        st.info("Nothing counted yet. Finish an extraction or draw a plot in Data Analysis, "
                "and it shows up here.")
        return
    totals = stats.summary(days)
    # Only what has happened: someone who never extracts is not shown three zeros.
    shown = [(label, totals[key]) for label, key in _TOTALS if totals[key]]
    for column, (label, total) in zip(st.columns(4), shown):
        column.metric(label, f"{total:,}")
    st.html(_achievements(days))

    dark = get_context_theme_color() != "black"
    year = None
    active = sorted(day for day, counts in days.items() if stats.activity(counts))
    # Year buttons only once there is something older than the calendar's own twelve months.
    if active and date.fromisoformat(active[0]) < date.today() - timedelta(weeks=53):
        choice = st.segmented_control(
            "Year", [_ROLLING, *sorted({day[:4] for day in active}, reverse=True)], default=_ROLLING,
            label_visibility="collapsed", key="progress_year")
        year = int(choice) if choice and choice != _ROLLING else None
    st.html(_calendar(days, dark, year))
    used = {name: uses for name, uses in totals["modules"].items() if uses}
    if used:
        st.html(_module_bars(used, _BAR[dark]))


# The opt-in leaderboard (src/leaderboard.py). Session State, so per open tab:
_ON = "leaderboard_on"          # the switch while not a member: on shows the join form
_NAME = "leaderboard_name"      # the nickname box
_BOARD = "leaderboard_board"    # (entry id, rows) this tab fetched; rows is None if unreachable
_TRIED = "leaderboard_tried"    # this tab has asked for a removal: a pending one is retried once per open tab
_NOTE = "leaderboard_note"      # (st function name, text) about the last click, until the next one
_RANK = "leaderboard_rank"      # the "Rank by" control: the total the board is ordered by
_LAST = "leaderboard_last"      # the nickname of the entry this tab removed, offered again in the form
_SWITCH = "🌍 Leaderboard"
_SWITCH_HELP = ("Turn on to join the leaderboard and view it. Turning it off deletes your entry. "
                "Turn it on again to rejoin.")
_BOARD_TOTALS = {"achievements": ("🏅", "Achievements"), "cells": ("🧫", "Cells"),
                 "extractions": ("🔬", "Extractions"), "analyses": ("📈", "Analyses")}
_MEDALS = ("🥇", "🥈", "🥉")
# Read by a screen reader, not drawn.
_UNSEEN = "position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%);white-space:nowrap"
_OWN_NAME = {False: "#c62828", True: "#ff6b6b"}    # a red that clears 4.5:1 on the light and the dark page


def _remove_entry(switch=None):
    """Ask the service to delete the entry, and note how that went. ``switch`` is the key clicked."""
    state = st.session_state
    state[_TRIED] = True
    # The whole title is the switch: a stray click on it must cost one press, not the nickname.
    state[_LAST] = (stats.member() or {}).get("name", "")
    try:
        left = leaderboard.leave()
    except Exception:
        if switch:
            state[switch] = True    # still a member, and nothing was sent
        state[_NOTE] = ("error", f"Your choice couldn't be saved in {code_span(stats._STATS_PATH)}, so your "
                                 f"entry is still on the leaderboard. Turn the switch off again to retry. {sad_emoji}")
        return
    if left:
        state[_ON] = False
        state[_NOTE] = ("success", "Your entry has been deleted.")


def _switched_off(switch, entry):
    """A click on the switch drawn for ``entry``. Only this removes an entry, and only that one."""
    state = st.session_state
    state.pop(_NOTE, None)
    member = stats.member()
    if not state[switch] and member and member["id"] == entry:
        _remove_entry(switch)


def _switch(member):
    """Draw the switch and return whether it is on.

    Each state is its own widget, and a membership's switch is keyed to that one entry. A
    browser can send a switch's old state again (an update that never arrived, a tab that
    reconnects), and the server cannot tell that from a click. So an "off" must never be able
    to name a switch that was drawn off for another reason: the switch of a tab opened before
    joining elsewhere is a different widget from the entry's own, which is only ever drawn on.
    """
    state = st.session_state
    if member is None:
        return st.toggle(_SWITCH, key=_ON, help=_SWITCH_HELP, on_change=lambda: state.pop(_NOTE, None))
    if member.get("leaving"):
        return st.toggle(_SWITCH, value=False, disabled=True, key=f"{_ON}_leaving", help=_SWITCH_HELP)
    # A short hash, so the entry's secret id stays out of the page.
    switch = f"{_ON}_{hashlib.sha256(member['id'].encode()).hexdigest()[:8]}"
    state.setdefault(switch, True)
    return st.toggle(_SWITCH, key=switch, help=_SWITCH_HELP, on_change=_switched_off, args=(switch, member["id"]))


def _join():
    state = st.session_state
    rows, why = leaderboard.join(state.get(_NAME, ""), stats.load() or {})
    member = stats.member()
    if member:
        state[_BOARD] = (member["id"], rows)
    state[_NOTE] = ("error", why)


# Its own fragment: _counts reruns every 15 s, and the board is asked for once per open tab.
@st.fragment
def _leaderboard():
    days = stats.load()
    if not days:
        return      # nothing counted yet, or an unreadable file: _counts has said so
    state = st.session_state
    member = stats.member()
    if member and member.get("leaving") and not state.get(_TRIED):
        _remove_entry()     # opening the page retries a removal the service never confirmed
        member = stats.member()
    # A section of its own: the switch's label is its title, drawn at the size of the page's.
    # A switch cannot be a heading, so an undrawn one keeps the section in a screen reader's list.
    st.html(f"<style>.fp-sr{{{_UNSEEN}}}.st-key-leaderboard_title label{{align-items:center}}"
            ".st-key-leaderboard_title [data-testid='stWidgetLabel'] p{font-size:1.5rem;font-weight:700}</style>"
            "<h2 class='fp-sr'>Leaderboard</h2>")
    with st.container(key="leaderboard_title"):
        on = _switch(member)
    level, note = state.get(_NOTE, ("", ""))
    # "Deleted" is about an entry that is gone: not shown beside one joined since in another tab.
    if note and not (member and level == "success"):
        getattr(st, level)(note)
    if member and member.get("leaving"):
        st.warning("Your entry couldn't be deleted yet. No more scores will be sent, and the app "
                   "tries again each time you open this page.")
    elif member:
        # How to take the entry back stays in sight: the tooltip alone hid it.
        st.caption("Turning the switch off deletes your entry.")
        # Asked once per tab for each entry, never on a rerun.
        if state.get(_BOARD, ("",))[0] != member["id"]:
            state[_BOARD] = (member["id"], leaderboard.sync(days))
        _board(state[_BOARD][1])
    elif on:
        sent = leaderboard.scores(days)
        # The file holds the counts and the key to the entry. A Linux install keeps it in the
        # per-user config folder, not beside the app, and there it must stay.
        beside_app = not (sys.platform.startswith("linux")
                          and stats._STATS_PATH.parent == config.get_persistent_dir())
        state.setdefault(_NAME, state.get(_LAST, ""))
        # A reading width: the text below is meant to be read in full before joining.
        with st.form("leaderboard_join", border=False, enter_to_submit=False, width=460):
            st.text_input("Nickname", max_chars=24, key=_NAME, width=320)
            st.caption(
                "Each time you open this page, the app sends this nickname, a random ID and four totals: "
                + " · ".join(f"{label} {sent[key]:,}" for key, label in (
                    ("cells", "🧫 Cells"), ("extractions", "🔬 Extractions"), ("analyses", "📈 Analyses"),
                    ("achievements", "🏅 Achievements")))
                + ". It never sends your data or file names.  \n"
                "Anyone can read the board. It also stores the date of your last update. Cloudflare "
                "hosts it and sees your IP address, as any website does.  \n"
                "Turn the switch off at any time to delete your entry."
                + (f" If you move the app, move {code_span(stats._STATS_PATH)} with it to keep your record."
                   if beside_app else ""))
            st.form_submit_button("Join", on_click=_join)
    else:
        st.caption("Opt in to a public board: a nickname and four totals. Nothing is sent until you press Join.")


def _ranked(rows, by):
    """The rows by one total, largest first. sorted is stable: people level on it keep the
    service's order, which is by achievements and then by cells."""
    return sorted(rows, key=lambda row: row[by], reverse=True)


def _window(rows):
    """The places to draw, so that a long board stays short: the first five, the viewer with a
    neighbour on each side, and the last three."""
    last = len(rows)
    me = next((place for place, row in enumerate(rows) if row["you"]), None)
    keep = {*range(5), *range(last - 3, last), *(() if me is None else range(me - 1, me + 2))}
    # A marker for one left-out row would take that row's room: draw the row.
    keep |= {place for place in range(last) if {place - 1, place + 1} <= keep}
    return sorted(keep & set(range(last)))


def _board_table(rows, by, dark):
    """The ranked rows as a table. The app draws it: a Streamlit table would bring a search, a
    download and menus that act on the drawn rows only, and would sort without the places.

    Every nickname is a stranger's text and is escaped, so a name can draw no markup. The place
    and the colour of the viewer's own name are not part of a name's text, so none can fake them.
    """
    me = next((place for place, row in enumerate(rows) if row["you"]), None)
    body, last = "", -1
    for place in _window(rows):
        if place != last + 1:
            body += (f"<tr class='fp-board-gap'><td aria-hidden='true'>⋮</td>"
                     f"<td colspan='5'>{place - last - 1:,} more</td></tr>")
        row, last = rows[place], place
        # The place is where the row stands in this order: a medal for the first three.
        cells = [_MEDALS[place] if place < 3 else f"{place + 1:,}",
                 html.escape(row["name"]) + ("<span class='fp-sr'> (you)</span>" if row["you"] else ""),
                 *(f"{row[key]:,}" for key in _BOARD_TOTALS)]
        own = " class='fp-board-you'" if row["you"] else ""
        body += f"<tr{own}>" + "".join(f"<td>{cell}</td>" for cell in cells) + "</tr>"
    head = "<th scope='col'><span class='fp-sr'>Place</span></th><th scope='col'>Name</th>"
    for key, (emoji, word) in _BOARD_TOTALS.items():
        # Achievements is the one long word: drawn as its emoji, and named by "Rank by" above.
        word_class = "fp-sr" if key == "achievements" else "fp-board-word"
        ranked = " aria-sort='descending'" if key == by else ""
        head += f"<th scope='col' title='{word}'{ranked}>{emoji}<span class='{word_class}'> {word}</span></th>"
    stands = (f"{len(rows):,} on the board" if me is None
              else f"Your place: <b>{me + 1:,}</b> of {len(rows):,}")
    quiet = "color-mix(in srgb,currentColor 70%,transparent)"     # still 4.5:1 on the page
    style = (
        f".fp-sr{{{_UNSEEN}}}"
        ".fp-board{width:100%;max-width:640px;border-collapse:collapse;font-variant-numeric:tabular-nums}"
        ".fp-board caption{text-align:left;padding:0 0 8px}"
        ".fp-board th,.fp-board td{padding:8px 10px;text-align:right;white-space:nowrap;"
        "border-bottom:1px solid color-mix(in srgb,currentColor 12%,transparent)}"
        f".fp-board th{{font-size:14px;font-weight:400;color:{quiet}}}"
        ".fp-board th[aria-sort]{color:inherit;font-weight:600}.fp-board th[aria-sort]::after{content:' ↓'}"
        ".fp-board :is(th,td):first-child{text-align:center}"
        # A long nickname wraps: it is never cut.
        ".fp-board :is(th,td):nth-child(2){text-align:left;white-space:normal;overflow-wrap:anywhere;width:100%}"
        f".fp-board-you td:nth-child(2){{color:{_OWN_NAME[dark]};font-weight:700}}"
        f".fp-board-gap td{{color:{quiet}}}"
        # A narrow window keeps every column in sight: the titles shrink to their emoji.
        f"@media (max-width:640px){{.fp-board-word{{{_UNSEEN}}}.fp-board th,.fp-board td{{padding:8px 6px}}}}")
    return (f"<style>{style}</style><table class='fp-board'><caption>{stands}</caption>"
            f"<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>")


def _board(rows):
    if rows is None:
        st.info("The leaderboard can't be reached right now. Reload this page to try again.")
        return
    if not rows:
        st.caption("Nobody is on the board yet.")
        return
    # Ranking is a control of its own, reachable by keyboard, and the one place that says the order.
    by = st.segmented_control(
        "Rank by", list(_BOARD_TOTALS), default="achievements", required=True, key=_RANK,
        format_func=lambda key: " ".join(_BOARD_TOTALS[key])) or "achievements"
    dark = get_context_theme_color() != "black"
    # Streamlit writes the chosen option in its accent red, 2.9:1 on its own tint: the name's red reads.
    # The label shares the options' row; where both do not fit, the options wrap under it as before.
    st.html(f"<style>.st-key-{_RANK} [aria-checked='true'] p{{color:{_OWN_NAME[dark]}}}"
            f".st-key-{_RANK} [data-testid='stButtonGroup']{{display:flex;flex-wrap:wrap;align-items:center;"
            f"gap:.25rem .75rem}}.st-key-{_RANK} [data-testid='stButtonGroup']>*{{width:auto;margin-bottom:0}}</style>"
            + _board_table(_ranked(rows, by), by, dark))
