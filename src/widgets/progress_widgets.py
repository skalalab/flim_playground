"""The hidden progress view: totals, a year of activity with a snake in it, module counts
and achievements.

Opened from the trophy beside the version number (``navigation.render_top_menu``). It only
reads ``stats.toml``. The pages count through ``count`` below, which also announces what a
count earned.

The pictures are plain HTML and CSS: ``st.html`` removes inline SVG, and nothing here needs
a script.
"""
import html
from datetime import date, timedelta

import streamlit as st

from src import stats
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
