"""Counts of finished work for the hidden progress view, kept per day in ``stats.toml``.

The file sits beside the two config files but is never one of them: the extraction page
watches config.toml's modified time, and a count must not rewrite the saved profiles.
Streamlit-free.
"""
import re
import threading
from datetime import date, datetime

import toml

from src import config

_STATS_PATH = config._CONFIG_PATH.with_name("stats.toml")
# Every session is a thread of the one server, so one lock covers every tab.
_LOCK = threading.Lock()
# What this launch has already counted. Not Session State: a reloaded page is a new
# session, and the same folder extracted again after a reload is still one dataset.
_counted = set()

COUNTERS = ("extractions", "fovs", "cells", "analyses")

# (emoji, name, how it is earned, summary key, target). The view shows a name only once it
# is earned, so the list is a surprise. First come the ones about how someone works, then
# the plain counts.
ACHIEVEMENTS = (
    ("🌅", "First light", "First extraction", "extractions", 1),
    ("👀", "First look", "First analysis", "analyses", 1),
    ("🌈", "Full spectrum", "Used all seven analysis modules", "modules_used", 7),
    ("🔁", "Bench to plot", "An extraction and an analysis on the same day", "same_day", 1),
    ("🔥", "On a roll", "Five days in a row", "streak", 5),
    ("🏖️", "Weekend warrior", "Worked on a weekend", "weekend", 1),
    ("🦉", "Night owl", "Worked between 10 pm and 5 am", "late", 1),
    ("👋", "Welcome back", "Returned after 30 days away", "away", 30),
    ("⚡", "Busy day", "Five analyses in one day", "busiest", 5),
    ("👻", "Friday the 13th", "Worked on a Friday the 13th", "friday_13", 1),
    ("🎂", "One year on", "A year after the first count", "span", 365),
    ("💎", "Million-cell club", "A million cells extracted", "cells", 1_000_000),
    ("🔟", "Ten down", "Ten extractions", "extractions", 10),
    ("🏭", "Production line", "Fifty extractions", "extractions", 50),
    ("📊", "Chart habit", "Ten analyses", "analyses", 10),
    ("📚", "Well read", "Fifty analyses", "analyses", 50),
    ("🖼️", "Gallery", "A hundred fields of view", "fovs", 100),
    ("🧫", "Full dish", "Ten thousand cells", "cells", 10_000),
    ("📅", "Regular", "Active on ten days", "active_days", 10),
    ("💯", "Century", "Active on a hundred days", "active_days", 100),
)


def bump(counts, module=None):
    """Add ``counts``, and one use of ``module``, to today's table.

    A count is never worth an error where a plot or a success line should be: a file
    that cannot be read, parsed or written is left exactly as it is.
    """
    try:
        with _LOCK:
            try:
                # Not load_config: it reads a file that fails to parse as {}, and the
                # save below would then replace the whole history with today.
                cfg = toml.load(_STATS_PATH)
            except FileNotFoundError:
                cfg = {}
            day = cfg.setdefault("days", {}).setdefault(date.today().isoformat(), {})
            for name, n in counts.items():
                day[name] = day.get(name, 0) + n
            if module:
                modules = day.setdefault("modules", {})
                modules[module] = modules.get(module, 0) + 1
            if not 5 <= datetime.now().hour < 22:
                day["late"] = 1    # a flag for one achievement, not a count
            config.save_config(cfg, _STATS_PATH)
    except Exception:
        pass


def count_once(key, counts, module=None):
    """``bump`` the first time this launch sees ``key``: a rerun or a reload is not more work.

    Returns the achievements that count earned, as ``(emoji, name)``, for the page to announce.
    """
    with _LOCK:
        new = key not in _counted
        _counted.add(key)
    if not new:
        return []
    before = earned(load())
    bump(counts, module)
    return [achievement[:2] for achievement in earned(load()) if achievement not in before]


def member():
    """The opt-in leaderboard membership: ``{"id", "name"}``, with ``leaving`` while a removal
    is pending. ``None`` for everyone who has not joined.

    It lives in this file's ``[leaderboard]`` table, beside the counts, so there is one file
    to keep, move or back up. ``bump`` rewrites the whole file and so keeps the table;
    ``load`` reads only the days.
    """
    try:
        table = toml.load(_STATS_PATH).get("leaderboard")
    except Exception:
        return None
    if isinstance(table, dict) and isinstance(table.get("name"), str) \
            and re.fullmatch("[0-9a-f]{32}", str(table.get("id"))):
        return table
    return None


def set_member(table):
    """Save the membership, or remove it with ``None``. Raises when it cannot be saved.

    Nothing is written unless the file would read back the same: the nickname ``C:\\x``
    makes the toml library write a file it cannot parse, and counting would stop for good.
    """
    with _LOCK:
        try:
            cfg = toml.load(_STATS_PATH)
        except FileNotFoundError:
            cfg = {}
        cfg.pop("leaderboard", None)
        if table is not None:
            cfg["leaderboard"] = table
        if toml.loads(toml.dumps(cfg)) != cfg:
            raise ValueError("stats.toml would not read back the same")
        config.save_config(cfg, _STATS_PATH)


def _whole(value):
    return type(value) is int and value >= 0   # bool is an int, so no isinstance


def load():
    """The counted days: ``{iso date: {counter: n, ..., "modules": {name: n}}}``.

    ``{}`` without a file. ``None`` when the file is there but unusable, which is also
    when ``bump`` has stopped writing, so the view can say why. Entries that are not a
    date or a whole number are left out.
    """
    try:
        days = toml.load(_STATS_PATH).get("days", {})
    except FileNotFoundError:
        return {}
    except Exception:
        return None
    if not isinstance(days, dict):
        return None
    kept = {}
    for day, counts in days.items():
        try:
            date.fromisoformat(day)
        except ValueError:
            continue
        if isinstance(counts, dict):
            modules = counts.get("modules")
            kept[day] = {name: counts[name] for name in (*COUNTERS, "late") if _whole(counts.get(name))}
            kept[day]["modules"] = {name: n for name, n in modules.items() if _whole(n)} \
                if isinstance(modules, dict) else {}
    return kept


def activity(day):
    """How much one day holds: its extractions plus its module uses."""
    return day.get("extractions", 0) + sum(day["modules"].values())


def summary(days):
    """Totals over ``days`` and every measure an achievement is earned by."""
    per_module = {}
    for day in days.values():
        for name, n in day["modules"].items():
            per_module[name] = per_module.get(name, 0) + n
    active = sorted(date.fromisoformat(iso) for iso, day in days.items() if activity(day))
    gaps = [(later - earlier).days for earlier, later in zip(active, active[1:])]
    streak = longest = min(1, len(active))
    for gap in gaps:
        streak = streak + 1 if gap == 1 else 1
        longest = max(longest, streak)
    return {
        **{name: sum(day.get(name, 0) for day in days.values()) for name in COUNTERS},
        "modules": per_module,
        "modules_used": sum(1 for n in per_module.values() if n),
        "active_days": len(active),
        "streak": longest,
        "away": max(gaps, default=0),
        "span": (active[-1] - active[0]).days if active else 0,
        "busiest": max((day.get("analyses", 0) for day in days.values()), default=0),
        "same_day": int(any(day.get("extractions") and day.get("analyses") for day in days.values())),
        "late": int(any(day.get("late") for day in days.values())),
        "weekend": int(any(day.weekday() >= 5 for day in active)),
        "friday_13": int(any(day.day == 13 and day.weekday() == 4 for day in active)),
    }


def earned(days):
    """The ``ACHIEVEMENTS`` these days have earned, in list order; none for an unusable file."""
    if not days:
        return []
    measured = summary(days)
    return [achievement for achievement in ACHIEVEMENTS if measured[achievement[3]] >= achievement[4]]
