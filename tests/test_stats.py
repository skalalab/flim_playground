"""Counts and achievements for the hidden progress view (src/stats.py)."""
from datetime import date, datetime

import pytest
import toml

from src import stats

TODAY = date.today().isoformat()


def _today():
    """Today's counts without the time-of-day flag, which depends on when the suite runs."""
    return {name: value for name, value in stats.load()[TODAY].items() if name != "late"}


def _days(**by_day):
    """Counted days from ``d2026_01_05={"extractions": 1, "modules": {...}}``-style keywords."""
    return {iso[1:].replace("_", "-"): {"modules": {}, **counts} for iso, counts in by_day.items()}


def _names(days):
    return {name for _, name, *_ in stats.earned(days)}


def test_counts_add_up_within_a_day_and_across_days():
    stats._STATS_PATH.write_text(toml.dumps({"days": {"2026-01-02": {
        "extractions": 2, "fovs": 10, "cells": 500, "modules": {"Phasor Plot": 3}}}}))
    stats.bump({"extractions": 1, "fovs": 4, "cells": 90})
    stats.bump({"extractions": 1, "fovs": 1, "cells": 10})
    assert _today() == {"extractions": 2, "fovs": 5, "cells": 100, "modules": {}}
    totals = stats.summary(stats.load())
    assert (totals["extractions"], totals["fovs"], totals["cells"]) == (4, 15, 600)
    assert (totals["modules_used"], totals["active_days"]) == (1, 2)


def test_a_table_and_each_of_its_modules_count_once():
    """experiment1: Feature Comparison redrawn many times, then Phasor. experiment2: Feature Comparison."""
    def drew(upload, method):
        return stats.count_once(upload, {"analyses": 1}) + stats.count_once((upload, method), {}, module=method)

    announced = [drew("experiment1", method)
                 for method in ["Feature Comparison"] * 6 + ["Phasor Plot", "Feature Comparison"]]
    announced.append(drew("experiment2", "Feature Comparison"))
    assert _today() == {"analyses": 2, "modules": {"Feature Comparison": 2, "Phasor Plot": 1}}
    # Earned by the first count, announced then and never again. (On a weekend or at
    # night that same count earns more, so this asks only for its being there.)
    assert ("👀", "First look") in announced[0] and not any(announced[1:])


def test_a_file_that_fails_to_parse_is_left_alone():
    broken = b'[days."2026-01-02"]\nextractions = \n'
    stats._STATS_PATH.write_bytes(broken)
    assert stats.count_once("folder", {"extractions": 1}) == []
    assert stats._STATS_PATH.read_bytes() == broken, "one typo must not cost the whole history"
    assert stats.load() is None and stats.earned(None) == []


def test_an_unusable_file_never_raises(monkeypatch):
    for text in ["days = 3\n", f'[days."{TODAY}"]\nextractions = "many"\n']:
        stats._STATS_PATH.write_text(text)
        stats.bump({"extractions": 1}, module="Phasor Plot")
        assert stats._STATS_PATH.read_text() == text
    stats._STATS_PATH.write_bytes(b"\xff\xfe not utf-8")
    stats.bump({"extractions": 1})
    assert stats.load() is None
    monkeypatch.setattr(stats, "_STATS_PATH", stats._STATS_PATH.parent / "a file" / "stats.toml")
    (stats._STATS_PATH.parent).write_text("in the folder's place")
    stats.bump({"extractions": 1})                       # cannot be written
    assert stats.load() is None


def test_load_keeps_only_dates_and_whole_numbers():
    stats._STATS_PATH.write_text(toml.dumps({"days": {
        "someday": {"extractions": 1},
        "2026-01-02": {"extractions": True, "fovs": -1, "cells": 2.5, "analyses": 3, "late": 1,
                       "modules": {"Phasor Plot": 2, "Classification": "x"}},
        "2026-01-03": 7}}))
    assert stats.load() == {"2026-01-02": {"analyses": 3, "late": 1, "modules": {"Phasor Plot": 2}}}
    stats._STATS_PATH.unlink()
    assert stats.load() == {} and stats.earned({}) == []


@pytest.mark.parametrize(("hour", "late"), [(4, True), (5, False), (21, False), (22, True)])
def test_a_count_at_night_is_flagged(monkeypatch, hour, late):
    class Clock(datetime):
        @classmethod
        def now(cls):
            return cls(2026, 1, 5, hour, 30)

    monkeypatch.setattr(stats, "datetime", Clock)
    stats.bump({"extractions": 1})
    assert ("Night owl" in _names(stats.load())) is late


def test_achievements_are_earned_by_how_the_work_was_done():
    one = {"extractions": 1}
    assert _names(_days(d2026_01_05=one)) == {"First light"}                      # a Monday
    assert "Weekend warrior" in _names(_days(d2026_01_10=one))                     # a Saturday
    assert "Friday the 13th" in _names(_days(d2026_02_13=one))
    assert "Friday the 13th" not in _names(_days(d2026_01_13=one))                 # a Tuesday
    same_day = _days(d2026_01_05={"extractions": 1, "analyses": 1, "modules": {"Phasor Plot": 1}})
    assert {"First light", "First look", "Bench to plot"} <= _names(same_day)
    apart = _days(d2026_01_05=one, d2026_01_06={"analyses": 1, "modules": {"Phasor Plot": 1}})
    assert "Bench to plot" not in _names(apart)
    assert "Busy day" in _names(_days(d2026_01_05={"analyses": 5, "modules": {"Phasor Plot": 5}}))


def test_streaks_breaks_and_anniversaries_come_from_the_dates():
    one = {"extractions": 1}
    week = {f"d2026_01_{day:02d}": one for day in (5, 6, 7, 8)}
    assert "On a roll" not in _names(_days(**week))                               # four days
    assert "On a roll" in _names(_days(**week, d2026_01_09=one))
    assert "On a roll" not in _names(_days(**week, d2026_01_10=one))               # a day missed
    assert "Welcome back" in _names(_days(d2026_01_05=one, d2026_02_04=one))       # 30 days on
    assert "Welcome back" not in _names(_days(d2026_01_05=one, d2026_02_03=one))
    assert "One year on" in _names(_days(d2025_01_05=one, d2026_01_05=one))
    # A day with nothing counted on it is not a day worked.
    assert "On a roll" not in _names(_days(**week, d2026_01_09={"fovs": 3}))


def test_full_spectrum_means_every_module_the_app_has():
    from src.export_script import METHODS

    target = next(target for _, name, _, _, target in stats.ACHIEVEMENTS if name == "Full spectrum")
    assert target == len(METHODS), "a module was added or removed: Full spectrum says how many there are"
    used = {"analyses": 1, "modules": dict.fromkeys(METHODS, 1)}
    assert "Full spectrum" in _names(_days(d2026_01_05=used))
    used["modules"].pop("Classification")
    assert "Full spectrum" not in _names(_days(d2026_01_05=used))


def test_every_achievement_can_be_earned_and_names_are_unique():
    names = [name for _, name, *_ in stats.ACHIEVEMENTS]
    assert len(set(names)) == len(names)
    measured = stats.summary({})
    assert all(key in measured for *_, key, _ in stats.ACHIEVEMENTS), "an achievement measures nothing"
    assert stats.earned({"2026-01-05": {"modules": {}}}) == []
