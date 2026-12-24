"""The hosted site's training ground: a spotlight on one control at a time and a card that explains it.

``?training=analyze`` turns it on, on the hosted site only. The card is a Streamlit
container, so its buttons are ordinary widgets; ``training_overlay.html`` dims the page
around the step's controls and moves the card beside them. The dim never takes a click.

The guides are in ``training_steps.py``: the shared interface first, then the selected
module's own controls.
"""
import html
from functools import cache
from pathlib import Path

import streamlit as st

from src.navigation import data_extraction_available
from src.training_steps import GUIDES, SHARED, TAGS

LEVELS = ("analyze",)
_PROGRESS = "_training"         # {"index": {guide: step}, "furthest": {guide: step}, "finished": [guide]}
_DRAWN = "_training_drawn"      # the (guide, step) the card drew at the top of this run
_METHOD = "_analysis_method"    # the selected module, stored by pages/data_analysis.py
_ROOT = Path(__file__).resolve().parents[1]


def active():
    """The training level in the URL, or None: off the hosted site the parameter means nothing."""
    if data_extraction_available():
        return None
    level = st.query_params.get("training")
    return level if level in LEVELS else None


def advance(steps, index, furthest, state):
    """The step to show: past every finished task, but only from the furthest step reached,
    so that Back shows a finished task instead of skipping it again. The last step stays
    for its Finish button."""
    while (index >= furthest and index < len(steps) - 1
           and steps[index].done and steps[index].done(state)):
        index += 1
    return index


def current_guide(progress, method):
    """The shared interface until it is finished, then the selected module's own controls."""
    return SHARED if SHARED not in progress["finished"] else method


def _position(state):
    """``(guide, step)`` for the card: step is None for a module without a guide or a finished one."""
    progress = state.setdefault(_PROGRESS, {"index": {}, "furthest": {}, "finished": []})
    guide = current_guide(progress, state.get(_METHOD, "Feature Comparison"))
    if guide not in GUIDES or guide in progress["finished"]:
        return guide, None
    index = progress["index"].get(guide, 0)
    return guide, advance(GUIDES[guide], index, progress["furthest"].get(guide, 0), state)


def _move(guide, index):
    """Next, Back and Finish. Past the last step the guide is finished; before the first
    step of a module's guide is the shared one."""
    progress = st.session_state[_PROGRESS]
    if index < 0:
        if guide != SHARED:
            progress["finished"].remove(SHARED)
        return
    if index >= len(GUIDES[guide]):
        progress["finished"].append(guide)
        st.session_state["_training_celebrate"] = True
        return
    progress["index"][guide] = index
    progress["furthest"][guide] = max(progress["furthest"].get(guide, 0), index)


def _leave():
    del st.query_params["training"]


@cache
def _sample():
    return (_ROOT / "example_data" / "Data_Analysis" / "inhibitors.csv").read_bytes()


def _overlay():
    # Read on every run: it is small, and an edit shows without restarting the server.
    return Path(__file__).with_name("training_overlay.html").read_text(encoding="utf-8")


def _load_sample():
    """Hand Data Analysis the sample table while it has none, so every control exists."""
    from src.widgets.review_table_widget import HANDOFF_KEY, hand_over_table

    if HANDOFF_KEY not in st.session_state and not st.session_state.get("analysis_file_upload"):
        hand_over_table("inhibitors.csv", _sample())


def render_card():
    """Draw the card for the current step, and the overlay that spotlights its control."""
    if not active():
        return
    _load_sample()
    guide, index = _position(st.session_state)
    st.session_state[_DRAWN] = (guide, index)
    if st.session_state.pop("_training_celebrate", False):
        from src.celebrate import celebrate

        celebrate()
    target = kind = ""
    with st.container(key="training_card"):
        if index is None:
            st.markdown(
                f"**You finished the {guide} guide.** Try the controls on your own, or "
                "upload a table of yours. Reload the page to start again."
                if guide in GUIDES else
                "**This trial covers Feature Comparison.** Switch back to it to continue.")
            st.button("Exit training", on_click=_leave, key="training_exit")
        else:
            steps = GUIDES[guide]
            step = steps[index]
            target, kind = step.target, step.kind
            progress = st.session_state[_PROGRESS]
            # Keep the stored step level with what is drawn, so Next and Back count from it.
            progress["index"][guide] = index
            progress["furthest"][guide] = max(progress["furthest"].get(guide, 0), index)
            st.progress((index + 1) / len(steps), text=f"{guide} · {index + 1} of {len(steps)}")
            st.markdown(step.text)
            waiting = bool(step.done) and not step.done(st.session_state)
            with st.container(horizontal=True):
                st.button("Back", on_click=_move, args=(guide, index - 1), key="training_back",
                          disabled=index == 0 and guide == SHARED)
                st.button("Finish" if index == len(steps) - 1 else "Skip" if waiting else "Next",
                          on_click=_move, args=(guide, index + 1), key="training_next",
                          type="secondary" if waiting else "primary")
                st.button("Exit", on_click=_leave, key="training_exit", type="tertiary")
        # Inside the card, which is out of the page flow, so the element adds no gap.
        st.html(_overlay().replace("__TARGET__", html.escape(target)).replace("__KIND__", kind)
                .replace("__TAG__", TAGS.get(kind, "")), unsafe_allow_javascript=True)


def settle():
    """Last line of a page: rerun once if the card drawn at the top of this run is out of date.

    A run can finish a task or switch module after the card was drawn (the module is a
    local of the page, set below it). Must stay last: a rerun drops widgets not yet drawn.
    """
    again = st.session_state.pop("_training_settled", False)
    if active() and not again and _position(st.session_state) != st.session_state.get(_DRAWN):
        st.session_state["_training_settled"] = True
        st.rerun()
