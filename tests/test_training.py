"""The training ground's step engine and its step lists.

The spotlight itself runs in the browser and is judged there. These tests cover what
decides which step the card is on, and keep the step lists well-formed and short.
"""
from src.training import advance, current_guide
from src.training_steps import GUIDES, SHARED, TAGS, Step

TASK = Step("x", "do it", done=lambda state: state.get("did"))
STEPS = (Step("a", "read"), TASK, TASK, Step("b", "read"))


def test_an_explained_step_waits_for_next():
    assert advance(STEPS, 0, 0, {"did": True}) == 0


def test_an_unfinished_task_waits():
    assert advance(STEPS, 1, 1, {}) == 1


def test_finished_tasks_are_passed_at_the_furthest_step():
    # Both tasks are done, so the card lands on the step after them.
    assert advance(STEPS, 1, 1, {"did": True}) == 3


def test_going_back_to_a_finished_task_shows_it():
    assert advance(STEPS, 1, 3, {"did": True}) == 1


def test_a_finished_last_task_stays_for_its_finish_button():
    assert advance((TASK,), 0, 0, {"did": True}) == 0


def test_the_shared_guide_comes_before_the_module_guide():
    progress = {"finished": []}
    assert current_guide(progress, "Feature Comparison") == SHARED
    progress["finished"].append(SHARED)
    assert current_guide(progress, "Feature Comparison") == "Feature Comparison"
    assert current_guide(progress, "Feature Histogram") == "Feature Histogram"


def test_every_step_has_a_selector_and_text_and_a_task_that_runs_on_an_empty_session():
    assert SHARED in GUIDES and "Feature Comparison" in GUIDES
    for steps in GUIDES.values():
        assert steps
        for step in steps:
            # The overlay takes CSS selectors only.
            assert step.target[0] in ".#[" and step.text.strip()
            assert not step.kind or step.kind in TAGS
            if step.done:
                assert not step.done({})


def test_the_cards_stay_short():
    # The spotlight shows the detail; the card only names the idea.
    for steps in GUIDES.values():
        for step in steps:
            assert len(step.text.split()) <= 25, step.text
