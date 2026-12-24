"""The training ground's guides: which controls each step spotlights and what the card says.

The card carries the idea in a few words and the spotlight carries the detail. Three
ideas must get through: a table's columns are numerical or categorical, numerical ones
are plotted and categorical ones group the rows, and every module shares one interface.

A step's ``target`` is a CSS selector; every match is spotlit, and matches close together
share one box. ``kind`` colours the boxes and tags them with its ``TAGS`` text, so the
same four colours mean the same four things in every step. ``done`` makes a step a task:
given the session state, it says whether the visitor has done it.

Tasks sit only on controls that rerun the whole page. The plot and the controls under it
are a fragment, so the card would not see them change.

Streamlit-free.
"""
from dataclasses import dataclass
from typing import Callable, Mapping

NUMERICAL, CATEGORICAL, COMMON, MODULE = "numerical", "categorical", "shared", "module"
TAGS = {NUMERICAL: "Numerical", CATEGORICAL: "Categorical", COMMON: "Shared", MODULE: "This module only"}


@dataclass(frozen=True)
class Step:
    target: str
    text: str
    done: Callable[[Mapping], bool] | None = None
    kind: str = ""


def _picked_feature(state):
    """Whether one of the feature pickers left "Select"."""
    return any(str(key).startswith("_menu_") and value != "Select" for key, value in state.items())


SHARED = "Shared interface"

GUIDES = {
    SHARED: (
        Step(".st-key-analysis_file_upload",
             "**One table in.** One row per cell. The sample `inhibitors.csv` is loaded."),
        # Only while the review is open; a table read without doubt skips it.
        Step(".st-key-review_use",
             "**Check how each column was read.**\n\n**Task:** click **Use for this upload**.",
             done=lambda state: bool(state.get("_review_confirmed"))),
        Step(".st-key-review_summary",
             "**Columns come in two kinds.** *Numerical*: what was measured. "
             "*Categorical*: which group a cell belongs to."),
        Step('[class*="st-key-_menu_"], [class*="st-key-num_filter_feature_"]',
             "**Numerical features are what you plot.**\n\n**Task:** pick one.",
             done=_picked_feature, kind=NUMERICAL),
        Step('[class*="_multiselect"], .st-key-vis_encoding_fc_row',
             "**Categorical features filter and group the cells.**\n\n"
             "**Task:** add `treatment` to **Color by**.",
             done=lambda state: "treatment" in (state.get("vis_encoding_color_by") or ()),
             kind=CATEGORICAL),
        Step('[class*="st-key-plot_chart_"]',
             "**The plot follows every choice.** Hover, zoom, click the legend."),
        Step(".st-key-modules_row",
             "**Seven modules** draw the same table in different ways."),
        Step('[class*="_multiselect"], [class*="st-key-num_filter_feature_"], .st-key-vis_encoding_fc_row',
             "**One interface for all seven.** Filters and grouping work the same in "
             "every module.", kind=COMMON),
        Step(".st-key-plot_point_size, .st-key-plot_axis_label_size, .st-key-plot_legend_size, "
             '.st-key-plot_colormap, .st-key-plot_show_group_counts, [class*="st-key-export_script_"]',
             "**Style and export** are shared too.", kind=COMMON),
    ),
    "Feature Comparison": (
        Step(".st-key-analysis_control_effect_size, .st-key-analysis_control_mean_or_median, "
             ".st-key-analysis_control_statistical_test",
             "**Each module adds a few controls of its own.** These compare the groups.\n\n"
             "**Task:** choose a test.",
             done=lambda state: state.get("analysis_control_statistical_test", "None") != "None",
             kind=MODULE),
        Step(".st-key-compare_pairs", "**Pick the pairs** the test compares.", kind=MODULE),
        Step(".st-key-feature_comparison_controls",
             "**Fine-tune the drawing:** log scale, a line through the means, a boxplot.",
             kind=MODULE),
    ),
}
