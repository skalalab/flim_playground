"""Categorical columns created in Data Analysis from columns of the uploaded table.

Keep add_custom_categories self-contained apart from numpy and pandas: the
src/export_script package pastes it with inspect.getsource(), without module state
or project helpers.
"""
import itertools
import math

import numpy as np
import pandas as pd


def add_custom_categories(df, definitions):
    """Return df with one text column per definition; df itself is never written to.

    A definition with "cuts" bands its numerical "source": a value equal to a cut
    point falls in the lower band and a missing value is "N/A". Any other definition
    joins its "sources" (text columns) with "::" and renames the values listed under
    "groups"; a value in no group keeps its own.
    """
    if not definitions:
        return df
    # A shallow copy shares the data, so the stored table is neither copied nor changed.
    out = df.copy(deep=False)
    for definition in definitions:
        if "cuts" in definition:
            values = pd.to_numeric(df[definition["source"]], errors="coerce").to_numpy(dtype=float)
            band = np.searchsorted(np.asarray(definition["cuts"], dtype=float), values, side="left")
            band[np.isnan(values)] = len(definition["cuts"]) + 1
            created = np.asarray([*definition["labels"], "N/A"], dtype=object)[band]
        else:
            sources = definition["sources"]
            values = df[sources[0]]
            # Whole-column joins: a row-wise "::".join took 0.9 s at 1M rows, this 30 ms.
            for column in sources[1:]:
                values = values + "::" + df[column]
            lookup = {value: group for group, members in definition["groups"].items()
                      for value in members}
            created = (values.map(lookup).fillna(values) if lookup else values).to_numpy()
        out[definition["name"]] = created
    return out


def band_labels(cuts):
    """Names for the bands cut at `cuts`, which sort from low to high like any category.

    natural_key orders names by their first number and reads a sign only in front of
    a decimal, so numbers are written without an exponent and a negative whole number
    keeps its ".0".
    """
    def written(value):
        text = np.format_float_positional(value, trim="-")
        return text + ".0" if value < 0 and "." not in text else text

    names = [written(cut) for cut in cuts]
    return [f"<= {names[0]}",
            *(f"> {low}, <= {high}" for low, high in itertools.pairwise(names)),
            f"> {names[-1]}"]


def parse_cuts(text):
    """Read typed cut points: (sorted built-in floats without repeats, error message)."""
    cuts = set()
    for part in text.replace(",", " ").replace(";", " ").split():
        try:
            cut = float(part)
        except ValueError:
            cut = math.nan
        if not math.isfinite(cut):
            return [], "Type numbers separated by commas, e.g. 2.5, 3."
        # Adding 0.0 turns -0.0 into 0.0, which would otherwise be named "-0".
        cuts.add(cut + 0.0)
    if not cuts:
        return [], "Type at least one number to split at, e.g. 2.5, 3."
    return sorted(cuts), ""
