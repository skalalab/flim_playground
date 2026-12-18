"""Laser-rate inputs, displayed in MHz and stored in GHz, and the 2D decay bin width."""

import streamlit as st

from src.widgets.analysis_widget_state import number_input_default


def laser_rate_input(label, value_ghz, *, key, max_value_mhz=1000.0):
    """Display MHz with two decimals and return GHz for existing calculations."""
    mhz_key = f"{key}_mhz"
    # A separate key prevents an open session's GHz value being read as MHz.
    # Carry its pending value forward only while initializing the new control.
    if mhz_key not in st.session_state:
        value_ghz = st.session_state.pop(key, value_ghz)
    rate_mhz = st.number_input(
        label,
        value=number_input_default(st.session_state, mhz_key, value_ghz * 1000),
        min_value=0.0, max_value=max_value_mhz,
        step=0.01, format="%.2f", key=mhz_key,
    )
    return rate_mhz / 1000


def bin_width_input(label, value_ps, *, key):
    """Return a 2D decay table's bin width in ps, shown with every digit it holds."""
    return st.number_input(
        label,
        value=number_input_default(st.session_state, key, float(value_ps)),
        # %g displays the stored value in full: a rounded display would hide a rounded width.
        min_value=0.001, step=1.0, format="%g", key=key,
        help=(
            "The time one column of the decay table spans. The columns that fit in one laser "
            "period (period ÷ bin width, rounded down) are used, and the rest, such as zero "
            "padding to 1024 columns, are ignored. Type the width in full, such as 48.828125 ps "
            "for 12.5 ns ÷ 256: a width rounded up, such as 48.83, loses the last bin."
        ),
    )
