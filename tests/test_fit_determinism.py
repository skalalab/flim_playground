"""Lifetime fits are reproducible across repeated calls and worker counts, and a cell's fit
does not depend on the cells fitted with it.
"""
import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import fit_numba
from src.fit import fit_curves

DATA_DIR = os.path.join(os.path.dirname(__file__), "..",
                        "example_data", "Data_Extraction", "2d_decay")
DURATION = 20.0
N_CURVES = 12


def _load_real(n=N_CURVES):
    """Real TCSPC decays — ill-conditioned enough to expose nondeterminism."""
    curves = np.loadtxt(os.path.join(DATA_DIR, "Tcell_Act_filtered.csv"), delimiter=",")
    irf = np.loadtxt(os.path.join(DATA_DIR, "IRF.txt"))
    decays = [curves[i] for i in range(n)]
    return decays, irf, curves.shape[1]


def _common_kwargs():
    return dict(num_components=2, fitting_algo="WLS")


def test_fit_reproducible_across_calls():
    """Repeated calls are identical: the random starts are the same on every call."""
    decays, irf, time_bins = _load_real()
    r1 = fit_curves(DURATION, time_bins, decays, irf, **_common_kwargs())
    r2 = fit_curves(DURATION, time_bins, decays, irf, **_common_kwargs())
    for k in r1:
        np.testing.assert_array_equal(r1[k], r2[k], err_msg=f"'{k}' is not reproducible across calls")


def test_one_worker_matches_several(monkeypatch):
    """A cell's fit does not depend on how many threads share the batch."""
    decays, irf, time_bins = _load_real()
    monkeypatch.setattr(fit_numba, "psutil", types.SimpleNamespace(cpu_count=lambda logical=False: 1))
    one = fit_curves(DURATION, time_bins, decays, irf, **_common_kwargs())
    monkeypatch.setattr(fit_numba, "psutil", types.SimpleNamespace(cpu_count=lambda logical=False: 4))
    several = fit_curves(DURATION, time_bins, decays, irf, **_common_kwargs())
    for k in one:
        np.testing.assert_array_equal(one[k], several[k], err_msg=f"'{k}' differs between one worker and several")


@pytest.mark.parametrize("num_components", [2, 3])
def test_a_cells_fit_does_not_depend_on_the_cells_fitted_with_it(num_components):
    """Every curve gets the same starts, so a cell fitted alone and inside its FOV gives the same numbers."""
    decays, irf, time_bins = _load_real()
    kwargs = {"num_components": num_components, "fitting_algo": "WLS"}
    together = fit_curves(DURATION, time_bins, decays, irf, **kwargs)
    for i, curve in enumerate(decays):
        alone = fit_curves(DURATION, time_bins, [curve], irf, **kwargs)
        for k in together:
            assert alone[k][0] == together[k][i], f"'{k}' of cell {i} changed with the cells fitted beside it"
