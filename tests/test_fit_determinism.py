"""Lifetime fits are reproducible across repeated calls, worker counts, and
batch sizes for identical curves.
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
def test_fit_is_batch_size_invariant(num_components):
    """A cell's fit is independent of batch size when its batch contains identical curves.
    The summed decay keeps its shape across these batches, so the start it gives
    every cell and the fitted lifetimes must also remain unchanged.
    """
    decays, irf, time_bins = _load_real()
    curve = decays[0]
    kwargs = dict(num_components=num_components, fitting_algo="WLS")

    reference = None
    for n in (4, 12, 40):
        batch = [curve.copy() for _ in range(n)]
        res = fit_curves(DURATION, time_bins, batch, irf, **kwargs)
        taus = {k: res[k][0] for k in ("t1", "t2", "t3") if k in res}
        if reference is None:
            reference = taus
            continue
        for k, val in taus.items():
            np.testing.assert_allclose(
                val, reference[k], rtol=0, atol=1e-6,
                err_msg=f"'{k}' for the same cell changed with batch size "
                        f"(n={n}, {num_components}-comp): the summed start is not "
                        f"batch-size invariant",
            )
