"""A numpy float32 duration fits like the same value as a float.
SDT repetition times can arrive as float32; the solver compiles once per input type and
its starts are computed from the duration, so fit_curves hands it a float.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.fit import fit_curves


def _synth_decays(n_curves, time_bins=256, duration=12.5, seed=0):
    period = duration / time_bins
    time_axis = np.linspace(0, (time_bins - 1) * period, time_bins)
    rng = np.random.default_rng(seed)
    base = 8000 * np.exp(-time_axis / 0.5) + 2000 * np.exp(-time_axis / 2.5) + 5
    return [rng.poisson(np.maximum(base, 1e-6)).astype(float) for _ in range(n_curves)]


def _delta_irf(n_bins):
    irf = np.zeros(n_bins)
    irf[0] = 1.0
    return irf


def test_float32_duration_gives_the_fits_of_the_same_float():
    dur32 = np.float32(0.05) / np.float32(4.0955) * np.float32(1e9)  # float32, as from an SDT header
    assert isinstance(dur32, np.float32)
    time_bins = 256
    decays = _synth_decays(12, time_bins, float(dur32))
    irf = _delta_irf(time_bins)
    for num_components in (2, 3):
        from_float32 = fit_curves(dur32, time_bins, decays, irf, num_components=num_components, fitting_algo="WLS")
        from_float = fit_curves(float(dur32), time_bins, decays, irf, num_components=num_components, fitting_algo="WLS")
        assert np.isfinite(from_float32["t1"]).all()
        for name in from_float:
            np.testing.assert_array_equal(from_float32[name], from_float[name])
