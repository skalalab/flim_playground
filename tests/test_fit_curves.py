"""fit_curves(): the app's one door to lifetime fitting, and the rules it keeps around the solver.

Simulated curves only, built with the app's own forward_pass.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.fit import fit_curves
from src.fit_helper import (
    create_progress_callback,
    forward_pass,
    irf_fwhm_bins,
    irf_shift,
    objective,
)

T, DURATION = 256, 12.5
TIME = np.linspace(0, (T - 1) * DURATION / T, T)
TRUTH = {1: ([2.0], [6000.0]), 2: ([0.6, 3.5], [5000.0, 2000.0]), 3: ([0.3, 1.5, 4.0], [6000.0, 3000.0, 1500.0])}


def _irf():
    h = np.exp(-0.5 * ((np.arange(T) - 40.0) / (4.0 / 2.355)) ** 2)
    return h / h.sum()


def _curves(n, nc=2, irf=None):
    """n noisy curves of one known decay, as the list of arrays extraction passes."""
    taus, amps = TRUTH[nc]
    pairs = [x for a, t in zip(amps[1:], taus[1:]) for x in (a, t)]
    mean = forward_pass(amps[0], taus[0], 2.0, _irf() if irf is None else irf, TIME, *pairs)
    return list(np.random.default_rng(0).poisson(mean, (n, T)).astype(float))


class _Bar:
    """A Streamlit progress bar: it raises above 1."""

    def __init__(self):
        self.seen = []

    def progress(self, value):
        assert 0.0 <= value <= 1.0, value
        self.seen.append(value)


def test_a_positional_argument_after_the_algorithm_is_refused():
    """The old call passed the mode there; read as fit_shift it would start a shift scan."""
    with pytest.raises(TypeError):
        fit_curves(DURATION, T, _curves(2), _irf(), 2, "MLE", "Local")


def test_an_unknown_algorithm_is_refused():
    with pytest.raises(ValueError, match="MLE"):
        fit_curves(DURATION, T, _curves(2), _irf(), 2, "LS")


@pytest.mark.parametrize("nc", [1, 2, 3])
def test_one_array_per_parameter_with_lifetimes_ascending(nc):
    results = fit_curves(DURATION, T, _curves(4, nc), _irf(), nc, "MLE")
    assert set(results) == {f"{name}{j}" for j in range(1, nc + 1) for name in ("amp", "t")} | {"offset"}
    assert all(values.shape == (4,) and np.all(np.isfinite(values)) for values in results.values())
    lifetimes = np.column_stack([results[f"t{j}"] for j in range(1, nc + 1)])
    assert np.all(np.diff(lifetimes, axis=1) > 0)
    np.testing.assert_allclose(np.median(lifetimes, axis=0), TRUTH[nc][0], rtol=0.25 if nc == 3 else 0.05)


@pytest.mark.parametrize("fit_shift", [False, True])
def test_the_fit_is_the_best_by_the_chosen_algorithm_inside_the_chosen_gate(fit_shift):
    """A result of the shift scan holds its shift, which objective applies to the IRF."""
    irf, curves, gate, whole = _irf(), _curves(3), (20, 230), (0, T)
    fits = {(algo, g): fit_curves(DURATION, T, curves, irf, 2, algo, fit_shift=fit_shift, start=g[0], end=g[1])
            for algo in ("MLE", "WLS") for g in (gate, whole)}

    def cost(fit, i, algo):
        value = objective({name: values[i] for name, values in fit.items()}, curves[i], irf, TIME, *gate, algo)
        return float(np.sum(value * value)) if algo == "WLS" else float(value)

    for i in range(len(curves)):
        for algo, other in (("MLE", "WLS"), ("WLS", "MLE")):
            best = cost(fits[algo, gate], i, algo)
            assert best < cost(fits[other, gate], i, algo)
            assert best < cost(fits[algo, whole], i, algo)


def test_a_fixed_lifetime_keeps_its_slot_and_the_free_ones_are_ascending():
    two = fit_curves(DURATION, T, _curves(4), _irf(), 2, "MLE", fixed_lifetimes={"t1": 3.5})
    assert np.all(two["t1"] == 3.5)  # the longer lifetime, held in the first slot
    np.testing.assert_allclose(two["t2"], 0.6, rtol=0.05)
    three = fit_curves(DURATION, T, _curves(4, 3), _irf(), 3, "MLE", fixed_lifetimes={"t2": 0.3})
    assert np.all(three["t2"] == 0.3) and np.all(three["t1"] < three["t3"])
    scanned = fit_curves(DURATION, T, _curves(4), _irf(), 2, "MLE", fit_shift=True, fixed_lifetimes={"t1": 3.5})
    assert np.all(scanned["t1"] == 3.5)  # the shift scan holds it too
    np.testing.assert_allclose(scanned["t2"], 0.6, rtol=0.05)


@pytest.mark.parametrize("fixed", [{"t1": None}, {"t1": 0}, {"t2": -1.0}, {"t2": np.nan}, {"t3": 9.0}, {}])
def test_only_a_lifetime_above_zero_of_a_fitted_component_is_fixed(fixed):
    """An empty metadata cell arrives as NaN; t3 is not fitted with two components."""
    curves = _curves(3)
    free = fit_curves(DURATION, T, curves, _irf(), 2, "WLS")
    held = fit_curves(DURATION, T, curves, _irf(), 2, "WLS", fixed_lifetimes=fixed)
    for name in free:
        np.testing.assert_array_equal(held[name], free[name])


def test_a_curve_without_photons_gets_nan_and_the_others_their_fit():
    curves = _curves(3)
    with_empty = [curves[0], np.zeros(T), curves[1], curves[2]]
    results = fit_curves(DURATION, T, with_empty, _irf(), 2, "MLE")
    alone = fit_curves(DURATION, T, curves, _irf(), 2, "MLE")
    for name in results:
        assert np.isnan(results[name][1])
        np.testing.assert_array_equal(results[name][[0, 2, 3]], alone[name])


@pytest.mark.parametrize("fit_shift", [False, True])
def test_an_all_zero_irf_gives_nan_for_everything(fit_shift):
    results = fit_curves(DURATION, T, _curves(2), np.zeros(T), 2, "MLE", fit_shift=fit_shift, shift_guess=0.0)
    assert ("shift" in results) == fit_shift
    assert all(values.shape == (2,) and np.all(np.isnan(values)) for values in results.values())


def test_no_curves_give_empty_arrays():
    assert all(len(values) == 0 for values in fit_curves(DURATION, T, [], _irf(), 2, "MLE").values())
    found = fit_curves(DURATION, T, [], _irf(), 2, "MLE", fit_shift=True, shift_guess=np.nan)  # guess_shift's answer for no curves
    assert len(found["shift"]) == 0 and len(found["t1"]) == 0


def test_the_shift_is_a_tenth_of_a_bin_step_that_irf_shift_reproduces():
    irf = _irf()
    shifted = irf_shift(irf, 0.75)  # step 7
    results = fit_curves(DURATION, T, _curves(6, irf=shifted), irf, 2, "MLE", fit_shift=True, shift_guess=0.3)
    shift = results["shift"]
    np.testing.assert_allclose(shift * 10, np.round(shift * 10), atol=1e-9)
    assert np.median(shift) == pytest.approx(0.7)
    np.testing.assert_array_equal(irf_shift(irf, float(np.median(shift))), shifted)
    np.testing.assert_allclose(np.median(results["t1"]), 0.6, rtol=0.05)
    np.testing.assert_allclose(np.median(results["t2"]), 3.5, rtol=0.05)


@pytest.mark.parametrize("truth, found", [(15.5, 15.5), (17.5, 16.0), (8.5, 8.5), (6.5, 6.5), (3.5, 4.0)])
def test_the_shift_range_is_the_guess_plus_and_minus_the_irf_width(truth, found):
    """A shift above the range, or more than one halfwidth below it, comes back as the bound nearest to it."""
    irf = _irf()
    assert irf_fwhm_bins(irf) == 4
    results = fit_curves(DURATION, T, _curves(4, irf=irf_shift(irf, truth)), irf, 2, "MLE", fit_shift=True, shift_guess=12.0)
    np.testing.assert_allclose(results["shift"], found, atol=1e-9)


def test_the_shift_bounds_follow_the_given_halfwidth():
    irf = _irf()
    results = fit_curves(DURATION, T, _curves(3, irf=irf_shift(irf, 0.75)), irf, 2, "MLE", fit_shift=True, shift_guess=None, shift_halfwidth=0.4)
    np.testing.assert_allclose(results["shift"], 0.4, atol=1e-9)


def test_every_shift_step_comes_back_as_the_value_irf_shift_turns_into_that_step(monkeypatch):
    """irf_shift applies int(shift * 10). The solver is replaced so that every step within 2,000 bins is checked."""
    steps = np.arange(-20000.0, 20001.0)
    monkeypatch.setattr("src.fit.fit_numba.scan_shift", lambda *args, **kwargs: (steps, np.zeros((len(steps), 8))))
    results = fit_curves(DURATION, 4, np.ones((len(steps), 4)), np.ones(4), 1, "MLE", fit_shift=True, shift_halfwidth=1)
    assert [int(shift * 10) for shift in results["shift"]] == list(steps)


def test_a_shift_guess_that_is_not_a_number_gives_no_shift_instead_of_raising():
    results = fit_curves(DURATION, T, _curves(2), _irf(), 2, "MLE", fit_shift=True, shift_guess=np.nan)
    assert np.all(np.isnan(results["shift"])) and np.all(np.isnan(results["t1"]))


@pytest.mark.parametrize("fit_shift", [False, True])
def test_progress_ends_at_the_end_and_never_passes_it(fit_shift):
    bar = _Bar()
    fit_curves(DURATION, T, _curves(3), _irf(), 2, "MLE", fit_shift=fit_shift, shift_guess=0.0, _progress_callback=create_progress_callback(bar))
    assert bar.seen == sorted(bar.seen) and bar.seen[-1] == 1.0
    assert (len(bar.seen) == 1) != fit_shift  # cell fits report once per call, the scan after every shift step
