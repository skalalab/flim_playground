"""The numba solver: same model and cost as fit_helper, and no number where there was no fit.

Simulated curves only, built with the app's own forward_pass.
"""
import sys
import threading
import types
from pathlib import Path

import numpy as np
import pytest
from numba import njit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import fit_numba
from src.fit_helper import forward_pass, irf_fwhm_bins, irf_shift, objective

T, DURATION = 256, 12.5
TIME = np.linspace(0, (T - 1) * DURATION / T, T)
# No truth sits on a row of the solver's start tables, so a fit that does not move is a wrong fit.
TRUTH = {1: ([2.0], [6000.0]), 2: ([0.6, 3.5], [5000.0, 2000.0]), 3: ([0.3, 1.5, 4.0], [6000.0, 3000.0, 1500.0])}


def _irf():
    h = np.exp(-0.5 * ((np.arange(T) - 40.0) / (4.0 / 2.355)) ** 2)
    return h / h.sum()


def _curves(n, nc=2, seed=0, irf=None):
    """n noisy curves of one known decay, about 150,000 photons each."""
    taus, amps = TRUTH[nc]
    pairs = [x for a, t in zip(amps[1:], taus[1:]) for x in (a, t)]
    mean = forward_pass(amps[0], taus[0], 2.0, _irf() if irf is None else irf, TIME, *pairs)
    return np.random.default_rng(seed).poisson(mean, (n, T)).astype(float)


def _lifetimes(rows, nc):
    return np.sort(rows[:, 1:2 * nc:2], axis=1)


@pytest.mark.parametrize("end", [230, -1, T + 50])  # -1 is the app's default; a gate past the last bin ends at it
@pytest.mark.parametrize("algo", ["MLE", "WLS"])
def test_cost_is_the_apps_cost_at_the_returned_parameters(algo, end, monkeypatch):
    """Each row must belong to its own curve, also when a worker thread fits several rows."""
    monkeypatch.setattr(fit_numba, "psutil", types.SimpleNamespace(cpu_count=lambda logical=False: 2))
    irf, curves, start = _irf(), _curves(80), 20
    rows = fit_numba.fit_cells(curves, irf, DURATION, 2, wls=algo == "WLS", start=start, end=end)
    end = T if end == -1 or end > T else end
    for row, curve in zip(rows, curves):
        app = objective(dict(zip(("amp1", "t1", "amp2", "t2", "offset"), row[:5])), curve, irf, TIME, start, end, algo)
        if algo == "WLS":
            assert row[5] == pytest.approx(np.sum(app * app), rel=1e-9)
        else:  # the solver reports the deviance; the app the negative log-likelihood
            y = curve[start:end]
            assert app == pytest.approx(row[5] / 2 + y.sum() - np.sum(y[y > 0] * np.log(y[y > 0])), rel=1e-9)


@pytest.mark.parametrize("nc,tolerance", [(1, 0.05), (2, 0.03), (3, 0.25)])
def test_known_lifetimes_are_recovered(nc, tolerance):
    rows = fit_numba.fit_cells(_curves(8, nc), _irf(), DURATION, nc)
    np.testing.assert_allclose(np.median(_lifetimes(rows, nc), axis=0), TRUTH[nc][0], rtol=tolerance)


@pytest.mark.parametrize("fixed_t2", [2.5, 100.0])  # 100 ns is longer than the laser period
def test_fixed_lifetime_comes_back_exact_in_its_slot(fixed_t2):
    rows = fit_numba.fit_cells(_curves(4), _irf(), DURATION, 2, fixed=(None, fixed_t2))
    assert np.all(rows[:, 3] == fixed_t2)
    assert np.all(np.isfinite(rows[:, :5]))


def test_curve_with_a_missing_value_gets_no_fit_and_spares_its_fov():
    curves = _curves(5)
    spoiled = curves.copy()
    spoiled[1, 100] = np.nan
    rows = fit_numba.fit_cells(spoiled, _irf(), DURATION, 2)
    assert np.all(np.isnan(rows[1]))
    np.testing.assert_array_equal(rows[[0, 2, 3, 4]], fit_numba.fit_cells(curves[[0, 2, 3, 4]], _irf(), DURATION, 2))


def test_curve_without_photons_gets_no_fit():
    curves = _curves(3)
    curves[2] = 0
    rows = fit_numba.fit_cells(curves, _irf(), DURATION, 2)
    assert np.all(np.isnan(rows[2, :6]))
    assert np.all(np.isfinite(rows[:2, :6]))


def test_empty_gate_gets_no_fit():
    rows = fit_numba.fit_cells(_curves(3), _irf(), DURATION, 2, start=100, end=100)
    assert np.all(np.isnan(rows[:, :6]))


def test_scan_finds_a_known_shift_step():
    irf = _irf()
    curves = _curves(6, irf=irf_shift(irf, fit_numba.shift_of(7)))
    seen = []
    steps, rows = fit_numba.scan_shift(curves, irf, DURATION, 0.0, irf_fwhm_bins(irf), 2, progress=seen.append)
    assert np.median(steps) == 7 and np.all(np.abs(steps - 7) <= 1)
    np.testing.assert_allclose(np.median(_lifetimes(rows, 2), axis=0), TRUTH[2][0], rtol=0.10)
    assert seen == sorted(seen) and 0 < seen[0] and seen[-1] == 1.0


def test_scan_gives_no_shift_to_a_curve_without_photons():
    irf = _irf()
    curves = _curves(4, irf=irf_shift(irf, fit_numba.shift_of(7)))
    with_empty = np.vstack([curves, np.zeros((1, T))])
    steps, _ = fit_numba.scan_shift(with_empty, irf, DURATION, 0.0, irf_fwhm_bins(irf), 2)
    assert np.isnan(steps[4])
    np.testing.assert_array_equal(steps[:4], fit_numba.scan_shift(curves, irf, DURATION, 0.0, irf_fwhm_bins(irf), 2)[0])


def test_scan_keeps_the_algorithm_fixed_lifetime_gate_and_row_of_every_curve():
    irf, start, end = _irf(), 20, 230
    curves = _curves(5, irf=irf_shift(irf, fit_numba.shift_of(7)))
    curves[2, 100] = np.nan
    steps, rows = fit_numba.scan_shift(curves, irf, DURATION, 0.0, irf_fwhm_bins(irf), 2, wls=True, fixed=(None, 3.5), start=start, end=end)
    assert np.isnan(steps[2]) and np.all(np.isnan(rows[2]))
    fitted = [0, 1, 3, 4]
    np.testing.assert_array_equal(steps[fitted], fit_numba.scan_shift(curves[fitted], irf, DURATION, 0.0, irf_fwhm_bins(irf), 2, wls=True,
                                                                      fixed=(None, 3.5), start=start, end=end)[0])
    assert np.all(rows[fitted, 3] == 3.5)
    for i in fitted:
        shifted = irf_shift(irf, fit_numba.shift_of(int(steps[i])))
        app = objective(dict(zip(("amp1", "t1", "amp2", "t2", "offset"), rows[i, :5])), curves[i], shifted, TIME, start, end, "WLS")
        assert rows[i, 5] == pytest.approx(np.sum(app * app), rel=1e-9)


def test_scan_does_not_try_more_steps_for_a_curve_without_photons():
    """A curve no step can fit has no best step, so it must not widen the range of 0.1-bin steps."""
    irf = _irf()
    curves = _curves(4, irf=irf_shift(irf, fit_numba.shift_of(7)))
    alone, with_empty = [], []
    fit_numba.scan_shift(curves, irf, DURATION, 0.0, irf_fwhm_bins(irf), 2, progress=alone.append)
    fit_numba.scan_shift(np.vstack([curves, np.zeros((1, T))]), irf, DURATION, 0.0, irf_fwhm_bins(irf), 2, progress=with_empty.append)
    assert len(with_empty) == len(alone)


def test_the_recipe_is_the_one_the_experiment_measured(monkeypatch):
    """15 starts, lifetime steps of at most 3x, 1,000 evaluations (200 in the shift scan), a start table scaled to the period.

    Every accuracy and speed figure for this solver was measured with these; a change needs new
    measurements, not only a new number here.
    """
    calls, real = [], fit_numba.fit_cpu

    def spy(data, irf, starts, *args, **kwargs):
        calls.append((np.array(starts), kwargs))
        return real(data, irf, starts, *args, **kwargs)

    monkeypatch.setattr(fit_numba, "fit_cpu", spy)
    period = 2 * DURATION
    fit_numba.fit_cells(_curves(3), _irf(), period, 2)
    (table, summed), (starts, cell) = calls
    assert len(table) == 36 and np.array_equal(table[18:, 1:-1:2], 2 * table[:18, 1:-1:2])
    assert (summed["max_evals"], summed["tol"]) == (300, 1e-9)
    assert len(starts) == 15 and np.array_equal(starts[1:], fit_numba.random_starts(period, 2))
    assert (cell["tau_step"], cell["max_evals"], cell["tol"]) == (3.0, 1000, 1e-10)

    calls.clear()  # a fixed lifetime stays in its slot in the start too, here the longer one in the first slot
    fit_numba.fit_cells(_curves(3), _irf(), DURATION, 2, fixed=(3.5, None))
    (table, _), (starts, _) = calls
    assert len(table) == 72
    assert starts[0, 1] == pytest.approx(3.5, rel=0.1) and starts[0, 3] == pytest.approx(0.6, rel=0.1)

    calls.clear()  # the scan: at every shift step one summed fit, then 15 starts per curve
    fit_numba.scan_shift(_curves(3), _irf(), DURATION, 0.0, 1, 2)
    for starts, step in calls[1::2]:
        assert len(starts) == 15 and np.array_equal(starts[1:], fit_numba.random_starts(DURATION, 2))
        assert (step["tau_step"], step["max_evals"], step["tol"]) == (3.0, 200, 1e-10)


@pytest.mark.parametrize("bins", [T - 1, T + 1])
def test_an_irf_of_another_length_than_the_curves_is_refused(bins):
    """The compiled loop checks no index: a shorter IRF would be read past its end."""
    with pytest.raises(ValueError, match="IRF"):
        fit_numba.fit_cells(_curves(3), np.resize(_irf(), bins), DURATION, 2)


def test_two_threads_fitting_at_once_get_the_single_thread_result():
    """Streamlit runs each tab in its own thread; numba's own parallel loops abort the process there."""
    irf, curves = _irf(), _curves(40)
    alone = fit_numba.fit_cells(curves, irf, DURATION, 2)
    together = [None, None]

    def work(i):
        together[i] = fit_numba.fit_cells(curves, irf, DURATION, 2)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    np.testing.assert_array_equal(together[0], alone)
    np.testing.assert_array_equal(together[1], alone)


def test_the_self_test_passes_and_says_what_it_ran(tmp_path):
    report = tmp_path / "report.txt"
    assert fit_numba.self_test(str(report)) == 0
    lines = report.read_text().splitlines()
    assert lines[-1] == "PASS"
    assert [line.split(":")[0] for line in lines[:-1]] == ["cell fit, MLE", "cell fit, WLS with t2 fixed", "shift scan", "two fits at once from two threads"]


def test_the_self_test_fails_when_no_lifetime_leaves_its_start(tmp_path, monkeypatch):
    """A solver that fits the amplitudes but never moves a lifetime ends on a row of its start table."""
    real = fit_numba._step

    @njit
    def amplitudes_only(H, grad, lam, p, lo, hi, free, P, A, x):
        pred = real(H, grad, lam, p, lo, hi, free, P, A, x)
        x[1:P - 1:2] = 0.0
        return pred

    monkeypatch.setattr(fit_numba, "_step", amplitudes_only)
    fit_numba._cpu_fitter.cache_clear()  # the next fit compiles kernels that call the broken step
    try:
        report = tmp_path / "report.txt"
        assert fit_numba.self_test(str(report)) == 1, report.read_text()
    finally:
        fit_numba._cpu_fitter.cache_clear()


def test_the_self_test_reports_an_error_instead_of_raising(tmp_path, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("no compiler here")

    monkeypatch.setattr(fit_numba, "fit_cells", broken)
    report = tmp_path / "report.txt"
    assert fit_numba.self_test(str(report)) == 1
    assert report.read_text().splitlines()[-2:] == ["error: RuntimeError: no compiler here", "FAIL"]


def test_the_launcher_answers_the_fit_self_test_flag():
    assert '"--self-test-fit"' in (Path(__file__).resolve().parents[1] / "launcher.py").read_text()


def test_no_curves_give_no_rows():
    """A FOV whose mask holds no cell reaches the fitter as an empty list."""
    assert fit_numba.fit_cells([], _irf(), DURATION, 2).shape == (0, 10)
    steps, rows = fit_numba.scan_shift([], _irf(), DURATION, 0.0, 8, 2)
    assert steps.shape == (0,) and rows.shape == (0, 10)
