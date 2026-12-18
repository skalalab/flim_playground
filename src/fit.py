"""fit_curves(): the app's one door to lifetime fitting, in front of the solver in fit_numba."""
import numpy as np

from src import fit_numba
from src.fit_helper import irf_fwhm_bins


def fit_curves(duration, time_bins, decay_curves, irf, num_components, fitting_algo, *, fit_shift=False, shift_guess=None,
               shift_halfwidth=None, start=0, end=-1, fixed_lifetimes=None, _progress_callback=None):
    """Fit each decay curve with 1 to 3 exponentials; returns one array per parameter (amp1, t1, ..., offset).

    fitting_algo:    "MLE" or "WLS".
    fixed_lifetimes: optional dict mapping 't1'/'t2'/'t3' to a lifetime in ns to hold; None or 0
                     leaves that component free. Example: {'t1': 0.4, 't2': None} holds t1 only.
    fit_shift:       also find each curve's IRF shift ("shift", in bins), in steps of 0.1 bin inside
                     shift_guess +/- shift_halfwidth and, while the best whole-bin step is the lowest,
                     one bin at a time below it, at most one shift_halfwidth further and only while the
                     moved IRF's peak stays inside the gate. The halfwidth defaults to irf_fwhm_bins(irf):
                     twice the main peak's half-maximum span, with a minimum of two bins.
    Free components come back by ascending lifetime; a fixed one stays in its slot. A curve that
    cannot be fitted (no photons, a missing value) is NaN, and so is every curve when the IRF is
    all zeros. time_bins is the length of every curve.
    """
    if fitting_algo not in ("MLE", "WLS"):
        raise ValueError(f"Unsupported fitting algorithm: {fitting_algo}. Use 'MLE' or 'WLS'.")
    nc, n = int(num_components), len(decay_curves)
    results = {name: np.full(n, np.nan) for j in range(1, nc + 1) for name in (f"amp{j}", f"t{j}")}
    results["offset"] = np.full(n, np.nan)
    if fit_shift:
        results["shift"] = np.full(n, np.nan)
    guess = 0.0 if shift_guess is None else float(shift_guess)
    # An all-zero IRF has no model to fit, and a shift guess that is not a number has no range to search.
    if n == 0 or (irf is not None and not np.any(irf)) or (fit_shift and not np.isfinite(guess)):
        return results

    fixed = []  # held only when above 0: an empty metadata cell arrives as None, 0 or NaN
    for j in range(1, nc + 1):
        value = (fixed_lifetimes or {}).get(f"t{j}")
        fixed.append(float(value) if value is not None and float(value) > 0 else None)
    # One float64 array, a float and whole-number gates: every other input type compiles the solver again.
    curves = np.asarray(decay_curves, dtype=np.float64)
    settings = (nc, fitting_algo == "WLS", fixed, int(start), int(end))
    if fit_shift:
        halfwidth = irf_fwhm_bins(irf) if shift_halfwidth is None else shift_halfwidth
        # The callback takes (index, count) and shows (index + 1) / count.
        progress = (lambda fraction: _progress_callback(fraction - 1, 1)) if _progress_callback else None
        steps, rows = fit_numba.scan_shift(curves, irf, float(duration), guess, halfwidth, *settings, progress=progress)
        results["shift"] = steps / 10  # irf_shift's int(shift * 10) turns this back into the step
    else:
        rows = fit_numba.fit_cells(curves, irf, float(duration), *settings)
        if _progress_callback:
            _progress_callback(n - 1, n)

    amps, taus = rows[:, 0:2 * nc:2].copy(), rows[:, 1:2 * nc:2].copy()
    free = [j for j, value in enumerate(fixed) if value is None]
    if len(free) > 1:
        order = np.argsort(taus[:, free], axis=1)
        taus[:, free] = np.take_along_axis(taus[:, free], order, axis=1)
        amps[:, free] = np.take_along_axis(amps[:, free], order, axis=1)
    for j in range(nc):
        results[f"amp{j + 1}"], results[f"t{j + 1}"] = amps[:, j], taus[:, j]
    results["offset"] = rows[:, 2 * nc].copy()
    return results
