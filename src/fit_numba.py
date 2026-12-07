"""Reconvolution fitting with a Levenberg-Marquardt solver compiled by numba.

The model and both costs are fit_helper's: a sum of exponentials plus an offset, circularly
convolved with the shifted IRF, scored by the Poisson likelihood or the WLS chi-square inside
the time gate, within fit.py's parameter bounds. Each curve is fitted from 15 starts and the
lowest cost is kept: one start from a fit of the FOV's summed decay, 14 fixed random ones.

A result row is amp1, t1, amp2, t2, ..., offset (lifetimes in ns), then the cost, the number
of evaluations, the status, the photon count and the peak. The cost is the Poisson deviance
(MLE) or the chi-square (WLS). Status: 0 skipped (no photons), 1 converged, 2 stalled, 3 out
of evaluations.
"""
import functools
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import psutil
from numba import njit

from src.fit_helper import forward_pass, irf_fwhm_bins, irf_shift, upsample_irf

F_FLOOR = 1e-12  # the floor fit_helper.nll_poisson puts under the model before taking the log
OUT_EXTRA = 5    # cost, evaluations, status, photons, peak
TAU_STEP = 3.0   # the most one step may multiply or divide a lifetime by
CELL = {"tol": 1e-10, "max_evals": 1000}  # as tight as the Nelder-Mead it replaces
SCAN = {"tol": 1e-10, "max_evals": 200}   # per start, at each shift step


def _cpu_eval_source(nc, wls=False):
    """Python source of the model evaluation for nc components, with no inner loops.

    The circular convolution of the IRF with exp(-t/tau) obeys
        g[n] = r*g[n-1] + (1 - r**T)*h[n],   r = exp(-dt/tau)
    so one pass over the bins replaces the FFT, and its r-derivative G follows the
    differentiated recurrence. g[0] and G[0] come from a Horner pass over the IRF's
    nonzero bins lo..hi. Returns the deviance and fills the gradient and Fisher matrix
    (lower triangle) of deviance/2. h carries one extra zero at the end.

    With wls the cost is fit_helper's WLS instead: S = sum(r**2) with the Pearson residual
    r = (y - f) / sqrt(max(f, 1)). It returns S and fills the gradient and Gauss-Newton matrix
    of S/2 from the exact residual derivative dr/df = -b, which includes the weight's own
    dependence on f.
    """
    cols = [n for j in range(nc) for n in (f"g{j}", f"G{j}")]  # raw columns; the last is 1
    NU = len(cols)
    L = ["def ev(p, y, h, T, start, end, dt, hsum, lo, hi, grad, H):"]
    emit = lambda line, depth=1: L.append("    " * depth + line)
    for j in range(nc):
        emit(f"a{j} = p[{2 * j}]; tau{j} = p[{2 * j + 1}]; r{j} = math.exp(-dt / tau{j}); s{j} = 0.0; sp{j} = 0.0")
    emit(f"c = p[{2 * nc}]")
    emit("for m in range(lo, hi + 1):")
    emit("hm = h[m]", 2)
    for j in range(nc):
        emit(f"u = s{j} + hm; sp{j} = sp{j} * r{j} + u; s{j} = u * r{j}", 2)
    emit("k = T - 1 - hi")
    emit("if k > 0:")
    for j in range(nc):
        emit(f"rk = math.exp(-k * dt / tau{j}); sp{j} = sp{j} * rk + s{j} * k * math.exp(-(k - 1) * dt / tau{j}); s{j} = s{j} * rk", 2)
    for j in range(nc):
        emit(f"omq{j} = 1.0 - math.exp(-T * dt / tau{j}); tq{j} = T * math.exp(-(T - 1) * dt / tau{j})")
        emit(f"d{j} = r{j} * dt / (tau{j} * tau{j}); g{j} = h[0] + s{j}; G{j} = sp{j}")
    acc = [f"m{a}_{b}" for a in range(NU) for b in range(a + 1)] + [f"mc{a}" for a in range(NU)] \
        + [f"q{a}" for a in range(NU)] + ["mcc", "qc", "D"]
    emit(" = ".join(acc) + " = 0.0")
    emit("for n in range(end):")
    emit("if n >= start:", 2)
    emit("f = " + " + ".join(["c * hsum"] + [f"a{j} * g{j}" for j in range(nc)]), 3)
    emit(f"if f < {F_FLOOR!r}: f = {F_FLOOR!r}", 3)
    if wls:
        emit("yn = y[n]", 3)
        emit("if f > 1.0:", 3)
        emit("isv = 1.0 / math.sqrt(f); r = (yn - f) * isv; b = isv + 0.5 * r / f", 4)
        emit("else:", 3)
        emit("r = yn - f; b = 1.0", 4)
        emit("D += r * r; w = b * b; e = -r * b", 3)
    else:
        emit("yn = y[n]; D += f - yn", 3)
        emit("if yn > 0: D += yn * math.log(yn / f)", 3)
        emit("w = 1.0 / f; e = 1.0 - yn * w", 3)
    emit("; ".join(f"w{a} = w * {cols[a]}" for a in range(NU)), 3)
    emit("; ".join(f"m{a}_{b} += w{a} * {cols[b]}" for a in range(NU) for b in range(a + 1)), 3)
    emit("; ".join(f"mc{a} += w{a}; q{a} += e * {cols[a]}" for a in range(NU)) + "; mcc += w; qc += e", 3)
    emit("hn = h[n + 1]", 2)
    for j in range(nc):
        emit(f"G{j} = g{j} + r{j} * G{j} - tq{j} * hn; g{j} = r{j} * g{j} + omq{j} * hn", 2)
    scale = [x for j in range(nc) for x in ("1.0", f"(a{j} * d{j})")] + ["hsum"]
    for a in range(NU):
        emit(f"grad[{a}] = q{a} * {scale[a]}; H[{NU}, {a}] = mc{a} * {scale[a]} * hsum")
        emit("; ".join(f"H[{a}, {b}] = m{a}_{b} * {scale[a]} * {scale[b]}" for b in range(a + 1)))
    emit(f"grad[{NU}] = qc * hsum; H[{NU}, {NU}] = mcc * hsum * hsum")
    emit("return D" if wls else "return 2.0 * D")
    return "\n".join(L)


@njit
def _step(H, grad, lam, p, lo, hi, free, P, A, x):
    """Damped, diagonally scaled Cholesky step with bound-active parameters held.

    Returns the predicted cost drop, or -1 when the system is not positive definite.
    """
    for k in range(P):
        held = (not free[k]) or H[k, k] <= 0.0
        if not held:
            # A parameter sitting on a bound that the gradient pushes outward stays put.
            held = (p[k] <= lo[k] and grad[k] > 0.0) or (p[k] >= hi[k] and grad[k] < 0.0)
        x[k] = 0.0 if held else 1.0 / math.sqrt(H[k, k])
    for k in range(P):
        for l in range(k + 1):
            A[k, l] = H[k, l] * x[k] * x[l]
        A[k, k] = 1.0 + lam
    for k in range(P):  # Cholesky, in place in the lower triangle
        for l in range(k + 1):
            s = A[k, l]
            for m in range(l):
                s -= A[k, m] * A[l, m]
            if k == l:
                if s <= 1e-10:
                    return -1.0
                A[k, k] = math.sqrt(s)
            else:
                A[k, l] = s / A[l, l]
    for k in range(P):  # forward then back substitution; the solution sits in spare columns
        s = -grad[k] * x[k]
        for m in range(k):
            s -= A[k, m] * A[m, m + P]
        A[k, k + P] = s / A[k, k]
    for k in range(P - 1, -1, -1):
        s = A[k, k + P]
        for m in range(k + 1, P):
            s -= A[m, k] * A[m, m + P]
        A[k, k + P] = s / A[k, k]
    pred = 0.0
    for k in range(P):
        z = A[k, k + P]
        pred += z * (-grad[k] * x[k])
        x[k] = z * x[k]
    return pred


@functools.cache
def _cpu_fitter(nc, wls=False):
    """Compile the fitter for nc components (numba cannot cache generated code on disk)."""
    scope = {"math": math}
    exec(_cpu_eval_source(nc, wls), scope)  # noqa: S102 - source built above from two numbers, no outside text
    ev = njit(scope["ev"])
    P = 2 * nc + 1

    @njit
    def fit_pixel(y, h, starts, free, T, start, end, dt, duration, hsum, ilo, ihi,
                  min_photons, max_evals, tol, tau_step, out):
        p = np.empty(P); pt = np.empty(P); lo = np.empty(P); hi = np.empty(P)
        grad = np.empty(P); gradt = np.empty(P); x = np.empty(P)
        H = np.empty((P, P)); Ht = np.empty((P, P)); A = np.empty((P, 2 * P))
        total = 0.0
        peak = 0.0
        for n in range(T):
            total += y[n]
            peak = max(peak, y[n])
        out[P + 3] = total
        out[P + 4] = peak
        if total < min_photons or peak <= 0.0:
            for k in range(P + 1):
                out[k] = np.nan
            out[P + 1] = 0.0
            out[P + 2] = 0.0
            return
        # fit.py's bounds: amplitudes [0.001, 10*peak], tau [0.001, duration], offset [0, peak].
        for j in range(nc):
            lo[2 * j] = 0.001; hi[2 * j] = 10.0 * peak
            lo[2 * j + 1] = 0.001; hi[2 * j + 1] = duration
            if not free[2 * j + 1]:  # a fixed lifetime keeps its value, also outside these bounds, as in lmfit
                lo[2 * j + 1] = starts[0, 2 * j + 1]; hi[2 * j + 1] = starts[0, 2 * j + 1]
        lo[2 * nc] = 0.0; hi[2 * nc] = peak
        best = np.inf
        evals = 0
        for s in range(starts.shape[0]):
            # A start row is [frac1, tau1, frac2, tau2, ..., offset_fraction]; amplitudes are
            # scaled so the model holds the curve's photon count.
            area = 0.0
            for j in range(nc):
                tau = starts[s, 2 * j + 1]
                p[2 * j + 1] = tau
                area += starts[s, 2 * j] * (1.0 - math.exp(-T * dt / tau)) / (1.0 - math.exp(-dt / tau)) * hsum
            cfrac = starts[s, 2 * nc]
            for j in range(nc):
                p[2 * j] = starts[s, 2 * j] * total * (1.0 - cfrac) / area
            p[2 * nc] = cfrac * total / (T * hsum)
            for k in range(P):
                p[k] = min(max(p[k], lo[k]), hi[k])
            D = ev(p, y, h, T, start, end, dt, hsum, ilo, ihi, grad, H)
            n_ev = 1
            lam = 1e-2
            status = 3.0
            while n_ev < max_evals:
                pred = _step(H, grad, lam, p, lo, hi, free, P, A, x)
                if pred < 0.0:
                    lam *= 10.0
                    if lam > 1e8:
                        status = 2.0
                        break
                    continue
                if pred < tol and lam <= 1e-2:
                    status = 1.0  # an almost undamped step promises no further gain
                    break
                for k in range(P):
                    v = p[k] + x[k]
                    if tau_step > 0.0 and k % 2 == 1 and k < P - 1:
                        # One step may not carry a lifetime to its bound, where the model stops
                        # changing with it and nothing can bring it back.
                        v = min(max(v, p[k] / tau_step), p[k] * tau_step)
                    pt[k] = min(max(v, lo[k]), hi[k])
                Dt = ev(pt, y, h, T, start, end, dt, hsum, ilo, ihi, gradt, Ht)
                n_ev += 1
                if Dt < D:
                    for k in range(P):
                        p[k] = pt[k]
                        grad[k] = gradt[k]
                        for l in range(k + 1):
                            H[k, l] = Ht[k, l]
                    D = Dt
                    lam = max(lam * 0.1, 1e-7)
                else:
                    lam *= 10.0
                    if lam > 1e8:
                        status = 2.0
                        break
            evals += n_ev
            if D < best:
                best = D
                for k in range(P):
                    out[k] = p[k]
                out[P] = D
                out[P + 2] = status
        out[P + 1] = evals

    # nogil and a plain loop, not numba's prange: its workqueue thread layer ends the process
    # when two Streamlit sessions enter a parallel loop at once (see _DR_LOCK in dimension_reduction).
    @njit(nogil=True)
    def fit_all(data, h, starts, free, start, end, dt, duration, hsum, ilo, ihi,
                min_photons, max_evals, tol, tau_step, out):
        T = data.shape[1]
        for i in range(data.shape[0]):
            fit_pixel(data[i], h, starts, free, T, start, end, dt, duration, hsum, ilo, ihi,
                      min_photons, max_evals, tol, tau_step, out[i])

    return fit_all


def _irf_support(h):
    nz = np.nonzero(h[1:])[0] + 1
    return (int(nz[0]), int(nz[-1])) if len(nz) else (1, len(h) - 1)


def fit_cpu(data, irf, starts, duration, start=0, end=None, fixed=None,
            min_photons=1.0, max_evals=60, tol=1e-4, wls=False, tau_step=0.0):
    """Fit every row of data (curves x time bins) from every start row; (curves, P + 5) float64.

    tau_step > 1 limits how far one step may move a lifetime: by that factor at most (0 = no limit).
    Rows must be finite; a curve without photons or a fit inside an empty gate comes back as NaN.
    """
    data = np.ascontiguousarray(data, dtype=np.float64)
    n, T = data.shape
    starts = np.atleast_2d(np.asarray(starts, dtype=np.float64)).copy()
    nc = (starts.shape[1] - 1) // 2
    free = np.ones(2 * nc + 1, dtype=np.bool_)
    for j, tau in enumerate(fixed or ()):
        if tau:  # a fixed lifetime overrides every start, like lmfit's vary=False
            starts[:, 2 * j + 1] = tau
            free[2 * j + 1] = False
    h = np.asarray(irf, dtype=np.float64)
    if h.shape != (T,):  # the compiled loop checks no index
        raise ValueError(f"The IRF has {h.size} time bins and the curves have {T}.")
    ilo, ihi = _irf_support(h)
    out = np.full((n, 2 * nc + 1 + OUT_EXTRA), np.nan)  # a row the solver never writes must not hold leftover memory
    end = T if end in (None, -1) else min(int(end), T)
    if start >= end:  # an empty gate has no cost to lower; the solver would hand back its start
        return out
    fit_all = _cpu_fitter(nc, bool(wls))
    args = (np.append(h, 0.0), starts, free, int(start), end, float(duration) / T, float(duration),
            float(h.sum()), ilo, ihi, float(min_photons), int(max_evals), float(tol), float(tau_step))
    fit_all(data[:0], *args, out[:0])  # compile here, before the threads ask for it
    workers = min(psutil.cpu_count(logical=False) or os.cpu_count() or 1, n)
    if workers < 2:
        fit_all(data, *args, out)
    else:  # more chunks than workers, so one slow curve does not hold a whole share back
        edges = np.linspace(0, n, min(n, 4 * workers) + 1).astype(int)
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(lambda a, b: fit_all(data[a:b], *args, out[a:b]), edges[:-1], edges[1:]))
    return out


def wide_starts(nc):
    """A broad start table for the one fit of a summed decay."""
    grids = {1: [[0.3], [1.0], [3.0]],
             2: [[a, b] for a in (0.15, 0.4, 1.0) for b in (1.5, 2.6, 5.0)],
             3: [[0.1, 0.6, 3.0], [0.2, 1.0, 4.0], [0.3, 1.5, 6.0], [0.1, 0.4, 2.0]]}[nc]
    rows = []
    for taus in grids:
        for lead in (0.7, 0.3):  # first component dominant, then minor
            fr = [lead] + [(1 - lead) / max(nc - 1, 1)] * (nc - 1) if nc > 1 else [1.0]
            rows.append([x for f, t in zip(fr, taus) for x in (f, t)] + [0.01])
    return np.array(rows)


def random_starts(duration, nc, n=14):
    """The same n start rows on every call: fractions, lifetimes from 0.01 ns to the period, offset fraction."""
    rng = np.random.default_rng(1)
    rows = []
    for _ in range(n):
        f = rng.dirichlet(np.ones(nc))
        tau = np.exp(rng.uniform(np.log(0.01), np.log(duration), nc))
        rows.append([x for pair in zip(f, tau) for x in pair] + [rng.uniform(0.001, 0.5)])
    return np.array(rows)


def global_start(data, irf, duration, nc, start=0, end=None, fixed=None, wls=False, table=None):
    """One start row for every curve from a fit of their summed decay, Local mode's idea.

    With a fixed lifetime the table is tried with its lifetimes in every slot and the result
    keeps its slot order, because a fixed lifetime stays in its slot.
    """
    summed = data.sum(axis=0, dtype=np.float64)[None, :]
    P = 2 * nc + 1
    table = wide_starts(nc) if table is None else table
    held = any(fixed or ())
    if held:
        pairs = table[:, :P - 1].reshape(len(table), nc, 2)
        table = np.vstack([np.column_stack([np.roll(pairs, k, axis=1).reshape(len(table), P - 1), table[:, P - 1]]) for k in range(nc)])
    r = fit_cpu(summed, irf, table, duration, start, end, fixed, max_evals=300, tol=1e-9, wls=wls)[0]
    amps, taus = r[0:P - 1:2], r[1:P - 1:2]
    order = np.arange(nc) if held else np.argsort(taus)
    with np.errstate(invalid="ignore", divide="ignore"):  # a FOV without photons has no start; its curves get none either
        offset_fraction = float(np.clip(r[P - 1] * data.shape[1] * np.sum(irf) / summed.sum(), 0.001, 0.5))
        fractions = amps[order] / amps.sum()
    return np.array([[x for pair in zip(fractions, taus[order]) for x in pair] + [offset_fraction]])


def fit_cells(curves, irf, duration, num_components, wls=False, fixed=None, start=0, end=None):
    """Fit the curves of one FOV, 15 starts each. fixed: one lifetime in ns per component, None or 0 = free."""
    if len(curves) == 0:  # a FOV whose mask holds no cell
        return np.empty((0, 2 * num_components + 1 + OUT_EXTRA))
    data = np.ascontiguousarray(curves, dtype=np.float64)
    out = np.full((len(data), 2 * num_components + 1 + OUT_EXTRA), np.nan)
    good = np.isfinite(data).all(axis=1)  # a curve with a missing value gets no fit and stays out of the summed start
    if good.any():
        table = wide_starts(num_components)
        scaled = table.copy()
        scaled[:, 1:-1:2] *= duration / 12.5  # the table's lifetimes were written for a 12.5 ns period
        first = global_start(data[good], irf, duration, num_components, start, end, fixed, wls, table=np.vstack([table, scaled]))
        out[good] = fit_cpu(data[good], irf, np.vstack([first, random_starts(duration, num_components)]), duration, start, end, fixed,
                            wls=wls, tau_step=TAU_STEP, **CELL)
    return out


def shift_of(step):
    """A shift in bins that irf_shift's int(shift * 10) turns into this step (int() rounds toward zero)."""
    return (step + (step > 0) * 0.5 - (step < 0) * 0.5) / 10


def scan_shift(curves, irf, duration, guess, halfwidth, num_components, wls=False, fixed=None, start=0, end=None, progress=None):
    """Per curve, the shift step (tenths of a bin, irf_shift's int(shift * 10)) with the lowest cost.

    Tries the steps inside guess +/- halfwidth: every 1 bin first, then every 0.1 bin around the
    best ones. Returns the steps and the result rows at them; NaN for a curve that no step could
    fit. progress receives the fraction done.
    """
    P = 2 * num_components + 1
    if len(curves) == 0:
        return np.empty(0), np.empty((0, P + OUT_EXTRA))
    data = np.ascontiguousarray(curves, dtype=np.float64)
    out_steps, out_rows = np.full(len(data), np.nan), np.full((len(data), P + OUT_EXTRA), np.nan)
    good = np.flatnonzero(np.isfinite(data).all(axis=1))
    sample = data[good]
    up, extra = upsample_irf(irf), random_starts(duration, num_components)

    def fit(steps, done, share):
        cost, rows = np.empty((len(steps), len(sample))), np.empty((len(steps), len(sample), P + OUT_EXTRA))
        for k, step in enumerate(steps):
            sirf = irf_shift(irf, shift_of(int(step)), up)
            one = global_start(sample, sirf, duration, num_components, start, end, fixed, wls)
            rows[k] = fit_cpu(sample, sirf, np.vstack([one, extra]), duration, start, end, fixed, wls=wls, tau_step=TAU_STEP, **SCAN)
            cost[k] = rows[k, :, P]
            if progress:
                progress(done + share * (k + 1) / len(steps))
        return np.where(np.isfinite(cost), cost, np.inf), rows  # a failed fit never wins a step

    steps = np.arange(int((guess - halfwidth) * 10), int((guess + halfwidth) * 10) + 1)
    coarse = steps[::10]
    cost = fit(coarse, 0.0, 0.5)[0]
    fitted = np.isfinite(cost).any(axis=0)  # False: every fit of the curve failed, so it must not pick a step or widen the range
    if fitted.any():
        best = coarse[np.argmin(cost[:, fitted], axis=0)]
        steps = steps[(steps >= best.min() - 10) & (steps <= best.max() + 10)]
        cost, rows = fit(steps, 0.5, 0.5)
        cells = np.flatnonzero(np.isfinite(cost).any(axis=0))
        k = np.argmin(cost[:, cells], axis=0)
        out_steps[good[cells]], out_rows[good[cells]] = steps[k], rows[k, cells]
    return out_steps, out_rows


def self_test(report_path):
    """Release check, run inside the built app: the solver compiles there and fits known curves.

    Writes what happened and PASS or FAIL to report_path; returns 0 or 1.
    """
    lines, passed = [], False
    try:
        bins, duration = 256, 12.5
        time_axis = np.linspace(0, (bins - 1) * duration / bins, bins)
        irf = np.exp(-0.5 * ((np.arange(bins) - 40.0) / 1.7) ** 2)
        irf /= irf.sum()

        # Lifetimes 0.6 and 3.5 ns, on no row of the start tables, so a fit that does not move fails. About 200,000 photons each.
        def curves(n, shifted_irf):
            return np.random.default_rng(0).poisson(forward_pass(5000.0, 0.6, 2.0, shifted_irf, time_axis, 2000.0, 3.5), (n, bins)).astype(float)

        cells = curves(40, irf)
        t0 = time.perf_counter()
        mle = fit_cells(cells, irf, duration, 2)
        first = time.perf_counter() - t0
        t0 = time.perf_counter()
        again = fit_cells(cells, irf, duration, 2)
        second = time.perf_counter() - t0
        taus = np.median(np.sort(mle[:, 1:4:2], axis=1), axis=0)
        checks = [np.allclose(taus, [0.6, 3.5], rtol=0.03) and np.array_equal(mle, again)]
        lines.append(f"cell fit, MLE: lifetimes {taus[0]:.3f} and {taus[1]:.3f} ns for 0.6 and 3.5; "
                     f"{first:.2f} s the first time (it compiles), then {second:.3f} s for {len(cells)} curves")

        wls = fit_cells(cells, irf, duration, 2, wls=True, fixed=(None, 3.5))
        t1 = float(np.median(wls[:, 1]))
        checks.append(bool(np.all(wls[:, 3] == 3.5)) and abs(t1 - 0.6) < 0.018)
        lines.append(f"cell fit, WLS with t2 fixed: t1 {t1:.3f} ns for 0.6, t2 held at {float(wls[0, 3]):g} ns")

        steps = scan_shift(curves(6, irf_shift(irf, shift_of(7))), irf, duration, 0.0, irf_fwhm_bins(irf), 2)[0]
        checks.append(float(np.median(steps)) == 7.0)
        lines.append(f"shift scan: steps {', '.join(f'{step:g}' for step in steps)} for 7")

        both = [None, None]

        def work(i):
            both[i] = fit_cells(cells, irf, duration, 2)

        threads = [threading.Thread(target=work, args=(i,)) for i in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        checks.append(all(result is not None and np.array_equal(result, mle) for result in both))
        lines.append("two fits at once from two threads: " + ("the same result as one alone" if checks[-1] else "a different result"))
        passed = all(checks)
    except Exception as error:  # noqa: BLE001 - a windowed app that raises shows a dialog; the report is its only output
        lines.append(f"error: {type(error).__name__}: {error}")
    Path(report_path).write_text("\n".join([*lines, "PASS" if passed else "FAIL"]) + "\n")
    return 0 if passed else 1
