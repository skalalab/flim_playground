"""Ward linkage from the cells x features table, without the n x n table of distances.

A nearest-neighbour chain over cluster centres. Merging A and B adds
|A||B| / (|A| + |B|) * |c_A - c_B|^2 to the spread; the height is sqrt(2 x that), as scipy
reports it. Memory grows with cells x features and time with cells^2 x features, against
scipy's 8 bytes per pair of cells. With no tied costs the tree equals scipy's
linkage(X, "ward") merge for merge (tests/test_ward_numba.py).

Each step scans every remaining centre, which is bound by memory speed; large scans are split
over threads around a nogil loop, never numba's prange (see fit_numba).
"""
from concurrent.futures import ThreadPoolExecutor

import joblib
import numpy as np
from numba import njit

MAX_WORKERS = 8           # 16 measured no faster at 100k cells
ROWS_PER_THREAD = 8000    # below this, handing a share to a thread costs more than scanning it


@njit(nogil=True)
def _scan(C, size, pa, lo, hi, out, slot):
    """Cheapest merge for slot pa among slots lo..hi-1; the lowest slot wins a tie."""
    best, best_j = np.inf, -1
    sa = size[pa]
    for j in range(lo, hi):
        if j == pa:
            continue
        dist = 0.0
        for t in range(C.shape[1]):
            diff = C[pa, t] - C[j, t]
            dist += diff * diff
        dist *= sa * size[j] / (sa + size[j])
        if dist < best:
            best, best_j = dist, j
    out[slot, 0] = best
    out[slot, 1] = best_j


@njit(nogil=True)
def _cost(C, size, i, j):
    """_scan's arithmetic for one pair, operation for operation, so a tie it found stays a tie."""
    dist = 0.0
    for t in range(C.shape[1]):
        diff = C[i, t] - C[j, t]
        dist += diff * diff
    dist *= size[i] * size[j] / (size[i] + size[j])
    return dist


@njit(nogil=True)
def _merge(C, size, label, pos, m, pa, pb):
    """Put the merged centre in slot pa and fill slot pb with the last of the m slots."""
    total = size[pa] + size[pb]
    for t in range(C.shape[1]):
        C[pa, t] = (size[pa] * C[pa, t] + size[pb] * C[pb, t]) / total
    size[pa] = total
    last = m - 1
    if pb != last:
        for t in range(C.shape[1]):
            C[pb, t] = C[last, t]
        size[pb] = size[last]
        label[pb] = label[last]
        pos[label[pb]] = pb
    return m - 1


@njit
def _scipy_order(a, b, h, n):
    """scipy's linkage matrix: merges sorted by height (stable), node ids n + i by union-find."""
    order = np.argsort(h, kind="mergesort")
    parent = np.arange(2 * n - 1)
    count = np.ones(2 * n - 1)
    Z = np.empty((n - 1, 4))
    for i in range(n - 1):
        x, y = a[order[i]], b[order[i]]
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        while parent[y] != y:
            parent[y] = parent[parent[y]]
            y = parent[y]
        Z[i, 0], Z[i, 1] = min(x, y), max(x, y)
        Z[i, 2] = h[order[i]]
        count[n + i] = count[x] + count[y]
        Z[i, 3] = count[n + i]
        parent[x] = parent[y] = n + i
    return Z


def ward_linkage(X, workers=None, rows_per_thread=ROWS_PER_THREAD):
    """Ward linkage of the rows of X (cells x features, at least two rows), as scipy returns it."""
    C = np.array(X, dtype=np.float64, order="C")          # centres, one slot per live cluster
    n = len(C)
    workers = workers or min(MAX_WORKERS, joblib.cpu_count())
    size, label, pos = np.ones(n), np.arange(n), np.arange(n)   # label: a member leaf naming the slot
    out = np.empty((workers, 2))
    merged_a, merged_b = np.empty(n - 1, np.int64), np.empty(n - 1, np.int64)
    heights = np.empty(n - 1)
    chain, m, k = [], n, 0
    _scan(C, size, 0, 0, 0, out, 0)   # compile here, before the threads ask for it
    with ThreadPoolExecutor(workers) if workers > 1 else _no_pool() as pool:
        while m > 1:
            if not chain:
                chain.append(int(label[0]))
            a = chain[-1]
            pa = int(pos[a])
            parts = max(1, min(workers, m // rows_per_thread))
            if parts == 1:
                _scan(C, size, pa, 0, m, out, 0)
            else:
                edges = np.linspace(0, m, parts + 1).astype(np.int64)
                list(pool.map(lambda s: _scan(C, size, pa, edges[s], edges[s + 1], out, s), range(parts)))
            best, best_j = out[0, 0], int(out[0, 1])
            for s in range(1, parts):     # earlier parts hold lower slots, so ties stay with them
                if out[s, 0] < best:
                    best, best_j = out[s, 0], int(out[s, 1])
            if len(chain) > 1:
                # The previous cluster in the chain keeps a tie (scipy's rule), so the chain
                # always ends in two clusters that are each other's nearest.
                previous = int(pos[chain[-2]])
                cost = _cost(C, size, pa, previous)
                if cost <= best:
                    best, best_j = cost, previous
            b = int(label[best_j])
            if len(chain) > 1 and b == chain[-2]:
                merged_a[k], merged_b[k], heights[k] = a, b, np.sqrt(2.0 * best)
                k += 1
                del chain[-2:]
                m = _merge(C, size, label, pos, m, pa, best_j)
            else:
                chain.append(b)
    return _scipy_order(merged_a, merged_b, heights, n)


class _no_pool:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False
