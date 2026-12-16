"""Ward linkage from the cells x features table, checked against yardsticks that share none of its code."""
import numpy as np
from scipy.cluster.hierarchy import linkage

from src.ward_numba import ward_linkage


def test_matches_scipy_merge_for_merge_on_a_table_without_ties():
    X = np.random.default_rng(0).normal(size=(2000, 30))
    ours, theirs = ward_linkage(X), linkage(X, "ward")
    assert np.array_equal(ours[:, [0, 1, 3]], theirs[:, [0, 1, 3]])
    assert np.allclose(ours[:, 2], theirs[:, 2], rtol=1e-12, atol=0)


def _spread(points):
    return ((points - points.mean(axis=0)) ** 2).sum()


def _ward_from_its_definition(X):
    """Merge the pair whose union adds the least spread, computed from the member cells."""
    clusters = [[i] for i in range(len(X))]
    heights, merged = [], set()
    while len(clusters) > 1:
        added, i, j = min((_spread(X[a + b]) - _spread(X[a]) - _spread(X[b]), i, j)
                          for i, a in enumerate(clusters) for j, b in enumerate(clusters) if i < j)
        heights.append(np.sqrt(2 * added))
        merged.add(frozenset(clusters[i] + clusters[j]))
        clusters = [c for k, c in enumerate(clusters) if k not in (i, j)] + [clusters[i] + clusters[j]]
    return np.array(heights), merged


def _members(Z):
    n = len(Z) + 1
    members = {i: [i] for i in range(n)}
    for i, (a, b, _, _) in enumerate(Z):
        members[n + i] = members[int(a)] + members[int(b)]
    return {frozenset(members[n + i]) for i in range(n - 1)}


def test_matches_ward_from_its_definition():
    for seed in range(3):
        X = np.random.default_rng(seed).normal(size=(40, 4))
        heights, merged = _ward_from_its_definition(X)
        Z = ward_linkage(X)
        assert np.allclose(Z[:, 2], np.sort(heights), rtol=1e-12, atol=1e-12)
        assert _members(Z) == merged


def test_with_ties_every_merge_is_a_cheapest_one_when_it_happens():
    # Duplicate cells make several trees equally right, so check the rule, not one tree.
    X = np.random.default_rng(0).integers(0, 3, size=(120, 4)).astype(float)
    Z = ward_linkage(X)
    centre = {i: X[i] for i in range(len(X))}
    size = dict.fromkeys(range(len(X)), 1.0)
    for i, (a, b, height, _) in enumerate(Z):
        keys = list(centre)
        C = np.array([centre[k] for k in keys])
        S = np.array([size[k] for k in keys])
        cost = ((C[:, None] - C[None]) ** 2).sum(-1) * S[:, None] * S[None] / (S[:, None] + S[None])
        np.fill_diagonal(cost, np.inf)
        assert height ** 2 / 2 <= cost.min() * (1 + 1e-12) + 1e-12
        a, b = int(a), int(b)
        size[len(X) + i] = size[a] + size[b]
        centre[len(X) + i] = (size[a] * centre.pop(a) + size[b] * centre.pop(b)) / size[len(X) + i]
        size.pop(a), size.pop(b)


def test_threads_give_the_same_tree_as_one_thread():
    X = np.random.default_rng(1).normal(size=(1500, 10))
    assert np.array_equal(ward_linkage(X, workers=1), ward_linkage(X, workers=4, rows_per_thread=100))


def test_two_cells_merge_at_their_distance():
    Z = ward_linkage(np.array([[0.0, 0.0], [3.0, 4.0]]))
    assert Z.tolist() == [[0.0, 1.0, 5.0, 2.0]]
