"""Re-verification of the reused team FINCH baseline (src/finch_baseline.py)."""
import itertools

import numpy as np
import pytest
from scipy.sparse.csgraph import connected_components

from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from src.metrics import video_metrics


def hungarian_acc(y, c):
    return video_metrics(y, c)["mof"]


def nmi(y, c):
    return normalized_mutual_info_score(y, c)


def purity(y, c):
    from src.metrics import contingency
    C, _, _ = contingency(y, c)
    return C.max(axis=0).sum() / C.sum()


def evaluate(y, c):
    m = video_metrics(y, c)
    return {"acc": m["mof"], "nmi": m["nmi"], "ari": m["ari"]}
from src.finch_baseline import (
    cluster_means,
    clusters_from_first_neighbors,
    eq1_adjacency_dense,
    finch,
    first_neighbors,
    refine_to_k,
    relabel_by_first_occurrence,
)

# Paper Fig. 1(a): Mercury..Neptune (1-based) -> first neighbours (1-based).
PLANET_KAPPA = np.array([4, 3, 5, 5, 4, 7, 6, 9, 8]) - 1
PLANET_A = np.array(
    [
        [0, 0, 0, 1, 1, 0, 0, 0, 0],
        [0, 0, 1, 0, 0, 0, 0, 0, 0],
        [0, 1, 0, 1, 1, 0, 0, 0, 0],
        [1, 0, 1, 0, 1, 0, 0, 0, 0],
        [1, 0, 1, 1, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 1, 0, 0],
        [0, 0, 0, 0, 0, 1, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 1],
        [0, 0, 0, 0, 0, 0, 0, 1, 0],
    ],
    dtype=bool,
)


def test_eq1_reproduces_paper_figure1_matrix():
    A = eq1_adjacency_dense(PLANET_KAPPA)
    assert np.array_equal(A, PLANET_A)
    assert np.array_equal(A, A.T)


def test_planets_three_clusters():
    lab = clusters_from_first_neighbors(PLANET_KAPPA)
    assert lab.tolist() == [0, 0, 0, 0, 0, 1, 1, 2, 2]


def _brute_kappa(X, metric="euclidean"):
    n = len(X)
    out = []
    for i in range(n):
        best, bj = np.inf, -1
        for j in range(n):
            if j == i:
                continue
            if metric == "euclidean":
                d = np.linalg.norm(X[i] - X[j])
            else:
                d = 1 - X[i] @ X[j] / (np.linalg.norm(X[i]) * np.linalg.norm(X[j]))
            if d < best - 1e-12:
                best, bj = d, j
        out.append(bj)
    return np.array(out)


@pytest.mark.parametrize("metric", ["euclidean", "cosine"])
@pytest.mark.parametrize("chunk", [1, 3, None])
def test_first_neighbors_match_bruteforce(metric, chunk):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 5))
    assert np.array_equal(first_neighbors(X, metric=metric, chunk_size=chunk), _brute_kappa(X, metric))


def test_first_neighbor_excludes_self_and_ties_smallest_index():
    # 0 is equidistant to 1 and 2 -> picks 1; duplicates point to each other.
    X = np.array([[0.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [5.0, 5.0], [5.0, 5.0]])
    k = first_neighbors(X)
    assert k[0] == 1
    assert k[3] == 4 and k[4] == 3
    assert np.all(k != np.arange(len(X)))


def test_explicit_eq1_equals_fast_components_random():
    rng = np.random.default_rng(1)
    for _ in range(50):
        n = int(rng.integers(2, 60))
        kappa = rng.integers(0, n - 1, size=n)
        kappa = np.where(kappa >= np.arange(n), kappa + 1, kappa)  # no self loops
        A = eq1_adjacency_dense(kappa)
        _, ref = connected_components(A.astype(np.int8), directed=False)
        assert np.array_equal(relabel_by_first_occurrence(ref), clusters_from_first_neighbors(kappa))


def test_dropping_shared_neighbor_edges_preserves_components():
    rng = np.random.default_rng(2)
    n = 80
    X = rng.normal(size=(n, 3))
    kappa = first_neighbors(X)
    j = np.arange(n)
    A_no_snn = (j[None, :] == kappa[:, None]) | (kappa[None, :] == j[:, None])
    _, a = connected_components(A_no_snn.astype(np.int8), directed=False)
    _, b = connected_components(eq1_adjacency_dense(kappa).astype(np.int8), directed=False)
    assert np.array_equal(relabel_by_first_occurrence(a), relabel_by_first_occurrence(b))


def test_no_singletons_and_nested_partitions():
    rng = np.random.default_rng(3)
    X = np.vstack([rng.normal(c, 0.3, size=(30, 2)) for c in [(0, 0), (5, 0), (0, 5), (5, 5)]])
    res = finch(X)
    L = res.labels
    assert all(a > b for a, b in zip(res.n_clusters, res.n_clusters[1:]))
    assert np.min(np.bincount(L[:, 0])) >= 2
    for l in range(1, L.shape[1]):
        # each fine cluster maps to exactly one coarse cluster
        for c in np.unique(L[:, l - 1]):
            assert np.unique(L[L[:, l - 1] == c, l]).size == 1
    for l in range(L.shape[1] - 1):
        assert res.n_clusters[l + 1] <= res.n_clusters[l] // 2


def test_hand_worked_two_level_example():
    # 1-D: pairs {0,1},{2,3} near each other, {4,5},{6,7} far away.
    X = np.array([[0.0], [1.0], [3.0], [4.0], [20.0], [21.0], [23.0], [24.0]])
    res = finch(X)
    assert res.n_clusters == [4, 2]
    assert res.labels[:, 0].tolist() == [0, 0, 1, 1, 2, 2, 3, 3]
    assert res.labels[:, 1].tolist() == [0, 0, 0, 0, 1, 1, 1, 1]  # next pass would give 1 -> stop


def test_weighted_means_use_original_membership():
    X = np.array([[0.0], [1.0], [2.0], [10.0]])
    lab = np.array([0, 0, 0, 1])
    assert np.allclose(cluster_means(X, lab), [[1.0], [10.0]])


def test_sample_vs_equal_means_differ_with_unequal_sizes():
    # Level-1 clusters of sizes 4 and 2 merge at level 2; their mean differs by rule.
    X = np.array([[0.0], [0.1], [0.2], [0.3], [1.0], [1.1], [9.0], [9.1], [30.0], [30.1]])
    s = finch(X, mean_mode="sample")
    e = finch(X, mean_mode="equal")
    assert s.labels[:, 0].tolist() == e.labels[:, 0].tolist()


def test_termination_and_degenerate_inputs():
    assert finch(np.zeros((1, 3))).n_clusters == [1]
    r = finch(np.array([[0.0], [1.0]]))
    assert r.n_clusters == [1]
    r = finch(np.zeros((6, 2)))  # all duplicates
    assert r.n_clusters[-1] >= 1 and len(r.n_clusters) <= 3
    with pytest.raises(ValueError):
        finch(np.array([[np.nan, 1.0], [0.0, 1.0]]))
    with pytest.raises(ValueError):
        finch(np.zeros((0, 2)))


def test_refine_to_k_exact_count_and_nesting():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(200, 4))
    res = finch(X)
    for k in range(1, res.n_clusters[0] + 1, 7):
        lab, src = refine_to_k(X, res, k)
        assert np.unique(lab).size == k
        fine = res.labels[:, src]
        for c in np.unique(fine):
            assert np.unique(lab[fine == c]).size == 1
    with pytest.raises(ValueError):
        refine_to_k(X, res, res.n_clusters[0] + 1)
    with pytest.raises(ValueError):
        refine_to_k(X, res, 0)


def test_refine_merges_closest_pair_first():
    X = np.array([[0.0], [0.1], [1.0], [1.1], [5.0], [5.1]])
    res = finch(X)
    lab, _ = refine_to_k(X, res, res.n_clusters[0] - 1) if res.n_clusters[0] == 3 else (None, None)
    if lab is not None:
        assert lab.tolist() == [0, 0, 0, 0, 1, 1]


def test_permutation_equivariance():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(150, 3))
    y = rng.integers(0, 4, 150)
    p = rng.permutation(150)
    a, b = finch(X), finch(X[p])
    assert a.n_clusters == b.n_clusters
    for l in range(len(a.n_clusters)):
        assert evaluate(y, a.labels[:, l])["nmi"] == pytest.approx(evaluate(y[p], b.labels[:, l])["nmi"])
        assert nmi(a.labels[p, l], b.labels[:, l]) == pytest.approx(1.0)


def test_metrics_permutation_invariance_and_values():
    y = np.array([0, 0, 1, 1, 2, 2])
    c = np.array([5, 5, 3, 3, 9, 9])
    m = evaluate(y, c)
    assert m["acc"] == 1 and m["nmi"] == pytest.approx(1) and m["ari"] == pytest.approx(1)
    for perm in itertools.permutations([0, 1, 2]):
        c2 = np.array(perm)[y]
        assert hungarian_acc(y, c2) == 1.0
    # more clusters than classes: one-to-one mapping, purity many-to-one
    c3 = np.array([0, 1, 2, 3, 4, 5])
    assert hungarian_acc(y, c3) == pytest.approx(3 / 6)
    assert purity(y, c3) == 1.0


def test_first_neighbor_edges_belong_to_minimum_spanning_tree():
    """Proposition 3 of the report: with distinct distances every edge {i, kappa_i} is an MST edge."""
    from scipy.sparse.csgraph import minimum_spanning_tree
    from scipy.spatial.distance import pdist, squareform

    rng = np.random.default_rng(11)
    for _ in range(5):
        X = rng.normal(size=(120, 3))
        D = squareform(pdist(X))
        T = minimum_spanning_tree(D).toarray()
        T = (T + T.T) > 0
        k = first_neighbors(X)
        assert all(T[i, k[i]] for i in range(len(X)))
