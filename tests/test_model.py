"""Tests for src/model.py (TW-FINCH) against hand examples and brute-force references."""
import itertools

import numpy as np
import pytest

from src.model import (
    components,
    group_means,
    l2_normalize,
    tw_distance_dense,
    tw_finch,
    tw_finch_hierarchy,
    tw_first_neighbor_graph,
    tw_refine_to_k,
)


# ----------------------------------------------------------------- brute-force reference
def bf_W(X, t, n_total, alpha=1.0):
    n = len(X)
    W = np.full((n, n), np.inf)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            ni, nj = np.linalg.norm(X[i]), np.linalg.norm(X[j])
            xi = X[i] / ni if ni > 0 else X[i] * 0
            xj = X[j] / nj if nj > 0 else X[j] * 0
            gf = max(1.0 - float(np.dot(xi, xj)), 0.0)
            gt = 1.0 if alpha == 0 else (abs(t[i] - t[j]) / n_total) ** alpha
            W[i, j] = gf * gt
    return W


def bf_components(W):
    n = len(W)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i in range(n):
        m = W[i].min()
        for j in range(n):
            if W[i, j] == m:
                parent[find(i)] = find(j)
    roots = [find(i) for i in range(n)]
    seen, out = {}, []
    for r in roots:
        seen.setdefault(r, len(seen))
        out.append(seen[r])
    return np.array(out)


def bf_hierarchy(X, alpha=1.0):
    n = len(X)
    t = np.arange(1, n + 1, dtype=float)
    lab = bf_components(bf_W(X, t, n, alpha))
    parts = [lab]
    while lab.max() + 1 >= 2:
        c = lab.max() + 1
        M = np.array([X[lab == k].mean(0) for k in range(c)])
        T = np.array([t[lab == k].mean() for k in range(c)])
        pm = bf_components(bf_W(M, T, n, alpha))
        if pm.max() == 0:
            break
        new = pm[lab]
        # relabel by first occurrence
        mp = {}
        lab = np.array([mp.setdefault(v, len(mp)) for v in new])
        parts.append(lab)
    return parts


def bf_refine(X, lab, k, alpha=1.0):
    n = len(X)
    t = np.arange(1, n + 1, dtype=float)
    lab = lab.copy()
    while lab.max() + 1 > k:
        c = lab.max() + 1
        M = np.array([X[lab == q].mean(0) for q in range(c)])
        T = np.array([t[lab == q].mean() for q in range(c)])
        W = bf_W(M, T, n, alpha)
        best = None
        for i in range(c):
            for j in range(c):
                if i != j and W[i, j] == W[i].min():
                    key = (W[i, j], min(i, j), max(i, j))
                    best = key if best is None or key < best else best
        _, i, j = best
        lab[lab == j] = i
        mp = {}
        lab = np.array([mp.setdefault(v, len(mp)) for v in lab])
    return lab


def same_partition(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return len(set(zip(a, b))) == len(set(a)) == len(set(b))


# ----------------------------------------------------------------- hand examples
def test_hand_example_eq1_to_eq4():
    # 4 frames; frames 0,1 point along e1, frames 2,3 along e2.
    X = np.array([[1.0, 0], [2.0, 0], [0, 1.0], [0, 3.0]])
    W = tw_distance_dense(X, np.arange(1, 5), 4)
    # G_f(0,1)=0 -> W=0 ; G_f(0,2)=1, G_t=2/4 -> 0.5 ; G_f(1,2)=1, G_t=1/4 -> 0.25
    assert W[0, 1] == 0 and W[0, 2] == pytest.approx(0.5) and W[1, 2] == pytest.approx(0.25)
    assert np.all(np.diag(W) == 1.0)
    parts, counts = tw_finch_hierarchy(X)
    assert counts == [2]  # {0,1},{2,3}; next level would be one cluster -> not added
    assert list(parts[0]) == [0, 0, 1, 1]


def test_temporal_weighting_links_temporally_close_frames():
    # frame 0 and 2 identical, frame 1 nearly identical but adjacent: time decides
    X = np.array([[1.0, 0.0], [1.0, 0.05], [1.0, 0.0], [0.0, 1.0], [0.05, 1.0]])
    r, c, _ = tw_first_neighbor_graph(X, np.arange(1, 6.0), 5)
    nn = {int(a): int(b) for a, b in zip(r, c)}
    assert nn[0] == 2  # W(0,2)=0 exact (G_f=0) beats W(0,1)>0
    # with alpha=0 same; a pure-time link appears when appearance is equal
    Xc = np.tile([1.0, 0.0], (4, 1))  # exactly unit vectors -> G_f == 0 exactly
    r, c, _ = tw_first_neighbor_graph(Xc, np.arange(1, 5.0), 4)
    assert len(r) == 4 * 3  # all W = 0 -> all exact ties linked
    # ones/sqrt(2) is not exact in float64: tiny G_f > 0, so time breaks the tie
    r, c, _ = tw_first_neighbor_graph(np.ones((4, 2)), np.arange(1, 5.0), 4)
    assert all(abs(a - b) == 1 for a, b in zip(r, c))


# ----------------------------------------------------------------- brute force agreement
@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("alpha", [0, 0.5, 1, 2])
def test_hierarchy_matches_bruteforce(seed, alpha):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(5, 40))
    X = rng.normal(size=(n, 3))  # signed features: G_f in [0,2]
    parts, counts = tw_finch_hierarchy(X, alpha=alpha, block=7)
    ref = bf_hierarchy(X, alpha)
    assert len(parts) == len(ref)
    for a, b in zip(parts, ref):
        assert np.array_equal(a, b)
    for k in range(1, n + 1):
        lab, lvl, merges = tw_refine_to_k(X, parts, counts, k, alpha=alpha, block=5)
        assert lab.max() + 1 == k
        elig = [c for c in counts if c >= k]
        start = parts[counts.index(min(elig))] if elig else np.arange(n)
        assert np.array_equal(lab, bf_refine(X, start, k, alpha))
        assert lvl == (counts.index(min(elig)) + 1 if elig else 0)
        if k > 3:
            break_after = True  # keep runtime small



def test_dense_equals_blocked_graph():
    rng = np.random.default_rng(3)
    X = rng.random((257, 16))
    t = np.arange(1, 258.0)
    ref = None
    for b in (1, 13, 64, 257, 4096):
        r, c, w = tw_first_neighbor_graph(X, t, 257, block=b)
        cur = sorted(zip(r.tolist(), c.tolist()))
        ref = ref or cur
        assert cur == ref
    W = tw_distance_dense(X, t, 257)
    np.fill_diagonal(W, np.inf)
    dense = sorted((i, j) for i in range(257) for j in np.nonzero(W[i] == W[i].min())[0])
    assert dense == ref


# ----------------------------------------------------------------- edge cases
def test_singleton_and_two_frames():
    res = tw_finch(np.array([[1.0, 2.0]]), k=1)
    assert res.n_clusters == [1] and list(res.labels) == [0]
    res = tw_finch(np.array([[1.0, 0], [0, 1.0]]), k=2)
    assert res.n_clusters == [1]  # two frames always link each other
    assert res.source_level == 0 and list(res.labels) == [0, 1]
    with pytest.raises(ValueError):
        tw_finch(np.array([[1.0, 2.0]]), k=2)


@pytest.mark.parametrize("k", [0, -1, 11, 2.5, True])
def test_invalid_k(k):
    X = np.random.default_rng(0).random((10, 3))
    with pytest.raises(ValueError):
        tw_finch(X, k=k)


def test_invalid_input():
    with pytest.raises(ValueError):
        tw_finch(np.array([[np.nan, 1.0], [1.0, 1.0]]))
    with pytest.raises(ValueError):
        tw_finch(np.zeros((0, 3)))


def test_constant_and_zero_features():
    X = np.zeros((6, 4))
    parts, counts = tw_finch_hierarchy(X)
    # zero vectors: G_f = 1 everywhere off-diagonal -> nearest in time are neighbours
    assert counts[0] < 6
    lab = tw_finch(X, k=2).labels
    assert lab.max() == 1
    Xc = np.tile([0.0, 2.0, 0.0, 0.0], (6, 1))
    assert tw_finch_hierarchy(Xc)[1] == [1]
    assert list(tw_finch(Xc, k=3).labels) != []
    assert tw_finch(Xc, k=3).source_level == 0


def test_l2_normalize_zero_rows():
    Z = l2_normalize(np.array([[0.0, 0.0], [3.0, 4.0]]))
    assert np.allclose(Z, [[0, 0], [0.6, 0.8]])


def test_duplicates_and_disconnected_components():
    # two far-apart blocks of exact duplicates -> components equal blocks
    X = np.vstack([np.tile([1.0, 0, 0], (5, 1)), np.tile([0, 1.0, 0], (4, 1)), np.tile([0, 0, 1.0], (3, 1))])
    parts, counts = tw_finch_hierarchy(X)
    assert counts[0] == 3
    assert list(parts[0]) == [0] * 5 + [1] * 4 + [2] * 3


def test_equal_timestamps_at_upper_level_give_zero_W():
    # interleaved clusters can have identical mean time -> W = 0 links them
    from src.model import tw_distance_block
    Xn = l2_normalize(np.array([[1.0, 0.0], [0.0, 1.0]]))
    W = tw_distance_block(Xn, np.array([5.0, 5.0]), Xn, np.array([5.0, 5.0]), 10)
    assert W[0, 1] == 0.0


def test_nested_partitions_and_termination():
    rng = np.random.default_rng(1)
    X = np.vstack([rng.normal(m, 0.1, size=(40, 5)) for m in (0, 3, -3, 6)])
    parts, counts = tw_finch_hierarchy(X)
    assert all(a > b for a, b in zip(counts, counts[1:]))
    assert all(c >= 2 for c in counts) or counts == [1]
    for fine, coarse in zip(parts, parts[1:]):
        for c in np.unique(fine):
            assert len(np.unique(coarse[fine == c])) == 1
    assert len(parts) <= int(np.ceil(np.log2(len(X)))) + 1


def test_group_means_use_original_frames_with_unequal_sizes():
    X = np.array([[0.0], [2.0], [4.0], [10.0]])
    M, T = group_means(X, np.arange(1, 5.0), np.array([0, 0, 0, 1]), 2)
    assert M[0, 0] == pytest.approx(2.0) and T[0] == pytest.approx(2.0) and T[1] == 4.0


def test_non_contiguous_cluster_allowed():
    # A A B B A A with strong appearance: TW-FINCH may group non-adjacent frames
    a, b = [1.0, 0.0], [0.0, 1.0]
    X = np.array([a, a, b, b, a, a])
    lab = tw_finch(X, k=2).labels
    assert lab[0] == lab[5] and lab[2] != lab[0]


def test_refine_merges_minimum_W_pair_first():
    # three clusters; middle and last are closest in W
    X = np.array([[1.0, 0.0]] * 3 + [[0.0, 1.0]] * 3 + [[0.1, 1.0]] * 3)
    parts = [np.array([0] * 3 + [1] * 3 + [2] * 3)]
    lab, lvl, m = tw_refine_to_k(X, parts, [3], 2)
    assert list(lab) == [0] * 3 + [1] * 6 and lvl == 1 and m == 1


def test_permutation_of_features_invariance():
    # permuting feature dimensions leaves W unchanged
    rng = np.random.default_rng(5)
    X = rng.random((50, 6))
    a = tw_finch(X, k=4).labels
    b = tw_finch(X[:, rng.permutation(6)], k=4).labels
    assert np.array_equal(a, b)


def test_scale_invariance_of_features():
    rng = np.random.default_rng(6)
    X = rng.random((60, 4))
    assert np.array_equal(tw_finch(X, k=3).labels, tw_finch(X * 7.5, k=3).labels)
