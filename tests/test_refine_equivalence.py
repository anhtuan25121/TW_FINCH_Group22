"""Post-freeze check: incremental Algorithm 2 equals the frozen recompute-everything loop."""
import numpy as np
import pytest

from src.model import (group_means, relabel_first_occurrence, tw_finch_hierarchy, tw_first_neighbor_graph,
                       tw_refine_to_k)


def frozen_refine(X, partitions, counts, k, alpha=1.0, block=1024):
    """Verbatim logic of the frozen src/model.py (hash ff4e5698...) refinement loop."""
    X = np.asarray(X, dtype=np.float64)
    n = X.shape[0]
    t = np.arange(1, n + 1, dtype=np.float64)
    eligible = [i for i, cnt in enumerate(counts) if cnt >= k]
    if eligible:
        src = min(eligible, key=lambda i: counts[i])
        labels, level = partitions[src].copy(), src + 1
    else:
        labels, level = np.arange(n, dtype=np.int64), 0
    c = int(labels.max()) + 1
    while c > k:
        M, TM = group_means(X, t, labels, c)
        r, cc, w = tw_first_neighbor_graph(M, TM, n, alpha, block)
        a, b = np.minimum(r, cc), np.maximum(r, cc)
        o = np.lexsort((b, a, w))[0]
        i, j = int(a[o]), int(b[o])
        labels[labels == j] = i
        labels = relabel_first_occurrence(labels)
        c -= 1
    return relabel_first_occurrence(labels), level


@pytest.mark.parametrize("seed", range(25))
@pytest.mark.parametrize("alpha", [0, 0.5, 1, 2])
def test_incremental_equals_frozen(seed, alpha):
    rng = np.random.default_rng(100 + seed)
    n = int(rng.integers(6, 120))
    X = rng.normal(size=(n, 5)) if seed % 2 else rng.random((n, 5))
    if seed % 5 == 0:
        X[0] = 0  # zero frame: under alpha=0 P1 collapses -> singleton fallback
    parts, counts = tw_finch_hierarchy(X, alpha=alpha)
    for k in sorted({1, 2, 3, 5, max(1, counts[0] // 2), counts[0], min(n, counts[0] + 3)}):
        new, lv, _ = tw_refine_to_k(X, parts, counts, k, alpha=alpha)
        old, lv0 = frozen_refine(X, parts, counts, k, alpha=alpha)
        assert lv == lv0 and np.array_equal(new, old)
