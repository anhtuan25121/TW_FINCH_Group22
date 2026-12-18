"""Plain FINCH baseline (Sarfraz, Sharma & Stiefelhagen, CVPR 2019).

Team-owned independent implementation reused from Group 22's earlier FINCH study
(written from the FINCH paper only; no author code). It is used ONLY as the
predecessor baseline for TW-FINCH and is re-tested in tests/test_finch_baseline.py.
Original module docstring follows.

Independent implementation of FINCH (Sarfraz, Sharma & Stiefelhagen, CVPR 2019).

Written from the paper text only (Eq. 1, Algorithm 1, Algorithm 2). No code from the
authors' repository was read or adapted. Conventions fixed in docs/SPEC.md:

* exact first neighbours, self excluded, ties broken by the smallest index;
* clusters are the connected components of the Eq. 1 graph, which equal the weakly
  connected components of the directed 1-NN graph i -> kappa_i;
* component ids are ordered by their smallest member index (deterministic);
* cluster means at every level are averages of the ORIGINAL samples
  (``mean_mode="sample"``); ``mean_mode="equal"`` (ablation) averages child centroids;
* recursion stops when a pass would return a single cluster (that pass is discarded)
  or when fewer than two clusters remain;
* requested-K mode (Algorithm 2) starts from the smallest partition with at least K
  clusters and performs one merge per step: the first-neighbour pair of cluster
  means with the minimum distance.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

__all__ = [
    "FINCHResult",
    "pairwise_distances_block",
    "first_neighbors",
    "eq1_adjacency_dense",
    "clusters_from_first_neighbors",
    "relabel_by_first_occurrence",
    "cluster_means",
    "finch",
    "refine_to_k",
]

_METRICS = ("euclidean", "cosine")


@dataclass
class FINCHResult:
    """Output of :func:`finch`.

    Attributes:
        labels: int array (n_samples, n_levels); column l is partition Gamma_{l+1}.
        n_clusters: number of clusters of each level (strictly decreasing).
        req_labels: labels for the requested number of clusters, or None.
        req_k: requested number of clusters, or None.
        req_source_level: 0-based level index that Algorithm 2 started from.
        config: metric and mean_mode used.
    """

    labels: np.ndarray
    n_clusters: List[int]
    req_labels: Optional[np.ndarray] = None
    req_k: Optional[int] = None
    req_source_level: Optional[int] = None
    config: dict = field(default_factory=dict)


def _validate(X: np.ndarray) -> np.ndarray:
    """Return X as a finite 2-D float64 array.

    Args:
        X: array-like of shape (n_samples, n_features).
    Returns:
        np.ndarray float64 copy-free view when possible.
    Raises:
        ValueError: on wrong rank, empty input or non-finite values.
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError("X must be 2-D (n_samples, n_features)")
    if X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError("X must have at least one sample and one feature")
    if not np.all(np.isfinite(X)):
        raise ValueError("X contains NaN or infinite values")
    return X


def _prepare(X: np.ndarray, metric: str):
    """Precompute per-row quantities for a metric.

    Args:
        X: float64 array (n, d).
        metric: "euclidean" or "cosine".
    Returns:
        (Y, sq): transformed rows and squared norms (None for cosine).
    """
    if metric == "euclidean":
        return X, np.einsum("ij,ij->i", X, X)
    if metric == "cosine":
        norms = np.linalg.norm(X, axis=1)
        safe = np.where(norms > 0, norms, 1.0)  # zero vector -> similarity 0 to all
        return X / safe[:, None], None
    raise ValueError(f"metric must be one of {_METRICS}")


def pairwise_distances_block(A: np.ndarray, B: np.ndarray, metric: str = "euclidean") -> np.ndarray:
    """Exact distance block between rows of A and rows of B.

    Args:
        A: array (m, d).
        B: array (n, d).
        metric: "euclidean" (L2) or "cosine" (1 - cosine similarity).
    Returns:
        array (m, n) of non-negative distances.
    """
    A = _validate(A)
    B = _validate(B)
    YA, sa = _prepare(A, metric)
    YB, sb = _prepare(B, metric)
    if metric == "euclidean":
        d2 = sa[:, None] + sb[None, :] - 2.0 * (YA @ YB.T)
        return np.sqrt(np.maximum(d2, 0.0))
    return np.maximum(1.0 - YA @ YB.T, 0.0)


def first_neighbors(
    X: np.ndarray,
    metric: str = "euclidean",
    chunk_size: Optional[int] = None,
    return_distance: bool = False,
    max_block_bytes: int = 256 * 2**20,
):
    """Exact first neighbour of every row, excluding the row itself.

    Distances are computed in row blocks so memory stays O(chunk_size * n).
    Ties are broken by the smallest column index (np.argmin semantics).
    For euclidean, squared distances are ranked (same order as distances).

    Args:
        X: array (n, d), n >= 2.
        metric: "euclidean" or "cosine".
        chunk_size: rows per block; derived from max_block_bytes when None.
        return_distance: also return the distance to the first neighbour.
        max_block_bytes: memory budget for one distance block.
    Returns:
        kappa (int64 array, n) or (kappa, dist) when return_distance.
    """
    X = _validate(X)
    n = X.shape[0]
    if n < 2:
        raise ValueError("first neighbours need at least two samples")
    Y, sq = _prepare(X, metric)
    if chunk_size is None:
        chunk_size = max(1, min(n, max_block_bytes // (8 * n)))
    kappa = np.empty(n, dtype=np.int64)
    dist = np.empty(n, dtype=np.float64)
    for start in range(0, n, chunk_size):
        stop = min(n, start + chunk_size)
        G = Y[start:stop] @ Y.T
        if metric == "euclidean":
            D = sq[start:stop, None] + sq[None, :] - 2.0 * G
            np.maximum(D, 0.0, out=D)
        else:
            D = 1.0 - G
            np.maximum(D, 0.0, out=D)
        rows = np.arange(stop - start)
        D[rows, rows + start] = np.inf  # exclude self
        idx = np.argmin(D, axis=1)
        kappa[start:stop] = idx
        dist[start:stop] = D[rows, idx]
    if metric == "euclidean":
        dist = np.sqrt(dist)
    return (kappa, dist) if return_distance else kappa


def eq1_adjacency_dense(kappa: np.ndarray) -> np.ndarray:
    """Literal Eq. 1 adjacency (O(n^2) memory; used for tests and illustration).

    A(i, j) = 1 iff j == kappa_i or kappa_j == i or kappa_i == kappa_j, for i != j.
    The diagonal is set to 0 (the paper's example matrix has a zero diagonal).

    Args:
        kappa: int array (n,) of first-neighbour indices.
    Returns:
        bool array (n, n), symmetric.
    """
    kappa = np.asarray(kappa, dtype=np.int64)
    n = kappa.shape[0]
    j = np.arange(n)
    A = (j[None, :] == kappa[:, None]) | (kappa[None, :] == j[:, None]) | (kappa[:, None] == kappa[None, :])
    np.fill_diagonal(A, False)
    return A


def relabel_by_first_occurrence(labels: np.ndarray) -> np.ndarray:
    """Renumber labels 0..c-1 in order of first appearance.

    Args:
        labels: int array (n,).
    Returns:
        int64 array (n,) with canonical ids.
    """
    labels = np.asarray(labels)
    _, first_idx, inverse = np.unique(labels, return_index=True, return_inverse=True)
    order = np.argsort(first_idx, kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(order.size)
    return rank[inverse].astype(np.int64)


def clusters_from_first_neighbors(kappa: np.ndarray) -> np.ndarray:
    """Connected components of the Eq. 1 graph using O(n) edges.

    Every Eq. 1 edge is implied by the 1-NN edges {i, kappa_i}: the first two
    conditions are those edges themselves and kappa_i == kappa_j joins i and j
    through their common neighbour. Hence the components are identical.

    Args:
        kappa: int array (n,).
    Returns:
        int64 labels (n,), ids ordered by smallest member index.
    """
    kappa = np.asarray(kappa, dtype=np.int64)
    n = kappa.shape[0]
    graph = coo_matrix((np.ones(n, dtype=np.int8), (np.arange(n), kappa)), shape=(n, n))
    _, labels = connected_components(graph, directed=True, connection="weak")
    return relabel_by_first_occurrence(labels)


def cluster_means(X: np.ndarray, labels: np.ndarray, n_clusters: Optional[int] = None) -> np.ndarray:
    """Mean of all rows of X inside each cluster (weights = membership counts).

    Args:
        X: array (n, d).
        labels: int array (n,) with values in [0, n_clusters).
        n_clusters: number of clusters; inferred when None.
    Returns:
        array (n_clusters, d).
    """
    labels = np.asarray(labels, dtype=np.int64)
    c = int(labels.max()) + 1 if n_clusters is None else int(n_clusters)
    sums = np.zeros((c, X.shape[1]), dtype=np.float64)
    np.add.at(sums, labels, X)
    counts = np.bincount(labels, minlength=c).astype(np.float64)
    return sums / counts[:, None]


def finch(
    X: np.ndarray,
    metric: str = "euclidean",
    mean_mode: str = "sample",
    n_clusters: Optional[int] = None,
    chunk_size: Optional[int] = None,
    max_levels: int = 64,
) -> FINCHResult:
    """Run FINCH Algorithm 1 and optionally Algorithm 2.

    Args:
        X: data (n_samples, n_features).
        metric: distance for first neighbours, "euclidean" or "cosine".
        mean_mode: "sample" (paper: mean of all original samples of a cluster) or
            "equal" (ablation: unweighted mean of the child cluster centroids).
        n_clusters: requested K for Algorithm 2, or None.
        chunk_size: block size for exact neighbour search.
        max_levels: safety cap; never reached because each pass at least halves
            the number of clusters.
    Returns:
        FINCHResult.
    Raises:
        ValueError: invalid inputs or unreachable K (K above the first partition).
    """
    if mean_mode not in ("sample", "equal"):
        raise ValueError("mean_mode must be 'sample' or 'equal'")
    if metric not in _METRICS:
        raise ValueError(f"metric must be one of {_METRICS}")
    X = _validate(X)
    n = X.shape[0]
    cfg = {"metric": metric, "mean_mode": mean_mode}
    if n == 1:
        labels = np.zeros((1, 1), dtype=np.int64)
        res = FINCHResult(labels, [1], config=cfg)
        if n_clusters is not None:
            if n_clusters != 1:
                raise ValueError("K unreachable: a single sample forms one cluster")
            res.req_labels, res.req_k, res.req_source_level = labels[:, 0].copy(), 1, 0
        return res

    kappa = first_neighbors(X, metric=metric, chunk_size=chunk_size)
    current = clusters_from_first_neighbors(kappa)
    levels = [current]
    counts = [int(current.max()) + 1]
    centroids = cluster_means(X, current, counts[-1])

    while counts[-1] >= 2 and len(levels) < max_levels:
        c = counts[-1]
        kappa_m = first_neighbors(centroids, metric=metric, chunk_size=chunk_size)
        merge = clusters_from_first_neighbors(kappa_m)  # labels of the c clusters
        c_new = int(merge.max()) + 1
        if c_new == 1:
            break  # Algorithm 1 line 10-11: a single cluster ends the recursion
        current = merge[current]
        if mean_mode == "sample":
            centroids = cluster_means(X, current, c_new)
        else:
            centroids = cluster_means(centroids, merge, c_new)
        levels.append(current)
        counts.append(c_new)
        assert c_new < c

    res = FINCHResult(np.stack(levels, axis=1), counts, config=cfg)
    if n_clusters is not None:
        res.req_labels, res.req_source_level = refine_to_k(X, res, n_clusters, metric=metric, mean_mode=mean_mode)
        res.req_k = int(n_clusters)
    return res


def refine_to_k(X: np.ndarray, result: FINCHResult, k: int, metric: str = "euclidean", mean_mode: str = "sample"):
    """Algorithm 2: reach exactly k clusters by one minimum-distance merge per step.

    Starts from the level with the smallest number of clusters that is >= k. At
    every step the cluster means are recomputed, each mean gets its first neighbour,
    and among the pairs (i, kappa_i) the one with the minimum distance is merged
    (ties: smallest (min(i,j), max(i,j))).

    Args:
        X: data used by :func:`finch`.
        result: FINCHResult from Algorithm 1.
        k: requested number of clusters, 1 <= k <= first-level count.
        metric: distance metric.
        mean_mode: centroid rule consistent with Algorithm 1 ("sample" or "equal").
    Returns:
        (labels, source_level_index).
    Raises:
        ValueError: when k is not reachable.
    """
    X = _validate(X)
    k = int(k)
    counts = result.n_clusters
    if k < 1 or k > counts[0]:
        raise ValueError(f"K={k} unreachable: must satisfy 1 <= K <= {counts[0]} (first partition)")
    candidates = [i for i, c in enumerate(counts) if c >= k]
    src = max(candidates, key=lambda i: -counts[i])  # smallest count >= k
    labels = result.labels[:, src].copy()
    c = counts[src]
    if mean_mode == "equal" and src > 0:
        # rebuild equal-weight centroids along the hierarchy
        cent = cluster_means(X, result.labels[:, 0], counts[0])
        for lv in range(1, src + 1):
            parent = np.zeros(counts[lv - 1], dtype=np.int64)
            parent[result.labels[:, lv - 1]] = result.labels[:, lv]
            cent = cluster_means(cent, parent, counts[lv])
    else:
        cent = cluster_means(X, labels, c)
    sizes = np.bincount(labels, minlength=c).astype(np.float64)
    while c > k:
        if c == 2:
            i, j = 0, 1
        else:
            kap, dist = first_neighbors(cent, metric=metric, return_distance=True)
            a = np.minimum(np.arange(c), kap)
            b = np.maximum(np.arange(c), kap)
            order = np.lexsort((b, a, dist))
            i, j = int(a[order[0]]), int(b[order[0]])
        # merge j into i, then compact ids j+1.. down by one
        if mean_mode == "sample":
            new_c = (cent[i] * sizes[i] + cent[j] * sizes[j]) / (sizes[i] + sizes[j])
        else:
            new_c = 0.5 * (cent[i] + cent[j])
        cent[i] = new_c
        sizes[i] += sizes[j]
        cent = np.delete(cent, j, axis=0)
        sizes = np.delete(sizes, j)
        labels[labels == j] = i
        labels[labels > j] -= 1
        c -= 1
    return relabel_by_first_occurrence(labels), src
