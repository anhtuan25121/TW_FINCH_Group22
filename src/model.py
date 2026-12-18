"""Independent implementation of TW-FINCH (Sarfraz et al., CVPR 2021).

Written from the paper alone (Eq. 1-4, Algorithm 1, Algorithm 2) and docs/SPEC.md.
No author code was read, copied or imported.

Conventions (see docs/SPEC.md):
* appearance distance G_f = 1 - <x_i, x_j> on L2-normalised rows (zero rows stay zero);
* temporal distance G_t = |t_i - t_j| / N, N = number of original frames;
* W = G_f * G_t**alpha (alpha=1 is the paper; alpha=0 means a unit temporal factor);
* self links are excluded explicitly; all exact minima of a row are linked (Eq. 4);
* links are symmetrised and clusters are connected components;
* each hierarchy level recomputes feature/time means from the ORIGINAL frames;
* a level with a single cluster stops the recursion and is not added;
* Algorithm 2 refines the smallest level with >= K clusters (level 0 = singletons if
  none qualifies) by one minimum-W 1-NN merge per step, recomputing means each step.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

__all__ = [
    "TWFinchResult",
    "l2_normalize",
    "tw_distance_block",
    "tw_distance_dense",
    "tw_first_neighbor_graph",
    "components",
    "group_means",
    "tw_finch_hierarchy",
    "tw_refine_to_k",
    "tw_finch",
]


@dataclass
class TWFinchResult:
    """Output of :func:`tw_finch`.

    Attributes:
        partitions: list of label vectors (length N each), finest first (P1, P2, ...).
        n_clusters: number of clusters of each partition.
        labels: final labels with exactly K clusters (None if K not requested).
        k: requested K.
        source_level: index of the partition refined by Algorithm 2 (1-based, as P_i);
            0 means the singleton partition (no eligible level).
        n_merges: number of Algorithm-2 merges.
        config: settings used.
    """

    partitions: List[np.ndarray]
    n_clusters: List[int]
    labels: Optional[np.ndarray] = None
    k: Optional[int] = None
    source_level: Optional[int] = None
    n_merges: int = 0
    config: dict = field(default_factory=dict)


def _validate(X) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] < 1:
        raise ValueError("X must be a non-empty 2-D array (n_frames, n_features)")
    if not np.all(np.isfinite(X)):
        raise ValueError("X contains NaN or inf")
    return X


def l2_normalize(X: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalisation; zero-norm rows are kept as zero vectors.

    Args:
        X: array (n, d).
    Returns:
        normalised copy (n, d).
    """
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    out = np.zeros_like(X, dtype=np.float64)
    nz = norms[:, 0] > 0
    out[nz] = X[nz] / norms[nz]
    return out


def tw_distance_block(Xn_rows, t_rows, Xn, t, n_total: float, alpha: float = 1.0) -> np.ndarray:
    """Temporally weighted distance W for a block of rows against all nodes.

    Args:
        Xn_rows: normalised features of the block (b, d).
        t_rows: time stamps of the block (b,).
        Xn: normalised features of all nodes (n, d).
        t: time stamps of all nodes (n,).
        n_total: temporal normaliser N (number of original frames).
        alpha: temporal exponent.
    Returns:
        W block (b, n); the diagonal is NOT masked here.
    """
    gf = 1.0 - Xn_rows @ Xn.T
    np.maximum(gf, 0.0, out=gf)  # remove tiny negative round-off only
    if alpha == 0:
        return gf
    gt = np.abs(t_rows[:, None] - t[None, :]) / float(n_total)
    if alpha != 1:
        gt = gt ** alpha
    return gf * gt


def tw_distance_dense(X, t, n_total: float, alpha: float = 1.0) -> np.ndarray:
    """Full W matrix with Eq.1-2 diagonal value 1 (reference implementation for tests).

    Args:
        X: raw features (n, d).
        t: time stamps (n,).
        n_total: temporal normaliser.
        alpha: temporal exponent.
    Returns:
        W (n, n).
    """
    Xn = l2_normalize(_validate(X))
    t = np.asarray(t, dtype=np.float64)
    W = tw_distance_block(Xn, t, Xn, t, n_total, alpha)
    np.fill_diagonal(W, 1.0)
    return W


def tw_first_neighbor_graph(X, t, n_total: float, alpha: float = 1.0, block: int = 1024):
    """Eq. 4: symmetric 1-NN graph under W (self excluded, all exact ties linked).

    Args:
        X: raw features (n, d), n >= 2.
        t: time stamps (n,).
        n_total: temporal normaliser.
        alpha: temporal exponent.
        block: rows per block (bounds memory to block*n floats).
    Returns:
        (rows, cols, wvals): directed 1-NN edges i->j and their W values.
    """
    Xn = l2_normalize(X)
    t = np.asarray(t, dtype=np.float64)
    n = Xn.shape[0]
    rows, cols, vals = [], [], []
    for s in range(0, n, block):
        e = min(n, s + block)
        Wb = tw_distance_block(Xn[s:e], t[s:e], Xn, t, n_total, alpha)
        Wb[np.arange(e - s), np.arange(s, e)] = np.inf  # exclude self
        mn = Wb.min(axis=1)
        r, c = np.nonzero(Wb == mn[:, None])
        rows.append(r + s)
        cols.append(c)
        vals.append(Wb[r, c])
    return np.concatenate(rows), np.concatenate(cols), np.concatenate(vals)


def components(rows, cols, n: int) -> np.ndarray:
    """Connected components of the symmetrised graph, ids ordered by smallest member.

    Args:
        rows, cols: edge endpoints.
        n: number of nodes.
    Returns:
        labels (n,) in 0..c-1.
    """
    A = coo_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n, n)).tocsr()
    _, lab = connected_components(A, directed=True, connection="weak")
    return relabel_first_occurrence(lab)


def relabel_first_occurrence(labels) -> np.ndarray:
    """Map labels to 0..c-1 in order of first appearance.

    Args:
        labels: integer array.
    Returns:
        relabelled array.
    """
    labels = np.asarray(labels)
    _, first, inv = np.unique(labels, return_index=True, return_inverse=True)
    order = np.argsort(np.argsort(first))
    return order[inv].astype(np.int64)


def group_means(X, t, labels, c: int):
    """Mean features and mean time stamps of each cluster from the original frames.

    Args:
        X: raw features (N, d).
        t: original time stamps (N,).
        labels: cluster ids (N,) in 0..c-1.
        c: number of clusters.
    Returns:
        (M (c, d), TM (c,)).
    """
    cnt = np.bincount(labels, minlength=c).astype(np.float64)
    M = np.zeros((c, X.shape[1]))
    np.add.at(M, labels, X)
    TM = np.bincount(labels, weights=t, minlength=c)
    return M / cnt[:, None], TM / cnt


def tw_finch_hierarchy(X, alpha: float = 1.0, block: int = 1024, max_levels: int = 64):
    """Algorithm 1: hierarchy of partitions (finest first).

    Args:
        X: raw frame features (N, d) in temporal order.
        alpha: temporal exponent of W.
        block: row block size.
        max_levels: safety cap (never binding: counts at least halve).
    Returns:
        (partitions, counts).
    """
    X = _validate(X)
    n = X.shape[0]
    t = np.arange(1, n + 1, dtype=np.float64)
    if n == 1:
        return [np.zeros(1, dtype=np.int64)], [1]
    r, c, _ = tw_first_neighbor_graph(X, t, n, alpha, block)
    cur = components(r, c, n)
    parts, counts = [cur], [int(cur.max()) + 1]
    while counts[-1] >= 2 and len(parts) < max_levels:
        k = counts[-1]
        M, TM = group_means(X, t, cur, k)
        r, c, _ = tw_first_neighbor_graph(M, TM, n, alpha, block)
        pm = components(r, c, k)
        k_new = int(pm.max()) + 1
        if k_new == 1:
            break
        assert k_new < k
        cur = relabel_first_occurrence(pm[cur])
        parts.append(cur)
        counts.append(k_new)
    return parts, counts


def tw_refine_to_k(X, partitions, counts, k: int, alpha: float = 1.0, block: int = 1024):
    """Algorithm 2: merge one minimum-W linked pair per step until K clusters remain.

    Args:
        X: raw frame features (N, d).
        partitions, counts: output of :func:`tw_finch_hierarchy`.
        k: requested number of clusters (1 <= k <= N).
        alpha: temporal exponent.
        block: row block size.
    Returns:
        (labels, source_level, n_merges).
    Raises:
        ValueError: invalid k.
    """
    X = _validate(X)
    n = X.shape[0]
    if isinstance(k, bool) or int(k) != k or not 1 <= int(k) <= n:
        raise ValueError(f"K must be an integer in [1, {n}], got {k}")
    k = int(k)
    t = np.arange(1, n + 1, dtype=np.float64)
    eligible = [i for i, cnt in enumerate(counts) if cnt >= k]
    if eligible:
        src = min(eligible, key=lambda i: counts[i])
        labels = partitions[src].copy()
        level = src + 1
    else:
        labels = np.arange(n, dtype=np.int64)
        level = 0
    labels = relabel_first_occurrence(labels)
    c = int(labels.max()) + 1
    merges = 0
    if c <= k:
        return labels, level, merges
    # Incremental form (post-freeze performance change, docs/FREEZE.md): the c x c matrix W
    # between cluster means is kept and only the merged cluster's row/column is recomputed
    # (its mean is recomputed from the original frames). The pair chosen per step is the
    # minimum-W 1-NN link with ties broken by the smallest (min(i,j), max(i,j)), exactly as
    # in the frozen version: the global minimum of W off the diagonal is always a 1-NN link.
    M, TM = group_means(X, t, labels, c)
    Mn = l2_normalize(M)
    D = np.empty((c, c))
    for s in range(0, c, block):
        e = min(c, s + block)
        D[s:e] = tw_distance_block(Mn[s:e], TM[s:e], Mn, TM, n, alpha)
    np.fill_diagonal(D, np.inf)
    members = [list(np.nonzero(labels == q)[0]) for q in range(c)]
    while c > k:
        mn = D.min()
        rr, cc = np.nonzero(D == mn)
        a, b = np.minimum(rr, cc), np.maximum(rr, cc)
        o = np.lexsort((b, a))[0]
        i, j = int(a[o]), int(b[o])
        members[i] = sorted(members[i] + members[j])
        del members[j]
        D = np.delete(np.delete(D, j, axis=0), j, axis=1)
        Mn = np.delete(Mn, j, axis=0)
        TM = np.delete(TM, j)
        idx = np.asarray(members[i])
        mi = X[idx].mean(axis=0, keepdims=True)
        TM[i] = t[idx].mean()
        Mn[i] = l2_normalize(mi)[0]
        D[i, :] = tw_distance_block(Mn[i:i + 1], TM[i:i + 1], Mn, TM, n, alpha)[0]
        D[:, i] = tw_distance_block(Mn, TM, Mn[i:i + 1], TM[i:i + 1], n, alpha)[:, 0]
        D[i, i] = np.inf
        c -= 1
        merges += 1
    out = np.empty(n, dtype=np.int64)
    for q, mem in enumerate(members):
        out[mem] = q
    return relabel_first_occurrence(out), level, merges


def tw_finch(X, k: Optional[int] = None, alpha: float = 1.0, block: int = 1024) -> TWFinchResult:
    """Run TW-FINCH on one video.

    Args:
        X: raw frame features (N, d) in temporal order.
        k: requested number of actions, or None for the hierarchy only.
        alpha: temporal exponent (1 = paper).
        block: row block size for memory-bounded distance computation.
    Returns:
        TWFinchResult.
    """
    parts, counts = tw_finch_hierarchy(X, alpha, block)
    res = TWFinchResult(parts, counts, config={"alpha": alpha, "block": block})
    if k is not None:
        res.labels, res.source_level, res.n_merges = tw_refine_to_k(X, parts, counts, k, alpha, block)
        res.k = int(k)
    return res
