"""Independent 'direct' TW-FINCH oracle (recomputes every mean/W from the original frames at every step, no incremental state, no model helpers; shares only the BLAS kernel so float noise is identical)
versus src.model on small/adversarial inputs: duplicates, zero rows, exact ties, tiny n, alpha in {0,.5,1,2}.
Added after the freeze (documented in docs/FREEZE.md); it does not change any method code."""
import numpy as np
import pytest

from src.model import tw_finch, tw_finch_hierarchy

def _norm(v):
    n = np.linalg.norm(v)
    return v / n if n > 0 else np.zeros_like(v)


def _w_clusters(X, labels, c, n, alpha):
    t = np.arange(1, n + 1, dtype=float)
    M = np.stack([X[labels == i].mean(0) for i in range(c)])
    T = np.array([t[labels == i].mean() for i in range(c)])
    Mn = np.stack([_norm(m) for m in M])
    gf = np.maximum(1.0 - Mn @ Mn.T, 0.0)  # same BLAS kernel as the model, so noise-level values are bit-identical
    gt = np.abs(T[:, None] - T[None, :]) / n
    W = gf if alpha == 0 else gf * gt ** alpha
    W = W.copy()
    np.fill_diagonal(W, np.inf)
    return W


def _links(W):
    c = len(W)
    mn = W.min(1)
    L = {(min(i, j), max(i, j)) for i in range(c) for j in range(c) if i != j and W[i, j] == mn[i]}
    return L


def _relabel(lab):
    m, out = {}, []
    for x in lab:
        m.setdefault(x, len(m))
        out.append(m[x])
    return np.array(out)


def direct(X, k, alpha):
    X = np.asarray(X, float)
    n = len(X)
    labels = np.arange(n)
    levels = []
    c = n
    while c > 1:
        W = _w_clusters(X, labels, c, n, alpha)
        # components of symmetric 1-NN graph
        parent = list(range(c))

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a
        for i, j in _links(W):
            parent[find(i)] = find(j)
        roots = _relabel([find(i) for i in range(c)])
        new = roots[labels]
        cn = int(roots.max()) + 1
        if cn <= 1 and levels:  # P1 is always kept; later levels with one cluster are not added
            break
        levels.append((_relabel(new), cn))
        labels, c = _relabel(new), cn
    counts = [cn for _, cn in levels]
    elig = [i for i, cn in enumerate(counts) if cn >= k]
    if elig:
        s = min(elig, key=lambda i: counts[i])
        labels = levels[s][0].copy()
    else:
        labels = np.arange(n)
    c = int(labels.max()) + 1
    while c > k:
        W = _w_clusters(X, labels, c, n, alpha)
        best = min(((W[i, j], min(i, j), max(i, j)) for i, j in _links(W)))
        _, a, b = best
        labels = _relabel(np.where(labels == b, a, labels))
        c -= 1
    return _relabel(labels), counts


def _cases():
    rng = np.random.default_rng(7)
    out = []
    for n in (2, 3, 4, 5, 8, 13):
        out.append(("rand", rng.normal(size=(n, 3))))
    base = rng.normal(size=(5, 4))
    out.append(("dups", np.repeat(base, 3, axis=0)))          # exact duplicate frames -> exact ties
    out.append(("dups_tiled", np.tile(base, (3, 1))))
    out.append(("all_same", np.ones((9, 3))))
    out.append(("zero_row", np.vstack([np.zeros((1, 3)), rng.normal(size=(9, 3))])))
    out.append(("all_zero", np.zeros((6, 2))))
    out.append(("two_dirs", np.array([[1., 0.], [0., 1.]] * 6)))
    out.append(("nonneg", rng.random((20, 6))))
    out.append(("scaled_dups", np.vstack([base, 2 * base, 3 * base])))
    return out


@pytest.mark.parametrize("alpha", [0, 0.5, 1, 2])
@pytest.mark.parametrize("name,X", _cases(), ids=[c[0] + str(len(c[1])) for c in _cases()])
def test_model_matches_direct_oracle(name, X, alpha):
    n = len(X)
    parts, counts = tw_finch_hierarchy(X, alpha=alpha)
    for k in sorted({1, 2, 3, n // 2 or 1, n}):
        k = max(1, min(k, n))
        got = tw_finch(X, k, alpha=alpha).labels
        exp, ecounts = direct(X, k, alpha)
        assert counts == ecounts
        assert np.array_equal(got, exp), (name, alpha, k)
