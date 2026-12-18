"""T15 evidence scripts (usage: python scripts/t15/<name>.py <project_root> <out_dir_with_outputs/>). Author code is only run as an unmodified black box via author_levels.py."""
"""Hypothesis test: does authors' level-1 partition equal the single-argmin (no tie linking) graph under our W?"""
import sys, json, subprocess, tempfile
from pathlib import Path
ROOT_SCRIPTS = Path(__file__).resolve().parent
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
R = Path(sys.argv[1]); V = Path(sys.argv[2]); sys.path.insert(0, str(R))
from src.experiments import load_dataset, average_k, AUTHOR_DIR, AUTHOR_PY
from src import model as m
def same(a, b):
    return len(set(zip(a.tolist(), b.tolist()))) == len(set(a.tolist())) == len(set(b.tolist()))
out = {}
for ds, vid in [("Hollywood_extended", "0910.all"), ("gesture", "a3"), ("gesture", "b1"), ("gesture", "b3")]:
    vids = load_dataset(ds); kt = average_k(vids); v = next(x for x in vids if x["video"] == vid); X = v["X"]; n = len(X)
    t = np.arange(n, dtype=float)
    W = m.tw_distance_dense(X, t, n); np.fill_diagonal(W, np.inf)
    mn = W.min(1); ties = int(((W == mn[:, None]).sum(1) > 1).sum())
    # tolerance-ties: within 1e-12 relative
    tol = int(((W <= mn[:, None] * (1 + 1e-12) + 1e-300).sum(1) > 1).sum())
    am = W.argmin(1)  # first index among equal minima
    am_last = n - 1 - W[:, ::-1].argmin(1)
    res = {"n": n, "rows_with_exact_ties": ties, "rows_with_ties_rel1e-12": tol}
    with tempfile.TemporaryDirectory() as d:
        inp, o = Path(d)/"in.npz", Path(d)/"o.npz"; np.savez(inp, X0=X, k=np.array([kt[v["activity"]]]))
        r = subprocess.run([str(AUTHOR_PY), "-X", "utf8", str(ROOT_SCRIPTS / "author_levels.py"), str(inp), str(o)], cwd=str(AUTHOR_DIR), capture_output=True, text=True)
        with np.load(o) as z: c = z["c0"].copy()
    A = c[:, 0]
    for name, idx in [("argmin_first", am), ("argmin_last", am_last)]:
        G = sp.coo_matrix((np.ones(n), (np.arange(n), idx)), shape=(n, n)); G = G + G.T
        _, lab = connected_components(G, directed=False)
        res[name] = {"clusters": int(lab.max() + 1), "equals_author_level1": bool(same(lab, A))}
    res["author_level1_clusters"] = int(A.max() + 1)
    # float32 variant of the features
    W32 = m.tw_distance_dense(X.astype(np.float32).astype(np.float64), t, n); np.fill_diagonal(W32, np.inf)
    G = sp.coo_matrix((np.ones(n), (np.arange(n), W32.argmin(1))), shape=(n, n)); G = G + G.T
    _, lab = connected_components(G, directed=False)
    res["float32_cast_argmin_first"] = {"clusters": int(lab.max()+1), "equals_author_level1": bool(same(lab, A))}
    out[f"{ds}/{vid}"] = res; print(ds, vid, res, flush=True)
(V/"outputs"/"T15_ties.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
