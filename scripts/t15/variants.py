"""T15 evidence scripts (usage: python scripts/t15/<name>.py <project_root> <out_dir_with_outputs/>). Author code is only run as an unmodified black box via author_levels.py."""
"""Black-box hypothesis search: which W variant reproduces authors' level-1 partition on the 4 disputed cases? (hypotheses only)"""
import sys, json, subprocess, tempfile
from pathlib import Path
ROOT_SCRIPTS = Path(__file__).resolve().parent
import numpy as np, scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist
R = Path(sys.argv[1]); V = Path(sys.argv[2]); sys.path.insert(0, str(R))
from src.experiments import load_dataset, average_k, AUTHOR_DIR, AUTHOR_PY
def same(a, b): return len(set(zip(a.tolist(), b.tolist()))) == len(set(a.tolist())) == len(set(b.tolist()))
def lvl1(W, ties=True):
    n = len(W); W = W.copy(); np.fill_diagonal(W, np.inf); mn = W.min(1)
    r, c = np.nonzero(W == mn[:, None])
    G = sp.coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n)); G = G + G.T
    return connected_components(G, directed=False)[1]
out = {}
for ds, vid in [("Hollywood_extended", "0910.all"), ("gesture", "a3"), ("gesture", "b1"), ("gesture", "b3"), ("gesture", "a1")]:
    vids = load_dataset(ds); kt = average_k(vids); v = next(x for x in vids if x["video"] == vid); X = v["X"]; n = len(X)
    with tempfile.TemporaryDirectory() as d:
        inp, o = Path(d)/"in.npz", Path(d)/"o.npz"; np.savez(inp, X0=X, k=np.array([kt[v["activity"]]]))
        subprocess.run([str(AUTHOR_PY), "-X", "utf8", str(ROOT_SCRIPTS / "author_levels.py"), str(inp), str(o)], cwd=str(AUTHOR_DIR), capture_output=True, text=True)
        with np.load(o) as z: A = z["c0"][:, 0].copy()
    t = np.arange(n, dtype=float)[:, None]
    Dt = cdist(t, t, "cityblock")
    Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-300)
    gf = {"cosine": cdist(X, X, "cosine"), "euclid_raw": cdist(X, X), "sqeuclid_raw": cdist(X, X, "sqeuclidean"), "euclid_l2norm": cdist(Xn, Xn), "cityblock_raw": cdist(X, X, "cityblock")}
    res = {"author_k": int(A.max()+1)}
    for gn, G in gf.items():
        for alpha in (1.0,):
            for tn, T in [("t", Dt), ("t+1", Dt + 1), ("t_plus_eps", Dt + 1e-12)]:
                W = np.nan_to_num(G, nan=1.0) * (T / n) ** alpha
                lab = lvl1(W); res[f"{gn}|{tn}"] = [int(lab.max()+1), bool(same(lab, A))]
    out[f"{ds}/{vid}"] = res; print(ds, vid, {k: v for k, v in res.items() if k=='author_k' or v[1]}, flush=True)
(V/"outputs"/"T15_variants.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
