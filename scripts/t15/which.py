"""T15 evidence scripts (usage: python scripts/t15/<name>.py <project_root> <out_dir_with_outputs/>). Author code is only run as an unmodified black box via author_levels.py."""
import sys, subprocess, tempfile, json
from pathlib import Path
ROOT_SCRIPTS = Path(__file__).resolve().parent
import numpy as np
R = Path(sys.argv[1]); V = Path(sys.argv[2]); sys.path.insert(0, str(R))
from src.experiments import load_dataset, average_k, AUTHOR_DIR, AUTHOR_PY
from src import model as m
for ds, vid in [("Hollywood_extended", "0910.all"), ("gesture", "a1"), ("gesture", "a3")]:
    vids = load_dataset(ds); kt = average_k(vids); v = next(x for x in vids if x["video"] == vid); X = v["X"]; n = len(X)
    with tempfile.TemporaryDirectory() as d:
        inp, o = Path(d)/"in.npz", Path(d)/"o.npz"; np.savez(inp, X0=X, k=np.array([kt[v["activity"]]]))
        subprocess.run([str(AUTHOR_PY), "-X", "utf8", str(ROOT_SCRIPTS / "author_levels.py"), str(inp), str(o)], cwd=str(AUTHOR_DIR), capture_output=True, text=True)
        with np.load(o) as z: A = z["c0"][:, 0].copy()
    h = m.tw_finch_hierarchy(X); O = h.partitions[0] if hasattr(h, "partitions") else h[0][0]
    # contingency: author clusters split/merged relative to ours
    pairs = {}
    for a, o_ in zip(A.tolist(), O.tolist()): pairs.setdefault((a, o_), 0); pairs[(a, o_)] += 1
    a2o = {}; o2a = {}
    for (a, o_), c in pairs.items(): a2o.setdefault(a, []).append(o_); o2a.setdefault(o_, []).append(a)
    split = {o_: [(a, pairs[(a, o_)]) for a in al] for o_, al in o2a.items() if len(al) > 1}
    merge = {a: [(o_, pairs[(a, o_)]) for o_ in ol] for a, ol in a2o.items() if len(ol) > 1}
    print(ds, vid, "ours", O.max()+1, "author", A.max()+1, "ours clusters split by author:", len(split), "author clusters merging several ours:", len(merge))
    for o_, lst in list(split.items())[:3]:
        idx = np.nonzero(O == o_)[0]; print("  our cluster size", len(idx), "frames", idx[:8].tolist(), "->author parts", lst)
    for a, lst in list(merge.items())[:3]:
        idx = np.nonzero(A == a)[0]; print("  author cluster size", len(idx), "frames", idx[:8].tolist(), "-> our parts", lst)
