"""T15 evidence scripts (usage: python scripts/t15/<name>.py <project_root> <out_dir_with_outputs/>). Author code is only run as an unmodified black box via author_levels.py."""
import sys, json, subprocess, tempfile
from pathlib import Path
ROOT_SCRIPTS = Path(__file__).resolve().parent
import numpy as np
R = Path(sys.argv[1]); V = Path(sys.argv[2]); sys.path.insert(0, str(R))
from src.experiments import load_dataset, average_k, AUTHOR_DIR, AUTHOR_PY
from src import model as m
def same_partition(a, b):
    a = np.asarray(a); b = np.asarray(b)
    return len(a) == len(b) and len(set(zip(a.tolist(), b.tolist()))) == len(set(a.tolist())) == len(set(b.tolist()))
cases = [("Hollywood_extended", "0910.all"), ("gesture", "a3"), ("gesture", "b1"), ("gesture", "b3")]
out = {}
for ds, vid in cases:
    vids = load_dataset(ds); kt = average_k(vids)
    v = next(x for x in vids if x["video"] == vid); k = kt[v["activity"]]
    X = v["X"]
    with tempfile.TemporaryDirectory() as d:
        inp, o = Path(d)/"in.npz", Path(d)/"o.npz"
        np.savez(inp, X0=X, k=np.array([k]))
        r = subprocess.run([str(AUTHOR_PY), "-X", "utf8", str(ROOT_SCRIPTS / "author_levels.py"), str(inp), str(o)], cwd=str(AUTHOR_DIR), capture_output=True, text=True)
        if r.returncode: raise RuntimeError(r.stderr[-1500:])
        with np.load(o) as z: c, nc, req = z["c0"].copy(), z["nc0"].copy(), z["req0"].copy()
    res = m.tw_finch(X, k)
    h = m.tw_finch_hierarchy(X)
    ours = h.partitions if hasattr(h, "partitions") else h[0]
    info = {"n": len(X), "dim": X.shape[1], "dtype": str(X.dtype), "K": int(k), "zero_norm_frames": int((np.linalg.norm(X, axis=1) == 0).sum()),
            "author_levels_counts": [int(x) for x in nc], "author_c_shape": list(c.shape),
            "our_levels_counts": [int(len(set(p.tolist()))) for p in ours],
            "final_same_partition": bool(same_partition(res.labels, req)),
            "final_clusters_ours/author": [int(len(set(res.labels.tolist()))), int(len(set(req.tolist())))]}
    cols = c.shape[1] if c.ndim == 2 else 0
    lv = []
    for j in range(min(cols, len(ours))):
        lv.append({"level": j+1, "author_k": int(len(set(c[:, j].tolist()))), "our_k": int(len(set(ours[j].tolist()))), "same": bool(same_partition(c[:, j], ours[j]))})
    info["level_compare"] = lv
    # cluster-size multiset at first divergence + number of frames differing
    out[f"{ds}/{vid}"] = info
    print(ds, vid, json.dumps(info))
Path(V/"outputs"/"T15_divergence.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
