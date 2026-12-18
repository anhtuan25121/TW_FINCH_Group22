"""T15 evidence scripts (usage: python scripts/t15/<name>.py <project_root> <out_dir_with_outputs/>). Author code is only run as an unmodified black box via author_levels.py."""
import sys, subprocess, tempfile, json
from pathlib import Path
ROOT_SCRIPTS = Path(__file__).resolve().parent
import numpy as np
R = Path(sys.argv[1]); V = Path(sys.argv[2]); sys.path.insert(0, str(R))
from src.experiments import load_dataset, average_k, AUTHOR_DIR, AUTHOR_PY
from src import model as m
def same(a, b): return len(set(zip(a.tolist(), b.tolist()))) == len(set(a.tolist())) == len(set(b.tolist()))
def author(X, k):
    with tempfile.TemporaryDirectory() as d:
        inp, o = Path(d)/"in.npz", Path(d)/"o.npz"; np.savez(inp, X0=X, k=np.array([k]))
        subprocess.run([str(AUTHOR_PY), "-X", "utf8", str(ROOT_SCRIPTS / "author_levels.py"), str(inp), str(o)], cwd=str(AUTHOR_DIR), capture_output=True, text=True)
        with np.load(o) as z: return z["c0"].copy(), z["req0"].copy()
out = {}
vids = load_dataset("gesture"); kt = average_k(vids)
for vid in ["a3", "b1", "b3"]:
    v = next(x for x in vids if x["video"] == vid); X = v["X"]; k = kt[v["activity"]]
    c1, r1 = author(X, k); c2, r2 = author(X, k)
    c32, r32 = author(X.astype(np.float32), k)
    n = len(X); idx = np.random.default_rng(0).permutation(n)
    res = {"author_repeat_identical_level1": bool(same(c1[:, 0], c2[:, 0])), "author_float32_equals_float64_level1": bool(same(c1[:, 0], c32[:, 0])) if c32.shape[1] else None,
           "author_level1_k_f64/f32": [int(c1[:, 0].max()+1), int(c32[:, 0].max()+1)],
           "ours_level1_k": int(m.tw_finch_hierarchy(X)[0][0].max()+1)}
    h32 = m.tw_finch_hierarchy(X.astype(np.float32))
    res["ours_float32_input_level1_k"] = int(h32[0][0].max()+1)
    res["ours_f32_level1_equals_author_f32"] = bool(same(h32[0][0], c32[:, 0]))
    out[vid] = res; print(vid, res, flush=True)
(V/"outputs"/"T15_author_det.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
