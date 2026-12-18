"""Black-box driver for the authors' UNMODIFIED TW-FINCH (pinned commit, isolated venv).

Run only through src.experiments.run_author, with cwd = tools/author_repo/TW-FINCH and
the interpreter tools/author_venv. Reads X_i and K from an .npz, calls the authors'
FINCH(X, req_clust=K, tw_finch=...) and writes the returned req_c labels. Nothing from
the authors' code is copied into this project's method.

Usage: python author_blackbox.py <in.npz> <out.npz> <tw:1|0>
"""
import sys

import numpy as np

sys.path.insert(0, ".")
from python.twfinch import FINCH  # noqa: E402  (authors' module, imported only in this process)

inp, out, tw = sys.argv[1], sys.argv[2], sys.argv[3] == "1"
z = np.load(inp)
ks = z["k"]
res = {}
for i, k in enumerate(ks):
    X = z[f"X{i}"]
    k = int(min(k, len(X)))
    _, _, req_c = FINCH(X, req_clust=k, verbose=False, tw_finch=tw)
    res[f"L{i}"] = np.asarray(req_c)
np.savez(out, **res)
