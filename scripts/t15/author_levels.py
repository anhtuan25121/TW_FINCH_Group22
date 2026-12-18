"""Black-box probe: saves the authors' full hierarchy (c, num_clust, req_c) for given inputs. Author code untouched."""
import sys, numpy as np
sys.path.insert(0, ".")
from python.twfinch import FINCH
inp, out = sys.argv[1], sys.argv[2]
z = np.load(inp); res = {}
for i, k in enumerate(z["k"]):
    X = z[f"X{i}"]; k = int(min(k, len(X)))
    c, nc, req = FINCH(X, req_clust=k, verbose=False, tw_finch=True)
    res[f"c{i}"] = np.asarray(c); res[f"nc{i}"] = np.asarray(nc); res[f"req{i}"] = np.asarray(req)
np.savez(out, **res)
