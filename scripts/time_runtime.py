"""Clean-machine runtime measurement (run with nothing else running): results/runtime.json.

Per-video wall time of TW-FINCH, FINCH and K-Means (n_init=10, seed 42) on the first 150
HE videos, all YTI videos (protocol B, full length) and the Gesture sequences; one warm-up
call, then 3 repeats per video, median reported.
"""
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.experiments import average_k, load_dataset, predict  # noqa: E402
from src.utils import env_info, save_json  # noqa: E402

out = {"env": env_info(), "note": "median of 3 repeats per video, idle machine, single process", "rows": []}
for name, n in (("Hollywood_extended", 150), ("YTI", 149), ("gesture", 7)):
    V = load_dataset(name)[:n]
    kt = average_k(V) if name != "gesture" else {"": 5}
    for m in ("equal_split", "kmeans", "finch", "twfinch"):
        predict(m, V[0]["X"], kt.get(V[0]["activity"], 5))
        per, fr = [], 0
        for v in V:
            k = 5 if name == "gesture" else kt[v["activity"]]
            ts = []
            for _ in range(3):
                t0 = time.perf_counter(); predict(m, v["X"], k, 42); ts.append(time.perf_counter() - t0)
            per.append(statistics.median(ts)); fr += len(v["X"])
        out["rows"].append({"dataset": name, "method": m, "videos": len(V), "frames": fr,
                            "mean_s_per_video": sum(per) / len(per), "total_s": sum(per)})
        print(out["rows"][-1], flush=True)
save_json(out, ROOT / "results" / "runtime.json")
