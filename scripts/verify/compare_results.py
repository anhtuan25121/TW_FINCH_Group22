"""Compare clean-run results with prior evidence. Usage: compare_results.py <old_results> <new_results> [subdir...]"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
old, new = Path(sys.argv[1]), Path(sys.argv[2]); subs = sys.argv[3:] or [p.name for p in new.iterdir() if p.is_dir()]
TIME = ("runtime", "sec", "time", "elapsed")
out = {"files": 0, "identical": 0, "drift": [], "missing_in_new": [], "extra_in_new": [], "json_diff": []}
for s in subs:
    for f in sorted((old / s).glob("*")):
        if f.suffix not in (".csv", ".json"): continue
        g = new / s / f.name
        if not g.exists(): out["missing_in_new"].append(f"{s}/{f.name}"); continue
        out["files"] += 1
        if f.suffix == ".csv":
            a, b = pd.read_csv(f), pd.read_csv(g)
            if list(a.columns) != list(b.columns) or len(a) != len(b):
                out["drift"].append({"file": f"{s}/{f.name}", "issue": "shape/columns differ"}); continue
            worst = 0.0; bad = []
            for c in a.columns:
                if any(t in c.lower() for t in TIME): continue
                if pd.api.types.is_numeric_dtype(a[c]) and not pd.api.types.is_bool_dtype(a[c]):
                    d = float(np.nanmax(np.abs(a[c].to_numpy(float) - b[c].to_numpy(float)))) if len(a) else 0.0
                    if d > 0: bad.append((c, d)); worst = max(worst, d)
                elif not a[c].astype(str).equals(b[c].astype(str)): bad.append((c, "text differs"))
            if bad: out["drift"].append({"file": f"{s}/{f.name}", "cols": bad[:6], "max_abs": worst})
            else: out["identical"] += 1
        else:
            def strip(o):
                if isinstance(o, dict): return {k: strip(v) for k, v in o.items() if not any(t in k.lower() for t in TIME)}
                if isinstance(o, list): return [strip(v) for v in o]
                return o
            a, b = strip(json.loads(f.read_text(encoding="utf-8"))), strip(json.loads(g.read_text(encoding="utf-8")))
            if a == b: out["identical"] += 1
            else: out["json_diff"].append(f"{s}/{f.name}")
    out["extra_in_new"] += [f"{s}/{g.name}" for g in sorted((new / s).glob("*")) if not (old / s / g.name).exists() and g.suffix in (".csv", ".json")]
print(json.dumps(out, indent=1, ensure_ascii=False))
