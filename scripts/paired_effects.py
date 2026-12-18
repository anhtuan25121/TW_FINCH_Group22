"""T15/T17: paired per-video effects between configurations evaluated on the SAME videos.

Usage: python scripts/paired_effects.py [<root>]   (default: project root)
Reads <root>/results/**.csv (per-video rows written by the notebooks), writes
<root>/results/T08C_paired_effects/{paired_effects.csv,paired_effects.json}.
Per comparison: n videos, mean per-video difference (percentage points), 95% bootstrap CI
(10000 resamples, seed 0), Wilcoxon signed-rank p (two-sided, zero differences dropped), W/L/T, Cohen's d_z,
frame-weighted difference, and whether the 95% CI lies inside an *illustrative* +-1 pp equivalence margin.
A non-significant p is NOT evidence of equivalence; the CI/margin column is the (only) equivalence-oriented output.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
R = ROOT / "results"
MARGIN = 1.0


def load(path):
    d = pd.read_csv(path)
    return d.set_index("video")


def pair(a, b, name_a, name_b, dataset, metric="mof"):
    ix = a.index.intersection(b.index)
    x, y = a.loc[ix, metric].to_numpy() * 100, b.loc[ix, metric].to_numpy() * 100
    d = x - y
    rng = np.random.default_rng(0)
    bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    nz = d[d != 0]
    p = float(wilcoxon(nz).pvalue) if len(nz) > 0 else float("nan")
    sd = d.std(ddof=1)
    fw = None
    if metric == "mof" and "correct" in a and "n" in a:
        fw = float(100 * (a.loc[ix, "correct"].sum() - b.loc[ix, "correct"].sum()) / a.loc[ix, "n"].sum())
    return {"dataset": dataset, "metric": metric, "A": name_a, "B": name_b, "n_videos": int(len(ix)),
            "mean_A": round(float(x.mean()), 3), "mean_B": round(float(y.mean()), 3), "mean_diff_pp": round(float(d.mean()), 3),
            "ci95_lo": round(float(lo), 3), "ci95_hi": round(float(hi), 3), "wilcoxon_p": p,
            "wins": int((d > 0).sum()), "losses": int((d < 0).sum()), "ties": int((d == 0).sum()),
            "cohen_dz": round(float(d.mean() / sd), 3) if sd > 0 else float("nan"), "frame_weighted_diff_pp": None if fw is None else round(fw, 3),
            "ci_inside_pm1pp": bool(lo > -MARGIN and hi < MARGIN)}


def f(sub, name):
    p = R / sub / f"{name}.csv"
    return load(p) if p.exists() else None


rows = []
sets = {
    "HE": [("T06_hollywood", "T06-HE-{}")], "YTI-A": [("T07_yti", "T07-YTI-A-{}")], "YTI-B": [("T07_yti", "T07-YTI-B-{}")],
    "Gesture": [("T09_gesture", "T09-GES-{}")]}
for ds, [(sub, tpl)] in sets.items():
    tw, fi = f(sub, tpl.format("twfinch-avg")), f(sub, tpl.format("finch-avg"))
    gt, au = f(sub, tpl.format("twfinch-gt")), f(sub, tpl.format("twfinch-author-avg"))
    for m in ("mof", "iou", "nmi", "ari"):
        if tw is not None and fi is not None:
            rows.append(pair(tw, fi, "TW-FINCH (avg K)", "FINCH (avg K)", ds, m))
    if tw is not None and gt is not None:
        rows.append(pair(gt, tw, "TW-FINCH (K=gt)", "TW-FINCH (avg K)", ds))
    if tw is not None and au is not None:
        rows.append(pair(tw, au, "TW-FINCH ours", "TW-FINCH author code", ds))
    if ds == "HE" and tw is not None:
        for nlab, grp in tw.assign(_g=tw.n_gt).groupby("n_gt"):
            if fi is not None and len(grp) >= 20:
                rows.append(pair(tw.loc[grp.index], fi.loc[grp.index], f"TW-FINCH (GT labels={nlab})", "FINCH", ds))
for ds, tpl in {"HE": "T08-HE-{}", "YTI-A": "T08-YTI-A-{}"}.items():
    base = f("T08_ablation", tpl.format("twfinch-avg-a1"))
    for a in ("a0", "a0.5", "a2"):
        o = f("T08_ablation", tpl.format(f"twfinch-avg-{a}"))
        if base is not None and o is not None:
            rows.append(pair(o, base, f"alpha={a[1:]}", "alpha=1 (paper)", ds))
    fi = f("T08_ablation", tpl.format("finch-avg"))
    if base is not None and fi is not None:
        rows.append(pair(base, fi, "alpha=1 (paper)", "FINCH", ds))
out = R / "T08C_paired_effects"
out.mkdir(parents=True, exist_ok=True)
df = pd.DataFrame(rows)
df.to_csv(out / "paired_effects.csv", index=False)
(out / "paired_effects.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
pd.set_option("display.width", 250, "display.max_columns", 30)
print(df[["dataset", "metric", "A", "B", "n_videos", "mean_diff_pp", "ci95_lo", "ci95_hi", "wilcoxon_p", "wins", "losses", "ties", "ci_inside_pm1pp"]].to_string())
