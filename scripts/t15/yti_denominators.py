"""T15 evidence scripts (usage: python scripts/t15/<name>.py <project_root> <out_dir_with_outputs/>). Author code is only run as an unmodified black box via author_levels.py."""
import json, sys, glob
from pathlib import Path
import numpy as np, pandas as pd
R = Path(sys.argv[1]); OUT = Path(sys.argv[2])
E = R / "data/raw/extracted/Action_Segmentation_Datasets/YTI"
feat = {p.stem for d in (E/"features").iterdir() for p in d.glob("*.txt")}
gt_all = {p.name for p in (E/"groundTruth").iterdir()}
gt = {n for n in gt_all if not n.endswith("_idt")}
idt = {n[:-4] for n in gt_all if n.endswith("_idt")}
acts = ["changing_tire","coffee","cpr","jump_car","repot"]
expected = {f"{a}_{i:04d}" for a in acts for i in range(1,31)}
res = {"features": len(feat), "gt_main": len(gt), "gt_idt": len(idt), "valid_pairs": len(feat & gt),
       "expected_30_per_activity": len(expected), "missing_features": sorted(expected-feat), "missing_gt": sorted(expected-gt),
       "extra_features": sorted(feat-expected), "per_activity_features": {a: sum(f.startswith(a) for f in feat) for a in acts}}
prot = {}
for p in ["A","B"]:
    for m in ["twfinch-avg","twfinch-author-avg","twfinch-gt","finch-avg","kmeans-avg-s42","equal_split-avg"]:
        f = R/f"results/T07_yti/T07-YTI-{p}-{m}.csv"
        if f.exists():
            d = pd.read_csv(f); prot[f"{p}/{m}"] = {"rows": len(d), "unique_videos": d.video.nunique(), "frames": int(d.n.sum()), "mof_frame_weighted": round(100*d.correct.sum()/d.n.sum(),2), "mof_macro": round(100*d.mof.mean(),2)}
res["protocol_denominators"] = prot
a = pd.read_csv(R/"results/T07_yti/T07-YTI-A-twfinch-avg.csv").set_index("video"); b = pd.read_csv(R/"results/T07_yti/T07-YTI-A-twfinch-author-avg.csv").set_index("video")
res["author_matched_ids_A"] = int(len(a.index.intersection(b.index)))
res["author_vs_ours_identical_correct_count_A"] = int((a.correct == b.loc[a.index].correct).sum())
# background removal stage
sys.path.insert(0, str(R))
from src.experiments import load_dataset, remove_background
vids = load_dataset("YTI"); kept = remove_background(vids)
bgn = sum((np.asarray(v["y"]).astype(str)=="-1").sum() for v in vids) if "y" in vids[0] else None
res["bg_removal"] = {"ratio": 0.75, "seed_rule": "default_rng(42 + video_index)", "videos_before": len(vids), "videos_after": len(kept),
                     "frames_before": int(sum(len(v["X"]) for v in vids)), "frames_after": int(sum(len(v["X"]) for v in kept))}
res["keys"] = list(vids[0].keys())
OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8"); print(json.dumps(res, indent=1, ensure_ascii=False)[:3500])
