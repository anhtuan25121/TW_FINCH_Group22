"""Experiment runner shared by the marimo notebooks (per-video evaluation, docs/SPEC.md)."""
from __future__ import annotations

import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from src.metrics import aggregate, video_metrics
from src.utils import (ROOT, equal_split, round_half_up, run_finch, run_kmeans, run_twfinch, timer)

PROC = ROOT / "data" / "processed"
AUTHOR_DIR = ROOT / "tools" / "author_c6cf7b6" / "TW-FINCH"  # pinned c6cf7b6; HEAD aed08bc raises NameError
AUTHOR_PY = ROOT / "tools" / "author_venv" / "Scripts" / "python.exe"


def load_dataset(name: str) -> List[Dict]:
    """Load a cached dataset (data/processed/<name>.npz).

    Args:
        name: Hollywood_extended, YTI or gesture.
    Returns:
        list of {"video", "activity", "X", "y"} in sorted video order.
    """
    from src.data import browser_dataset, ensure_dataset  # downloads + verifies + caches on first use

    mem = browser_dataset(name)  # None natively; verified in-memory data inside the WebAssembly runtime
    if mem is not None:
        return mem
    p = ensure_dataset(name)
    z = np.load(p, allow_pickle=False)
    return [{"video": str(v), "activity": str(a), "X": z[f"X__{v}"].astype(np.float64), "y": z[f"y__{v}"]}
            for v, a in zip(z["videos"], z["activity"])]


def average_k(videos: List[Dict]) -> Dict[str, int]:
    """Standard K: round-half-up mean number of distinct GT labels per activity.

    Args:
        videos: dataset (after any preprocessing).
    Returns:
        activity -> K.
    """
    acc = defaultdict(list)
    for v in videos:
        acc[v["activity"]].append(len(np.unique(v["y"])))
    return {a: round_half_up(float(np.mean(n))) for a, n in acc.items()}


def predict(method: str, X: np.ndarray, k: int, seed: int = 42, alpha: float = 1.0):
    """Predict labels for one video.

    Args:
        method: equal_split | kmeans | finch | twfinch.
        X: features.
        k: clusters.
        seed: seed for kmeans.
        alpha: TW exponent.
    Returns:
        (labels, info dict).
    """
    k = int(max(1, min(k, len(X))))
    if method == "equal_split":
        return equal_split(len(X), k), {}
    if method == "kmeans":
        return run_kmeans(X, k, seed), {}
    if method == "finch":
        return run_finch(X, k), {}
    if method == "twfinch":
        r = run_twfinch(X, k, alpha)
        return r.labels, {"levels": list(map(int, r.n_clusters)), "source_level": r.source_level,
                          "n_merges": r.n_merges}
    raise ValueError(method)


def run_method(videos: List[Dict], method: str, k_mode: str = "avg", seed: int = 42, alpha: float = 1.0,
               background: Optional[str] = None, k_table: Optional[Dict[str, int]] = None) -> List[Dict]:
    """Run one method on every video and evaluate.

    Args:
        videos: dataset.
        method: method id.
        k_mode: "avg" (standard) or "gt" (K = GT labels of each video).
        seed: random seed (kmeans).
        alpha: TW exponent (twfinch).
        background: GT background label (for F1 / iou_nobg).
        k_table: precomputed activity->K (default: :func:`average_k`).
    Returns:
        per-video rows (metrics, K, cluster count, runtime, levels).
    """
    kt = k_table or average_k(videos)
    rows = []
    for v in videos:
        k = len(np.unique(v["y"])) if k_mode == "gt" else kt[v["activity"]]
        (lab, info), sec = timer(lambda: predict(method, v["X"], k, seed, alpha))
        m = video_metrics(v["y"], lab, background=background)
        rows.append({"video": v["video"], "activity": v["activity"], "method": method, "k_mode": k_mode,
                     "seed": seed, "alpha": alpha, "k": int(min(k, len(v["X"]))),
                     "n_clusters_pred": int(len(np.unique(lab))), "runtime_s": sec, **m,
                     **{kk: json.dumps(vv) if isinstance(vv, list) else vv for kk, vv in info.items()},
                     "_labels": np.asarray(lab)})  # private: kept in memory, never written to CSV
    return rows


def summarize(rows: List[Dict]) -> Dict[str, float]:
    """Dataset summary in percent (frame-weighted MoF, macro others).

    Args:
        rows: per-video rows of one configuration.
    Returns:
        dict of percentages plus counts and total runtime.
    """
    a = aggregate(rows)
    out = {k: (100 * v if k not in ("n_videos", "n_frames") else v) for k, v in a.items()}
    out["runtime_total_s"] = float(sum(r["runtime_s"] for r in rows))
    return out


def run_author(videos: List[Dict], k_mode: str = "avg", tw: bool = True, k_table=None) -> List[np.ndarray]:
    """Run the authors' unmodified TW-FINCH/FINCH as a black box in its own venv/process.

    Inputs are exactly the arrays our method receives (written to a temporary .npz).

    Args:
        videos: dataset.
        k_mode: avg | gt.
        tw: True for TW-FINCH, False for the authors' FINCH in the same file.
        k_table: activity->K.
    Returns:
        list of label arrays (same order as videos).
    """
    import tempfile

    kt = k_table or average_k(videos)
    ks = [len(np.unique(v["y"])) if k_mode == "gt" else kt[v["activity"]] for v in videos]
    with tempfile.TemporaryDirectory() as d:
        inp, out = Path(d) / "in.npz", Path(d) / "out.npz"
        np.savez(inp, **{f"X{i}": v["X"] for i, v in enumerate(videos)}, k=np.array(ks))  # identical float64 input
        cmd = [str(AUTHOR_PY), "-X", "utf8", str(ROOT / "scripts" / "author_blackbox.py"), str(inp), str(out),
               "1" if tw else "0"]
        r = subprocess.run(cmd, cwd=str(AUTHOR_DIR), capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(r.stderr[-2000:])
        with np.load(out) as z:
            return [np.array(z[f"L{i}"]) for i in range(len(videos))]


def eval_labels(videos, labels, method, k_mode, background=None, k_table=None) -> List[Dict]:
    """Evaluate externally produced labels with our metrics.

    Args:
        videos: dataset.
        labels: list of label arrays.
        method: name to record.
        k_mode: avg | gt.
        background: background label.
        k_table: activity->K.
    Returns:
        per-video rows.
    """
    kt = k_table or average_k(videos)
    rows = []
    for v, lab in zip(videos, labels):
        k = len(np.unique(v["y"])) if k_mode == "gt" else kt[v["activity"]]
        m = video_metrics(v["y"], lab, background=background)
        rows.append({"video": v["video"], "activity": v["activity"], "method": method, "k_mode": k_mode,
                     "seed": "", "alpha": 1.0, "k": int(k), "n_clusters_pred": int(len(np.unique(lab))),
                     "runtime_s": float("nan"), **m})
    return rows


def author_style_metrics(y, lab, k: int) -> Dict[str, float]:
    """Reconciliation-only metrics following the definitions observed (black-box) in the
    authors' evaluation driver: Hungarian on the full rectangular table, accuracy,
    sklearn macro F1 over all labels (incl. background), and IoU = sum of per-label
    Jaccard divided by K. Independent re-implementation; not our primary metrics.

    Args:
        y: GT labels.
        lab: predicted cluster ids.
        k: requested K.
    Returns:
        dict mof_a, f1_a, iou_a (fractions).
    """
    from scipy.optimize import linear_sum_assignment
    from sklearn import metrics as skm

    from src.metrics import contingency

    C, g, p = contingency(y, lab)
    gi, pj = linear_sum_assignment(C, maximize=True)
    mp = {p[b]: a for a, b in zip(gi, pj)}
    yt = np.searchsorted(g, y)
    # unmatched clusters get ids beyond the GT range (never equal to a GT class)
    extra = {c: len(g) + i for i, c in enumerate(sorted(set(p) - set(mp)))}
    yp = np.array([mp.get(c, extra.get(c)) for c in lab])
    return {"mof_a": float(np.mean(yt == yp)),
            "f1_a": float(skm.f1_score(yt, yp, average="macro", zero_division=0)),
            "iou_a": float(np.sum(skm.jaccard_score(yt, yp, average=None, zero_division=0)) / k)}


# ----------------------------------------------------------------- suite + tracking
def run_suite(exp: str, dataset: str, videos: List[Dict], configs: List[Dict], background=None,
              out_dir: Optional[Path] = None, k_table=None, extra_config: Optional[Dict] = None):
    """Run configurations, save full-precision per-video CSV + summary JSON, track in W&B.

    Each config dict: {"method", "k_mode", "seed"?, "alpha"?, "author"?: bool, "tw"?: bool, "name"?}.

    Args:
        exp: experiment id (e.g. "T06").
        dataset: dataset label used in run names.
        videos: dataset.
        configs: configurations.
        background: background label.
        out_dir: results folder.
        k_table: activity->K.
        extra_config: extra settings recorded in every run config.
    Returns:
        (summary rows list, per-video rows dict name->rows).
    """
    from src.utils import Tracker, code_hashes, env_info, save_csv, save_json

    out_dir = Path(out_dir or ROOT / "results" / exp)
    out_dir.mkdir(parents=True, exist_ok=True)
    kt = k_table or average_k(videos)
    summaries, per_video = [], {}
    for cfg in configs:
        name = cfg.get("name") or "-".join(
            [exp, dataset, cfg["method"] + ("-author" if cfg.get("author") else ""), cfg["k_mode"]]
            + ([f"s{cfg['seed']}"] if "seed" in cfg else []) + ([f"a{cfg['alpha']}"] if "alpha" in cfg else []))
        if cfg.get("author") and sys.platform == "emscripten":
            print(f"[skip] {name}: the authors' black-box comparator needs a subprocess and cannot run in the browser")
            continue
        if cfg.get("author"):
            import time as _t

            t0 = _t.perf_counter()
            labs = run_author(videos, cfg["k_mode"], tw=cfg.get("tw", True), k_table=kt)
            el = _t.perf_counter() - t0
            rows = eval_labels(videos, labs, cfg["method"] + "_author", cfg["k_mode"], background, kt)
            for r in rows:
                r["runtime_s"] = el / len(rows)  # includes process start-up and IO
        else:
            rows = run_method(videos, cfg["method"], cfg["k_mode"], cfg.get("seed", 42), cfg.get("alpha", 1.0),
                              background, kt)
        s = summarize(rows)
        s.update({"name": name, "method": cfg["method"] + ("_author" if cfg.get("author") else ""),
                  "k_mode": cfg["k_mode"], "seed": cfg.get("seed", ""), "alpha": cfg.get("alpha", 1.0)})
        summaries.append(s)
        per_video[name] = rows
        save_csv(rows, out_dir / f"{name}.csv")
        run_cfg = {"experiment": exp, "dataset": dataset, **cfg, "k_table": kt, "background": background,
                   "seed_policy": "seed 42 primary; kmeans repeated 42-46", "env": env_info(),
                   "code_sha256": code_hashes(), **(extra_config or {})}
        tr = Tracker(name, exp, run_cfg, tags=[dataset, cfg["method"], cfg["k_mode"]])
        for r in rows:
            tr.log({k: r[k] for k in ("mof", "iou", "f1", "nmi", "ari", "k", "n_clusters_pred", "runtime_s")
                    if isinstance(r.get(k), (int, float))})
        tr.summary({k: v for k, v in s.items() if isinstance(v, (int, float))})
        tr.save_file(out_dir / f"{name}.csv")
        tr.finish()
    save_json(summaries, out_dir / f"{exp}_{dataset}_summary.json")
    save_csv(summaries, out_dir / f"{exp}_{dataset}_summary.csv")
    return summaries, per_video


def reconcile(summaries: List[Dict], paper: Dict, metrics=("mof", "iou", "f1")) -> List[Dict]:
    """Align ours (mean over seeds where repeated) with published values.

    Args:
        summaries: output of :func:`run_suite`.
        paper: {(method, k_mode): {metric: value}}.
        metrics: metrics to compare.
    Returns:
        rows with method, k_mode, metric, ours, ours_sd, paper, abs_gap, rel_gap_pct, note.
    """
    from src.utils import rel_gap

    groups = defaultdict(list)
    for s in summaries:
        groups[(s["method"], s["k_mode"])].append(s)
    out = []
    for (m, km), ss in groups.items():
        for met in metrics:
            vals = [s[met] for s in ss if met in s]
            if not vals:
                continue
            ours = float(np.mean(vals))
            ref = paper.get((m.replace("_author", ""), km), {}).get(met)
            a, r, why = rel_gap(ours, ref)
            note = why
            if ref is None:
                note = "no published value"
            elif met == "f1":
                note = "F1 definition not given in paper (ours: frame-level, foreground classes)"
            out.append({"method": m, "k_mode": km, "metric": met, "ours": ours,
                        "ours_sd": float(np.std(vals)) if len(vals) > 1 else 0.0, "n_runs": len(vals),
                        "paper": ref, "abs_gap": a, "rel_gap_pct": r, "note": note})
    return out


def remove_background(videos: List[Dict], ratio: float = 0.75, bg: str = "-1", seed_base: int = 42) -> List[Dict]:
    """YTI protocol A (label-assisted): drop round_half_up(ratio * n_bg) background frames per video,
    chosen uniformly at random with default_rng(seed_base + video_index); temporal order kept.

    Args:
        videos: dataset (sorted order defines video_index).
        ratio: fraction of background frames removed (tau = 0.75).
        bg: background label.
        seed_base: base seed.
    Returns:
        new list of videos with X, y restricted and "keep" (original frame indices).
    """
    out = []
    for i, v in enumerate(videos):
        rng = np.random.default_rng(seed_base + i)
        bgi = np.nonzero(v["y"] == bg)[0]
        drop = rng.choice(bgi, size=round_half_up(ratio * len(bgi)), replace=False) if len(bgi) else []
        keep = np.setdiff1d(np.arange(len(v["y"])), drop)
        out.append({**v, "X": v["X"][keep], "y": v["y"][keep], "keep": keep})
    return out
