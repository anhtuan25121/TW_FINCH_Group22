"""Per-video evaluation metrics for unsupervised action segmentation (docs/SPEC.md §7)."""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

__all__ = ["contingency", "hungarian_map", "video_metrics", "aggregate"]


def contingency(y_true, y_pred):
    """Contingency table C[g, c] between ground-truth classes and predicted clusters.

    Args:
        y_true: GT labels (N,), any hashable values.
        y_pred: predicted cluster ids (N,).
    Returns:
        (C, gt_classes, pred_clusters).
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.shape != y_pred.shape or y_true.ndim != 1:
        raise ValueError("y_true and y_pred must be 1-D arrays of equal length")
    g, gi = np.unique(y_true, return_inverse=True)
    p, pi = np.unique(y_pred, return_inverse=True)
    C = np.zeros((len(g), len(p)), dtype=np.int64)
    np.add.at(C, (gi, pi), 1)
    return C, g, p


def hungarian_map(C: np.ndarray):
    """One-to-one assignment maximising matched frames (rectangular allowed).

    Args:
        C: contingency table (n_gt, n_pred).
    Returns:
        (gt_idx, pred_idx) arrays of matched pairs.
    """
    return linear_sum_assignment(C, maximize=True)


def video_metrics(y_true, y_pred, background=None) -> Dict[str, float]:
    """All metrics for one video.

    Args:
        y_true: GT labels (N,).
        y_pred: predicted cluster ids (N,).
        background: GT value treated as background (excluded from F1 and from the
            secondary IoU); None if the dataset has no background label.
    Returns:
        dict with n, correct, mof, iou, iou_nobg, f1, nmi, ari, n_gt, n_pred.
    """
    C, g, p = contingency(y_true, y_pred)
    gi, pj = hungarian_map(C)
    correct = int(C[gi, pj].sum())
    n = int(C.sum())
    gt_sizes = C.sum(axis=1)
    pr_sizes = C.sum(axis=0)
    match = {int(a): int(b) for a, b in zip(gi, pj)}
    ious, ious_nobg, f1s = [], [], []
    for a in range(len(g)):
        is_bg = background is not None and g[a] == background
        if a in match:
            b = match[a]
            inter = C[a, b]
            union = gt_sizes[a] + pr_sizes[b] - inter
            iou = inter / union if union else 0.0
            prec = inter / pr_sizes[b] if pr_sizes[b] else 0.0
            rec = inter / gt_sizes[a] if gt_sizes[a] else 0.0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        else:
            iou = f1 = 0.0
        ious.append(iou)
        if not is_bg:
            ious_nobg.append(iou)
            f1s.append(f1)
    return {
        "n": n,
        "correct": correct,
        "mof": correct / n,
        "iou": float(np.mean(ious)),
        "iou_nobg": float(np.mean(ious_nobg)) if ious_nobg else float("nan"),
        "f1": float(np.mean(f1s)) if f1s else float("nan"),
        "nmi": float(normalized_mutual_info_score(y_true, y_pred, average_method="arithmetic")),
        "ari": float(adjusted_rand_score(y_true, y_pred)),
        "n_gt": int(len(g)),
        "n_pred": int(len(p)),
    }


def aggregate(rows: Iterable[Dict], keys=("iou", "iou_nobg", "f1", "nmi", "ari")) -> Dict[str, float]:
    """Dataset-level aggregation.

    MoF is reported frame-weighted (primary) and macro over videos; the other metrics
    are macro means over videos (NaN entries ignored).

    Args:
        rows: per-video metric dicts.
        keys: metrics to macro-average.
    Returns:
        dict with mof (frame-weighted), mof_macro, <key> macro, n_videos, n_frames.
    """
    rows = list(rows)
    tot = sum(r["n"] for r in rows)
    out = {
        "mof": sum(r["correct"] for r in rows) / tot,
        "mof_macro": float(np.mean([r["mof"] for r in rows])),
        "n_videos": len(rows),
        "n_frames": tot,
    }
    for k in keys:
        v = np.array([r[k] for r in rows], dtype=float)
        out[k] = float(np.nanmean(v)) if np.any(~np.isnan(v)) else float("nan")
    return out
