"""Plot helpers for the notebooks (matplotlib, Agg-safe)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

from src.metrics import contingency, hungarian_map  # noqa: E402

PALETTE = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860", "#DA8BC3", "#8C8C8C",
           "#CCB974", "#64B5CD", "#1B9E77", "#D95F02", "#7570B3", "#E7298A", "#66A61E", "#E6AB02"]


def aligned(y, lab):
    """Map predicted clusters to GT class indices via Hungarian (unmatched -> new ids).

    Args:
        y: GT labels.
        lab: predicted ids.
    Returns:
        (gt_idx array, pred mapped array, class names).
    """
    C, g, p = contingency(y, lab)
    gi, pj = hungarian_map(C)
    mp = {p[b]: a for a, b in zip(gi, pj)}
    extra = {c: len(g) + i for i, c in enumerate(sorted(set(p) - set(mp)))}
    return np.searchsorted(g, y), np.array([mp.get(c, extra.get(c)) for c in lab]), list(g)


def timelines(y, preds: dict, title: str = "", background=None):
    """Colour-bar timelines: GT row plus one row per method (Hungarian-aligned colours).

    Args:
        y: GT labels.
        preds: method name -> predicted labels.
        title: figure title.
        background: GT label drawn in light grey.
    Returns:
        matplotlib Figure.
    """
    names = ["GT"] + list(preds)
    fig, axes = plt.subplots(len(names), 1, figsize=(9, 0.45 * len(names) + 0.6), sharex=True)
    gt_idx, _, classes = aligned(y, np.zeros(len(y), dtype=int))
    colors = list(PALETTE)
    if background is not None and background in classes:
        colors[classes.index(background)] = "#EEEEEE"
    cmap = ListedColormap((colors * 4)[:40])
    rows = [gt_idx] + [aligned(y, p)[1] for p in preds.values()]
    for ax, nm, r in zip(axes, names, rows):
        ax.imshow(r[None, :], aspect="auto", cmap=cmap, vmin=0, vmax=39, interpolation="nearest")
        ax.set_yticks([0]); ax.set_yticklabels([nm], fontsize=8)
        ax.tick_params(axis="x", labelsize=7)
    axes[-1].set_xlabel("frame")
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    return fig


def bar_compare(df, metric: str, title: str):
    """Grouped bars: ours vs paper (and author) per method.

    Args:
        df: DataFrame with columns method, ours, paper[, author].
        metric: metric name for the axis.
        title: title.
    Returns:
        Figure.
    """
    fig, ax = plt.subplots(figsize=(7, 3.2))
    x = np.arange(len(df))
    cols = [c for c in ("ours", "author", "paper") if c in df]
    w = 0.8 / len(cols)
    for i, c in enumerate(cols):
        ax.bar(x + i * w, df[c].astype(float), w, label=c, color=PALETTE[i])
    ax.set_xticks(x + w * (len(cols) - 1) / 2)
    ax.set_xticklabels(df["method"], rotation=20, fontsize=8)
    ax.set_ylabel(metric + " (%)"); ax.set_title(title, fontsize=9); ax.legend(fontsize=8)
    fig.tight_layout()
    return fig
