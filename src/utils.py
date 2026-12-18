"""Shared helpers: baselines, hashing, environment info, result IO and W&B tracking.

The W&B wrapper is adapted from the team's own earlier FINCH project (generic
logging utility, re-verified here). Tracking defaults to OFFLINE; machine, source,
git and console capture are disabled.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
import sys
import time
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WANDB_PROJECT = "tw-finch-group22"
SEEDS = (42, 43, 44, 45, 46)


# ----------------------------------------------------------------- baselines
def equal_split(n: int, k: int) -> np.ndarray:
    """Equal Split baseline: frame i -> floor(i*K/N).

    Args:
        n: number of frames.
        k: number of segments.
    Returns:
        labels (n,).
    """
    return (np.arange(n) * k) // n


def run_kmeans(X: np.ndarray, k: int, seed: int) -> np.ndarray:
    """K-Means baseline on raw features (n_init=10).

    Args:
        X: features (n, d).
        k: clusters.
        seed: random_state.
    Returns:
        labels (n,).
    """
    from sklearn.cluster import KMeans

    k = min(k, len(np.unique(X, axis=0)))
    return KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(X)


def run_finch(X: np.ndarray, k: int) -> np.ndarray:
    """Plain FINCH baseline (team implementation, cosine, Alg. 2 to K).

    If K exceeds FINCH's first partition, the largest reachable count is used.

    Args:
        X: features (n, d).
        k: requested clusters.
    Returns:
        labels (n,).
    """
    from src.finch_baseline import finch

    res = finch(X, metric="cosine")
    kk = min(k, res.n_clusters[0])
    return finch(X, metric="cosine", n_clusters=kk).req_labels


def run_twfinch(X: np.ndarray, k: int, alpha: float = 1.0):
    """Our TW-FINCH.

    Args:
        X: features (n, d).
        k: requested clusters (clamped to [1, n]).
        alpha: temporal exponent.
    Returns:
        TWFinchResult.
    """
    from src.model import tw_finch

    return tw_finch(X, k=int(max(1, min(k, len(X)))), alpha=alpha)


def round_half_up(x: float) -> int:
    """floor(x + 0.5).

    Args:
        x: value.
    Returns:
        integer.
    """
    return int(math.floor(x + 0.5))


# ----------------------------------------------------------------- provenance
def file_sha256(path) -> str:
    """SHA-256 of a file with line endings normalised to LF (text) or raw (binary).

    Args:
        path: file path.
    Returns:
        hex digest.
    """
    b = Path(path).read_bytes()
    if Path(path).suffix in {".py", ".md", ".txt", ".tex", ".yaml", ".csv"}:
        b = b.replace(b"\r\n", b"\n")
    return hashlib.sha256(b).hexdigest()


def code_hashes() -> Dict[str, str]:
    """Hashes of the frozen method/metric code.

    Returns:
        mapping relative path -> SHA-256.
    """
    files = ["src/model.py", "src/metrics.py", "src/finch_baseline.py", "docs/SPEC.md"]
    out = {}
    for f in files:
        try:
            out[f] = file_sha256(ROOT / f)
        except FileNotFoundError:  # e.g. browser (WebAssembly) runtime where only the .py modules are mounted
            out[f] = "unavailable"
    return out


def env_info() -> Dict[str, str]:
    """Library versions (no hostname, paths or hardware ids).

    Returns:
        dict of versions.
    """
    import scipy
    import sklearn

    return {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "sklearn": sklearn.__version__, "os": platform.system()}


def timer(fn: Callable[[], object]):
    """Run fn once and time it.

    Args:
        fn: zero-arg callable.
    Returns:
        (result, seconds).
    """
    t0 = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t0


# ----------------------------------------------------------------- IO
def _conv(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def save_json(obj, path) -> None:
    """Write JSON (full float precision).

    Args:
        obj: serialisable object.
        path: destination.
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, default=_conv, allow_nan=True), encoding="utf-8")


def save_csv(rows: List[Dict], path) -> None:
    """Write rows to CSV with repr() floats (full precision).

    Args:
        rows: list of dicts.
        path: destination.
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    keys: List[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys and not k.startswith("_")]  # "_" keys are private
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (repr(float(v)) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()
                        if not k.startswith("_")})


def rel_gap(ours: Optional[float], paper: Optional[float]):
    """Absolute and relative gap (percent) for comparable metrics.

    Args:
        ours: our value in percent.
        paper: published value in percent.
    Returns:
        (abs_gap, rel_gap_percent, reason) with None entries and a reason when N/A.
    """
    if ours is None or paper is None or (isinstance(ours, float) and math.isnan(ours)):
        return None, None, "missing"
    if paper == 0:
        return abs(ours - paper), None, "paper value is zero"
    return abs(ours - paper), 100.0 * abs(ours - paper) / abs(paper), ""


# ----------------------------------------------------------------- W&B
def _private_settings(wandb):
    return wandb.Settings(x_disable_meta=True, x_disable_machine_info=True, x_disable_stats=True,
                          x_save_requirements=False, disable_git=True, disable_code=True,
                          console="off", host="anonymous", x_executable="python", silent=True)


class Tracker:
    """W&B run wrapper (offline unless WANDB_MODE=online); always writes logs/<name>.json.

    Args (constructor):
        name: stable run name (used in the README mapping).
        group: experiment id (T06..T09).
        config: settings, seeds, versions, hashes.
        tags: optional tags.
    """

    def __init__(self, name: str, group: str, config: dict, tags: Optional[List[str]] = None):
        self.name, self.config, self.records, self.run, self.error = name, config, [], None, None
        os.environ.setdefault("WANDB_SILENT", "true")
        os.environ.setdefault("WANDB_DIR", str(ROOT / "logs"))
        (ROOT / "logs").mkdir(exist_ok=True)
        self.mode = os.environ.get("WANDB_MODE", "offline")
        if os.environ.get("TWF_NO_WANDB"):
            return
        try:
            import wandb

            self.run = wandb.init(project=WANDB_PROJECT, name=name, group=group, config=config,
                                  tags=tags or [], mode=self.mode, reinit="finish_previous",
                                  settings=_private_settings(wandb))
        except Exception as exc:  # pragma: no cover
            self.error = repr(exc)

    def log(self, metrics: dict) -> None:
        """Log one row of scalar metrics."""
        self.records.append(metrics)
        if self.run is not None:
            self.run.log(metrics)

    def summary(self, values: dict) -> None:
        """Set run summary values."""
        if self.run is not None:
            for k, v in values.items():
                self.run.summary[k] = v

    def save_file(self, path) -> None:
        """Attach a small result file as a run file (relative base path)."""
        if self.run is not None:
            self.run.save(str(path), base_path=str(Path(path).parent), policy="now")

    def finish(self) -> Optional[str]:
        """Close the run and write the local JSON log.

        Returns:
            local run directory or None.
        """
        d = None
        if self.run is not None:
            d = str(Path(self.run.dir).parent)
            self.run.finish()
        save_json({"config": self.config, "records": self.records, "mode": self.mode, "error": self.error},
                  ROOT / "logs" / f"{self.name}.json")
        return d
