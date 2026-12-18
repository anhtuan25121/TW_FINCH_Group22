"""Safely extract selected datasets from the authors' data.tar.gz and cache them as .npz.

Usage:
    .venv\\Scripts\\python -I scripts\\prepare_data.py extract Hollywood_extended YTI [--partial]
    .venv\\Scripts\\python -I scripts\\prepare_data.py cache Hollywood_extended YTI gesture

* extract: streams the archive (r|gz), keeps only regular files under
  Action_Segmentation_Datasets/<name>/, rejects absolute paths, '..', links and
  devices, and writes to data/raw/extracted/. --partial allows reading the .part file
  (development only; final runs use the verified archive).
* cache: parses features/labels into data/processed/<name>.npz (+ manifest JSON with
  per-file SHA-256, dimensions, frame counts and label alignment checks).
"""
from __future__ import annotations

import hashlib
import json
import sys
import tarfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
EXT = RAW / "extracted"
PROC = ROOT / "data" / "processed"
PREFIX = "Action_Segmentation_Datasets/"
INDEX_COL_DIMS = (65, 3001)  # 64-D / 3000-D features plus a leading frame-index column


def extract(names, partial=False):
    src = RAW / ("data.tar.gz.part" if partial else "data.tar.gz")
    want = tuple(PREFIX + n + "/" for n in names)
    done = {n: 0 for n in names}
    EXT.mkdir(parents=True, exist_ok=True)
    with open(src, "rb") as fh:
        tf = tarfile.open(fileobj=fh, mode="r|gz")
        try:
            for m in tf:
                name = m.name
                if not name.startswith(want):
                    continue
                parts = Path(name).parts
                if name.startswith(("/", "\\")) or ".." in parts or ":" in name:
                    raise SystemExit(f"unsafe path rejected: {name}")
                if m.isdir():
                    continue
                if not m.isfile():
                    print(f"[skip non-regular] {name}")
                    continue
                out = EXT / name
                out.parent.mkdir(parents=True, exist_ok=True)
                f = tf.extractfile(m)
                out.write_bytes(f.read())
                done[parts[1]] += 1
        except (tarfile.ReadError, EOFError) as e:
            if not partial:
                raise
            print(f"[partial] stream ended: {type(e).__name__}")
    print("extracted files:", done)


def _read_labels(path: Path):
    return [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip() != ""]


def cache_action_dataset(name: str):
    base = EXT / PREFIX / name
    feats = sorted((base / "features").rglob("*.txt"))
    videos, manifest = {}, {"dataset": name, "videos": [], "missing_gt": [], "mismatch": []}
    for fp in feats:
        vid = fp.stem
        activity = fp.parent.name if fp.parent.name != "features" else None
        gt = base / "groundTruth" / vid
        if not gt.exists():
            gt = base / "groundTruth" / (vid + ".txt")
        if not gt.exists():
            manifest["missing_gt"].append(vid)
            continue
        X = np.loadtxt(fp, dtype=np.float64, ndmin=2)
        y = _read_labels(gt)
        index_col = bool(X.shape[1] in INDEX_COL_DIMS and np.array_equal(X[:, 0], np.arange(len(X))))
        if index_col:  # first column is the 0-based frame index, not a feature
            X = X[:, 1:]
        entry = {"video": vid, "activity": activity, "frames": int(X.shape[0]), "dim": int(X.shape[1]),
                 "gt_frames": len(y), "index_column_dropped": index_col,
                 "sha256_features": hashlib.sha256(fp.read_bytes()).hexdigest(),
                 "sha256_gt": hashlib.sha256(gt.read_bytes()).hexdigest()}
        if len(y) != X.shape[0]:
            # documented alignment policy (docs/DATA.md): both start at frame 0 -> truncate to the shorter
            manifest["mismatch"].append({"video": vid, "frames": entry["frames"], "gt_frames": len(y)})
            L = min(len(y), X.shape[0])
            X, y = X[:L], y[:L]
            entry["aligned_frames"] = L
        manifest["videos"].append(entry)
        videos[vid] = (X.astype(np.float32), np.array(y), activity)
    PROC.mkdir(parents=True, exist_ok=True)
    keys = sorted(videos)
    np.savez_compressed(PROC / f"{name}.npz",
                        **{f"X__{k}": videos[k][0] for k in keys},
                        **{f"y__{k}": videos[k][1] for k in keys},
                        activity=np.array([videos[k][2] or "" for k in keys]), videos=np.array(keys))
    labels = sorted({l for k in keys for l in videos[k][1].tolist()})
    manifest.update({"n_videos": len(keys), "label_vocabulary": labels,
                     "dims": sorted({e["dim"] for e in manifest["videos"]}),
                     "total_frames": int(sum(e["frames"] for e in manifest["videos"]))})
    for extra in ("mapping",):
        d = base / extra
        if d.exists():
            manifest[extra] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in d.iterdir()}
    (PROC / f"{name}_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(name, "videos", len(keys), "missing_gt", len(manifest["missing_gt"]), "mismatch",
          len(manifest["mismatch"]), "dims", manifest["dims"], "labels", len(labels))


def cache_gesture():
    import csv

    d = RAW / "gesture"
    out, manifest = {}, {"dataset": "gesture", "videos": []}
    for fp in sorted(d.glob("*_raw.csv")):
        rows = [r for r in csv.reader(fp.open(encoding="utf-8")) if r]
        hdr, body = rows[0], rows[1:]
        assert hdr[18:] == ["timestamp", "phase"] and len(hdr) == 20
        ts = np.array([int(r[18]) for r in body])
        order = np.argsort(ts, kind="stable")
        X = np.array([[float(v) for v in r[:18]] for r in body])[order]
        raw = [body[i][19] for i in order]
        y = np.array(["Preparation" if p == "Preparação" else p for p in raw])
        vid = fp.stem.replace("_raw", "")
        out[vid] = (X, y)
        manifest["videos"].append({"video": vid, "frames": len(body), "already_sorted": bool(np.all(order == np.arange(len(order)))),
                                   "canonicalized_rows": [int(i) for i, p in enumerate(raw) if p == "Preparação"],
                                   "sha256": hashlib.sha256(fp.read_bytes()).hexdigest()})
    keys = sorted(out)
    PROC.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(PROC / "gesture.npz", **{f"X__{k}": out[k][0] for k in keys},
                        **{f"y__{k}": out[k][1] for k in keys}, activity=np.array([""] * len(keys)),
                        videos=np.array(keys))
    manifest["total_frames"] = int(sum(v["frames"] for v in manifest["videos"]))
    (PROC / "gesture_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print("gesture", manifest["total_frames"], [v["canonicalized_rows"] for v in manifest["videos"]])


if __name__ == "__main__":
    cmd, args = sys.argv[1], [a for a in sys.argv[2:] if not a.startswith("--")]
    if cmd == "extract":
        extract(args, partial="--partial" in sys.argv)
    elif cmd == "cache":
        for a in args:
            cache_gesture() if a == "gesture" else cache_action_dataset(a)
