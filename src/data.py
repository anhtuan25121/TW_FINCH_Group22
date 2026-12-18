"""Automatic data preparation for the notebooks (download -> verify -> extract -> cache).

Nothing is redistributed by this repository. Data comes from the official sources
listed in README.md / docs/DATA.md and every download is size/magic/SHA-256 checked
by scripts/fetch_data.py. Set TWFINCH_AUTO_DOWNLOAD=0 to forbid network access.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
IS_WASM = sys.platform == "emscripten"  # Pyodide / marimo WebAssembly (Molab "wasm" mode): no processes, no raw sockets
REPO_RAW = "https://raw.githubusercontent.com/anhtuan25121/TW_FINCH_Group22/main"  # CORS-enabled mirror of data/gesture
# SHA-256 of the 7 unmodified UCI "*_raw.csv" files (UCI #302, CC BY 4.0), the same bytes as in the verified official zip.
GESTURE_SHA256 = {
    "a1": "83012e2caf7d7d31733a3048e2051ea39f88793832d7c126a8e3b9565f4750e1",
    "a2": "bfc8cf68484638088c34fdb6f902daefb3df8eab90a00754b19ad0f90ee61d3a",
    "a3": "7aa269527b1e7a7262e9d8b0e8a8763ca20016792a24920ee10a5a02cde3a2b5",
    "b1": "d57a2a3da1dfc00e0bcb0c6b5bc2b4746a0992e3a3dea0aec4bc370360d17a7a",
    "b3": "9a437133ef5464526f42f5e505897518aa51781d165fe5291ee85389d87b32ff",
    "c1": "ddf0cda9a0f721a1db55ece244f6ee82bfceb53b85dc613563a5fb921ad1bf2d",
    "c3": "ac3eb37659fc91dbead9b11ed18ebb999be4d533ac46e94e39d7b01ace4a1602",
}


class BrowserUnsupportedError(RuntimeError):
    """Raised when a dataset cannot be prepared inside the browser (WebAssembly) runtime."""


_PLAN = {  # dataset -> (raw source, prepare_data names)
    "Hollywood_extended": ("authors", "Hollywood_extended"),
    "YTI": ("authors", "YTI"),
    "gesture": ("gesture", None),
}


def _run(*args: str) -> None:
    """Run a helper script of this repository with the current interpreter.

    Args:
        args: script path (relative to ROOT) followed by its arguments.
    Raises:
        subprocess.CalledProcessError: when the helper fails.
    """
    subprocess.run([sys.executable, "-X", "utf8", *args], cwd=ROOT, check=True)


def _extract_gesture() -> None:
    """Extract only flat ``*.csv`` members of the verified UCI zip into data/raw/gesture.

    Raises:
        RuntimeError: when the archive has no CSV members.
    """
    import zipfile

    out = ROOT / "data" / "raw" / "gesture"
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    with zipfile.ZipFile(ROOT / "data" / "raw" / "gesture_phase_segmentation.zip") as z:
        for m in z.infolist():
            base = Path(m.filename).name
            if m.is_dir() or not base.lower().endswith(".csv") or base != m.filename.replace("\\", "/").split("/")[-1]:
                continue
            (out / base).write_bytes(z.read(m))  # basename only: no path traversal possible
            n += 1
    if n == 0:
        raise RuntimeError("gesture archive contained no CSV files")


def _read_gesture_text(vid: str) -> str:
    """Text of one official gesture CSV: repo copy on disk if present, else CORS-enabled GitHub raw (browser).

    Args:
        vid: sequence id (a1..c3).
    Returns:
        file text (UTF-8, BOM kept when present).
    """
    p = ROOT / "data" / "gesture" / f"{vid}_raw.csv"
    if p.exists():
        return p.read_bytes().decode("utf-8")
    if not IS_WASM:
        raise FileNotFoundError(p)
    from pyodide.http import open_url  # synchronous XHR, allowed inside the marimo worker

    return open_url(f"{REPO_RAW}/data/gesture/{vid}_raw.csv").read()


def _verified(vid: str, text: str) -> str:
    """Check the SHA-256 of a gesture CSV; accept the BOM-stripped form some browsers' XHR decoders produce.

    Args:
        vid: sequence id.
        text: file text.
    Returns:
        the text unchanged.
    Raises:
        ValueError: on checksum mismatch (never silently substitutes data).
    """
    want = GESTURE_SHA256[vid]
    for cand in (text, "\ufeff" + text):
        if hashlib.sha256(cand.encode("utf-8")).hexdigest() == want:
            return text
    raise ValueError(f"{vid}_raw.csv failed SHA-256 verification")


def gesture_arrays(texts: dict):
    """Parse verified gesture CSV texts exactly like scripts/prepare_data.py ``cache gesture`` (in process, no files).

    Args:
        texts: sequence id -> verified CSV text.
    Returns:
        (dict id -> (X float64 [n, 18], y str array), manifest dict).
    """
    out, manifest = {}, {"dataset": "gesture", "videos": []}
    for vid in sorted(texts):
        text = texts[vid]
        rows = [r for r in csv.reader(text.lstrip("\ufeff").splitlines()) if r]
        hdr, body = rows[0], rows[1:]
        if not (hdr[18:] == ["timestamp", "phase"] and len(hdr) == 20):
            raise ValueError(f"unexpected header in {vid}")
        ts = np.array([int(r[18]) for r in body])
        order = np.argsort(ts, kind="stable")
        X = np.array([[float(v) for v in r[:18]] for r in body])[order]
        raw = [body[i][19] for i in order]
        y = np.array(["Preparation" if p == "Preparação" else p for p in raw])
        out[vid] = (X, y)
        manifest["videos"].append({"video": vid, "frames": len(body), "already_sorted": bool(np.all(order == np.arange(len(order)))),
                                   "canonicalized_rows": [int(i) for i, p in enumerate(raw) if p == "Preparação"],
                                   "sha256": GESTURE_SHA256[vid]})
    manifest["total_frames"] = int(sum(v["frames"] for v in manifest["videos"]))
    return out, manifest


def build_gesture_cache(texts: dict, proc_dir: Path) -> Path:
    """Write gesture.npz + gesture_manifest.json from verified CSV texts (no subprocess).

    Args:
        texts: sequence id -> verified CSV text.
        proc_dir: output folder.
    Returns:
        path of gesture.npz (arrays identical to the natively built cache; see tests).
    """
    out, manifest = gesture_arrays(texts)
    keys = sorted(out)
    proc_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(proc_dir / "gesture.npz", **{f"X__{k}": out[k][0] for k in keys},
                        **{f"y__{k}": out[k][1] for k in keys}, activity=np.array([""] * len(keys)), videos=np.array(keys))
    (proc_dir / "gesture_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return proc_dir / "gesture.npz"


_MEM: dict = {}


def browser_dataset(name: str):
    """Browser (WebAssembly) loader: verified in-memory dataset, no subprocess and no .npz round trip.

    Pyodide's zlib fails to re-read the compressed .npz just written, so the arrays are kept in memory and only the
    small manifest JSON (read by notebook 04) is written.

    Args:
        name: dataset name.
    Returns:
        list of {"video", "activity", "X", "y"} in sorted video order, or None when not running in the browser.
    Raises:
        BrowserUnsupportedError: for datasets that need the 4 GB archive.
    """
    if not IS_WASM:
        return None
    if name != "gesture":
        raise BrowserUnsupportedError(
            f"{name} needs the authors' 4 GB archive and hours of computation; it cannot run inside the browser. "
            "Use the static preview (saved outputs) or run natively (see README, 'Chế độ chạy').")
    if name not in _MEM:
        texts = {v: _verified(v, _read_gesture_text(v)) for v in GESTURE_SHA256}
        out, manifest = gesture_arrays(texts)
        PROC.mkdir(parents=True, exist_ok=True)
        (PROC / "gesture_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
        _MEM[name] = [{"video": k, "activity": "", "X": out[k][0].astype(np.float64), "y": out[k][1]} for k in sorted(out)]
    return [dict(v) for v in _MEM[name]]


def ensure_dataset(name: str) -> Path:
    """Return data/processed/<name>.npz, producing it from the official source if absent.

    Args:
        name: Hollywood_extended, YTI or gesture.
    Returns:
        path of the cached .npz file.
    Raises:
        FileNotFoundError: if the cache is missing and automatic download is disabled.
        KeyError: for an unknown dataset name.
    """
    p = PROC / f"{name}.npz"
    if p.exists():
        return p
    if IS_WASM:
        raise BrowserUnsupportedError("use browser_dataset(name) inside the browser (see src/experiments.load_dataset)")
    if os.environ.get("TWFINCH_AUTO_DOWNLOAD", "1") == "0":
        raise FileNotFoundError(f"{p} missing and TWFINCH_AUTO_DOWNLOAD=0")
    src, prep = _PLAN[name]
    print(f"[data] {p.name} missing -> fetching '{src}' from the official source (resumable, checksum verified)", flush=True)
    _run("scripts/fetch_data.py", src)
    if prep:
        _run("scripts/prepare_data.py", "extract", prep)
    if name == "gesture":
        _extract_gesture()
    _run("scripts/prepare_data.py", "cache", name)
    if not p.exists():
        raise FileNotFoundError(f"{p} was not produced")
    return p
