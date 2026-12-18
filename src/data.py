"""Automatic data preparation for the notebooks (download -> verify -> extract -> cache).

Nothing is redistributed by this repository. Data comes from the official sources
listed in README.md / docs/DATA.md and every download is size/magic/SHA-256 checked
by scripts/fetch_data.py. Set TWFINCH_AUTO_DOWNLOAD=0 to forbid network access.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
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
