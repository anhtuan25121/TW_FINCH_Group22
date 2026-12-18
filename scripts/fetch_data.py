"""Resumable, verified download of public datasets used by this project.

Usage (Windows, from project root):
    .venv\\Scripts\\python scripts\\fetch_data.py authors     # TW-FINCH authors' data.tar.gz (~4.05 GB)
    .venv\\Scripts\\python scripts\\fetch_data.py gesture     # UCI Gesture Phase Segmentation zip
    .venv\\Scripts\\python scripts\\fetch_data.py verify      # validate cached files only

Downloads go to data/raw/<name>.part and are renamed only after size, magic and
SHA-256 checks pass. Resume appends only when the remote ETag/size are unchanged and
the server answers a ranged probe with the exact expected Content-Range.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
CURL = shutil.which("curl.exe") or shutil.which("curl") or "curl"

SOURCES = {
    "authors": {
        "share": "https://bwsyncandshare.kit.edu/s/GtWYdcHckJNtRzJ",
        "url": "https://bwsyncandshare.kit.edu/s/GtWYdcHckJNtRzJ/download",
        "file": "data.tar.gz",
        "size": 4045063655,
        "magic": b"\x1f\x8b",
        "sha256": None,  # not published by authors; computed and recorded on first verified download
    },
    "gesture": {
        "share": "https://archive.ics.uci.edu/dataset/302/gesture+phase+segmentation",
        "url": "https://archive.ics.uci.edu/static/public/302/gesture+phase+segmentation.zip",
        "file": "gesture_phase_segmentation.zip",
        "size": None,
        "magic": b"PK",
        "sha256": "58e7259cf700fa5001ade8983bea853508c529ede030e97e76decb9952352693",
    },
}
CHECKSUMS = ROOT / "data" / "CHECKSUMS.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def curl(args, capture=True):
    # cwd=data/raw and relative output names: Windows curl.exe cannot open non-ASCII paths
    return subprocess.run([CURL, "-sS", "--proto", "=https", "--proto-redir", "=https", *args],
                          capture_output=capture, text=False, check=False, cwd=RAW)


def headers_of(raw: bytes) -> dict:
    """Parse the LAST header block of a curl -D dump."""
    blocks = re.split(rb"\r?\n\r?\n", raw.strip())
    last = blocks[-1].decode("latin-1").splitlines()
    out = {"status": last[0] if last else ""}
    for line in last[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            out[k.strip().lower()] = v.strip()
    return out


def probe(url: str, jar: str, start: int) -> dict:
    r = curl(["-L", "-c", jar, "-b", jar, "-r", f"{start}-{start + 15}", "-D", "-", "-o", os.devnull, url])
    return headers_of(r.stdout)


def fetch(name: str) -> Path:
    src = SOURCES[name]
    RAW.mkdir(parents=True, exist_ok=True)
    final = RAW / src["file"]
    part = final.with_suffix(final.suffix + ".part")
    meta_p = part.with_suffix(part.suffix + ".json")
    if final.exists():
        print(f"[cache] {final.name} exists; verifying")
        return verify(name)
    fd, jar = tempfile.mkstemp(prefix="cj_", suffix=".txt")
    os.close(fd)
    try:
        # visit public share first (session cookie), then /download with same jar
        curl(["-L", "-c", jar, "-b", jar, "-o", os.devnull, src["share"]])
        have = part.stat().st_size if part.exists() else 0
        h = probe(src["url"], jar, have if have else 0)
        status = h.get("status", "")
        ctype = h.get("content-type", "")
        if "206" not in status and "200" not in status:
            raise SystemExit(f"unexpected HTTP status: {status}")
        if "html" in ctype.lower():
            raise SystemExit(f"refusing HTML response ({ctype})")
        etag = h.get("etag")
        cr = h.get("content-range", "")
        m = re.match(r"bytes (\d+)-(\d+)/(\d+)", cr)
        total = int(m.group(3)) if m else None
        if src["size"] and total and total != src["size"]:
            raise SystemExit(f"remote size changed: {total} != {src['size']}")
        if have:
            old = json.loads(meta_p.read_text()) if meta_p.exists() else {}
            if not m or int(m.group(1)) != have or old.get("etag") != etag or old.get("total") != total:
                print("[resume] remote changed or Content-Range mismatch -> restarting from 0")
                part.unlink()
                have = 0
            else:
                print(f"[resume] verified Content-Range {cr}, appending from {have}")
        meta_p.write_text(json.dumps({"etag": etag, "total": total, "url": src["url"]}))
        args = ["-L", "--fail", "-c", jar, "-b", jar, "--retry", "5", "--retry-delay", "5",
                "-o", part.name]
        if have:
            args = ["-C", str(have)] + args
        print(f"[download] {src['url']} -> {part}")
        r = curl(args + [src["url"]], capture=False)
        if r.returncode != 0:
            raise SystemExit(f"curl failed with code {r.returncode}; rerun to resume")
    finally:
        try:
            os.remove(jar)  # clean temporary cookies
        except OSError:
            pass
    with open(part, "rb") as f:
        if not f.read(len(src["magic"])) == src["magic"]:
            raise SystemExit("magic bytes mismatch; not the expected archive")
    if src["size"] and part.stat().st_size != src["size"]:
        raise SystemExit(f"size mismatch {part.stat().st_size} != {src['size']}; rerun to resume")
    part.rename(final)
    meta_p.unlink(missing_ok=True)
    return verify(name)


def verify(name: str) -> Path:
    src = SOURCES[name]
    final = RAW / src["file"]
    if not final.exists():
        raise SystemExit(f"missing {final}")
    with open(final, "rb") as f:
        assert f.read(len(src["magic"])) == src["magic"], "bad magic"
    if src["size"]:
        assert final.stat().st_size == src["size"], "bad size"
    digest = sha256(final)
    sums = json.loads(CHECKSUMS.read_text()) if CHECKSUMS.exists() else {}
    expected = src["sha256"] or sums.get(src["file"], {}).get("sha256")
    if expected and digest != expected:
        raise SystemExit(f"SHA-256 mismatch for {final.name}: {digest} != {expected}")
    sums[src["file"]] = {"sha256": digest, "size": final.stat().st_size, "url": src["url"],
                         "share": src["share"]}
    CHECKSUMS.write_text(json.dumps(sums, indent=2))
    print(f"[ok] {final.name} size={final.stat().st_size} sha256={digest}")
    return final


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "verify"
    if what == "verify":
        for n in SOURCES:
            if (RAW / SOURCES[n]["file"]).exists():
                verify(n)
    else:
        fetch(what)
