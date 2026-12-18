"""Scan offline W&B runs for private data before any upload.

Checks every file under logs/wandb/offline-run-* that `wandb sync` would upload
(run-*.wandb, files/*) for hostname, user name, absolute paths, e-mail addresses
and token-like strings. Writes docs/WANDB_PRIVACY_SCAN.json and exits 1 on findings.

Usage: .venv\\Scripts\\python scripts\\wandb_privacy_check.py
"""
import getpass
import json
import re
import socket
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATTERNS = {
    "hostname": re.escape(socket.gethostname()).encode(),
    "windows_path": rb"[A-Za-z]:\\\\(?:Users|Tin|Program)",
    "posix_home": rb"/(?:home|Users)/[A-Za-z]",
    "project_path": "Khai thác".encode("utf-8"),
    "email": rb"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
    "api_key": rb"(?:api[_-]?key|token|secret)[\"':= ]+[A-Za-z0-9]{20,}",
    "username_path": (r"\\" + re.escape(getpass.getuser()) + r"\\").encode(),
}


def main():
    runs = sorted((ROOT / "logs" / "wandb").glob("offline-run-*"))
    findings, scanned = [], 0
    for r in runs:
        for f in list(r.glob("run-*.wandb")) + list((r / "files").rglob("*")):
            if not f.is_file():
                continue
            b = f.read_bytes()
            scanned += 1
            for name, pat in PATTERNS.items():
                m = re.search(pat, b, flags=re.I)
                if m:
                    findings.append({"file": str(f.relative_to(ROOT)), "pattern": name,
                                     "context": b[max(0, m.start() - 30):m.end() + 30].decode("utf-8", "replace")})
    out = {"runs": len(runs), "files_scanned": scanned, "findings": findings, "pass": not findings}
    (ROOT / "docs" / "WANDB_PRIVACY_SCAN.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "findings"}), "findings:", len(findings))
    for x in findings[:10]:
        print(x)
    sys.exit(0 if not findings else 1)


if __name__ == "__main__":
    main()
