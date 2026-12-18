"""Final SHA-256 manifest of code/docs/report inputs -> docs/FINAL_HASH_MANIFEST.json (historical freeze hashes stay in docs/FREEZE.md)."""
import hashlib, json, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
files = {}
for pat in ("src/*.py", "tests/*.py", "notebooks/*.py", "scripts/**/*.py", "scripts/*.ps1", "report/*.py", "report/main.tex", "docs/SPEC.md", "docs/FREEZE.md",
            "requirements.txt", "paper/paper.pdf", "Report.pdf", "report/build/overleaf_TW_FINCH.zip", "results/**/*.csv", "results/**/*.json"):
    for f in sorted(ROOT.glob(pat)):
        if f.is_file() and "__pycache__" not in f.parts:
            files[f.relative_to(ROOT).as_posix()] = hashlib.sha256(f.read_bytes()).hexdigest()
(ROOT / "docs" / "FINAL_HASH_MANIFEST.json").write_text(json.dumps({"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "files": files}, indent=1), encoding="utf-8")
print(len(files), "files hashed")
