"""T18: build TW_FINCH_Group22_review.zip OUTSIDE the repository.

Usage: python scripts/make_review_zip.py <verify_dir> [<out_zip>]
Contents: submission/ (fresh copy of the submission folder), report_source/overleaf_TW_FINCH.zip, AUDIT.md,
result_tables/ (summary CSVs, reconciliation, paired effects, T15 evidence), NOTEBOOK_RUN_SUMMARY.md (sanitised:
step, exit code, minutes only), WANDB_RUN_MANIFEST.csv + WANDB_SYNC_ALLOWLIST.txt + scan summary.
Excluded: raw/processed data, virtual environments, W&B folders, credentials, full logs, private notes.
"""
import json
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VER = Path(sys.argv[1]).resolve()
OUT = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else ROOT.parent / "TW_FINCH_Group22_review.zip"
SUB = ROOT.parent / "TW_FINCH_Group22_submission"
BANC = {".venv", "venv", "wandb", "logs", "tools", "__pycache__", ".git"}
BAN = (".venv", "venv", "wandb", "logs", "data/raw", "data/processed", "tools", "__pycache__", ".git/", "DEFENSE", "handoff")
SECRET = [rb"api[_-]?key\s*[:=]\s*['\"][A-Za-z0-9]{16,}", rb"wandb_[A-Za-z0-9]{20,}", rb"ghp_[A-Za-z0-9]{30,}", rb"nguyen" + rb"anhtuan",
          rb"@gmail" + rb"\.com", rb"BEGIN (?:RSA|OPENSSH) PRIVATE KEY", rb"[A-Za-z]:\\\\Users\\\\", ("Khai thác dữ liệu và ứng dụng" + " - 24KHMT1").encode()]
assert SUB.exists() and (SUB / ".twfinch_submission").exists(), "build the submission first (scripts/make_submission.py)"
items = []  # (arcname, bytes)


def add(arc, data):
    parts = arc.split("/")
    if any(c in BANC for c in parts) or "DEFENSE" in arc or "handoff" in arc or "/data/raw" in arc or "/data/processed" in arc:
        raise SystemExit(f"banned path {arc}")
    for p in SECRET:
        if re.search(p, data, flags=re.I):
            raise SystemExit(f"secret/private pattern {p!r} in {arc}")
    items.append((arc, data))


for f in sorted(SUB.rglob("*")):
    if f.is_file() and ".git" not in f.relative_to(SUB).parts and f.name != ".twfinch_submission":
        add("submission/" + f.relative_to(SUB).as_posix(), f.read_bytes())
add("report_source/overleaf_TW_FINCH.zip", (ROOT / "report/build/overleaf_TW_FINCH.zip").read_bytes())
add("AUDIT.md", (ROOT / "docs/AUDIT.md").read_bytes())
for pat in ("results/**/*summary*.csv", "results/**/*reconciliation*.csv", "results/T08C_paired_effects/*.csv", "results/T15_reconciliation/*.json",
            "results/runtime.json", "docs/RECONCILIATION.md", "docs/FREEZE.md", "docs/WANDB_*"):
    for f in sorted(ROOT.glob(pat)):
        if f.is_file():
            add("result_tables/" + f.relative_to(ROOT).as_posix(), f.read_bytes())
ck = json.loads((VER / "checklist.json").read_text(encoding="utf-8"))
L = ["# Tóm tắt lần chạy sạch (đã lược bỏ đường dẫn, tên máy, log đầy đủ)", "", "| Bước | Exit | Phút |", "|---|---|---|"]
L += [f"| {k} | {v['exit']} | {v['sec']/60:.1f} |" for k, v in ck.items()]
cmp = VER / "outputs" / "compare_results.json"
if cmp.exists():
    c = json.loads(cmp.read_text(encoding="utf-8"))
    L += ["", f"So sánh với bằng chứng trước: {c['files']} tệp, {c['identical']} giống hệt (bỏ trường thời gian), drift={len(c['drift'])}, json_diff={len(c['json_diff'])}."]
add("NOTEBOOK_RUN_SUMMARY.md", ("\n".join(L) + "\n").encode("utf-8"))
if OUT.exists():
    OUT.rename(OUT.with_name(OUT.stem + "_prev.zip"))
with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
    for arc, data in items:
        z.writestr(arc, data)
with zipfile.ZipFile(OUT) as z:
    assert z.testzip() is None
    names = z.namelist()
print(f"{OUT}  {OUT.stat().st_size/1e6:.1f} MB  {len(names)} entries")
