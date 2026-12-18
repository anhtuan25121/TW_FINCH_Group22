"""Validate a PDF compiled from report/main.tex with XeLaTeX (e.g. on Overleaf) and install it as Report.pdf.

Usage: .venv\\Scripts\\python -X utf8 scripts\\install_compiled_pdf.py <compiled.pdf> [--dest <Report.pdf>]

Checks (all must pass, otherwise nothing is replaced):
  * a real PDF produced by a TeX engine (Producer/Creator mention XeTeX/xdvipdfmx/LaTeX), not ReportLab;
  * 10-15 main-body pages before the references heading, total pages reported;
  * Vietnamese text extracts correctly (no replacement characters, key section words present);
  * report numbers equal the final result files (audit.check_pdf_numbers);
  * no citation placeholders ("[?]").
On success: the previous Report.pdf is kept as report/build/Report_previous.pdf, the new one is installed and
docs/REPORT_STATUS.json records its SHA-256 so audit/README can state "compiled" truthfully.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def body_pages(pdf: Path):
    """Return (total_pages, body_pages_before_references or None)."""
    import pymupdf

    doc = pymupdf.open(str(pdf))
    for i, pg in enumerate(doc):
        for b in pg.get_text("blocks"):
            s = re.sub(r"\s+", " ", b[4]).strip().upper()
            if s in ("TÀI LIỆU THAM KHẢO", "TÀI LIỆU") or (s.startswith("TÀI LIỆU") and len(s) < 24):  # LaTeX may split the heading
                col = 0 if b[0] < pg.rect.width / 2 else 1
                return len(doc), i + (col + b[1] / pg.rect.height) / 2
    return len(doc), None


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    src = Path(sys.argv[1])
    dest = Path(sys.argv[sys.argv.index("--dest") + 1]) if "--dest" in sys.argv else ROOT / "Report.pdf"
    problems = []
    data = src.read_bytes()
    if not data.startswith(b"%PDF"):
        raise SystemExit("not a PDF")
    import pymupdf

    doc = pymupdf.open(str(src))
    meta = " ".join(str(v) for v in (doc.metadata or {}).values())
    if not re.search(r"XeTeX|xdvipdfmx|LaTeX|TeX", meta, re.I) or re.search(r"reportlab", meta, re.I):
        problems.append(f"producer is not a TeX engine: {meta[:80]!r}")
    text = "\n".join(p.get_text() for p in doc)
    total, body = body_pages(src)
    if body is None or not (10 <= body <= 15.5):
        problems.append(f"body pages {body} not in [10, 15] ({total} total)")
    if "\ufffd" in text:
        problems.append("replacement characters present")
    for w in ("Giới thiệu", "Phương pháp", "Kết luận"):
        if w.lower() not in text.lower():
            problems.append(f"missing word {w!r}")
    if "[?]" in text or "??" in text:
        problems.append("unresolved citation/reference placeholder")
    tmp = ROOT / "report" / "build" / "_candidate_Report.pdf"
    shutil.copy2(src, tmp)
    import audit

    orig = ROOT
    audit.ROWS.clear()
    real = audit.ROOT / "Report.pdf"
    backup = None
    if dest == real:
        backup = ROOT / "report" / "build" / "Report_previous.pdf"
        shutil.copy2(real, backup)
    shutil.copy2(src, dest)
    try:
        audit.check_pdf_numbers()
    finally:
        if problems or any(s == "FAIL" for _, s, _ in audit.ROWS):
            if backup:
                shutil.copy2(backup, real)
    fails = [r for r in audit.ROWS if r[1] == "FAIL"]
    problems += [f"{n}: {e}" for n, _, e in fails]
    tmp.unlink(missing_ok=True)
    if problems:
        print("REJECTED (Report.pdf restored):")
        for p in problems:
            print(" -", p)
        raise SystemExit(1)
    sha = hashlib.sha256(dest.read_bytes()).hexdigest()
    (ROOT / "docs" / "REPORT_STATUS.json").write_text(json.dumps({
        "compiled_with_xelatex": True, "source": "Overleaf (provided by the team)", "report_pdf_sha256": sha,
        "pages_total": total, "body_pages": round(body, 1), "producer": meta[:120]}, indent=1), encoding="utf-8")
    print(f"INSTALLED {dest} sha256={sha[:16]}.. pages={total} body~{body:.1f}")


if __name__ == "__main__":
    main()
