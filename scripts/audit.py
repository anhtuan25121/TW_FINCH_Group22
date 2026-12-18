"""T13 audit: reproducible checks with PASS/FAIL/BLOCKED evidence -> docs/AUDIT.md.

Usage: .venv\\Scripts\\python -X utf8 scripts\\audit.py [--fresh-venv] [--run-notebooks] [--clean-run <verify_dir>]\n\n--run-notebooks re-runs notebooks IN PLACE (overwrites results/); the T16 clean execution instead uses an isolated copy\n(see TW_FINCH_verify_*/run_clean.py) and is attached with --clean-run.

Checks: fresh venv install + pip check (optional), pytest, marimo check, clean execution
of every notebook in its own process (optional; results are regenerated), freeze hashes,
numbers in Report.pdf vs results, simulated clean git staging in a temporary copy
(file list, sizes, secret patterns), README links, W&B privacy scan.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PY = str(ROOT / ".venv" / "Scripts" / "python.exe")
ROWS = []


def rec(name, status, evidence):
    ROWS.append((name, status, evidence))
    print(f"[{status}] {name}: {evidence[:200]}")


def run(cmd, cwd=ROOT, timeout=7200):
    t0 = time.time()
    r = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, encoding="utf-8", errors="replace",
                       timeout=timeout)
    return r.returncode, (r.stdout + r.stderr), time.time() - t0


def check_fresh_venv():
    d = Path(tempfile.mkdtemp(prefix="twf_venv_"))
    try:
        code, out, _ = run([sys.executable, "-m", "venv", str(d / "v")])
        vpy = str(d / "v" / "Scripts" / "python.exe")
        code, out, sec = run([vpy, "-m", "pip", "install", "-q", "-r", str(ROOT / "requirements.txt")], timeout=3600)
        if code:
            return rec("fresh venv install", "FAIL", out[-500:])
        code2, out2, _ = run([vpy, "-m", "pip", "check"])
        rec("fresh venv install + pip check", "PASS" if code2 == 0 else "FAIL", f"{sec:.0f}s; {out2.strip()[:200]}")
        code3, out3, _ = run([vpy, "-m", "pytest", "-q", "tests"], timeout=3600)
        rec("pytest in fresh venv", "PASS" if code3 == 0 else "FAIL", out3.strip().splitlines()[-1] if out3.strip() else "")
    finally:
        shutil.rmtree(d, ignore_errors=True)


def check_tests():
    code, out, _ = run([PY, "-m", "pip", "check"])
    rec("pip check (.venv)", "PASS" if code == 0 else "FAIL", out.strip())
    code, out, sec = run([PY, "-m", "pytest", "-q", "tests"])
    rec("pytest (.venv)", "PASS" if code == 0 else "FAIL", f"{out.strip().splitlines()[-1]} ({sec:.0f}s)")
    nbs = sorted(str(p) for p in (ROOT / "notebooks").glob("*.py"))
    code, out, _ = run([str(ROOT / ".venv" / "Scripts" / "marimo.exe"), "check", *nbs])
    rec("marimo check", "PASS" if code == 0 and not out.strip() else "FAIL", out.strip() or "no issues")


def check_notebooks():
    for nb in sorted((ROOT / "notebooks").glob("*.py")):
        code, out, sec = run([PY, "-X", "utf8", str(nb)], timeout=10800)
        rec(f"clean run {nb.name}", "PASS" if code == 0 else "FAIL", f"exit {code}, {sec/60:.1f} min" + ("" if code == 0 else out[-400:]))


def check_freeze():
    from src.utils import file_sha256

    txt = (ROOT / "docs" / "FREEZE.md").read_text(encoding="utf-8")
    bad = []
    latest = dict(re.findall(r"`([^`]+\.(?:py|md))`: `([0-9a-f]{64})`", txt))  # deviations override
    for f, h in latest.items():
        if file_sha256(ROOT / f) != h:
            bad.append(f)
    rec("freeze hashes unchanged", "PASS" if not bad else "FAIL", "changed after freeze: " + ", ".join(bad) if bad else "all frozen files match")


def check_pdf_numbers():
    from pypdf import PdfReader
    import pandas as pd

    pdf = ROOT / "Report.pdf"
    if not pdf.exists():
        return rec("Report.pdf numbers", "FAIL", "Report.pdf missing")
    text = " ".join(p.extract_text() for p in PdfReader(str(pdf)).pages)
    text = re.sub(r"\s+", " ", text)
    he = pd.read_csv(ROOT / "results/T06_hollywood/T06_HE_summary.csv").set_index("name")
    ya = pd.read_csv(ROOT / "results/T07_yti/T07_YTI-A_summary.csv").set_index("name")
    g = pd.read_csv(ROOT / "results/T09_gesture/T09_GES_summary.csv").set_index("name")
    want = {"HE twfinch MoF": f"{he.loc['T06-HE-twfinch-avg','mof']:.1f}", "HE twfinch IoU": f"{he.loc['T06-HE-twfinch-avg','iou']:.1f}",
            "HE gt IoU": f"{he.loc['T06-HE-twfinch-gt','iou']:.1f}", "YTI-A MoF": f"{ya.loc['T07-YTI-A-twfinch-avg','mof']:.1f}",
            "Gesture MoF": f"{g.loc['T09-GES-twfinch-avg','mof']:.1f}"}
    miss = [k for k, v in want.items() if v not in text]
    rec("Report.pdf numbers = results", "PASS" if not miss else "FAIL", "missing: " + ", ".join(miss) if miss else json.dumps(want, ensure_ascii=False))
    from pypdf import PdfReader as R

    n = len(R(str(pdf)).pages)
    rd = R(str(pdf))
    body = None
    try:
        import pymupdf  # optional (not in requirements.txt): precise heading position

        doc = pymupdf.open(str(pdf))
        for i, pg in enumerate(doc):
            hit = [b for b in pg.get_text("blocks") if (lambda s: s == "TÀI LIỆU THAM KHẢO" or (s.startswith("TÀI LIỆU") and len(s) < 24))(re.sub(r"\s+", " ", b[4]).strip().upper())]
            if hit:
                b = hit[0]
                col = 0 if b[0] < pg.rect.width / 2 else 1
                body = i + (col + b[1] / pg.rect.height) / 2
                break
    except ImportError:
        for i, pg in enumerate(rd.pages):
            if "THAM KHẢO" in (pg.extract_text() or "").upper():
                body = i + 0.5  # coarse estimate without pymupdf
                break
    ok = body is not None and 10 <= body <= 15.5
    rec("report length", "PASS" if ok else "FAIL", f"{n} pages total; main body ~{body:.1f} pages before references" if body is not None else f"{n} pages; no references heading")


SUBMIT = ["README.md", "Report.pdf", "requirements.txt", "paper", "notebooks", "src", "tests", "scripts", "results", "report", "docs",
          "data/CHECKSUMS.json", "data/gesture", ".gitignore", ".gitattributes", "conftest.py"]
SECRET = [rb"api[_-]?key\s*[:=]\s*['\"][A-Za-z0-9]{16,}", rb"wandb_[A-Za-z0-9]{20,}", rb"ghp_[A-Za-z0-9]{30,}",
          rb"nguyen" + rb"anhtuan", rb"@gmail" + rb"\.com", rb"C:\\\\Users\\\\Window", rb"BEGIN (?:RSA|OPENSSH) PRIVATE KEY"]


def check_staging():
    tmp = Path(tempfile.mkdtemp(prefix="twf_stage_"))
    try:
        dst = tmp / "repo"
        dst.mkdir()
        for s in SUBMIT:
            p = ROOT / s
            if p.is_dir():
                shutil.copytree(p, dst / s, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "__marimo__"))
            elif p.exists():
                (dst / s).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, dst / s)
        run(["git", "init", "-q"], cwd=dst)
        run(["git", "add", "-A"], cwd=dst)
        code, out, _ = run(["git", "ls-files"], cwd=dst)
        files = [l for l in out.splitlines() if l.strip()]
        sizes = {f: (dst / f).stat().st_size for f in files}
        big = {f: s for f, s in sizes.items() if s > 20 * 1024 * 1024}
        hits = []
        for f in files:
            b = (dst / f).read_bytes()
            for pat in SECRET:
                if re.search(pat, b, flags=re.I):
                    hits.append(f"{f}:{pat.decode()[:20]}")
        forbidden = [f for f in files if re.search(r"(^|/)(CLAUDE\.md|TW_FINCH_MASTER\.md|DEFENSE|\.env|data/raw|tools/|logs/)", f)]
        total = sum(sizes.values())
        rec("simulated git staging", "PASS" if not big and not hits and not forbidden else "FAIL",
            f"{len(files)} files, {total/1e6:.1f} MB; >20MB: {big or 'none'}; secrets: {hits or 'none'}; forbidden: {forbidden or 'none'}")
        need = ["README.md", "Report.pdf", "requirements.txt", "paper/paper.pdf", "src/model.py", "src/utils.py", "src/metrics.py"]
        miss = [n for n in need if n not in files] + ([] if any(f.startswith("notebooks/") for f in files) else ["notebooks/"])
        rec("required submission files", "PASS" if not miss else "FAIL", "missing: " + ", ".join(miss) if miss else "all present")
        (ROOT / "docs" / "STAGING_FILES.txt").write_text("\n".join(f"{sizes[f]:>10}  {f}" for f in files), encoding="utf-8")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def check_links_and_pdf():
    h = hashlib.sha256((ROOT / "paper" / "paper.pdf").read_bytes()).hexdigest()
    rec("paper.pdf SHA-256", "PASS" if h == "349e71c70e55c961537a9fbb8cf413bcbbe402896c783c0140388bd5fa8b1201" else "FAIL", h)
    links = json.loads((ROOT / "docs" / "links.json").read_text()) if (ROOT / "docs" / "links.json").exists() else {}
    for k in ("github", "wandb_project"):
        rec(f"public link: {k}", "BLOCKED" if not links.get(k) else "PASS",
            links.get(k) or "not published (needs team authorization/account); README shows 'chưa xuất bản'")
    rec("public Molab links", "BLOCKED" if not links.get("molab") else "PASS", "not published (needs team molab account)" if not links.get("molab") else str(links["molab"]))
    code, out, _ = run([PY, str(ROOT / "scripts" / "wandb_privacy_check.py")])
    rec("W&B privacy scan (offline runs)", "PASS" if code == 0 else "FAIL", out.strip().splitlines()[0] if out.strip() else "")


def check_tex():
    st = ROOT / "docs" / "REPORT_STATUS.json"
    pdf = ROOT / "Report.pdf"
    ok = False
    if st.exists() and pdf.exists():
        d = json.loads(st.read_text(encoding="utf-8"))
        ok = d.get("compiled_with_xelatex") and d.get("report_pdf_sha256") == hashlib.sha256(pdf.read_bytes()).hexdigest()
        if ok:
            rec("TeX compilation", "PASS", f"Report.pdf compiled with XeLaTeX on Overleaf (team-provided PDF, validated by install_compiled_pdf.py): {d['pages_total']} pages, body ~{d['body_pages']}")
    if not ok:
        rec("TeX compilation", "BLOCKED", "no compiled XeLaTeX PDF installed yet (docs/REPORT_STATUS.json absent or stale); Report.pdf is the ReportLab fallback. "
            "Compile report/build/overleaf_TW_FINCH.zip on Overleaf and run scripts/install_compiled_pdf.py")
    import zipfile

    z = ROOT / "report" / "build" / "overleaf_TW_FINCH.zip"
    if not z.exists():
        return rec("Overleaf package", "FAIL", "missing")
    zf = zipfile.ZipFile(z)
    names = zf.namelist()
    bad = [n for n in names if n.startswith("/") or ".." in n.split("/") or "\\" in n]
    tex = zf.read("main.tex").decode("utf-8") if "main.tex" in names else ""
    figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex)
    miss = [g for g in figs if g not in names and f"figures/{g}" not in names]
    cites = set(k.strip() for m in re.findall(r"\\cite\{([^}]+)\}", tex) for k in m.split(","))
    bib = set(re.findall(r"\\bibitem\{([^}]+)\}", tex))
    ok = zf.testzip() is None and "main.tex" in names and not bad and not miss and not (cites - bib)
    rec("Overleaf package", "PASS" if ok else "FAIL",
        f"{z.stat().st_size} B; {len(names)} entries; main.tex at root={'main.tex' in names}; figures {len(figs)} (missing {miss}); "
        f"cite keys {len(cites)} (undefined {sorted(cites - bib)}); unsafe paths {bad}; testzip={zf.testzip()}")


def check_clean_run(d):
    """Evidence of the clean execution driver (venv, pip check, pytest, marimo check, notebooks in fresh processes)."""
    d = Path(d)
    ck = json.loads((d / "checklist.json").read_text(encoding="utf-8"))
    for k, v in ck.items():
        rec(f"clean run: {k}", "PASS" if v["exit"] == 0 else "FAIL", f"exit {v['exit']}, {v['sec']/60:.1f} min, ended {v['end']}")
    need = ["venv", "pip_install", "pip_check", "pytest", "marimo_check", "raw_sha256", "cache_data"] + [f"nb_{n}" for n in
            ("01_hollywood", "02_yti", "03_ablation", "04_gesture", "05_k_sensitivity")]
    miss = [n for n in need if n not in ck]
    rec("clean run complete", "PASS" if not miss else "FAIL", "all steps present" if not miss else "missing: " + ", ".join(miss))
    cmp = d / "outputs" / "compare_results.json"
    if cmp.exists():
        c = json.loads(cmp.read_text(encoding="utf-8"))
        rec("clean results vs prior evidence", "PASS" if not c["drift"] and not c["json_diff"] and not c["missing_in_new"] else "FAIL",
            f"{c['files']} files compared, {c['identical']} identical (runtime fields ignored), drift={len(c['drift'])}, json_diff={len(c['json_diff'])}, missing={len(c['missing_in_new'])}")


def main():
    fresh = "--fresh-venv" in sys.argv
    if fresh:
        check_fresh_venv()
    check_tests()
    if "--run-notebooks" in sys.argv:
        check_notebooks()
    check_freeze()
    check_pdf_numbers()
    check_staging()
    check_links_and_pdf()
    check_tex()
    if "--clean-run" in sys.argv:
        check_clean_run(sys.argv[sys.argv.index("--clean-run") + 1])
    L = ["# AUDIT (T13) — sinh bởi scripts/audit.py", "", f"Thời điểm: {time.strftime('%Y-%m-%d %H:%M:%S')} (giờ máy, +07)", "",
         "| Kiểm tra | Trạng thái | Bằng chứng |", "|---|---|---|"]
    L += [f"| {n} | **{s}** | {e.replace('|', '/').replace(chr(10), ' ')} |" for n, s, e in ROWS]
    L += ["", "Rubric (tự đánh giá, không phải điểm chính thức): Phần A 45% → báo cáo Mục I–IV; Phần B 50% → T06/T07 (tái lập + đối chiếu), "
          "T08 (ablation), T09 (tập mới); 5% → W&B (offline, chờ công khai), chất lượng báo cáo/mã."]
    prev = (ROOT / "docs" / "AUDIT.md")
    if prev.exists() and not fresh:
        old = prev.read_text(encoding="utf-8")
        keep = [l for l in old.splitlines() if l.startswith("| fresh venv") or l.startswith("| pytest in fresh") or l.startswith("| clean run")]
        if keep:
            L += ["", "## Kết quả từ lần chạy đầy đủ trước (giữ lại)", "", "| Kiểm tra | Trạng thái | Bằng chứng |", "|---|---|---|"] + keep
    prev.write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
