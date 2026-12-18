"""Build the report from one content source into two outputs.

* report/main.tex - editable IEEEtran (conference) LaTeX source.
* report/build/Report_reportlab_preview.pdf - quick ReportLab preview of the same content
                    (NOT the deliverable). The deliverable Report.pdf is the PDF compiled from
                    main.tex with XeLaTeX on Overleaf; this script never overwrites Report.pdf.

Layout utility reused from the team's earlier FINCH report (generic block -> LaTeX/PDF
emitter); all content is new and lives in report/content.py.

Usage:  .venv\\Scripts\\python report\\build_report.py
Both outputs are generated from report/content.py, and every result table is read
from results/*.csv at build time (no hand-typed numbers).
"""
from __future__ import annotations

import io
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "report"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FIG = ROOT / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- inline markup
GREEK = {r"\kappa": "κ", r"\mu": "μ", r"\Gamma": "Γ", r"\gamma": "γ", r"\sigma": "σ", r"\Delta": "Δ",
         r"\alpha": "α", r"\beta": "β", r"\lambda": "λ", r"\pi": "π", r"\varepsilon": "ε", r"\theta": "θ"}
SYMS = {r"\le": "≤", r"\ge": "≥", r"\ne": "≠", r"\in": "∈", r"\notin": "∉", r"\lfloor": "⌊", r"\rfloor": "⌋",
        r"\lceil": "⌈", r"\rceil": "⌉", r"\cdot": "·", r"\times": "×", r"\sum": "∑", r"\to": "→",
        r"\rightarrow": "→", r"\Rightarrow": "⇒", r"\lor": "∨", r"\land": "∧", r"\forall": "∀", r"\approx": "≈",
        r"\infty": "∞", r"\sqrt": "√", r"\subseteq": "⊆", r"\supseteq": "⊇", r"\cup": "∪", r"\ldots": "…",
        r"\dots": "…", r"\log": "log", r"\min": "min", r"\max": "max", r"\arg": "arg", r"\neq": "≠",
        r"\mid": "|", r"\{": "{", r"\}": "}", r"\,": " ", r"\;": " ", r"\quad": "  ", r"\%": "%", r"\leq": "≤",
        r"\geq": "≥", r"\emptyset": "∅", r"\iff": "⇔", r"\lvert": "|", r"\rvert": "|", r"\sim": "∼",
        r"\propto": "∝", r"\setminus": "∖", r"\prime": "′", r"\circ": "∘", r"\exists": "∃"}


def _math_to_rl(m: str) -> str:
    """Convert a small LaTeX math subset to ReportLab paragraph markup.

    Args:
        m: math source without dollars.
    Returns:
        markup string using the CambriaMath font, <sub> and <super>.
    """
    s = m
    s = re.sub(r"\\mathbb\{R\}", "ℝ", s)
    s = re.sub(r"\\mathcal\{O\}", "O", s)
    s = re.sub(r"\\mathcal\{([A-Z])\}", lambda g: {"L": "ℒ", "C": "𝒞", "G": "𝒢"}.get(g.group(1), g.group(1)), s)
    s = re.sub(r"\\(?:text|mathrm|operatorname|textrm)\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\(?:mathbf|boldsymbol)\{([^{}]*)\}", r"<b>\1</b>", s)
    s = re.sub(r"\\hat\{([^{}]*)\}", lambda g: g.group(1) + "\u0302", s)
    s = re.sub(r"\\bar\{([^{}]*)\}", lambda g: g.group(1) + "\u0304", s)
    s = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"(\1)/(\2)", s)
    for k in sorted({**GREEK, **SYMS}, key=len, reverse=True):
        s = re.sub(re.escape(k) + r"(?![A-Za-z])", {**GREEK, **SYMS}[k], s)
    s = s.replace("&", "&amp;").replace("<b>", "\x01").replace("</b>", "\x02")
    s = s.replace("<", "&lt;").replace(">", "&gt;").replace("\x01", "<b>").replace("\x02", "</b>")

    def scr(text, tag):
        out, i = [], 0
        while i < len(text):
            c = text[i]
            if c in "_^" and i + 1 < len(text):
                t = "sub" if c == "_" else "super"
                if text[i + 1] == "{":
                    depth, j = 1, i + 2
                    while j < len(text) and depth:
                        depth += {"{": 1, "}": -1}.get(text[j], 0)
                        j += 1
                    inner = scr(text[i + 2:j - 1], t)
                    i = j
                else:
                    inner, i = text[i + 1], i + 2
                out.append(f"<{t}>{inner}</{t}>")
            else:
                if c not in "{}":
                    out.append(c)
                i += 1
        return "".join(out)

    s = scr(s, None)
    return f'<font name="CambriaMath">{s}</font>'


def inline_rl(text: str, refnum) -> str:
    """Paragraph text to ReportLab markup (math, bold, italic, code, citations).

    Args:
        text: source text.
        refnum: function key -> citation number.
    Returns:
        markup string.
    """
    text = resolve_refs(text, tex=False)
    parts = re.split(r"(\$[^$]+\$)", text)
    out = []
    for p in parts:
        if p.startswith("$") and p.endswith("$") and len(p) > 1:
            out.append(_math_to_rl(p[1:-1]))
            continue
        p = p.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        p = re.sub(r"\[@([^\]]+)\]", lambda g: "[" + ", ".join(str(refnum(k.strip().lstrip("@"))) for k in g.group(1).split(";")) + "]", p)
        p = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", p)
        p = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<i>\1</i>", p)
        p = re.sub(r"`([^`]+)`", r'<font name="Consolas" size="7.5">\1</font>', p)
        out.append(p)
    return "".join(out)


def _tex_escape(t: str) -> str:
    """Escape LaTeX specials in plain text.

    Args:
        t: text.
    Returns:
        escaped text.
    """
    rep = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
           "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return "".join(rep.get(c, c) for c in t)


def inline_tex(text: str) -> str:
    """Paragraph text to LaTeX.

    Args:
        text: source text.
    Returns:
        LaTeX string.
    """
    text = resolve_refs(text, tex=True)
    parts = re.split(r"(\$[^$]+\$)", text)
    out = []
    for p in parts:
        if p.startswith("$") and p.endswith("$") and len(p) > 1:
            out.append(p)
            continue
        refs_ = []

        def keepr(g):
            refs_.append(g.group(0))
            return f"\x04{len(refs_)-1}\x04"

        p = re.sub(r"\\ref\{[^}]+\}", keepr, p)
        codes = []

        def keep(g):
            codes.append(g.group(1))
            return f"\x00{len(codes)-1}\x00"

        p = re.sub(r"`([^`]+)`", keep, p)
        cites = []

        def keepc(g):
            cites.append(g.group(1))
            return f"\x03{len(cites)-1}\x03"

        p = re.sub(r"\[@([^\]]+)\]", keepc, p)
        p = _tex_escape(p)
        p = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", p)
        p = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"\\emph{\1}", p)
        p = re.sub(r"\x00(\d+)\x00", lambda g: r"\texttt{" + _tex_escape(codes[int(g.group(1))]) + "}", p)
        p = re.sub(r"\x03(\d+)\x03", lambda g: r"\cite{" + ",".join(k.strip().lstrip("@") for k in cites[int(g.group(1))].split(";")) + "}", p)
        p = re.sub(r"\x04(\d+)\x04", lambda g: refs_[int(g.group(1))], p)
        out.append(p)
    return "".join(out)


def render_equation(tex: str, idx: int) -> Path:
    """Render a display equation with matplotlib mathtext.

    Args:
        tex: math source (mathtext subset).
        idx: equation number (file name).
    Returns:
        PNG path.
    """
    path = FIG / f"eq_{idx:02d}.png"
    for a, b in ((r"\iff", r"\Leftrightarrow"), (r"\lor", r"\vee"), (r"\le ", r"\leq "), (r"\neq", r"\neq")):
        tex = tex.replace(a, b)
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0, 0, f"${tex}$", fontsize=10.5, math_fontfamily="stix")
    fig.savefig(path, dpi=400, bbox_inches="tight", pad_inches=0.02, transparent=True)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- emitters
def collect_refs(blocks, refs):
    """Number references by order of first citation.

    Args:
        blocks: content blocks.
        refs: dict key -> reference text.
    Returns:
        ordered list of keys.
    """
    order = []
    for b in blocks:
        for t in _texts(b):
            for g in re.findall(r"\[@([^\]]+)\]", t):
                for k in g.split(";"):
                    k = k.strip().lstrip("@")
                    if k not in refs:
                        raise KeyError(f"unknown reference {k}")
                    if k not in order:
                        order.append(k)
    for k in refs:  # uncited references are not allowed in IEEE style
        if k not in order:
            raise KeyError(f"reference {k} never cited")
    return order


def _texts(b):
    kind = b[0]
    if kind in ("p", "h1", "h2", "h3", "abstract", "keywords"):
        return [b[1]]
    if kind in ("ul", "ol"):
        return list(b[1])
    if kind == "table":
        return [b[1]] + [c for row in b[3] for c in row] + list(b[2])
    if kind == "fig":
        return [b[2]]
    if kind == "algo":
        return [b[1]] + list(b[2])
    return []


def _roman(n):
    out = ""
    for v, r in ((10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")):
        while n >= v:
            out += r; n -= v
    return out


ROMAN = [_roman(i) for i in range(1, 60)]


def number_labels(blocks):
    """Assign display numbers to figure, table and equation labels in order.

    Args:
        blocks: content blocks (main body followed by appendix).
    Returns:
        dict "fig:x"/"tab:x"/"eq:x" -> display string.
    """
    nums, cf, ct, ce = {}, 0, 0, 0
    for b in blocks:
        if b[0] == "fig":
            cf += 1
            nums[f"fig:{b[3]}"] = str(cf)
        elif b[0] == "table":
            ct += 1
            nums[f"tab:{b[4]}"] = ROMAN[ct - 1]
        elif b[0] == "eq":
            ce += 1
            nums[f"eq:{b[2]}"] = str(ce)
    return nums


LABELS = {}


def resolve_refs(text: str, tex: bool) -> str:
    """Replace @fig:x / @tab:x / @eq:x by numbers (PDF) or \\ref (LaTeX).

    Args:
        text: source text.
        tex: LaTeX output when True.
    Returns:
        text with references resolved.
    Raises:
        KeyError: unknown label.
    """
    def rep(g):
        key = g.group(1)
        if key not in LABELS:
            raise KeyError(f"unknown label {key}")
        return ("\\ref{" + key + "}") if tex else LABELS[key]

    return re.sub(r"@((?:fig|tab|eq):[A-Za-z0-9_]+)", rep, text)


_TEX_UNICODE = {"–": "--", "—": "---", "“": "``", "”": "''", "†": r"\ensuremath{\dagger}", "²": r"\ensuremath{^{2}}",
                "³": r"\ensuremath{^{3}}", "₂": r"\ensuremath{_{2}}", "Δ": r"\ensuremath{\Delta}", "±": r"\ensuremath{\pm}",
                "→": r"\ensuremath{\rightarrow}", "←": r"\ensuremath{\leftarrow}", "↔": r"\ensuremath{\leftrightarrow}",
                "×": r"\ensuremath{\times}", "κ": r"\ensuremath{\kappa}", "Γ": r"\ensuremath{\Gamma}", "σ": r"\ensuremath{\sigma}",
                "≥": r"\ensuremath{\geq}", "≤": r"\ensuremath{\leq}", "≠": r"\ensuremath{\neq}", "≈": r"\ensuremath{\approx}",
                "−": r"\ensuremath{-}", "·": r"\ensuremath{\cdot}", "∅": r"\ensuremath{\emptyset}", "μ": r"\ensuremath{\mu}"}


def _plain(s) -> str:
    """Rough printable text of a LaTeX/markup cell (for width estimates only)."""
    return re.sub(r"\\[A-Za-z]+|[${}\\]", "", str(s))


def tex_table(cap, head, rows, label) -> str:
    """LaTeX table that fits its column: tabularx with wrapping text columns.

    Short/numeric columns are right-aligned and sized to their content; all other
    columns are ragged-right X columns that wrap. The float is a single-column
    ``table`` when the estimated minimum width fits, else a full-width ``table*``.

    Args:
        cap: caption markup.
        head: header cells.
        rows: body rows.
        label: label suffix (tab:<label>).
    Returns:
        LaTeX source of the float.
    """
    n = len(head)
    need_chars, num = [], []
    for j in range(n):
        cells = [len(_plain(r[j])) for r in rows]
        words = [len(w) for w in _plain(head[j]).split()] or [0]
        num.append(j > 0 and max(cells, default=0) <= 9 and max(words) <= 9)
        need_chars.append(max(cells + words))
    n_text = sum(not x for x in num)
    size, wide = r"\footnotesize", True
    for sz, ch, is_wide in ((r"\footnotesize", 4.0, False), (r"\scriptsize", 3.5, False), (r"\footnotesize", 4.0, True)):
        need = sum(need_chars[j] * ch + 6 for j in range(n) if num[j]) + n_text * 70
        if need <= (500 if is_wide else 246):
            size, wide = sz, is_wide
            break
    spec = "".join("r" if num[j] else r">{\raggedright\arraybackslash}X" for j in range(n))
    env, w = ("table*", r"\textwidth") if wide else ("table", r"\columnwidth")
    body = " \\\\\n".join(" & ".join(inline_tex(str(c)) for c in r) for r in rows)
    return (rf"\begin{{{env}}}[t]\centering\caption{{{inline_tex(cap)}}}\label{{tab:{label}}}{size}\setlength{{\tabcolsep}}{{3pt}}"
            rf"\begin{{tabularx}}{{{w}}}{{{spec}}}\toprule " + " & ".join(inline_tex(h) for h in head) +
            r" \\ \midrule " + body + r" \\ \bottomrule\end{tabularx}" + rf"\end{{{env}}}")


def tex_unicode(s: str) -> str:
    """Replace symbols that pdflatex (utf8 + T5) cannot typeset in text mode.

    Args:
        s: LaTeX source.
    Returns:
        source where each mapped symbol is a command valid in text and math mode.
    """
    for k, v in _TEX_UNICODE.items():
        s = s.replace(k, v)
    return s


def write_overleaf_zip(tex: Path, out: Path) -> None:
    """Package main.tex and the figures it includes for upload to Overleaf.

    Args:
        tex: path of the generated main.tex.
        out: zip path (inside the gitignored report/build/).
    """
    import zipfile

    src = tex.read_text(encoding="utf-8")
    figs = sorted(set(re.findall(r"includegraphics(?:\[[^]]*\])?\{([^}]*)\}", src)))
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(tex, "main.tex")
        for f in figs:
            z.write(tex.parent / "figures" / f, f"figures/{f}")


def emit_tex(meta, blocks, refs, order, path: Path):
    """Write the IEEEtran LaTeX source.

    Args:
        meta: dict(title, authors).
        blocks: content blocks.
        refs: reference texts.
        order: citation order.
        path: output .tex path.
    """
    L = [r"% Compile with XeLaTeX (Overleaf: Menu > Compiler > XeLaTeX).", r"\documentclass[conference]{IEEEtran}",
         r"\usepackage{fontspec}", r"\setmainfont{TeX Gyre Termes}", r"\setmonofont{TeX Gyre Cursor}[Scale=MatchLowercase]",
         r"\usepackage[vietnamese]{babel}", r"\usepackage{amsmath,amssymb,graphicx,booktabs,tabularx,array,algorithm,algpseudocode,url}", r"\emergencystretch=2em",
         # Termes has no Greek / math symbols: route them to the math fonts so no glyph is missing under XeLaTeX.
         r"\usepackage{newunicodechar}",
         *[rf"\newunicodechar{{{ch}}}{{{rep}}}" for ch, rep in
           [("α", r"\ensuremath{\alpha}"), ("δ", r"\ensuremath{\delta}"), ("τ", r"\ensuremath{\tau}"), ("Σ", r"\ensuremath{\Sigma}"),
            ("ℓ", r"\ensuremath{\ell}"), ("∈", r"\ensuremath{\in}"), ("∞", r"\ensuremath{\infty}"), ("⌈", r"\ensuremath{\lceil}"),
            ("⌉", r"\ensuremath{\rceil}"), ("⌊", r"\ensuremath{\lfloor}"), ("⌋", r"\ensuremath{\rfloor}"), ("⁸", r"\textsuperscript{8}")]],
         r"\graphicspath{{figures/}}", r"\begin{document}", rf"\title{{{inline_tex(meta['title'])}}}",
         r"\author{" + r" \and ".join(rf"\IEEEauthorblockN{{{a}}}\IEEEauthorblockA{{{b}}}" for a, b in meta["authors"]) + "}",
         r"\maketitle"]
    eq = 0
    for b in blocks:
        k = b[0]
        if k == "abstract":
            L.append(r"\begin{abstract}" + inline_tex(b[1]) + r"\end{abstract}")
        elif k == "keywords":
            L.append(r"\begin{IEEEkeywords}" + inline_tex(b[1]) + r"\end{IEEEkeywords}")
        elif k == "h1":
            L.append(rf"\section{{{inline_tex(b[1])}}}")
        elif k == "h2":
            L.append(rf"\subsection{{{inline_tex(b[1])}}}")
        elif k == "h3":
            L.append(rf"\subsubsection{{{inline_tex(b[1])}}}")
        elif k == "p":
            L.append(inline_tex(b[1]) + "\n")
        elif k in ("ul", "ol"):
            env = "itemize" if k == "ul" else "enumerate"
            L.append(rf"\begin{{{env}}}" + "".join(r"\item " + inline_tex(i) for i in b[1]) + rf"\end{{{env}}}")
        elif k == "eq":
            eq += 1
            body = b[1]
            if r"\qquad" in body:  # two formulas side by side exceed one column: stack them under one number
                body = r"\begin{gathered}" + body.replace(r",\qquad", r",\\").replace(r"\qquad", r"\\") + r"\end{gathered}"
            L.append(r"\begin{equation}" + body + rf"\label{{eq:{b[2]}}}\end{{equation}}")
        elif k == "fig":
            env = "figure*" if (len(b) > 4 and b[4] == "wide") else "figure"
            w = r"\textwidth" if env == "figure*" else r"\columnwidth"
            L.append(rf"\begin{{{env}}}[t]\centering\includegraphics[width={w}]{{{Path(b[1]).name}}}"
                     rf"\caption{{{inline_tex(b[2])}}}\label{{fig:{b[3]}}}\end{{{env}}}")
        elif k == "table":
            _, cap, head, rows, label = b[:5]
            L.append(tex_table(cap, head, rows, label))
        elif k == "algo":
            L.append(r"\begin{algorithm}[t]\caption{" + inline_tex(b[1]) + r"}\begin{algorithmic}[1]" +
                     "".join(r"\State " + inline_tex(s) for s in b[2]) + r"\end{algorithmic}\end{algorithm}")
        elif k == "pagebreak":
            L.append(r"\clearpage")
    L.append(r"\begin{thebibliography}{99}")
    for key in order:
        L.append(rf"\bibitem{{{key}}} " + inline_tex(refs[key]))
    L.append(r"\end{thebibliography}")
    if meta.get("appendix"):
        L.append(r"\appendix")
        for b in meta["appendix"]:
            if b[0] == "h1":
                L.append(rf"\section{{{inline_tex(b[1])}}}")
            elif b[0] == "p":
                L.append(inline_tex(b[1]) + "\n")
            elif b[0] == "table":
                _, cap, head, rows, label = b[:5]
                L.append(tex_table(cap, head, rows, label))
    L.append(r"\end{document}")
    path.write_text(tex_unicode("\n".join(L)), encoding="utf-8")


def emit_pdf(meta, blocks, refs, order, path: Path):
    """Render the two-column IEEE-style PDF with ReportLab.

    Args:
        meta: dict(title, authors, appendix).
        blocks: content blocks.
        refs: reference texts.
        order: citation order.
        path: output PDF.
    Returns:
        dict with total pages and the page where References start.
    """
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import (BaseDocTemplate, CondPageBreak, Frame, FrameBreak, Image, KeepTogether,
                                    NextPageTemplate, PageBreak, PageTemplate, Paragraph, Spacer, Table, TableStyle)
    from reportlab.pdfbase.pdfmetrics import registerFontFamily

    F = "C:/Windows/Fonts/"
    pdfmetrics.registerFont(TTFont("TNR", F + "times.ttf"))
    pdfmetrics.registerFont(TTFont("TNR-B", F + "timesbd.ttf"))
    pdfmetrics.registerFont(TTFont("TNR-I", F + "timesi.ttf"))
    pdfmetrics.registerFont(TTFont("TNR-BI", F + "timesbi.ttf"))
    pdfmetrics.registerFont(TTFont("CambriaMath", F + "cambria.ttc", subfontIndex=1))
    pdfmetrics.registerFont(TTFont("Consolas", F + "consola.ttf"))
    registerFontFamily("TNR", normal="TNR", bold="TNR-B", italic="TNR-I", boldItalic="TNR-BI")
    registerFontFamily("CambriaMath", normal="CambriaMath", bold="CambriaMath", italic="CambriaMath", boldItalic="CambriaMath")

    refnum = {k: i + 1 for i, k in enumerate(order)}.__getitem__
    W, H = letter
    lm, rm, tm, bm, gap = 0.625 * inch, 0.625 * inch, 0.75 * inch, 1.0 * inch, 0.25 * inch
    colw = (W - lm - rm - gap) / 2
    body = ParagraphStyle("body", fontName="TNR", fontSize=10, leading=11.6, alignment=TA_JUSTIFY, firstLineIndent=10)
    nobody = ParagraphStyle("nb", parent=body, firstLineIndent=0)
    h1 = ParagraphStyle("h1", fontName="TNR", fontSize=10, leading=12, alignment=TA_CENTER, spaceBefore=8, spaceAfter=4)
    h2 = ParagraphStyle("h2", fontName="TNR-I", fontSize=10, leading=12, spaceBefore=5, spaceAfter=2)
    h3 = ParagraphStyle("h3", fontName="TNR-I", fontSize=10, leading=12, spaceBefore=3, spaceAfter=1)
    cap = ParagraphStyle("cap", fontName="TNR", fontSize=8, leading=9.4, alignment=TA_JUSTIFY)
    tcap = ParagraphStyle("tcap", parent=cap, alignment=TA_CENTER)
    cell = ParagraphStyle("cell", fontName="TNR", fontSize=7, leading=8, alignment=TA_LEFT)
    absr = ParagraphStyle("abs", fontName="TNR-B", fontSize=9, leading=10.4, alignment=TA_JUSTIFY)
    refst = ParagraphStyle("ref", fontName="TNR", fontSize=8, leading=9.4, leftIndent=14, firstLineIndent=-14, alignment=TA_LEFT)
    title = ParagraphStyle("t", fontName="TNR", fontSize=22, leading=26, alignment=TA_CENTER)
    auth = ParagraphStyle("a", fontName="TNR", fontSize=10, leading=12, alignment=TA_CENTER)

    state = {"ref_page": None, "algo": 0, "page": 0}

    def on_page(canv, doc):
        canv.saveState()
        canv.setFont("TNR", 8)
        canv.drawCentredString(W / 2, 0.5 * inch, str(doc.page))
        canv.restoreState()

    class Doc(BaseDocTemplate):
        def afterFlowable(self, f):
            if getattr(f, "_is_ref_head", False) and state["ref_page"] is None:
                state["ref_page"] = self.page

    doc = Doc(str(path), pagesize=letter, leftMargin=lm, rightMargin=rm, topMargin=tm, bottomMargin=bm,
              title=meta["title_plain"], author="; ".join(a for a, _ in meta["authors"]))
    title_h = 1.9 * inch
    first = [Frame(lm, H - tm - title_h, W - lm - rm, title_h, id="title", showBoundary=0),
             Frame(lm, bm, colw, H - tm - bm - title_h, id="c1"),
             Frame(lm + colw + gap, bm, colw, H - tm - bm - title_h, id="c2")]
    later = [Frame(lm, bm, colw, H - tm - bm, id="l1"), Frame(lm + colw + gap, bm, colw, H - tm - bm, id="l2")]
    doc.addPageTemplates([PageTemplate("first", first, onPage=on_page), PageTemplate("later", later, onPage=on_page)])

    story = [Paragraph(inline_rl(meta["title"], refnum), title), Spacer(1, 8)]
    story.append(Paragraph("<br/>".join(f"{a}<br/><i>{b}</i>" for a, b in meta["authors"]).replace("\\\\", "<br/>"), auth))
    story += [NextPageTemplate("later"), FrameBreak()]
    eq = 0

    def make_table(caption, head, rows, label):
        data = [[Paragraph("<b>" + inline_rl(h, refnum) + "</b>", cell) for h in head]]
        data += [[Paragraph(inline_rl(str(c), refnum), cell) for c in r] for r in rows]
        ncol = len(head)

        def plain(t):
            return re.sub(r"<[^>]+>", "", inline_rl(str(t), refnum))

        est = []
        for j in range(ncol):
            words = [w for r in [head] + rows for w in plain(r[j]).split()]
            longest_word = max((len(w) for w in words), default=1)
            longest_cell = max(len(plain(r[j])) for r in [head] + rows)
            est.append(max(longest_word + 1, min(longest_cell, 26) * 0.75, 3))
        tot = sum(est)
        widths = [colw * e / tot for e in est]
        t = Table(data, colWidths=widths, repeatRows=1)
        t.setStyle(TableStyle([("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black),
                               ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black),
                               ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black),
                               ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                               ("LEFTPADDING", (0, 0), (-1, -1), 1.5), ("RIGHTPADDING", (0, 0), (-1, -1), 1.5),
                               ("TOPPADDING", (0, 0), (-1, -1), 1), ("BOTTOMPADDING", (0, 0), (-1, -1), 1)]))
        tnum = state.setdefault("tab", 0) + 1
        state["tab"] = tnum
        roman = ROMAN[tnum - 1]
        head_part = [Spacer(1, 4), Paragraph(f"BẢNG {roman}", tcap), Paragraph(inline_rl(caption, refnum), tcap), Spacer(1, 2)]
        if len(rows) <= 18:
            return KeepTogether(head_part + [t, Spacer(1, 6)])
        return [KeepTogether(head_part + [Spacer(1, 1)]), t, Spacer(1, 6)]

    fignum = 0
    for b in blocks:
        k = b[0]
        if k == "abstract":
            story.append(Paragraph("<i>Tóm tắt</i>—" + inline_rl(b[1], refnum), absr))
        elif k == "keywords":
            story.append(Paragraph("<i>Từ khoá</i>—" + inline_rl(b[1], refnum), absr))
            story.append(Spacer(1, 4))
        elif k == "h1":
            story.append(CondPageBreak(0.9 * inch))
            story.append(Paragraph(inline_rl(b[1], refnum).upper(), h1))
        elif k == "h2":
            story.append(CondPageBreak(1.3 * inch))
            story.append(Paragraph(inline_rl(b[1], refnum), h2))
        elif k == "h3":
            story.append(Paragraph(inline_rl(b[1], refnum) + ":", h3))
        elif k == "p":
            story.append(Paragraph(inline_rl(b[1], refnum), body))
        elif k in ("ul", "ol"):
            for i, it in enumerate(b[1]):
                bullet = "•" if k == "ul" else f"{i+1})"
                story.append(Paragraph(f"{bullet} " + inline_rl(it, refnum), ParagraphStyle("li", parent=nobody, leftIndent=10, firstLineIndent=-8)))
        elif k == "eq":
            eq += 1
            img = render_equation(b[3] if len(b) > 3 else b[1], eq)
            from reportlab.lib.utils import ImageReader

            iw, ih = ImageReader(str(img)).getSize()
            sc = 72 / 400
            w, h = iw * sc, ih * sc
            if w > colw - 30:
                h, w = h * (colw - 30) / w, colw - 30
            t = Table([[Image(str(img), width=w, height=h), Paragraph(f"({eq})", ParagraphStyle("en", parent=nobody, alignment=2))]],
                      colWidths=[colw - 26, 26])
            t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("ALIGN", (0, 0), (0, 0), "CENTER"),
                                   ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0)]))
            story += [Spacer(1, 2), t, Spacer(1, 2)]
        elif k == "fig":
            fignum += 1
            from reportlab.lib.utils import ImageReader

            iw, ih = ImageReader(str(b[1])).getSize()
            w = colw
            h = ih * w / iw
            if h > 4.2 * inch:
                w, h = w * 4.2 * inch / h, 4.2 * inch
            story.append(KeepTogether([Spacer(1, 3), Image(str(b[1]), width=w, height=h), Spacer(1, 2),
                                       Paragraph(f"Hình {fignum}. " + inline_rl(b[2], refnum), cap), Spacer(1, 6)]))
        elif k == "table":
            tb = make_table(*b[1:5])
            story += tb if isinstance(tb, list) else [tb]
        elif k == "algo":
            state["algo"] += 1
            lines = [Paragraph(f"<b>Thuật toán {state['algo']}</b>: " + inline_rl(b[1], refnum), cell)]
            lines += [Paragraph(f"{i+1}: " + inline_rl(s, refnum), ParagraphStyle("al", parent=cell, leftIndent=8, firstLineIndent=-8, fontSize=7.5, leading=8.8)) for i, s in enumerate(b[2])]
            t = Table([[l] for l in lines], colWidths=[colw])
            t.setStyle(TableStyle([("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black), ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black),
                                   ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black),
                                   ("TOPPADDING", (0, 0), (-1, -1), 0.6), ("BOTTOMPADDING", (0, 0), (-1, -1), 0.6)]))
            story += [Spacer(1, 4), KeepTogether([t]), Spacer(1, 6)]
        elif k == "pagebreak":
            story.append(PageBreak())
    rh = Paragraph("TÀI LIỆU THAM KHẢO", h1)
    rh._is_ref_head = True
    story += [CondPageBreak(1.2 * inch), rh]
    for key in order:
        story.append(Paragraph(f"[{refnum(key)}] " + inline_rl(refs[key], refnum), refst))
    if meta.get("appendix"):
        story.append(PageBreak())
        for b in meta["appendix"]:
            if b[0] == "h1":
                story.append(Paragraph(inline_rl(b[1], refnum).upper(), h1))
            elif b[0] == "p":
                story.append(Paragraph(inline_rl(b[1], refnum), body))
            elif b[0] == "table":
                tb = make_table(*b[1:5])
                story += tb if isinstance(tb, list) else [tb]
    doc.build(story)
    from pypdf import PdfReader

    n = len(PdfReader(str(path)).pages)
    return {"pages": n, "references_start_page": state["ref_page"]}


def main():
    """Generate figures, LaTeX source and PDF; print page statistics.

    Returns:
        None.
    """
    import content

    meta, blocks, refs = content.build()
    order = collect_refs(blocks + meta.get("appendix", []), refs)
    LABELS.update(number_labels(blocks + meta.get("appendix", [])))
    emit_tex(meta, blocks, refs, order, ROOT / "report" / "main.tex")
    write_overleaf_zip(ROOT / "report" / "main.tex", ROOT / "report" / "build" / "overleaf_TW_FINCH.zip")
    stats = emit_pdf(meta, blocks, refs, order, ROOT / "report" / "build" / "Report_reportlab_preview.pdf")
    main_pages = (stats["references_start_page"] or stats["pages"])
    print(f"pages={stats['pages']} references_start_page={stats['references_start_page']} main_pages~{main_pages}")


if __name__ == "__main__":
    main()
