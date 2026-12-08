"""Собирает article.docx из article.tex через pandoc.

Номера рисунков, таблиц, разделов и ссылок на литературу берутся из article.aux,
поэтому сначала нужно дважды выполнить xelatex article.tex.
Запуск: python3 build-docx.py [каталог сборки с article.aux]
"""
import re
import subprocess
import sys
from pathlib import Path

from docx import Document
from docx.enum.text import WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = Path(__file__).resolve().parent
AUX_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE


def read_aux(path):
    aux = path.read_text(encoding="utf-8")
    labels = {m.group(1): m.group(2) for m in re.finditer(r"\\newlabel\{([^}]*)\}\{\{([^}]*)\}", aux)}
    cites = {m.group(1): m.group(2) for m in re.finditer(r"\\bibcite\{([^}]*)\}\{([^}]*)\}", aux)}
    return labels, cites


def env_blocks(src, env):
    return list(re.finditer(r"\\begin\{%s\}.*?\\end\{%s\}" % (env, env), src, flags=re.S))


def prefix_captions(src, env, word, labels):
    out, pos = [], 0
    for m in env_blocks(src, env):
        block = m.group(0)
        lab = re.search(r"\\label\{([^}]*)\}", block)
        num = labels[lab.group(1)] if lab else "?"
        block = block.replace(r"\caption{", r"\caption{%s %s. " % (word, num), 1)
        out.append(src[pos:m.start()])
        out.append(block)
        pos = m.end()
    out.append(src[pos:])
    return "".join(out)


def number_equations(src):
    counter = [0]

    def repl(m):
        counter[0] += 1
        body = re.sub(r"\\label\{[^}]*\}", "", m.group(1)).rstrip()
        return "\\begin{equation*}%s\\qquad(%d)\n\\end{equation*}" % (body, counter[0])

    return re.sub(r"\\begin\{equation\}(.*?)\\end\{equation\}", repl, src, flags=re.S)


def convert_bibliography(src):
    m = re.search(r"\\begin\{thebibliography\}\{[^}]*\}(.*?)\\end\{thebibliography\}", src, flags=re.S)
    items = re.split(r"\\bibitem\{[^}]*\}", m.group(1))[1:]
    body = "\n".join(r"\item " + it.strip() for it in items)
    new = "\\section*{Список литературы}\n\\begin{enumerate}\n%s\n\\end{enumerate}" % body
    return src[:m.start()] + new + src[m.end():]


def preprocess(src, labels, cites):
    src = src.replace(
        r"\newcommand{\authornote}[1]{\textcolor{red}{\textbf{[АВТОРАМ: #1]}}}",
        r"\newcommand{\authornote}[1]{\textbf{[АВТОРАМ: #1]}}",
    )
    src = prefix_captions(src, "figure", "Рис.", labels)
    src = prefix_captions(src, "table", "Таблица", labels)
    src = number_equations(src)
    src = re.sub(r"\\eqref\{([^}]*)\}", lambda m: "(%s)" % labels[m.group(1)], src)
    src = re.sub(r"\\ref\{([^}]*)\}", lambda m: labels[m.group(1)], src)
    src = re.sub(
        r"\\cite\{([^}]*)\}",
        lambda m: "[%s]" % ", ".join(cites[k.strip()] for k in m.group(1).split(",")),
        src,
    )
    src = src.replace(r"\texorpdfstring{$N \approx A/s^2$}{N ≈ A/s²}", r"$N \approx A/s^2$")
    return convert_bibliography(src)


def highlight_author_notes(path):
    doc = Document(path)
    paragraphs = list(doc.paragraphs)
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                paragraphs.extend(cell.paragraphs)
    marked = 0
    for p in paragraphs:
        inside = False
        for run in p.runs:
            text = run.text
            start = text.find("[АВТОРАМ")
            if start >= 0:
                inside = True
            if inside:
                run.font.highlight_color = WD_COLOR_INDEX.YELLOW
                run.font.color.rgb = RGBColor(0xC0, 0x00, 0x00)
                marked += 1
                if "]" in text[max(start, 0):]:
                    inside = False
    doc.save(path)
    return marked


def fit_layout(path):
    doc = Document(path)
    for section in doc.sections:
        section.page_width, section.page_height = Cm(21), Cm(29.7)
        section.left_margin = section.right_margin = Cm(2)
        section.top_margin = section.bottom_margin = Cm(2)
    text_width = Cm(17)
    for table in doc.tables:
        tbl_pr = table._tbl.tblPr
        for old in tbl_pr.findall(qn("w:tblW")):
            tbl_pr.remove(old)
        tbl_w = OxmlElement("w:tblW")
        tbl_w.set(qn("w:type"), "pct")
        tbl_w.set(qn("w:w"), "5000")
        tbl_pr.append(tbl_w)
        grid = table._tbl.tblGrid
        cols = grid.findall(qn("w:gridCol"))
        total = sum(int(c.get(qn("w:w"))) for c in cols) or 1
        for c in cols:
            c.set(qn("w:w"), str(int(int(c.get(qn("w:w"))) * text_width.twips / total)))
        for row in table.rows:
            for cell in row.cells:
                for p in cell.paragraphs:
                    for run in p.runs:
                        run.font.size = Pt(9)
    doc.save(path)


def main():
    labels, cites = read_aux(AUX_DIR / "article.aux")
    src = (HERE / "article.tex").read_text(encoding="utf-8")
    tmp = AUX_DIR / "article-docx.tex"
    tmp.write_text(preprocess(src, labels, cites), encoding="utf-8")
    out = HERE / "article.docx"
    subprocess.run(
        ["pandoc", str(tmp), "-f", "latex", "-t", "docx", "--number-sections",
         "--resource-path", str(HERE), "-o", str(out)],
        check=True,
    )
    print("highlighted runs:", highlight_author_notes(out))
    fit_layout(out)


if __name__ == "__main__":
    main()
