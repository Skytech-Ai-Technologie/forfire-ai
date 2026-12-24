"""Build the Word version of the manuscript from paper/main.tex.

    python scripts/make_docx.py

The LaTeX source is read, every number command from paper/numbers.tex is
replaced by its value (bold text for a pending value), the Springer Nature
preamble is swapped for a plain one that pandoc understands, and pandoc
converts the result to paper/build/main.docx. The Word file therefore holds
the same text and the same numbers as the PDF; nothing is typed twice.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEX = ROOT / "paper" / "main.tex"
NUMBERS = ROOT / "paper" / "numbers.tex"
BUILD = ROOT / "paper" / "build"
SOURCE = BUILD / "docx_source.tex"
DOCX = BUILD / "main.docx"


def number_macros(text: str) -> dict[str, str]:
    macros = {}
    for name, value in re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}\s*$", text, flags=re.M):
        macros[name] = value
    return macros


def expand(text: str, macros: dict[str, str]) -> str:
    names = sorted(macros, key=len, reverse=True)
    for _ in range(3):
        for name in names:
            value = macros[name]
            if "\\pending" in value:
                label = re.search(r"\\pending\{([^}]*)\}", value).group(1)
                value = "\\textbf{[pending: " + label + "]}"
            text = re.sub(re.escape("\\" + name) + r"(?![A-Za-z])\s*(?:\{\s*\})?", lambda _m, v=value: v, text)
    return text


def strip_preamble(text: str) -> str:
    text = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("%"))
    body = text.split("\\begin{document}", 1)[1]
    title = re.search(r"\\title\[.*?\]\{(.*?)\}\n", body, flags=re.S).group(1)
    author = re.search(r"\\author\*\[1\]\{\\fnm\{(.*?)\} \\sur\{(.*?)\}\}\\email\{(.*?)\}", body, flags=re.S).groups()
    affil = re.search(r"\\affil\*\[1\]\{([^\n]*)\}\s*\n", body).group(1)
    affil = re.sub(r"\\(orgdiv|orgname|city|country)\{", "{", affil).replace("\\orgaddress{", "")
    abstract = re.search(r"\\abstract\{(.*?)\}\n", body, flags=re.S).group(1)
    keywords = re.search(r"\\keywords\{(.*?)\}", body, flags=re.S).group(1)
    body = body.split("\\maketitle", 1)[1]
    body = body.replace("\\bmhead{", "\\section*{").replace("\\backmatter\n", "")
    return (
        "\\documentclass{article}\n\\usepackage{graphicx,booktabs,amsmath,amssymb,url}\n"
        "\\title{" + title + "}\n"
        "\\author{" + " ".join(a for a in author if a) + "\\\\ " + affil + "}\n"
        "\\date{}\n\\begin{document}\n\\maketitle\n"
        "\\begin{abstract}\n" + abstract + "\n\\end{abstract}\n"
        "\\noindent\\textbf{Keywords:} " + keywords + "\n\n" + body
    )


# The PDF draws these three figures with pgfplots; Word cannot render TikZ, so
# the Word file uses the same data drawn as PNG (make_training_figures.py).
TIKZ_TO_PNG = {
    "\\input{../figures/curves_training.tex}": "\\includegraphics[width=0.95\\textwidth]{../figures/fig_training_curves.png}",
    "\\input{../figures/curves_detector.tex}": "\\includegraphics[width=0.95\\textwidth]{../figures/fig_detector.png}",
    "\\input{../figures/curves_effects.tex}": "\\includegraphics[width=0.95\\textwidth]{../figures/fig_effects.png}",
}


def replace_tikz(text: str) -> str:
    for source, target in TIKZ_TO_PNG.items():
        if source in text:
            png = ROOT / "paper" / "figures" / target.split("/")[-1].rstrip("}")
            if not png.is_file():
                raise SystemExit(f"missing {png} for the Word version; run scripts/make_paper_figures.py")
            text = text.replace(source, target)
    return text


def main() -> int:
    text = TEX.read_text(encoding="utf-8")
    text = expand(text, number_macros(NUMBERS.read_text(encoding="utf-8")))
    text = strip_preamble(text)
    text = replace_tikz(text)
    SOURCE.write_text(text, encoding="utf-8", newline="\n")
    BUILD.mkdir(exist_ok=True)
    result = subprocess.run(
        ["pandoc", str(SOURCE.name), "-f", "latex", "-t", "docx", "--resource-path=..",
         "-o", str(DOCX.name)], cwd=BUILD, capture_output=True, text=True)
    sys.stdout.write(result.stderr)
    print("wrote", DOCX, "bytes", DOCX.stat().st_size if DOCX.is_file() else 0)
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
