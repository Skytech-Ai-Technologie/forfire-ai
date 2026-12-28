"""Jump from text (or a PDF click) to the exact place in paper/main.tex.

Examples
--------
    python scripts/goto_tex.py "malformed annotation line"
    python scripts/goto_tex.py --pdf-point 5:200:300
    python scripts/goto_tex.py "scene label" --editor vscode

The first mode strips LaTeX markup from paper/main.tex into a flat string of
visible text while remembering the (line, column) of every character. A word
or sentence copied from the PDF is therefore found even when the source wraps
across lines or contains commands such as \\emph{...} or \\% in the middle.

--pdf-point uses SyncTeX (from pdflatex -synctex=1) for an exact PDF-to-source
jump; page and x/y are in big points (72 dpi), counted from the top left.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEX = ROOT / "paper" / "main.tex"
PDF = ROOT / "paper" / "build" / "main.pdf"
SYNCTEX = Path(r"C:\Program Files\MiKTeX\miktex\bin\x64\synctex.exe")
TEXSTUDIO = Path(r"C:\Program Files\texstudio\texstudio.exe")


def visible_text(source: str) -> tuple[str, list[tuple[int, int]]]:
    """Return flattened PDF-visible text and the (line, col) of each character."""
    chars: list[str] = []
    positions: list[tuple[int, int]] = []
    line, col = 1, 0
    i, n = 0, len(source)
    in_comment = False
    skip_group_depth = 0

    while i < n:
        ch = source[i]
        if ch == "\n":
            line += 1
            col = 0
            in_comment = False
            i += 1
            continue
        col += 1
        if in_comment:
            i += 1
            continue
        if ch == "\\" and i + 1 < n:
            nxt = source[i + 1]
            if nxt == "%":
                chars.append("%"); positions.append((line, col)); i += 2; col += 1; continue
            if nxt in "_&#$":
                chars.append(nxt); positions.append((line, col)); i += 2; col += 1; continue
            if nxt == ",":
                chars.append(" "); positions.append((line, col)); i += 2; col += 1; continue
            if nxt in ("\\", " "):
                chars.append(" "); positions.append((line, col)); i += 2; col += 1; continue
            # A command: skip its name. Commands whose arguments are citations,
            # references, labels, graphics, math or formatting are skipped below
            # or their braces are transparent.
            m = re.match(r"\\([A-Za-z@]+|\*)", source[i:])
            step = len(m.group(0)) if m else 2
            cmd = m.group(1) if m else ""
            i += step
            col += step - 1
            if cmd in ("citep", "citet", "cite", "ref", "eqref", "label", "includegraphics",
                       "newcommand", "renewcommand", "usepackage", "documentclass", "citeauthor"):
                # skip [optional] and {mandatory} arguments
                while i < n and source[i] in "[{":
                    opener = source[i]
                    closer = "]" if opener == "[" else "}"
                    depth = 0
                    while i < n:
                        c = source[i]
                        if c == opener:
                            depth += 1
                        elif c == closer:
                            depth -= 1
                            if depth == 0:
                                i += 1
                                break
                        if c == "\n":
                            line += 1; col = 0
                        else:
                            col += 1
                        i += 1
            elif cmd in ("textbf", "textit", "emph", "texttt", "textsc", "underline", "text"):
                pass  # braces are transparent
            continue
        if ch == "%":
            in_comment = True
            i += 1
            continue
        if ch in "{}$~":
            if ch == "~" or ch == "$":
                chars.append(" "); positions.append((line, col))
            i += 1
            continue
        if ch in " \t":
            if chars and chars[-1] != " ":
                chars.append(" "); positions.append((line, col))
            i += 1
            continue
        if ch == "-" and source[i:i + 3] == "---":
            chars.append("-"); positions.append((line, col))
            i += 3; col += 2
            continue
        chars.append(ch)
        positions.append((line, col))
        i += 1

    # strip trailing space
    while chars and chars[-1] == " ":
        chars.pop(); positions.pop()
    return "".join(chars), positions


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def find_phrase(phrase: str) -> tuple[int, int] | None:
    flat, positions = visible_text(TEX.read_text(encoding="utf-8"))
    needle = normalize(phrase)
    if not needle:
        return None
    idx = flat.lower().find(needle.lower())
    if idx < 0:
        return None
    return positions[idx]


def synctex_point(spec: str) -> tuple[int, int] | None:
    if not SYNCTEX.is_file():
        print(f"ERROR: synctex not found at {SYNCTEX}", file=sys.stderr)
        return None
    result = subprocess.run([str(SYNCTEX), "edit", "-o", f"{spec}:{PDF}"],
                            cwd=PDF.parent, capture_output=True, text=True)
    m_line = re.search(r"^Line:(\d+)$", result.stdout, re.M)
    if not m_line:
        print(result.stdout, file=sys.stderr)
        return None
    line = int(m_line.group(1))
    # Check the source line really exists in main.tex
    lines = TEX.read_text(encoding="utf-8").splitlines()
    line = max(1, min(line, len(lines)))
    text = lines[line - 1]
    col = len(text) - len(text.lstrip()) + 1
    return line, col


def open_editor(line: int, col: int, editor: str) -> None:
    if editor == "vscode":
        subprocess.Popen(["code", "-g", f"{TEX}:{line}:{col}"])
    else:
        subprocess.Popen([str(TEXSTUDIO), "--line", f"{line}:{col}", str(TEX)])
    print(f"{TEX}:{line}:{col}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Jump from PDF text/point to paper/main.tex.")
    parser.add_argument("phrase", nargs="?", help="word or sentence copied from the PDF")
    parser.add_argument("--pdf-point", metavar="PAGE:X:Y", help="SyncTeX point, e.g. 5:200:300")
    parser.add_argument("--editor", choices=("texstudio", "vscode"), default="texstudio")
    args = parser.parse_args(argv)
    if not args.phrase and not args.pdf_point:
        parser.error("give a phrase or --pdf-point PAGE:X:Y")
    pos = synctex_point(args.pdf_point) if args.pdf_point else find_phrase(args.phrase)
    if pos is None:
        print("NOT FOUND", file=sys.stderr)
        return 1
    open_editor(*pos, args.editor)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
