"""Rebuild reports, paper numbers, figures, PDF and DOCX in one offline command.

    python scripts/build_paper.py

Runs, in order and stopping at the first failure:
  1. scripts/build_report.py           (outputs/report/summary.md, tables, figures)
  2. scripts/build_results_doc.py      (outputs/report/results_and_contributions.md)
  3. scripts/build_v2_report.py        (outputs/report/v2_fixes_report.md)
  4. scripts/make_paper_numbers.py     (paper/numbers.tex from outputs/)
  5. scripts/make_paper_figures.py     (paper/figures/*.png)
  6. pdflatex twice in paper/build     (paper/build/main.pdf)
  7. scripts/make_docx.py              (paper/build/main.docx)
  8. copies the PDF and DOCX to paper/ForFire_manuscript.pdf / .docx

Needs matplotlib, pdflatex (MiKTeX) and pandoc, all already installed locally.
Run with the Python 3.11 interpreter if the default one lacks matplotlib.
No network is used.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(cmd: list[str], cwd: Path = ROOT, env: dict | None = None) -> None:
    print("+", " ".join(str(c) for c in cmd), flush=True)
    result = subprocess.run(cmd, cwd=str(cwd), env=env)
    if result.returncode != 0:
        raise SystemExit(f"FAILED ({result.returncode}): {' '.join(str(c) for c in cmd)}")


def main() -> int:
    try:
        import matplotlib  # noqa: F401
    except Exception:
        print("ERROR: matplotlib is missing in this Python. Install matplotlib "
              "or run this script with a Python that has it.", file=sys.stderr)
        return 2
    py = sys.executable
    for script in ("build_report.py", "build_results_doc.py", "build_v2_report.py",
                   "make_paper_numbers.py", "export_curve_data.py", "make_paper_figures.py", "make_docx.py"):
        run([py, f"scripts/{script}"])
    build = ROOT / "paper" / "build"
    env = dict(os.environ)
    env["TEXINPUTS"] = "./texmf//;..//;"
    for _ in range(2):
        run(["pdflatex", "-synctex=1", "-interaction=nonstopmode", "../main.tex"], cwd=build, env=env)
    shutil.copyfile(build / "main.pdf", ROOT / "paper" / "ForFire_manuscript.pdf")
    shutil.copyfile(build / "main.docx", ROOT / "paper" / "ForFire_manuscript.docx")
    # Keep SyncTeX data next to both PDFs so inverse search (PDF -> main.tex)
    # works in TeXstudio / VS Code from either copy.
    synctex = build / "main.synctex.gz"
    if synctex.is_file():
        shutil.copyfile(synctex, ROOT / "paper" / "ForFire_manuscript.synctex.gz")
    numbers = (ROOT / "paper" / "numbers.tex").read_text(encoding="utf-8")
    pending = sum(1 for line in numbers.splitlines() if "\\pending" in line)
    print(f"paper/numbers.tex: {pending} placeholders")
    print("wrote paper/ForFire_manuscript.pdf and paper/ForFire_manuscript.docx")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
