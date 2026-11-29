"""Clean stray markdown/backtick tokens & hyperref math-in-section warnings in both main.tex files,
then run full TeX Live 2026 compilation (pdflatex -> bibtex -> pdflatex -> pdflatex) and verify 0 errors.
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

TEXBIN = Path(r"F:\texlive\2026\bin\windows")
DIRS = [
    Path(r"d:\工作文件\学术\Event_Linking\0.旗舰版"),
    Path(r"d:\工作文件\学术\Event_Linking\0.旗舰单飞版"),
]


def clean_tex(path: Path) -> None:
    s = path.read_text(encoding="utf-8")
    # 1. Fix 0.0/107 typo
    s = s.replace("0.0/107", "0/107")
    # 2. Convert stray markdown **bold** to \textbf{bold}
    s = re.sub(r"\*\*([^*]+)\*\*", r"\\textbf{\1}", s)
    # 3. Convert stray markdown `code` to \texttt{code} (escaping _ inside)
    s = re.sub(r"`([^`]+)`", lambda m: r"\texttt{" + m.group(1).replace("_", r"\_") + "}", s)
    # 4. Wrap math in \subsection titles with \texorpdfstring to silence hyperref PDF-string warnings
    s = s.replace(r"$\Delta(e,a)$ and Verbatim Evidence Spans $S_{\mathrm{inc}}(p)$",
                  r"\texorpdfstring{$\Delta(e,a)$}{Delta(e,a)} and Verbatim Evidence Spans \texorpdfstring{$S_{\mathrm{inc}}(p)$}{S_inc(p)}")
    s = s.replace(r"$\Delta(e,a)$ and Granularity Gap",
                  r"\texorpdfstring{$\Delta(e,a)$}{Delta(e,a)} and Granularity Gap")
    path.write_text(s, encoding="utf-8")
    print(f"[cleaned] {path}")


def compile_dir(d: Path) -> None:
    print(f"\n================ COMPILING {d} ================")
    for step in ["pdflatex", "bibtex", "pdflatex", "pdflatex"]:
        if step == "bibtex":
            cmd = [str(TEXBIN / "bibtex.exe"), "main"]
        else:
            cmd = [str(TEXBIN / "pdflatex.exe"), "-interaction=nonstopmode", "-halt-on-error", "main.tex"]
        res = subprocess.run(cmd, cwd=str(d), capture_output=True, text=True, encoding="utf-8", errors="replace")
        if res.returncode != 0:
            print(f"[ERROR] {step} failed in {d}!")
            print(res.stdout[-2500:])
            print(res.stderr[-1000:])
            raise RuntimeError(f"{step} failed in {d}")
        if step == "bibtex":
            for ln in res.stdout.splitlines():
                if "Warning" in ln or "Error" in ln:
                    print("  [bibtex]", ln)
    # Print final summary lines from main.log
    log = (d / "main.log").read_text(encoding="utf-8", errors="replace")
    errs = [ln for ln in log.splitlines() if ln.startswith("!") or "Undefined" in ln or "LaTeX Error" in ln]
    warns = [ln for ln in log.splitlines() if "Warning:" in ln and "float" not in ln.lower() and "underfull" not in ln.lower() and "overfull" not in ln.lower()]
    out_line = [ln for ln in log.splitlines() if "Output written on" in ln]
    print("  Result:", out_line[-1] if out_line else "unknown")
    print(f"  Errors: {len(errs)} | Non-float warnings: {len(warns)}")
    for w in errs[:10]:
        print("   ERR:", w)
    for w in warns[:10]:
        print("   WARN:", w)


def main() -> None:
    for d in DIRS:
        clean_tex(d / "main.tex")
        compile_dir(d)


if __name__ == "__main__":
    main()
