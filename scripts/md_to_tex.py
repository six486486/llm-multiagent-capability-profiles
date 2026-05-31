"""Convert paper/draft.md to a clean, conference-ready LaTeX file.

Strategy: pandoc Markdown→LaTeX, then apply targeted patches:
  - Remove pandoc's secnumdepth=-inf hack
  - Convert the title-as-section to \\title{...}\\maketitle
  - Convert pandoc's "\\subsection{N. Title}" to LaTeX-numbered \\section{Title}
  - Wrap English Abstract in \\begin{abstract}...\\end{abstract}

The body contains Unicode characters (κ, →, ≥, ±, superscripts) that
require xelatex or lualatex to render correctly.
"""

import subprocess
import re
import sys
from pathlib import Path

PAPER_DIR = Path("paper")
SRC       = PAPER_DIR / "draft.md"
DST       = PAPER_DIR / "draft.tex"


def run_pandoc() -> None:
    cmd = ["pandoc", str(SRC), "--standalone", "--to=latex", "-o", str(DST)]
    print(f"$ {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def patch(text: str) -> str:
    # 1) Remove pandoc's "remove section numbering" line so LaTeX auto-numbers
    text = re.sub(
        r"\\setcounter\{secnumdepth\}\{-\\maxdimen\} % remove section numbering\n",
        "% (auto-numbering enabled; pandoc's secnumdepth hack removed)\n",
        text,
    )

    # 3) Convert the title-as-section block to proper \title{}\maketitle
    title_pattern = re.compile(
        r"\\section\{(Capability Boundaries[^}]*Taxonomy)\}\\label\{[^}]+\}\s*\n\s*"
        r"\\textbf\{Anonymous Authors\} \(2026\)\s*\n\s*"
        r"\\begin\{center\}\\rule\{0\.5\\linewidth\}\{0\.5pt\}\\end\{center\}",
        re.DOTALL,
    )
    text = title_pattern.sub(
        r"\\title{\1}\n\\author{Anonymous Authors}\n\\date{2026}\n\\maketitle",
        text,
    )

    # If the more permissive title pattern fails (whitespace variants), use a fallback:
    if "\\maketitle" not in text:
        # Fallback: find ANY \section with "Capability Boundaries" as first line
        m = re.search(r"\\section\{(Capability Boundaries[^}]*)\}", text)
        if m:
            title = m.group(1)
            text = text.replace(m.group(0),
                                f"\\title{{{title}}}\n\\author{{Anonymous Authors}}\n\\date{{2026}}\n\\maketitle",
                                1)

    # The \title{} command must be in the preamble (before \begin{document}).
    # Move the title block from after \begin{document} to before it.
    bd = "\\begin{document}"
    if "\\maketitle" in text and "\\title" in text:
        # Extract the title/author/date/maketitle block
        title_block_match = re.search(
            r"(\\title\{[^}]+\}\n\\author\{[^}]+\}\n\\date\{[^}]+\}\n\\maketitle)",
            text,
        )
        if title_block_match:
            block = title_block_match.group(1)
            text = text.replace(block + "\n", "", 1)  # remove from body
            text = text.replace(
                bd,
                # Insert \title{}/\author{}/\date{} BEFORE \begin{document},
                # and \maketitle right AFTER \begin{document}.
                block.replace("\n\\maketitle", "") + "\n\n" + bd + "\n\\maketitle",
                1,
            )

    # 4) Wrap "\subsection{Abstract}" content in \begin{abstract}...\end{abstract}
    text = re.sub(
        r"\\subsection\{Abstract\}\\label\{abstract\}",
        r"\\begin{abstract}",
        text,
    )
    # Close abstract just before "\\noindent\\textbf{Keywords}" or the keywords paragraph
    # Pandoc emits "**Keywords**: ..." → "\\textbf{Keywords}: ..."
    text = re.sub(
        r"(\\textbf\{Keywords\}[^\n]*\n)",
        r"\\end{abstract}\n\1",
        text,
        count=1,
    )

    # 5) Convert pandoc's "\subsection{N. Title}" (numbered-in-title) to \section{Title}
    text = re.sub(
        r"\\subsection\{(\d+)\. ([^}]+)\}\\label\{[^}]*\}",
        r"\\section{\2}",
        text,
    )
    text = re.sub(
        r"\\subsubsection\{(\d+)\.(\d+) ([^}]+)\}\\label\{[^}]*\}",
        r"\\subsection{\3}",
        text,
    )

    # 6) Hard-code References as an unnumbered \section*
    text = text.replace(
        "\\subsection{References}",
        "\\section*{References}",
    ).replace(
        "\\section{References}",
        "\\section*{References}",
    )

    return text


def main() -> None:
    run_pandoc()
    raw = DST.read_text(encoding="utf-8")
    patched = patch(raw)
    DST.write_text(patched, encoding="utf-8")
    print(f"\nWrote {DST} ({DST.stat().st_size} bytes)")
    print("Compile with:  xelatex draft.tex   (Unicode characters require xelatex or lualatex)")


if __name__ == "__main__":
    main()
