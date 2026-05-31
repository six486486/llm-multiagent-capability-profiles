"""Produce an ICONIP-ready (Springer LNCS) LaTeX bundle under paper/iconip/.

ICONIP proceedings are published by Springer in the LNCS / CCIS series, whose
required class is `llncs.cls`. This converter:

  1. Runs pandoc on paper/draft.md to get body LaTeX.
  2. Converts author-year in-text citations -> numbered \\cite{} (LNCS standard),
     and the References section -> a thebibliography environment.
  3. Substitutes the 35 non-ASCII Unicode characters in the draft to pdflatex-safe
     LaTeX commands (Springer compiles with pdflatex, so raw Unicode is unsafe even
     though our local tectonic/XeTeX would tolerate it).
  4. Wraps everything in an LNCS preamble with title/author/institute/abstract/keywords.

Output:
  paper/iconip/
      main.tex      — LNCS source (pdflatex; needs llncs.cls + figures)
      figures/      — the three PNG figures
      README.txt    — submission notes (where to get llncs.cls, page-limit warning)

Compile (locally we use tectonic, which fetches llncs.cls from CTAN):
      tectonic paper/iconip/main.tex
"""

import re
import shutil
import subprocess
from pathlib import Path

SRC_MD    = Path("paper/draft.md")
OUT_DIR   = Path("paper/iconip")
MAIN_TEX  = OUT_DIR / "main.tex"
FIG_SRC   = Path("paper/figures")
FIG_DST   = OUT_DIR / "figures"


# ===========================================================================
# Citation key map.  (bibkey, leading-surname-needle, year)  — leading surname
# uniquely identifies the ref within its year; year disambiguates Park/Cohen.
# Order: longest/multiword needles first so they win when scanning.
# ===========================================================================
KEYS = [
    ("akata2023",     "Akata",            "2023"),
    ("anthropic2025", "Anthropic",        "2025"),
    ("bai2022",       "Bai",              "2022"),
    ("bakhtin2022",   "Bakhtin",          "2022"),
    ("bard2020",      "Bard",             "2020"),
    ("baron1989",     "Baron",            "1989"),
    ("binmore1986",   "Binmore",          "1986"),
    ("bolton2000",    "Bolton",           "2000"),
    ("camerer2004",   "Camerer",          "2004"),
    ("cemri2024",     "Cemri",            "2024"),
    ("cohen1960",     "Cohen",            "1960"),
    ("cohen1988",     "Cohen",            "1988"),
    ("deepseek2025",  "DeepSeek-AI",      "2025"),
    ("du2024",        "Du",               "2024"),
    ("fehr1999",      "Fehr",             "1999"),
    ("fu2023",        "Fu",               "2023"),
    ("gandhi2024",    "Gandhi",           "2024"),
    ("gemini2025",    "Google DeepMind",  "2025"),
    ("guth1982",      "G\\\"uth",         "1982"),   # matched specially (see needle map)
    ("hendrycks2021", "Hendrycks",        "2021"),
    ("hong2023",      "Hong",             "2023"),
    ("hu2021",        "Hu",               "2021"),
    ("jimenez2024",   "Jimenez",          "2024"),
    ("lan2024",       "Lan",              "2024"),
    ("landis1977",    "Landis",           "1977"),
    ("lee2023",       "Lee",              "2023"),
    ("light2023",     "Light",            "2023"),
    ("liu2023",       "Liu",              "2023"),
    ("lowe2017",      "Lowe",             "2017"),
    ("mialon2024",    "Mialon",           "2024"),
    ("myerson1979",   "Myerson",          "1979"),
    ("openai2025",    "OpenAI",           "2025"),
    ("park2023",      "Park",             "2023"),
    ("park2024",      "Park",             "2024"),
    ("phelps2023",    "Phelps",           "2023"),
    ("qwen2025",      "Qwen Team",        "2025"),
    ("rashid2018",    "Rashid",           "2018"),
    ("samvelyan2019", "Samvelyan",        "2019"),
    ("sharma2024",    "Sharma",           "2024"),
    ("stahl1995",     "Stahl",            "1995"),
    ("stepputtis2023","Stepputtis",       "2023"),
    ("stiennon2020",  "Stiennon",         "2020"),
    ("vickrey1961",   "Vickrey",          "1961"),
    ("wang2023",      "Wang",             "2023"),
    ("wei2022",       "Wei",              "2022"),
    ("wu2023",        "Wu",               "2023"),
    ("xu2023",        "Xu",               "2023"),
    ("yu2022",        "Yu",               "2022"),
    ("zhou2024",      "Zhou",             "2024"),
    ("zhu2024",       "Zhu",              "2024"),
]

# Plain-text surname needle for matching against the *markdown* body (before
# unicode substitution): Güth appears as "Güth" in the md.
NEEDLE = {
    "guth1982": "Güth",
    "gemini2025": "Google DeepMind",
    "qwen2025": "Qwen Team",
    "deepseek2025": "DeepSeek-AI",
}

def year_index():
    idx = {}
    for key, surname, year in KEYS:
        idx.setdefault(year, []).append((key, NEEDLE.get(key, surname)))
    return idx

YEAR_IDX = year_index()


def resolve(piece_text):
    """Given a citation piece (e.g. 'AgentBench, Liu et al., 2023' or
    'Baron & Ferejohn, 1989'), return its bibkey or None."""
    ym = re.search(r"(\d{4})", piece_text)
    if not ym:
        return None
    year = ym.group(1)
    cands = YEAR_IDX.get(year, [])
    hits = [key for key, needle in cands if needle in piece_text]
    if len(hits) == 1:
        return hits[0]
    if len(hits) > 1:
        # disambiguate by earliest surname position
        hits.sort(key=lambda k: piece_text.find(dict((kk, nn) for kk, nn in cands)[k]))
        return hits[0]
    return None


# ===========================================================================
# In-text citation conversion (operates on the MARKDOWN body, pre-pandoc).
# ===========================================================================

def convert_citations(body: str) -> str:
    # --- Pass 1: pure-citation parentheticals -> \cite{...} ---
    def paren_sub(m):
        inner = m.group(1)
        pieces = [p.strip() for p in inner.split(";")]
        keys = []
        for p in pieces:
            # a citation piece is "<optional Bench>, <authors>, YYYY" or "<authors>, YYYY"
            if not re.search(r"\d{4}[a-z]?$", p):
                return m.group(0)  # not a pure-cite paren
            k = resolve(p)
            if not k:
                return m.group(0)
            keys.append(k)
        if not keys:
            return m.group(0)
        return "\\cite{" + ",".join(dict.fromkeys(keys)) + "}"

    body = re.sub(r"\(([^()]*?\d{4}[a-z]?)\)", paren_sub, body)

    # --- Pass 2: narrative "Authors (YYYY)" -> "Authors~\cite{key}" ---
    def narr_sub(m):
        authors, year = m.group(1), m.group(2)
        k = resolve(authors + " " + year)
        if not k:
            return m.group(0)
        return f"{authors}~\\cite{{{k}}}"

    narr_pat = re.compile(
        r"\b([A-Z][A-Za-zü.\-]+(?:\s+et\s+al\.?|(?:\s*&\s*[A-Z][A-Za-zü.\-]+))?)\s+\((\d{4}[a-z]?)\)"
    )
    body = narr_pat.sub(narr_sub, body)

    # --- Pass 3: remaining inline "Authors, YYYY" inside prose -> "Authors~\cite{key}" ---
    # Build explicit needle forms per key (multiword authors first).
    inline_forms = [
        (r"Baron\s*[–&]\s*Ferejohn,\s*1989", "Baron \\& Ferejohn~\\cite{baron1989}"),
        (r"Binmore,\s*Rubinstein,\s*&\s*Wolinsky,\s*1986", "Binmore, Rubinstein, \\& Wolinsky~\\cite{binmore1986}"),
        (r"Camerer,\s*Ho,\s*&\s*Chong,\s*2004", "Camerer, Ho, \\& Chong~\\cite{camerer2004}"),
        (r"Güth,\s*Schmittberger,\s*&\s*Schwarze,\s*1982", "G\\\"uth, Schmittberger, \\& Schwarze~\\cite{guth1982}"),
        (r"Fehr\s*&\s*Schmidt,\s*1999", "Fehr \\& Schmidt~\\cite{fehr1999}"),
        (r"Stahl\s*&\s*Wilson,\s*1995", "Stahl \\& Wilson~\\cite{stahl1995}"),
        (r"Bolton\s*&\s*Ockenfels,\s*2000", "Bolton \\& Ockenfels~\\cite{bolton2000}"),
        (r"Myerson,\s*1979", "Myerson~\\cite{myerson1979}"),
        (r"Vickrey,\s*1961", "Vickrey~\\cite{vickrey1961}"),
        (r"Sharma\s+et\s+al\.,\s*2024", "Sharma et al.~\\cite{sharma2024}"),
        (r"Cemri\s+et\s+al\.,\s*2024", "Cemri et al.~\\cite{cemri2024}"),
        (r"Cohen,\s*1988", "Cohen~\\cite{cohen1988}"),
        (r"Cohen,\s*1960", "Cohen~\\cite{cohen1960}"),
        (r"Rubinstein,\s*1982", "Rubinstein~\\cite{binmore1986}"),  # safety; should not occur
    ]
    for pat, repl in inline_forms:
        body = re.sub(pat, lambda m, r=repl: r, body)

    return body


# ===========================================================================
# Unicode -> LaTeX (pdflatex-safe).  Applied to the pandoc LaTeX body.
# ===========================================================================

SUPERSCRIPT = {"⁻": "-", "⁰": "0", "¹": "1", "²": "2", "³": "3", "⁴": "4",
               "⁵": "5", "⁶": "6", "⁷": "7", "⁸": "8", "⁹": "9"}
SUBSCRIPT   = {"₀": "0", "₁": "1", "₂": "2", "₃": "3", "₄": "4", "ᵢ": "i"}


def unicode_to_latex(text: str) -> str:
    # 1) collapse runs of superscript chars (e.g. 10⁻¹⁷) -> $10^{-17}$-style.
    def sup_run(m):
        digits = "".join(SUPERSCRIPT[c] for c in m.group(0))
        return "\\textsuperscript{" + digits + "}"
    text = re.sub(r"[⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+", sup_run, text)
    def sub_run(m):
        return "\\textsubscript{" + "".join(SUBSCRIPT[c] for c in m.group(0)) + "}"
    text = re.sub(r"[₀₁₂₃₄ᵢ]+", sub_run, text)

    # 2) single-char replacements
    repl = {
        "κ": "$\\kappa$", "δ": "$\\delta$", "σ": "$\\sigma$", "χ": "$\\chi$",
        "Σ": "$\\Sigma$", "α": "$\\alpha$", "Δ": "$\\Delta$",
        "≫": "$\\gg$", "≪": "$\\ll$",
        "≥": "$\\geq$", "≤": "$\\leq$", "≈": "$\\approx$", "±": "$\\pm$",
        "×": "$\\times$", "·": "$\\cdot$", "∈": "$\\in$", "→": "$\\rightarrow$",
        "↑": "$\\uparrow$", "−": "$-$", "⌈": "$\\lceil$", "⌉": "$\\rceil$",
        "⌊": "$\\lfloor$", "⌋": "$\\rfloor$",
        "§": "\\S", "…": "\\ldots{}", "ü": "\\\"u",
        "—": "---", "–": "--",
        "’": "'", "‘": "`", "“": "``", "”": "''",
    }
    for u, l in repl.items():
        text = text.replace(u, l)

    # 3) tidy: "$\chi$$^{...}$" -> "$\chi^{...}$" and adjacent math merges
    text = text.replace("$\\chi$\\textsuperscript{2}", "$\\chi^2$")
    text = re.sub(r"\$([^$]+)\$\\textsuperscript\{([^}]+)\}", r"$\1^{\2}$", text)
    # number followed by superscript: 10\textsuperscript{-17} -> $10^{-17}$
    text = re.sub(r"(\d)\\textsuperscript\{([^}]+)\}", r"$\1^{\2}$", text)
    # merge adjacent $..$$..$
    text = text.replace("$$", "")
    return text


# ===========================================================================
# Table rebuilding.  Pandoc renders the markdown pipe-tables as `longtable`s
# with fixed-width p-columns (each 1/Ncols of \linewidth) that wrap numbers
# mid-cell ("0.998" / "±0.002" on two lines) and cram the headers.  We instead
# pull each known main-paper table out of the markdown and emit a clean LNCS
# booktabs `table` float: content-width columns (numbers never wrap), a short
# caption, and the method detail demoted to a small Note line below the rule.
# ===========================================================================

def _md_cell(cell: str) -> str:
    """One markdown table cell -> LaTeX (bold, %-escape, unicode, tight \\pm)."""
    cell = cell.strip()
    cell = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", cell)   # **x** -> \textbf{x}
    cell = cell.replace("%", r"\%")                          # pandoc would; we bypass it
    cell = unicode_to_latex(cell)
    cell = cell.replace(" $\\pm$", "\\,$\\pm$")              # tighten "x ±y" spacing
    return cell


def _split_row(row: str):
    row = row.strip()
    if row.startswith("|"):
        row = row[1:]
    if row.endswith("|"):
        row = row[:-1]
    return [c.strip() for c in row.split("|")]


def _body(body_rows):
    return " \\\\\n".join(" & ".join(_md_cell(c) for c in r) for r in body_rows) + " \\\\"


def _tbl_aggregate(body_rows):
    # Shorten the verbose row label ("Public Goods (coop. rate ↑)") to the bare
    # task name; the per-task metric is restated in the Note.  Keeps col 1 narrow
    # so the five ± columns fit the text block without wrapping.
    lines = []
    for r in body_rows:
        label = _md_cell(r[0].split(" (")[0].strip())
        lines.append(" & ".join([label] + [_md_cell(c) for c in r[1:]]))
    body = " \\\\\n".join(lines) + " \\\\"
    return (
        "\\begin{table}[tb]\n\\centering\n"
        "\\caption{Aggregate per-task performance (mean $\\pm$ bootstrap 95\\% CI half-width).}\n"
        "\\label{tab:aggregate}\n"
        "\\setlength{\\tabcolsep}{3pt}\\footnotesize\n"
        "\\begin{tabular}{@{}lccccc@{}}\n\\toprule\n"
        "Task & claude & gpt-5-mini & gemini & deepseek & qwen \\\\\n\\midrule\n"
        f"{body}\n\\bottomrule\n\\end{{tabular}}\n\n"
        "\\smallskip\n\\begin{minipage}{\\linewidth}\\footnotesize\n"
        "\\textit{Note.} Metrics (higher = stronger): Public Goods, cooperation rate; "
        "Werewolf, villager-win rate; Hanabi-Lite, score out of 15; Negotiation, "
        "proposer advantage above fair on the majority-rule subset ($n$=60 per model). "
        "CIs are half-widths of a 2{,}000-resample bootstrap 95\\% CI; non-Negotiation "
        "rows pool all cells. \\textbf{Bold} marks the row leader (all pairwise "
        "contrasts $p<10^{-16}$).\n"
        "\\end{minipage}\n\\end{table}"
    )


def _tbl_prompt(body_rows):
    return (
        "\\begin{table}[tb]\n\\centering\n"
        "\\caption{Proposer advantage above fair (pp) by prompt framing and lineup "
        "(Negotiation, $N$=3, $\\delta$=0.5, majority).}\n"
        "\\label{tab:prompt}\n"
        "\\setlength{\\tabcolsep}{5pt}\\small\n"
        "\\begin{tabular}{@{}lccccc@{}}\n\\toprule\n"
        "Prompt / lineup & gpt-5-mini & claude & gemini & deepseek & qwen \\\\\n\\midrule\n"
        f"{_body(body_rows)}\n\\bottomrule\n\\end{{tabular}}\n\n"
        "\\smallskip\n\\begin{minipage}{\\linewidth}\\footnotesize\n"
        "\\textit{Note.} ``---'' denotes a lineup not run; \\textbf{bold} highlights the "
        "values discussed in \\S5.3.\n"
        "\\end{minipage}\n\\end{table}"
    )


def _tbl_taxonomy(body_rows):
    return (
        "\\begin{table}[tb]\n\\centering\n"
        "\\caption{The eight failure modes and their prevalence over the 2{,}623 episodes.}\n"
        "\\label{tab:taxonomy}\n"
        "\\setlength{\\tabcolsep}{6pt}\\footnotesize\n"
        "\\begin{tabular}{@{}l>{\\raggedright\\arraybackslash}p{6.1cm}r@{}}\n\\toprule\n"
        "Code (task) & Definition & Count \\\\\n\\midrule\n"
        f"{_body(body_rows)}\n\\bottomrule\n\\end{{tabular}}\n\n"
        "\\smallskip\n\\begin{minipage}{\\linewidth}\\footnotesize\n"
        "\\textit{Note.} Count = episodes flagged with the mode (percent of 2{,}623). "
        "Super-categories: cooperation (A1), coordination (B1--B3), social/deduction "
        "(C1--C3), strategic exploitation (D1).\n"
        "\\end{minipage}\n\\end{table}"
    )


_TABLE_BUILDERS = [
    ("Task / Metric",    _tbl_aggregate),
    ("Negotiation cell", _tbl_prompt),
    ("Code (task)",      _tbl_taxonomy),
]


def extract_tables(md: str):
    """Pull each known markdown pipe-table (+ its ': caption' line) out of `md`,
    replace it with an ASCII token (pandoc-safe), and return
    (md_without_tables, [(token, latex), ...]).  Unknown tables are left in place
    for pandoc to render."""
    tbl_re = re.compile(
        r"(?:^\|.*\|[ \t]*\n)+"      # header + separator + body rows
        r"\n*"                        # blank line(s)
        r"(?::[ \t]*.*\n)?",          # optional pandoc ': caption' line
        re.MULTILINE,
    )
    tables = []

    def repl(m):
        block = m.group(0)
        rows = [ln for ln in block.splitlines() if ln.lstrip().startswith("|")]
        if len(rows) < 3:                       # header + separator + >=1 body row
            return block
        header = _split_row(rows[0])
        body_rows = [_split_row(r) for r in rows[2:]]   # skip the |---| separator
        builder = next((fn for sig, fn in _TABLE_BUILDERS
                        if header and header[0].startswith(sig)), None)
        if builder is None:
            return block                        # unknown table -> let pandoc handle it
        token = f"ZZZTABLE{len(tables)}ZZZ"
        tables.append((token, builder(body_rows)))
        return f"\n\n{token}\n\n"

    return tbl_re.sub(repl, md), tables


# ===========================================================================
# Reference list -> thebibliography
# ===========================================================================

def build_bibliography(refs_block: str):
    lines = [l.strip() for l in refs_block.splitlines() if l.strip() and not l.strip().startswith("*")]
    items = []
    used = set()
    for line in lines:
        m = re.match(r"^(.+?)\.\s*\((\d{4})\)", line)
        if not m:
            continue
        lead = m.group(1)
        year = m.group(2)
        # Leading (first-author) surname = text before the first comma, or the
        # whole lead for institutional authors (Anthropic, Google DeepMind...).
        leading = lead.split(",")[0].strip()
        # resolve key by EXACT (leading surname, year) match
        key = None
        for k, sn, yr in KEYS:
            if yr != year:
                continue
            if NEEDLE.get(k, sn) == leading:
                key = k
                break
        if key is None or key in used:
            continue
        used.add(key)
        # clean the reference text for LaTeX
        body = line
        body = body.replace("*", "")                       # drop md emphasis
        body = re.sub(r"https?://\S+", lambda mm: "\\url{" + mm.group(0) + "}", body)
        body = unicode_to_latex(body)
        body = body.replace("&", "\\&")
        items.append((key, body))

    out = ["\\begin{thebibliography}{99}"]
    for key, body in items:
        out.append(f"\\bibitem{{{key}}}\n{body}")
    out.append("\\end{thebibliography}")
    return "\n".join(out), [k for k, _ in items]


# ===========================================================================
# Preamble + structure
# ===========================================================================

PREAMBLE_HEAD = r"""\documentclass[runningheads]{llncs}

\usepackage[T1]{fontenc}
\usepackage{graphicx}
\graphicspath{{figures/}}
\usepackage{booktabs}
\usepackage{longtable}
\usepackage{array}
\usepackage{calc}
\usepackage{amsmath,amssymb}
\usepackage{url}
\usepackage[hidelinks]{hyperref}

% Keep text inside the right margin: a little emergency stretch lets TeX pull in
% lines that would otherwise be overfull, and long \texttt model ids are made
% breakable at their hyphens (see break_texttt) so they wrap instead of spilling.
\emergencystretch=3em

% --- pandoc helper macros (carried over because we supply our own preamble) ---
\providecommand{\tightlist}{\setlength{\itemsep}{0pt}\setlength{\parskip}{0pt}}
\providecommand{\real}[1]{#1}
\providecommand{\pandocbounded}[1]{#1}

\begin{document}
"""

# ICONIP review is single-blind by default; replace the placeholders below with
# real author info + ORCIDs. If a double-blind track is chosen, anonymize.
TITLE_BLOCK = r"""
\title{%s}
\titlerunning{Capability Profiles and Failure Fingerprints of LLM Agents}
\author{First Author\inst{1}\orcidID{0000-0000-0000-0000} \and
Second Author\inst{2}}
\authorrunning{F. Author et al.}
\institute{Affiliation One, City, Country \\
\email{first.author@example.edu} \and
Affiliation Two, City, Country}

\maketitle
"""

SUPP_TITLE_BLOCK = r"""
\title{Supplementary Material:\\%s}
\titlerunning{Supplementary Material}
\author{}
\institute{}
\maketitle
\noindent\textit{This document contains the appendices (full statistical tables,
prompts, and ablation details) for the main paper. Section, table, and equation
references point to the main paper unless stated otherwise.}\par\medskip
"""

# LNCS 2.21 (samplepaper.tex) requires a competing-interests declaration, placed
# in a \begin{credits} block just before the bibliography. Acknowledgments
# (\ackname) are optional and left for the authors to add.
CREDITS_BLOCK = r"""\begin{credits}
\subsubsection{\discintname}
The authors have no competing interests to declare that are relevant to the
content of this article.
\end{credits}"""


def pandoc_to_latex(md_text: str, shift_headings: bool = False) -> str:
    """Pandoc a markdown string to a LaTeX body."""
    out = subprocess.run(["pandoc", "--to=latex"], input=md_text,
                         capture_output=True, text=True, encoding="utf-8", check=True).stdout
    # Promote md '##'->\subsection, '###'->\subsubsection (pandoc default) up one
    # level so '##' headings become LNCS \section.
    out = out.replace("\\subsubsection", "@@SUBSEC@@")
    out = out.replace("\\subsection", "\\section")
    out = out.replace("@@SUBSEC@@", "\\subsection")
    return out


def break_texttt(body_tex: str) -> str:
    """Insert a zero-width break opportunity after each intra-word hyphen inside
    \\texttt{...} so long model ids (e.g. qwen3-next-80b-a3b-instruct) wrap at
    their hyphens instead of protruding into the right margin.  Matches one level
    of brace nesting (covers \\textsubscript{i} in the payoff formula); only
    alphanumeric-hyphen-alphanumeric is touched, so math minus ($-$) and escaped
    underscores are left alone."""
    def fix(m):
        inner = re.sub(r"(?<=[A-Za-z0-9])-(?=[A-Za-z0-9])", r"-\\allowbreak{}", m.group(1))
        return "\\texttt{" + inner + "}"
    return re.sub(r"\\texttt\{((?:[^{}]|\{[^{}]*\})*)\}", fix, body_tex)


def finalize_body(body_tex: str) -> str:
    body_tex = unicode_to_latex(body_tex)
    body_tex = break_texttt(body_tex)
    body_tex = re.sub(r"\\section\{\d+\.\s*", r"\\section{", body_tex)
    body_tex = re.sub(r"\\subsection\{\d+\.\d+\s+", r"\\subsection{", body_tex)
    body_tex = re.sub(r"\\section\{Appendix ([A-E])\.\s*", r"\\section*{Appendix \1. ", body_tex)
    body_tex = body_tex.replace("\\begin{figure}", "\\begin{figure}[tb]\n\\centering")
    body_tex = re.sub(r"\\includegraphics(\[[^\]]*\])?\{",
                      r"\\includegraphics[width=\\textwidth]{", body_tex)
    # Drop the .png extension on figure includes so graphicx prefers the vector
    # .pdf (LNCS asks for vector line-art); the .png remains as a fallback.
    body_tex = re.sub(r"(\\includegraphics(?:\[[^\]]*\])?\{figures/[^}]*?)\.png\}",
                      r"\1}", body_tex)
    # Strip any manual "Figure N:" / "Figure N." prefix inside \caption{...} so
    # LaTeX auto-numbers figures by document order (avoids doubled numbers like
    # "Fig. 2: Figure 3: ...").
    body_tex = re.sub(r"(\\caption\{)\s*Figure\s+\d+\s*[:.]\s*", r"\1", body_tex)
    # collapse the duplicated \centering pandoc sometimes emits
    body_tex = body_tex.replace("\\centering\n\\centering", "\\centering")
    # drop pandoc's horizontal-rule artifact (emitted from a '---' separator in md)
    body_tex = re.sub(r"\\begin\{center\}\\rule\{[^}]*\}\{[^}]*\}\\end\{center\}\s*",
                      "", body_tex)
    return body_tex


def report(full: str, used_keys, body_tex: str) -> None:
    cited = set()
    for grp in re.findall(r"\\cite\{([^}]+)\}", full):
        cited.update(grp.split(","))
    missing = cited - set(used_keys)
    uncited = set(used_keys) - cited
    if missing:
        print(f"  WARNING: \\cite keys with no \\bibitem: {sorted(missing)}")
    if uncited:
        print(f"  NOTE: \\bibitem never cited: {sorted(uncited)}")
    leftovers = re.findall(r"\([A-Z][A-Za-z.\-]+(?: et al\.| &[^)]*)?,\s*\d{4}[a-z]?\)", body_tex)
    if leftovers:
        print(f"  WARNING: possible unconverted citations: {leftovers[:10]}")


def split_sections(raw: str):
    """Return (title, abstract_md, keywords_md, body_md, refs_md, appendices_md)."""
    title_m = re.search(r"^#\s+(.+)", raw, re.MULTILINE)
    title = title_m.group(1).strip()
    abs_m = re.search(r"## Abstract\s*\n+(.+?)\n+\*\*Keywords\*\*:\s*([^\n]+)", raw, re.DOTALL)
    abstract_md = abs_m.group(1).strip() if abs_m else ""
    keywords_md = abs_m.group(2).strip() if abs_m else ""
    body_m = re.search(r"(## 1\.\s.*?)\n## References\n", raw, re.DOTALL)
    body_md = body_m.group(1) if body_m else ""
    refs_m = re.search(r"## References\n(.*?)(?:\n## Appendix [A-Z]|\Z)", raw, re.DOTALL)
    refs_md = refs_m.group(1) if refs_m else ""
    appx_m = re.search(r"(## Appendix [A-Z]\..*)", raw, re.DOTALL)
    appendices_md = appx_m.group(1) if appx_m else ""
    return title, abstract_md, keywords_md, body_md, refs_md, appendices_md


def build_paper(src: Path, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = src.read_text(encoding="utf-8")
    title, abstract_md, keywords_md, body_md, refs_md, appendices_md = split_sections(raw)

    body_md = convert_citations(body_md)
    body_md, tables = extract_tables(body_md)   # rebuild the 3 main tables ourselves
    abstract_md = convert_citations(abstract_md)
    combined = body_md + ("\n\n" + convert_citations(appendices_md) if appendices_md else "")

    body_tex = finalize_body(pandoc_to_latex(combined))
    for token, tex in tables:                   # swap tokens for the clean booktabs floats
        body_tex = body_tex.replace(token, tex)
    abs_tex = unicode_to_latex(pandoc_to_latex(abstract_md)).strip()
    # keywords: LNCS separates them with \and. Do the swap BEFORE unicode_to_latex,
    # which would otherwise turn "·" into $\cdot$ and hide it from the replace.
    keywords_tex = unicode_to_latex(
        keywords_md.replace(" · ", " \\and ").replace("·", " \\and ")
    )

    abstract_block = ("\\begin{abstract}\n" + abs_tex + "\n\n\\keywords{" +
                      keywords_tex + "}\n\\end{abstract}\n")
    # References use the official LNCS BibTeX style (splncs04.bst); entries live in
    # references.bib (kept in the output dir, not regenerated here).
    bib_block = "\\bibliographystyle{splncs04}\n\\bibliography{references}"
    full = (PREAMBLE_HEAD + (TITLE_BLOCK % title) + "\n" + abstract_block + "\n" +
            body_tex + "\n\n" + CREDITS_BLOCK + "\n\n" + bib_block +
            "\n\n\\end{document}\n")

    main_tex = out_dir / "main.tex"
    main_tex.write_text(full, encoding="utf-8")
    fig_dst = out_dir / "figures"
    fig_dst.mkdir(parents=True, exist_ok=True)
    for old in list(fig_dst.glob("*.png")) + list(fig_dst.glob("*.pdf")):  # clear stale
        old.unlink()
    for f in list(FIG_SRC.glob("*.png")) + list(FIG_SRC.glob("*.pdf")):
        shutil.copy(f, fig_dst / f.name)
    # Make the bundle self-contained: copy the official class + bib style alongside
    # main.tex (from the Springer template folder, if it is present).
    tmpl_dir = out_dir / "LaTeX2e+Proceedings+Templates+download"
    for fname in ("llncs.cls", "splncs04.bst"):
        if (tmpl_dir / fname).exists():
            shutil.copy(tmpl_dir / fname, out_dir / fname)
    bib_path = out_dir / "references.bib"
    bib_keys = (re.findall(r"@\w+\{([^,\s]+)\s*,", bib_path.read_text(encoding="utf-8"))
                if bib_path.exists() else [])
    print(f"Wrote {main_tex} ({main_tex.stat().st_size} bytes); "
          f"references.bib: {len(bib_keys)} entries")
    report(full, bib_keys, body_tex)


def build_supplement(src: Path, out_dir: Path):
    """Emit supplementary.tex (appendices A-E from the full draft) with its own
    bibliography so any \\cite resolves."""
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = src.read_text(encoding="utf-8")
    title, _, _, _, refs_md, appendices_md = split_sections(raw)
    if not appendices_md:
        print("No appendices in source; skipping supplement.")
        return
    appendices_md = convert_citations(appendices_md)
    body_tex = finalize_body(pandoc_to_latex(appendices_md))
    # Only carry a bibliography if the appendices actually cite something.
    if "\\cite{" in body_tex:
        bib_tex, used_keys = build_bibliography(refs_md)
    else:
        bib_tex, used_keys = "", []
    full = (PREAMBLE_HEAD + (SUPP_TITLE_BLOCK % title) + "\n" + body_tex +
            ("\n\n" + bib_tex if bib_tex else "") + "\n\n\\end{document}\n")
    supp = out_dir / "supplementary.tex"
    supp.write_text(full, encoding="utf-8")
    print(f"Wrote {supp} ({supp.stat().st_size} bytes); bib: {len(used_keys)} entries")
    report(full, used_keys, body_tex)


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=SRC_MD)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--mode", choices=["paper", "supplement"], default="paper")
    args = ap.parse_args()
    if args.mode == "paper":
        build_paper(args.src, args.out)
    else:
        build_supplement(args.src, args.out)


if __name__ == "__main__":
    main()
