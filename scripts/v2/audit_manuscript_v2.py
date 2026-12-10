"""Single-File Manuscript Prose, Anti-AI Hygiene & Static LaTeX Auditor (Phase 6C).

Audits ``paper_assets/main.tex`` (and companion ``supplement.tex``)
against all five Phase 6C exit gates:
  Gate 1: Word count (6,000-6,800 body prose words), mean sentence length
          (12.0-18.0 words overall and per main section), burstiness CV >= 0.35,
          zero sentences > 38 words, plus warnings for > 30 words, semicolons,
          and stacked conjunction chains.
  Gate 2: Zero AI buzzwords (expanded Juzek & Ward COLING 2025 list, with
          technical whitelist for "holistic" modifying judge/judging/LLM/grading/
          scoring; "robust" capped at <= 2; "comprehensive" == 0), zero stock AI
          phrases, and <= 2 formal conjunctive adverbs across the paper.
  Gate 3: Zero Generative AI writing/editing mentions (two-tier, cite-safe).
  Gate 4: Zero legacy ghost terms (strict zero tolerance).
  Gate 5: Static LaTeX & citation integrity (0 \\input{}, 0 non-ASCII chars,
          0 straight double quotes in prose, balanced braces & environments,
          every \\Val* macro defined, every \\cite* key in refs.bib, every
          \\includegraphics target present on disk).

Exports per-section and overall metrics to ``results/v2/manuscript_audit.csv``.
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.v2.benchmark import load_paths_config


# ---------------------------------------------------------------------------
# Gate thresholds & rule lexicons
# ---------------------------------------------------------------------------

WORD_COUNT_MIN = 6000
WORD_COUNT_MAX = 6800
MEAN_SENT_MIN = 12.0
MEAN_SENT_MAX = 18.0
BURSTINESS_CV_MIN = 0.35
HARD_MAX_SENT_WORDS = 38
WARN_MAX_SENT_WORDS = 30
ROBUST_MAX_COUNT = 2
FORMAL_CONJ_ADV_MAX_COUNT = 2

# Expanded Juzek & Ward (COLING 2025) focal list (hard zero tolerance)
AI_BUZZWORD_PATTERNS: Tuple[Tuple[str, str], ...] = (
    ("delve*", r"\bdelve\w*\b"),
    ("showcase*", r"\bshowcase\w*\b"),
    ("boast*", r"\bboast\w*\b"),
    ("underscore*", r"\bunderscore\w*\b"),
    ("comprehend*", r"\bcomprehend\w*\b"),
    ("intricac*", r"\bintricac\w*\b"),
    ("intricate", r"\bintricate\b"),
    ("surpass*", r"\bsurpass\w*\b"),
    ("garner*", r"\bgarner\w*\b"),
    ("emphasi*", r"\bemphasi\w*\b"),
    ("realm", r"\brealm\w*\b"),
    ("groundbreaking", r"\bgroundbreaking\b"),
    ("advancement*", r"\badvancement\w*\b"),
    ("pivotal", r"\bpivotal\b"),
    ("crucial", r"\bcrucial\w*\b"),
    ("leverage*", r"\bleverage\w*\b"),
    ("seamless*", r"\bseamless\w*\b"),
    ("noteworthy", r"\bnoteworthy\b"),
    ("foster*", r"\bfoster\w*\b"),
    ("harness*", r"\bharness\w*\b"),
    ("paradigm", r"\bparadigm\w*\b"),
    ("testament", r"\btestament\b"),
    ("landscape", r"\blandscape\w*\b"),
    ("navigate*", r"\bnavigate\w*\b"),
    ("multifaceted", r"\bmultifaceted\b"),
    ("nuanced", r"\bnuanced\b"),
    ("revolutionize*", r"\brevolutioniz\w*\b"),
    ("unprecedented", r"\bunprecedented\b"),
    ("tapestry", r"\btapestry\b"),
    ("comprehensive*", r"\bcomprehensive\w*\b"),
)

ROBUST_PATTERN = re.compile(r"\brobust\w*\b", re.IGNORECASE)

# "holistic" is permitted ONLY when modifying judge/judging/LLM/grading/scoring
HOLISTIC_ALLOWED_PATTERN = re.compile(
    r"\bholistic\s+(?:(?:llm|json|human)\s+)?(?:judge\w*|judging|llm\w*|grading|scoring)\b",
    re.IGNORECASE,
)
HOLISTIC_ANY_PATTERN = re.compile(r"\bholistic\w*\b", re.IGNORECASE)

STOCK_AI_PHRASES: Tuple[str, ...] = (
    "it is important to note",
    "it is worth noting",
    "plays a crucial role",
    "in the realm of",
    "a wide range of",
    "sheds light on",
    "paves the way",
    "delving into",
    "to the best of our knowledge",
    "in summary",
    "rich tapestry",
    "deep dive",
    "game-changer",
    "game changer",
    "in today's",
    "taken together,",
)

FORMAL_CONJUNCTIVE_ADVERBS: Tuple[str, ...] = (
    "importantly,",
    "notably,",
    "furthermore,",
    "moreover,",
    "additionally,",
)

GENAI_HARD_PHRASES: Tuple[Tuple[str, str], ...] = (
    ("declaration of generative", r"declaration\s+of\s+generative"),
    ("generative ai and ai-assisted", r"generative\s+ai\s+and\s+ai[-\s]assisted"),
    ("ai-assisted writing", r"ai[-\s]assisted\s+writing"),
    ("ai writing", r"\bai\s+writing\b"),
    ("writing assistance", r"writing\s+assistance"),
    ("in the writing process", r"in\s+the\s+writing\s+process"),
    ("language editing by", r"language\s+editing\s+by"),
    ("assisted in writing", r"assisted\s+in\s+writing"),
    ("llm-assisted writing", r"llm[-\s]assisted\s+writing"),
    ("ai-generated prose", r"ai[-\s]generated\s+prose"),
    ("grammarly", r"\bgrammarly\b"),
    ("claude", r"\bclaude\b"),
    ("copilot", r"\bcopilot\b"),
)

GENAI_SOFT_PHRASES: Tuple[Tuple[str, str], ...] = (
    ("generative ai", r"\bgenerative\s+ai\b"),
    ("chatgpt", r"\bchatgpt\b"),
)

LEGACY_GHOST_PATTERNS: Tuple[Tuple[str, str], ...] = (
    ("frozen-2026-10-25", r"frozen-2026-10-25"),
    ("sources set the ceiling", r"sources\s+set\s+the\s+ceiling"),
    ("set a", r"\bset\s+a\b"),
    ("set b", r"\bset\s+b\b"),
    ("round 2", r"\bround\s+2\b"),
    ("round 3", r"\bround\s+3\b"),
    ("mimo", r"\bmimo\b"),
    ("gpt-6 luna", r"gpt-6\s+luna"),
    ("part-by-part", r"part-by-part"),
    ("part by part", r"part\s+by\s+part"),
    ("h1 was not supported", r"h1\s+was\s+not\s+supported"),
    ("pre-registered superiority", r"pre-registered\s+superiority"),
    (r"\NumA", r"\\NumA\b"),
    (r"\NumB", r"\\NumB\b"),
    (r"\NumEnr", r"\\NumEnr\b"),
    (r"\NumEV", r"\\NumEV\b"),
    (r"\NumCEIL", r"\\NumCEIL\b"),
    (r"\NumLOO", r"\\NumLOO\b"),
)

STACKED_CONJUNCTION_PATTERNS: Tuple[Tuple[str, str], ...] = (
    ("not only ... but also", r"\bnot\s+only\b.+\bbut\s+also\b"),
    ("and ... while ... whereas", r"\band\b.+\bwhile\b.+\bwhereas\b"),
    ("while ... whereas", r"\bwhile\b.+\bwhereas\b"),
    ("whereas ... while", r"\bwhereas\b.+\bwhile\b"),
)

# Abbreviations that end with a period and must NOT split sentences
ABBREV_WORDS = (
    "Dr", "Mr", "Mrs", "Ms", "Prof", "Md", "St", "vs", "etc", "al",
    "Fig", "Figs", "Tab", "Eq", "Eqs", "Sec", "Ref", "No", "Vol",
    "approx", "incl", "neg", "cf", "i.e", "e.g", "B.Pharm", "M.Sc",
    "Ph.D", "U.S", "U.K",
)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class SectionMetrics:
    section_id: str
    section_title: str
    is_prose_body: bool
    word_count: int
    sentence_count: int
    mean_sent_len: float
    sd_sent_len: float
    burstiness_cv: float
    max_sent_len: int
    n_sent_gt_30: int
    n_sent_gt_38: int
    n_semicolons: int
    n_stacked_conj: int
    n_ai_buzzwords: int
    n_stock_phrases: int
    n_formal_conj_adv: int
    sentences: List[str] = field(default_factory=list)


@dataclass
class AuditReport:
    main_tex_path: Path
    supplement_tex_path: Optional[Path]
    refs_bib_path: Optional[Path]
    sections: List[SectionMetrics]
    total_body_words: int
    total_body_sentences: int
    overall_mean_sent_len: float
    overall_sd_sent_len: float
    overall_burstiness_cv: float
    overall_max_sent_len: int
    hard_failures: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    gate_status: Dict[str, str] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return len(self.hard_failures) == 0


# ---------------------------------------------------------------------------
# LaTeX parsing & stripping helpers
# ---------------------------------------------------------------------------

def strip_latex_comments(text: str) -> str:
    """Remove unescaped % comments line-by-line while preserving \\%."""
    out_lines: List[str] = []
    for line in text.splitlines():
        i = 0
        cut = len(line)
        while i < len(line):
            ch = line[i]
            if ch == "\\":
                i += 2
                continue
            if ch == "%":
                cut = i
                break
            i += 1
        out_lines.append(line[:cut])
    return "\n".join(out_lines)


def extract_defined_macros(tex: str) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Return (macros_in_generated_block, all_Val_macros_defined)."""
    all_defs: Dict[str, str] = {}
    for m in re.finditer(r"\\newcommand\{\\(Val[A-Za-z0-9]+)\}\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", tex):
        all_defs[m.group(1)] = m.group(2)

    block_defs: Dict[str, str] = {}
    m_blk = re.search(
        r"%%\s*BEGIN\s+GENERATED\s+MACROS(.*?)%%\s*END\s+GENERATED\s+MACROS",
        tex,
        flags=re.DOTALL,
    )
    if m_blk:
        for m in re.finditer(
            r"\\newcommand\{\\(Val[A-Za-z0-9]+)\}\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}",
            m_blk.group(1),
        ):
            block_defs[m.group(1)] = m.group(2)
    return block_defs, all_defs


def _clean_macro_value_for_prose(val: str) -> str:
    """Convert a LaTeX macro value into a clean single-token prose stand-in."""
    s = val.replace(r"\%", "%").replace(r"\$", "__DOLLAR__")
    s = re.sub(r"\\times\s*", "x", s)
    s = re.sub(r"\\[a-zA-Z]+", "", s)
    s = s.replace("{", "").replace("}", "").replace("^", "").strip()
    # Collapse spaces inside numeric expressions like "< 10-6" so they count cleanly
    s = re.sub(r"\s+", "", s)
    return s if s else "0"


def expand_val_macros(text: str, macro_map: Dict[str, str]) -> str:
    """Replace \\ValFoo{} or \\ValFoo with cleaned value tokens."""
    def _repl(match: re.Match) -> str:
        name = match.group(1)
        if name in macro_map:
            return _clean_macro_value_for_prose(macro_map[name])
        return "0"

    return re.sub(r"\\(Val[A-Za-z0-9]+)(?:\{\}|(?![A-Za-z0-9]))", _repl, text)


def strip_citations(text: str) -> str:
    """Remove \\cite, \\citep, \\citet, \\citeauthor, \\citeyear and their arguments."""
    pattern = re.compile(
        r"\\cite[a-zA-Z]*\s*(?:\[[^\]]*\]\s*)*\{[^}]*\}"
    )
    return pattern.sub(" ", text)


def strip_environments(text: str, env_names: Sequence[str]) -> str:
    """Remove full \\begin{env}...\\end{env} blocks for listed environments."""
    out = text
    for env in env_names:
        pat = re.compile(
            rf"\\begin\{{{re.escape(env)}\}}.*?\\end\{{{re.escape(env)}\}}",
            flags=re.DOTALL,
        )
        out = pat.sub("\n", out)
    return out


def strip_command_with_braces(text: str, cmd_names: Sequence[str], keep_arg: bool = False) -> str:
    """Strip or unwrap single-brace LaTeX commands like \\textbf{...} or \\label{...}."""
    out = text
    for cmd in cmd_names:
        pat = re.compile(rf"\\{re.escape(cmd)}\*?(?:\[[^\]]*\])?\{{")
        idx = 0
        pieces: List[str] = []
        while True:
            m = pat.search(out, idx)
            if not m:
                pieces.append(out[idx:])
                break
            pieces.append(out[idx:m.start()])
            # Find matching closing brace
            depth = 1
            j = m.end()
            while j < len(out) and depth > 0:
                if out[j] == "\\" and j + 1 < len(out):
                    j += 2
                    continue
                if out[j] == "{":
                    depth += 1
                elif out[j] == "}":
                    depth -= 1
                j += 1
            inner = out[m.end():j - 1] if depth == 0 else out[m.end():]
            if keep_arg:
                pieces.append(inner)
            else:
                pieces.append(" ")
            idx = j
        out = "".join(pieces)
    return out


def clean_latex_to_prose(
    raw_chunk: str,
    macro_map: Dict[str, str],
    strip_paragraphs: bool = True,
) -> str:
    """Convert a LaTeX body section chunk to clean plain text for cadence/word stats."""
    text = strip_latex_comments(raw_chunk)
    # Remove floats, algorithms, equations, code listings, tabulars
    text = strip_environments(
        text,
        (
            "table*", "table", "figure*", "figure", "algorithm", "algorithm*",
            "equation", "equation*", "align", "align*", "gather", "gather*",
            "lstlisting", "tabular", "tabularx", "keyword",
        ),
    )
    # Remove display math \[ ... \] and $$ ... $$
    text = re.sub(r"\\\[.*?\\\]", " ", text, flags=re.DOTALL)
    text = re.sub(r"\$\$.*?\$\$", " ", text, flags=re.DOTALL)

    # Protect literal currency \$ BEFORE inline-math stripping
    text = text.replace(r"\$", "__DOLLAR__")

    # Expand \Val... macros (they also emit __DOLLAR__ for currency)
    text = expand_val_macros(text, macro_map)

    # Strip citations completely
    text = strip_citations(text)

    # Drop structural / metadata commands
    drop_cmds = [
        "label", "caption", "includegraphics", "bibliographystyle", "bibliography",
        "footnote", "cortext", "fntext", "ead", "affiliation", "journal",
        "title", "author", "subsection", "subsubsection",
    ]
    if strip_paragraphs:
        drop_cmds.append("paragraph")
    text = strip_command_with_braces(text, drop_cmds, keep_arg=False)

    # Replace \ref / \eqref with single word token "1"
    text = re.sub(r"\\(?:eq)?ref\{[^}]*\}", "1", text)

    # Convert \item into clean paragraph boundary so list items never merge
    text = re.sub(r"\\begin\{(?:enumerate|itemize)\}(?:\[[^\]]*\])?", "\n\n", text)
    text = re.sub(r"\\end\{(?:enumerate|itemize)\}", "\n\n", text)
    text = re.sub(r"\\item\b(?:\[[^\]]*\])?", "\n\n", text)

    # Unwrap inline formatting commands (run thrice for nested formatting like \textbf{\texttt{...}})
    unwrap_cmds = [
        "textbf", "textit", "emph", "texttt", "textsc", "text", "mathrm",
        "underline", "textrm", "textsf",
    ]
    if not strip_paragraphs:
        unwrap_cmds.append("paragraph")
    for _ in range(3):
        text = strip_command_with_braces(text, unwrap_cmds, keep_arg=True)

    # Handle inline math $...$ cleanly (collapse to readable words/tokens)
    def _clean_inline_math(m: re.Match) -> str:
        inner = m.group(1)
        inner = inner.replace(r"\le", "<=").replace(r"\ge", ">=").replace(r"\times", "x")
        inner = inner.replace(r"\to", "to").replace(r"\rightarrow", "to")
        inner = re.sub(r"\\(?:text|mathrm|textsc|mathcal)\{([^}]*)\}", r"\1", inner)
        inner = re.sub(r"\\[a-zA-Z]+", " ", inner)
        inner = inner.replace("{", "").replace("}", "").replace("_", " ").replace("^", "")
        inner = re.sub(r"\s+", " ", inner).strip()
        return f" {inner} " if inner else " "

    text = re.sub(r"\$([^$]+)\$", _clean_inline_math, text)

    # Clean LaTeX escapes & punctuation
    text = text.replace("__DOLLAR__", "$")
    text = text.replace(r"\%", "%").replace(r"\&", "&")
    text = text.replace(r"\_", "_").replace(r"\#", "#")
    text = text.replace("~", " ")
    text = text.replace(r"\ ", " ")
    text = text.replace(r"\\", " ")
    text = text.replace("---", " -- ").replace("--", "-")
    text = text.replace("``", '"').replace("''", '"')

    # Drop any leftover LaTeX control sequences like \noindent, \clearpage, \centering
    text = re.sub(r"\\[a-zA-Z]+\*?", " ", text)
    text = text.replace("{", " ").replace("}", " ")

    # Normalize whitespace while preserving paragraph breaks
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.splitlines()]
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_sentences(plain_text: str) -> List[str]:
    """Abbreviation-aware, decimal-aware sentence splitter."""
    if not plain_text.strip():
        return []

    sentences: List[str] = []
    # Split first by double-newline paragraph/item boundaries
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", plain_text) if p.strip()]

    abbrev_re = re.compile(
        r"\b(?:" + "|".join(re.escape(a) for a in ABBREV_WORDS) + r")\.$"
    )
    single_initial_re = re.compile(r"\b[A-Z]\.$")

    for para in paragraphs:
        flat = re.sub(r"\s+", " ", para).strip()
        if not flat:
            continue

        # Protect known abbreviations and decimals by scanning tokens
        tokens = flat.split(" ")
        cur: List[str] = []
        for idx, tok in enumerate(tokens):
            cur.append(tok)
            stripped = tok.rstrip('"\')]}:')
            if not stripped:
                continue
            ends_punct = stripped[-1] in ".!?"
            if not ends_punct:
                continue
            # Do not split on decimals like 0.05 or ellipses ...
            if stripped.endswith("..."):
                continue
            # Do not split on abbreviations like Dr., vs., al., Fig., neg., B.Pharm.
            if abbrev_re.search(stripped) or single_initial_re.search(stripped):
                continue
            # Do not split on "e.g." / "i.e." with trailing punctuation
            if stripped.lower() in ("e.g.", "i.e.", "vs.", "etc.", "al.", "dr.", "ms.", "mr.", "md.", "neg.", "tok."):
                continue
            # Never split on a leading item number like "1." or "3.2." at start of a line
            if stripped.endswith(".") and len(cur) == 1:
                if re.fullmatch(r"\d+(?:\.\d+)*\.", stripped):
                    continue
            sent = " ".join(cur).strip()
            if sent:
                sentences.append(sent)
            cur = []

        if cur:
            rem = " ".join(cur).strip()
            if rem:
                sentences.append(rem)

    # Filter out trivial artifacts with 0 word tokens
    return [s for s in sentences if count_words(s) > 0]


def count_words(text: str) -> int:
    """Count readable word tokens (keeping decimals, percentages, currency, and identifiers intact)."""
    tokens = re.findall(r"\$?[A-Za-z0-9]+(?:[-'_/.,][A-Za-z0-9]+)*%?", text)
    return len(tokens)


# ---------------------------------------------------------------------------
# Document section parser
# ---------------------------------------------------------------------------

def parse_main_sections(tex: str, macro_map: Dict[str, str]) -> List[Tuple[str, str, bool, str]]:
    """Extract (section_id, title, is_prose_body, raw_latex_chunk) from main.tex.

    Returns Abstract + every \\section{...} (prose_body=True) and \\section*{...}
    (backmatter, prose_body=False).
    """
    no_comments = strip_latex_comments(tex)
    m_doc = re.search(r"\\begin\{document\}(.*?)\\end\{document\}", no_comments, flags=re.DOTALL)
    body = m_doc.group(1) if m_doc else no_comments

    # Strip bibliography commands at the end
    body = re.sub(r"\\bibliographystyle\{[^}]*\}.*$", "", body, flags=re.DOTALL)

    chunks: List[Tuple[str, str, bool, str]] = []

    # 1. Abstract
    m_abs = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", body, flags=re.DOTALL)
    if m_abs:
        chunks.append(("abstract", "Abstract", True, m_abs.group(1)))

    # 2. All \section{...} and \section*{...}
    sec_re = re.compile(r"\\section(\*?)\{([^}]*)\}")
    matches = list(sec_re.finditer(body))
    numbered_idx = 0
    back_idx = 0
    for i, m in enumerate(matches):
        is_starred = m.group(1) == "*"
        title = m.group(2).strip()
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(body)
        chunk = body[start:end]
        if is_starred:
            back_idx += 1
            chunks.append((f"backmatter_{back_idx}", title, False, chunk))
        else:
            numbered_idx += 1
            chunks.append((f"sec_{numbered_idx}", title, True, chunk))

    return chunks


# ---------------------------------------------------------------------------
# Gate checks
# ---------------------------------------------------------------------------

def check_balanced_braces(tex_no_comments: str) -> List[str]:
    """Verify balanced {} ignoring escaped braces and lstlisting blocks."""
    cleaned = strip_environments(tex_no_comments, ("lstlisting",))
    depth = 0
    line_num = 1
    issues: List[str] = []
    i = 0
    while i < len(cleaned):
        ch = cleaned[i]
        if ch == "\n":
            line_num += 1
            i += 1
            continue
        if ch == "\\" and i + 1 < len(cleaned):
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                issues.append(f"Unmatched closing brace '}}' near line {line_num}")
                depth = 0
        i += 1
    if depth != 0:
        issues.append(f"Unclosed opening braces at EOF (remaining depth={depth})")
    return issues


def check_balanced_environments(tex_no_comments: str) -> List[str]:
    """Verify matching \\begin{env}...\\end{env} pairs ignoring lstlisting internals."""
    cleaned = strip_environments(tex_no_comments, ("lstlisting",))
    stack: List[Tuple[str, int]] = []
    issues: List[str] = []
    env_re = re.compile(r"\\(begin|end)\{([^}]+)\}")
    for m in env_re.finditer(cleaned):
        kind, env = m.group(1), m.group(2)
        line_num = cleaned.count("\n", 0, m.start()) + 1
        if kind == "begin":
            stack.append((env, line_num))
        else:
            if not stack:
                issues.append(f"Unexpected \\end{{{env}}} at line {line_num} with empty stack")
            elif stack[-1][0] != env:
                top_env, top_line = stack[-1]
                issues.append(
                    f"Mismatched \\end{{{env}}} at line {line_num} (expected \\end{{{top_env}}} from line {top_line})"
                )
            else:
                stack.pop()
    for env, line_num in stack:
        issues.append(f"Unclosed \\begin{{{env}}} from line {line_num}")
    return issues


def check_straight_double_quotes(tex_no_comments: str, filename: str) -> List[str]:
    """Check for straight double quotes in prose (outside lstlisting and \\texttt{...})."""
    cleaned = strip_environments(tex_no_comments, ("lstlisting",))
    # Remove preamble
    m_doc = re.search(r"\\begin\{document\}(.*?)\\end\{document\}", cleaned, flags=re.DOTALL)
    body = m_doc.group(1) if m_doc else cleaned
    # Remove \texttt{...} code literals which may legitimately show JSON tokens
    body_no_code = strip_command_with_braces(body, ("texttt",), keep_arg=False)
    issues: List[str] = []
    for line_idx, line in enumerate(body_no_code.splitlines(), start=1):
        # Ignore escaped \" accent commands
        line_clean = line.replace(r'\"', "")
        if '"' in line_clean:
            snippet = line.strip()[:100]
            issues.append(f"{filename}: straight double quote in prose (body line ~{line_idx}): {snippet}")
    return issues


def parse_bib_keys(bib_text: str) -> set[str]:
    return set(re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", bib_text))


def find_used_cite_keys(tex_no_comments: str) -> set[str]:
    keys: set[str] = set()
    for m in re.finditer(r"\\cite[a-zA-Z]*\s*(?:\[[^\]]*\]\s*)*\{([^}]*)\}", tex_no_comments):
        for part in m.group(1).split(","):
            k = part.strip()
            if k:
                keys.add(k)
    return keys


def find_used_val_macros(tex_no_comments: str) -> set[str]:
    # Strip macro definitions before scanning usages
    without_defs = re.sub(
        r"\\newcommand\{\\(Val[A-Za-z0-9]+)\}\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}",
        "",
        tex_no_comments,
    )
    return set(re.findall(r"\\(Val[A-Za-z0-9]+)\b", without_defs))


def find_includegraphics_targets(tex_no_comments: str) -> List[str]:
    return re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex_no_comments)


def scan_gate2_on_text(
    text: str,
    label: str,
) -> Tuple[List[str], List[str], int, List[str]]:
    """Scan a plain-text chunk for Gate 2 violations.

    Returns (buzzword_hits, stock_phrase_hits, robust_count, formal_adv_hits).
    """
    buzz_hits: List[str] = []
    for name, pat in AI_BUZZWORD_PATTERNS:
        for m in re.finditer(pat, text, flags=re.IGNORECASE):
            buzz_hits.append(f"{label}: AI buzzword '{m.group(0)}' ({name})")

    # Holistic whitelist check
    allowed_spans = [m.span() for m in HOLISTIC_ALLOWED_PATTERN.finditer(text)]
    for m in HOLISTIC_ANY_PATTERN.finditer(text):
        start, end = m.span()
        if not any(a <= start and end <= b for a, b in allowed_spans):
            ctx = text[max(0, start - 20):min(len(text), end + 35)].replace("\n", " ")
            buzz_hits.append(f"{label}: non-whitelisted 'holistic' usage: ...{ctx}...")

    robust_count = len(ROBUST_PATTERN.findall(text))

    lowered = text.lower()
    stock_hits: List[str] = []
    for phrase in STOCK_AI_PHRASES:
        if phrase in lowered:
            stock_hits.append(f"{label}: stock AI phrase '{phrase}'")

    formal_hits: List[str] = []
    for adv in FORMAL_CONJUNCTIVE_ADVERBS:
        for m in re.finditer(r"\b" + re.escape(adv), lowered):
            formal_hits.append(f"{label}: formal conjunctive adverb '{adv}'")

    return buzz_hits, stock_hits, robust_count, formal_hits


def scan_gate3_genai(
    tex: str,
    filename: str,
) -> Tuple[List[str], List[str]]:
    """Two-tier, cite-safe Generative AI writing mention check."""
    no_comments = strip_latex_comments(tex)
    no_cites = strip_citations(no_comments)
    hard_hits: List[str] = []
    soft_hits: List[str] = []

    # Check stripped document body (excluding lstlisting prompts if any)
    m_doc = re.search(r"\\begin\{document\}(.*?)\\end\{document\}", no_cites, flags=re.DOTALL)
    body = m_doc.group(1) if m_doc else no_cites
    body_no_code = strip_environments(body, ("lstlisting",))

    for name, pat in GENAI_HARD_PHRASES:
        for m in re.finditer(pat, body_no_code, flags=re.IGNORECASE):
            ctx = body_no_code[max(0, m.start() - 25):min(len(body_no_code), m.end() + 25)].replace("\n", " ")
            hard_hits.append(f"{filename}: forbidden GenAI phrase '{name}': ...{ctx}...")

    # Backmatter \section*{...} title check
    for m in re.finditer(r"\\section\*\{([^}]*)\}", body_no_code):
        title = m.group(1)
        if re.search(r"generative|\bai\b", title, flags=re.IGNORECASE):
            hard_hits.append(f"{filename}: forbidden backmatter heading '\\section*{{{title}}}'")

    for name, pat in GENAI_SOFT_PHRASES:
        for m in re.finditer(pat, body_no_code, flags=re.IGNORECASE):
            ctx = body_no_code[max(0, m.start() - 25):min(len(body_no_code), m.end() + 25)].replace("\n", " ")
            soft_hits.append(f"{filename}: soft warning '{name}': ...{ctx}...")

    return hard_hits, soft_hits


def scan_gate4_legacy(tex: str, filename: str) -> List[str]:
    """Strict zero-tolerance scan for legacy ghost terms across full file (cite-safe)."""
    no_cites = strip_citations(tex)
    hits: List[str] = []
    for name, pat in LEGACY_GHOST_PATTERNS:
        for m in re.finditer(pat, no_cites, flags=re.IGNORECASE):
            line_num = no_cites.count("\n", 0, m.start()) + 1
            ctx = no_cites[max(0, m.start() - 25):min(len(no_cites), m.end() + 25)].replace("\n", " ")
            hits.append(f"{filename}:{line_num}: legacy ghost term '{name}': ...{ctx}...")
    return hits


def scan_gate5_static(
    tex: str,
    tex_path: Path,
    bib_keys: Optional[set[str]],
    check_macros: bool = True,
) -> List[str]:
    """Static LaTeX and citation integrity gate."""
    issues: List[str] = []
    fname = tex_path.name
    no_comments = strip_latex_comments(tex)

    # 1. Zero \input{} directives (outside comments)
    for m in re.finditer(r"\\input\s*\{([^}]*)\}", no_comments):
        line_num = no_comments.count("\n", 0, m.start()) + 1
        issues.append(f"{fname}:{line_num}: forbidden \\input{{{m.group(1)}}}")

    # 2. Zero non-ASCII characters anywhere in file
    for line_idx, line in enumerate(tex.splitlines(), start=1):
        non_ascii = [(col, ch, ord(ch)) for col, ch in enumerate(line, start=1) if ord(ch) > 127]
        if non_ascii:
            col, ch, code = non_ascii[0]
            issues.append(
                f"{fname}:{line_idx}:{col}: non-ASCII char {repr(ch)} (U+{code:04X})"
            )

    # 3. Zero straight double quotes in prose
    issues.extend(check_straight_double_quotes(no_comments, fname))

    # 3b. Zero '--' inside \texttt{...} (renders as blank gap under T1+times)
    for m in re.finditer(r"\\texttt\{[^}]*--[^}]*\}", no_comments):
        line_num = no_comments.count("\n", 0, m.start()) + 1
        issues.append(f"{fname}:{line_num}: '--' inside \\texttt renders blank under T1+times: {m.group(0)}")

    # 4. Balanced braces and environments
    for msg in check_balanced_braces(no_comments):
        issues.append(f"{fname}: {msg}")
    for msg in check_balanced_environments(no_comments):
        issues.append(f"{fname}: {msg}")

    # 5. Every \Val* macro used is defined inside %% BEGIN/END GENERATED MACROS
    if check_macros:
        block_defs, _ = extract_defined_macros(tex)
        used_macros = find_used_val_macros(no_comments)
        undefined_macros = sorted(used_macros - set(block_defs.keys()))
        for mac in undefined_macros:
            issues.append(f"{fname}: undefined \\{mac} (missing from GENERATED MACROS block)")

    # 6. Every \cite* key exists in refs.bib
    if bib_keys is not None:
        used_cites = find_used_cite_keys(no_comments)
        missing_cites = sorted(used_cites - bib_keys)
        for key in missing_cites:
            issues.append(f"{fname}: citation key '{key}' missing from refs.bib")

    # 7. Every \includegraphics target exists on disk
    for target in find_includegraphics_targets(no_comments):
        resolved = tex_path.parent / target
        if not resolved.exists():
            # Also check with .pdf/.png fallback if extension omitted
            if not any((tex_path.parent / f"{target}{ext}").exists() for ext in (".pdf", ".png", ".jpg")):
                issues.append(f"{fname}: missing \\includegraphics target '{target}'")

    return issues


# ---------------------------------------------------------------------------
# Main audit runner
# ---------------------------------------------------------------------------

def audit_manuscript(
    main_tex_path: Path,
    supplement_tex_path: Optional[Path] = None,
    refs_bib_path: Optional[Path] = None,
) -> AuditReport:
    main_tex = main_tex_path.read_text(encoding="utf-8")
    block_defs, all_defs = extract_defined_macros(main_tex)
    macro_map = block_defs if block_defs else all_defs

    bib_keys: Optional[set[str]] = None
    if refs_bib_path is not None and refs_bib_path.exists():
        bib_keys = parse_bib_keys(refs_bib_path.read_text(encoding="utf-8"))

    raw_sections = parse_main_sections(main_tex, macro_map)
    section_metrics: List[SectionMetrics] = []

    gate1_fails: List[str] = []
    gate1_warns: List[str] = []
    gate2_fails: List[str] = []
    gate2_warns: List[str] = []

    total_robust = 0
    total_formal_adv: List[str] = []
    all_body_sent_lens: List[int] = []

    for sec_id, title, is_body, chunk in raw_sections:
        prose = clean_latex_to_prose(chunk, macro_map, strip_paragraphs=True)
        prose_with_headings = clean_latex_to_prose(chunk, macro_map, strip_paragraphs=False)
        sentences = split_sentences(prose)
        sent_lens = [count_words(s) for s in sentences]
        n_words = sum(sent_lens)
        n_sents = len(sent_lens)
        mean_len = (n_words / n_sents) if n_sents else 0.0
        if n_sents > 1:
            var = sum((x - mean_len) ** 2 for x in sent_lens) / n_sents
            sd_len = math.sqrt(var)
        else:
            sd_len = 0.0
        cv = (sd_len / mean_len) if mean_len > 0 else 0.0
        max_len = max(sent_lens) if sent_lens else 0
        gt_30 = [s for s, l in zip(sentences, sent_lens) if l > WARN_MAX_SENT_WORDS]
        gt_38 = [s for s, l in zip(sentences, sent_lens) if l > HARD_MAX_SENT_WORDS]
        n_semi = prose.count(";")

        stacked_hits: List[str] = []
        for s in sentences:
            for pname, pat in STACKED_CONJUNCTION_PATTERNS:
                if re.search(pat, s, flags=re.IGNORECASE):
                    stacked_hits.append(f"{title}: stacked conjunction ({pname}): {s[:110]}")

        # Gate 2 scan on prose + section title + paragraph headings
        scan_text = f"{title}. {prose_with_headings}"
        buzz_hits, stock_hits, robust_n, formal_hits = scan_gate2_on_text(scan_text, title)
        total_robust += robust_n
        total_formal_adv.extend(formal_hits)

        section_metrics.append(
            SectionMetrics(
                section_id=sec_id,
                section_title=title,
                is_prose_body=is_body,
                word_count=n_words,
                sentence_count=n_sents,
                mean_sent_len=round(mean_len, 2),
                sd_sent_len=round(sd_len, 2),
                burstiness_cv=round(cv, 3),
                max_sent_len=max_len,
                n_sent_gt_30=len(gt_30),
                n_sent_gt_38=len(gt_38),
                n_semicolons=n_semi,
                n_stacked_conj=len(stacked_hits),
                n_ai_buzzwords=len(buzz_hits),
                n_stock_phrases=len(stock_hits),
                n_formal_conj_adv=len(formal_hits),
                sentences=sentences,
            )
        )

        gate2_fails.extend(buzz_hits)
        gate2_fails.extend(stock_hits)

        if is_body:
            all_body_sent_lens.extend(sent_lens)
            if not (MEAN_SENT_MIN <= mean_len <= MEAN_SENT_MAX):
                gate1_fails.append(
                    f"Gate 1 ({title}): mean sentence length {mean_len:.2f} outside [{MEAN_SENT_MIN}, {MEAN_SENT_MAX}]"
                )
            for s in gt_38:
                gate1_fails.append(
                    f"Gate 1 ({title}): sentence > {HARD_MAX_SENT_WORDS} words ({count_words(s)}w): {s}"
                )
            for s in gt_30:
                if count_words(s) <= HARD_MAX_SENT_WORDS:
                    gate1_warns.append(
                        f"Gate 1 warn ({title}): sentence > {WARN_MAX_SENT_WORDS} words ({count_words(s)}w): {s}"
                    )
            if n_semi > 0:
                gate1_warns.append(f"Gate 1 warn ({title}): {n_semi} semicolon(s) in prose")
            gate1_warns.extend(f"Gate 1 warn: {h}" for h in stacked_hits)

    # Also check Statement of Significance box / table captions for Gate 2 buzzwords & stock phrases
    # (just captions and Statement of Significance text, not table headers)
    no_comments_main = strip_latex_comments(main_tex)
    for m_cap in re.finditer(r"\\caption\{", no_comments_main):
        depth = 1
        j = m_cap.end()
        while j < len(no_comments_main) and depth > 0:
            if no_comments_main[j] == "\\" and j + 1 < len(no_comments_main):
                j += 2
                continue
            if no_comments_main[j] == "{":
                depth += 1
            elif no_comments_main[j] == "}":
                depth -= 1
            j += 1
        cap_text = clean_latex_to_prose(no_comments_main[m_cap.end():j - 1], macro_map)
        b_h, s_h, r_n, f_h = scan_gate2_on_text(cap_text, "Caption")
        gate2_fails.extend(b_h)
        gate2_fails.extend(s_h)
        total_robust += r_n
        total_formal_adv.extend(f_h)

    # Overall body cadence stats
    total_body_words = sum(all_body_sent_lens)
    total_body_sentences = len(all_body_sent_lens)
    overall_mean = (total_body_words / total_body_sentences) if total_body_sentences else 0.0
    if total_body_sentences > 1:
        overall_sd = math.sqrt(
            sum((x - overall_mean) ** 2 for x in all_body_sent_lens) / total_body_sentences
        )
    else:
        overall_sd = 0.0
    overall_cv = (overall_sd / overall_mean) if overall_mean > 0 else 0.0
    overall_max = max(all_body_sent_lens) if all_body_sent_lens else 0

    if not (WORD_COUNT_MIN <= total_body_words <= WORD_COUNT_MAX):
        gate1_fails.append(
            f"Gate 1 (Overall): body word count {total_body_words} outside [{WORD_COUNT_MIN}, {WORD_COUNT_MAX}]"
        )
    if not (MEAN_SENT_MIN <= overall_mean <= MEAN_SENT_MAX):
        gate1_fails.append(
            f"Gate 1 (Overall): mean sentence length {overall_mean:.2f} outside [{MEAN_SENT_MIN}, {MEAN_SENT_MAX}]"
        )
    if overall_cv < BURSTINESS_CV_MIN:
        gate1_fails.append(
            f"Gate 1 (Overall): burstiness CV {overall_cv:.3f} < {BURSTINESS_CV_MIN}"
        )

    if total_robust > ROBUST_MAX_COUNT:
        gate2_fails.append(
            f"Gate 2 (Overall): 'robust*' used {total_robust} times (cap <= {ROBUST_MAX_COUNT})"
        )
    if len(total_formal_adv) > FORMAL_CONJ_ADV_MAX_COUNT:
        gate2_fails.append(
            f"Gate 2 (Overall): {len(total_formal_adv)} formal conjunctive adverbs (cap <= {FORMAL_CONJ_ADV_MAX_COUNT}): "
            + "; ".join(total_formal_adv)
        )
    elif total_formal_adv:
        gate2_warns.extend(f"Gate 2 info: {h}" for h in total_formal_adv)

    # Gate 3: Generative AI mentions (main + supplement)
    gate3_fails, gate3_warns = scan_gate3_genai(main_tex, main_tex_path.name)
    # Gate 4: Legacy ghost terms (main + supplement)
    gate4_fails = scan_gate4_legacy(main_tex, main_tex_path.name)
    # Gate 5: Static LaTeX & citation integrity (main + supplement)
    gate5_fails = scan_gate5_static(main_tex, main_tex_path, bib_keys, check_macros=True)

    if supplement_tex_path is not None and supplement_tex_path.exists():
        supp_tex = supplement_tex_path.read_text(encoding="utf-8")
        s_g3_f, s_g3_w = scan_gate3_genai(supp_tex, supplement_tex_path.name)
        gate3_fails.extend(s_g3_f)
        gate3_warns.extend(s_g3_w)
        gate4_fails.extend(scan_gate4_legacy(supp_tex, supplement_tex_path.name))
        gate5_fails.extend(scan_gate5_static(supp_tex, supplement_tex_path, bib_keys, check_macros=True))

        # Also scan supplement prose (outside lstlisting & tables) for Gate 2 buzzwords
        supp_blocks = parse_main_sections(supp_tex, macro_map)
        for _, s_title, _, s_chunk in supp_blocks:
            s_prose = clean_latex_to_prose(s_chunk, macro_map, strip_paragraphs=False)
            b_h, s_h, _, _ = scan_gate2_on_text(f"{s_title}. {s_prose}", f"Supplement/{s_title}")
            gate2_fails.extend(b_h)
            gate2_fails.extend(s_h)

    gate_status = {
        "Gate1_Cadence": "PASS" if not gate1_fails else f"FAIL ({len(gate1_fails)})",
        "Gate2_AntiAI": "PASS" if not gate2_fails else f"FAIL ({len(gate2_fails)})",
        "Gate3_ZeroGenAI": "PASS" if not gate3_fails else f"FAIL ({len(gate3_fails)})",
        "Gate4_ZeroLegacy": "PASS" if not gate4_fails else f"FAIL ({len(gate4_fails)})",
        "Gate5_StaticLaTeX": "PASS" if not gate5_fails else f"FAIL ({len(gate5_fails)})",
    }

    hard_failures = gate1_fails + gate2_fails + gate3_fails + gate4_fails + gate5_fails
    warnings = gate1_warns + gate2_warns + gate3_warns

    return AuditReport(
        main_tex_path=main_tex_path,
        supplement_tex_path=supplement_tex_path,
        refs_bib_path=refs_bib_path,
        sections=section_metrics,
        total_body_words=total_body_words,
        total_body_sentences=total_body_sentences,
        overall_mean_sent_len=round(overall_mean, 2),
        overall_sd_sent_len=round(overall_sd, 2),
        overall_burstiness_cv=round(overall_cv, 3),
        overall_max_sent_len=overall_max,
        hard_failures=hard_failures,
        warnings=warnings,
        gate_status=gate_status,
    )


def export_audit_csv(report: AuditReport, out_csv: Path) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for s in report.sections:
        rows.append(
            {
                "section_id": s.section_id,
                "section_title": s.section_title,
                "is_prose_body": s.is_prose_body,
                "word_count": s.word_count,
                "sentence_count": s.sentence_count,
                "mean_sent_len": s.mean_sent_len,
                "sd_sent_len": s.sd_sent_len,
                "burstiness_cv": s.burstiness_cv,
                "max_sent_len": s.max_sent_len,
                "n_sent_gt_30": s.n_sent_gt_30,
                "n_sent_gt_38": s.n_sent_gt_38,
                "n_semicolons": s.n_semicolons,
                "n_stacked_conj": s.n_stacked_conj,
                "n_ai_buzzwords": s.n_ai_buzzwords,
                "n_stock_phrases": s.n_stock_phrases,
                "n_formal_conj_adv": s.n_formal_conj_adv,
            }
        )
    body_secs = [s for s in report.sections if s.is_prose_body]
    rows.append(
        {
            "section_id": "OVERALL_PROSE_BODY",
            "section_title": "Overall Prose Body (Abstract + Sections 1-6)",
            "is_prose_body": True,
            "word_count": report.total_body_words,
            "sentence_count": report.total_body_sentences,
            "mean_sent_len": report.overall_mean_sent_len,
            "sd_sent_len": report.overall_sd_sent_len,
            "burstiness_cv": report.overall_burstiness_cv,
            "max_sent_len": report.overall_max_sent_len,
            "n_sent_gt_30": sum(s.n_sent_gt_30 for s in body_secs),
            "n_sent_gt_38": sum(s.n_sent_gt_38 for s in body_secs),
            "n_semicolons": sum(s.n_semicolons for s in body_secs),
            "n_stacked_conj": sum(s.n_stacked_conj for s in body_secs),
            "n_ai_buzzwords": sum(s.n_ai_buzzwords for s in report.sections),
            "n_stock_phrases": sum(s.n_stock_phrases for s in report.sections),
            "n_formal_conj_adv": sum(s.n_formal_conj_adv for s in report.sections),
        }
    )
    df = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    return df


def print_report(report: AuditReport, verbose: bool = False) -> None:
    print("=" * 78)
    print(f"Manuscript Audit v2: {report.main_tex_path}")
    print("=" * 78)
    print(
        f"{'Section':<36} {'Body':>4} {'Words':>6} {'Sents':>5} "
        f"{'Mean':>6} {'CV':>6} {'Max':>4} {'>30':>4} {'>38':>4}"
    )
    print("-" * 78)
    for s in report.sections:
        tag = "Y" if s.is_prose_body else "N"
        print(
            f"{s.section_title[:36]:<36} {tag:>4} {s.word_count:>6} {s.sentence_count:>5} "
            f"{s.mean_sent_len:>6.2f} {s.burstiness_cv:>6.3f} {s.max_sent_len:>4} "
            f"{s.n_sent_gt_30:>4} {s.n_sent_gt_38:>4}"
        )
    print("-" * 78)
    print(
        f"{'OVERALL PROSE BODY':<36} {'Y':>4} {report.total_body_words:>6} "
        f"{report.total_body_sentences:>5} {report.overall_mean_sent_len:>6.2f} "
        f"{report.overall_burstiness_cv:>6.3f} {report.overall_max_sent_len:>4}"
    )
    print("=" * 78)
    print("Gate Status:")
    for gate, status in report.gate_status.items():
        print(f"  {gate:<22}: {status}")
    if report.hard_failures:
        print(f"\nHARD FAILURES ({len(report.hard_failures)}):")
        for msg in report.hard_failures:
            print(f"  [FAIL] {msg}")
    if report.warnings and (verbose or len(report.warnings) <= 40):
        print(f"\nWARNINGS ({len(report.warnings)}):")
        for msg in report.warnings:
            print(f"  [WARN] {msg}")
    elif report.warnings:
        print(f"\nWARNINGS ({len(report.warnings)}; pass --verbose to list all)")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 6C single-file manuscript auditor.")
    parser.add_argument("--main-tex", type=Path, default=None, help="Path to main.tex")
    parser.add_argument("--supplement-tex", type=Path, default=None, help="Path to supplement.tex")
    parser.add_argument("--refs-bib", type=Path, default=None, help="Path to refs.bib")
    parser.add_argument("--out-csv", type=Path, default=None, help="Path to output CSV")
    parser.add_argument("--strict", action="store_true", help="Exit 1 on any hard gate failure")
    parser.add_argument("--verbose", action="store_true", help="Print all warnings")
    args = parser.parse_args(argv)

    paths = load_paths_config()
    paper_dir = ROOT / paths["results"]["paper_dir"]
    main_tex = args.main_tex or (paper_dir / "main.tex")
    supp_tex = args.supplement_tex or (paper_dir / "supplement.tex")
    refs_bib = args.refs_bib or (paper_dir / "refs.bib")
    out_csv = args.out_csv or (ROOT / paths["v2_results"]["manuscript_audit_csv"])

    report = audit_manuscript(
        main_tex_path=main_tex,
        supplement_tex_path=supp_tex if supp_tex.exists() else None,
        refs_bib_path=refs_bib if refs_bib.exists() else None,
    )
    export_audit_csv(report, out_csv)
    print_report(report, verbose=args.verbose)
    print(f"\nSaved audit table -> {out_csv}")

    if args.strict and not report.passed:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
