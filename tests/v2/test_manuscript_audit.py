"""Unit tests for Phase 6C single-file manuscript auditor (scripts/v2/audit_manuscript_v2.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.v2.audit_manuscript_v2 import (
    audit_manuscript,
    check_balanced_braces,
    check_balanced_environments,
    check_straight_double_quotes,
    clean_latex_to_prose,
    count_words,
    export_audit_csv,
    scan_gate2_on_text,
    scan_gate3_genai,
    scan_gate4_legacy,
    scan_gate5_static,
    split_sentences,
    strip_latex_comments,
)
from src.v2.benchmark import load_paths_config


def test_strip_comments_preserves_escaped_percent():
    raw = r"Precision was 96.6\% on CV. % This comment has \input{foo} and delve"
    cleaned = strip_latex_comments(raw)
    assert r"96.6\%" in cleaned
    assert "delve" not in cleaned
    assert r"\input" not in cleaned


def test_sentence_splitter_handles_abbreviations_and_decimals():
    text = (
        "We thank Dr. Shazid Md. Sharker and Ms. Fairooz. "
        "Precision reached 96.6% vs. 86.0% base rate (e.g., CYP2C9). "
        "See Fig. 2 and Table 1 for details."
    )
    sents = split_sentences(text)
    assert len(sents) == 3
    assert sents[0].startswith("We thank Dr. Shazid")
    assert sents[1].startswith("Precision reached 96.6%")
    assert sents[2].startswith("See Fig. 2")


def test_clean_latex_expands_macros_and_strips_floats_and_cites():
    tex = r"""
    Our benchmark has \ValBenchClaimsTotal{} claims \citep{juhi2023,tilley2026navigating}.
    \begin{table*}[t]
    \caption{Ignored table text with delve}
    \begin{tabular}{ll} A & B \\ \end{tabular}
    \end{table*}
    We evaluated \textbf{two} local verifiers.
    """
    prose = clean_latex_to_prose(tex, {"ValBenchClaimsTotal": "459"})
    assert "459" in prose
    assert "juhi2023" not in prose
    assert "tilley2026navigating" not in prose
    assert "Ignored table text" not in prose
    assert "two local verifiers" in prose


def test_gate2_buzzwords_holistic_whitelist_and_stock_phrases():
    clean = "We evaluate holistic LLM judges and holistic human grading across unseen drugs."
    buzz, stock, rob, adv = scan_gate2_on_text(clean, "Test")
    assert buzz == []
    assert stock == []
    assert rob == 0
    assert adv == []

    bad = (
        "This groundbreaking study delves into a holistic approach. "
        "It is important to note that this plays a crucial role. "
        "Furthermore, notably, additionally, we leverage robust methods."
    )
    buzz, stock, rob, adv = scan_gate2_on_text(bad, "Test")
    assert any("groundbreaking" in b for b in buzz)
    assert any("delves" in b for b in buzz)
    assert any("non-whitelisted 'holistic'" in b for b in buzz)
    assert any("leverage" in b for b in buzz)
    assert any("it is important to note" in s for s in stock)
    assert any("plays a crucial role" in s for s in stock)
    assert rob == 1
    assert len(adv) == 3


def test_gate3_genai_two_tier_cite_safe():
    # Citation key with 'generative' or 'ai' must not trigger
    safe_tex = r"""
    \begin{document}
    \section{Intro}
    LLMs are evaluated in medication safety \citep{juhi2023,ong2025medharm}.
    \section*{Acknowledgments}
    We thank the pharmacy faculty.
    \end{document}
    """
    hard, soft = scan_gate3_genai(safe_tex, "safe.tex")
    assert hard == []
    assert soft == []

    # Soft warning only for bare 'generative AI' / 'ChatGPT'
    soft_tex = r"\begin{document}Prior studies tested ChatGPT and generative AI tools.\end{document}"
    hard, soft = scan_gate3_genai(soft_tex, "soft.tex")
    assert hard == []
    assert len(soft) == 2

    # Hard fail for disclosure phrases or backmatter AI heading
    bad_tex = r"""
    \begin{document}
    \section*{Declaration of generative AI and AI-assisted technologies in the writing process}
    We used writing assistance.
    \end{document}
    """
    hard, _ = scan_gate3_genai(bad_tex, "bad.tex")
    assert len(hard) >= 3


def test_gate4_legacy_ghost_terms():
    clean = r"\ValBenchClaimsTotal{} claims across Dev and Test-Random."
    assert scan_gate4_legacy(clean, "clean.tex") == []

    dirty = (
        r"In Round 2 on Set B using frozen-2026-10-25 and MiMo part-by-part, "
        r"H1 was not supported (\NumBItemsTotal{})."
    )
    hits = scan_gate4_legacy(dirty, "dirty.tex")
    assert len(hits) >= 6


def test_gate5_static_latex_checks(tmp_path: Path):
    fig_dir = tmp_path / "figures"
    fig_dir.mkdir()
    (fig_dir / "Fig_1.pdf").write_bytes(b"%PDF-1.4")

    good_tex = r"""
    % Zero \input{} directives in comments is fine
    %% BEGIN GENERATED MACROS
    \newcommand{\ValTest}{42}
    %% END GENERATED MACROS
    \begin{document}
    We saw \ValTest{} claims \citep{known2025}.
    Token literal \texttt{"supported"} is allowed inside texttt.
    \includegraphics{figures/Fig_1.pdf}
    \end{document}
    """
    good_p = tmp_path / "good.tex"
    good_p.write_text(good_tex, encoding="utf-8")
    issues = scan_gate5_static(good_tex, good_p, bib_keys={"known2025"}, check_macros=True)
    assert issues == []

    bad_tex = (
        "%% BEGIN GENERATED MACROS\n"
        "\\newcommand{\\ValTest}{42}\n"
        "%% END GENERATED MACROS\n"
        "\\begin{document}\n"
        "\\input{sections/intro}\n"
        "Non-ascii dash \u2014 and \"straight quotes\" and \\texttt{C1--C4} and \\ValMissing{} \\citep{ghost2025}.\n"
        "\\includegraphics{figures/Missing.pdf}\n"
        "\\begin{itemize}\n"
        "\\item Unclosed {brace\n"
        "\\end{document}\n"
    )
    bad_p = tmp_path / "bad.tex"
    bad_p.write_text(bad_tex, encoding="utf-8")
    bad_issues = scan_gate5_static(bad_tex, bad_p, bib_keys={"known2025"}, check_macros=True)
    assert any(r"\input" in m for m in bad_issues)
    assert any("non-ASCII" in m for m in bad_issues)
    assert any("straight double quote" in m for m in bad_issues)
    assert any("'--' inside \\texttt" in m for m in bad_issues)
    assert any("Unclosed opening braces" in m for m in bad_issues)
    assert any("Mismatched \\end{document}" in m or "Unclosed \\begin{itemize}" in m for m in bad_issues)
    assert any("ValMissing" in m for m in bad_issues)
    assert any("ghost2025" in m for m in bad_issues)
    assert any("Missing.pdf" in m for m in bad_issues)


def test_real_manuscript_passes_strict_audit_and_exports_csv(tmp_path: Path):
    paths = load_paths_config()
    paper_dir = ROOT / paths["results"]["paper_dir"]
    if not (paper_dir / "main.tex").exists():
        pytest.skip("Manuscript TeX files are not bundled in the public code/data release.")
    report = audit_manuscript(
        main_tex_path=paper_dir / "main.tex",
        supplement_tex_path=paper_dir / "supplement.tex",
        refs_bib_path=paper_dir / "refs.bib",
    )
    out_csv = tmp_path / "audit.csv"
    df = export_audit_csv(report, out_csv)
    assert out_csv.exists()
    assert "OVERALL_PROSE_BODY" in set(df["section_id"])
    assert report.passed, "Hard gate failures:\n" + "\n".join(report.hard_failures)
