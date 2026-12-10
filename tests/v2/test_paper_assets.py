"""Offline Phase 6A verification suite for paper assets, macros, tables, and figures."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.v2.export_paper_assets import (
    build_all_blocks,
    inject_into_tex,
    load_all_tables,
    main as exporter_main,
    verify_tex_blocks,
)
from src.v2.benchmark import load_paths_config


@pytest.fixture(scope="module")
def paths():
    return load_paths_config()


@pytest.fixture(scope="module")
def loaded_assets(paths):
    tables = load_all_tables(paths)
    macros, qual_df, blocks = build_all_blocks(paths, tables)
    return tables, macros, qual_df, blocks


def test_macro_manifest_exists_and_complete(paths, loaded_assets):
    _, macros, _, _ = loaded_assets
    manifest_p = ROOT / paths["v2_results"]["paper_macro_manifest_json"]
    assert manifest_p.exists()
    saved = json.loads(manifest_p.read_text(encoding="utf-8"))
    assert saved["n_macros"] == len(macros)
    assert len(macros) >= 150
    assert saved["macros"] == dict(sorted(macros.items()))
    for k, v in macros.items():
        assert k.startswith("Val"), f"Non-Val macro key: {k}"
        assert not any(bad in k for bad in ("NumA", "NumB", "NumEnr", "NumEV", "NumCEIL", "NumLOO"))
        assert isinstance(v, str) and v.strip() != ""
        assert "nan" not in v.lower()


def test_headline_macros_match_source_csvs_exactly(loaded_assets):
    tables, macros, _, _ = loaded_assets

    # Unified benchmark & Role KB
    assert macros["ValBenchClaimsTotal"] == "459"
    assert macros["ValBenchPairsTotal"] == "180"
    assert macros["ValBenchPairsAnnotated"] == "159"
    assert macros["ValTestBaseRate"] == r"86.0\%"
    assert macros["ValKbFactsTotal"] == "21,945"
    assert macros["ValKbDrugsTotal"] == "4,756"
    assert macros["ValCorpusTotal"] == "5,086"
    assert macros["ValCorpusIdOverlaps"] == "0"
    assert macros["ValCorpusNameOverlaps"] == "0"

    # Phase 2 & 3 diagnostic ceilings
    assert macros["ValPTwoCurMaxPairCov"] == r"7.7\%"
    assert macros["ValPTwoSolJointCov"] == r"30.8\%"
    assert macros["ValPTwoTrPairStillUnbacked"] == r"46.2\%"
    assert macros["ValPThreeScUnanPct"] == r"97.9\%"
    assert macros["ValPThreeMedgemmaExamFar"] == r"61.1\%"
    assert macros["ValPThreeMedgemmaJointPrec"] == r"84.3\%"

    # Phase 4 symbolic breakthroughs
    assert macros["ValPFourRoleConflictBefore"] == r"8.3\%"
    assert macros["ValPFourRoleConflictAfter"] == r"66.7\%"
    assert macros["ValPFourSolCvPairCov"] == r"11.4\%"
    assert macros["ValPFourSolCvFalseRaw"] == r"32.8\%"

    # Phase 5 local + edge-cloud + triage + quote grounding
    assert macros["ValPFiveQloraExamFar"] == r"7.1\%"
    assert macros["ValPFiveQloraTfFalseRaw"] == r"32.0\%"
    assert macros["ValPFiveConsCvCov"] == r"39.4\%"
    assert macros["ValPFiveConsCvPairCov"] == r"23.2\%"
    assert macros["ValPFiveConsCvFfrThree"] == r"0.415\%"
    assert macros["ValPFiveNoVetoCvFfr"] == r"2.11\%"
    assert macros["ValPFiveEdgeConCostCvThree"] == r"\$0.315"
    assert macros["ValPFiveEdgeConSaveCv"] == r"81.8\%"
    assert macros["ValPFiveEdgeConAutoRes"] == r"42.4\%"
    assert macros["ValPFiveEdgeConResFar"] == r"0.90\%"
    assert macros["ValPFiveQuoteExactQlora"] == r"99.3\%"
    assert macros["ValPFiveQuoteUngrQlora"] == r"0.0\%"
    assert macros["ValPFiveQuoteExactSol"] == r"93.0\%"
    assert macros["ValPFiveQuoteUngrSol"] == r"7.0\%"
    assert macros["ValPFiveScifactEnsFOne"] == "0.842"

    # Phase 7 clinical error taxonomy macros
    assert macros["ValPSevenQloraExamFarN"] == "9"
    assert macros["ValPSevenConsExamFarN"] == "8"
    assert macros["ValPSevenNoEvN"] == "0"
    assert macros["ValPSevenSilentUnrefN"] == "19"
    assert macros["ValPSevenConsUnflaggedN"] == "42"
    assert macros["ValPSevenEdgeUnflaggedN"] == "37"
    assert macros["ValPSevenConsSilentShare"] == r"45.2\%"
    assert macros["ValPSevenEdgeSilentShare"] == r"51.4\%"
    assert macros["ValPSevenSilentOfAllFalse"] == r"38.0\%"
    assert macros["ValPSevenSilentSolMissN"] == "18"
    assert macros["ValPSevenSilentSolMissPct"] == r"94.7\%"
    assert macros["ValPSevenCrossCheckSilentN"] == "6"
    assert macros["ValPSevenCrossCheckTotalN"] == "13"

    # Cross-check directly against raw CSV float arithmetic
    ec = tables["phase5_edge_cloud_frontier_csv"]
    row = ec[
        (ec["system_id"] == "edge_cloud_con_disagree")
        & (ec["evidence_regime"] == "curated_plus_pubmed_joint")
        & (ec["eval_split"] == "cv_5fold")
    ].iloc[0]
    assert macros["ValPFiveEdgeConCvPrec"] == rf"{100.0 * float(row['precision']):.1f}\%"


def test_qualitative_table_schema_and_grounding(paths, loaded_assets):
    tables, _, qual_df, _ = loaded_assets
    qual_p = ROOT / paths["v2_results"]["phase6_qualitative_table_csv"]
    assert qual_p.exists()
    saved = pd.read_csv(qual_p, dtype=str, keep_default_na=False)
    assert 7 <= len(saved) <= 8
    assert len(saved) == 8
    expected_cols = [
        "case_num",
        "source_phase",
        "mechanism_family",
        "split",
        "claim_id",
        "drug_a",
        "drug_b",
        "claim_text",
        "gold_label",
        "baseline_verdict",
        "our_verdict",
        "rule_or_model",
        "provenance_quote",
    ]
    assert list(saved.columns) == expected_cols
    assert not (saved == "").any().any()

    # 6 rows grounded in phase4_qualitative_examples.csv, 2 rows from Phase 5 caches
    p4_ids = set(tables["phase4_qualitative_examples_csv"]["claim_id"].tolist())
    p4_rows = saved[saved["source_phase"] == "Phase 4"]
    p5_rows = saved[saved["source_phase"] == "Phase 5"]
    assert len(p4_rows) == 6
    assert len(p5_rows) == 2
    assert set(p4_rows["claim_id"]).issubset(p4_ids)
    assert set(p5_rows["split"]).issubset({"test_random", "test_flagged", "test_enriched"})
    for q in p5_rows["provenance_quote"]:
        assert len(q) >= 25


def test_all_generated_tables_are_clean_ascii_booktabs(loaded_assets):
    _, _, _, blocks = loaded_assets
    expected_blocks = [
        "MACROS",
        "TABLE 1",
        "TABLE 2",
        "TABLE 3",
        "TABLE 4",
        "TABLE 5",
        "TABLE S1",
        "TABLE S2",
        "TABLE S3",
        "TABLE S4",
        "TABLE S5",
        "TABLE S6",
        "TABLE S8",
    ]
    for name in expected_blocks:
        assert name in blocks
        txt = blocks[name]
        assert not re.search(r"\bnan\b", txt, flags=re.IGNORECASE), f"NaN in {name}"
        # Strictly ASCII so pdflatex compiles cleanly without Unicode errors
        txt.encode("ascii")
        if name.startswith("TABLE"):
            assert r"\toprule" in txt
            assert r"\midrule" in txt
            assert r"\bottomrule" in txt


def test_all_figures_exist_and_synced_identically(paths):
    paper_fig_dir = ROOT / paths["results"]["paper_dir"] / "figures"
    raw_fig_dir = ROOT / paths["results"]["raw_figures_dir"]
    names = ["Fig_1", "Fig_2", "Fig_3", "Fig_4", "graphical_abstract"]

    def _sha(p: Path) -> str:
        return hashlib.sha256(p.read_bytes()).hexdigest()

    for name in names:
        p_pdf = paper_fig_dir / f"{name}.pdf"
        p_png = paper_fig_dir / f"{name}.png"
        p_svg = paper_fig_dir / "editable" / f"{name}.svg"
        r_pdf = raw_fig_dir / f"{name}.pdf"
        r_png = raw_fig_dir / f"{name}.png"
        r_svg = raw_fig_dir / f"{name}.svg"

        for f in (p_pdf, p_png, p_svg, r_pdf, r_png, r_svg):
            assert f.exists() and f.stat().st_size > 2000, f"Missing or tiny figure: {f}"

        assert _sha(p_pdf) == _sha(r_pdf), f"PDF drift for {name}"
        assert _sha(p_png) == _sha(r_png), f"PNG drift for {name}"
        assert _sha(p_svg) == _sha(r_svg), f"SVG drift for {name}"

    assert (raw_fig_dir / "plot_paper_figs_v2.py").exists()
    assert (raw_fig_dir / "README.md").exists()
    assert "Fig_4" in (raw_fig_dir / "README.md").read_text(encoding="utf-8")


def test_all_svgs_preserve_live_editable_text(paths):
    edit_dir = ROOT / paths["results"]["paper_dir"] / "figures" / "editable"
    for name in ["Fig_1", "Fig_2", "Fig_3", "Fig_4", "graphical_abstract"]:
        svg = (edit_dir / f"{name}.svg").read_text(encoding="utf-8")
        assert "<text" in svg, f"No live <text> elements in {name}.svg (svg.fonttype='none' failed)"


def test_png_resolution_is_300_dpi(paths):
    from PIL import Image

    paper_fig_dir = ROOT / paths["results"]["paper_dir"] / "figures"
    for name in ["Fig_1", "Fig_2", "Fig_3", "Fig_4", "graphical_abstract"]:
        with Image.open(paper_fig_dir / f"{name}.png") as im:
            w, h = im.size
            assert w >= 1800 and h >= 600, f"{name}.png too low-res: {w}x{h}"


def test_inject_and_verify_roundtrip_and_tamper_detection(tmp_path, loaded_assets):
    _, _, _, blocks = loaded_assets
    fake_main = tmp_path / "main.tex"
    fake_supp = tmp_path / "supplement.tex"

    main_blocks = ["MACROS", "TABLE 1", "TABLE 2", "TABLE 3", "TABLE 4", "TABLE 5"]
    supp_blocks = ["MACROS", "TABLE S1", "TABLE S2", "TABLE S3", "TABLE S4", "TABLE S5", "TABLE S6", "TABLE S8"]

    fake_main.write_text(
        "\n\n".join(f"%% BEGIN GENERATED {b}\nplaceholder\n%% END GENERATED {b}" for b in main_blocks),
        encoding="utf-8",
    )
    fake_supp.write_text(
        "\n\n".join(f"%% BEGIN GENERATED {b}\nplaceholder\n%% END GENERATED {b}" for b in supp_blocks),
        encoding="utf-8",
    )

    inj_m = inject_into_tex(fake_main, blocks)
    inj_s = inject_into_tex(fake_supp, blocks)
    assert inj_m == main_blocks
    assert inj_s == supp_blocks

    # Verify succeeds with 0 mismatches
    checked_m, errs_m = verify_tex_blocks(fake_main, blocks, required_blocks=main_blocks)
    checked_s, errs_s = verify_tex_blocks(fake_supp, blocks, required_blocks=supp_blocks)
    assert checked_m == len(main_blocks) and errs_m == []
    assert checked_s == len(supp_blocks) and errs_s == []

    # CLI verify-only with --require-tex exits 0
    rc_ok = exporter_main(["--verify-only", "--require-tex", "--main-tex", str(fake_main), "--supplement-tex", str(fake_supp)])
    assert rc_ok == 0

    # Tamper a single number inside main.tex -> --verify-only MUST fail (exit 1)
    tampered = fake_main.read_text(encoding="utf-8").replace("21,945", "99,999", 1)
    fake_main.write_text(tampered, encoding="utf-8")
    rc_fail = exporter_main(["--verify-only", "--require-tex", "--main-tex", str(fake_main), "--supplement-tex", str(fake_supp)])
    assert rc_fail == 1


def test_verify_only_cli_idempotent():
    rc = exporter_main(["--verify-only"])
    assert rc == 0


def test_phase6_paths_and_gitignore(paths):
    assert "raw_figures_dir" in paths["results"]
    for key in ("phase6_qualitative_table_csv", "paper_macro_manifest_json", "manuscript_audit_csv"):
        assert key in paths["v2_results"]
    gi = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert ".env" in gi


def test_data_gold_unmodified():
    target_dir = "data/benchmark" if (ROOT / "data/benchmark/ddi_mech_claims.csv").exists() else "data/gold"
    proc = subprocess.run(
        ["git", "status", "--porcelain", target_dir],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == "", f"{target_dir}/ was modified: {proc.stdout}"
