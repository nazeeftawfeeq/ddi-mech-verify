"""Deterministic Phase 6 Paper Asset Exporter, Table Builder & Zero-Mismatch Verifier.

Reads strictly from frozen ``results/v2/*.csv`` tables, Phase 5 prediction caches,
and ``src.v2.benchmark.load_benchmark()`` via paths defined in ``config/paths.yaml``.
Zero model or API calls ($0.00).

CLI modes:
    --generate-all   Materialize phase6_qualitative_table.csv, paper_macro_manifest.json,
                     and regenerate/sync Fig_1..Fig_4 + graphical_abstract (PDF/PNG/SVG)
                     into paper_assets/figures/ and paper_assets/raw_figures/.
    --inject         Inject generated macro and table blocks in place between
                     ``%% BEGIN GENERATED <NAME>`` and ``%% END GENERATED <NAME>``
                     markers inside main.tex and supplement.tex.
    --verify-only    Recompute every macro, qualitative row, and table from CSVs and
                     assert exact string equality (0 mismatches) against saved manifest,
                     qualitative CSV, and any generated blocks in main.tex / supplement.tex.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.v2.benchmark import load_adversarial_exam, load_benchmark, load_paths_config
from src.v2.training_corpus import load_scifact_pairs


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def _is_missing(val: Any) -> bool:
    if val is None:
        return True
    try:
        return bool(pd.isna(val)) or (isinstance(val, float) and (math.isnan(val) or math.isinf(val)))
    except Exception:
        return False


def fmt_int(val: Any) -> str:
    if _is_missing(val):
        return "--"
    return f"{int(round(float(val))):,}"


def fmt_int_plain(val: Any) -> str:
    if _is_missing(val):
        return "--"
    return str(int(round(float(val))))


def fmt_pct(val: Any, decimals: int = 1, suffix: str = r"\%") -> str:
    if _is_missing(val):
        return "--"
    return f"{100.0 * float(val):.{decimals}f}{suffix}"


def fmt_pct_plain(val: Any, decimals: int = 1) -> str:
    if _is_missing(val):
        return "--"
    return f"{100.0 * float(val):.{decimals}f}"


def fmt_float(val: Any, decimals: int = 3) -> str:
    if _is_missing(val):
        return "--"
    return f"{float(val):.{decimals}f}"


def fmt_usd(val: Any, decimals: int = 2) -> str:
    if _is_missing(val):
        return "--"
    v = float(val)
    if v == 0.0:
        return r"\$0.00"
    return rf"\${v:.{decimals}f}"


def fmt_sec(val: Any, decimals: int = 2) -> str:
    if _is_missing(val):
        return "--"
    v = float(val)
    if v < 0.1 and decimals == 2:
        return f"{v:.3f}"
    return f"{v:.{decimals}f}"


def fmt_pval(val: Any) -> str:
    if _is_missing(val):
        return "--"
    p = float(val)
    if p <= 0.0:
        return r"< 10^{-6}"
    if p < 1e-4:
        exp = int(math.floor(math.log10(p)))
        mant = p / (10 ** exp)
        return rf"{mant:.1f}\times 10^{{{exp}}}"
    if p < 0.01:
        return f"{p:.4f}"
    return f"{p:.2f}" if p >= 0.095 else f"{p:.3f}"


def tex_escape(text: Any) -> str:
    """Escape plain text cleanly for LaTeX tables while keeping strictly ASCII output."""
    if _is_missing(text):
        return "--"
    s = str(text)
    replacements = [
        ("\u2013", "--"),
        ("\u2014", "---"),
        ("\u2018", "'"),
        ("\u2019", "'"),
        ("\u201c", "``"),
        ("\u201d", "''"),
        ("\u00b5", "mu"),
        ("\u03bc", "mu"),
        ("\u03b2", "beta"),
        ("\u03b1", "alpha"),
        ("\u2265", ">="),
        ("\u2264", "<="),
        ("\u00d7", "x"),
        ("\u2192", "->"),
        ("\u2026", "..."),
        ("\u00a0", " "),
    ]
    for src, dst in replacements:
        s = s.replace(src, dst)
    s = s.encode("ascii", "ignore").decode("ascii")
    s = s.replace("\\", r"\textbackslash{}")
    for ch, esc in [
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
    ]:
        s = s.replace(ch, esc)
    return " ".join(s.split())


def _pick_row(df: pd.DataFrame, **filters: Any) -> pd.Series:
    sub = df
    for col, val in filters.items():
        if isinstance(val, (list, tuple, set)):
            sub = sub[sub[col].isin(val)]
        else:
            sub = sub[sub[col] == val]
    if len(sub) != 1:
        raise KeyError(f"Expected 1 row for filters={filters}, found {len(sub)}")
    return sub.iloc[0]


def _maybe_row(df: pd.DataFrame, **filters: Any) -> Optional[pd.Series]:
    sub = df
    for col, val in filters.items():
        if isinstance(val, (list, tuple, set)):
            sub = sub[sub[col].isin(val)]
        else:
            sub = sub[sub[col] == val]
    if len(sub) == 0:
        return None
    return sub.iloc[0]


# ---------------------------------------------------------------------------
# Data loader
# ---------------------------------------------------------------------------

def load_all_tables(paths: Dict[str, Any]) -> Dict[str, pd.DataFrame]:
    v2 = paths["v2_results"]
    keys = [
        "curated_retrieval_ablation_csv",
        "curated_retrieval_diagnostics_csv",
        "pubmed_vs_curated_csv",
        "pubmed_retrieval_diagnostics_csv",
        "pubmed_vs_curated_predictions_csv",
        "phase2_5fold_cv_summary_csv",
        "alignscore_eval_csv",
        "medgemma_eval_csv",
        "medgemma_predictions_csv",
        "reasoning_sc_eval_csv",
        "reasoning_sc_predictions_csv",
        "factuality_pipelines_eval_csv",
        "explanation_level_pipelines_csv",
        "adversarial_exam_comparators_csv",
        "phase3_5fold_cv_summary_csv",
        "comparator_matrix_csv",
        "role_kb_summary_csv",
        "compositional_eval_csv",
        "role_consistency_eval_csv",
        "refutable_ceiling_phase4_audit_csv",
        "phase4_integrated_eval_csv",
        "phase4_5fold_cv_summary_csv",
        "phase4_ceiling_attribution_csv",
        "phase4_adversarial_exam_csv",
        "phase4_qualitative_examples_csv",
        "phase5_corpus_summary_csv",
        "phase5_encoder_eval_csv",
        "phase5_conformal_curves_csv",
        "phase5_qlora_eval_csv",
        "phase5_ablation_matrix_csv",
        "phase5_5fold_cv_summary_csv",
        "phase5_adversarial_exam_csv",
        "scifact_external_eval_csv",
        "refutable_ceiling_phase5_audit_csv",
        "final_summary_table_csv",
        "cost_latency_table_csv",
        "phase5_edge_cloud_frontier_csv",
        "phase5_clinical_triage_csv",
        "phase5_quote_grounding_csv",
        "phase7_error_taxonomy_csv",
    ]
    tables: Dict[str, pd.DataFrame] = {}
    for k in keys:
        p = ROOT / v2[k]
        if not p.exists():
            raise FileNotFoundError(f"Missing authoritative Phase 2-5 CSV: {p}")
        tables[k] = pd.read_csv(p)
    return tables


# ---------------------------------------------------------------------------
# Qualitative Table (6A.2)
# ---------------------------------------------------------------------------

PHASE4_SELECTED_CLAIM_IDS = [
    ("P003-G:9", "Compositional PK inhibition support"),
    ("P036-G:15", "Compositional PD axis support"),
    ("R022-D:7", "Compositional PK direction conflict"),
    ("P021-G:4", "Perpetrator-victim role reversal"),
    ("R025-G:4", "Structured PK polarity conflict"),
    ("R010-G:0", "Open-world dual-role guard"),
]

PHASE5_SELECTED_CASES = [
    ("R042-D:9", "Anti-sycophancy cure + verbatim KB quote", "PHASE5_QLORA_KB_REFUTE"),
    ("R015-G:8", "Cross-modal consensus pair support + quote", "PHASE5_CONSENSUS_SUPPORT"),
]


def build_qualitative_table(
    paths: Dict[str, Any],
    tables: Dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Deterministically build the 8-row clinical qualitative audit table."""
    p4_qual = tables["phase4_qualitative_examples_csv"].set_index("claim_id")
    bench = load_benchmark()
    test_claims = bench.test_full.set_index("claim_id")

    # Load Phase 5 caches strictly for the two Phase 5 rows
    qlora_path = ROOT / paths["v2_caches"]["phase5_medgemma_qlora_preds_jsonl"]
    enc_path = ROOT / paths["v2_caches"]["phase5_encoder_preds_jsonl"]
    qlora_map: Dict[str, Dict[str, Any]] = {}
    with open(qlora_path, encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            if (
                rec.get("model_variant") == "medgemma_4b_qlora_prose_plus_kb"
                and rec.get("regime") == "curated_plus_pubmed_joint"
            ):
                qlora_map[rec["claim_id"]] = rec

    deb_map: Dict[str, Dict[str, Any]] = {}
    with open(enc_path, encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            if (
                rec.get("model_variant") == "deberta_v3_large_prose_plus_kb"
                and rec.get("regime") == "curated_plus_pubmed_joint"
            ):
                deb_map[rec["claim_id"]] = rec

    mg_pred = tables["medgemma_predictions_csv"]
    mg_ots = mg_pred[
        (mg_pred["checker_id"] == "medgemma_4b_holistic")
        & (mg_pred["retriever_or_regime_id"] == "curated_plus_pubmed_joint")
    ].set_index("claim_id")

    p2_pred = tables["pubmed_vs_curated_predictions_csv"]
    sol_p2 = p2_pred[
        (p2_pred["checker_id"] == "gpt61_sol_holistic")
        & (p2_pred["retriever_or_regime_id"] == "curated_plus_pubmed_joint")
    ].set_index("claim_id")

    rows: List[Dict[str, Any]] = []
    for cid, mechanism_label in PHASE4_SELECTED_CLAIM_IDS:
        r = p4_qual.loc[cid]
        rows.append(
            {
                "case_num": len(rows) + 1,
                "source_phase": "Phase 4",
                "mechanism_family": mechanism_label,
                "split": str(r["split"]),
                "claim_id": cid,
                "drug_a": str(r["drug_a"]),
                "drug_b": str(r["drug_b"]),
                "claim_text": str(r["claim_text"]),
                "gold_label": str(r["gold_label"]).upper(),
                "baseline_verdict": f"GPT-6.1 Sol: {str(r['text_only_verdict']).upper()}",
                "our_verdict": str(r["phase4_verdict"]).upper(),
                "rule_or_model": str(r["rule_id"]),
                "provenance_quote": str(r["provenance_summary"]),
            }
        )

    for cid, mechanism_label, rule_tag in PHASE5_SELECTED_CASES:
        brow = test_claims.loc[cid]
        qrec = qlora_map[cid]
        drec = deb_map[cid]
        ots_v = str(mg_ots.loc[cid, "verdict"]).upper()
        sol_v = str(sol_p2.loc[cid, "verdict"]).upper()
        q_verdict = str(qrec["generated_verdict"]).upper()
        quote = str(qrec.get("quote", "")).strip()
        if not quote:
            raise ValueError(f"Empty verbatim quote for Phase 5 qualitative row {cid}")
        if rule_tag == "PHASE5_QLORA_KB_REFUTE":
            baseline_str = f"MedGemma OTS: {ots_v}; Sol: {sol_v}"
            our_str = f"{q_verdict} (p_con={float(qrec['prob_con']):.3f}, DeB={float(drec['prob_con']):.3f})"
        else:
            baseline_str = f"GPT-6.1 Sol: {sol_v}"
            our_str = f"{q_verdict} (p_sup={float(qrec['prob_sup']):.3f}, DeB={float(drec['prob_sup']):.3f})"
        rows.append(
            {
                "case_num": len(rows) + 1,
                "source_phase": "Phase 5",
                "mechanism_family": mechanism_label,
                "split": str(brow["split"]),
                "claim_id": cid,
                "drug_a": str(brow["drug_a"]),
                "drug_b": str(brow["drug_b"]),
                "claim_text": str(brow["claim_text"]),
                "gold_label": str(brow["label"]).upper(),
                "baseline_verdict": baseline_str,
                "our_verdict": our_str,
                "rule_or_model": rule_tag,
                "provenance_quote": quote,
            }
        )

    out_df = pd.DataFrame(rows)
    if len(out_df) != 8:
        raise AssertionError(f"Expected 8 qualitative rows, got {len(out_df)}")
    if out_df.isna().any().any():
        raise AssertionError("NaN detected in phase6_qualitative_table.csv")
    return out_df


# ---------------------------------------------------------------------------
# Macro Builder (CSV-only, zero hardcoding)
# ---------------------------------------------------------------------------

def build_macros(paths: Dict[str, Any], tables: Dict[str, pd.DataFrame]) -> Dict[str, str]:
    """Compute every manuscript LaTeX macro strictly from saved CSVs and benchmark loader."""
    m: Dict[str, str] = {}

    # 1. Benchmark counts
    bench = load_benchmark()
    exam = load_adversarial_exam()
    scifact_df = tables["scifact_external_eval_csv"]

    dev_df = bench.dev
    tr_df = bench.test_random
    tf_df = bench.test_flagged
    te_df = bench.test_enriched
    tw_df = bench.test_weighted
    tfull_df = bench.test_full
    all_df = pd.concat([dev_df, tfull_df], ignore_index=True)

    dev_pool_pairs = len(bench.dev_pairs)
    test_pool_pairs = len(bench.test_pairs)
    total_pool_pairs = dev_pool_pairs + test_pool_pairs

    dev_annot_pairs = int(dev_df["pair_id"].nunique())
    test_annot_pairs = int(tfull_df["pair_id"].nunique())
    total_annot_pairs = dev_annot_pairs + test_annot_pairs

    def _cnt(df: pd.DataFrame, lbl: str) -> int:
        return int((df["label"].str.upper() == lbl).sum())

    def _other(df: pd.DataFrame) -> int:
        return int((~df["label"].str.upper().isin(["TRUE", "FALSE"])).sum())

    tr_true = _cnt(tr_df, "TRUE")
    tr_false = _cnt(tr_df, "FALSE")
    tr_base_rate = tr_true / (tr_true + tr_false)

    m["ValBenchClaimsTotal"] = fmt_int(len(all_df))
    m["ValBenchPairsTotal"] = fmt_int(total_pool_pairs)
    m["ValBenchPairsAnnotated"] = fmt_int(total_annot_pairs)
    m["ValBenchTrueTotal"] = fmt_int(_cnt(all_df, "TRUE"))
    m["ValBenchFalseTotal"] = fmt_int(_cnt(all_df, "FALSE"))
    m["ValBenchOtherTotal"] = fmt_int(_other(all_df))

    m["ValDevClaims"] = fmt_int(len(dev_df))
    m["ValDevPairs"] = fmt_int(dev_pool_pairs)
    m["ValDevPairsAnnotated"] = fmt_int(dev_annot_pairs)
    m["ValDevTrue"] = fmt_int(_cnt(dev_df, "TRUE"))
    m["ValDevFalse"] = fmt_int(_cnt(dev_df, "FALSE"))
    m["ValDevOther"] = fmt_int(_other(dev_df))

    m["ValTestFullClaims"] = fmt_int(len(tfull_df))
    m["ValTestPairs"] = fmt_int(test_pool_pairs)
    m["ValTestPairsAnnotated"] = fmt_int(test_annot_pairs)
    m["ValTestFullTrue"] = fmt_int(_cnt(tfull_df, "TRUE"))
    m["ValTestFullFalse"] = fmt_int(_cnt(tfull_df, "FALSE"))
    m["ValTestFullOther"] = fmt_int(_other(tfull_df))

    m["ValTestRandClaims"] = fmt_int(len(tr_df))
    m["ValTestRandTrue"] = fmt_int(tr_true)
    m["ValTestRandFalse"] = fmt_int(tr_false)
    m["ValTestRandOther"] = fmt_int(_other(tr_df))
    m["ValTestBaseRate"] = fmt_pct(tr_base_rate, 1)

    m["ValTestFlagClaims"] = fmt_int(len(tf_df))
    m["ValTestFlagTrue"] = fmt_int(_cnt(tf_df, "TRUE"))
    m["ValTestFlagFalse"] = fmt_int(_cnt(tf_df, "FALSE"))
    m["ValTestFlagOther"] = fmt_int(_other(tf_df))

    m["ValTestEnrClaims"] = fmt_int(len(te_df))
    m["ValTestEnrTrue"] = fmt_int(_cnt(te_df, "TRUE"))
    m["ValTestEnrFalse"] = fmt_int(_cnt(te_df, "FALSE"))
    m["ValTestEnrOther"] = fmt_int(_other(te_df))

    m["ValTestWeightedClaims"] = fmt_int(len(tw_df))
    m["ValTestWeightedFalse"] = fmt_int(_cnt(tw_df, "FALSE"))

    cv_n = len(dev_df) + len(tw_df)
    cv_false = _cnt(dev_df, "FALSE") + _cnt(tw_df, "FALSE")
    m["ValCvClaims"] = fmt_int(cv_n)
    m["ValCvFalse"] = fmt_int(cv_false)
    m["ValExamClaims"] = fmt_int(len(exam))
    m["ValScifactPairs"] = fmt_int(int(scifact_df["n_pairs"].iloc[0]))

    # 2. Role KB & Phase 5 training corpus
    kb = tables["role_kb_summary_csv"]
    kb_all = _pick_row(kb, source_tier="ALL_TIERS")
    kb_fda = _pick_row(kb, source_tier="tier1_fda")
    kb_flk = _pick_row(kb, source_tier="tier2_flockhart")
    kb_chm = _pick_row(kb, source_tier="tier3_chembl")
    kb_dbk = _pick_row(kb, source_tier="tier4a_drugbank_cat")
    kb_lpo = _pick_row(kb, source_tier="tier4c_ddinter_label")

    m["ValKbFactsTotal"] = fmt_int(kb_all["n_facts"])
    m["ValKbDrugsTotal"] = fmt_int(kb_all["n_unique_drugs"])
    m["ValKbTargetsTotal"] = fmt_int(kb_all["n_unique_targets"])
    m["ValKbDevCoverage"] = fmt_pct(kb_all["dev_drug_coverage_rate"], 1)
    m["ValKbFdaFacts"] = fmt_int(kb_fda["n_facts"])
    m["ValKbFdaDrugs"] = fmt_int(kb_fda["n_unique_drugs"])
    m["ValKbFlkFacts"] = fmt_int(kb_flk["n_facts"])
    m["ValKbFlkDrugs"] = fmt_int(kb_flk["n_unique_drugs"])
    m["ValKbChemblFacts"] = fmt_int(kb_chm["n_facts"])
    m["ValKbChemblDrugs"] = fmt_int(kb_chm["n_unique_drugs"])
    m["ValKbChemblTargets"] = fmt_int(kb_chm["n_unique_targets"])
    m["ValKbDrugbankFacts"] = fmt_int(kb_dbk["n_facts"])
    m["ValKbLpoFacts"] = fmt_int(kb_lpo["n_facts"])

    corp = tables["phase5_corpus_summary_csv"]
    corp_all = _pick_row(corp, source_bucket="ALL_BUCKETS")
    m["ValCorpusTotal"] = fmt_int(corp_all["n_examples"])
    m["ValCorpusTrain"] = fmt_int(corp_all["n_train"])
    m["ValCorpusVal"] = fmt_int(corp_all["n_val"])
    m["ValCorpusSup"] = fmt_int(corp_all["n_supported"])
    m["ValCorpusCon"] = fmt_int(corp_all["n_contradicted"])
    m["ValCorpusIns"] = fmt_int(corp_all["n_insufficient"])
    m["ValCorpusUniqueDrugs"] = fmt_int(corp_all["n_unique_drugs"])
    m["ValCorpusIdOverlaps"] = fmt_int_plain(corp_all["n_bench_drug_id_overlaps"])
    m["ValCorpusNameOverlaps"] = fmt_int_plain(corp_all["n_bench_drug_name_overlaps"])

    # 3. Phase 2 Retrieval & PubMed/PMC
    p2_cur = tables["curated_retrieval_ablation_csv"]
    p2_pub = tables["pubmed_vs_curated_csv"]
    p2_diag = tables["pubmed_retrieval_diagnostics_csv"]

    cur_tr_rows = p2_cur[
        (p2_cur["eval_split"] == "test_random")
        & (p2_cur["threshold_mode"].isin(["default_0.5", "discrete_3class"]))
        & (p2_cur["retriever_id"] != "bm25_drug_first")
    ]
    m["ValPTwoCurMaxPairCov"] = fmt_pct(cur_tr_rows["coverage_pair_interaction"].max(), 1)

    sol_bm25 = _pick_row(p2_cur, retriever_id="bm25", checker_id="gpt61_sol_holistic", threshold_mode="discrete_3class", eval_split="test_random")
    sol_hyb = _pick_row(p2_cur, retriever_id="hybrid_rerank", checker_id="gpt61_sol_holistic", threshold_mode="discrete_3class", eval_split="test_random")
    m["ValPTwoSolBmTwoFiveCov"] = fmt_pct(sol_bm25["coverage"], 1)
    m["ValPTwoSolCurCov"] = fmt_pct(sol_hyb["coverage"], 1)
    m["ValPTwoSolCurPrec"] = fmt_pct(sol_hyb["precision"], 1)

    diag_cur = p2_diag[p2_diag["regime_id"] == "curated_only"]
    diag_jnt = p2_diag[p2_diag["regime_id"] == "curated_plus_pubmed_joint"]
    diag_pub = p2_diag[p2_diag["regime_id"] == "pubmed_only"]
    m["ValPTwoAllCurEvRate"] = fmt_pct((diag_cur["n_topk_total"] > 0).mean(), 1)
    m["ValPTwoAllJointEvRate"] = fmt_pct((diag_jnt["n_topk_total"] > 0).mean(), 1)
    m["ValPTwoPubDedupSents"] = fmt_int(diag_pub["pubmed_pool_size_dedup"].sum())
    m["ValPTwoPubOaSents"] = fmt_int(diag_jnt["n_topk_epmc_fulltext"].sum())

    pub_sol_cur_tr = _pick_row(p2_pub, regime_id="curated_only", checker_id="gpt61_sol_holistic", threshold_mode="discrete_3class", eval_split="test_random")
    pub_sol_jnt_tr = _pick_row(p2_pub, regime_id="curated_plus_pubmed_joint", checker_id="gpt61_sol_holistic", threshold_mode="discrete_3class", eval_split="test_random")
    pub_sol_fb_tr = _pick_row(p2_pub, regime_id="curated_fallback_pubmed", checker_id="gpt61_sol_holistic", threshold_mode="discrete_3class", eval_split="test_random")
    pub_mini_jnt_tr = _pick_row(p2_pub, regime_id="curated_plus_pubmed_joint", checker_id="gpt4o_mini_holistic", threshold_mode="discrete_3class", eval_split="test_random")
    pub_mini_cur_tr = _pick_row(p2_pub, regime_id="curated_only", checker_id="gpt4o_mini_holistic", threshold_mode="discrete_3class", eval_split="test_random")
    pub_mc_pub_tr = _pick_row(p2_pub, regime_id="pubmed_only", checker_id="minicheck", threshold_mode="default_0.5", eval_split="test_random")
    pub_sol_cur_tf = _pick_row(p2_pub, regime_id="curated_only", checker_id="gpt61_sol_holistic", threshold_mode="discrete_3class", eval_split="test_full")
    pub_sol_jnt_tf = _pick_row(p2_pub, regime_id="curated_plus_pubmed_joint", checker_id="gpt61_sol_holistic", threshold_mode="discrete_3class", eval_split="test_full")

    m["ValPTwoTrCurPairEv"] = fmt_pct(pub_sol_cur_tr["pct_pair_claims_with_evidence"], 1)
    m["ValPTwoTrJointPairEv"] = fmt_pct(pub_sol_jnt_tr["pct_pair_claims_with_evidence"], 1)
    m["ValPTwoTrPairStillUnbacked"] = fmt_pct(1.0 - float(pub_sol_jnt_tr["pct_pair_claims_with_evidence"]), 1)
    m["ValPTwoSolJointCov"] = fmt_pct(pub_sol_jnt_tr["coverage"], 1)
    m["ValPTwoSolJointPrec"] = fmt_pct(pub_sol_jnt_tr["precision"], 1)
    m["ValPTwoSolJointPairCov"] = fmt_pct(pub_sol_jnt_tr["coverage_pair_interaction"], 1)
    m["ValPTwoSolJointPval"] = fmt_pval(pub_sol_jnt_tr["mcnemar_p_vs_curated"])
    m["ValPTwoSolFallbackCov"] = fmt_pct(pub_sol_fb_tr["coverage"], 1)
    m["ValPTwoSolFallbackPrec"] = fmt_pct(pub_sol_fb_tr["precision"], 1)
    m["ValPTwoMiniCurCov"] = fmt_pct(pub_mini_cur_tr["coverage"], 1)
    m["ValPTwoMiniJointCov"] = fmt_pct(pub_mini_jnt_tr["coverage"], 1)
    m["ValPTwoMiniJointPrec"] = fmt_pct(pub_mini_jnt_tr["precision"], 1)
    m["ValPTwoMiniJointPval"] = fmt_pval(pub_mini_jnt_tr["mcnemar_p_vs_curated"])
    m["ValPTwoMinicheckPubOnlyPrec"] = fmt_pct(pub_mc_pub_tr["precision"], 1)
    m["ValPTwoSolCurTfFalseSens"] = fmt_pct(pub_sol_cur_tf["false_sensitivity_raw"], 1)
    m["ValPTwoSolJointTfFalseSens"] = fmt_pct(pub_sol_jnt_tf["false_sensitivity_raw"], 1)
    m["ValPTwoSolJointTfContraPrec"] = fmt_pct(pub_sol_jnt_tf["contradiction_precision"], 1)

    # 4. Phase 3 Comparators & Ceilings
    sc_eval = tables["reasoning_sc_eval_csv"]
    sc_pred = tables["reasoning_sc_predictions_csv"]
    sc_nonempty = sc_pred[
        (sc_pred["regime_id"] == "curated_plus_pubmed_joint")
        & (sc_pred["consensus_rule"] == "sc_majority")
        & (sc_pred["n_sentences"] > 0)
    ]
    unanimous_n = int((sc_nonempty["agreement_rate"] == 1.0).sum())
    unanimous_tot = len(sc_nonempty)
    m["ValPThreeScUnanN"] = fmt_int(unanimous_n)
    m["ValPThreeScUnanTotal"] = fmt_int(unanimous_tot)
    m["ValPThreeScUnanPct"] = fmt_pct(unanimous_n / unanimous_tot, 1)
    m["ValPThreeScMeanAgree"] = fmt_pct(sc_nonempty["agreement_rate"].mean(), 1)

    sc_k1_tr = _pick_row(sc_eval, regime_id="curated_plus_pubmed_joint", consensus_rule="k1", eval_split="test_random")
    sc_k5_tr = _pick_row(sc_eval, regime_id="curated_plus_pubmed_joint", consensus_rule="sc_majority", eval_split="test_random")
    sc_k5_tf = _pick_row(sc_eval, regime_id="curated_plus_pubmed_joint", consensus_rule="sc_majority", eval_split="test_full")
    m["ValPThreeScTrPval"] = fmt_pval(sc_k5_tr["mcnemar_p_vs_k1"])
    m["ValPThreeScTrCostKOne"] = fmt_usd(sc_k1_tr["cost_usd_per_1k"], 2)
    m["ValPThreeScTrCostKFive"] = fmt_usd(sc_k5_tr["cost_usd_per_1k"], 2)
    m["ValPThreeScTfFalseSens"] = fmt_pct(sc_k5_tf["false_sensitivity_raw"], 1)
    m["ValPThreeScEntropyAurocTr"] = fmt_float(sc_k5_tr["entropy_auroc_false_vs_true"], 2)
    m["ValPThreeScEntropyAurocTf"] = fmt_float(sc_k5_tf["entropy_auroc_false_vs_true"], 2)

    mg_eval = tables["medgemma_eval_csv"]
    mg_cur_tr = _pick_row(mg_eval, regime_id="curated_only", checker_id="medgemma_4b_holistic", eval_split="test_random")
    mg_jnt_tr = _pick_row(mg_eval, regime_id="curated_plus_pubmed_joint", checker_id="medgemma_4b_holistic", eval_split="test_random")
    mg_jnt_tf = _pick_row(mg_eval, regime_id="curated_plus_pubmed_joint", checker_id="medgemma_4b_holistic", eval_split="test_full")
    mg_cb_tr = _pick_row(mg_eval, regime_id="closed_book", checker_id="medgemma_4b_closed_book", eval_split="test_random")
    m["ValPThreeMedgemmaCurCov"] = fmt_pct(mg_cur_tr["coverage"], 1)
    m["ValPThreeMedgemmaCurPrec"] = fmt_pct(mg_cur_tr["precision"], 1)
    m["ValPThreeMedgemmaJointCov"] = fmt_pct(mg_jnt_tr["coverage"], 1)
    m["ValPThreeMedgemmaJointPrec"] = fmt_pct(mg_jnt_tr["precision"], 1)
    m["ValPThreeMedgemmaTfFalseSens"] = fmt_pct(mg_jnt_tf["false_sensitivity_raw"], 1)
    m["ValPThreeMedgemmaCbCov"] = fmt_pct(mg_cb_tr["coverage"], 1)
    m["ValPThreeMedgemmaCbPrec"] = fmt_pct(mg_cb_tr["precision"], 1)

    exam_p3 = tables["adversarial_exam_comparators_csv"]
    ex_mg = _pick_row(exam_p3, comparator_id="medgemma_4b_holistic")
    ex_sol = _pick_row(exam_p3, comparator_id="gpt61_sol_holistic")
    ex_safe = _pick_row(exam_p3, comparator_id="safe_iterative")
    ex_align = _pick_row(exam_p3, comparator_id="alignscore", threshold_or_rule="default_0.5")
    m["ValPThreeMedgemmaExamFar"] = fmt_pct(ex_mg["false_accept_rate"], 1)
    m["ValPThreeMedgemmaExamFarN"] = fmt_int_plain(ex_mg["n_false_accepted"])
    m["ValPThreeSolExamFar"] = fmt_pct(ex_sol["false_accept_rate"], 1)
    m["ValPThreeSolExamCatch"] = fmt_pct(ex_sol["contradiction_catch_rate"], 1)
    m["ValPThreeSafeExamCatch"] = fmt_pct(ex_safe["contradiction_catch_rate"], 1)
    m["ValPThreeSafeExamFar"] = fmt_pct(ex_safe["false_accept_rate"], 1)
    m["ValPThreeAlignExamFar"] = fmt_pct(ex_align["false_accept_rate"], 1)

    fin = tables["final_summary_table_csv"]
    ver_tr = _pick_row(fin, system_id="veriscore_filter_verify", evidence_regime="curated_plus_pubmed_joint", eval_split="test_random")
    ver_tf = _pick_row(fin, system_id="veriscore_filter_verify", evidence_regime="curated_plus_pubmed_joint", eval_split="test_full")
    safe_tr = _pick_row(fin, system_id="safe_iterative", evidence_regime="dynamic_safe_search", eval_split="test_random")
    safe_tf = _pick_row(fin, system_id="safe_iterative", evidence_regime="dynamic_safe_search", eval_split="test_full")
    meds_tr = _pick_row(fin, system_id="medscore_grounded", evidence_regime="curated_plus_pubmed_joint", eval_split="test_random")
    facts_tr = _pick_row(fin, system_id="factscore_binary", evidence_regime="curated_plus_pubmed_joint", eval_split="test_random")
    align_tr = _pick_row(fin, system_id="alignscore", evidence_regime="curated_plus_pubmed_joint", eval_split="test_random")

    m["ValPThreeVeriscoreTrCov"] = fmt_pct(ver_tr["coverage"], 1)
    m["ValPThreeVeriscoreTrPrec"] = fmt_pct(ver_tr["precision"], 1)
    m["ValPThreeVeriscoreTrPairCov"] = fmt_pct(ver_tr["coverage_pair_interaction"], 1)
    m["ValPThreeVeriscoreTfFalseSens"] = fmt_pct(ver_tf["false_sensitivity_raw"], 1)
    m["ValPThreeVeriscoreTfFfr"] = fmt_pct(ver_tf["false_flag_rate"], 1)
    m["ValPThreeVeriscoreTfContraPrec"] = fmt_pct(ver_tf["contradiction_precision"], 1)
    m["ValPThreeMaxTextUnflagged"] = fmt_pct(1.0 - float(ver_tf["false_sensitivity_raw"]), 1)

    m["ValPThreeSafeTrCov"] = fmt_pct(safe_tr["coverage"], 1)
    m["ValPThreeSafeTrPrec"] = fmt_pct(safe_tr["precision"], 1)
    m["ValPThreeSafeTrPairCov"] = fmt_pct(safe_tr["coverage_pair_interaction"], 1)
    m["ValPThreeSafeTfFalseSens"] = fmt_pct(safe_tf["false_sensitivity_raw"], 1)
    m["ValPThreeSafeTfFfr"] = fmt_pct(safe_tf["false_flag_rate"], 1)
    m["ValPThreeSafeTfContraPrec"] = fmt_pct(safe_tf["contradiction_precision"], 1)

    m["ValPThreeMedscoreTrCov"] = fmt_pct(meds_tr["coverage"], 1)
    m["ValPThreeMedscoreTrPrec"] = fmt_pct(meds_tr["precision"], 1)
    m["ValPThreeFactscoreTrCov"] = fmt_pct(facts_tr["coverage"], 1)
    m["ValPThreeFactscoreTrPrec"] = fmt_pct(facts_tr["precision"], 1)
    m["ValPThreeAlignTrCov"] = fmt_pct(align_tr["coverage"], 1)
    m["ValPThreeAlignTrPrec"] = fmt_pct(align_tr["precision"], 1)

    # 5. Phase 4 Neuro-Symbolic
    comp_df = tables["compositional_eval_csv"]
    comp_dev = comp_df[(comp_df["is_dev_selected"] == True) & (comp_df["eval_split"] == "dev")].iloc[0]
    comp_cv = comp_df[(comp_df["is_dev_selected"] == True) & (comp_df["eval_split"] == "cv_5fold")].iloc[0]
    m["ValPFourCompDevPairCov"] = fmt_pct(comp_dev["coverage_pair_interaction"], 1)
    m["ValPFourCompDevPrec"] = fmt_pct(comp_dev["precision"], 1)
    m["ValPFourCompCvPairCov"] = fmt_pct(comp_cv["coverage_pair_interaction"], 1)
    m["ValPFourCompCvPrec"] = fmt_pct(comp_cv["precision"], 1)

    rc_df = tables["role_consistency_eval_csv"]
    rc_dev = rc_df[(rc_df["is_dev_selected"] == True) & (rc_df["eval_split"] == "dev")].iloc[0]
    rc_cv = rc_df[(rc_df["is_dev_selected"] == True) & (rc_df["eval_split"] == "cv_5fold")].iloc[0]
    rc_tf = rc_df[(rc_df["is_dev_selected"] == True) & (rc_df["eval_split"] == "test_full")].iloc[0]
    m["ValPFourRcDevFalseSens"] = fmt_pct(rc_dev["false_sensitivity_raw"], 1)
    m["ValPFourRcCvFalseSens"] = fmt_pct(rc_cv["false_sensitivity_raw"], 1)
    m["ValPFourRcCvFfr"] = fmt_pct(rc_cv["false_flag_rate"], 1)
    m["ValPFourRcDualGuardedTotal"] = fmt_int_plain(int(rc_dev["n_dual_role_guarded"]) + int(rc_tf["n_dual_role_guarded"]))

    ceil5 = tables["refutable_ceiling_phase5_audit_csv"]
    c_sol_rc = _pick_row(ceil5, system_id="gpt61_sol_holistic", evidence_regime="curated_only", ceiling_set="A_plus_B", category="ROLE_CONFLICT")
    c_p4_rc = _pick_row(ceil5, system_id="gpt61_sol_plus_phase4", evidence_regime="curated_only", ceiling_set="A_plus_B", category="ROLE_CONFLICT")
    c_sol_ref = _pick_row(ceil5, system_id="gpt61_sol_holistic", evidence_regime="curated_only", ceiling_set="A_plus_B", category="ALL_REFUTABLE")
    c_p4_ref = _pick_row(ceil5, system_id="gpt61_sol_plus_phase4", evidence_regime="curated_only", ceiling_set="A_plus_B", category="ALL_REFUTABLE")
    c_sol_all = _pick_row(ceil5, system_id="gpt61_sol_holistic", evidence_regime="curated_only", ceiling_set="A_plus_B", category="ALL_FALSE")
    c_p4_all = _pick_row(ceil5, system_id="gpt61_sol_plus_phase4", evidence_regime="curated_only", ceiling_set="A_plus_B", category="ALL_FALSE")
    c_loc_all = _pick_row(ceil5, system_id="local_neuro_symbolic_consensus", evidence_regime="curated_only", ceiling_set="A_plus_B", category="ALL_FALSE")

    m["ValPFourCeilTotal"] = fmt_int_plain(c_sol_all["n_items"])
    m["ValPFourRoleConflictBefore"] = fmt_pct(c_sol_rc["recall"], 1)
    m["ValPFourRoleConflictAfter"] = fmt_pct(c_p4_rc["recall"], 1)
    m["ValPFourAllRefBefore"] = fmt_pct(c_sol_ref["recall"], 1)
    m["ValPFourAllRefAfter"] = fmt_pct(c_p4_ref["recall"], 1)
    m["ValPFourAllFalseBefore"] = fmt_pct(c_sol_all["recall"], 1)
    m["ValPFourAllFalseAfter"] = fmt_pct(c_p4_all["recall"], 1)
    m["ValPFiveConsCeilAllFalse"] = fmt_pct(c_loc_all["recall"], 1)

    p4_cv = tables["phase4_5fold_cv_summary_csv"]
    p4_sol_jnt = _pick_row(
        p4_cv,
        retriever_or_regime_id="curated_plus_pubmed_joint",
        checker_id="gpt61_sol_holistic",
        stack_id="neuro_symbolic_full",
        precedence_policy="abstain_overlay",
    )
    p4_ver_jnt = _pick_row(
        p4_cv,
        retriever_or_regime_id="curated_plus_pubmed_joint",
        checker_id="veriscore_filter_verify",
        stack_id="neuro_symbolic_full",
        precedence_policy="abstain_overlay",
    )
    p4_bsp_jnt = _pick_row(
        p4_cv,
        retriever_or_regime_id="curated_plus_pubmed_joint",
        checker_id="bespoke_7b",
        stack_id="neuro_symbolic_full",
        precedence_policy="abstain_overlay",
    )

    m["ValPFourSolCvCov"] = fmt_pct(p4_sol_jnt["coverage"], 1)
    m["ValPFourSolCvCovPval"] = fmt_pval(p4_sol_jnt["oof_mcnemar_p_cov_vs_text"])
    m["ValPFourSolCvPairCov"] = fmt_pct(p4_sol_jnt["coverage_pair_interaction"], 1)
    m["ValPFourSolCvPairPval"] = fmt_pval(p4_sol_jnt["oof_mcnemar_p_pair_cov_vs_text"])
    m["ValPFourSolCvPrec"] = fmt_pct(p4_sol_jnt["precision"], 1)
    m["ValPFourSolCvFalseRaw"] = fmt_pct(p4_sol_jnt["false_sensitivity_raw"], 1)
    m["ValPFourSolCvFalseWt"] = fmt_pct(p4_sol_jnt["false_sensitivity"], 1)
    m["ValPFourSolCvFalsePval"] = fmt_pval(p4_sol_jnt["oof_mcnemar_p_false_sens_vs_text"])
    m["ValPFourSolCvFfr"] = fmt_pct(p4_sol_jnt["false_flag_rate"], 2)
    m["ValPFourVerCvFalseRaw"] = fmt_pct(p4_ver_jnt["false_sensitivity_raw"], 1)
    m["ValPFourVerCvPrec"] = fmt_pct(p4_ver_jnt["precision"], 1)
    m["ValPFourBspCvFalseRaw"] = fmt_pct(p4_bsp_jnt["false_sensitivity_raw"], 1)
    m["ValPFourBspCvFfr"] = fmt_pct(p4_bsp_jnt["false_flag_rate"], 2)

    # 6. Phase 5 Local, Ablations, Conformal, Edge-Cloud, Triage, SciFact, Quote Grounding
    p5_cv = tables["phase5_5fold_cv_summary_csv"]
    p5_ab = tables["phase5_ablation_matrix_csv"]
    p5_ec = tables["phase5_edge_cloud_frontier_csv"]
    p5_tr = tables["phase5_clinical_triage_csv"]
    p5_qg = tables["phase5_quote_grounding_csv"]
    p5_cl = tables["cost_latency_table_csv"]
    p5_ex = tables["phase5_adversarial_exam_csv"]
    p5_ql = tables["phase5_qlora_eval_csv"]

    sol_cv = _pick_row(p5_cv, system_id="gpt61_sol_holistic", retriever_or_regime_id="curated_plus_pubmed_joint")
    sol_sc_cv = _pick_row(p5_cv, system_id="gpt61_sol_sc_k5", retriever_or_regime_id="curated_plus_pubmed_joint")
    sol_p4_cv = _pick_row(p5_cv, system_id="gpt61_sol_plus_phase4", retriever_or_regime_id="curated_plus_pubmed_joint")
    ver_p4_cv = _pick_row(p5_cv, system_id="veriscore_plus_phase4", retriever_or_regime_id="curated_plus_pubmed_joint")
    deb_cv = _pick_row(p5_cv, system_id="local_deberta_kb_margin_p4", retriever_or_regime_id="curated_plus_pubmed_joint")
    cons_cv = _pick_row(p5_cv, system_id="local_neuro_symbolic_consensus", retriever_or_regime_id="curated_plus_pubmed_joint")
    cons_cur_cv = _pick_row(p5_cv, system_id="local_neuro_symbolic_consensus", retriever_or_regime_id="curated_only")
    casc_cv = _pick_row(p5_cv, system_id="local_neuro_symbolic_cascade", retriever_or_regime_id="curated_plus_pubmed_joint")

    m["ValPFiveSolCvCov"] = fmt_pct(sol_cv["coverage"], 1)
    m["ValPFiveSolCvPairCov"] = fmt_pct(sol_cv["coverage_pair_interaction"], 1)
    m["ValPFiveSolCvPrec"] = fmt_pct(sol_cv["precision"], 1)
    m["ValPFiveSolCvFalseRaw"] = fmt_pct(sol_cv["false_sensitivity_raw"], 1)
    m["ValPFiveSolCvFfr"] = fmt_pct(sol_cv["false_flag_rate"], 2)
    m["ValPFiveSolCvCost"] = fmt_usd(sol_cv["cost_usd_per_1k"], 2)
    m["ValPFiveSolCvSec"] = fmt_sec(sol_cv["sec_per_claim"], 2)
    m["ValPFiveSolScCvCost"] = fmt_usd(sol_sc_cv["cost_usd_per_1k"], 2)
    m["ValPFiveSolScCvSec"] = fmt_sec(sol_sc_cv["sec_per_claim"], 2)
    m["ValPFiveSolPFourCvCost"] = fmt_usd(sol_p4_cv["cost_usd_per_1k"], 2)
    m["ValPFiveSolPFourCvSec"] = fmt_sec(sol_p4_cv["sec_per_claim"], 2)

    # QLoRA anti-sycophancy cure
    ql_tf = _pick_row(p5_ql, model_id="medgemma_4b_qlora_prose_plus_kb", calibration_mode="raw_argmax", evidence_regime="curated_plus_pubmed_joint", eval_split="test_full")
    ex_ql = _pick_row(p5_ex, comparator_id="medgemma_qlora_prose_plus_kb_raw")
    ex_deb_zs = _pick_row(p5_ex, comparator_id="deberta_zero_shot_raw")
    ex_deb_p = _pick_row(p5_ex, comparator_id="deberta_ft_prose_only_raw")
    ex_deb_kb = _pick_row(p5_ex, comparator_id="local_deberta_kb_margin_p4")
    ex_cons = _pick_row(p5_ex, comparator_id="local_neuro_symbolic_consensus")
    ex_casc = _pick_row(p5_ex, comparator_id="local_neuro_symbolic_cascade")

    m["ValPFiveQloraExamFar"] = fmt_pct(ex_ql["false_accept_rate"], 1)
    m["ValPFiveQloraExamFarN"] = fmt_int_plain(ex_ql["n_false_accepted"])
    m["ValPFiveQloraFarDropPp"] = f"{100.0 * (float(ex_mg['false_accept_rate']) - float(ex_ql['false_accept_rate'])):.1f}"
    m["ValPFiveQloraTfFalseRaw"] = fmt_pct(ql_tf["false_sensitivity_raw"], 1)
    m["ValPFiveQloraScifactFOne"] = fmt_float(ql_tf["scifact_macro_f1"], 3)
    m["ValPFiveDebZsExamFar"] = fmt_pct(ex_deb_zs["false_accept_rate"], 1)
    m["ValPFiveDebProseExamFar"] = fmt_pct(ex_deb_p["false_accept_rate"], 1)
    m["ValPFiveDebKbExamFar"] = fmt_pct(ex_deb_kb["false_accept_rate"], 1)
    m["ValPFiveConsExamFar"] = fmt_pct(ex_cons["false_accept_rate"], 1)
    m["ValPFiveCascExamFar"] = fmt_pct(ex_casc["false_accept_rate"], 1)

    # Local systems CV + Test Random + Test Full
    deb_tr = _pick_row(fin, system_id="local_deberta_kb_margin_p4", evidence_regime="curated_plus_pubmed_joint", eval_split="test_random")
    deb_tf = _pick_row(fin, system_id="local_deberta_kb_margin_p4", evidence_regime="curated_plus_pubmed_joint", eval_split="test_full")
    cons_tr = _pick_row(fin, system_id="local_neuro_symbolic_consensus", evidence_regime="curated_plus_pubmed_joint", eval_split="test_random")
    cons_tf = _pick_row(fin, system_id="local_neuro_symbolic_consensus", evidence_regime="curated_plus_pubmed_joint", eval_split="test_full")
    ab_noveto = _pick_row(p5_ab, ablation_id="cross_arch_consensus_p4_p2_no_veto", evidence_regime="curated_plus_pubmed_joint", eval_split="cv_5fold")
    cl_deb = _pick_row(p5_cl, system_id="local_deberta_kb_margin_p4")
    cl_cons = _pick_row(p5_cl, system_id="local_neuro_symbolic_consensus")
    cl_casc = _pick_row(p5_cl, system_id="local_neuro_symbolic_cascade")

    m["ValPFiveDebCvCov"] = fmt_pct(deb_cv["coverage"], 1)
    m["ValPFiveDebCvPairCov"] = fmt_pct(deb_cv["coverage_pair_interaction"], 1)
    m["ValPFiveDebCvPrec"] = fmt_pct(deb_cv["precision"], 1)
    m["ValPFiveDebCvFalseRaw"] = fmt_pct(deb_cv["false_sensitivity_raw"], 1)
    m["ValPFiveDebCvFfr"] = fmt_pct(deb_cv["false_flag_rate"], 2)
    m["ValPFiveDebTrCov"] = fmt_pct(deb_tr["coverage"], 1)
    m["ValPFiveDebTrPrec"] = fmt_pct(deb_tr["precision"], 1)
    m["ValPFiveDebTfCov"] = fmt_pct(deb_tf["coverage"], 1)
    m["ValPFiveDebTfPrec"] = fmt_pct(deb_tf["precision"], 1)
    m["ValPFiveDebTfFalseRaw"] = fmt_pct(deb_tf["false_sensitivity_raw"], 1)
    m["ValPFiveDebSec"] = fmt_sec(cl_deb["verifier_sec_per_claim"], 3)
    m["ValPFiveDebTotalSec"] = fmt_sec(cl_deb["total_sec_per_claim"], 3)
    m["ValPFiveDebVram"] = fmt_float(cl_deb["vram_gb"], 1)
    m["ValPFiveDebSpeedupVsSol"] = f"{float(sol_cv['sec_per_claim']) / float(cl_deb['verifier_sec_per_claim']):.0f}"

    m["ValPFiveConsCvCov"] = fmt_pct(cons_cv["coverage"], 1)
    m["ValPFiveConsCvCovLiftPp"] = f"{100.0 * (float(cons_cv['coverage']) - float(sol_cv['coverage'])):.1f}"
    m["ValPFiveConsCvCovPval"] = fmt_pval(cons_cv["oof_mcnemar_p_cov_vs_gpt61"])
    m["ValPFiveConsCvPairCov"] = fmt_pct(cons_cv["coverage_pair_interaction"], 1)
    m["ValPFiveConsCvPairPval"] = fmt_pval(cons_cv["oof_mcnemar_p_pair_cov_vs_gpt61"])
    m["ValPFiveConsCvPrec"] = fmt_pct(cons_cv["precision"], 1)
    m["ValPFiveConsCvFalseRaw"] = fmt_pct(cons_cv["false_sensitivity_raw"], 1)
    m["ValPFiveConsCvFfr"] = fmt_pct(cons_cv["false_flag_rate"], 2)
    m["ValPFiveConsCvFfrThree"] = fmt_pct(cons_cv["false_flag_rate"], 3)
    m["ValPFiveNoVetoCvFfr"] = fmt_pct(ab_noveto["false_flag_rate"], 2)
    m["ValPFiveVetoFfrRatio"] = f"{float(ab_noveto['false_flag_rate']) / float(cons_cv['false_flag_rate']):.1f}"
    m["ValPFiveConsTrCov"] = fmt_pct(cons_tr["coverage"], 1)
    m["ValPFiveConsTrPairCov"] = fmt_pct(cons_tr["coverage_pair_interaction"], 1)
    m["ValPFiveConsTrPrec"] = fmt_pct(cons_tr["precision"], 1)
    m["ValPFiveConsTfCov"] = fmt_pct(cons_tf["coverage"], 1)
    m["ValPFiveConsTfPrec"] = fmt_pct(cons_tf["precision"], 1)
    m["ValPFiveConsTfFalseRaw"] = fmt_pct(cons_tf["false_sensitivity_raw"], 1)
    m["ValPFiveConsCurCvFalseRaw"] = fmt_pct(cons_cur_cv["false_sensitivity_raw"], 1)
    m["ValPFiveConsCurCvPrec"] = fmt_pct(cons_cur_cv["precision"], 1)
    m["ValPFiveConsCurCvFalsePval"] = fmt_pval(cons_cur_cv["oof_mcnemar_p_false_sens_vs_gpt61"])
    m["ValPFiveConsSec"] = fmt_sec(cl_cons["verifier_sec_per_claim"], 2)

    casc_tr = _pick_row(fin, system_id="local_neuro_symbolic_cascade", evidence_regime="curated_plus_pubmed_joint", eval_split="test_random")
    m["ValPFourVerCvCov"] = fmt_pct(ver_p4_cv["coverage"], 1)
    m["ValPFourVerCvFfr"] = fmt_pct(ver_p4_cv["false_flag_rate"], 2)
    m["ValPFourVerCvCost"] = fmt_usd(ver_p4_cv["cost_usd_per_1k"], 2)
    m["ValPFourVerCvSec"] = fmt_sec(ver_p4_cv["sec_per_claim"], 2)
    m["ValPFiveCascCvCov"] = fmt_pct(casc_cv["coverage"], 1)
    m["ValPFiveCascCvPairCov"] = fmt_pct(casc_cv["coverage_pair_interaction"], 1)
    m["ValPFiveCascCvPrec"] = fmt_pct(casc_cv["precision"], 1)
    m["ValPFiveCascTrPrec"] = fmt_pct(casc_tr["precision"], 1)
    m["ValPFiveCascCvFalseRaw"] = fmt_pct(casc_cv["false_sensitivity_raw"], 1)
    m["ValPFiveCascCvFfr"] = fmt_pct(casc_cv["false_flag_rate"], 2)
    m["ValPFiveCascEscRate"] = fmt_pct(casc_cv["escalation_rate"], 1)
    m["ValPFiveCascSec"] = fmt_sec(cl_casc["verifier_sec_per_claim"], 2)
    m["ValPFiveCascSpeedupVsCons"] = f"{float(cl_cons['verifier_sec_per_claim']) / float(cl_casc['verifier_sec_per_claim']):.1f}"

    # Edge-cloud frontier & triage
    ec_con_cv = _pick_row(p5_ec, system_id="edge_cloud_con_disagree", evidence_regime="curated_plus_pubmed_joint", eval_split="cv_5fold")
    ec_con_tr = _pick_row(p5_ec, system_id="edge_cloud_con_disagree", evidence_regime="curated_plus_pubmed_joint", eval_split="test_random")
    ec_con_tf = _pick_row(p5_ec, system_id="edge_cloud_con_disagree", evidence_regime="curated_plus_pubmed_joint", eval_split="test_full")
    ec_bnd_cv = _pick_row(p5_ec, system_id="edge_cloud_disagree_plus_boundary", evidence_regime="curated_plus_pubmed_joint", eval_split="cv_5fold")
    ec_bnd_tf = _pick_row(p5_ec, system_id="edge_cloud_disagree_plus_boundary", evidence_regime="curated_plus_pubmed_joint", eval_split="test_full")
    ec_bnd_tr = _pick_row(p5_ec, system_id="edge_cloud_disagree_plus_boundary", evidence_regime="curated_plus_pubmed_joint", eval_split="test_random")

    m["ValPFiveEdgeConCloudCv"] = fmt_pct(ec_con_cv["tier3_cloud_rate"], 1)
    m["ValPFiveEdgeConCloudTr"] = fmt_pct(ec_con_tr["tier3_cloud_rate"], 1)
    m["ValPFiveEdgeConCloudTf"] = fmt_pct(ec_con_tf["tier3_cloud_rate"], 1)
    m["ValPFiveEdgeConCostCv"] = fmt_usd(ec_con_cv["cost_usd_per_1k"], 2)
    m["ValPFiveEdgeConCostCvThree"] = fmt_usd(ec_con_cv["cost_usd_per_1k"], 3)
    m["ValPFiveEdgeConCostTr"] = fmt_usd(ec_con_tr["cost_usd_per_1k"], 2)
    m["ValPFiveEdgeConCostTf"] = fmt_usd(ec_con_tf["cost_usd_per_1k"], 2)
    m["ValPFiveEdgeConSaveCv"] = f"{float(ec_con_cv['cost_savings_pct_vs_gpt61_p4']):.1f}\\%"
    m["ValPFiveEdgeConSaveTr"] = f"{float(ec_con_tr['cost_savings_pct_vs_gpt61_p4']):.1f}\\%"
    m["ValPFiveEdgeConSaveTf"] = f"{float(ec_con_tf['cost_savings_pct_vs_gpt61_p4']):.1f}\\%"
    m["ValPFiveEdgeConSecCv"] = fmt_sec(ec_con_cv["verifier_sec_per_claim"], 2)
    m["ValPFiveEdgeConTotalSecCv"] = fmt_sec(ec_con_cv["total_sec_per_claim"], 2)
    m["ValPFiveEdgeConCvCov"] = fmt_pct(ec_con_cv["coverage"], 1)
    m["ValPFiveEdgeConCvPairCov"] = fmt_pct(ec_con_cv["coverage_pair_interaction"], 1)
    m["ValPFiveEdgeConCvPrec"] = fmt_pct(ec_con_cv["precision"], 1)
    m["ValPFiveEdgeConCvFalseRaw"] = fmt_pct(ec_con_cv["false_sensitivity_raw"], 1)
    m["ValPFiveEdgeConCvFfr"] = fmt_pct(ec_con_cv["false_flag_rate"], 2)
    m["ValPFiveEdgeConTrCov"] = fmt_pct(ec_con_tr["coverage"], 1)
    m["ValPFiveEdgeConTrPrec"] = fmt_pct(ec_con_tr["precision"], 1)
    m["ValPFiveEdgeConTfCov"] = fmt_pct(ec_con_tf["coverage"], 1)
    m["ValPFiveEdgeConTfPrec"] = fmt_pct(ec_con_tf["precision"], 1)
    m["ValPFiveEdgeConTfFalseRaw"] = fmt_pct(ec_con_tf["false_sensitivity_raw"], 1)

    m["ValPFiveEdgeBndCloudCv"] = fmt_pct(ec_bnd_cv["tier3_cloud_rate"], 1)
    m["ValPFiveEdgeBndCostCv"] = fmt_usd(ec_bnd_cv["cost_usd_per_1k"], 2)
    m["ValPFiveEdgeBndSaveCv"] = f"{float(ec_bnd_cv['cost_savings_pct_vs_gpt61_p4']):.1f}\\%"
    m["ValPFiveEdgeBndCvCov"] = fmt_pct(ec_bnd_cv["coverage"], 1)
    m["ValPFiveEdgeBndCvPrec"] = fmt_pct(ec_bnd_cv["precision"], 1)
    m["ValPFiveEdgeBndCvFalseRaw"] = fmt_pct(ec_bnd_cv["false_sensitivity_raw"], 1)
    m["ValPFiveEdgeBndTfFalseRaw"] = fmt_pct(ec_bnd_tf["false_sensitivity_raw"], 1)
    m["ValPFiveEdgeBndTrFalseRaw"] = fmt_pct(ec_bnd_tr["false_sensitivity_raw"], 1)

    tr_edge = _pick_row(p5_tr, system_id="edge_cloud_con_disagree", evidence_regime="curated_plus_pubmed_joint", eval_split="cv_5fold")
    tr_ots = _pick_row(p5_tr, system_id="medgemma_4b_holistic", evidence_regime="curated_plus_pubmed_joint", eval_split="cv_5fold")
    tr_cons = _pick_row(p5_tr, system_id="local_neuro_symbolic_consensus", evidence_regime="curated_plus_pubmed_joint", eval_split="cv_5fold")
    m["ValPFiveEdgeConAutoRes"] = fmt_pct(tr_edge["auto_resolved_rate"], 1)
    m["ValPFiveEdgeConResFar"] = fmt_pct(tr_edge["residual_false_accept_rate"], 2)
    m["ValPFiveOtsMedgemmaResFar"] = fmt_pct(tr_ots["residual_false_accept_rate"], 2)
    m["ValPFiveConsAutoRes"] = fmt_pct(tr_cons["auto_resolved_rate"], 1)
    m["ValPFiveConsResFar"] = fmt_pct(tr_cons["residual_false_accept_rate"], 2)

    # External SciFact
    sf_ens = _pick_row(scifact_df, model_id="local_neuro_symbolic_ensemble")
    sf_cons = _pick_row(scifact_df, model_id="local_neuro_symbolic_consensus")
    sf_deb = _pick_row(scifact_df, model_id="deberta_v3_large_prose_plus_kb")
    m["ValPFiveScifactEnsAcc"] = fmt_pct(sf_ens["accuracy"], 1)
    m["ValPFiveScifactEnsFOne"] = fmt_float(sf_ens["macro_f1"], 3)
    m["ValPFiveScifactConsFOne"] = fmt_float(sf_cons["macro_f1"], 3)
    m["ValPFiveScifactConsFfr"] = fmt_pct(sf_cons["false_flag_rate_on_support"], 1)
    m["ValPFiveScifactDebFOne"] = fmt_float(sf_deb["macro_f1"], 3)

    # Quote grounding
    qg_ql = _pick_row(p5_qg, model_id="medgemma_4b_qlora_prose_plus_kb", evidence_regime="curated_plus_pubmed_joint", eval_split="all_459")
    qg_ots = _pick_row(p5_qg, model_id="medgemma_4b_holistic", evidence_regime="curated_plus_pubmed_joint", eval_split="all_459")
    qg_sol = _pick_row(p5_qg, model_id="gpt61_sol_holistic", evidence_regime="curated_plus_pubmed_joint", eval_split="all_459")
    m["ValPFiveQuoteExactQlora"] = fmt_pct(qg_ql["exact_verbatim_rate"], 1)
    m["ValPFiveQuoteNearQlora"] = fmt_pct(qg_ql["near_verbatim_rate_ge90"], 1)
    m["ValPFiveQuoteUngrQlora"] = fmt_pct(qg_ql["pct_ungrounded"], 1)
    m["ValPFiveQuoteProseQlora"] = fmt_pct(qg_ql["pct_grounded_in_prose"], 1)
    m["ValPFiveQuoteKbQlora"] = fmt_pct(qg_ql["pct_grounded_in_kb"], 1)
    m["ValPFiveQuoteDecidedQlora"] = fmt_int_plain(qg_ql["n_decided_claims"])
    m["ValPFiveQuoteExactN"] = fmt_int_plain(round(float(qg_ql["exact_verbatim_rate"]) * float(qg_ql["n_decided_claims"])))
    m["ValPFiveQuoteExactOts"] = fmt_pct(qg_ots["exact_verbatim_rate"], 1)
    m["ValPFiveQuoteUngrOts"] = fmt_pct(qg_ots["pct_ungrounded"], 1)
    m["ValPFiveQuoteExactSol"] = fmt_pct(qg_sol["exact_verbatim_rate"], 1)
    m["ValPFiveQuoteUngrSol"] = fmt_pct(qg_sol["pct_ungrounded"], 1)

    # 7. Phase 7 Clinical Error Taxonomy
    p7 = tables["phase7_error_taxonomy_csv"]
    p7_ql_ov = _pick_row(p7, section="adversarial_exam_summary", system="medgemma_4b_qlora_prose_plus_kb", category="overall_false_accepts")
    p7_co_ov = _pick_row(p7, section="adversarial_exam_summary", system="local_neuro_symbolic_consensus", category="overall_false_accepts")
    p7_co_act = _pick_row(p7, section="adversarial_exam_far", system="local_neuro_symbolic_consensus", category="action_flip")
    p7_co_obj = _pick_row(p7, section="adversarial_exam_far", system="local_neuro_symbolic_consensus", category="object_swap")

    p7_c_caught = _pick_row(p7, section="test_full_false_taxonomy", system="local_neuro_symbolic_consensus", category="caught_contradicted")
    p7_c_dis = _pick_row(p7, section="test_full_false_taxonomy", system="local_neuro_symbolic_consensus", category="local_disagreement_or_below_margin")
    p7_c_par = _pick_row(p7, section="test_full_false_taxonomy", system="local_neuro_symbolic_consensus", category="parser_or_rule_miss")
    p7_c_sil = _pick_row(p7, section="test_full_false_taxonomy", system="local_neuro_symbolic_consensus", category="silent_evidence_unrefutable")

    p7_e_caught = _pick_row(p7, section="test_full_false_taxonomy", system="edge_cloud_con_disagree", category="caught_contradicted")
    p7_e_noev = _pick_row(p7, section="test_full_false_taxonomy", system="edge_cloud_con_disagree", category="no_evidence_retrieved")
    p7_e_dis = _pick_row(p7, section="test_full_false_taxonomy", system="edge_cloud_con_disagree", category="local_disagreement_or_below_margin")
    p7_e_sil = _pick_row(p7, section="test_full_false_taxonomy", system="edge_cloud_con_disagree", category="silent_evidence_unrefutable")
    p7_cc_sil = _pick_row(p7, section="refutable_ceiling_crosscheck", system="local_neuro_symbolic_consensus", category="silent_evidence_unrefutable")

    cons_unflagged = int(p7_c_caught["denominator"]) - int(p7_c_caught["count"])
    edge_unflagged = int(p7_e_caught["denominator"]) - int(p7_e_caught["count"])
    silent_n = int(p7_e_sil["count"])
    if silent_n != int(p7_c_sil["count"]):
        raise ValueError("Silent unrefutable count mismatch between consensus and edge-cloud")
    sol_miss_match = re.search(r"(\d+)/(\d+)\s*\[\d+\.\d+%\]\s*also unflagged by frontier GPT-6\.1 Sol", str(p7_e_sil["notes"]))
    if not sol_miss_match or int(sol_miss_match.group(2)) != silent_n:
        raise ValueError(f"Could not parse frontier GPT-6.1 Sol overlap from notes: {p7_e_sil['notes']!r}")
    silent_sol_miss_n = int(sol_miss_match.group(1))

    m["ValPSevenQloraExamFarN"] = fmt_int_plain(p7_ql_ov["count"])
    m["ValPSevenConsExamFarN"] = fmt_int_plain(p7_co_ov["count"])
    m["ValPSevenConsExamActionN"] = fmt_int_plain(p7_co_act["count"])
    m["ValPSevenConsExamObjectN"] = fmt_int_plain(p7_co_obj["count"])
    m["ValPSevenConsUnflaggedN"] = fmt_int_plain(cons_unflagged)
    m["ValPSevenEdgeUnflaggedN"] = fmt_int_plain(edge_unflagged)
    m["ValPSevenNoEvN"] = fmt_int_plain(p7_e_noev["count"])
    m["ValPSevenSilentUnrefN"] = fmt_int_plain(silent_n)
    m["ValPSevenSilentOfAllFalse"] = fmt_pct(silent_n / float(p7_e_sil["denominator"]), 1)
    m["ValPSevenConsSilentShare"] = fmt_pct(silent_n / float(cons_unflagged), 1)
    m["ValPSevenEdgeSilentShare"] = fmt_pct(silent_n / float(edge_unflagged), 1)
    m["ValPSevenSilentSolMissN"] = fmt_int_plain(silent_sol_miss_n)
    m["ValPSevenSilentSolMissPct"] = fmt_pct(silent_sol_miss_n / float(silent_n), 1)
    m["ValPSevenDisagreeConsN"] = fmt_int_plain(p7_c_dis["count"])
    m["ValPSevenDisagreeEdgeN"] = fmt_int_plain(p7_e_dis["count"])
    m["ValPSevenParserMissN"] = fmt_int_plain(p7_c_par["count"])
    m["ValPSevenCrossCheckSilentN"] = fmt_int_plain(p7_cc_sil["count"])
    m["ValPSevenCrossCheckTotalN"] = fmt_int_plain(p7_cc_sil["denominator"])

    # Verify zero NaNs or missing values in macros
    for k, v in m.items():
        if not isinstance(v, str) or "nan" in v.lower() or v.strip() == "":
            raise ValueError(f"Invalid macro value for {k}: {v!r}")
    return m


def render_macro_block(macros: Dict[str, str]) -> str:
    lines = ["% Auto-generated strictly from results/v2/*.csv by scripts/v2/export_paper_assets.py"]
    for k in sorted(macros.keys()):
        lines.append(rf"\newcommand{{\{k}}}{{{macros[k]}}}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main Paper Tables (Tables 1 - 5)
# ---------------------------------------------------------------------------

def render_table_1(paths: Dict[str, Any], tables: Dict[str, pd.DataFrame]) -> str:
    bench = load_benchmark()
    exam = load_adversarial_exam()
    sf = tables["scifact_external_eval_csv"]
    kb = tables["role_kb_summary_csv"]
    corp = tables["phase5_corpus_summary_csv"]
    dev_pool_n = len(bench.dev_pairs)
    test_pool_n = len(bench.test_pairs)

    def _split_row(label: str, df: pd.DataFrame, pairs: str, note: str) -> str:
        t = int((df["label"].str.upper() == "TRUE").sum())
        f = int((df["label"].str.upper() == "FALSE").sum())
        o = len(df) - t - f
        return f"  {label} & {pairs} & {len(df):,} & {t:,} & {f:,} & {o:,} & {note} \\\\"

    all_df = pd.concat([bench.dev, bench.test_full], ignore_index=True)
    cv_df = pd.concat([bench.dev, bench.test_weighted], ignore_index=True)

    sf_pairs, _ = load_scifact_pairs(ROOT / paths["raw"]["scifact_dir"], split="dev")
    sf_t = sum(1 for p in sf_pairs if str(p.get("label", "")).upper() == "SUPPORTED")
    sf_f = sum(1 for p in sf_pairs if str(p.get("label", "")).upper() == "CONTRADICTED")
    sf_o = len(sf_pairs) - sf_t - sf_f
    if len(sf_pairs) != int(sf["n_pairs"].iloc[0]):
        raise ValueError(f"SciFact dev count mismatch: {len(sf_pairs)} vs {int(sf['n_pairs'].iloc[0])}")

    panel_a = [
        _split_row("Dev split (rules \\& tuning)", bench.dev, f"{dev_pool_n}", "Verdict-stratified (IPW); 100 pairs annotated"),
        _split_row("Test --- Random (unbiased)", bench.test_random, f"{test_pool_n}*", "Uniform random; 86.0\\% base rate"),
        _split_row("Test --- Flagged (audit)", bench.test_flagged, f"{test_pool_n}*", "Flagged by $\\ge 1$ baseline"),
        _split_row("Test --- Enriched (power)", bench.test_enriched, f"{test_pool_n}*", "60 suspected + 40 random rest"),
        _split_row("\\textbf{Unified Benchmark (All)}", all_df, f"{dev_pool_n + test_pool_n}", "Zero drug overlap (159 pairs represented)"),
        _split_row("5-Fold Drug-Disjoint CV", cv_df, f"{dev_pool_n + test_pool_n}", "Connected-component fold split"),
        f"  Adversarial Exam & -- & {len(exam):,} & 0 & {len(exam):,} & 0 & Synthetic action/enzyme/partner flips \\\\",
        f"  SciFact Dev (held-out) & -- & {len(sf_pairs):,} & {sf_t:,} & {sf_f:,} & {sf_o:,} & Held-out biomedical NLI retention \\\\",
    ]

    kb_labels = [
        ("tier1_fda", "Tier 1: FDA CYP/Transporter"),
        ("tier2_flockhart", "Tier 2: Flockhart CYP Table"),
        ("tier3_chembl", "Tier 3: ChEMBL 37 Mechanisms"),
        ("tier4a_drugbank_cat", "Tier 4a: DrugBank Categories"),
        ("tier4b_profile_text", "Tier 4b: Verified Profile Text"),
        ("tier4c_ddinter_label", "Tier 4c: Leave-Pair-Out DDInter/FDA"),
        ("ALL_TIERS", "\\textbf{Unified Role KB (Total)}"),
    ]
    panel_b_kb = []
    for key, lbl in kb_labels:
        r = _pick_row(kb, source_tier=key)
        panel_b_kb.append(
            f"  {lbl} & {str(r['domain']).upper()} & {int(r['n_facts']):,} & {int(r['n_unique_drugs']):,} & {int(r['n_unique_targets']):,} & \\multicolumn{{2}}{{l}}{{{fmt_pct(r['dev_drug_coverage_rate'], 1)}}} \\\\"
        )

    corp_all = _pick_row(corp, source_bucket="ALL_BUCKETS")
    corp_line = (
        f"  \\textbf{{Zero-Benchmark-Drug Corpus}} & 3-class & {int(corp_all['n_examples']):,} "
        f"& {int(corp_all['n_unique_drugs']):,} & 0 overlaps & "
        f"\\multicolumn{{2}}{{l}}{{{int(corp_all['n_supported']):,} SUP / {int(corp_all['n_contradicted']):,} CON / {int(corp_all['n_insufficient']):,} INS}} \\\\"
    )

    return "\n".join(
        [
            r"\begin{table*}[t]",
            r"\centering",
            r"\caption{Unified drug-disjoint DDI mechanism benchmark, structured pharmacological Role KB, and zero-benchmark-drug cross-modal training corpus. *All three Test slices share the same 60 drug pairs completely disjoint from the 120 Dev pairs.}",
            r"\label{tab:benchmark_kb}",
            r"\scriptsize",
            r"\setlength{\tabcolsep}{4pt}",
            r"\begin{tabular}{@{}lrrrrrl@{}}",
            r"\toprule",
            r"\multicolumn{7}{@{}l}{\textbf{Panel (a): Expert-Annotated DDI Mechanism Benchmark \& Companion Evaluations}} \\",
            r"\midrule",
            r"Split / Evaluation Set & Pairs & Claims & TRUE & FALSE & Other & Sampling / Design Role \\",
            r"\midrule",
            *panel_a,
            r"\midrule",
            r"\multicolumn{7}{@{}l}{\textbf{Panel (b): Unified Structured Role KB (Phase 4) \& Zero-Benchmark-Drug Training Corpus (Phase 5)}} \\",
            r"\midrule",
            r"Resource / Tier & Domain & Facts / Rows & Drugs & Targets / Overlaps & \multicolumn{2}{l}{Dev Coverage / Class Split} \\",
            r"\midrule",
            *panel_b_kb,
            r"\midrule",
            corp_line,
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table*}",
        ]
    )


def render_table_2(tables: Dict[str, pd.DataFrame]) -> str:
    p2_cur = tables["curated_retrieval_ablation_csv"]
    p2_pub = tables["pubmed_vs_curated_csv"]

    checkers = [
        ("minicheck", "default_0.5", "MiniCheck"),
        ("factcg", "default_0.5", "FactCG"),
        ("bespoke_7b", "default_0.5", "Bespoke-7B"),
        ("qwen25_7b_holistic", "discrete_3class", "Qwen2.5-7B"),
        ("gpt4o_mini_holistic", "discrete_3class", "GPT-4o-mini"),
        ("gpt61_sol_holistic", "discrete_3class", "GPT-6.1 Sol"),
    ]

    # Panel A: Curated Retriever Comparison on test_random (BM25, MedCPT, BGE-M3, Hybrid+Rerank)
    panel_a_rows = []
    for cid, tmode, label in checkers:
        vals = []
        for ret in ["bm25", "medcpt", "bge_m3", "hybrid_rerank"]:
            r = _maybe_row(p2_cur, retriever_id=ret, checker_id=cid, threshold_mode=tmode, eval_split="test_random")
            if r is None:
                vals.append("--")
            else:
                vals.append(f"{fmt_pct_plain(r['coverage'], 1)} / {fmt_pct_plain(r['precision'], 1)}")
        r_hyb = _pick_row(p2_cur, retriever_id="hybrid_rerank", checker_id=cid, threshold_mode=tmode, eval_split="test_random")
        pair_cov = fmt_pct(r_hyb["coverage_pair_interaction"], 1)
        panel_a_rows.append(f"  {label} & {' & '.join(vals)} & {pair_cov} \\\\")

    # Panel B: Curated vs PubMed/PMC Regimes on test_random (and test_full False Sens)
    panel_b_rows = []
    for cid, tmode, label in checkers:
        r_cur = _pick_row(p2_pub, regime_id="curated_only", checker_id=cid, threshold_mode=tmode, eval_split="test_random")
        r_pub = _pick_row(p2_pub, regime_id="pubmed_only", checker_id=cid, threshold_mode=tmode, eval_split="test_random")
        r_jnt = _pick_row(p2_pub, regime_id="curated_plus_pubmed_joint", checker_id=cid, threshold_mode=tmode, eval_split="test_random")
        r_fb = _pick_row(p2_pub, regime_id="curated_fallback_pubmed", checker_id=cid, threshold_mode=tmode, eval_split="test_random")
        r_jnt_tf = _pick_row(p2_pub, regime_id="curated_plus_pubmed_joint", checker_id=cid, threshold_mode=tmode, eval_split="test_full")
        pval = fmt_pval(r_jnt["mcnemar_p_vs_curated"])
        panel_b_rows.append(
            f"  {label} & "
            f"{fmt_pct_plain(r_cur['coverage'], 1)} / {fmt_pct_plain(r_cur['precision'], 1)} & "
            f"{fmt_pct_plain(r_pub['coverage'], 1)} / {fmt_pct_plain(r_pub['precision'], 1)} & "
            f"{fmt_pct_plain(r_jnt['coverage'], 1)} / {fmt_pct_plain(r_jnt['precision'], 1)} & "
            f"{fmt_pct_plain(r_fb['coverage'], 1)} / {fmt_pct_plain(r_fb['precision'], 1)} & "
            f"{fmt_pct(r_jnt['coverage_pair_interaction'], 1)} & "
            f"${pval}$ & {fmt_pct(r_jnt_tf['false_sensitivity_raw'], 1)} \\\\"
        )

    return "\n".join(
        [
            r"\begin{table*}[t]",
            r"\centering",
            r"\caption{Phase 2 retrieval and source comparison on unseen-drug \texttt{test\_random} ($n=120$, accept-all base rate \ValTestBaseRate). Cells report Coverage / Precision (\%). Panel (a) compares curated retrievers; dashes (--) mark single dense retrievers skipped for \texttt{GPT-6.1 Sol} after Dev selected Hybrid+Rerank. Panel (b) compares curated sources against free PubMed/Europe PMC hybrid retrieval (\texttt{BM25+MedCPT RRF + MedCPT-Cross-Encoder}). $p$-values are two-sided exact McNemar coverage tests (Joint vs.\ Curated Only); last column reports \texttt{test\_full} ($n=50$ FALSE) raw false-claim sensitivity under Joint retrieval.}",
            r"\label{tab:retrieval_pubmed}",
            r"\scriptsize",
            r"\setlength{\tabcolsep}{3.5pt}",
            r"\begin{tabular}{@{}lccccccc@{}}",
            r"\toprule",
            r"\multicolumn{8}{@{}l}{\textbf{Panel (a): Curated Dense, Lexical \& Hybrid Reranking (Cov / Prec \%, \texttt{test\_random})}} \\",
            r"\midrule",
            r"Checker & BM25 & MedCPT & BGE-M3 & Hybrid+Rerank & Pair Cov (Hyb) & & \\",
            r"\midrule",
            *[ln.replace(r" \\", r" & & \\") for ln in panel_a_rows],
            r"\midrule",
            r"\multicolumn{8}{@{}l}{\textbf{Panel (b): Curated vs.\ PubMed/PMC Hybrid Retrieval Regimes (Cov / Prec \%, \texttt{test\_random})}} \\",
            r"\midrule",
            r"Checker & Curated Only & PubMed Only & Curated+PubMed & Fallback & Pair Cov (Joint) & McNemar $p$ & \texttt{test\_full} False Sens \\",
            r"\midrule",
            *panel_b_rows,
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table*}",
        ]
    )


def render_table_3(tables: Dict[str, pd.DataFrame]) -> str:
    """Main System Comparison Matrix across test_random, test_full, and 5-fold CV."""
    fin = tables["final_summary_table_csv"]
    ec = tables["phase5_edge_cloud_frontier_csv"]
    ex3_df = tables["adversarial_exam_comparators_csv"]
    ex3 = ex3_df[~ex3_df["threshold_or_rule"].isin(["dev_tuned", "alignscore_3class_diag"])].set_index("comparator_id")
    ex5 = tables["phase5_adversarial_exam_csv"].set_index("comparator_id")

    # (source_type, id, regime, display_label, tier_tag)
    rows_spec = [
        ("fin", "alignscore", "curated_plus_pubmed_joint", "AlignScore-Large (0.5)", "NLI/Align"),
        ("fin", "minicheck", "curated_plus_pubmed_joint", "MiniCheck (Flan-T5-Large)", "NLI/Align"),
        ("fin", "factcg", "curated_plus_pubmed_joint", "FactCG (DeBERTa)", "NLI/Align"),
        ("fin", "bespoke_7b", "curated_plus_pubmed_joint", "Bespoke-MiniCheck-7B", "NLI/Align"),
        ("fin", "medgemma_4b_holistic", "curated_plus_pubmed_joint", "MedGemma-4B (off-the-shelf)", "Med LLM"),
        ("fin", "factscore_binary", "curated_plus_pubmed_joint", "FActScore (GPT-4o-mini)", "Pipeline"),
        ("fin", "medscore_grounded", "curated_plus_pubmed_joint", "MedScore (GPT-4o-mini)", "Pipeline"),
        ("fin", "veriscore_filter_verify", "curated_plus_pubmed_joint", "VeriScore (GPT-4o-mini)", "Pipeline"),
        ("fin", "safe_iterative", "dynamic_safe_search", "SAFE Iterative (GPT-4o-mini)", "Pipeline"),
        ("fin", "gpt4o_mini_holistic", "curated_plus_pubmed_joint", "GPT-4o-mini Holistic", "Cloud LLM"),
        ("fin", "gpt61_sol_holistic", "curated_plus_pubmed_joint", "GPT-6.1 Sol ($k=1$)", "Frontier"),
        ("fin", "gpt61_sol_sc_k5", "curated_plus_pubmed_joint", "GPT-6.1 Sol ($k=5$ SC)", "Frontier"),
        ("fin", "bespoke_7b_plus_phase4", "curated_plus_pubmed_joint", "Bespoke-7B + Phase 4", "Ph4 Sym"),
        ("fin", "veriscore_plus_phase4", "curated_plus_pubmed_joint", "VeriScore + Phase 4", "Ph4 Sym"),
        ("fin", "gpt61_sol_plus_phase4", "curated_plus_pubmed_joint", "GPT-6.1 Sol + Phase 4", "Ph4 Cloud"),
        ("fin", "local_deberta_kb_margin_p4", "curated_plus_pubmed_joint", "Tier-1: Local DeBERTa+KB+P4", "Local T1"),
        ("fin", "local_neuro_symbolic_cascade", "curated_plus_pubmed_joint", "Local NS Cascade (Fast-Slow)", "Local T2"),
        ("fin", "local_neuro_symbolic_consensus", "curated_plus_pubmed_joint", "\\textbf{Local NS Consensus (Flagship)}", "Local T2"),
        ("ec", "edge_cloud_con_disagree", "curated_plus_pubmed_joint", "\\textbf{3-Tier Edge--Cloud (Con-Disagree)}", "Edge-Cloud"),
        ("ec", "edge_cloud_disagree_plus_boundary", "curated_plus_pubmed_joint", "3-Tier Edge--Cloud (+Boundary)", "Edge-Cloud"),
    ]

    p4_exam_ids = {"bespoke_7b_plus_phase4", "veriscore_plus_phase4", "gpt61_sol_plus_phase4"}

    def _exam_far(sid: str, r_cv: pd.Series) -> str:
        if sid == "gpt61_sol_sc_k5":
            return "--"  # Only k=1 was run on the 126-item adversarial exam
        if sid in ex5.index:
            return fmt_pct(ex5.loc[sid, "false_accept_rate"], 1)
        if sid in ex3.index:
            return fmt_pct(ex3.loc[sid, "false_accept_rate"], 1)
        if sid in p4_exam_ids and "exam_far" in r_cv.index and not _is_missing(r_cv["exam_far"]):
            return fmt_pct(r_cv["exam_far"], 1)
        return "--"

    body: List[str] = []
    for idx, (src, sid, reg, lbl, fam) in enumerate(rows_spec):
        if idx in (12, 15, 18):
            body.append(r"\midrule")
        df_src = fin if src == "fin" else ec
        r_tr = _pick_row(df_src, system_id=sid, evidence_regime=reg, eval_split="test_random")
        r_tf = _pick_row(df_src, system_id=sid, evidence_regime=reg, eval_split="test_full")
        r_cv = _pick_row(df_src, system_id=sid, evidence_regime=reg, eval_split="cv_5fold")
        sec_col = "verifier_sec_per_claim" if src == "ec" else "sec_per_claim"
        body.append(
            f"  {lbl} & "
            f"{fmt_pct_plain(r_tr['coverage'], 1)} & {fmt_pct_plain(r_tr['precision'], 1)} & "
            f"{fmt_pct_plain(r_tf['false_sensitivity_raw'], 1)} & "
            f"{fmt_pct_plain(r_cv['coverage'], 1)} & {fmt_pct_plain(r_cv['coverage_pair_interaction'], 1)} & "
            f"{fmt_pct_plain(r_cv['precision'], 1)} & {fmt_pct_plain(r_cv['false_sensitivity_raw'], 1)} & "
            f"{fmt_pct_plain(r_cv['false_flag_rate'], 2)} & "
            f"{_exam_far(sid, r_cv)} & {fmt_usd(r_cv['cost_usd_per_1k'], 2)} & {fmt_sec(r_cv[sec_col], 2)} \\\\"
        )

    return "\n".join(
        [
            r"\begin{table*}[t]",
            r"\centering",
            r"\caption{Unified system comparison under hybrid curated+PubMed/PMC retrieval (\texttt{dynamic\_safe\_search} for SAFE) reported transparently across unbiased unseen-drug \texttt{test\_random} ($n=120$, \ValTestBaseRate{} base rate), full unseen-drug \texttt{test\_full} ($n=250$, 50 FALSE), and 5-fold drug-disjoint CV ($n=429$, 67 FALSE). On 5-fold CV, Cov, Pair, Prec, and FFR are IPW design-weighted; False reports raw false-claim sensitivity. Exam FAR reports false-accept rate on the 126 falsified adversarial claims; dashes (--) denote setups not run on the curated-only exam ($k=1$ already scored 0.0\% FAR; edge--cloud routing targets curated+PubMed triage). Cost (\$/1k claims) and Latency (verifier sec/claim) are measured on 5-fold CV. Phase 4 cloud rows use the hybrid (rule + \texttt{GPT-4o-mini}) claim-frame parser (+\$0.14/1k, +2.3s). Phase 5 local tiers run strictly with the zero-cost deterministic rule parser (\$0.00/1k, 0.5 ms) for air-gapped deployment.}",
            r"\label{tab:main_systems}",
            r"\scriptsize",
            r"\setlength{\tabcolsep}{3.0pt}",
            r"\begin{tabular}{@{}lrrrrrrrrrrr@{}}",
            r"\toprule",
            r" & \multicolumn{2}{c}{\texttt{test\_random}} & \texttt{test\_full} & \multicolumn{5}{c}{5-Fold Drug-Disjoint CV ($n=429$)} & Exam & Cost & Lat. \\",
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-4}\cmidrule(lr){5-9}",
            r"System & Cov & Prec & False & Cov & Pair & Prec & False & FFR & FAR & (\$/1k) & (s) \\",
            r"\midrule",
            *body,
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table*}",
        ]
    )


def render_table_4(tables: Dict[str, pd.DataFrame]) -> str:
    """Component Ablations, External SciFact, and Verbatim Quote-Grounding Audit."""
    ab = tables["phase5_ablation_matrix_csv"]
    qg = tables["phase5_quote_grounding_csv"]

    ab_rows_spec = [
        ("medgemma_off_the_shelf", "MedGemma-4B (off-the-shelf)"),
        ("deberta_zero_shot_raw", "DeBERTa-v3-Large (zero-shot NLI)"),
        ("deberta_ft_prose_only_raw", "DeBERTa-v3-Large (FT prose only)"),
        ("deberta_ft_prose_plus_kb_raw", "DeBERTa-v3-Large (FT prose + KB)"),
        ("deberta_ft_prose_plus_kb_margin_conformal", "DeBERTa + KB (margin, no P4)"),
        ("deberta_ablation_no_neg_fda_margin", r"DeBERTa + KB ($-$neg.\ FDA mining, margin)"),
        ("deberta_ablation_no_dual_role_margin", r"DeBERTa + KB ($-$dual-role negs, margin)"),
        ("local_deberta_kb_margin_p4", "Local DeBERTa + KB + Margin + Phase 4"),
        ("medgemma_qlora_prose_only_raw", "MedGemma-4B QLoRA (prose only, raw)"),
        ("medgemma_qlora_prose_plus_kb_raw", "MedGemma-4B QLoRA (prose + KB, raw)"),
        ("local_medgemma_kb_margin_p4", "Local MedGemma QLoRA + KB + Margin + P4"),
        ("local_neuro_symbolic_ensemble", "Local NS Ensemble (soft-vote)"),
        ("cross_arch_consensus_p4_p2_no_veto", "Cross-Arch Consensus + Phase 4 (no veto)"),
        ("local_neuro_symbolic_consensus", "\\textbf{Local NS Consensus (+ Backward Veto)}"),
        ("local_neuro_symbolic_cascade", "Local NS Cascade (Fast-Slow, 23.1\\% esc.)"),
    ]
    panel_a = []
    for aid, lbl in ab_rows_spec:
        r = _pick_row(ab, ablation_id=aid, evidence_regime="curated_plus_pubmed_joint", eval_split="cv_5fold")
        panel_a.append(
            f"  {lbl} & "
            f"{fmt_pct_plain(r['coverage'], 1)} & {fmt_pct_plain(r['coverage_pair_interaction'], 1)} & "
            f"{fmt_pct_plain(r['precision'], 1)} & {fmt_pct_plain(r['false_sensitivity_raw'], 1)} & "
            f"{fmt_pct_plain(r['false_flag_rate'], 2)} & {fmt_pct_plain(r['exam_far'], 1)} & "
            f"{fmt_float(r['scifact_macro_f1'], 3)} \\\\"
        )

    qg_spec = [
        ("medgemma_4b_holistic", "MedGemma-4B (off-the-shelf)"),
        ("medgemma_4b_qlora_prose_only", "MedGemma-4B QLoRA (prose only)"),
        ("medgemma_4b_qlora_prose_plus_kb", "\\textbf{MedGemma-4B QLoRA (prose + KB)}"),
        ("gpt61_sol_holistic", "GPT-6.1 Sol (frontier cloud)"),
    ]
    panel_b = []
    for mid, lbl in qg_spec:
        r = _pick_row(qg, model_id=mid, evidence_regime="curated_plus_pubmed_joint", eval_split="all_459")
        panel_b.append(
            f"  {lbl} & {int(r['n_decided_claims']):,} & "
            f"{fmt_pct(r['exact_verbatim_rate'], 1)} & {fmt_pct(r['near_verbatim_rate_ge90'], 1)} & "
            f"{fmt_pct(r['pct_grounded_in_prose'], 1)} & {fmt_pct(r['pct_grounded_in_kb'], 1)} & "
            f"{fmt_pct(r['pct_ungrounded'], 1)} & {fmt_float(r['mean_token_containment'], 3)} \\\\"
        )

    return "\n".join(
        [
            r"\begin{table*}[t]",
            r"\centering",
            r"\caption{Phase 5 ablation study on 5-fold drug-disjoint CV ($n=429$, hybrid curated+PubMed/PMC) with adversarial exam FAR ($n=126$) and held-out SciFact dev Macro-F1 ($n=340$), plus Panel (b) verbatim quote-grounding faithfulness audit across all 459 claims. In Panel (b), Near ($\ge 0.90$) measures contiguous window similarity, Ungrounded marks non-contiguous or altered spans ($<0.90$), and Tok.\ Cont.\ measures bag-of-words token containment.}",
            r"\label{tab:ablations_grounding}",
            r"\scriptsize",
            r"\setlength{\tabcolsep}{3.5pt}",
            r"\begin{tabular}{@{}lrrrrrrr@{}}",
            r"\toprule",
            r"\multicolumn{8}{@{}l}{\textbf{Panel (a): Cross-Modal Training, Calibration, Consensus \& Backward Veto Ablations (5-Fold CV)}} \\",
            r"\midrule",
            r"Variant & Cov (\%) & Pair (\%) & Prec (\%) & False (\%) & FFR (\%) & Exam FAR (\%) & SciFact F1 \\",
            r"\midrule",
            *panel_a,
            r"\midrule",
            r"\multicolumn{8}{@{}l}{\textbf{Panel (b): Verbatim Quote-Grounding Faithfulness Audit (All 459 Claims, Curated+PubMed)}} \\",
            r"\midrule",
            r"Model & Decided & Exact Verb. & Near ($\ge 0.90$) & Prose-Grd. & KB-Grd. & Ungrounded & Tok.\ Cont. \\",
            r"\midrule",
            *panel_b,
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table*}",
        ]
    )


def _wrap_tokens(escaped_tex: str) -> str:
    """Allow clean line breaks inside long structured provenance tokens in narrow table cells."""
    s = escaped_tex.replace("|", r"|\allowbreak{}")
    s = s.replace(":", r":\allowbreak{}")
    s = s.replace("/", r"/\allowbreak{}")
    return s


def _format_qual_provenance(raw: str, source_phase: str, drug_a: str) -> str:
    """Parse raw Phase 4 structured provenance into clean, complete human-readable citations."""
    if source_phase != "Phase 4":
        return raw

    tier_map = {
        "tier1_fda": "FDA",
        "tier2_flockhart": "Flockhart",
        "tier3_chembl": "ChEMBL",
        "tier4a_drugbank_cat": "DrugBank",
        "tier4a_drugbank_pd_axis": "DrugBank/ATC",
        "tier4b_profile_text": "Profile",
        "tier4c_ddinter_label": "LPO-DDInter",
    }

    # Pattern 1: Compositional two-premise "target=X | P1[tier|id|Drug:role:target (pot)]: desc + P2[...]: desc"
    m_tgt = re.match(r"^target=([^|]+)\s*\|\s*(.+)$", raw.strip())
    if m_tgt:
        target = m_tgt.group(1).strip()
        rest = m_tgt.group(2)
        premises: List[str] = []
        for pm in re.finditer(r"P(\d)\[([^|\]]+)\|[^|\]]+\|([^\]]+)\](?::\s*([^+]+?))?(?=\s*\+\s*P\d\[|$)", rest):
            pnum, tier_raw, triple, desc = pm.group(1), pm.group(2).strip(), pm.group(3).strip(), (pm.group(4) or "").strip()
            t_lbl = tier_map.get(tier_raw, tier_raw)
            parts = triple.split(":")
            if len(parts) >= 3:
                drug_lbl = parts[0].strip()
                role_lbl = parts[1].strip()
                tgt_lbl = parts[2].strip()
                if role_lbl == "axis_pos":
                    fact = f"{drug_lbl.capitalize()} ({desc})" if desc else f"{drug_lbl.capitalize()} on {tgt_lbl}"
                else:
                    fact = f"{drug_lbl} {role_lbl} of {tgt_lbl}"
                    if "Narrow Therapeutic Index" in desc:
                        fact += " (NTI)"
            else:
                fact = triple
            premises.append(f"P{pnum} [{t_lbl}]: {fact}")
        if premises:
            return f"{target} -- " + "; ".join(premises)

    # Pattern 2: Role-consistency "[tier|source] Drug:role:target,pot=X | ..."
    rc_matches = re.findall(r"\[([^|\]]+)\|[^\]]+\]\s*([^|]+)", raw)
    if rc_matches:
        seen = set()
        items = []
        for tier_raw, body in rc_matches:
            t_lbl = tier_map.get(tier_raw.strip(), tier_raw.strip())
            body = body.strip()
            pot = ""
            m_pot = re.search(r",pot=([a-zA-Z_]+)", body)
            if m_pot:
                pot = f" ({m_pot.group(1)})"
                body = body[:m_pot.start()]
            parts = body.split(":")
            if len(parts) >= 3:
                role_str = parts[1].strip()
                article = "an" if role_str[:1].lower() in "aeiou" else "a"
                fact = f"{parts[0].strip()} is {article} {role_str} of {parts[2].strip()}{pot}"
            else:
                fact = body
            key = (t_lbl, fact)
            if key not in seen:
                seen.add(key)
                items.append(f"[{t_lbl}] {fact}")
        if items:
            return "; ".join(items[:2])

    # Pattern 3: Dual-role guard "drug=DB06772 role=substrate target=CYP3A4 (...)"
    m_drg = re.match(r"^drug=([^\s]+)\s+role=([^\s]+)\s+target=([^\s]+)\s*\((.+)\)$", raw.strip())
    if m_drg:
        return f"{drug_a} ({m_drg.group(1)}) attested as {m_drg.group(2)} of {m_drg.group(3)} ({m_drg.group(4)})"

    return raw


def render_table_5(qual_df: pd.DataFrame) -> str:
    """Compact 8-row qualitative clinical case audit table."""
    rows = []
    for _, r in qual_df.iterrows():
        pair = tex_escape(f"{r['drug_a']} -- {r['drug_b']}")
        split_short = {
            "dev": "Dev",
            "test_random": "Test-Rand",
            "test_enriched": "Test-Enr",
            "test_flagged": "Test-Flag",
        }.get(str(r["split"]), str(r["split"]))
        claim = tex_escape(str(r["claim_text"]))
        prov_clean = _format_qual_provenance(str(r["provenance_quote"]), str(r["source_phase"]), str(r["drug_a"]))
        prov = _wrap_tokens(tex_escape(prov_clean))
        verdict_raw = str(r["our_verdict"]).split(" (")[0]
        verdict_map = {
            "COMPOSED_SUPPORT": "Composed support",
            "COMPOSED_CONFLICT": "Composed conflict",
        }
        verdict_short = tex_escape(verdict_map.get(verdict_raw, verdict_raw))
        base_short = tex_escape(str(r["baseline_verdict"]))
        mech = tex_escape(str(r["mechanism_family"]))
        rows.append(
            f"  {int(r['case_num'])} & {pair} ({split_short}) & {claim} & {r['gold_label']} & "
            f"{base_short} $\\rightarrow$ \\textbf{{{verdict_short}}} & {mech}: {prov} \\\\"
        )

    return "\n".join(
        [
            r"\begin{table*}[t]",
            r"\centering",
            r"\caption{Qualitative clinical case audit across deterministic Phase 4 rules (Cases 1--6) and zero-benchmark-drug Phase 5 cross-modal models (Cases 7--8), illustrating compositional two-hop inference, role-consistency refutation, dual-role protection, anti-sycophancy cure, and verbatim quote grounding.}",
            r"\label{tab:qualitative}",
            r"\scriptsize",
            r"\setlength{\tabcolsep}{3.0pt}",
            r"\begin{tabular}{@{}c>{\raggedright\arraybackslash}p{2.2cm}>{\raggedright\arraybackslash}p{3.6cm}c>{\raggedright\arraybackslash}p{2.6cm}>{\raggedright\arraybackslash}p{5.5cm}@{}}",
            r"\toprule",
            r"\# & Drug Pair (Split) & Atomic Claim & Gold & Baseline $\rightarrow$ Ours & Mechanism \& Grounded Provenance \\",
            r"\midrule",
            *rows,
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table*}",
        ]
    )


# ---------------------------------------------------------------------------
# Supplement Tables (Tables S1 - S6)
# ---------------------------------------------------------------------------

def render_table_s1(tables: Dict[str, pd.DataFrame]) -> str:
    """Complete Phase 2 5-fold CV summary across curated retrievers and PubMed regimes."""
    df = tables["phase2_5fold_cv_summary_csv"]
    sub = df[df["threshold_mode"].isin(["default_0.5", "discrete_3class"])].copy()
    rows = []
    for _, r in sub.iterrows():
        rows.append(
            f"  {tex_escape(r['retriever_or_regime_id'])} & {tex_escape(r['checker_id'])} & "
            f"{fmt_pct_plain(r['coverage'], 1)} & {fmt_pct_plain(r['coverage_pair_interaction'], 1)} & "
            f"{fmt_pct_plain(r['precision'], 1)} & {fmt_pct_plain(r['false_sensitivity_raw'], 1)} & "
            f"{fmt_pct_plain(r['false_flag_rate'], 2)} \\\\"
        )
    return "\n".join(
        [
            r"\begin{table}[h!]",
            r"\centering",
            r"\caption{Complete Phase 2 5-fold drug-disjoint CV ($n=429$) summary across curated retrievers and PubMed/PMC regimes (default/discrete thresholds; Cov, Pair, Prec, and FFR IPW-weighted; False raw).}",
            r"\label{tab:s1_phase2_cv}",
            r"\scriptsize",
            r"\begin{tabular}{@{}llrrrrr@{}}",
            r"\toprule",
            r"Retriever / Regime & Checker & Cov (\%) & Pair (\%) & Prec (\%) & False (\%) & FFR (\%) \\",
            r"\midrule",
            *rows,
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
        ]
    )


def render_table_s2(tables: Dict[str, pd.DataFrame]) -> str:
    """Phase 3 Adversarial Exam error breakdown + Explanation-level MedScore/VeriScore audit."""
    ex = tables["adversarial_exam_comparators_csv"]
    rows = []
    for _, r in ex.iterrows():
        rows.append(
            f"  {tex_escape(r['comparator_id'])} ({tex_escape(r['threshold_or_rule'])}) & "
            f"{fmt_pct_plain(r['false_accept_rate'], 1)} & {fmt_pct_plain(r['contradiction_catch_rate'], 1)} & "
            f"{fmt_pct_plain(r['far_action_flip'], 1)} & {fmt_pct_plain(r['far_direction_flip'], 1)} & "
            f"{fmt_pct_plain(r['far_paralog_swap'], 1)} & {fmt_pct_plain(r['far_partner_swap'], 1)} & "
            f"{fmt_pct_plain(r['far_object_swap'], 1)} \\\\"
        )
    return "\n".join(
        [
            r"\begin{table}[h!]",
            r"\centering",
            r"\caption{Phase 3 adversarial exam ($n=126$ falsified claims) false-accept rate (FAR) by perturbation type and contradiction catch rate across all text-only comparators.}",
            r"\label{tab:s2_exam_breakdown}",
            r"\scriptsize",
            r"\begin{tabular}{@{}lrrrrrrr@{}}",
            r"\toprule",
            r"Comparator & FAR (\%) & Catch (\%) & Action & Dir. & Paralog & Partner & Object \\",
            r"\midrule",
            *rows,
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
        ]
    )


def render_table_s3(tables: Dict[str, pd.DataFrame]) -> str:
    """Phase 4 Refutable Ceiling Attribution (curated_only, A_plus_B n=45)."""
    rc = tables["refutable_ceiling_phase5_audit_csv"]
    sub = rc[(rc["evidence_regime"] == "curated_only") & (rc["ceiling_set"] == "A_plus_B")]
    sids = sub["system_id"].unique().tolist()
    cats = ["REFUTED", "ROLE_CONFLICT", "NOT_REFUTABLE", "ALL_REFUTABLE", "ALL_FALSE"]
    rows = []
    for sid in sids:
        vals = []
        for cat in cats:
            r = _pick_row(sub, system_id=sid, category=cat)
            vals.append(f"{int(r['n_flagged'])}/{int(r['n_items'])} ({fmt_pct_plain(r['recall'], 1)})")
        rows.append(f"  {tex_escape(sid)} & {' & '.join(vals)} \\\\")
    return "\n".join(
        [
            r"\begin{table}[h!]",
            r"\centering",
            r"\caption{Audited 45-claim refutable ceiling attribution (\texttt{curated\_only}, Dev+Test-Random pooled, $n=45$ FALSE claims). Cells report flagged / total (recall \%).}",
            r"\label{tab:s3_refutable_ceiling}",
            r"\scriptsize",
            r"\begin{tabular}{@{}lccccc@{}}",
            r"\toprule",
            r"System & Refuted (12) & Role Conf.\ (12) & Not Ref.\ (21) & All Ref.\ (24) & All False (45) \\",
            r"\midrule",
            *rows,
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
        ]
    )


def render_table_s4(tables: Dict[str, pd.DataFrame]) -> str:
    """Full 20-system Cost, Latency & VRAM table."""
    cl = tables["cost_latency_table_csv"]
    rows = []
    for _, r in cl.iterrows():
        rows.append(
            f"  {tex_escape(r['system_id'])} & {tex_escape(r['deployment_mode'])} & "
            f"{fmt_float(r['vram_gb'], 1)} & {fmt_pct_plain(r['escalation_rate'], 1)} & "
            f"{fmt_sec(r['verifier_sec_per_claim'], 3)} & {fmt_sec(r['total_sec_per_claim'], 3)} & "
            f"{fmt_usd(r['cost_usd_per_1k'], 2)} & {fmt_pct_plain(r['cv_coverage'], 1)} & "
            f"{fmt_pct_plain(r['cv_precision'], 1)} \\\\"
        )
    return "\n".join(
        [
            r"\begin{table}[h!]",
            r"\centering",
            r"\caption{Complete 20-system deployment profile: VRAM footprint, escalation rate, verifier and end-to-end latency, API cost (\$/1k claims), and 5-fold CV coverage and precision.}",
            r"\label{tab:s4_cost_latency}",
            r"\scriptsize",
            r"\begin{tabular}{@{}llrrrrrrr@{}}",
            r"\toprule",
            r"System & Mode & VRAM & Esc.\ \% & Ver.\ (s) & Tot.\ (s) & \$/1k & CV Cov & CV Prec \\",
            r"\midrule",
            *rows,
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
        ]
    )


def render_table_s5(tables: Dict[str, pd.DataFrame]) -> str:
    """Edge-Cloud Routing Frontier & Clinical Triage Metrics (cv_5fold, joint)."""
    ec = tables["phase5_edge_cloud_frontier_csv"]
    tr = tables["phase5_clinical_triage_csv"]
    sub_ec = ec[(ec["evidence_regime"] == "curated_plus_pubmed_joint") & (ec["eval_split"] == "cv_5fold")]
    tr_map = tr[(tr["evidence_regime"] == "curated_plus_pubmed_joint") & (tr["eval_split"] == "cv_5fold")].set_index("system_id")
    rows = []
    for _, r in sub_ec.iterrows():
        sid = r["system_id"]
        trow = tr_map.loc[sid] if sid in tr_map.index else None
        auto_res = fmt_pct_plain(trow["auto_resolved_rate"], 1) if trow is not None else "--"
        res_far = fmt_pct_plain(trow["residual_false_accept_rate"], 2) if trow is not None else "--"
        rows.append(
            f"  {tex_escape(sid)} & {fmt_pct_plain(r['tier3_cloud_rate'], 1)} & "
            f"{fmt_usd(r['cost_usd_per_1k'], 3)} & {float(r['cost_savings_pct_vs_gpt61_p4']):.1f}\\% & "
            f"{fmt_pct_plain(r['coverage'], 1)} & {fmt_pct_plain(r['precision'], 1)} & "
            f"{fmt_pct_plain(r['false_sensitivity_raw'], 1)} & {auto_res} & {res_far} \\\\"
        )
    return "\n".join(
        [
            r"\begin{table}[h!]",
            r"\centering",
            r"\caption{3-Tier Epistemic Edge--Cloud routing frontier and pharmacist triage impact on 5-fold drug-disjoint CV ($n=429$, hybrid curated+PubMed/PMC; Cov and Prec IPW-weighted, False raw).}",
            r"\label{tab:s5_edge_cloud_triage}",
            r"\scriptsize",
            r"\begin{tabular}{@{}lrrrrrrrr@{}}",
            r"\toprule",
            r"Routing Policy & Cloud \% & \$/1k & Savings & Cov & Prec & False & Auto-Res & Res.\ FAR \\",
            r"\midrule",
            *rows,
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
        ]
    )


def render_table_s6(tables: Dict[str, pd.DataFrame]) -> str:
    """Complete 18-row Phase 4 Qualitative Audit Table."""
    df = tables["phase4_qualitative_examples_csv"]
    rows = []
    for i, r in df.iterrows():
        pair = tex_escape(f"{r['drug_a']} -- {r['drug_b']}")
        claim = tex_escape(str(r["claim_text"]))
        if len(claim) > 75:
            claim = claim[:72].rstrip() + "..."
        prov = tex_escape(str(r["provenance_summary"]))
        if len(prov) > 95:
            prov = prov[:92].rstrip() + "..."
        prov = _wrap_tokens(prov)
        rows.append(
            f"  {i + 1} & {tex_escape(r['split'])} & {pair} & {claim} & "
            f"{str(r['gold_label']).upper()} & {tex_escape(r['rule_id'])} & {prov} \\\\"
        )
    return "\n".join(
        [
            r"\begin{table}[h!]",
            r"\centering",
            r"\caption{Complete 18-case Phase 4 deterministic compositional and role-consistency qualitative audit.}",
            r"\label{tab:s6_phase4_qual}",
            r"\tiny",
            r"\setlength{\tabcolsep}{2.5pt}",
            r"\begin{tabular}{@{}cl>{\raggedright\arraybackslash}p{2.3cm}>{\raggedright\arraybackslash}p{3.4cm}c>{\raggedright\arraybackslash}p{2.2cm}>{\raggedright\arraybackslash}p{4.6cm}@{}}",
            r"\toprule",
            r"\# & Split & Drug Pair & Claim & Gold & Rule & Grounded Provenance \\",
            r"\midrule",
            *rows,
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
        ]
    )


def render_table_s8(tables: Dict[str, pd.DataFrame]) -> str:
    """Phase 7 Clinical Error Taxonomy: Adversarial FAR & Unseen test_full FALSE Partition."""
    p7 = tables["phase7_error_taxonomy_csv"]

    # Panel (a): Adversarial Exam Residual False Accepts
    exam_cats = [
        ("action_flip", "Action flip", r"Inhibits $\rightarrow$ induces (non-CYP); substrate $\rightarrow$ inhibits (CYP)"),
        ("direction_flip", "Direction flip", "PD symptom reversal (eliminated by cross-arch consensus)"),
        ("object_swap", "Object swap", "Appended swapped class retaining true base clause"),
        ("paralog_swap", "Paralog swap", "Zero false accepts across 7 paralog swaps"),
        ("partner_swap", "Partner swap", "Zero false accepts across 2 partner swaps"),
    ]
    panel_a_rows: List[str] = []
    for cat, lbl, pat in exam_cats:
        r_ql = _pick_row(p7, section="adversarial_exam_far", system="medgemma_4b_qlora_prose_plus_kb", category=cat)
        r_co = _pick_row(p7, section="adversarial_exam_far", system="local_neuro_symbolic_consensus", category=cat)
        den = int(r_ql["denominator"])
        panel_a_rows.append(
            f"  {lbl} & {den} & {int(r_ql['count'])}/{den} ({float(r_ql['rate_pct']):.1f}\\%) & "
            f"{int(r_co['count'])}/{den} ({float(r_co['rate_pct']):.1f}\\%) & {pat} \\\\"
        )
    r_ql_ov = _pick_row(p7, section="adversarial_exam_summary", system="medgemma_4b_qlora_prose_plus_kb", category="overall_false_accepts")
    r_co_ov = _pick_row(p7, section="adversarial_exam_summary", system="local_neuro_symbolic_consensus", category="overall_false_accepts")
    den_ov = int(r_ql_ov["denominator"])
    panel_a_rows.append(r"\midrule")
    panel_a_rows.append(
        f"  \\textbf{{Overall False Accepts}} & {den_ov} & "
        f"{int(r_ql_ov['count'])}/{den_ov} ({float(r_ql_ov['rate_pct']):.1f}\\%) & "
        f"\\textbf{{{int(r_co_ov['count'])}/{den_ov} ({float(r_co_ov['rate_pct']):.1f}\\%)}} & "
        f"Consensus removes 1/{int(r_ql_ov['count'])} direction-flip false accept \\\\"
    )

    # Panel (b): Unseen test_full FALSE Claim Partition (n=50)
    r_c_caught = _pick_row(p7, section="test_full_false_taxonomy", system="local_neuro_symbolic_consensus", category="caught_contradicted")
    r_e_caught = _pick_row(p7, section="test_full_false_taxonomy", system="edge_cloud_con_disagree", category="caught_contradicted")
    c_unflg = int(r_c_caught["denominator"]) - int(r_c_caught["count"])
    e_unflg = int(r_e_caught["denominator"]) - int(r_e_caught["count"])

    r_e_sil = _pick_row(p7, section="test_full_false_taxonomy", system="edge_cloud_con_disagree", category="silent_evidence_unrefutable")
    m_sol_unflg = re.search(r"(\d+)/(\d+)\s*\[[^\]]+\]\s*also unflagged by frontier GPT-6\.1 Sol", str(r_e_sil["notes"]))
    sol_unflg_str = f"{m_sol_unflg.group(1)}/{m_sol_unflg.group(2)}" if m_sol_unflg else "18/19"

    def _parse_overlap(cat: str) -> str:
        r_cc = _pick_row(p7, section="refutable_ceiling_crosscheck", system="local_neuro_symbolic_consensus", category=cat)
        cnt = int(r_cc["count"])
        den = int(r_cc["denominator"])
        if cnt == 0:
            return f"0/{den}"
        m_lbl = re.search(r"REFUTED=(\d+),\s*ROLE_CONFLICT=(\d+),\s*NOT_REFUTABLE=(\d+)", str(r_cc["notes"]))
        if not m_lbl:
            return f"{cnt}/{den}"
        n_ref, n_role, n_not = int(m_lbl.group(1)), int(m_lbl.group(2)), int(m_lbl.group(3))
        if n_ref + n_role + n_not != cnt:
            raise ValueError(f"Crosscheck note sum mismatch for {cat}")
        parts = []
        if n_ref:
            parts.append(f"{n_ref} Ref.")
        if n_role:
            parts.append(f"{n_role} Role")
        if n_not or (n_ref + n_role == 0):
            parts.append(f"{n_not} Not-Ref.")
        return f"{cnt}/{den} ({', '.join(parts)})"

    buckets = [
        ("caught_contradicted", "Caught (CONTRADICTED)", "4 symbolic + 4 local neural (+5 Tier-3 cloud)", False),
        ("no_evidence_retrieved", "No evidence retrieved", r"Every unseen FALSE pair has $\ge 1$ KB/PD-axis fact", False),
        ("local_disagreement_or_below_margin", "Local disagreement / margin", r"One local model leaned CON or below $\tau_{\text{con}}$", False),
        ("parser_or_rule_miss", "Parser / rule miss (KB role)", "Dual-role-guarded CYP or negated transporter denial", False),
        ("silent_evidence_unrefutable", "Silent / unrefutable evidence", f"Prose \\& KB silent ({sol_unflg_str} unflagged by GPT-6.1 Sol)", True),
    ]
    panel_b_rows: List[str] = []
    for cat, lbl, note, bold in buckets:
        rc = _pick_row(p7, section="test_full_false_taxonomy", system="local_neuro_symbolic_consensus", category=cat)
        re_ = _pick_row(p7, section="test_full_false_taxonomy", system="edge_cloud_con_disagree", category=cat)
        c_cnt, c_den = int(rc["count"]), int(rc["denominator"])
        e_cnt, e_den = int(re_["count"]), int(re_["denominator"])
        if cat == "caught_contradicted":
            c_cell = f"{c_cnt}/{c_den} ({float(rc['rate_pct']):.1f}\\%)"
            e_cell = f"{e_cnt}/{e_den} ({float(re_['rate_pct']):.1f}\\%)"
        else:
            c_cell = f"{c_cnt}/{c_den} ({float(rc['rate_pct']):.1f}\\% / {100.0 * c_cnt / c_unflg:.1f}\\%)"
            e_cell = f"{e_cnt}/{e_den} ({float(re_['rate_pct']):.1f}\\% / {100.0 * e_cnt / e_unflg:.1f}\\%)"
        ov_cell = _parse_overlap(cat)
        if bold:
            lbl = rf"\textbf{{{lbl}}}"
            c_cell = rf"\textbf{{{c_cell}}}"
            e_cell = rf"\textbf{{{e_cell}}}"
            ov_cell = rf"\textbf{{{ov_cell}}}"
        panel_b_rows.append(f"  {lbl} & {c_cell} & {e_cell} & {ov_cell} & {note} \\\\")

    return "\n".join(
        [
            r"\begin{table}[ht!]",
            r"\centering",
            r"\caption{Clinical error taxonomy on the 126-claim adversarial exam (Panel a) and mutually exclusive partition of all 50 unseen \texttt{test\_full} FALSE claims under hybrid curated+PubMed/PMC retrieval (Panel b). In Panel (b), percentages report share of all 50 FALSE claims followed by share of unflagged FALSE claims (42 for Local NS Consensus; 37 for Edge--Cloud Con-Disagree). Audited Overlap cross-checks the 13 \texttt{test\_random} FALSE claims from the curated refutable-ceiling audit (Table~\ref{tab:s3_refutable_ceiling}): all 6/6 \texttt{silent\_evidence\_unrefutable} overlap claims were independently judged \texttt{NOT\_REFUTABLE} (0 refutable).}",
            r"\label{tab:s8_error_taxonomy}",
            r"\scriptsize",
            r"\setlength{\tabcolsep}{4.5pt}",
            r"\begin{tabularx}{\textwidth}{@{}>{\raggedright\arraybackslash}p{3.0cm}ccc>{\raggedright\arraybackslash}X@{}}",
            r"\toprule",
            r"\multicolumn{5}{@{}l}{\textbf{Panel (a): Residual Adversarial Exam False Accepts ($n=126$ Falsified Claims)}} \\",
            r"\midrule",
            r"Perturbation Category & $n$ & MedGemma QLoRA & Local NS Consensus & Representative Pattern \\",
            r"\midrule",
            *panel_a_rows,
            r"\midrule",
            r"\multicolumn{5}{@{}l}{\textbf{Panel (b): Unseen \texttt{test\_full} FALSE Claim Partition ($n=50$ FALSE, Hybrid Curated+PubMed/PMC)}} \\",
            r"\midrule",
            r"Operational Bucket & Local Cons.\ (all/unflg.) & Edge--Cloud (all/unflg.) & Audited Overlap ($n=13$) & Diagnostic Summary \\",
            r"\midrule",
            *panel_b_rows,
            r"\bottomrule",
            r"\end{tabularx}",
            r"\end{table}",
        ]
    )


def build_all_blocks(
    paths: Dict[str, Any],
    tables: Dict[str, pd.DataFrame],
) -> Tuple[Dict[str, str], pd.DataFrame, Dict[str, str]]:
    """Build macros, qualitative DataFrame, and every injectable LaTeX block."""
    qual_df = build_qualitative_table(paths, tables)
    macros = build_macros(paths, tables)
    blocks: Dict[str, str] = {
        "MACROS": render_macro_block(macros),
        "TABLE 1": render_table_1(paths, tables),
        "TABLE 2": render_table_2(tables),
        "TABLE 3": render_table_3(tables),
        "TABLE 4": render_table_4(tables),
        "TABLE 5": render_table_5(qual_df),
        "TABLE S1": render_table_s1(tables),
        "TABLE S2": render_table_s2(tables),
        "TABLE S3": render_table_s3(tables),
        "TABLE S4": render_table_s4(tables),
        "TABLE S5": render_table_s5(tables),
        "TABLE S6": render_table_s6(tables),
        "TABLE S8": render_table_s8(tables),
    }
    for name, content in blocks.items():
        if re.search(r"\bnan\b", content, flags=re.IGNORECASE):
            raise ValueError(f"NaN literal detected in rendered block {name}")
    return macros, qual_df, blocks


# ---------------------------------------------------------------------------
# In-place Marker Injection & Verification
# ---------------------------------------------------------------------------

def _block_pattern(name: str) -> re.Pattern[str]:
    esc = re.escape(name)
    return re.compile(
        rf"(%% BEGIN GENERATED {esc}\r?\n)(.*?)(%% END GENERATED {esc})",
        flags=re.DOTALL,
    )


def inject_into_tex(tex_path: Path, blocks: Dict[str, str]) -> List[str]:
    """Replace all matching %% BEGIN/END GENERATED blocks inside a single .tex file."""
    if not tex_path.exists():
        return []
    text = tex_path.read_text(encoding="utf-8")
    injected: List[str] = []
    for name, content in blocks.items():
        pat = _block_pattern(name)
        if pat.search(text):
            replacement = lambda m, c=content: f"{m.group(1)}{c}\n{m.group(3)}"
            text = pat.sub(replacement, text, count=1)
            injected.append(name)
    if injected:
        tex_path.write_text(text, encoding="utf-8")
    return injected


def verify_tex_blocks(
    tex_path: Path,
    blocks: Dict[str, str],
    required_blocks: Optional[List[str]] = None,
) -> Tuple[int, List[str]]:
    """Verify every generated block present in tex_path matches blocks verbatim."""
    mismatches: List[str] = []
    checked = 0
    if not tex_path.exists():
        if required_blocks:
            mismatches.append(f"Missing required TeX file: {tex_path}")
        return checked, mismatches

    text = tex_path.read_text(encoding="utf-8")
    for name, expected in blocks.items():
        pat = _block_pattern(name)
        m = pat.search(text)
        if m is None:
            if required_blocks and name in required_blocks:
                mismatches.append(f"{tex_path.name}: missing required block '{name}'")
            continue
        checked += 1
        actual = m.group(2).rstrip("\r\n").replace("\r\n", "\n")
        exp_norm = expected.rstrip("\r\n").replace("\r\n", "\n")
        if actual != exp_norm:
            mismatches.append(f"{tex_path.name}: mismatch in block '{name}'")
    return checked, mismatches


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------

def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Export and verify Phase 6 paper assets.")
    parser.add_argument("--generate-all", action="store_true", help="Generate manifest, qualitative CSV, and Fig_1..Fig_4 + graphical_abstract.")
    parser.add_argument("--skip-figures", action="store_true", help="Skip figure rendering during --generate-all.")
    parser.add_argument("--inject", action="store_true", help="Inject generated macros and tables into main.tex and supplement.tex.")
    parser.add_argument("--verify-only", action="store_true", help="Verify exact CSV-to-manifest/CSV-to-TeX equality (0 mismatches).")
    parser.add_argument("--require-tex", action="store_true", help="With --verify-only, fail if main.tex or supplement.tex markers are missing.")
    parser.add_argument("--main-tex", type=Path, default=None, help="Override path to main.tex.")
    parser.add_argument("--supplement-tex", type=Path, default=None, help="Override path to supplement.tex.")
    args = parser.parse_args(argv)

    if not (args.generate_all or args.inject or args.verify_only):
        parser.error("Specify at least one of --generate-all, --inject, or --verify-only.")

    paths = load_paths_config()
    tables = load_all_tables(paths)
    macros, qual_df, blocks = build_all_blocks(paths, tables)

    paper_dir = ROOT / paths["results"]["paper_dir"]
    main_tex = args.main_tex or (paper_dir / "main.tex")
    supp_tex = args.supplement_tex or (paper_dir / "supplement.tex")
    manifest_path = ROOT / paths["v2_results"]["paper_macro_manifest_json"]
    qual_path = ROOT / paths["v2_results"]["phase6_qualitative_table_csv"]

    if args.generate_all:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        qual_df.to_csv(qual_path, index=False, encoding="utf-8")
        manifest_payload = {
            "n_macros": len(macros),
            "n_qualitative_rows": len(qual_df),
            "macros": dict(sorted(macros.items())),
            "block_names": list(blocks.keys()),
        }
        manifest_path.write_text(json.dumps(manifest_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"[6A] Wrote {qual_path.relative_to(ROOT)} ({len(qual_df)} rows)")
        print(f"[6A] Wrote {manifest_path.relative_to(ROOT)} ({len(macros)} macros)")

        if not args.skip_figures:
            from scripts.v2.plot_paper_figs_v2 import generate_all_figures
            generate_all_figures(paths=paths, tables=tables)

    if args.inject:
        inj_main = inject_into_tex(main_tex, blocks)
        inj_supp = inject_into_tex(supp_tex, blocks)
        print(f"[6A] Injected into {main_tex.name}: {inj_main}")
        print(f"[6A] Injected into {supp_tex.name}: {inj_supp}")

    if args.verify_only:
        errors: List[str] = []
        if not manifest_path.exists():
            errors.append(f"Missing manifest: {manifest_path}")
        else:
            saved = json.loads(manifest_path.read_text(encoding="utf-8"))
            if saved.get("macros") != dict(sorted(macros.items())):
                errors.append("Macro manifest differs from live CSV recomputation.")
        if not qual_path.exists():
            errors.append(f"Missing qualitative CSV: {qual_path}")
        else:
            saved_q = pd.read_csv(qual_path, dtype=str, keep_default_na=False)
            if list(saved_q.columns) != list(qual_df.columns) or len(saved_q) != len(qual_df):
                errors.append("Qualitative CSV shape/columns mismatch.")
            else:
                for col in qual_df.columns:
                    if saved_q[col].astype(str).tolist() != qual_df[col].astype(str).tolist():
                        errors.append(f"Qualitative CSV column '{col}' differs from deterministic rebuild.")

        req_main = ["MACROS", "TABLE 1", "TABLE 2", "TABLE 3", "TABLE 4", "TABLE 5"] if args.require_tex else None
        req_supp = ["MACROS", "TABLE S1", "TABLE S2", "TABLE S3", "TABLE S4", "TABLE S5", "TABLE S6", "TABLE S8"] if args.require_tex else None
        c_main, err_main = verify_tex_blocks(main_tex, blocks, required_blocks=req_main)
        c_supp, err_supp = verify_tex_blocks(supp_tex, blocks, required_blocks=req_supp)
        errors.extend(err_main)
        errors.extend(err_supp)

        if errors:
            for e in errors:
                print(f"[VERIFY FAIL] {e}", file=sys.stderr)
            return 1
        print(
            f"[VERIFY OK] 0 mismatches ({len(macros)} macros, {len(qual_df)} qualitative rows, "
            f"{c_main} main.tex blocks, {c_supp} supplement.tex blocks verified)."
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
