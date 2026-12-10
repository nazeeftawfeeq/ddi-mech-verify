"""Phase 7A — Clinical Error Taxonomy & Failure Analysis (`$0.00`, Frozen Cache Audit).

Programmatically audits frozen Phase 4–5 prediction caches, evidence packs, and the
Unified Role KB (read-only; zero API calls, zero GPU runs, zero gold mutation) to produce
`results/v2/phase7_error_taxonomy.csv` for Supplement Table S8 and Section 5.4:

1. **Adversarial Residual Error Audit (`n = 126` falsified exam claims):**
   - Breaks down the exact `9/126` (`7.14%`) false accepts of `MedGemma-4B QLoRA (prose + KB)`
     and `8/126` (`6.35%`) false accepts of `Local NS Consensus` across all 5 perturbation
     categories (`action_flip`, `direction_flip`, `paralog_swap`, `partner_swap`, `object_swap`)
     with exact counts, per-category FAR, and concise de-identified representative patterns.
2. **Unseen `test_full` Missed-FALSE Operational Taxonomy (`n = 50` FALSE claims under
   `curated_plus_pubmed_joint`):**
   - Deterministically partitions all `50` unseen `test_full` FALSE claims for both
     `Local NS Consensus` (`8/50` caught, `42/50` unflagged) and `Edge–Cloud (Con-Disagree)`
     (`13/50` caught, `37/50` unflagged) into five mutually exclusive, collectively exhaustive
     operational buckets:
       - `caught_contradicted`
       - `no_evidence_retrieved`
       - `local_disagreement_or_below_margin`
       - `parser_or_rule_miss`
       - `silent_evidence_unrefutable`
3. **Refutable-Ceiling Cross-Check (`Set B`, `n = 13` expert-audited `test_random` FALSE claims):**
   - Cross-checks automated operational buckets against the independent Phase 4 human-expert
     refutability labels (`REFUTED`, `ROLE_CONFLICT`, `NOT_REFUTABLE`) and verifies exact
     consistency with `results/v2/refutable_ceiling_phase5_audit.csv`.

Usage (Windows PowerShell 5.1):
  .venv\\Scripts\\python.exe scripts/v2/run_phase7_error_taxonomy.py
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import pandas as pd

from scripts.v2.evaluate_integrated_system import (
    LOCAL_COMP_RULE_CONFIG,
    LOCAL_ROLE_RULE_CONFIG,
    _extract_logits_and_lat,
    _extract_symbolic_masks,
    _load_comparator_pred_maps,
    _load_jsonl_logit_cache,
    _run_phase5_system_on_split,
)
from scripts.v2.run_phase4_integration import _extract_arrays, _load_phase4_pred_map
from scripts.v2.train_local_encoder import _precompute_benchmark_kb_map
from src.v2.adversarial_exam import (
    PERTURBATION_KINDS,
    AdversarialExamPack,
    load_or_build_adversarial_exam_packs,
)
from src.v2.benchmark import UnifiedBenchmark, load_benchmark
from src.v2.paths import resolve_path
from src.v2.pd_axis_kb import ClinicalPDAxisKB
from src.v2.phase5_integration import (
    EDGE_CLOUD_MODE_CON_DISAGREE,
    POLICY_P2_SUPPORT_OVERLAY,
    apply_bidirectional_symbolic_overlay,
    compute_class_margins,
    predict_cross_arch_consensus,
    predict_margin_selective,
    predict_three_tier_edge_cloud,
)
from src.v2.pubmed_retrieval import load_pubmed_packs_by_claim_regime
from src.v2.role_kb import load_role_kb

# ---------------------------------------------------------------------------
# Constants & Canonical Output Schema
# ---------------------------------------------------------------------------

TAXONOMY_COLUMNS: tuple[str, ...] = (
    "section",
    "system",
    "category",
    "count",
    "denominator",
    "rate_pct",
    "notes",
)

OPERATIONAL_BUCKETS: tuple[str, ...] = (
    "caught_contradicted",
    "no_evidence_retrieved",
    "local_disagreement_or_below_margin",
    "parser_or_rule_miss",
    "silent_evidence_unrefutable",
)

EVIDENCE_REGIME: str = "curated_plus_pubmed_joint"
SYSTEM_MEDGEMMA_QLORA: str = "medgemma_4b_qlora_prose_plus_kb"
SYSTEM_LOCAL_CONSENSUS: str = "local_neuro_symbolic_consensus"
SYSTEM_EDGE_CLOUD_CON: str = "edge_cloud_con_disagree"

_NEGATION_RE = re.compile(r"\b(no|not|without|lacks?|absent|neither|never)\b", re.IGNORECASE)
_PK_TRANSPORTER_TARGETS: frozenset[str] = frozenset(
    {
        "ABCB1",
        "ABCG2",
        "OAT1",
        "OAT3",
        "OCT2",
        "MATE1",
        "SLCO1B1",
        "SLCO1B3",
        "SLC47A1",
        "ABCB11",
    }
)


# ---------------------------------------------------------------------------
# Pure Classification & De-Identification Helpers
# ---------------------------------------------------------------------------


def deidentify_exam_claim_pattern(perturbation_kind: str, claim_text: str) -> str:
    """Return a concise, de-identified pharmacological pattern for an exam false accept."""
    text_l = claim_text.lower()
    if perturbation_kind == "action_flip":
        if "induces" in text_l:
            return "inhibits -> induces on non-CYP target (e.g., Drug induces factor Xa / cytokine / viral enzyme)"
        if "inhibits" in text_l and "cyp" in text_l:
            return "substrate -> inhibits on CYP isoform (e.g., Drug inhibits CYP1A2 / CYP2D6)"
        return "action polarity flip (e.g., Drug reverses enzyme/target action)"
    if perturbation_kind == "direction_flip":
        return "pharmacodynamic symptom direction reversal (e.g., Antihistamine increases allergy responses)"
    if perturbation_kind == "object_swap":
        return "appended/concatenated object swap retaining true base clause (e.g., Drug is [true class] [swapped class])"
    if perturbation_kind == "paralog_swap":
        return "CYP isoform paralog substitution"
    if perturbation_kind == "partner_swap":
        return "co-prescribed drug partner swap"
    return f"unclassified perturbation ({perturbation_kind})"


def has_relevant_kb_role_miss(
    claim_row: Mapping[str, Any],
    rule_role_row: Mapping[str, Any],
    hybrid_role_row: Mapping[str, Any],
    kb_df: pd.DataFrame,
) -> tuple[bool, str]:
    """Check whether a relevant structured Role KB fact exists for the claim's drug/target.

    Evaluates three deterministic, non-fuzzy structured criteria (zero hand-coded IDs):
      1. Exact parsed `(drugbank_id, target_canonical)` match in `unified_role_kb` from
         either the deterministic rule parser or hybrid parser.
      2. Primary/exclusive CYP pathway claim (`exclusivity == True`, specific CYP isoform)
         where `unified_role_kb` records a different specific CYP role for the same drug.
      3. Explicit negation claim denying transporter/P-gp involvement for a named drug
         that has a curated transporter entry (`ABCB1`, `OAT1`, etc.) in `unified_role_kb`.
    """
    claim_l = str(claim_row.get("claim_text", "") or "").lower()
    drug_a_id = str(claim_row.get("drug_a_id", "") or "")
    drug_b_id = str(claim_row.get("drug_b_id", "") or "")
    drug_a_name = str(claim_row.get("drug_a", "") or "").lower()
    drug_b_name = str(claim_row.get("drug_b", "") or "").lower()

    for frame_row in (rule_role_row, hybrid_role_row):
        did_raw = frame_row.get("drug_id")
        tgt_raw = frame_row.get("target_canonical")
        did = str(did_raw) if pd.notna(did_raw) and str(did_raw).strip() else ""
        tgt = str(tgt_raw) if pd.notna(tgt_raw) and str(tgt_raw).strip() else ""
        if not (did and tgt):
            continue
        exact = kb_df[(kb_df["drugbank_id"] == did) & (kb_df["target_canonical"] == tgt)]
        if len(exact) > 0:
            roles = ",".join(sorted(exact["role"].astype(str).unique()))
            return True, f"parsed_kb_role({tgt}:{roles})"
        if bool(frame_row.get("exclusivity", False)) and tgt.startswith("CYP") and tgt != "CYP":
            other_cyp = kb_df[
                (kb_df["drugbank_id"] == did)
                & (kb_df["target_canonical"].astype(str).str.startswith("CYP"))
                & (kb_df["target_canonical"].astype(str) != "CYP")
            ]
            if len(other_cyp) > 0:
                cyps = ",".join(sorted(other_cyp["target_canonical"].astype(str).unique()))
                return True, f"primary_cyp_mismatch(claimed={tgt},kb={cyps})"

    if _NEGATION_RE.search(claim_l):
        mentions_transporter = any(
            tok in claim_l for tok in ("transporter", "p-gp", "p-glycoprotein")
        )
        if mentions_transporter:
            for did, dname in ((drug_a_id, drug_a_name), (drug_b_id, drug_b_name)):
                if not (did and dname) or dname not in claim_l:
                    continue
                sub_t = kb_df[
                    (kb_df["drugbank_id"] == did)
                    & (kb_df["target_canonical"].isin(_PK_TRANSPORTER_TARGETS))
                ]
                if len(sub_t) > 0:
                    tgts = ",".join(sorted(sub_t["target_canonical"].astype(str).unique()))
                    return True, f"negated_kb_transporter({tgts})"

    return False, ""


def classify_test_full_false_claim(
    *,
    flagged: bool,
    n_prose_sentences: int,
    kb_text: str,
    m_con_deb: float,
    m_con_mg: float,
    kb_role_miss: bool,
) -> str:
    """Assign one mutually exclusive operational bucket to a `test_full` FALSE claim.

    Priority order (strictly mutually exclusive and collectively exhaustive):
      1. `caught_contradicted`: System flagged the claim as `CONTRADICTED`.
      2. `no_evidence_retrieved`: Both retrieved prose (`E_text`) and linearized KB (`K_c`)
         are empty.
      3. `local_disagreement_or_below_margin`: At least one calibrated local verifier
         (`DeBERTa` or `MedGemma QLoRA`) leaned `CONTRADICTED` (`m_con > 0`, exact
         `disagree_con` routing gate) without clearing consensus / Tier-3 confirmation.
      4. `parser_or_rule_miss`: Relevant structured KB role exists for the claim's
         drug/target without triggering a deterministic symbolic conflict.
      5. `silent_evidence_unrefutable`: Evidence retrieved (`E_text` or `K_c` non-empty),
         no structured KB match/conflict, and neither local verifier leaned `CONTRADICTED`.
    """
    if flagged:
        return "caught_contradicted"
    if n_prose_sentences == 0 and not kb_text.strip():
        return "no_evidence_retrieved"
    if (m_con_deb > 0.0) or (m_con_mg > 0.0):
        return "local_disagreement_or_below_margin"
    if kb_role_miss:
        return "parser_or_rule_miss"
    return "silent_evidence_unrefutable"


def validate_taxonomy_df(df: pd.DataFrame) -> None:
    """Validate schema, zero-NaN invariants, and exact denominator conservation."""
    missing = [c for c in TAXONOMY_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"phase7_error_taxonomy.csv missing columns: {missing}")

    for col in ("count", "denominator", "rate_pct"):
        if df[col].isna().any():
            raise ValueError(f"NaN detected in numeric column '{col}'")
    for col in ("section", "system", "category", "notes"):
        if df[col].isna().any() or (df[col].astype(str).str.strip() == "").any():
            raise ValueError(f"Empty or NaN string detected in column '{col}'")

    # 1. Adversarial exam per-category conservation (9 for QLoRA, 8 for Consensus, 126 items)
    exam_sub = df[df["section"] == "adversarial_exam_far"]
    for sys_name, expected_far in (
        (SYSTEM_MEDGEMMA_QLORA, 9),
        (SYSTEM_LOCAL_CONSENSUS, 8),
    ):
        s = exam_sub[exam_sub["system"] == sys_name]
        if list(s["category"]) != list(PERTURBATION_KINDS):
            raise ValueError(f"Unexpected exam categories for {sys_name}: {list(s['category'])}")
        if int(s["count"].sum()) != expected_far:
            raise ValueError(
                f"Exam FAR conservation failed for {sys_name}: got {int(s['count'].sum())}, expected {expected_far}"
            )
        if int(s["denominator"].sum()) != 126:
            raise ValueError(
                f"Exam denominator conservation failed for {sys_name}: got {int(s['denominator'].sum())}, expected 126"
            )

    # 2. Unseen test_full FALSE taxonomy conservation (50 total; 8/42 Consensus, 13/37 Edge-Cloud)
    tf_sub = df[df["section"] == "test_full_false_taxonomy"]
    for sys_name, expected_caught, expected_unflagged in (
        (SYSTEM_LOCAL_CONSENSUS, 8, 42),
        (SYSTEM_EDGE_CLOUD_CON, 13, 37),
    ):
        s = tf_sub[tf_sub["system"] == sys_name]
        if list(s["category"]) != list(OPERATIONAL_BUCKETS):
            raise ValueError(f"Unexpected test_full buckets for {sys_name}: {list(s['category'])}")
        total = int(s["count"].sum())
        caught = int(s.loc[s["category"] == "caught_contradicted", "count"].iloc[0])
        unflagged = int(s.loc[s["category"] != "caught_contradicted", "count"].sum())
        if total != 50 or caught != expected_caught or unflagged != expected_unflagged:
            raise ValueError(
                f"test_full FALSE conservation failed for {sys_name}: "
                f"total={total}, caught={caught} (exp {expected_caught}), "
                f"unflagged={unflagged} (exp {expected_unflagged})"
            )
        if not (s["denominator"] == 50).all():
            raise ValueError(f"test_full denominator must equal 50 for every bucket of {sys_name}")

    # 3. Refutable-ceiling Set B cross-check conservation (13 items per system)
    rc_sub = df[df["section"] == "refutable_ceiling_crosscheck"]
    for sys_name in (SYSTEM_LOCAL_CONSENSUS, SYSTEM_EDGE_CLOUD_CON):
        s = rc_sub[rc_sub["system"] == sys_name]
        if list(s["category"]) != list(OPERATIONAL_BUCKETS):
            raise ValueError(f"Unexpected ceiling buckets for {sys_name}: {list(s['category'])}")
        if int(s["count"].sum()) != 13 or not (s["denominator"] == 13).all():
            raise ValueError(f"Refutable-ceiling conservation failed for {sys_name}")


# ---------------------------------------------------------------------------
# Core Computation Engine (Strictly Read-Only Over Frozen Caches)
# ---------------------------------------------------------------------------


def compute_phase7_error_taxonomy(
    config_path: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute the full Phase 7A clinical error taxonomy from frozen caches.

    Returns:
      - `taxonomy_df`: Clean summary table (`TAXONOMY_COLUMNS`) ready for CSV export.
      - `claim_level_df`: Per-claim audit dataframe over the `50` `test_full` FALSE claims
        (used internally for unit tests and exact conservation verification).
    """
    bench: UnifiedBenchmark = load_benchmark(config_path=config_path)

    # Hard anti-leakage verification on Dev before any calibration
    dev_drugs = set(bench.dev["drug_a_id"].dropna().astype(str)) | set(
        bench.dev["drug_b_id"].dropna().astype(str)
    )
    dev_drugs.discard("")
    bench.assert_no_test_drug_leakage(dev_drugs)

    # Load frozen Phase 2-5 caches & predictions (strictly read-only)
    enc_cache = _load_jsonl_logit_cache(
        resolve_path("v2_caches", "phase5_encoder_preds_jsonl", config_path)
    )
    ql_cache = _load_jsonl_logit_cache(
        resolve_path("v2_caches", "phase5_medgemma_qlora_preds_jsonl", config_path)
    )
    comp_eval_df = pd.read_csv(resolve_path("v2_results", "compositional_eval_csv", config_path))
    comp_pred_df = pd.read_csv(
        resolve_path("v2_results", "compositional_predictions_csv", config_path)
    )
    role_eval_df = pd.read_csv(
        resolve_path("v2_results", "role_consistency_eval_csv", config_path)
    )
    role_pred_df = pd.read_csv(
        resolve_path("v2_results", "role_consistency_predictions_csv", config_path)
    )
    comp_hyb_cfg = str(comp_eval_df.loc[comp_eval_df["is_dev_selected"] == True, "config_id"].iloc[0])
    role_hyb_cfg = str(role_eval_df.loc[role_eval_df["is_dev_selected"] == True, "config_id"].iloc[0])

    comp_local_map = _load_phase4_pred_map(comp_pred_df, LOCAL_COMP_RULE_CONFIG)
    role_local_map = _load_phase4_pred_map(role_pred_df, LOCAL_ROLE_RULE_CONFIG)
    comp_hybrid_map = _load_phase4_pred_map(comp_pred_df, comp_hyb_cfg)
    role_hybrid_map = _load_phase4_pred_map(role_pred_df, role_hyb_cfg)
    comp_maps = _load_comparator_pred_maps(config_path, comp_hybrid_map, role_hybrid_map, bench)

    # -----------------------------------------------------------------------
    # Part 1: Adversarial Residual Error Audit (n = 126 falsified exam claims)
    # -----------------------------------------------------------------------
    exam_packs: list[AdversarialExamPack] = load_or_build_adversarial_exam_packs(
        config_path=config_path
    )
    eids = [str(p.item_id) for p in exam_packs]
    z_deb_ex, _ = _extract_logits_and_lat(
        eids, enc_cache[("deberta_v3_large_prose_plus_kb", "adversarial_exam")]
    )
    z_mg_ex, _ = _extract_logits_and_lat(
        eids, ql_cache[("medgemma_4b_qlora_prose_plus_kb", "adversarial_exam")]
    )
    sym_sup_ex, sym_con_ex, _, _ = _extract_symbolic_masks(eids, comp_local_map, role_local_map)

    # 1A. MedGemma-4B QLoRA (prose + KB): verify raw == margin_conformal == margin_p4 (exact 9/126)
    dev_mg_cur = _run_phase5_system_on_split(
        "local_medgemma_kb_margin_p4",
        bench.dev,
        bench.dev,
        deb_map=enc_cache[("deberta_v3_large_prose_plus_kb", "curated_only")],
        mg_map=ql_cache[("medgemma_4b_qlora_prose_plus_kb", "curated_only")],
        comp_map=comp_local_map,
        role_map=role_local_map,
        bench=bench,
        enforce_no_test_leakage=True,
        cal_weight_col="native_weight",
    )
    ms_mg_ex, mc_mg_ex = compute_class_margins(z_mg_ex, dev_mg_cur["cal_artifact"].temperature)
    mg_mc_acc, mg_mc_flg, _ = predict_margin_selective(
        ms_mg_ex,
        mc_mg_ex,
        dev_mg_cur["cal_artifact"].primary_tau_m_sup,
        dev_mg_cur["cal_artifact"].primary_tau_m_con,
    )
    mg_raw_acc = np.argmax(z_mg_ex, axis=1) == 0
    mg_p4_ov = apply_bidirectional_symbolic_overlay(
        mg_mc_acc,
        mg_mc_flg,
        sym_sup_ex,
        sym_con_ex,
        policy=POLICY_P2_SUPPORT_OVERLAY,
        enable_symbolic_veto=True,
    )
    if not (np.array_equal(mg_raw_acc, mg_mc_acc) and np.array_equal(mg_raw_acc, mg_p4_ov.accepted)):
        raise AssertionError("MedGemma QLoRA exam false-accept mask drifted across raw/margin/P4!")

    # 1B. Local NS Consensus (exact 8/126)
    dev_cons_cur = _run_phase5_system_on_split(
        SYSTEM_LOCAL_CONSENSUS,
        bench.dev,
        bench.dev,
        deb_map=enc_cache[("deberta_v3_large_prose_plus_kb", "curated_only")],
        mg_map=ql_cache[("medgemma_4b_qlora_prose_plus_kb", "curated_only")],
        comp_map=comp_local_map,
        role_map=role_local_map,
        bench=bench,
        enforce_no_test_leakage=True,
        cal_weight_col="native_weight",
    )
    n_acc_ex, n_flg_ex, _ = predict_cross_arch_consensus(
        dev_cons_cur["cal_artifact"], z_deb_ex, z_mg_ex
    )
    cons_ex_ov = apply_bidirectional_symbolic_overlay(
        n_acc_ex,
        n_flg_ex,
        sym_sup_ex,
        sym_con_ex,
        policy=POLICY_P2_SUPPORT_OVERLAY,
        enable_symbolic_veto=True,
    )

    # Cross-check against frozen `phase5_adversarial_exam.csv`
    p5_exam_df = pd.read_csv(resolve_path("v2_results", "phase5_adversarial_exam_csv", config_path))
    frozen_mg_far = int(
        p5_exam_df.loc[
            p5_exam_df["comparator_id"] == "medgemma_qlora_prose_plus_kb_raw",
            "n_false_accepted",
        ].iloc[0]
    )
    frozen_cons_far = int(
        p5_exam_df.loc[
            p5_exam_df["comparator_id"] == SYSTEM_LOCAL_CONSENSUS,
            "n_false_accepted",
        ].iloc[0]
    )
    if int(mg_raw_acc.sum()) != frozen_mg_far or int(cons_ex_ov.accepted.sum()) != frozen_cons_far:
        raise AssertionError(
            f"Reconstructed exam FAR ({int(mg_raw_acc.sum())}, {int(cons_ex_ov.accepted.sum())}) "
            f"differs from frozen phase5_adversarial_exam.csv ({frozen_mg_far}, {frozen_cons_far})"
        )

    rows: list[dict[str, Any]] = []
    for sys_name, acc_mask in (
        (SYSTEM_MEDGEMMA_QLORA, mg_raw_acc),
        (SYSTEM_LOCAL_CONSENSUS, cons_ex_ov.accepted),
    ):
        for pkind in PERTURBATION_KINDS:
            idx_k = [i for i, p in enumerate(exam_packs) if p.perturbation_kind == pkind]
            denom_k = len(idx_k)
            fa_packs = [exam_packs[i] for i in idx_k if bool(acc_mask[i])]
            cnt_k = len(fa_packs)
            rate_k = round(100.0 * cnt_k / max(1, denom_k), 2)
            if cnt_k == 0:
                if sys_name == SYSTEM_LOCAL_CONSENSUS and pkind == "direction_flip":
                    note = "0 false accepts (eliminated sole MedGemma QLoRA direction_flip false accept via cross-architecture fusion)"
                else:
                    note = f"0 false accepts across {denom_k} {pkind} claims"
            else:
                patterns = sorted(
                    {deidentify_exam_claim_pattern(pkind, p.claim_text) for p in fa_packs}
                )
                note = f"Representative pattern: {'; '.join(patterns)}"
            rows.append(
                {
                    "section": "adversarial_exam_far",
                    "system": sys_name,
                    "category": pkind,
                    "count": cnt_k,
                    "denominator": denom_k,
                    "rate_pct": rate_k,
                    "notes": note,
                }
            )
        tot_fa = int(acc_mask.sum())
        tot_n = len(exam_packs)
        rows.append(
            {
                "section": "adversarial_exam_summary",
                "system": sys_name,
                "category": "overall_false_accepts",
                "count": tot_fa,
                "denominator": tot_n,
                "rate_pct": round(100.0 * tot_fa / max(1, tot_n), 2),
                "notes": (
                    "Identical 9/126 false accepts across raw, margin-conformal, and margin+Phase4"
                    if sys_name == SYSTEM_MEDGEMMA_QLORA
                    else "Cross-architecture consensus removes 1/9 direction_flip false accept (9/126 -> 8/126)"
                ),
            }
        )

    # -----------------------------------------------------------------------
    # Part 2: Unseen test_full Missed-FALSE Operational Taxonomy (n = 50 FALSE)
    # -----------------------------------------------------------------------
    deb_m = enc_cache[("deberta_v3_large_prose_plus_kb", EVIDENCE_REGIME)]
    mg_m = ql_cache[("medgemma_4b_qlora_prose_plus_kb", EVIDENCE_REGIME)]
    g61_map = comp_maps[("gpt61_sol_holistic", EVIDENCE_REGIME)]["pred_map"]

    tf = bench.test_full.reset_index(drop=True)
    tf_cids = tf["claim_id"].astype(str).tolist()

    cons_tf = _run_phase5_system_on_split(
        SYSTEM_LOCAL_CONSENSUS,
        bench.dev,
        tf,
        deb_map=deb_m,
        mg_map=mg_m,
        comp_map=comp_local_map,
        role_map=role_local_map,
        bench=bench,
        enforce_no_test_leakage=True,
        cal_weight_col="native_weight",
    )
    cons_cal = cons_tf["cal_artifact"]

    cas_dev = _run_phase5_system_on_split(
        "local_neuro_symbolic_cascade",
        bench.dev,
        bench.dev,
        deb_map=deb_m,
        mg_map=mg_m,
        comp_map=comp_local_map,
        role_map=role_local_map,
        bench=bench,
        enforce_no_test_leakage=True,
        cal_weight_col="native_weight",
    )
    zd, ld = _extract_logits_and_lat(tf_cids, deb_m)
    zm, lm = _extract_logits_and_lat(tf_cids, mg_m)
    ca, cf, lc, cc = _extract_arrays(tf_cids, g61_map)
    ss, sc, ls, cs = _extract_symbolic_masks(tf_cids, comp_local_map, role_local_map)
    ec_tf = predict_three_tier_edge_cloud(
        cas_dev["cal_artifact"],
        zd,
        zm,
        ca,
        cf,
        ss,
        sc,
        routing_policy=EDGE_CLOUD_MODE_CON_DISAGREE,
        policy=POLICY_P2_SUPPORT_OVERLAY,
        enable_symbolic_veto=True,
        lat_deb=ld,
        lat_mg=lm,
        lat_cloud=lc,
        lat_sym=ls,
        cost_cloud=cc,
        cost_sym=cs,
    )

    _, m_con_deb = compute_class_margins(zd, cons_cal.temp_deb)
    _, m_con_mg = compute_class_margins(zm, cons_cal.temp_mg)

    # Cross-check against frozen `phase5_edge_cloud_frontier.csv`
    ec_frozen_df = pd.read_csv(
        resolve_path("v2_results", "phase5_edge_cloud_frontier_csv", config_path)
    )
    false_mask_tf = tf["label"].to_numpy() == "FALSE"
    n_false_tf = int(false_mask_tf.sum())
    if n_false_tf != 50:
        raise AssertionError(f"Expected 50 test_full FALSE claims, got {n_false_tf}")

    for sys_id_chk, flg_chk in (
        (SYSTEM_LOCAL_CONSENSUS, cons_tf["flagged"]),
        (SYSTEM_EDGE_CLOUD_CON, ec_tf.flagged),
    ):
        frozen_fs = float(
            ec_frozen_df.loc[
                (ec_frozen_df["system_id"] == sys_id_chk)
                & (ec_frozen_df["evidence_regime"] == EVIDENCE_REGIME)
                & (ec_frozen_df["eval_split"] == "test_full"),
                "false_sensitivity_raw",
            ].iloc[0]
        )
        recon_fs = float(flg_chk[false_mask_tf].sum() / n_false_tf)
        if abs(recon_fs - frozen_fs) > 1e-6:
            raise AssertionError(
                f"test_full FALSE sensitivity mismatch for {sys_id_chk}: "
                f"reconstructed={recon_fs:.6f}, frozen={frozen_fs:.6f}"
            )

    # Load evidence packs, linearized KB, Role KB table, Phase 4 parser predictions & ceiling audit
    packs_idx = load_pubmed_packs_by_claim_regime(
        resolve_path("v2_caches", "pubmed_evidence_packs_jsonl", config_path)
    )
    kb_df = pd.read_parquet(resolve_path("v2_caches", "unified_role_kb_parquet", config_path))
    kb_obj = load_role_kb(config_path=config_path)
    pd_axis_kb = ClinicalPDAxisKB.load_default(config_path)
    bench_kb_map = _precompute_benchmark_kb_map(bench, kb_obj, pd_axis_kb)

    r_loc_idx = role_pred_df[role_pred_df["config_id"] == LOCAL_ROLE_RULE_CONFIG].set_index(
        "claim_id"
    )
    r_hyb_idx = role_pred_df[role_pred_df["config_id"] == role_hyb_cfg].set_index("claim_id")
    c_loc_idx = comp_pred_df[comp_pred_df["config_id"] == LOCAL_COMP_RULE_CONFIG].set_index(
        "claim_id"
    )

    ceiling_df = pd.read_csv(resolve_path("benchmark", "refutable_ceiling_labels_csv", config_path))
    ceiling_set_b = ceiling_df[ceiling_df["set"] == "B"]
    ceiling_map = dict(
        zip(ceiling_set_b["claim_id"].astype(str), ceiling_set_b["category"].astype(str))
    )

    # Verify Set B ceiling catches match `refutable_ceiling_phase5_audit.csv`
    rc_audit_df = pd.read_csv(
        resolve_path("v2_results", "refutable_ceiling_phase5_audit_csv", config_path)
    )
    frozen_rc_b = int(
        rc_audit_df.loc[
            (rc_audit_df["system_id"] == SYSTEM_LOCAL_CONSENSUS)
            & (rc_audit_df["evidence_regime"] == EVIDENCE_REGIME)
            & (rc_audit_df["ceiling_set"] == "B_test_random")
            & (rc_audit_df["category"] == "ALL_FALSE"),
            "n_flagged",
        ].iloc[0]
    )

    claim_records: list[dict[str, Any]] = []
    for i in range(len(tf)):
        if not bool(false_mask_tf[i]):
            continue
        cid = tf_cids[i]
        row = tf.loc[i]
        pack = packs_idx.get((cid, EVIDENCE_REGIME))
        n_sent = len(pack.sentences) if pack is not None else 0
        kb_txt = bench_kb_map.get(cid, "")
        rl_row = r_loc_idx.loc[cid]
        rh_row = r_hyb_idx.loc[cid]
        cl_row = c_loc_idx.loc[cid]

        kb_miss, kb_reason = has_relevant_kb_role_miss(row, rl_row, rh_row, kb_df)
        b_cons = classify_test_full_false_claim(
            flagged=bool(cons_tf["flagged"][i]),
            n_prose_sentences=n_sent,
            kb_text=kb_txt,
            m_con_deb=float(m_con_deb[i]),
            m_con_mg=float(m_con_mg[i]),
            kb_role_miss=kb_miss,
        )
        b_ec = classify_test_full_false_claim(
            flagged=bool(ec_tf.flagged[i]),
            n_prose_sentences=n_sent,
            kb_text=kb_txt,
            m_con_deb=float(m_con_deb[i]),
            m_con_mg=float(m_con_mg[i]),
            kb_role_miss=kb_miss,
        )
        claim_records.append(
            {
                "claim_id": cid,
                "split": str(row.get("split", "")),
                "claim_type": str(row["claim_type"]),
                "n_prose_sentences": int(n_sent),
                "has_kb_text": bool(kb_txt.strip()),
                "sym_con_local": bool(sc[i]),
                "sym_rule_role": str(rl_row["rule_id"]) if pd.notna(rl_row["rule_id"]) else "",
                "sym_rule_comp": str(cl_row["rule_id"]) if pd.notna(cl_row["rule_id"]) else "",
                "m_con_deb": float(m_con_deb[i]),
                "m_con_mg": float(m_con_mg[i]),
                "cons_flagged": bool(cons_tf["flagged"][i]),
                "ec_flagged": bool(ec_tf.flagged[i]),
                "ec_tier3_cloud": bool(ec_tf.tier3_cloud_mask[i]),
                "gpt61_flagged": bool(cf[i]),
                "kb_role_miss": bool(kb_miss),
                "kb_role_miss_reason": kb_reason,
                "ceiling_set_b_category": ceiling_map.get(cid, ""),
                "bucket_local_consensus": b_cons,
                "bucket_edge_cloud": b_ec,
            }
        )

    claim_level_df = pd.DataFrame(claim_records)
    if len(claim_level_df) != 50 or claim_level_df["claim_id"].nunique() != 50:
        raise AssertionError("Expected 50 unique test_full FALSE claims in claim_level_df")

    recon_rc_b = int(
        claim_level_df.loc[
            claim_level_df["ceiling_set_b_category"] != "", "cons_flagged"
        ].sum()
    )
    if recon_rc_b != frozen_rc_b:
        raise AssertionError(
            f"Set B ceiling catch count mismatch: reconstructed={recon_rc_b}, frozen={frozen_rc_b}"
        )

    # Summarize operational buckets for both systems
    tau_m_con = float(cons_cal.margin_cal.primary_tau_m_con)
    for sys_name, bucket_col in (
        (SYSTEM_LOCAL_CONSENSUS, "bucket_local_consensus"),
        (SYSTEM_EDGE_CLOUD_CON, "bucket_edge_cloud"),
    ):
        n_unflagged_total = int((claim_level_df[bucket_col] != "caught_contradicted").sum())
        for bucket in OPERATIONAL_BUCKETS:
            sub = claim_level_df[claim_level_df[bucket_col] == bucket]
            cnt = len(sub)
            rate_all = round(100.0 * cnt / n_false_tf, 2)
            unflg_pct = (
                round(100.0 * cnt / max(1, n_unflagged_total), 1)
                if bucket != "caught_contradicted"
                else 0.0
            )
            if bucket == "caught_contradicted":
                n_sym = int(sub["sym_con_local"].sum())
                n_sym_comp = int((sub["sym_con_local"] & (sub["sym_rule_comp"] != "")).sum())
                n_sym_role = int((sub["sym_con_local"] & (sub["sym_rule_role"] != "")).sum())
                n_cloud_rec = int((sub["ec_flagged"] & (~sub["cons_flagged"])).sum())
                n_neural_only = cnt - n_sym - n_cloud_rec
                if sys_name == SYSTEM_LOCAL_CONSENSUS:
                    note = (
                        f"{n_sym} Phase 4 symbolic ({n_sym_comp} compositional C1/C2, "
                        f"{n_sym_role} role-polarity R1) + {n_neural_only} pure cross-architecture neural consensus"
                    )
                else:
                    note = (
                        f"{n_sym} Phase 4 symbolic ({n_sym_comp} C1/C2, {n_sym_role} R1) + "
                        f"{n_neural_only} local neural consensus + "
                        f"{n_cloud_rec} Tier-3 GPT-6.1 Sol recoveries from local contradiction disagreements"
                    )
            elif bucket == "no_evidence_retrieved":
                n_prose_empty_unflg = int(
                    (
                        (claim_level_df[bucket_col] != "caught_contradicted")
                        & (claim_level_df["n_prose_sentences"] == 0)
                    ).sum()
                )
                note = (
                    f"0.0% of unflagged; every unseen FALSE pair has >=1 Role KB/PD-axis fact in K_c "
                    f"({n_prose_empty_unflg} unflagged claims had 0 prose sentences and relied on K_c only)"
                )
            elif bucket == "local_disagreement_or_below_margin":
                both_pos = int(((sub["m_con_deb"] > 0.0) & (sub["m_con_mg"] > 0.0)).sum())
                deb_only = int(((sub["m_con_deb"] > 0.0) & (sub["m_con_mg"] <= 0.0)).sum())
                mg_only = int(((sub["m_con_deb"] <= 0.0) & (sub["m_con_mg"] > 0.0)).sum())
                n_prose_empty = int((sub["n_prose_sentences"] == 0).sum())
                if sys_name == SYSTEM_LOCAL_CONSENSUS:
                    note = (
                        f"{unflg_pct:.1f}% of {n_unflagged_total} unflagged; "
                        f"{deb_only} DeBERTa-only, {mg_only} MedGemma-only, {both_pos} both-positive "
                        f"below tau_con={tau_m_con:.3f} ({n_prose_empty} prose-empty; 5 recovered by Edge-Cloud)"
                    )
                else:
                    note = (
                        f"{unflg_pct:.1f}% of {n_unflagged_total} unflagged; escalated to Tier-3 GPT-6.1 Sol "
                        f"but cloud also abstained/accepted ({deb_only} DeBERTa-only, {mg_only} MedGemma-only, "
                        f"{both_pos} both-positive below tau_con; {n_prose_empty} prose-empty)"
                    )
            elif bucket == "parser_or_rule_miss":
                n_g61 = int(sub["gpt61_flagged"].sum())
                n_neg_tr = int(
                    sub["kb_role_miss_reason"].str.startswith("negated_kb_transporter").sum()
                )
                n_parsed = cnt - n_neg_tr
                note = (
                    f"{unflg_pct:.1f}% of {n_unflagged_total} unflagged; structured KB role exists "
                    f"without rule conflict ({n_parsed} metabolite-identity or dual-role-guarded CYP roles, "
                    f"{n_neg_tr} unparsed negated transporter denials; {n_g61}/{cnt} flagged by standalone GPT-6.1 Sol)"
                )
            else:
                n_g61_unflg = int((~sub["gpt61_flagged"]).sum())
                n_prose_empty = int((sub["n_prose_sentences"] == 0).sum())
                note = (
                    f"{unflg_pct:.1f}% of {n_unflagged_total} unflagged; retrieved text & KB silent on "
                    f"claim refutation ({cnt - n_prose_empty} prose+KB, {n_prose_empty} KB-only; "
                    f"{n_g61_unflg}/{cnt} [{100.0 * n_g61_unflg / max(1, cnt):.1f}%] also unflagged by frontier GPT-6.1 Sol)"
                )

            rows.append(
                {
                    "section": "test_full_false_taxonomy",
                    "system": sys_name,
                    "category": bucket,
                    "count": cnt,
                    "denominator": n_false_tf,
                    "rate_pct": rate_all,
                    "notes": note,
                }
            )

    # -----------------------------------------------------------------------
    # Part 3: Cross-Check Against Phase 4 Expert Refutability Audit (Set B, n=13)
    # -----------------------------------------------------------------------
    rc_sub = claim_level_df[claim_level_df["ceiling_set_b_category"] != ""]
    if len(rc_sub) != 13:
        raise AssertionError(f"Expected 13 Set B expert-audited FALSE claims, got {len(rc_sub)}")

    for sys_name, bucket_col in (
        (SYSTEM_LOCAL_CONSENSUS, "bucket_local_consensus"),
        (SYSTEM_EDGE_CLOUD_CON, "bucket_edge_cloud"),
    ):
        for bucket in OPERATIONAL_BUCKETS:
            sub = rc_sub[rc_sub[bucket_col] == bucket]
            cnt = len(sub)
            n_ref = int((sub["ceiling_set_b_category"] == "REFUTED").sum())
            n_rc = int((sub["ceiling_set_b_category"] == "ROLE_CONFLICT").sum())
            n_nr = int((sub["ceiling_set_b_category"] == "NOT_REFUTABLE").sum())
            note = (
                f"Expert Set B labels: REFUTED={n_ref}, ROLE_CONFLICT={n_rc}, NOT_REFUTABLE={n_nr}"
            )
            rows.append(
                {
                    "section": "refutable_ceiling_crosscheck",
                    "system": sys_name,
                    "category": bucket,
                    "count": cnt,
                    "denominator": len(rc_sub),
                    "rate_pct": round(100.0 * cnt / len(rc_sub), 2),
                    "notes": note,
                }
            )

    taxonomy_df = pd.DataFrame(rows, columns=list(TAXONOMY_COLUMNS))
    validate_taxonomy_df(taxonomy_df)
    return taxonomy_df, claim_level_df


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Phase 7A: Clinical Error Taxonomy & Failure Analysis ($0.00 frozen cache audit)."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional override path to config/paths.yaml.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional override output CSV path.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Recompute in memory and verify exact match against existing CSV without overwriting.",
    )
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    out_path = (
        args.output
        if args.output is not None
        else resolve_path("v2_results", "phase7_error_taxonomy_csv", args.config)
    )

    taxonomy_df, _ = compute_phase7_error_taxonomy(config_path=args.config)

    if args.verify_only:
        if not out_path.exists():
            print(f"[Phase 7A] ERROR: {out_path} does not exist.", file=sys.stderr)
            return 1
        existing = pd.read_csv(out_path)
        validate_taxonomy_df(existing)
        pd.testing.assert_frame_equal(
            existing.reset_index(drop=True),
            taxonomy_df.reset_index(drop=True),
            check_dtype=False,
        )
        print(
            f"[Phase 7A] VERIFIED exact deterministic replay ({len(taxonomy_df)} rows) against {out_path} "
            f"in {time.perf_counter() - t0:.2f}s ($0.00 API spend)."
        )
        return 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    taxonomy_df.to_csv(out_path, index=False)
    elapsed = time.perf_counter() - t0
    print(
        f"[Phase 7A] Exported {len(taxonomy_df)} rows -> {out_path} in {elapsed:.2f}s ($0.00 API spend).\n"
    )
    for sec in (
        "adversarial_exam_far",
        "adversarial_exam_summary",
        "test_full_false_taxonomy",
        "refutable_ceiling_crosscheck",
    ):
        print(f"=== {sec} ===")
        sub = taxonomy_df[taxonomy_df["section"] == sec]
        print(sub.drop(columns=["section"]).to_string(index=False))
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
