"""Phase 5D CLI — Final Bidirectional Neuro-Symbolic Auditor, Master Tables & Phase 5 Closeout.

Evaluates our 100% local (`$0.00/1k`) Bidirectional Neuro-Symbolic Auditors combining:
  - Locally fine-tuned 3-class `DeBERTa-v3-Large` (`prose_plus_kb`, 435M)
  - Locally fine-tuned 4-bit QLoRA `MedGemma-4B-IT` (`prose_plus_kb`, 4B)
  - Unbounded Log-Odds Margin Split-Conformal Calibration
  - Cross-Architecture Asymmetric Consensus (`DeBERTa ∧ MedGemma`)
  - Phase 4 deterministic local (`__rule__`, `$0.00/1k`, `~0.0005s/claim`) symbolic engine
    with Backward Symbolic Veto (`Task 5 C1-C4` + `Task 6 R1-R3a + R4`)
  - Fast-Slow Clinical Cascade (`DeBERTa -> MedGemma` routing)

head-to-head against the full Phase 2-4 comparator landscape (`AlignScore`, `MiniCheck`,
`FactCG`, `Bespoke-7B`, `MedGemma-4B` off-the-shelf, `FActScore`, `MedScore`, `VeriScore`,
`SAFE`, `GPT-4o-mini`, `GPT-6.1 Sol` k=1/k=5, `GPT-6.1 Sol + Phase 4`) with paired two-sided
McNemar p-values and 10,000-resample drug-pair cluster bootstrap 95% CIs (`seed=42`).

Exports all 7 final Phase 5D master CSVs (`$0.00` API spend, zero gold mutation):
  1. `results/v2/final_summary_table.csv`
  2. `results/v2/phase5_5fold_cv_summary.csv`
  3. `results/v2/cost_latency_table.csv`
  4. `results/v2/scifact_external_eval.csv` (merges Phase 5D ensembles idempotently)
  5. `results/v2/phase5_adversarial_exam.csv`
  6. `results/v2/phase5_ablation_matrix.csv`
  7. `results/v2/refutable_ceiling_phase5_audit.csv`

Usage (PowerShell 5.1):
  .venv\\Scripts\\python.exe scripts/v2/evaluate_integrated_system.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import pandas as pd

from scripts.v2.run_phase4_integration import (
    _add_cv_weight,
    _extract_arrays,
    _load_phase4_pred_map,
    paired_false_sensitivity_bootstrap,
    select_precedence_policy_on_train,
)
from src.v2.adversarial_exam import (
    ADVERSARIAL_EXAM_COLUMNS,
    AdversarialExamPack,
    evaluate_adversarial_exam,
    load_or_build_adversarial_exam_packs,
    packs_to_dataframe,
)
from src.v2.benchmark import UnifiedBenchmark, evaluate_predictions, load_benchmark, wilson_ci
from src.v2.checkers import (
    _CORE_METRIC_COLUMNS,
    mcnemar_two_sided_p,
    paired_cluster_bootstrap,
)
from src.v2.conformal_calibration import (
    apply_temperature_scaling,
    calibrate_conformal_selective,
    predict_selective,
)
from src.v2.local_encoder import (
    CANONICAL_ID2LABEL,
    SCIFACT_EVAL_COLUMNS,
    evaluate_scifact_predictions,
)
from src.v2.paths import resolve_path
from src.v2.pd_axis_kb import ClinicalPDAxisKB
from src.v2.phase5_integration import (
    CLINICAL_TRIAGE_COLUMNS,
    CLINICAL_TRIAGE_PRIMARY_NON_NAN,
    COST_LATENCY_COLUMNS,
    COST_LATENCY_PRIMARY_NON_NAN,
    EDGE_CLOUD_FRONTIER_COLUMNS,
    EDGE_CLOUD_MODE_ALL_DISAGREE,
    EDGE_CLOUD_MODE_CASCADE_DISAGREE,
    EDGE_CLOUD_MODE_CON_DISAGREE,
    EDGE_CLOUD_MODE_DISAGREE_PLUS_BOUNDARY,
    EDGE_CLOUD_PRIMARY_NON_NAN,
    FINAL_SUMMARY_COLUMNS,
    FINAL_SUMMARY_PRIMARY_NON_NAN,
    FUSION_MODE_ADDITIVE,
    FUSION_MODE_CONSENSUS,
    PHASE5_5FOLD_CV_COLUMNS,
    PHASE5_5FOLD_CV_PRIMARY_NON_NAN,
    PHASE5_ABLATION_COLUMNS,
    PHASE5_ABLATION_PRIMARY_NON_NAN,
    POLICY_P1_CONFLICT_ONLY,
    POLICY_P2_SUPPORT_OVERLAY,
    QUOTE_GROUNDING_COLUMNS,
    QUOTE_GROUNDING_PRIMARY_NON_NAN,
    REFUTABLE_CEILING_COLUMNS,
    apply_bidirectional_symbolic_overlay,
    calibrate_cross_arch_system,
    calibrate_fast_slow_cascade,
    calibrate_margin_conformal_selective,
    compute_class_margins,
    compute_clinical_triage_metrics,
    evaluate_quote_grounding,
    fuse_temperature_scaled_logits,
    predict_cross_arch_consensus,
    predict_fast_slow_cascade,
    predict_margin_selective,
    predict_three_tier_edge_cloud,
    validate_dataframe_schema,
)
from src.v2.pubmed_retrieval import load_pubmed_packs_by_claim_regime
from src.v2.role_consistency_verifier import apply_neuro_symbolic_stack
from src.v2.role_kb import load_role_kb
from src.v2.training_corpus import load_scifact_pairs
from scripts.v2.train_local_encoder import _precompute_benchmark_kb_map

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

EVIDENCE_REGIMES: tuple[str, ...] = ("curated_only", "curated_plus_pubmed_joint")

LOCAL_COMP_RULE_CONFIG: str = (
    "curated_structured_all__pk_plus_pd_axis_c4__rule__"
    "weakest_modality_ranked_perp__conflict_as_contradicted__alters_potdom"
)
LOCAL_ROLE_RULE_CONFIG: str = "curated_structured_all__rule__R1_R2_R3a_R4__R2_strict"

# Approximate peak inference VRAM (GiB) on RTX 5060 Ti (0.0 for cloud APIs)
SYSTEM_VRAM_GB: dict[str, float] = {
    "alignscore": 1.6,
    "minicheck": 1.6,
    "factcg": 1.8,
    "bespoke_7b": 5.2,
    "medgemma_4b_holistic": 4.4,
    "factscore_binary": 0.0,
    "medscore_grounded": 0.0,
    "veriscore_filter_verify": 0.0,
    "safe_iterative": 0.0,
    "gpt4o_mini_holistic": 0.0,
    "gpt61_sol_holistic": 0.0,
    "gpt61_sol_sc_k5": 0.0,
    "gpt61_sol_plus_phase4": 0.0,
    "veriscore_plus_phase4": 0.0,
    "bespoke_7b_plus_phase4": 5.2,
    "local_deberta_kb_margin_p4": 1.8,
    "local_medgemma_kb_margin_p4": 4.4,
    "local_neuro_symbolic_ensemble": 6.2,
    "local_neuro_symbolic_consensus": 6.2,
    "local_neuro_symbolic_cascade": 6.2,
}


# ---------------------------------------------------------------------------
# Cache Loaders (Zero Network / Zero GPU)
# ---------------------------------------------------------------------------


def _load_jsonl_logit_cache(
    path: Path,
) -> dict[tuple[str, str], dict[str, tuple[np.ndarray, float]]]:
    """Load `(model_variant, regime) -> {claim_id: (logits_3, latency_sec)}` from JSONL."""
    out: dict[tuple[str, str], dict[str, tuple[np.ndarray, float]]] = {}
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("failed", False):
                continue
            key = (str(r["model_variant"]), str(r["regime"]))
            logits = np.array(
                [float(r["logit_sup"]), float(r["logit_ins"]), float(r["logit_con"])],
                dtype=np.float64,
            )
            lat = float(r.get("latency_sec", 0.0) or 0.0)
            out.setdefault(key, {})[str(r["claim_id"])] = (logits, lat)
    return out


def _extract_logits_and_lat(
    cids: Sequence[str],
    lmap: dict[str, tuple[np.ndarray, float]],
) -> tuple[np.ndarray, np.ndarray]:
    logits = np.stack([lmap[c][0] for c in cids], axis=0)
    lats = np.array([lmap[c][1] for c in cids], dtype=np.float64)
    return logits, lats


def _extract_symbolic_masks(
    cids: Sequence[str],
    comp_map: dict[str, dict[str, Any]],
    role_map: dict[str, dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return `(sym_sup, sym_con, sym_lat, sym_cost)` combining Task 5 + Task 6."""
    c_acc, c_flg, c_lat, c_cost = _extract_arrays(cids, comp_map)
    r_acc, r_flg, r_lat, r_cost = _extract_arrays(cids, role_map)
    sym_con = c_flg | r_flg
    sym_sup = (c_acc | r_acc) & (~sym_con)
    sym_lat = c_lat + r_lat
    sym_cost = np.maximum(c_cost, r_cost)
    return sym_sup, sym_con, sym_lat, sym_cost


def _argmax_masks(logits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    idx = np.argmax(logits, axis=1)
    return (idx == 0), (idx == 2)


def _load_comparator_pred_maps(
    config_path: Path | None,
    comp_hybrid_map: dict[str, dict[str, Any]],
    role_hybrid_map: dict[str, dict[str, Any]],
    bench: UnifiedBenchmark,
) -> dict[tuple[str, str], dict[str, Any]]:
    """Load frozen Phase 2-4 comparator predictions for exact paired tests vs GPT-6.1 Sol.

    Returns `(system_id, evidence_regime) -> dict(family, deployment_mode, pred_map)`.
    """
    p2_df = pd.read_csv(resolve_path("v2_results", "pubmed_vs_curated_predictions_csv", config_path))
    al_df = pd.read_csv(resolve_path("v2_results", "alignscore_predictions_csv", config_path))
    mg_df = pd.read_csv(resolve_path("v2_results", "medgemma_predictions_csv", config_path))
    sc_df = pd.read_csv(resolve_path("v2_results", "reasoning_sc_predictions_csv", config_path))
    fp_df = pd.read_csv(resolve_path("v2_results", "factuality_pipelines_predictions_csv", config_path))

    out: dict[tuple[str, str], dict[str, Any]] = {}

    def _df_to_map(sub: pd.DataFrame, lat_col: str = "latency_sec", cost_col: str = "cost_usd") -> dict[str, dict[str, Any]]:
        cmap: dict[str, dict[str, Any]] = {}
        for r in sub.to_dict(orient="records"):
            cmap[str(r["claim_id"])] = {
                "accepted": bool(r["accepted"]),
                "flagged": bool(r["flagged"]),
                "latency_sec": float(r.get(lat_col, 0.0) or 0.0),
                "cost_usd": float(r.get(cost_col, 0.0) or 0.0),
            }
        return cmap

    # Phase 2 checkers (both regimes)
    p2_specs = [
        ("minicheck", "default_0.5", "nli_binary", "local_gpu_0usd"),
        ("factcg", "default_0.5", "nli_binary", "local_gpu_0usd"),
        ("bespoke_7b", "default_0.5", "nli_binary", "local_gpu_0usd"),
        ("gpt4o_mini_holistic", "discrete_3class", "general_llm_holistic", "api_cloud"),
        ("gpt61_sol_holistic", "discrete_3class", "general_llm_holistic", "api_cloud"),
    ]
    for cid, tmode, fam, dep in p2_specs:
        for reg in EVIDENCE_REGIMES:
            sub = p2_df[
                (p2_df["checker_id"] == cid)
                & (p2_df["retriever_or_regime_id"] == reg)
                & (p2_df["threshold_mode"] == tmode)
            ]
            assert len(sub) == 459, f"Expected 459 rows for {cid}/{reg}, got {len(sub)}"
            out[(cid, reg)] = {"family": fam, "deployment_mode": dep, "pred_map": _df_to_map(sub)}

    # AlignScore (default_0.5)
    for reg in EVIDENCE_REGIMES:
        sub = al_df[
            (al_df["checker_id"] == "alignscore")
            & (al_df["retriever_or_regime_id"] == reg)
            & (al_df["threshold_mode"] == "default_0.5")
        ]
        assert len(sub) == 459
        out[("alignscore", reg)] = {
            "family": "alignment_metric",
            "deployment_mode": "local_gpu_0usd",
            "pred_map": _df_to_map(sub),
        }

    # MedGemma-4B off-the-shelf (Phase 3 sycophancy baseline)
    for reg in EVIDENCE_REGIMES:
        sub = mg_df[
            (mg_df["checker_id"] == "medgemma_4b_holistic")
            & (mg_df["retriever_or_regime_id"] == reg)
        ]
        assert len(sub) == 459
        out[("medgemma_4b_holistic", reg)] = {
            "family": "medical_llm_judge",
            "deployment_mode": "local_gpu_0usd",
            "pred_map": _df_to_map(sub),
        }

    # Reasoning SC k=5 (sc_majority on curated_plus_pubmed_joint covers all 459)
    sub_sc = sc_df[
        (sc_df["regime_id"] == "curated_plus_pubmed_joint")
        & (sc_df["consensus_rule"] == "sc_majority")
    ]
    assert len(sub_sc) == 459
    out[("gpt61_sol_sc_k5", "curated_plus_pubmed_joint")] = {
        "family": "reasoning_sc",
        "deployment_mode": "api_cloud",
        "pred_map": _df_to_map(sub_sc, lat_col="total_latency_sec", cost_col="total_cost_usd"),
    }

    # Factuality pipelines
    for pid, reg_list in [
        ("factscore_binary", EVIDENCE_REGIMES),
        ("medscore_grounded", EVIDENCE_REGIMES),
        ("veriscore_filter_verify", EVIDENCE_REGIMES),
        ("safe_iterative", ("dynamic_safe_search",)),
    ]:
        for reg in reg_list:
            sub = fp_df[(fp_df["pipeline_id"] == pid) & (fp_df["evidence_regime"] == reg)]
            assert len(sub) == 459
            out[(pid, reg)] = {
                "family": "factuality_pipeline",
                "deployment_mode": "api_cloud",
                "pred_map": _df_to_map(sub),
            }

    # Phase 4 integrated anchors (exact reproduction of Phase 4D Dev-selected neuro_symbolic_full)
    dev_cids = bench.dev["claim_id"].astype(str).tolist()
    dev_r_acc, dev_r_flg, _, _ = _extract_arrays(dev_cids, role_hybrid_map)
    all_cids = bench.all_claims["claim_id"].astype(str).tolist()
    all_c_acc, all_c_flg, all_c_lat, all_c_cost = _extract_arrays(all_cids, comp_hybrid_map)
    all_r_acc, all_r_flg, all_r_lat, all_r_cost = _extract_arrays(all_cids, role_hybrid_map)

    for base_id, p4_sys_id, dep in [
        ("gpt61_sol_holistic", "gpt61_sol_plus_phase4", "api_cloud"),
        ("veriscore_filter_verify", "veriscore_plus_phase4", "api_cloud"),
        ("bespoke_7b", "bespoke_7b_plus_phase4", "api_cloud"),
    ]:
        for reg in EVIDENCE_REGIMES:
            bmap = out[(base_id, reg)]["pred_map"]
            dev_t_acc, dev_t_flg, _, _ = _extract_arrays(dev_cids, bmap)
            pol = select_precedence_policy_on_train(
                bench.dev, dev_t_acc, dev_t_flg, dev_r_acc, dev_r_flg, weight_col="native_weight"
            )
            t_acc, t_flg, t_lat, t_cost = _extract_arrays(all_cids, bmap)
            s_acc, s_flg = apply_neuro_symbolic_stack(
                t_acc, t_flg, all_r_acc, all_r_flg, all_c_acc, all_c_flg, policy=pol
            )
            s_lat = t_lat + np.maximum(all_c_lat, all_r_lat)
            s_cost = t_cost + np.maximum(all_c_cost, all_r_cost)
            cmap: dict[str, dict[str, Any]] = {}
            for i, cid in enumerate(all_cids):
                cmap[cid] = {
                    "accepted": bool(s_acc[i]),
                    "flagged": bool(s_flg[i]),
                    "latency_sec": float(s_lat[i]),
                    "cost_usd": float(s_cost[i]),
                }
            out[(p4_sys_id, reg)] = {
                "family": "phase4_neuro_symbolic",
                "deployment_mode": dep,
                "pred_map": cmap,
                "dev_policy": pol,
                "base_id": base_id,
            }

    return out


# ---------------------------------------------------------------------------
# Phase 5D System Runner (Dev->Test AND Fold-Isolated 5-Fold CV)
# ---------------------------------------------------------------------------


def _run_phase5_system_on_split(
    system_id: str,
    cal_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    *,
    deb_map: dict[str, tuple[np.ndarray, float]],
    mg_map: dict[str, tuple[np.ndarray, float]],
    comp_map: dict[str, dict[str, Any]],
    role_map: dict[str, dict[str, Any]],
    bench: UnifiedBenchmark | None,
    enforce_no_test_leakage: bool,
    cal_weight_col: str | None,
    policy: str = POLICY_P2_SUPPORT_OVERLAY,
    enable_symbolic_veto: bool = True,
    use_phase4_symbolic: bool = True,
    use_margin_conformal: bool = True,
    use_prob_conformal: bool = False,
) -> dict[str, Any]:
    """Fit calibration strictly on `cal_df`, evaluate unchanged on `eval_df`."""
    cal_cids = cal_df["claim_id"].astype(str).tolist()
    ev_cids = eval_df["claim_id"].astype(str).tolist()

    z_deb_cal, _ = _extract_logits_and_lat(cal_cids, deb_map)
    z_deb_ev, lat_deb_ev = _extract_logits_and_lat(ev_cids, deb_map)
    z_mg_cal, _ = _extract_logits_and_lat(cal_cids, mg_map)
    z_mg_ev, lat_mg_ev = _extract_logits_and_lat(ev_cids, mg_map)

    sym_sup_cal, sym_con_cal, _, _ = _extract_symbolic_masks(cal_cids, comp_map, role_map)
    sym_sup_ev, sym_con_ev, lat_sym_ev, cost_sym_ev = _extract_symbolic_masks(ev_cids, comp_map, role_map)

    n_ev = len(ev_cids)
    escalation_rate = 0.0
    n_vetoed = 0
    cal_artifact: Any = None

    if system_id == "local_deberta_kb_margin_p4" or system_id.startswith("deberta_"):
        if not use_margin_conformal and not use_prob_conformal:
            n_acc, n_flg = _argmax_masks(z_deb_ev)
        elif use_prob_conformal:
            cal = calibrate_conformal_selective(
                cal_df, z_deb_cal, bench=bench, enforce_no_test_leakage=enforce_no_test_leakage,
                weight_col=cal_weight_col,
            )
            cal_artifact = cal
            p_ev = apply_temperature_scaling(z_deb_ev, cal.temperature)
            n_acc, n_flg, _ = predict_selective(p_ev, cal.primary_tau_sup, cal.primary_tau_con)
        else:
            cal = calibrate_margin_conformal_selective(
                cal_df, z_deb_cal, bench=bench, enforce_no_test_leakage=enforce_no_test_leakage,
                weight_col=cal_weight_col,
            )
            cal_artifact = cal
            ms_ev, mc_ev = compute_class_margins(z_deb_ev, cal.temperature)
            n_acc, n_flg, _ = predict_margin_selective(
                ms_ev, mc_ev, cal.primary_tau_m_sup, cal.primary_tau_m_con
            )
        if use_phase4_symbolic:
            ov = apply_bidirectional_symbolic_overlay(
                n_acc, n_flg, sym_sup_ev, sym_con_ev,
                policy=policy, enable_symbolic_veto=enable_symbolic_veto,
            )
            acc, flg, n_vetoed = ov.accepted, ov.flagged, ov.n_vetoed
            lat = lat_deb_ev + lat_sym_ev
            cost = cost_sym_ev
        else:
            acc, flg = n_acc, n_flg
            lat = lat_deb_ev
            cost = np.zeros(n_ev, dtype=np.float64)

    elif system_id == "local_medgemma_kb_margin_p4" or system_id.startswith("medgemma_"):
        if not use_margin_conformal and not use_prob_conformal:
            n_acc, n_flg = _argmax_masks(z_mg_ev)
        elif use_prob_conformal:
            cal = calibrate_conformal_selective(
                cal_df, z_mg_cal, bench=bench, enforce_no_test_leakage=enforce_no_test_leakage,
                weight_col=cal_weight_col,
            )
            cal_artifact = cal
            p_ev = apply_temperature_scaling(z_mg_ev, cal.temperature)
            n_acc, n_flg, _ = predict_selective(p_ev, cal.primary_tau_sup, cal.primary_tau_con)
        else:
            cal = calibrate_margin_conformal_selective(
                cal_df, z_mg_cal, bench=bench, enforce_no_test_leakage=enforce_no_test_leakage,
                weight_col=cal_weight_col,
            )
            cal_artifact = cal
            ms_ev, mc_ev = compute_class_margins(z_mg_ev, cal.temperature)
            n_acc, n_flg, _ = predict_margin_selective(
                ms_ev, mc_ev, cal.primary_tau_m_sup, cal.primary_tau_m_con
            )
        if use_phase4_symbolic:
            ov = apply_bidirectional_symbolic_overlay(
                n_acc, n_flg, sym_sup_ev, sym_con_ev,
                policy=policy, enable_symbolic_veto=enable_symbolic_veto,
            )
            acc, flg, n_vetoed = ov.accepted, ov.flagged, ov.n_vetoed
            lat = lat_mg_ev + lat_sym_ev
            cost = cost_sym_ev
        else:
            acc, flg = n_acc, n_flg
            lat = lat_mg_ev
            cost = np.zeros(n_ev, dtype=np.float64)
        escalation_rate = 1.0

    elif system_id in ("local_neuro_symbolic_ensemble", "cross_arch_additive_neural_only"):
        cal = calibrate_cross_arch_system(
            cal_df, z_deb_cal, z_mg_cal, mode=FUSION_MODE_ADDITIVE,
            bench=bench, enforce_no_test_leakage=enforce_no_test_leakage,
            weight_col=cal_weight_col,
        )
        cal_artifact = cal
        n_acc, n_flg, _ = predict_cross_arch_consensus(cal, z_deb_ev, z_mg_ev)
        escalation_rate = 1.0
        if use_phase4_symbolic:
            ov = apply_bidirectional_symbolic_overlay(
                n_acc, n_flg, sym_sup_ev, sym_con_ev,
                policy=policy, enable_symbolic_veto=enable_symbolic_veto,
            )
            acc, flg, n_vetoed = ov.accepted, ov.flagged, ov.n_vetoed
            lat = lat_deb_ev + lat_mg_ev + lat_sym_ev
            cost = cost_sym_ev
        else:
            acc, flg = n_acc, n_flg
            lat = lat_deb_ev + lat_mg_ev
            cost = np.zeros(n_ev, dtype=np.float64)

    elif system_id in (
        "local_neuro_symbolic_consensus",
        "cross_arch_consensus_neural_only",
        "cross_arch_consensus_p4_p1_no_veto",
        "cross_arch_consensus_p4_p2_no_veto",
    ):
        cal = calibrate_cross_arch_system(
            cal_df, z_deb_cal, z_mg_cal, mode=FUSION_MODE_CONSENSUS,
            bench=bench, enforce_no_test_leakage=enforce_no_test_leakage,
            weight_col=cal_weight_col,
        )
        cal_artifact = cal
        n_acc, n_flg, _ = predict_cross_arch_consensus(cal, z_deb_ev, z_mg_ev)
        escalation_rate = 1.0
        if use_phase4_symbolic:
            ov = apply_bidirectional_symbolic_overlay(
                n_acc, n_flg, sym_sup_ev, sym_con_ev,
                policy=policy, enable_symbolic_veto=enable_symbolic_veto,
            )
            acc, flg, n_vetoed = ov.accepted, ov.flagged, ov.n_vetoed
            lat = lat_deb_ev + lat_mg_ev + lat_sym_ev
            cost = cost_sym_ev
        else:
            acc, flg = n_acc, n_flg
            lat = lat_deb_ev + lat_mg_ev
            cost = np.zeros(n_ev, dtype=np.float64)

    elif system_id == "local_neuro_symbolic_cascade":
        cas_cal = calibrate_fast_slow_cascade(
            cal_df, z_deb_cal, z_mg_cal, sym_sup_cal, sym_con_cal,
            policy=policy, bench=bench, enforce_no_test_leakage=enforce_no_test_leakage,
            weight_col=cal_weight_col,
        )
        cal_artifact = cas_cal
        cres = predict_fast_slow_cascade(
            cas_cal, z_deb_ev, z_mg_ev, sym_sup_ev, sym_con_ev,
            policy=policy, enable_symbolic_veto=enable_symbolic_veto,
            lat_deb=lat_deb_ev, lat_mg=lat_mg_ev, lat_sym=lat_sym_ev,
        )
        acc, flg = cres.accepted, cres.flagged
        escalation_rate = cres.escalation_rate
        n_vetoed = cres.n_vetoed
        lat = lat_deb_ev + lat_sym_ev + np.where(cres.escalated_mask, lat_mg_ev, 0.0)
        cost = cost_sym_ev
    else:
        raise ValueError(f"Unknown Phase 5D system_id: {system_id!r}")

    return {
        "accepted": acc,
        "flagged": flg,
        "latency_arr": lat,
        "cost_arr": cost,
        "sec_per_claim": float(np.mean(lat)) if len(lat) else 0.0,
        "cost_usd_per_1k": float(1000.0 * np.sum(cost) / max(1, len(cost))),
        "escalation_rate": float(escalation_rate),
        "n_vetoed": int(n_vetoed),
        "cal_artifact": cal_artifact,
    }


def _evaluate_phase5_system_cv(
    system_id: str,
    cv_folds: Sequence[Any],
    *,
    deb_map: dict[str, tuple[np.ndarray, float]],
    mg_map: dict[str, tuple[np.ndarray, float]],
    comp_map: dict[str, dict[str, Any]],
    role_map: dict[str, dict[str, Any]],
    policy: str = POLICY_P2_SUPPORT_OVERLAY,
    enable_symbolic_veto: bool = True,
    use_phase4_symbolic: bool = True,
    use_margin_conformal: bool = True,
    use_prob_conformal: bool = False,
) -> dict[str, Any]:
    """Run strictly fold-isolated 5-fold drug-disjoint CV (`n=429`) for a Phase 5 system."""
    oof_dfs: list[pd.DataFrame] = []
    oof_acc_parts: list[np.ndarray] = []
    oof_flg_parts: list[np.ndarray] = []
    oof_lat_parts: list[np.ndarray] = []
    oof_cost_parts: list[np.ndarray] = []
    fold_esc: list[float] = []
    fold_covs: list[float] = []
    fold_precs: list[float] = []
    fold_pair_covs: list[float] = []
    fold_fsens: list[float] = []
    total_vetoed = 0

    for fold in cv_folds:
        if fold.train_drugs & fold.test_drugs:
            raise AssertionError(f"Fold {fold.fold_index} violated drug disjointness!")
        tr_df = _add_cv_weight(fold.train_df)
        te_df = _add_cv_weight(fold.test_df)

        res = _run_phase5_system_on_split(
            system_id,
            tr_df,
            te_df,
            deb_map=deb_map,
            mg_map=mg_map,
            comp_map=comp_map,
            role_map=role_map,
            bench=None,
            enforce_no_test_leakage=False,
            cal_weight_col="cv_weight",
            policy=policy,
            enable_symbolic_veto=enable_symbolic_veto,
            use_phase4_symbolic=use_phase4_symbolic,
            use_margin_conformal=use_margin_conformal,
            use_prob_conformal=use_prob_conformal,
        )
        oof_dfs.append(te_df)
        oof_acc_parts.append(res["accepted"])
        oof_flg_parts.append(res["flagged"])
        oof_lat_parts.append(res["latency_arr"])
        oof_cost_parts.append(res["cost_arr"])
        fold_esc.append(res["escalation_rate"])
        total_vetoed += res["n_vetoed"]

        fm = evaluate_predictions(te_df, res["accepted"], res["flagged"], weight_col="cv_weight")
        fold_covs.append(float(fm["coverage"] or 0.0))
        if fm["precision"] is not None:
            fold_precs.append(float(fm["precision"]))
        if fm["coverage_pair_interaction"] is not None:
            fold_pair_covs.append(float(fm["coverage_pair_interaction"]))
        if fm["false_sensitivity"] is not None:
            fold_fsens.append(float(fm["false_sensitivity"]))

    oof_df = pd.concat(oof_dfs, ignore_index=True)
    oof_acc = np.concatenate(oof_acc_parts)
    oof_flg = np.concatenate(oof_flg_parts)
    oof_lat = np.concatenate(oof_lat_parts)
    oof_cost = np.concatenate(oof_cost_parts)
    oof_metrics = evaluate_predictions(oof_df, oof_acc, oof_flg, weight_col="cv_weight")

    return {
        "oof_df": oof_df,
        "oof_acc": oof_acc,
        "oof_flg": oof_flg,
        "metrics": oof_metrics,
        "escalation_rate": float(np.mean(fold_esc)),
        "sec_per_claim": float(np.mean(oof_lat)),
        "cost_usd_per_1k": float(1000.0 * np.sum(oof_cost) / max(1, len(oof_cost))),
        "n_vetoed": total_vetoed,
        "fold_cov_min": float(min(fold_covs)),
        "fold_cov_max": float(max(fold_covs)),
        "fold_cov_std": float(np.std(fold_covs, ddof=0)),
        "fold_prec_min": float(min(fold_precs)) if fold_precs else np.nan,
        "fold_prec_max": float(max(fold_precs)) if fold_precs else np.nan,
        "fold_prec_std": float(np.std(fold_precs, ddof=0)) if fold_precs else np.nan,
        "fold_pair_cov_min": float(min(fold_pair_covs)) if fold_pair_covs else 0.0,
        "fold_pair_cov_max": float(max(fold_pair_covs)) if fold_pair_covs else 0.0,
        "fold_pair_cov_std": float(np.std(fold_pair_covs, ddof=0)) if fold_pair_covs else 0.0,
        "fold_false_sens_min": float(min(fold_fsens)) if fold_fsens else 0.0,
        "fold_false_sens_max": float(max(fold_fsens)) if fold_fsens else 0.0,
        "fold_false_sens_std": float(np.std(fold_fsens, ddof=0)) if fold_fsens else 0.0,
    }


def _evaluate_phase5_on_exam(
    system_id: str,
    dev_cal_artifact: Any,
    exam_packs: Sequence[AdversarialExamPack],
    deb_exam_map: dict[str, tuple[np.ndarray, float]],
    mg_exam_map: dict[str, tuple[np.ndarray, float]],
    comp_map: dict[str, dict[str, Any]],
    role_map: dict[str, dict[str, Any]],
    *,
    policy: str = POLICY_P2_SUPPORT_OVERLAY,
    enable_symbolic_veto: bool = True,
    use_phase4_symbolic: bool = True,
    use_margin_conformal: bool = True,
    use_prob_conformal: bool = False,
) -> dict[str, Any]:
    """Evaluate a Phase 5 system on the 126-item adversarial exam using frozen Dev curated_only calibration."""
    exam_df = packs_to_dataframe(exam_packs)
    eids = [str(p.item_id) for p in exam_packs]
    z_deb, lat_deb = _extract_logits_and_lat(eids, deb_exam_map)
    z_mg, lat_mg = _extract_logits_and_lat(eids, mg_exam_map)
    sym_sup, sym_con, lat_sym, cost_sym = _extract_symbolic_masks(eids, comp_map, role_map)
    n = len(eids)

    if system_id == "local_deberta_kb_margin_p4" or system_id.startswith("deberta_"):
        if not use_margin_conformal and not use_prob_conformal:
            n_acc, n_flg = _argmax_masks(z_deb)
        elif use_prob_conformal:
            p = apply_temperature_scaling(z_deb, dev_cal_artifact.temperature)
            n_acc, n_flg, _ = predict_selective(p, dev_cal_artifact.primary_tau_sup, dev_cal_artifact.primary_tau_con)
        else:
            ms, mc = compute_class_margins(z_deb, dev_cal_artifact.temperature)
            n_acc, n_flg, _ = predict_margin_selective(
                ms, mc, dev_cal_artifact.primary_tau_m_sup, dev_cal_artifact.primary_tau_m_con
            )
        if use_phase4_symbolic:
            ov = apply_bidirectional_symbolic_overlay(
                n_acc, n_flg, sym_sup, sym_con, policy=policy, enable_symbolic_veto=enable_symbolic_veto
            )
            acc, flg = ov.accepted, ov.flagged
            lat, cost = lat_deb + lat_sym, cost_sym
        else:
            acc, flg = n_acc, n_flg
            lat, cost = lat_deb, np.zeros(n, dtype=np.float64)

    elif system_id == "local_medgemma_kb_margin_p4" or system_id.startswith("medgemma_"):
        if not use_margin_conformal and not use_prob_conformal:
            n_acc, n_flg = _argmax_masks(z_mg)
        elif use_prob_conformal:
            p = apply_temperature_scaling(z_mg, dev_cal_artifact.temperature)
            n_acc, n_flg, _ = predict_selective(p, dev_cal_artifact.primary_tau_sup, dev_cal_artifact.primary_tau_con)
        else:
            ms, mc = compute_class_margins(z_mg, dev_cal_artifact.temperature)
            n_acc, n_flg, _ = predict_margin_selective(
                ms, mc, dev_cal_artifact.primary_tau_m_sup, dev_cal_artifact.primary_tau_m_con
            )
        if use_phase4_symbolic:
            ov = apply_bidirectional_symbolic_overlay(
                n_acc, n_flg, sym_sup, sym_con, policy=policy, enable_symbolic_veto=enable_symbolic_veto
            )
            acc, flg = ov.accepted, ov.flagged
            lat, cost = lat_mg + lat_sym, cost_sym
        else:
            acc, flg = n_acc, n_flg
            lat, cost = lat_mg, np.zeros(n, dtype=np.float64)

    elif system_id in (
        "local_neuro_symbolic_ensemble",
        "cross_arch_additive_neural_only",
        "local_neuro_symbolic_consensus",
        "cross_arch_consensus_neural_only",
        "cross_arch_consensus_p4_p1_no_veto",
        "cross_arch_consensus_p4_p2_no_veto",
    ):
        n_acc, n_flg, _ = predict_cross_arch_consensus(dev_cal_artifact, z_deb, z_mg)
        if use_phase4_symbolic:
            ov = apply_bidirectional_symbolic_overlay(
                n_acc, n_flg, sym_sup, sym_con, policy=policy, enable_symbolic_veto=enable_symbolic_veto
            )
            acc, flg = ov.accepted, ov.flagged
            lat, cost = lat_deb + lat_mg + lat_sym, cost_sym
        else:
            acc, flg = n_acc, n_flg
            lat, cost = lat_deb + lat_mg, np.zeros(n, dtype=np.float64)

    elif system_id == "local_neuro_symbolic_cascade":
        cres = predict_fast_slow_cascade(
            dev_cal_artifact, z_deb, z_mg, sym_sup, sym_con,
            policy=policy, enable_symbolic_veto=enable_symbolic_veto,
            lat_deb=lat_deb, lat_mg=lat_mg, lat_sym=lat_sym,
        )
        acc, flg = cres.accepted, cres.flagged
        lat = lat_deb + lat_sym + np.where(cres.escalated_mask, lat_mg, 0.0)
        cost = cost_sym
    else:
        raise ValueError(f"Unknown exam system_id: {system_id!r}")

    return evaluate_adversarial_exam(
        exam_df,
        acc,
        flg,
        comparator_id=system_id,
        model_name=system_id,
        threshold_or_rule=f"{policy}|veto={enable_symbolic_veto}|p4={use_phase4_symbolic}",
        latencies=lat,
        costs=cost,
    )


# ---------------------------------------------------------------------------
# Refutable Ceiling Phase 5 Audit (45 Audited False Claims)
# ---------------------------------------------------------------------------


def _evaluate_refutable_ceiling(
    ceiling_df: pd.DataFrame,
    system_id: str,
    evidence_regime: str,
    flagged_by_cid: dict[str, bool],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    sets = [
        ("A_dev", ceiling_df[ceiling_df["set"] == "A"]),
        ("B_test_random", ceiling_df[ceiling_df["set"] == "B"]),
        ("A_plus_B", ceiling_df),
    ]
    cats = [
        ("REFUTED", lambda d: d["category"] == "REFUTED"),
        ("ROLE_CONFLICT", lambda d: d["category"] == "ROLE_CONFLICT"),
        ("NOT_REFUTABLE", lambda d: d["category"] == "NOT_REFUTABLE"),
        ("ALL_REFUTABLE", lambda d: d["category"].isin(["REFUTED", "ROLE_CONFLICT"])),
        ("ALL_FALSE", lambda d: pd.Series(True, index=d.index)),
    ]
    for set_name, sdf in sets:
        for cat_name, pred_fn in cats:
            sub = sdf[pred_fn(sdf)]
            n = len(sub)
            n_flg = sum(1 for cid in sub["claim_id"].astype(str) if flagged_by_cid.get(cid, False))
            rec = float(n_flg / n) if n > 0 else 0.0
            _, ci_lo, ci_hi = wilson_ci(n_flg, n) if n > 0 else (0.0, 0.0, 0.0)
            rows.append(
                {
                    "system_id": system_id,
                    "evidence_regime": evidence_regime,
                    "ceiling_set": set_name,
                    "category": cat_name,
                    "n_items": int(n),
                    "n_flagged": int(n_flg),
                    "recall": round(rec, 6),
                    "recall_ci_low": round(float(ci_lo), 6),
                    "recall_ci_high": round(float(ci_hi), 6),
                }
            )
    return rows


# ---------------------------------------------------------------------------
# Helper: Paired Stats vs GPT-6.1 Sol (k=1)
# ---------------------------------------------------------------------------


def _paired_vs_gpt61(
    df: pd.DataFrame,
    ref_acc: np.ndarray,
    ref_flg: np.ndarray,
    alt_acc: np.ndarray,
    alt_flg: np.ndarray,
    *,
    weight_col: str | None,
    n_resamples: int,
    seed: int,
    is_same_as_ref: bool = False,
) -> dict[str, float]:
    if is_same_as_ref:
        return {
            "delta_cov_vs_gpt61": 0.0,
            "delta_cov_ci_low": 0.0,
            "delta_cov_ci_high": 0.0,
            "mcnemar_p_cov_vs_gpt61": 1.0,
            "delta_false_sens_vs_gpt61": 0.0,
            "delta_false_sens_ci_low": 0.0,
            "delta_false_sens_ci_high": 0.0,
            "mcnemar_p_false_sens_vs_gpt61": 1.0,
        }
    boot_cov = paired_cluster_bootstrap(
        df, ref_acc, alt_acc, weight_col=weight_col, n_resamples=n_resamples, seed=seed
    )
    boot_fs = paired_false_sensitivity_bootstrap(
        df, ref_flg, alt_flg, weight_col=weight_col, n_resamples=n_resamples, seed=seed
    )
    return {
        "delta_cov_vs_gpt61": float(boot_cov["delta_cov"] or 0.0),
        "delta_cov_ci_low": float(boot_cov["delta_cov_ci_low"] or 0.0),
        "delta_cov_ci_high": float(boot_cov["delta_cov_ci_high"] or 0.0),
        "mcnemar_p_cov_vs_gpt61": float(boot_cov["mcnemar_p"] if boot_cov["mcnemar_p"] is not None else 1.0),
        "delta_false_sens_vs_gpt61": float(boot_fs["delta_false_sens"] or 0.0),
        "delta_false_sens_ci_low": float(boot_fs["delta_false_sens_ci_low"] or 0.0),
        "delta_false_sens_ci_high": float(boot_fs["delta_false_sens_ci_high"] or 0.0),
        "mcnemar_p_false_sens_vs_gpt61": float(boot_fs["mcnemar_p_false_sens"] if boot_fs["mcnemar_p_false_sens"] is not None else 1.0),
    }


def _merge_scifact_csv(csv_path: Path, new_rows: list[dict[str, Any]]) -> pd.DataFrame:
    new_df = pd.DataFrame(new_rows, columns=list(SCIFACT_EVAL_COLUMNS))
    if csv_path.exists():
        old_df = pd.read_csv(csv_path)
        new_keys = set(zip(new_df["model_id"].astype(str), new_df["input_mode"].astype(str)))
        keep = [
            (str(m), str(im)) not in new_keys
            for m, im in zip(old_df["model_id"], old_df["input_mode"])
        ]
        merged = pd.concat([old_df.loc[keep], new_df], ignore_index=True)
    else:
        merged = new_df
    merged = merged.reindex(columns=list(SCIFACT_EVAL_COLUMNS))
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(csv_path, index=False)
    return merged


# ---------------------------------------------------------------------------
# Main Evaluation Runner
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Phase 5D: Final Bidirectional Neuro-Symbolic Auditor Evaluation & Master Tables."
    )
    parser.add_argument("--config", type=Path, default=None, help="Optional config/paths.yaml override.")
    parser.add_argument("--n-resamples", type=int, default=10_000, help="Bootstrap resamples (default: 10000).")
    parser.add_argument("--seed", type=int, default=42, help="Bootstrap RNG seed (default: 42).")
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    bench = load_benchmark(config_path=args.config)
    cv_folds = bench.cv_folds(n_folds=5)
    exam_packs = load_or_build_adversarial_exam_packs(config_path=args.config)
    scifact_dev_records, _ = load_scifact_pairs(resolve_path("raw", "scifact_dir", args.config), split="dev")

    # Hard anti-leakage verification on Dev before any calibration
    dev_drugs = set(bench.dev["drug_a_id"].dropna().astype(str)) | set(
        bench.dev["drug_b_id"].dropna().astype(str)
    )
    dev_drugs.discard("")
    bench.assert_no_test_drug_leakage(dev_drugs)

    print("[Phase 5D] Loading frozen Phase 2-5 caches ($0.00 API spend)...", flush=True)
    enc_cache = _load_jsonl_logit_cache(resolve_path("v2_caches", "phase5_encoder_preds_jsonl", args.config))
    ql_cache = _load_jsonl_logit_cache(resolve_path("v2_caches", "phase5_medgemma_qlora_preds_jsonl", args.config))

    # Load frozen Phase 4 symbolic predictions:
    #  - Local `__rule__` (`$0.00/1k`, `~0.0005s/claim`) for 100% local Phase 5D auditors
    #  - Dev-selected `__hybrid__` for exact Phase 4 anchor reproduction (`GPT-6.1 Sol + Phase 4`)
    comp_eval_df = pd.read_csv(resolve_path("v2_results", "compositional_eval_csv", args.config))
    comp_pred_df = pd.read_csv(resolve_path("v2_results", "compositional_predictions_csv", args.config))
    role_eval_df = pd.read_csv(resolve_path("v2_results", "role_consistency_eval_csv", args.config))
    role_pred_df = pd.read_csv(resolve_path("v2_results", "role_consistency_predictions_csv", args.config))

    comp_hybrid_cfg = str(comp_eval_df.loc[comp_eval_df["is_dev_selected"] == True, "config_id"].iloc[0])
    role_hybrid_cfg = str(role_eval_df.loc[role_eval_df["is_dev_selected"] == True, "config_id"].iloc[0])

    comp_local_map = _load_phase4_pred_map(comp_pred_df, LOCAL_COMP_RULE_CONFIG)
    role_local_map = _load_phase4_pred_map(role_pred_df, LOCAL_ROLE_RULE_CONFIG)
    comp_hybrid_map = _load_phase4_pred_map(comp_pred_df, comp_hybrid_cfg)
    role_hybrid_map = _load_phase4_pred_map(role_pred_df, role_hybrid_cfg)

    comp_maps = _load_comparator_pred_maps(args.config, comp_hybrid_map, role_hybrid_map, bench)

    # Load retrieval latency diagnostics & Phase 3/4 adversarial exam baselines
    ret_diag = pd.read_csv(resolve_path("v2_results", "pubmed_retrieval_diagnostics_csv", args.config))
    ret_ms_by_regime = {
        str(reg): float(grp["latency_ms"].mean())
        for reg, grp in ret_diag.groupby("regime_id")
    }
    ret_ms_by_regime["dynamic_safe_search"] = ret_ms_by_regime.get("curated_plus_pubmed_joint", 125.65)

    p3_exam_df = pd.read_csv(resolve_path("v2_results", "adversarial_exam_comparators_csv", args.config))
    p4_exam_df = pd.read_csv(resolve_path("v2_results", "phase4_adversarial_exam_csv", args.config))

    def _lookup_baseline_exam(sys_id: str) -> tuple[float, float]:
        if sys_id == "gpt61_sol_sc_k5":
            sys_id = "gpt61_sol_holistic"
        if sys_id == "gpt61_sol_plus_phase4":
            sub = p4_exam_df[p4_exam_df["comparator_id"] == "gpt61_sol_holistic__neuro_symbolic_full"]
            return float(sub["false_accept_rate"].iloc[0]), float(sub["contradiction_catch_rate"].iloc[0])
        if sys_id == "veriscore_plus_phase4":
            sub = p4_exam_df[p4_exam_df["comparator_id"] == "veriscore_filter_verify__neuro_symbolic_full"]
            return float(sub["false_accept_rate"].iloc[0]), float(sub["contradiction_catch_rate"].iloc[0])
        if sys_id == "bespoke_7b_plus_phase4":
            sub = p4_exam_df[p4_exam_df["comparator_id"] == "bespoke_7b__neuro_symbolic_full"]
            return float(sub["false_accept_rate"].iloc[0]), float(sub["contradiction_catch_rate"].iloc[0])
        sub = p3_exam_df[p3_exam_df["comparator_id"] == sys_id]
        if len(sub) > 1 and "threshold_or_rule" in sub.columns:
            sub_def = sub[sub["threshold_or_rule"].isin(["default_0.5", "discrete_3class", "binary_prompt"])]
            if len(sub_def):
                sub = sub_def
        if len(sub):
            return float(sub["false_accept_rate"].iloc[0]), float(sub["contradiction_catch_rate"].iloc[0])
        return (np.nan, np.nan)

    # -----------------------------------------------------------------------
    # 1. External SciFact Evaluation for Phase 5D Cross-Arch Ensembles
    # -----------------------------------------------------------------------
    sf_gold = [str(r["label"]) for r in scifact_dev_records]
    sf_cids = [f"scifact_dev:{r['scifact_claim_id']}:{r['doc_id']}:{i}" for i, r in enumerate(scifact_dev_records)]
    z_deb_sf, lat_deb_sf = _extract_logits_and_lat(sf_cids, enc_cache[("deberta_v3_large_prose_plus_kb", "scifact_dev")])
    z_mg_sf, lat_mg_sf = _extract_logits_and_lat(sf_cids, ql_cache[("medgemma_4b_qlora_prose_plus_kb", "scifact_dev")])

    # Use Dev curated_plus_pubmed_joint calibrated temperatures & fusion weight (zero SciFact dev tuning!)
    dev_cids = bench.dev["claim_id"].astype(str).tolist()
    z_deb_dev_jp, _ = _extract_logits_and_lat(dev_cids, enc_cache[("deberta_v3_large_prose_plus_kb", "curated_plus_pubmed_joint")])
    z_mg_dev_jp, _ = _extract_logits_and_lat(dev_cids, ql_cache[("medgemma_4b_qlora_prose_plus_kb", "curated_plus_pubmed_joint")])
    cal_ens_jp_dev = calibrate_cross_arch_system(
        bench.dev, z_deb_dev_jp, z_mg_dev_jp, mode=FUSION_MODE_ADDITIVE,
        bench=bench, enforce_no_test_leakage=True, weight_col="native_weight",
    )
    z_ens_sf = fuse_temperature_scaled_logits(
        z_deb_sf, z_mg_sf, cal_ens_jp_dev.temp_deb, cal_ens_jp_dev.temp_mg, cal_ens_jp_dev.w_deb
    )
    sf_pred_ens = [CANONICAL_ID2LABEL[int(i)] for i in np.argmax(z_ens_sf, axis=1)]

    # Asymmetric consensus on SciFact: CONTRADICTED requires both models' positive contradiction margin
    _, m_con_deb_sf = compute_class_margins(z_deb_sf, cal_ens_jp_dev.temp_deb)
    _, m_con_mg_sf = compute_class_margins(z_mg_sf, cal_ens_jp_dev.temp_mg)
    sf_pred_cons = []
    for i in range(len(sf_cids)):
        if m_con_deb_sf[i] > 0.0 and m_con_mg_sf[i] > 0.0:
            sf_pred_cons.append("CONTRADICTED")
        elif z_ens_sf[i, 0] > z_ens_sf[i, 1] and z_ens_sf[i, 0] > z_ens_sf[i, 2]:
            sf_pred_cons.append("SUPPORTED")
        else:
            sf_pred_cons.append("INSUFFICIENT")

    sf_new_rows = [
        {
            col: evaluate_scifact_predictions(
                sf_gold, sf_pred_ens,
                model_id="local_neuro_symbolic_ensemble",
                backbone="deberta_v3_large+medgemma_4b_qlora",
                input_mode="prose_plus_kb",
                sec_per_claim=float(np.mean(lat_deb_sf + lat_mg_sf)),
                cost_usd_per_1k=0.0,
            )[col]
            for col in SCIFACT_EVAL_COLUMNS
        },
        {
            col: evaluate_scifact_predictions(
                sf_gold, sf_pred_cons,
                model_id="local_neuro_symbolic_consensus",
                backbone="deberta_v3_large+medgemma_4b_qlora",
                input_mode="prose_plus_kb",
                sec_per_claim=float(np.mean(lat_deb_sf + lat_mg_sf)),
                cost_usd_per_1k=0.0,
            )[col]
            for col in SCIFACT_EVAL_COLUMNS
        },
    ]
    sf_path = resolve_path("v2_results", "scifact_external_eval_csv", args.config)
    sf_df = _merge_scifact_csv(sf_path, sf_new_rows)
    sf_f1_by_model = {
        (str(r["model_id"]), str(r["input_mode"])): float(r["macro_f1"])
        for r in sf_df.to_dict(orient="records")
    }

    # -----------------------------------------------------------------------
    # 2. Evaluate the 5 Core Phase 5D Local Bidirectional Neuro-Symbolic Auditors
    # -----------------------------------------------------------------------
    phase5_systems: list[str] = [
        "local_deberta_kb_margin_p4",
        "local_medgemma_kb_margin_p4",
        "local_neuro_symbolic_ensemble",
        "local_neuro_symbolic_consensus",
        "local_neuro_symbolic_cascade",
    ]
    scifact_f1_for_p5 = {
        "local_deberta_kb_margin_p4": sf_f1_by_model[("deberta_v3_large_prose_plus_kb", "prose_plus_kb")],
        "local_medgemma_kb_margin_p4": sf_f1_by_model[("medgemma_4b_qlora_prose_plus_kb", "prose_plus_kb")],
        "local_neuro_symbolic_ensemble": sf_f1_by_model[("local_neuro_symbolic_ensemble", "prose_plus_kb")],
        "local_neuro_symbolic_consensus": sf_f1_by_model[("local_neuro_symbolic_consensus", "prose_plus_kb")],
        "local_neuro_symbolic_cascade": sf_f1_by_model[("local_neuro_symbolic_consensus", "prose_plus_kb")],
    }

    eval_slices: list[tuple[str, pd.DataFrame, str | None]] = [
        ("dev", bench.dev, "native_weight"),
        ("test_random", bench.test_random, None),
        ("test_weighted", bench.test_weighted, "combined_test_weight"),
        ("test_full", bench.test_full, None),
    ]

    # Pre-run Phase 5D systems on all splits, CV, and adversarial exam
    p5_split_results: dict[tuple[str, str, str], dict[str, Any]] = {}
    p5_cv_results: dict[tuple[str, str], dict[str, Any]] = {}
    p5_exam_rows: dict[str, dict[str, Any]] = {}

    for reg in EVIDENCE_REGIMES:
        deb_m = enc_cache[("deberta_v3_large_prose_plus_kb", reg)]
        mg_m = ql_cache[("medgemma_4b_qlora_prose_plus_kb", reg)]
        for sys_id in phase5_systems:
            for split_name, sdf, _ in eval_slices:
                res = _run_phase5_system_on_split(
                    sys_id, bench.dev, sdf,
                    deb_map=deb_m, mg_map=mg_m,
                    comp_map=comp_local_map, role_map=role_local_map,
                    bench=bench, enforce_no_test_leakage=True, cal_weight_col="native_weight",
                )
                p5_split_results[(sys_id, reg, split_name)] = res
                if reg == "curated_only" and split_name == "dev":
                    # Freeze Dev curated_only calibration for the 126-item adversarial exam
                    p5_exam_rows[sys_id] = _evaluate_phase5_on_exam(
                        sys_id, res["cal_artifact"], exam_packs,
                        enc_cache[("deberta_v3_large_prose_plus_kb", "adversarial_exam")],
                        ql_cache[("medgemma_4b_qlora_prose_plus_kb", "adversarial_exam")],
                        comp_local_map, role_local_map,
                    )
            p5_cv_results[(sys_id, reg)] = _evaluate_phase5_system_cv(
                sys_id, cv_folds,
                deb_map=deb_m, mg_map=mg_m,
                comp_map=comp_local_map, role_map=role_local_map,
            )

    # Print key Dev calibration artifacts cleanly
    print("\n[Phase 5D] Frozen Dev Calibration Parameters (curated_plus_pubmed_joint):", flush=True)
    for sys_id in phase5_systems:
        art = p5_split_results[(sys_id, "curated_plus_pubmed_joint", "dev")]["cal_artifact"]
        if sys_id == "local_neuro_symbolic_cascade":
            cc = art.consensus_cal
            print(
                f"  {sys_id}: w_deb={cc.w_deb:.2f}, T_deb={cc.temp_deb:.3f}, T_mg={cc.temp_mg:.3f}, "
                f"tau_low={art.tau_low_sup:.3f}, tau_high={art.tau_high_sup:.3f}, "
                f"tau_con_trig={art.tau_con_trigger:.3f}, dev_esc={art.cal_escalation_rate:.3f}",
                flush=True,
            )
        elif hasattr(art, "margin_cal"):
            mc = art.margin_cal
            print(
                f"  {sys_id}: w_deb={art.w_deb:.2f}, T_deb={art.temp_deb:.3f}, T_mg={art.temp_mg:.3f}, "
                f"tau_m_sup={mc.primary_tau_m_sup:.3f}, tau_m_con={mc.primary_tau_m_con:.3f}",
                flush=True,
            )
        else:
            print(
                f"  {sys_id}: T={art.temperature:.3f}, "
                f"tau_m_sup={art.primary_tau_m_sup:.3f}, tau_m_con={art.primary_tau_m_con:.3f}",
                flush=True,
            )

    # -----------------------------------------------------------------------
    # 3. Build Master `final_summary_table.csv` & `phase5_5fold_cv_summary.csv`
    # -----------------------------------------------------------------------
    print("\n[Phase 5D] Running paired McNemar & 10k drug-pair cluster bootstraps vs GPT-6.1 Sol...", flush=True)
    summary_rows: list[dict[str, Any]] = []
    cv_summary_rows: list[dict[str, Any]] = []

    # Ordered list of (system_id, evidence_regime) for final_summary_table.csv
    comparator_entries: list[tuple[str, str]] = [
        # All 15 Phase 2-4 comparators on curated_plus_pubmed_joint (or dynamic_safe_search)
        ("alignscore", "curated_plus_pubmed_joint"),
        ("minicheck", "curated_plus_pubmed_joint"),
        ("factcg", "curated_plus_pubmed_joint"),
        ("bespoke_7b", "curated_plus_pubmed_joint"),
        ("medgemma_4b_holistic", "curated_plus_pubmed_joint"),
        ("factscore_binary", "curated_plus_pubmed_joint"),
        ("medscore_grounded", "curated_plus_pubmed_joint"),
        ("veriscore_filter_verify", "curated_plus_pubmed_joint"),
        ("safe_iterative", "dynamic_safe_search"),
        ("gpt4o_mini_holistic", "curated_plus_pubmed_joint"),
        ("gpt61_sol_holistic", "curated_plus_pubmed_joint"),
        ("gpt61_sol_sc_k5", "curated_plus_pubmed_joint"),
        ("bespoke_7b_plus_phase4", "curated_plus_pubmed_joint"),
        ("veriscore_plus_phase4", "curated_plus_pubmed_joint"),
        ("gpt61_sol_plus_phase4", "curated_plus_pubmed_joint"),
        # Key curated_only anchors for cross-regime reference
        ("medgemma_4b_holistic", "curated_only"),
        ("gpt61_sol_holistic", "curated_only"),
        ("gpt61_sol_plus_phase4", "curated_only"),
    ]

    # Precompute GPT-6.1 Sol (k=1) reference masks for each (regime, split) and CV OOF
    oof_dfs_ref = [_add_cv_weight(f.test_df) for f in cv_folds]
    oof_df_all = pd.concat(oof_dfs_ref, ignore_index=True)
    oof_cids_all = oof_df_all["claim_id"].astype(str).tolist()
    oof_is_pair = oof_df_all["claim_type"].to_numpy() == "pair_interaction"
    oof_is_false = oof_df_all["label"].to_numpy() == "FALSE"

    gpt61_ref_split: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    gpt61_ref_cv: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for reg in EVIDENCE_REGIMES:
        gmap = comp_maps[("gpt61_sol_holistic", reg)]["pred_map"]
        for split_name, sdf, _ in eval_slices:
            cids = sdf["claim_id"].astype(str).tolist()
            ga, gf, _, _ = _extract_arrays(cids, gmap)
            gpt61_ref_split[(reg, split_name)] = (ga, gf)
        ga_cv, gf_cv, _, _ = _extract_arrays(oof_cids_all, gmap)
        gpt61_ref_cv[reg] = (ga_cv, gf_cv)

    # 3A. Add Phase 2-4 comparators to `final_summary_table.csv` (and key anchors to `phase5_5fold_cv_summary.csv`)
    cv_anchor_ids = {
        "alignscore", "minicheck", "factcg", "bespoke_7b", "medgemma_4b_holistic",
        "factscore_binary", "medscore_grounded", "veriscore_filter_verify", "safe_iterative",
        "gpt4o_mini_holistic", "gpt61_sol_holistic", "gpt61_sol_sc_k5",
        "bespoke_7b_plus_phase4", "veriscore_plus_phase4", "gpt61_sol_plus_phase4",
    }

    for sys_id, reg in comparator_entries:
        info = comp_maps[(sys_id, reg)]
        pmap = info["pred_map"]
        ref_reg = reg if reg in EVIDENCE_REGIMES else "curated_plus_pubmed_joint"
        ex_far, ex_catch = _lookup_baseline_exam(sys_id)
        is_ref = sys_id == "gpt61_sol_holistic"

        for split_name, sdf, wcol in eval_slices:
            cids = sdf["claim_id"].astype(str).tolist()
            acc, flg, lat, cost = _extract_arrays(cids, pmap)
            metrics = evaluate_predictions(sdf, acc, flg, weight_col=wcol)
            ref_acc, ref_flg = gpt61_ref_split[(ref_reg, split_name)]
            paired = _paired_vs_gpt61(
                sdf, ref_acc, ref_flg, acc, flg,
                weight_col=wcol, n_resamples=args.n_resamples, seed=args.seed, is_same_as_ref=is_ref,
            )
            summary_rows.append(
                {
                    "system_id": sys_id,
                    "family": info["family"],
                    "deployment_mode": info["deployment_mode"],
                    "evidence_regime": reg,
                    "eval_split": split_name,
                    "weight_col": wcol or "unweighted",
                    "escalation_rate": 1.0,
                    **metrics,
                    **paired,
                    "exam_far": ex_far,
                    "exam_catch": ex_catch,
                    "scifact_macro_f1": np.nan,
                    "sec_per_claim": round(float(np.mean(lat)), 6),
                    "cost_usd_per_1k": round(float(1000.0 * np.sum(cost) / max(1, len(cost))), 4),
                }
            )

        # 5-fold CV for comparator (for Phase 4 anchors, re-select policy strictly per fold!)
        fold_covs, fold_precs, fold_pcovs, fold_fsens = [], [], [], []
        oof_acc_parts, oof_flg_parts, oof_lat_parts, oof_cost_parts = [], [], [], []
        for fold, te_df in zip(cv_folds, oof_dfs_ref):
            te_cids = te_df["claim_id"].astype(str).tolist()
            if info["family"] == "phase4_neuro_symbolic":
                tr_df = _add_cv_weight(fold.train_df)
                tr_cids = tr_df["claim_id"].astype(str).tolist()
                bmap = comp_maps[(info["base_id"], reg)]["pred_map"]
                tr_ta, tr_tf, _, _ = _extract_arrays(tr_cids, bmap)
                tr_ra, tr_rf, _, _ = _extract_arrays(tr_cids, role_hybrid_map)
                pol_f = select_precedence_policy_on_train(tr_df, tr_ta, tr_tf, tr_ra, tr_rf, weight_col="cv_weight")
                te_ta, te_tf, te_tl, te_tc = _extract_arrays(te_cids, bmap)
                te_ca, te_cf, te_cl, te_cc = _extract_arrays(te_cids, comp_hybrid_map)
                te_ra, te_rf, te_rl, te_rc = _extract_arrays(te_cids, role_hybrid_map)
                fa, ff = apply_neuro_symbolic_stack(te_ta, te_tf, te_ra, te_rf, te_ca, te_cf, policy=pol_f)
                fl = te_tl + np.maximum(te_cl, te_rl)
                fc = te_tc + np.maximum(te_cc, te_rc)
            else:
                fa, ff, fl, fc = _extract_arrays(te_cids, pmap)
            oof_acc_parts.append(fa)
            oof_flg_parts.append(ff)
            oof_lat_parts.append(fl)
            oof_cost_parts.append(fc)
            fm = evaluate_predictions(te_df, fa, ff, weight_col="cv_weight")
            fold_covs.append(float(fm["coverage"] or 0.0))
            if fm["precision"] is not None:
                fold_precs.append(float(fm["precision"]))
            if fm["coverage_pair_interaction"] is not None:
                fold_pcovs.append(float(fm["coverage_pair_interaction"]))
            if fm["false_sensitivity"] is not None:
                fold_fsens.append(float(fm["false_sensitivity"]))

        cv_acc = np.concatenate(oof_acc_parts)
        cv_flg = np.concatenate(oof_flg_parts)
        cv_lat = np.concatenate(oof_lat_parts)
        cv_cost = np.concatenate(oof_cost_parts)
        cv_m = evaluate_predictions(oof_df_all, cv_acc, cv_flg, weight_col="cv_weight")
        ref_cv_acc, ref_cv_flg = gpt61_ref_cv[ref_reg]
        paired_cv = _paired_vs_gpt61(
            oof_df_all, ref_cv_acc, ref_cv_flg, cv_acc, cv_flg,
            weight_col="cv_weight", n_resamples=args.n_resamples, seed=args.seed, is_same_as_ref=is_ref,
        )
        summary_rows.append(
            {
                "system_id": sys_id,
                "family": info["family"],
                "deployment_mode": info["deployment_mode"],
                "evidence_regime": reg,
                "eval_split": "cv_5fold",
                "weight_col": "cv_weight",
                "escalation_rate": 1.0,
                **cv_m,
                **paired_cv,
                "exam_far": ex_far,
                "exam_catch": ex_catch,
                "scifact_macro_f1": np.nan,
                "sec_per_claim": round(float(np.mean(cv_lat)), 6),
                "cost_usd_per_1k": round(float(1000.0 * np.sum(cv_cost) / max(1, len(cv_cost))), 4),
            }
        )
        if sys_id in cv_anchor_ids:
            p_cov_oof = 1.0 if is_ref else mcnemar_two_sided_p(ref_cv_acc, cv_acc)
            p_pair_oof = 1.0 if is_ref else mcnemar_two_sided_p(ref_cv_acc[oof_is_pair], cv_acc[oof_is_pair])
            p_fs_oof = 1.0 if is_ref else mcnemar_two_sided_p(ref_cv_flg[oof_is_false], cv_flg[oof_is_false])
            cv_summary_rows.append(
                {
                    "experiment": "phase5_5fold_cv",
                    "retriever_or_regime_id": reg,
                    "checker_id": sys_id,
                    "threshold_mode": "frozen_comparator",
                    "mean_fold_threshold": np.nan,
                    "std_fold_threshold": np.nan,
                    **cv_m,
                    "fold_cov_min": float(min(fold_covs)),
                    "fold_cov_max": float(max(fold_covs)),
                    "fold_cov_std": float(np.std(fold_covs, ddof=0)),
                    "fold_prec_min": float(min(fold_precs)) if fold_precs else np.nan,
                    "fold_prec_max": float(max(fold_precs)) if fold_precs else np.nan,
                    "fold_prec_std": float(np.std(fold_precs, ddof=0)) if fold_precs else np.nan,
                    "system_id": sys_id,
                    "family": info["family"],
                    "deployment_mode": info["deployment_mode"],
                    "escalation_rate": 1.0,
                    "fold_pair_cov_min": float(min(fold_pcovs)) if fold_pcovs else 0.0,
                    "fold_pair_cov_max": float(max(fold_pcovs)) if fold_pcovs else 0.0,
                    "fold_pair_cov_std": float(np.std(fold_pcovs, ddof=0)) if fold_pcovs else 0.0,
                    "fold_false_sens_min": float(min(fold_fsens)) if fold_fsens else 0.0,
                    "fold_false_sens_max": float(max(fold_fsens)) if fold_fsens else 0.0,
                    "fold_false_sens_std": float(np.std(fold_fsens, ddof=0)) if fold_fsens else 0.0,
                    "oof_mcnemar_p_cov_vs_gpt61": round(float(p_cov_oof), 6),
                    "oof_mcnemar_p_pair_cov_vs_gpt61": round(float(p_pair_oof), 6),
                    "oof_mcnemar_p_false_sens_vs_gpt61": round(float(p_fs_oof), 6),
                    "sec_per_claim": round(float(np.mean(cv_lat)), 6),
                    "cost_usd_per_1k": round(float(1000.0 * np.sum(cv_cost) / max(1, len(cv_cost))), 4),
                }
            )

    # 3B. Add all 5 Phase 5D Local Bidirectional Neuro-Symbolic Auditors (both regimes)
    for reg in EVIDENCE_REGIMES:
        for sys_id in phase5_systems:
            ex_row = p5_exam_rows[sys_id]
            ex_far = float(ex_row["false_accept_rate"])
            ex_catch = float(ex_row["contradiction_catch_rate"])
            sf_f1 = scifact_f1_for_p5[sys_id]

            for split_name, sdf, wcol in eval_slices:
                res = p5_split_results[(sys_id, reg, split_name)]
                metrics = evaluate_predictions(sdf, res["accepted"], res["flagged"], weight_col=wcol)
                ref_acc, ref_flg = gpt61_ref_split[(reg, split_name)]
                paired = _paired_vs_gpt61(
                    sdf, ref_acc, ref_flg, res["accepted"], res["flagged"],
                    weight_col=wcol, n_resamples=args.n_resamples, seed=args.seed,
                )
                summary_rows.append(
                    {
                        "system_id": sys_id,
                        "family": "phase5_local_neuro_symbolic",
                        "deployment_mode": "local_gpu_0usd",
                        "evidence_regime": reg,
                        "eval_split": split_name,
                        "weight_col": wcol or "unweighted",
                        "escalation_rate": round(res["escalation_rate"], 6),
                        **metrics,
                        **paired,
                        "exam_far": round(ex_far, 6),
                        "exam_catch": round(ex_catch, 6),
                        "scifact_macro_f1": round(sf_f1, 6),
                        "sec_per_claim": round(res["sec_per_claim"], 6),
                        "cost_usd_per_1k": round(res["cost_usd_per_1k"], 4),
                    }
                )

            cv_res = p5_cv_results[(sys_id, reg)]
            ref_cv_acc, ref_cv_flg = gpt61_ref_cv[reg]
            paired_cv = _paired_vs_gpt61(
                cv_res["oof_df"], ref_cv_acc, ref_cv_flg, cv_res["oof_acc"], cv_res["oof_flg"],
                weight_col="cv_weight", n_resamples=args.n_resamples, seed=args.seed,
            )
            summary_rows.append(
                {
                    "system_id": sys_id,
                    "family": "phase5_local_neuro_symbolic",
                    "deployment_mode": "local_gpu_0usd",
                    "evidence_regime": reg,
                    "eval_split": "cv_5fold",
                    "weight_col": "cv_weight",
                    "escalation_rate": round(cv_res["escalation_rate"], 6),
                    **cv_res["metrics"],
                    **paired_cv,
                    "exam_far": round(ex_far, 6),
                    "exam_catch": round(ex_catch, 6),
                    "scifact_macro_f1": round(sf_f1, 6),
                    "sec_per_claim": round(cv_res["sec_per_claim"], 6),
                    "cost_usd_per_1k": round(cv_res["cost_usd_per_1k"], 4),
                }
            )

            p_cov_oof = mcnemar_two_sided_p(ref_cv_acc, cv_res["oof_acc"])
            p_pair_oof = mcnemar_two_sided_p(ref_cv_acc[oof_is_pair], cv_res["oof_acc"][oof_is_pair])
            p_fs_oof = mcnemar_two_sided_p(ref_cv_flg[oof_is_false], cv_res["oof_flg"][oof_is_false])
            cv_summary_rows.append(
                {
                    "experiment": "phase5_5fold_cv",
                    "retriever_or_regime_id": reg,
                    "checker_id": sys_id,
                    "threshold_mode": "margin_conformal_p4",
                    "mean_fold_threshold": np.nan,
                    "std_fold_threshold": np.nan,
                    **cv_res["metrics"],
                    "fold_cov_min": cv_res["fold_cov_min"],
                    "fold_cov_max": cv_res["fold_cov_max"],
                    "fold_cov_std": cv_res["fold_cov_std"],
                    "fold_prec_min": cv_res["fold_prec_min"],
                    "fold_prec_max": cv_res["fold_prec_max"],
                    "fold_prec_std": cv_res["fold_prec_std"],
                    "system_id": sys_id,
                    "family": "phase5_local_neuro_symbolic",
                    "deployment_mode": "local_gpu_0usd",
                    "escalation_rate": round(cv_res["escalation_rate"], 6),
                    "fold_pair_cov_min": cv_res["fold_pair_cov_min"],
                    "fold_pair_cov_max": cv_res["fold_pair_cov_max"],
                    "fold_pair_cov_std": cv_res["fold_pair_cov_std"],
                    "fold_false_sens_min": cv_res["fold_false_sens_min"],
                    "fold_false_sens_max": cv_res["fold_false_sens_max"],
                    "fold_false_sens_std": cv_res["fold_false_sens_std"],
                    "oof_mcnemar_p_cov_vs_gpt61": round(float(p_cov_oof), 6),
                    "oof_mcnemar_p_pair_cov_vs_gpt61": round(float(p_pair_oof), 6),
                    "oof_mcnemar_p_false_sens_vs_gpt61": round(float(p_fs_oof), 6),
                    "sec_per_claim": round(cv_res["sec_per_claim"], 6),
                    "cost_usd_per_1k": round(cv_res["cost_usd_per_1k"], 4),
                }
            )

    summary_df = pd.DataFrame(summary_rows, columns=list(FINAL_SUMMARY_COLUMNS))
    cv_summary_df = pd.DataFrame(cv_summary_rows, columns=list(PHASE5_5FOLD_CV_COLUMNS))

    # -----------------------------------------------------------------------
    # 4. Build `cost_latency_table.csv` (Pareto Frontier on curated_plus_pubmed_joint)
    # -----------------------------------------------------------------------
    cl_rows: list[dict[str, Any]] = []
    pareto_order: list[tuple[str, str]] = [
        ("alignscore", "curated_plus_pubmed_joint"),
        ("minicheck", "curated_plus_pubmed_joint"),
        ("factcg", "curated_plus_pubmed_joint"),
        ("bespoke_7b", "curated_plus_pubmed_joint"),
        ("medgemma_4b_holistic", "curated_plus_pubmed_joint"),
        ("factscore_binary", "curated_plus_pubmed_joint"),
        ("medscore_grounded", "curated_plus_pubmed_joint"),
        ("veriscore_filter_verify", "curated_plus_pubmed_joint"),
        ("safe_iterative", "dynamic_safe_search"),
        ("gpt4o_mini_holistic", "curated_plus_pubmed_joint"),
        ("gpt61_sol_holistic", "curated_plus_pubmed_joint"),
        ("gpt61_sol_sc_k5", "curated_plus_pubmed_joint"),
        ("bespoke_7b_plus_phase4", "curated_plus_pubmed_joint"),
        ("veriscore_plus_phase4", "curated_plus_pubmed_joint"),
        ("gpt61_sol_plus_phase4", "curated_plus_pubmed_joint"),
        ("local_deberta_kb_margin_p4", "curated_plus_pubmed_joint"),
        ("local_medgemma_kb_margin_p4", "curated_plus_pubmed_joint"),
        ("local_neuro_symbolic_ensemble", "curated_plus_pubmed_joint"),
        ("local_neuro_symbolic_consensus", "curated_plus_pubmed_joint"),
        ("local_neuro_symbolic_cascade", "curated_plus_pubmed_joint"),
    ]
    for sys_id, reg in pareto_order:
        r_cv = summary_df[
            (summary_df["system_id"] == sys_id)
            & (summary_df["evidence_regime"] == reg)
            & (summary_df["eval_split"] == "cv_5fold")
        ].iloc[0]
        r_tf = summary_df[
            (summary_df["system_id"] == sys_id)
            & (summary_df["evidence_regime"] == reg)
            & (summary_df["eval_split"] == "test_full")
        ].iloc[0]
        ret_ms = ret_ms_by_regime[reg]
        ver_sec = float(r_cv["sec_per_claim"])
        tot_sec = ver_sec + (ret_ms / 1000.0)
        cl_rows.append(
            {
                "system_id": sys_id,
                "family": str(r_cv["family"]),
                "deployment_mode": str(r_cv["deployment_mode"]),
                "vram_gb": float(SYSTEM_VRAM_GB[sys_id]),
                "escalation_rate": float(r_cv["escalation_rate"]),
                "retrieval_ms_per_claim": round(ret_ms, 3),
                "verifier_sec_per_claim": round(ver_sec, 6),
                "total_sec_per_claim": round(tot_sec, 6),
                "cost_usd_per_1k": float(r_cv["cost_usd_per_1k"]),
                "cv_coverage": float(r_cv["coverage"]),
                "cv_precision": float(r_cv["precision"]),
                "cv_false_sensitivity_raw": float(r_cv["false_sensitivity_raw"]),
                "cv_ffr": float(r_cv["false_flag_rate"]),
                "test_full_false_sensitivity_raw": float(r_tf["false_sensitivity_raw"]),
                "exam_far": float(r_cv["exam_far"]),
                "exam_catch": float(r_cv["exam_catch"]),
            }
        )
    cl_df = pd.DataFrame(cl_rows, columns=list(COST_LATENCY_COLUMNS))

    # -----------------------------------------------------------------------
    # 5. Build Complete Novelty Ablation Matrix (`phase5_ablation_matrix.csv`)
    # -----------------------------------------------------------------------
    print("[Phase 5D] Building full novelty ablation matrix...", flush=True)
    ablation_specs: list[dict[str, Any]] = [
        # Model A (DeBERTa-v3-Large) ablations
        {
            "ablation_id": "deberta_zero_shot_raw", "sys_key": "deberta_v3_large_zero_shot",
            "model_family": "deberta_v3_large", "input_mode": "prose_only",
            "deb_var": "deberta_v3_large_zero_shot", "mg_var": "medgemma_4b_qlora_prose_only",
            "has_neg_fda": False, "has_dual_role": False, "has_conf": False, "has_mconf": False,
            "has_cons": False, "has_p4": False, "has_veto": False, "is_cas": False,
            "policy": POLICY_P2_SUPPORT_OVERLAY,
        },
        {
            "ablation_id": "deberta_ft_prose_only_raw", "sys_key": "deberta_v3_large_prose_only",
            "model_family": "deberta_v3_large", "input_mode": "prose_only",
            "deb_var": "deberta_v3_large_prose_only", "mg_var": "medgemma_4b_qlora_prose_only",
            "has_neg_fda": True, "has_dual_role": True, "has_conf": False, "has_mconf": False,
            "has_cons": False, "has_p4": False, "has_veto": False, "is_cas": False,
            "policy": POLICY_P2_SUPPORT_OVERLAY,
        },
        {
            "ablation_id": "deberta_ft_prose_plus_kb_raw", "sys_key": "deberta_v3_large_prose_plus_kb",
            "model_family": "deberta_v3_large", "input_mode": "prose_plus_kb",
            "deb_var": "deberta_v3_large_prose_plus_kb", "mg_var": "medgemma_4b_qlora_prose_plus_kb",
            "has_neg_fda": True, "has_dual_role": True, "has_conf": False, "has_mconf": False,
            "has_cons": False, "has_p4": False, "has_veto": False, "is_cas": False,
            "policy": POLICY_P2_SUPPORT_OVERLAY,
        },
        {
            "ablation_id": "deberta_ablation_no_neg_fda_margin", "sys_key": "deberta_ablation_no_neg_fda",
            "model_family": "deberta_v3_large", "input_mode": "prose_plus_kb",
            "deb_var": "deberta_ablation_no_neg_fda", "mg_var": "medgemma_4b_qlora_prose_plus_kb",
            "has_neg_fda": False, "has_dual_role": True, "has_conf": True, "has_mconf": True,
            "has_cons": False, "has_p4": False, "has_veto": False, "is_cas": False,
            "policy": POLICY_P2_SUPPORT_OVERLAY,
        },
        {
            "ablation_id": "deberta_ablation_no_dual_role_margin", "sys_key": "deberta_ablation_no_dual_role",
            "model_family": "deberta_v3_large", "input_mode": "prose_plus_kb",
            "deb_var": "deberta_ablation_no_dual_role", "mg_var": "medgemma_4b_qlora_prose_plus_kb",
            "has_neg_fda": True, "has_dual_role": False, "has_conf": True, "has_mconf": True,
            "has_cons": False, "has_p4": False, "has_veto": False, "is_cas": False,
            "policy": POLICY_P2_SUPPORT_OVERLAY,
        },
        {
            "ablation_id": "deberta_ft_prose_plus_kb_prob_conformal", "sys_key": "deberta_v3_large_prose_plus_kb",
            "model_family": "deberta_v3_large", "input_mode": "prose_plus_kb",
            "deb_var": "deberta_v3_large_prose_plus_kb", "mg_var": "medgemma_4b_qlora_prose_plus_kb",
            "has_neg_fda": True, "has_dual_role": True, "has_conf": True, "has_mconf": False,
            "has_cons": False, "has_p4": False, "has_veto": False, "is_cas": False,
            "policy": POLICY_P2_SUPPORT_OVERLAY,
        },
        {
            "ablation_id": "deberta_ft_prose_plus_kb_margin_conformal", "sys_key": "deberta_v3_large_prose_plus_kb",
            "model_family": "deberta_v3_large", "input_mode": "prose_plus_kb",
            "deb_var": "deberta_v3_large_prose_plus_kb", "mg_var": "medgemma_4b_qlora_prose_plus_kb",
            "has_neg_fda": True, "has_dual_role": True, "has_conf": True, "has_mconf": True,
            "has_cons": False, "has_p4": False, "has_veto": False, "is_cas": False,
            "policy": POLICY_P2_SUPPORT_OVERLAY,
        },
        {
            "ablation_id": "local_deberta_kb_margin_p4", "sys_key": "local_deberta_kb_margin_p4",
            "model_family": "deberta_v3_large", "input_mode": "prose_plus_kb",
            "deb_var": "deberta_v3_large_prose_plus_kb", "mg_var": "medgemma_4b_qlora_prose_plus_kb",
            "has_neg_fda": True, "has_dual_role": True, "has_conf": True, "has_mconf": True,
            "has_cons": False, "has_p4": True, "has_veto": True, "is_cas": False,
            "policy": POLICY_P2_SUPPORT_OVERLAY,
        },
        # Model B (MedGemma-4B-IT) ablations
        {
            "ablation_id": "medgemma_qlora_prose_only_raw", "sys_key": "medgemma_4b_qlora_prose_only",
            "model_family": "medgemma_4b_qlora", "input_mode": "prose_only",
            "deb_var": "deberta_v3_large_prose_only", "mg_var": "medgemma_4b_qlora_prose_only",
            "has_neg_fda": True, "has_dual_role": True, "has_conf": False, "has_mconf": False,
            "has_cons": False, "has_p4": False, "has_veto": False, "is_cas": False,
            "policy": POLICY_P2_SUPPORT_OVERLAY,
        },
        {
            "ablation_id": "medgemma_qlora_prose_plus_kb_raw", "sys_key": "medgemma_4b_qlora_prose_plus_kb",
            "model_family": "medgemma_4b_qlora", "input_mode": "prose_plus_kb",
            "deb_var": "deberta_v3_large_prose_plus_kb", "mg_var": "medgemma_4b_qlora_prose_plus_kb",
            "has_neg_fda": True, "has_dual_role": True, "has_conf": False, "has_mconf": False,
            "has_cons": False, "has_p4": False, "has_veto": False, "is_cas": False,
            "policy": POLICY_P2_SUPPORT_OVERLAY,
        },
        {
            "ablation_id": "medgemma_qlora_prose_plus_kb_prob_conformal", "sys_key": "medgemma_4b_qlora_prose_plus_kb",
            "model_family": "medgemma_4b_qlora", "input_mode": "prose_plus_kb",
            "deb_var": "deberta_v3_large_prose_plus_kb", "mg_var": "medgemma_4b_qlora_prose_plus_kb",
            "has_neg_fda": True, "has_dual_role": True, "has_conf": True, "has_mconf": False,
            "has_cons": False, "has_p4": False, "has_veto": False, "is_cas": False,
            "policy": POLICY_P2_SUPPORT_OVERLAY,
        },
        {
            "ablation_id": "medgemma_qlora_prose_plus_kb_margin_conformal", "sys_key": "medgemma_4b_qlora_prose_plus_kb",
            "model_family": "medgemma_4b_qlora", "input_mode": "prose_plus_kb",
            "deb_var": "deberta_v3_large_prose_plus_kb", "mg_var": "medgemma_4b_qlora_prose_plus_kb",
            "has_neg_fda": True, "has_dual_role": True, "has_conf": True, "has_mconf": True,
            "has_cons": False, "has_p4": False, "has_veto": False, "is_cas": False,
            "policy": POLICY_P2_SUPPORT_OVERLAY,
        },
        {
            "ablation_id": "local_medgemma_kb_margin_p4", "sys_key": "local_medgemma_kb_margin_p4",
            "model_family": "medgemma_4b_qlora", "input_mode": "prose_plus_kb",
            "deb_var": "deberta_v3_large_prose_plus_kb", "mg_var": "medgemma_4b_qlora_prose_plus_kb",
            "has_neg_fda": True, "has_dual_role": True, "has_conf": True, "has_mconf": True,
            "has_cons": False, "has_p4": True, "has_veto": True, "is_cas": False,
            "policy": POLICY_P2_SUPPORT_OVERLAY,
        },
        # Cross-Architecture, Bidirectional Veto & Cascade ablations
        {
            "ablation_id": "cross_arch_additive_neural_only", "sys_key": "cross_arch_additive_neural_only",
            "model_family": "deberta_plus_medgemma", "input_mode": "prose_plus_kb",
            "deb_var": "deberta_v3_large_prose_plus_kb", "mg_var": "medgemma_4b_qlora_prose_plus_kb",
            "has_neg_fda": True, "has_dual_role": True, "has_conf": True, "has_mconf": True,
            "has_cons": False, "has_p4": False, "has_veto": False, "is_cas": False,
            "policy": POLICY_P2_SUPPORT_OVERLAY,
        },
        {
            "ablation_id": "local_neuro_symbolic_ensemble", "sys_key": "local_neuro_symbolic_ensemble",
            "model_family": "deberta_plus_medgemma", "input_mode": "prose_plus_kb",
            "deb_var": "deberta_v3_large_prose_plus_kb", "mg_var": "medgemma_4b_qlora_prose_plus_kb",
            "has_neg_fda": True, "has_dual_role": True, "has_conf": True, "has_mconf": True,
            "has_cons": False, "has_p4": True, "has_veto": True, "is_cas": False,
            "policy": POLICY_P2_SUPPORT_OVERLAY,
        },
        {
            "ablation_id": "cross_arch_consensus_neural_only", "sys_key": "cross_arch_consensus_neural_only",
            "model_family": "deberta_plus_medgemma", "input_mode": "prose_plus_kb",
            "deb_var": "deberta_v3_large_prose_plus_kb", "mg_var": "medgemma_4b_qlora_prose_plus_kb",
            "has_neg_fda": True, "has_dual_role": True, "has_conf": True, "has_mconf": True,
            "has_cons": True, "has_p4": False, "has_veto": False, "is_cas": False,
            "policy": POLICY_P2_SUPPORT_OVERLAY,
        },
        {
            "ablation_id": "cross_arch_consensus_p4_p1_no_veto", "sys_key": "cross_arch_consensus_p4_p1_no_veto",
            "model_family": "deberta_plus_medgemma", "input_mode": "prose_plus_kb",
            "deb_var": "deberta_v3_large_prose_plus_kb", "mg_var": "medgemma_4b_qlora_prose_plus_kb",
            "has_neg_fda": True, "has_dual_role": True, "has_conf": True, "has_mconf": True,
            "has_cons": True, "has_p4": True, "has_veto": False, "is_cas": False,
            "policy": POLICY_P1_CONFLICT_ONLY,
        },
        {
            "ablation_id": "cross_arch_consensus_p4_p2_no_veto", "sys_key": "cross_arch_consensus_p4_p2_no_veto",
            "model_family": "deberta_plus_medgemma", "input_mode": "prose_plus_kb",
            "deb_var": "deberta_v3_large_prose_plus_kb", "mg_var": "medgemma_4b_qlora_prose_plus_kb",
            "has_neg_fda": True, "has_dual_role": True, "has_conf": True, "has_mconf": True,
            "has_cons": True, "has_p4": True, "has_veto": False, "is_cas": False,
            "policy": POLICY_P2_SUPPORT_OVERLAY,
        },
        {
            "ablation_id": "local_neuro_symbolic_consensus", "sys_key": "local_neuro_symbolic_consensus",
            "model_family": "deberta_plus_medgemma", "input_mode": "prose_plus_kb",
            "deb_var": "deberta_v3_large_prose_plus_kb", "mg_var": "medgemma_4b_qlora_prose_plus_kb",
            "has_neg_fda": True, "has_dual_role": True, "has_conf": True, "has_mconf": True,
            "has_cons": True, "has_p4": True, "has_veto": True, "is_cas": False,
            "policy": POLICY_P2_SUPPORT_OVERLAY,
        },
        {
            "ablation_id": "local_neuro_symbolic_cascade", "sys_key": "local_neuro_symbolic_cascade",
            "model_family": "deberta_plus_medgemma", "input_mode": "prose_plus_kb",
            "deb_var": "deberta_v3_large_prose_plus_kb", "mg_var": "medgemma_4b_qlora_prose_plus_kb",
            "has_neg_fda": True, "has_dual_role": True, "has_conf": True, "has_mconf": True,
            "has_cons": True, "has_p4": True, "has_veto": True, "is_cas": True,
            "policy": POLICY_P2_SUPPORT_OVERLAY,
        },
    ]

    ablation_rows: list[dict[str, Any]] = []
    # Also include Phase 3 off-the-shelf MedGemma-4B row in ablation matrix to quantify anti-sycophancy jump
    mg_p3_ex_far, mg_p3_ex_catch = _lookup_baseline_exam("medgemma_4b_holistic")
    for reg in EVIDENCE_REGIMES:
        for split_name in ("dev", "test_random", "test_weighted", "test_full", "cv_5fold"):
            r = summary_df[
                (summary_df["system_id"] == "medgemma_4b_holistic")
                & (summary_df["evidence_regime"] == reg)
                & (summary_df["eval_split"] == split_name)
            ].iloc[0]
            ablation_rows.append(
                {
                    "ablation_id": "medgemma_off_the_shelf",
                    "model_family": "medgemma_4b_off_the_shelf",
                    "input_mode": "prose_only",
                    "has_neg_fda_mining": False,
                    "has_dual_role_neg": False,
                    "has_conformal_cal": False,
                    "has_margin_conformal": False,
                    "has_cross_arch_consensus": False,
                    "has_phase4_symbolic": False,
                    "has_symbolic_veto": False,
                    "is_cascade": False,
                    "escalation_rate": 1.0,
                    "evidence_regime": reg,
                    "eval_split": split_name,
                    "coverage": float(r["coverage"]),
                    "coverage_pair_interaction": float(r["coverage_pair_interaction"] or 0.0),
                    "precision": float(r["precision"]),
                    "false_sensitivity": float(r["false_sensitivity"]),
                    "false_sensitivity_raw": float(r["false_sensitivity_raw"]),
                    "false_flag_rate": float(r["false_flag_rate"]),
                    "contradiction_precision": r["contradiction_precision"],
                    "exam_far": mg_p3_ex_far,
                    "exam_catch": mg_p3_ex_catch,
                    "scifact_macro_f1": np.nan,
                    "sec_per_claim": float(r["sec_per_claim"]),
                    "cost_usd_per_1k": 0.0,
                }
            )

    extra_exam_rows: dict[str, dict[str, Any]] = {}
    for sp in ablation_specs:
        ab_id = sp["ablation_id"]
        sys_key = sp["sys_key"]
        use_prob = sp["has_conf"] and (not sp["has_mconf"])
        use_margin = sp["has_mconf"]

        # Lookup SciFact F1
        if sp["model_family"] == "deberta_v3_large":
            sf_val = sf_f1_by_model.get((sp["deb_var"], sp["input_mode"]), np.nan)
        elif sp["model_family"] == "medgemma_4b_qlora":
            sf_val = sf_f1_by_model.get((sp["mg_var"], sp["input_mode"]), np.nan)
        elif sp["has_cons"]:
            sf_val = sf_f1_by_model[("local_neuro_symbolic_consensus", "prose_plus_kb")]
        else:
            sf_val = sf_f1_by_model[("local_neuro_symbolic_ensemble", "prose_plus_kb")]

        # Compute adversarial exam once using Dev curated_only calibration
        dev_cur_res = _run_phase5_system_on_split(
            sys_key, bench.dev, bench.dev,
            deb_map=enc_cache[(sp["deb_var"], "curated_only")],
            mg_map=ql_cache[(sp["mg_var"], "curated_only")],
            comp_map=comp_local_map, role_map=role_local_map,
            bench=bench, enforce_no_test_leakage=True, cal_weight_col="native_weight",
            policy=sp["policy"], enable_symbolic_veto=sp["has_veto"],
            use_phase4_symbolic=sp["has_p4"], use_margin_conformal=use_margin,
            use_prob_conformal=use_prob,
        )
        ex_eval = _evaluate_phase5_on_exam(
            sys_key, dev_cur_res["cal_artifact"], exam_packs,
            enc_cache[(sp["deb_var"], "adversarial_exam")],
            ql_cache[(sp["mg_var"], "adversarial_exam")],
            comp_local_map, role_local_map,
            policy=sp["policy"], enable_symbolic_veto=sp["has_veto"],
            use_phase4_symbolic=sp["has_p4"], use_margin_conformal=use_margin,
            use_prob_conformal=use_prob,
        )
        ex_eval["comparator_id"] = ab_id
        extra_exam_rows[ab_id] = ex_eval

        for reg in EVIDENCE_REGIMES:
            deb_m = enc_cache[(sp["deb_var"], reg)]
            mg_m = ql_cache[(sp["mg_var"], reg)]

            for split_name, sdf, wcol in eval_slices:
                res = _run_phase5_system_on_split(
                    sys_key, bench.dev, sdf,
                    deb_map=deb_m, mg_map=mg_m,
                    comp_map=comp_local_map, role_map=role_local_map,
                    bench=bench, enforce_no_test_leakage=True, cal_weight_col="native_weight",
                    policy=sp["policy"], enable_symbolic_veto=sp["has_veto"],
                    use_phase4_symbolic=sp["has_p4"], use_margin_conformal=use_margin,
                    use_prob_conformal=use_prob,
                )
                m = evaluate_predictions(sdf, res["accepted"], res["flagged"], weight_col=wcol)
                ablation_rows.append(
                    {
                        "ablation_id": ab_id,
                        "model_family": sp["model_family"],
                        "input_mode": sp["input_mode"],
                        "has_neg_fda_mining": sp["has_neg_fda"],
                        "has_dual_role_neg": sp["has_dual_role"],
                        "has_conformal_cal": sp["has_conf"],
                        "has_margin_conformal": sp["has_mconf"],
                        "has_cross_arch_consensus": sp["has_cons"],
                        "has_phase4_symbolic": sp["has_p4"],
                        "has_symbolic_veto": sp["has_veto"],
                        "is_cascade": sp["is_cas"],
                        "escalation_rate": round(res["escalation_rate"], 6),
                        "evidence_regime": reg,
                        "eval_split": split_name,
                        "coverage": float(m["coverage"]),
                        "coverage_pair_interaction": float(m["coverage_pair_interaction"] or 0.0),
                        "precision": float(m["precision"]) if m["precision"] is not None else 1.0,
                        "false_sensitivity": float(m["false_sensitivity"]),
                        "false_sensitivity_raw": float(m["false_sensitivity_raw"]),
                        "false_flag_rate": float(m["false_flag_rate"]),
                        "contradiction_precision": m["contradiction_precision"],
                        "exam_far": round(float(ex_eval["false_accept_rate"]), 6),
                        "exam_catch": round(float(ex_eval["contradiction_catch_rate"]), 6),
                        "scifact_macro_f1": round(float(sf_val), 6) if np.isfinite(sf_val) else np.nan,
                        "sec_per_claim": round(res["sec_per_claim"], 6),
                        "cost_usd_per_1k": round(res["cost_usd_per_1k"], 4),
                    }
                )

            cv_r = _evaluate_phase5_system_cv(
                sys_key, cv_folds,
                deb_map=deb_m, mg_map=mg_m,
                comp_map=comp_local_map, role_map=role_local_map,
                policy=sp["policy"], enable_symbolic_veto=sp["has_veto"],
                use_phase4_symbolic=sp["has_p4"], use_margin_conformal=use_margin,
                use_prob_conformal=use_prob,
            )
            m_cv = cv_r["metrics"]
            ablation_rows.append(
                {
                    "ablation_id": ab_id,
                    "model_family": sp["model_family"],
                    "input_mode": sp["input_mode"],
                    "has_neg_fda_mining": sp["has_neg_fda"],
                    "has_dual_role_neg": sp["has_dual_role"],
                    "has_conformal_cal": sp["has_conf"],
                    "has_margin_conformal": sp["has_mconf"],
                    "has_cross_arch_consensus": sp["has_cons"],
                    "has_phase4_symbolic": sp["has_p4"],
                    "has_symbolic_veto": sp["has_veto"],
                    "is_cascade": sp["is_cas"],
                    "escalation_rate": round(cv_r["escalation_rate"], 6),
                    "evidence_regime": reg,
                    "eval_split": "cv_5fold",
                    "coverage": float(m_cv["coverage"]),
                    "coverage_pair_interaction": float(m_cv["coverage_pair_interaction"] or 0.0),
                    "precision": float(m_cv["precision"]) if m_cv["precision"] is not None else 1.0,
                    "false_sensitivity": float(m_cv["false_sensitivity"]),
                    "false_sensitivity_raw": float(m_cv["false_sensitivity_raw"]),
                    "false_flag_rate": float(m_cv["false_flag_rate"]),
                    "contradiction_precision": m_cv["contradiction_precision"],
                    "exam_far": round(float(ex_eval["false_accept_rate"]), 6),
                    "exam_catch": round(float(ex_eval["contradiction_catch_rate"]), 6),
                    "scifact_macro_f1": round(float(sf_val), 6) if np.isfinite(sf_val) else np.nan,
                    "sec_per_claim": round(cv_r["sec_per_claim"], 6),
                    "cost_usd_per_1k": round(cv_r["cost_usd_per_1k"], 4),
                }
            )

    ablation_df = pd.DataFrame(ablation_rows, columns=list(PHASE5_ABLATION_COLUMNS))

    # -----------------------------------------------------------------------
    # 6. Build `phase5_adversarial_exam.csv` (Baselines + Phase 5 Models)
    # -----------------------------------------------------------------------
    exam_table_rows: list[dict[str, Any]] = []
    # Include key Phase 3 & Phase 4 baselines for direct before/after comparison
    for cid in ("medgemma_4b_holistic", "alignscore", "veriscore_filter_verify", "safe_iterative", "gpt61_sol_holistic"):
        sub = p3_exam_df[p3_exam_df["comparator_id"] == cid]
        if len(sub) > 1:
            sub = sub[sub["threshold_or_rule"].isin(["default_0.5", "discrete_3class"])]
        if len(sub):
            exam_table_rows.append(sub.iloc[0].to_dict())
    for cid in ("gpt61_sol_holistic__neuro_symbolic_full", "veriscore_filter_verify__neuro_symbolic_full"):
        sub = p4_exam_df[p4_exam_df["comparator_id"] == cid]
        if len(sub):
            exam_table_rows.append(sub.iloc[0].to_dict())

    for ab_id in (
        "deberta_zero_shot_raw",
        "deberta_ft_prose_only_raw",
        "deberta_ft_prose_plus_kb_raw",
        "deberta_ft_prose_plus_kb_margin_conformal",
        "medgemma_qlora_prose_only_raw",
        "medgemma_qlora_prose_plus_kb_raw",
        "medgemma_qlora_prose_plus_kb_margin_conformal",
        "cross_arch_consensus_neural_only",
        "local_deberta_kb_margin_p4",
        "local_medgemma_kb_margin_p4",
        "local_neuro_symbolic_ensemble",
        "local_neuro_symbolic_consensus",
        "local_neuro_symbolic_cascade",
    ):
        exam_table_rows.append(extra_exam_rows[ab_id])
    phase5_exam_df = pd.DataFrame(exam_table_rows, columns=list(ADVERSARIAL_EXAM_COLUMNS))

    # -----------------------------------------------------------------------
    # 7. Build `refutable_ceiling_phase5_audit.csv` (45 Audited False Claims)
    # -----------------------------------------------------------------------
    ceiling_df = pd.read_csv(resolve_path("benchmark", "refutable_ceiling_labels_csv", args.config))
    ceiling_rows: list[dict[str, Any]] = []

    for reg in EVIDENCE_REGIMES:
        # Phase 2/3/4 baselines
        for sys_id in ("medgemma_4b_holistic", "gpt61_sol_holistic", "gpt61_sol_plus_phase4", "veriscore_plus_phase4"):
            pmap = comp_maps[(sys_id, reg)]["pred_map"]
            flg_map = {cid: bool(rec["flagged"]) for cid, rec in pmap.items()}
            ceiling_rows.extend(_evaluate_refutable_ceiling(ceiling_df, sys_id, reg, flg_map))

        # Phase 5D systems (combine Dev predictions for Set A and Test Random predictions for Set B)
        dev_cids_l = bench.dev["claim_id"].astype(str).tolist()
        tr_cids_l = bench.test_random["claim_id"].astype(str).tolist()
        for sys_id in phase5_systems:
            r_dev = p5_split_results[(sys_id, reg, "dev")]
            r_tr = p5_split_results[(sys_id, reg, "test_random")]
            flg_map = {c: bool(f) for c, f in zip(dev_cids_l, r_dev["flagged"])}
            flg_map.update({c: bool(f) for c, f in zip(tr_cids_l, r_tr["flagged"])})
            ceiling_rows.extend(_evaluate_refutable_ceiling(ceiling_df, sys_id, reg, flg_map))

    ceiling_audit_df = pd.DataFrame(ceiling_rows, columns=list(REFUTABLE_CEILING_COLUMNS))

    # -----------------------------------------------------------------------
    # 7B. Three-Tier Epistemic Edge-Cloud Frontier (`phase5_edge_cloud_frontier.csv`)
    # -----------------------------------------------------------------------
    print("[Phase 5D+] Evaluating 3-Tier Epistemic Edge-Cloud Escalation Frontier...", flush=True)
    ec_policies: tuple[tuple[str, str], ...] = (
        ("edge_cloud_cascade_disagree", EDGE_CLOUD_MODE_CASCADE_DISAGREE),
        ("edge_cloud_con_disagree", EDGE_CLOUD_MODE_CON_DISAGREE),
        ("edge_cloud_all_disagree", EDGE_CLOUD_MODE_ALL_DISAGREE),
        ("edge_cloud_disagree_plus_boundary", EDGE_CLOUD_MODE_DISAGREE_PLUS_BOUNDARY),
    )
    ec_rows: list[dict[str, Any]] = []
    ec_split_masks: dict[tuple[str, str, str], tuple[np.ndarray, np.ndarray, float, float]] = {}
    ec_cv_masks: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, float, float]] = {}

    for reg in EVIDENCE_REGIMES:
        deb_m = enc_cache[("deberta_v3_large_prose_plus_kb", reg)]
        mg_m = ql_cache[("medgemma_4b_qlora_prose_plus_kb", reg)]
        g61_map = comp_maps[("gpt61_sol_holistic", reg)]["pred_map"]
        g61_p4_map = comp_maps[("gpt61_sol_plus_phase4", reg)]["pred_map"]
        ret_ms = ret_ms_by_regime[reg]

        # Precompute baseline GPT-6.1 Sol + Phase 4 cost per split for exact % savings
        p4_cost_by_split: dict[str, float] = {}
        for sname, sdf, _ in eval_slices:
            _, _, _, c_arr = _extract_arrays(sdf["claim_id"].astype(str).tolist(), g61_p4_map)
            p4_cost_by_split[sname] = float(1000.0 * np.sum(c_arr) / max(1, len(c_arr)))
        _, _, _, p4_cv_c = _extract_arrays(oof_cids_all, g61_p4_map)
        p4_cost_by_split["cv_5fold"] = float(1000.0 * np.sum(p4_cv_c) / max(1, len(p4_cv_c)))

        # Reference Dev cascade calibration (zero Test leakage)
        dev_cas_cal = p5_split_results[("local_neuro_symbolic_cascade", reg, "dev")]["cal_artifact"]

        # Add $0 local anchors & $1.73 cloud anchor into frontier table for direct plotting
        for anchor_id, rpol, t1_r, t2_r, t3_r in [
            ("local_deberta_kb_margin_p4", "local_tier1_only", 0.0, 0.0, 0.0),
            ("local_neuro_symbolic_cascade", "local_tier1_tier2_cascade", 0.0, -1.0, 0.0),
            ("local_neuro_symbolic_consensus", "local_tier1_tier2_full", 0.0, 1.0, 0.0),
            ("gpt61_sol_plus_phase4", "cloud_full_plus_phase4", 0.0, 0.0, 1.0),
        ]:
            for sname, sdf, wcol in eval_slices:
                cids = sdf["claim_id"].astype(str).tolist()
                sym_sup_s, sym_con_s, _, _ = _extract_symbolic_masks(cids, comp_local_map, role_local_map)
                t1_rate = float(np.mean(sym_sup_s | sym_con_s)) if anchor_id.startswith("local_") else 0.0
                if anchor_id.startswith("local_"):
                    res = p5_split_results[(anchor_id, reg, sname)]
                    acc, flg = res["accepted"], res["flagged"]
                    v_sec, c_1k = res["sec_per_claim"], res["cost_usd_per_1k"]
                    t2_rate = res["escalation_rate"] if t2_r < 0 else (1.0 - t1_rate if t2_r > 0 else 0.0)
                else:
                    acc, flg, l_a, c_a = _extract_arrays(cids, comp_maps[(anchor_id, reg)]["pred_map"])
                    v_sec = float(np.mean(l_a))
                    c_1k = float(1000.0 * np.sum(c_a) / max(1, len(c_a)))
                    t2_rate = 0.0
                m = evaluate_predictions(sdf, acc, flg, weight_col=wcol)
                ref_a, ref_f = gpt61_ref_split[(reg, sname)]
                ec_rows.append(
                    {
                        "system_id": anchor_id,
                        "routing_policy": rpol,
                        "evidence_regime": reg,
                        "eval_split": sname,
                        "weight_col": wcol or "unweighted",
                        "tier1_symbolic_short_rate": round(t1_rate, 6),
                        "tier2_local_llm_rate": round(t2_rate, 6),
                        "tier3_cloud_rate": round(t3_r, 6),
                        **m,
                        "delta_cov_vs_gpt61": round(float(m["coverage"] - evaluate_predictions(sdf, ref_a, ref_f, weight_col=wcol)["coverage"]), 6),
                        "mcnemar_p_cov_vs_gpt61": round(float(mcnemar_two_sided_p(ref_a, acc)), 6),
                        "delta_false_sens_vs_gpt61": round(float(m["false_sensitivity"] - evaluate_predictions(sdf, ref_a, ref_f, weight_col=wcol)["false_sensitivity"]), 6),
                        "mcnemar_p_false_sens_vs_gpt61": round(float(mcnemar_two_sided_p(ref_f[sdf["label"].to_numpy() == "FALSE"], flg[sdf["label"].to_numpy() == "FALSE"])), 6),
                        "verifier_sec_per_claim": round(v_sec, 6),
                        "total_sec_per_claim": round(v_sec + ret_ms / 1000.0, 6),
                        "cost_usd_per_1k": round(c_1k, 4),
                        "cost_savings_pct_vs_gpt61_p4": round(100.0 * (1.0 - c_1k / max(1e-9, p4_cost_by_split[sname])), 2),
                    }
                )
            # CV row for anchor
            sym_sup_cv, sym_con_cv, _, _ = _extract_symbolic_masks(oof_cids_all, comp_local_map, role_local_map)
            t1_rate_cv = float(np.mean(sym_sup_cv | sym_con_cv)) if anchor_id.startswith("local_") else 0.0
            r_cv_s = summary_df[
                (summary_df["system_id"] == anchor_id)
                & (summary_df["evidence_regime"] == reg)
                & (summary_df["eval_split"] == "cv_5fold")
            ].iloc[0]
            t2_rate_cv = float(r_cv_s["escalation_rate"]) if t2_r < 0 else (1.0 - t1_rate_cv if t2_r > 0 else 0.0)
            v_sec_cv = float(r_cv_s["sec_per_claim"])
            c_1k_cv = float(r_cv_s["cost_usd_per_1k"])
            ec_rows.append(
                {
                    "system_id": anchor_id,
                    "routing_policy": rpol,
                    "evidence_regime": reg,
                    "eval_split": "cv_5fold",
                    "weight_col": "cv_weight",
                    "tier1_symbolic_short_rate": round(t1_rate_cv, 6),
                    "tier2_local_llm_rate": round(t2_rate_cv, 6),
                    "tier3_cloud_rate": round(t3_r, 6),
                    **{c: r_cv_s[c] for c in _CORE_METRIC_COLUMNS},
                    "delta_cov_vs_gpt61": float(r_cv_s["delta_cov_vs_gpt61"]),
                    "mcnemar_p_cov_vs_gpt61": float(r_cv_s["mcnemar_p_cov_vs_gpt61"]),
                    "delta_false_sens_vs_gpt61": float(r_cv_s["delta_false_sens_vs_gpt61"]),
                    "mcnemar_p_false_sens_vs_gpt61": float(r_cv_s["mcnemar_p_false_sens_vs_gpt61"]),
                    "verifier_sec_per_claim": round(v_sec_cv, 6),
                    "total_sec_per_claim": round(v_sec_cv + ret_ms / 1000.0, 6),
                    "cost_usd_per_1k": round(c_1k_cv, 4),
                    "cost_savings_pct_vs_gpt61_p4": round(100.0 * (1.0 - c_1k_cv / max(1e-9, p4_cost_by_split["cv_5fold"])), 2),
                }
            )

        # Evaluate all 4 three-tier edge-cloud routing policies (Dev->Test + strictly fold-isolated 5-fold CV)
        for sys_id, rpol in ec_policies:
            for sname, sdf, wcol in eval_slices:
                cids = sdf["claim_id"].astype(str).tolist()
                zd, ld = _extract_logits_and_lat(cids, deb_m)
                zm, lm = _extract_logits_and_lat(cids, mg_m)
                ca, cf, lc, cc = _extract_arrays(cids, g61_map)
                ss, sc, ls, cs = _extract_symbolic_masks(cids, comp_local_map, role_local_map)
                tres = predict_three_tier_edge_cloud(
                    dev_cas_cal, zd, zm, ca, cf, ss, sc,
                    routing_policy=rpol, policy=POLICY_P2_SUPPORT_OVERLAY, enable_symbolic_veto=True,
                    lat_deb=ld, lat_mg=lm, lat_cloud=lc, lat_sym=ls, cost_cloud=cc, cost_sym=cs,
                )
                ec_split_masks[(sys_id, reg, sname)] = (tres.accepted, tres.flagged, tres.verifier_sec_per_claim, tres.cost_usd_per_1k)
                m = evaluate_predictions(sdf, tres.accepted, tres.flagged, weight_col=wcol)
                ref_a, ref_f = gpt61_ref_split[(reg, sname)]
                ref_m = evaluate_predictions(sdf, ref_a, ref_f, weight_col=wcol)
                is_f = sdf["label"].to_numpy() == "FALSE"
                ec_rows.append(
                    {
                        "system_id": sys_id,
                        "routing_policy": rpol,
                        "evidence_regime": reg,
                        "eval_split": sname,
                        "weight_col": wcol or "unweighted",
                        "tier1_symbolic_short_rate": round(tres.tier1_symbolic_short_rate, 6),
                        "tier2_local_llm_rate": round(tres.tier2_local_llm_rate, 6),
                        "tier3_cloud_rate": round(tres.tier3_cloud_rate, 6),
                        **m,
                        "delta_cov_vs_gpt61": round(float(m["coverage"] - ref_m["coverage"]), 6),
                        "mcnemar_p_cov_vs_gpt61": round(float(mcnemar_two_sided_p(ref_a, tres.accepted)), 6),
                        "delta_false_sens_vs_gpt61": round(float(m["false_sensitivity"] - ref_m["false_sensitivity"]), 6),
                        "mcnemar_p_false_sens_vs_gpt61": round(float(mcnemar_two_sided_p(ref_f[is_f], tres.flagged[is_f])), 6),
                        "verifier_sec_per_claim": round(tres.verifier_sec_per_claim, 6),
                        "total_sec_per_claim": round(tres.verifier_sec_per_claim + ret_ms / 1000.0, 6),
                        "cost_usd_per_1k": round(tres.cost_usd_per_1k, 4),
                        "cost_savings_pct_vs_gpt61_p4": round(100.0 * (1.0 - tres.cost_usd_per_1k / max(1e-9, p4_cost_by_split[sname])), 2),
                    }
                )

            # Strictly fold-isolated 5-fold CV for 3-tier router
            cv_acc_p, cv_flg_p, cv_lat_p, cv_cost_p = [], [], [], []
            cv_t1_p, cv_t2_p, cv_t3_p = [], [], []
            for fold in cv_folds:
                assert not (fold.train_drugs & fold.test_drugs)
                tr_df = _add_cv_weight(fold.train_df)
                te_df = _add_cv_weight(fold.test_df)
                tr_cids = tr_df["claim_id"].astype(str).tolist()
                te_cids = te_df["claim_id"].astype(str).tolist()
                zd_tr, _ = _extract_logits_and_lat(tr_cids, deb_m)
                zm_tr, _ = _extract_logits_and_lat(tr_cids, mg_m)
                ss_tr, sc_tr, _, _ = _extract_symbolic_masks(tr_cids, comp_local_map, role_local_map)
                f_cas_cal = calibrate_fast_slow_cascade(
                    tr_df, zd_tr, zm_tr, ss_tr, sc_tr,
                    policy=POLICY_P2_SUPPORT_OVERLAY, bench=None, enforce_no_test_leakage=False,
                    weight_col="cv_weight",
                )
                zd_te, ld_te = _extract_logits_and_lat(te_cids, deb_m)
                zm_te, lm_te = _extract_logits_and_lat(te_cids, mg_m)
                ca_te, cf_te, lc_te, cc_te = _extract_arrays(te_cids, g61_map)
                ss_te, sc_te, ls_te, cs_te = _extract_symbolic_masks(te_cids, comp_local_map, role_local_map)
                ft = predict_three_tier_edge_cloud(
                    f_cas_cal, zd_te, zm_te, ca_te, cf_te, ss_te, sc_te,
                    routing_policy=rpol, policy=POLICY_P2_SUPPORT_OVERLAY, enable_symbolic_veto=True,
                    lat_deb=ld_te, lat_mg=lm_te, lat_cloud=lc_te, lat_sym=ls_te, cost_cloud=cc_te, cost_sym=cs_te,
                )
                cv_acc_p.append(ft.accepted)
                cv_flg_p.append(ft.flagged)
                cv_lat_p.append(ft.per_claim_latency_sec)
                cv_cost_p.append(ft.per_claim_cost_usd)
                cv_t1_p.append(ft.tier1_symbolic_short_mask)
                cv_t2_p.append(ft.tier2_local_llm_mask)
                cv_t3_p.append(ft.tier3_cloud_mask)

            o_acc = np.concatenate(cv_acc_p)
            o_flg = np.concatenate(cv_flg_p)
            o_lat = np.concatenate(cv_lat_p)
            o_cost = np.concatenate(cv_cost_p)
            v_sec_cv = float(np.mean(o_lat))
            c_1k_cv = float(1000.0 * np.sum(o_cost) / max(1, len(o_cost)))
            ec_cv_masks[(sys_id, reg)] = (o_acc, o_flg, v_sec_cv, c_1k_cv)
            m_cv = evaluate_predictions(oof_df_all, o_acc, o_flg, weight_col="cv_weight")
            ref_a_cv, ref_f_cv = gpt61_ref_cv[reg]
            ref_m_cv = evaluate_predictions(oof_df_all, ref_a_cv, ref_f_cv, weight_col="cv_weight")
            ec_rows.append(
                {
                    "system_id": sys_id,
                    "routing_policy": rpol,
                    "evidence_regime": reg,
                    "eval_split": "cv_5fold",
                    "weight_col": "cv_weight",
                    "tier1_symbolic_short_rate": round(float(np.mean(np.concatenate(cv_t1_p))), 6),
                    "tier2_local_llm_rate": round(float(np.mean(np.concatenate(cv_t2_p))), 6),
                    "tier3_cloud_rate": round(float(np.mean(np.concatenate(cv_t3_p))), 6),
                    **m_cv,
                    "delta_cov_vs_gpt61": round(float(m_cv["coverage"] - ref_m_cv["coverage"]), 6),
                    "mcnemar_p_cov_vs_gpt61": round(float(mcnemar_two_sided_p(ref_a_cv, o_acc)), 6),
                    "delta_false_sens_vs_gpt61": round(float(m_cv["false_sensitivity"] - ref_m_cv["false_sensitivity"]), 6),
                    "mcnemar_p_false_sens_vs_gpt61": round(float(mcnemar_two_sided_p(ref_f_cv[oof_is_false], o_flg[oof_is_false])), 6),
                    "verifier_sec_per_claim": round(v_sec_cv, 6),
                    "total_sec_per_claim": round(v_sec_cv + ret_ms / 1000.0, 6),
                    "cost_usd_per_1k": round(c_1k_cv, 4),
                    "cost_savings_pct_vs_gpt61_p4": round(100.0 * (1.0 - c_1k_cv / max(1e-9, p4_cost_by_split["cv_5fold"])), 2),
                }
            )

    edge_cloud_df = pd.DataFrame(ec_rows, columns=list(EDGE_CLOUD_FRONTIER_COLUMNS))

    # -----------------------------------------------------------------------
    # 7C. Clinical Pharmacist Triage Utility Table (`phase5_clinical_triage.csv`)
    # -----------------------------------------------------------------------
    triage_rows: list[dict[str, Any]] = []
    triage_systems: list[tuple[str, str]] = [
        ("medgemma_4b_holistic", "local_gpu_0usd"),
        ("bespoke_7b", "local_gpu_0usd"),
        ("gpt61_sol_holistic", "api_cloud"),
        ("gpt61_sol_plus_phase4", "api_cloud"),
        ("veriscore_plus_phase4", "api_cloud"),
        ("local_deberta_kb_margin_p4", "local_gpu_0usd"),
        ("local_medgemma_kb_margin_p4", "local_gpu_0usd"),
        ("local_neuro_symbolic_consensus", "local_gpu_0usd"),
        ("local_neuro_symbolic_cascade", "local_gpu_0usd"),
        ("edge_cloud_cascade_disagree", "hybrid_edge_cloud"),
        ("edge_cloud_con_disagree", "hybrid_edge_cloud"),
        ("edge_cloud_all_disagree", "hybrid_edge_cloud"),
        ("edge_cloud_disagree_plus_boundary", "hybrid_edge_cloud"),
    ]
    for reg in EVIDENCE_REGIMES:
        for sys_id, dep_mode in triage_systems:
            for sname, sdf, wcol in [
                ("test_random", bench.test_random, None),
                ("test_full", bench.test_full, None),
                ("cv_5fold", oof_df_all, "cv_weight"),
            ]:
                if sys_id in phase5_systems:
                    if sname == "cv_5fold":
                        cvr = p5_cv_results[(sys_id, reg)]
                        acc, flg, sec, c1k = cvr["oof_acc"], cvr["oof_flg"], cvr["sec_per_claim"], cvr["cost_usd_per_1k"]
                    else:
                        sr = p5_split_results[(sys_id, reg, sname)]
                        acc, flg, sec, c1k = sr["accepted"], sr["flagged"], sr["sec_per_claim"], sr["cost_usd_per_1k"]
                elif sys_id.startswith("edge_cloud_"):
                    if sname == "cv_5fold":
                        acc, flg, sec, c1k = ec_cv_masks[(sys_id, reg)]
                    else:
                        acc, flg, sec, c1k = ec_split_masks[(sys_id, reg, sname)]
                else:
                    cids = sdf["claim_id"].astype(str).tolist()
                    acc, flg, l_a, c_a = _extract_arrays(cids, comp_maps[(sys_id, reg)]["pred_map"])
                    sec = float(np.mean(l_a))
                    c1k = float(1000.0 * np.sum(c_a) / max(1, len(c_a)))
                tm = compute_clinical_triage_metrics(sdf, acc, flg, weight_col=wcol)
                triage_rows.append(
                    {
                        "system_id": sys_id,
                        "deployment_mode": dep_mode,
                        "evidence_regime": reg,
                        "eval_split": sname,
                        **tm,
                        "sec_per_claim": round(float(sec), 6),
                        "cost_usd_per_1k": round(float(c1k), 4),
                    }
                )
    triage_df = pd.DataFrame(triage_rows, columns=list(CLINICAL_TRIAGE_COLUMNS))

    # -----------------------------------------------------------------------
    # 7D. Verbatim Quote-Grounding Faithfulness Audit (`phase5_quote_grounding.csv`)
    # -----------------------------------------------------------------------
    print("[Phase 5D+] Running verbatim quote-grounding faithfulness audit...", flush=True)
    packs_idx = load_pubmed_packs_by_claim_regime(
        resolve_path("v2_caches", "pubmed_evidence_packs_jsonl", args.config)
    )
    kb_obj = load_role_kb(config_path=args.config)
    pd_axis_kb = ClinicalPDAxisKB.load_default(args.config)
    bench_kb_map = _precompute_benchmark_kb_map(bench, kb_obj, pd_axis_kb)

    # Load generated quotes from Phase 5C QLoRA cache and Phase 2/3 checker cache
    ql_quote_map: dict[tuple[str, str], dict[str, tuple[str, str]]] = {}
    with resolve_path("v2_caches", "phase5_medgemma_qlora_preds_jsonl", args.config).open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("failed", False):
                continue
            ql_quote_map.setdefault((str(r["model_variant"]), str(r["regime"])), {})[str(r["claim_id"])] = (
                str(r.get("generated_verdict", "")).upper(),
                str(r.get("quote", "") or ""),
            )

    p2_raw_quotes: dict[tuple[str, str, str], tuple[str, str]] = {}
    with resolve_path("v2_caches", "phase2_checker_cache_jsonl", args.config).open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            ck_id = str(r.get("checker_id", ""))
            if ck_id in ("medgemma_4b_holistic", "gpt61_sol_holistic"):
                p2_raw_quotes[(ck_id, str(r["claim_id"]), str(r["evidence_sha256"]))] = (
                    str(r.get("verdict", "")).upper(),
                    str(r.get("quote", "") or ""),
                )

    quote_audit_models: list[tuple[str, str, bool]] = [
        ("medgemma_4b_holistic", "phase2_cache", False),
        ("medgemma_4b_qlora_prose_only", "qlora_cache", False),
        ("medgemma_4b_qlora_prose_plus_kb", "qlora_cache", True),
        ("gpt61_sol_holistic", "phase2_cache", False),
    ]
    quote_splits: list[tuple[str, pd.DataFrame]] = [
        ("dev", bench.dev),
        ("test_full", bench.test_full),
        ("all_459", bench.all_claims),
    ]
    quote_rows: list[dict[str, Any]] = []
    for mid, src_kind, uses_kb in quote_audit_models:
        for reg in EVIDENCE_REGIMES:
            for sname, sdf in quote_splits:
                cids = sdf["claim_id"].astype(str).tolist()
                n_dec = 0
                n_nonempty = 0
                n_exact = 0
                n_near = 0
                n_prose = 0
                n_kb = 0
                n_ungr = 0
                tok_conts: list[float] = []
                for cid in cids:
                    pack = packs_idx.get((cid, reg))
                    prose = "\n".join(s.sentence for s in pack.sentences) if (pack and pack.sentences) else ""
                    kb_txt = bench_kb_map.get(cid, "") if uses_kb else ""
                    sha = pack.evidence_sha256 if pack is not None else ""
                    if src_kind == "qlora_cache":
                        verdict, qtxt = ql_quote_map.get((mid, reg), {}).get(cid, ("INSUFFICIENT", ""))
                    else:
                        verdict, qtxt = p2_raw_quotes.get((mid, cid, sha), ("INSUFFICIENT", ""))
                    if verdict in ("SUPPORTED", "CONTRADICTED"):
                        n_dec += 1
                        res_q = evaluate_quote_grounding(qtxt, prose, kb_txt)
                        if res_q["non_empty"]:
                            n_nonempty += 1
                            tok_conts.append(float(res_q["token_containment"]))
                            if res_q["exact_verbatim"]:
                                n_exact += 1
                            if res_q["near_verbatim"]:
                                n_near += 1
                            gsrc = res_q["grounded_source"]
                            if gsrc in ("prose", "both"):
                                n_prose += 1
                            elif gsrc == "kb":
                                n_kb += 1
                            else:
                                n_ungr += 1
                        else:
                            n_ungr += 1
                denom_dec = max(1, n_dec)
                denom_q = max(1, n_nonempty)
                quote_rows.append(
                    {
                        "model_id": mid,
                        "evidence_regime": reg,
                        "eval_split": sname,
                        "n_claims": len(cids),
                        "n_decided_claims": n_dec,
                        "n_with_nonempty_quote": n_nonempty,
                        "quote_presence_rate": round(n_nonempty / denom_dec, 6),
                        "exact_verbatim_rate": round(n_exact / denom_q, 6),
                        "near_verbatim_rate_ge90": round(n_near / denom_q, 6),
                        "mean_token_containment": round(float(np.mean(tok_conts)) if tok_conts else 0.0, 6),
                        "pct_grounded_in_prose": round(n_prose / denom_dec, 6),
                        "pct_grounded_in_kb": round(n_kb / denom_dec, 6),
                        "pct_ungrounded": round(n_ungr / denom_dec, 6),
                    }
                )
    quote_df = pd.DataFrame(quote_rows, columns=list(QUOTE_GROUNDING_COLUMNS))

    # -----------------------------------------------------------------------
    # 8. Strict Zero-NaN Schema Validation & Write All 10 Master CSVs
    # -----------------------------------------------------------------------
    validate_dataframe_schema(summary_df, FINAL_SUMMARY_COLUMNS, FINAL_SUMMARY_PRIMARY_NON_NAN, "final_summary_table.csv")
    validate_dataframe_schema(cv_summary_df, PHASE5_5FOLD_CV_COLUMNS, PHASE5_5FOLD_CV_PRIMARY_NON_NAN, "phase5_5fold_cv_summary.csv")
    validate_dataframe_schema(cl_df, COST_LATENCY_COLUMNS, COST_LATENCY_PRIMARY_NON_NAN, "cost_latency_table.csv")
    validate_dataframe_schema(
        sf_df, SCIFACT_EVAL_COLUMNS,
        ("model_id", "backbone", "input_mode", "n_pairs", "accuracy", "macro_f1", "sec_per_claim", "cost_usd_per_1k"),
        "scifact_external_eval.csv",
    )
    validate_dataframe_schema(
        phase5_exam_df, ADVERSARIAL_EXAM_COLUMNS,
        ("comparator_id", "n_items", "false_accept_rate", "contradiction_catch_rate", "sec_per_claim", "cost_usd_per_1k"),
        "phase5_adversarial_exam.csv",
    )
    validate_dataframe_schema(ablation_df, PHASE5_ABLATION_COLUMNS, PHASE5_ABLATION_PRIMARY_NON_NAN, "phase5_ablation_matrix.csv")
    validate_dataframe_schema(
        ceiling_audit_df, REFUTABLE_CEILING_COLUMNS,
        ("system_id", "evidence_regime", "ceiling_set", "category", "n_items", "n_flagged", "recall"),
        "refutable_ceiling_phase5_audit.csv",
    )
    validate_dataframe_schema(edge_cloud_df, EDGE_CLOUD_FRONTIER_COLUMNS, EDGE_CLOUD_PRIMARY_NON_NAN, "phase5_edge_cloud_frontier.csv")
    validate_dataframe_schema(triage_df, CLINICAL_TRIAGE_COLUMNS, CLINICAL_TRIAGE_PRIMARY_NON_NAN, "phase5_clinical_triage.csv")
    validate_dataframe_schema(quote_df, QUOTE_GROUNDING_COLUMNS, QUOTE_GROUNDING_PRIMARY_NON_NAN, "phase5_quote_grounding.csv")

    out_paths = {
        "final_summary_table.csv": (resolve_path("v2_results", "final_summary_table_csv", args.config), summary_df),
        "phase5_5fold_cv_summary.csv": (resolve_path("v2_results", "phase5_5fold_cv_summary_csv", args.config), cv_summary_df),
        "cost_latency_table.csv": (resolve_path("v2_results", "cost_latency_table_csv", args.config), cl_df),
        "scifact_external_eval.csv": (sf_path, sf_df),
        "phase5_adversarial_exam.csv": (resolve_path("v2_results", "phase5_adversarial_exam_csv", args.config), phase5_exam_df),
        "phase5_ablation_matrix.csv": (resolve_path("v2_results", "phase5_ablation_matrix_csv", args.config), ablation_df),
        "refutable_ceiling_phase5_audit.csv": (resolve_path("v2_results", "refutable_ceiling_phase5_audit_csv", args.config), ceiling_audit_df),
        "phase5_edge_cloud_frontier.csv": (resolve_path("v2_results", "phase5_edge_cloud_frontier_csv", args.config), edge_cloud_df),
        "phase5_clinical_triage.csv": (resolve_path("v2_results", "phase5_clinical_triage_csv", args.config), triage_df),
        "phase5_quote_grounding.csv": (resolve_path("v2_results", "phase5_quote_grounding_csv", args.config), quote_df),
    }
    for name, (p, df_out) in out_paths.items():
        p.parent.mkdir(parents=True, exist_ok=True)
        df_out.to_csv(p, index=False)

    elapsed = time.perf_counter() - t0
    print(f"\n[Phase 5D] Completed in {elapsed:.2f}s ($0.00 API spend). Exported 7 master CSVs:", flush=True)
    for name, (p, df_out) in out_paths.items():
        print(f"  - {name:38s}: {len(df_out):4d} rows -> {p}", flush=True)

    # Print Headline Q1 Tables
    print("\n=== HEADLINE 1: 5-Fold Drug-Disjoint CV (n=429, curated_plus_pubmed_joint) ===", flush=True)
    cv_view = summary_df[
        (summary_df["eval_split"] == "cv_5fold")
        & (summary_df["evidence_regime"].isin(["curated_plus_pubmed_joint", "dynamic_safe_search"]))
    ][
        [
            "system_id", "deployment_mode", "coverage", "coverage_pair_interaction",
            "precision", "false_sensitivity", "false_sensitivity_raw", "false_flag_rate",
            "mcnemar_p_cov_vs_gpt61", "mcnemar_p_false_sens_vs_gpt61",
            "escalation_rate", "sec_per_claim", "cost_usd_per_1k",
        ]
    ]
    print(cv_view.to_string(index=False), flush=True)

    print("\n=== HEADLINE 2: Held-Out Test Splits (curated_plus_pubmed_joint) — Key Systems ===", flush=True)
    key_sys = [
        "medgemma_4b_holistic", "veriscore_filter_verify", "gpt61_sol_holistic",
        "gpt61_sol_plus_phase4", "local_deberta_kb_margin_p4", "local_medgemma_kb_margin_p4",
        "local_neuro_symbolic_ensemble", "local_neuro_symbolic_consensus", "local_neuro_symbolic_cascade",
    ]
    t_view = summary_df[
        (summary_df["system_id"].isin(key_sys))
        & (summary_df["evidence_regime"] == "curated_plus_pubmed_joint")
        & (summary_df["eval_split"].isin(["test_random", "test_weighted", "test_full"]))
    ][
        [
            "eval_split", "system_id", "coverage", "coverage_pair_interaction",
            "precision", "false_sensitivity", "false_sensitivity_raw", "false_flag_rate",
            "mcnemar_p_false_sens_vs_gpt61", "cost_usd_per_1k",
        ]
    ]
    print(t_view.to_string(index=False), flush=True)

    print("\n=== HEADLINE 3: Cost-Latency Pareto Frontier (curated_plus_pubmed_joint) ===", flush=True)
    print(cl_df.to_string(index=False), flush=True)

    print("\n=== HEADLINE 4: Refutable Ceiling Audit (A_plus_B, n=45 FALSE, curated_plus_pubmed_joint) ===", flush=True)
    rc_view = ceiling_audit_df[
        (ceiling_audit_df["evidence_regime"] == "curated_plus_pubmed_joint")
        & (ceiling_audit_df["ceiling_set"] == "A_plus_B")
        & (ceiling_audit_df["category"].isin(["REFUTED", "ROLE_CONFLICT", "ALL_REFUTABLE", "ALL_FALSE"]))
    ].pivot(index="system_id", columns="category", values="recall")[
        ["REFUTED", "ROLE_CONFLICT", "ALL_REFUTABLE", "ALL_FALSE"]
    ]
    print(rc_view.to_string(), flush=True)

    print("\n=== HEADLINE 5: Novelty Ablation Matrix (cv_5fold, curated_plus_pubmed_joint) ===", flush=True)
    ab_view = ablation_df[
        (ablation_df["evidence_regime"] == "curated_plus_pubmed_joint")
        & (ablation_df["eval_split"] == "cv_5fold")
    ][
        [
            "ablation_id", "input_mode", "coverage", "coverage_pair_interaction", "precision",
            "false_sensitivity_raw", "false_flag_rate", "exam_far", "exam_catch",
            "escalation_rate", "sec_per_claim",
        ]
    ]
    print(ab_view.to_string(index=False), flush=True)

    print("\n=== HEADLINE 6: 3-Tier Epistemic Edge-Cloud Frontier (curated_plus_pubmed_joint, cv_5fold & test_full) ===", flush=True)
    ec_view = edge_cloud_df[
        (edge_cloud_df["evidence_regime"] == "curated_plus_pubmed_joint")
        & (edge_cloud_df["eval_split"].isin(["cv_5fold", "test_random", "test_full"]))
    ][
        [
            "eval_split", "system_id", "tier2_local_llm_rate", "tier3_cloud_rate",
            "coverage", "coverage_pair_interaction", "precision", "false_sensitivity_raw",
            "false_flag_rate", "verifier_sec_per_claim", "cost_usd_per_1k", "cost_savings_pct_vs_gpt61_p4",
        ]
    ]
    print(ec_view.to_string(index=False), flush=True)

    print("\n=== HEADLINE 7: Clinical Pharmacist Triage Utility (curated_plus_pubmed_joint, cv_5fold) ===", flush=True)
    tr_view = triage_df[
        (triage_df["evidence_regime"] == "curated_plus_pubmed_joint")
        & (triage_df["eval_split"] == "cv_5fold")
    ][
        [
            "system_id", "deployment_mode", "auto_approve_rate", "auto_approve_precision",
            "auto_alert_rate", "alert_fatigue_ffr", "auto_resolved_rate", "pharmacist_defer_rate",
            "false_claims_intercepted_rate", "residual_false_accept_rate", "cost_usd_per_1k",
        ]
    ]
    print(tr_view.to_string(index=False), flush=True)

    print("\n=== HEADLINE 8: Verbatim Quote-Grounding Faithfulness Audit (all_459, curated_plus_pubmed_joint) ===", flush=True)
    q_view = quote_df[
        (quote_df["evidence_regime"] == "curated_plus_pubmed_joint")
        & (quote_df["eval_split"] == "all_459")
    ]
    print(q_view.to_string(index=False), flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
