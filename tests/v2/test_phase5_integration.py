"""Offline unit tests for Phase 5D Bidirectional Neuro-Symbolic Integration (`$0`, zero network/GPU)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.v2.benchmark import evaluate_predictions
from src.v2.checkers import mcnemar_two_sided_p
from src.v2.conformal_calibration import apply_temperature_scaling, calibrate_conformal_selective
from src.v2.phase5_integration import (
    CLINICAL_TRIAGE_COLUMNS,
    CLINICAL_TRIAGE_PRIMARY_NON_NAN,
    COST_LATENCY_COLUMNS,
    COST_LATENCY_PRIMARY_NON_NAN,
    EDGE_CLOUD_FRONTIER_COLUMNS,
    EDGE_CLOUD_MODE_ALL_DISAGREE,
    EDGE_CLOUD_MODE_CASCADE_DISAGREE,
    EDGE_CLOUD_MODE_CON_DISAGREE,
    EDGE_CLOUD_PRIMARY_NON_NAN,
    FINAL_SUMMARY_COLUMNS,
    FINAL_SUMMARY_PRIMARY_NON_NAN,
    FUSION_MODE_ADDITIVE,
    FUSION_MODE_CONSENSUS,
    PHASE5_ABLATION_COLUMNS,
    PHASE5_ABLATION_PRIMARY_NON_NAN,
    POLICY_P1_CONFLICT_ONLY,
    POLICY_P2_SUPPORT_OVERLAY,
    QUOTE_GROUNDING_COLUMNS,
    QUOTE_GROUNDING_PRIMARY_NON_NAN,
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


def _make_synthetic_df(labels: list[str], *, pair_prefix: str = "P") -> pd.DataFrame:
    n = len(labels)
    return pd.DataFrame(
        {
            "claim_id": [f"C{i:03d}" for i in range(n)],
            "pair_id": [f"{pair_prefix}{i // 2:03d}" for i in range(n)],
            "drug_a_id": [f"DB90{i:03d}" for i in range(n)],
            "drug_b_id": [f"DB91{i:03d}" for i in range(n)],
            "claim_type": ["pair_interaction" if i % 3 == 0 else "single_drug" for i in range(n)],
            "label": labels,
            "native_weight": [1.0] * n,
        }
    )


def test_margin_conformal_resolves_llm_softmax_saturation() -> None:
    """Unbounded log-odds margins separate saturated LLM logits (>0.9999 prob) that collapse on a 0.01 prob grid."""
    # Construct 40 calibration claims: 30 TRUE (20 strong SUP, 10 lower-margin CON false alarm at margin 12)
    # and 10 FALSE (high-margin CON at margin 22).
    # At T=1.0, both margin=12 and margin=22 saturate softmax prob_con > 0.99999!
    labels = ["TRUE"] * 30 + ["FALSE"] * 10
    df = _make_synthetic_df(labels)
    logits = np.zeros((40, 3), dtype=np.float64)
    # 20 TRUE correctly predicted SUP with margin 18
    logits[:20] = [18.0, 0.0, 0.0]
    # 10 TRUE erroneously predicted CON with saturated prob_con = sigmoid(12) = 0.999994
    logits[20:30] = [0.0, 0.0, 12.0]
    # 10 FALSE predicted CON with higher margin = 22 (prob_con = 0.9999999997)
    logits[30:40] = [0.0, 0.0, 22.0]

    # Probability-grid conformal at T=1.0 cannot separate 0.999994 vs 0.9999999997 on [0.35..0.99]
    prob_cal = calibrate_conformal_selective(
        df, logits, fit_temp=False, enforce_no_test_leakage=False, max_ffr=0.025
    )
    probs = apply_temperature_scaling(logits, prob_cal.temperature)
    assert float(probs[20, 2]) > 0.9999
    assert float(probs[30, 2]) > 0.9999
    # Even at the ceiling tau_con=0.99, prob-conformal STILL flags all 10 TRUE false alarms (FFR=10/30=33%)!
    assert prob_cal.primary_cal_ffr is not None and prob_cal.primary_cal_ffr > 0.25

    # Margin-conformal separates margin 12 vs margin 22 cleanly -> catches 10/10 FALSE at 0.0% FFR!
    margin_cal = calibrate_margin_conformal_selective(
        df, logits, fit_temp=False, enforce_no_test_leakage=False, max_ffr=0.025
    )
    m_sup, m_con = compute_class_margins(logits, temperature=margin_cal.temperature)
    acc, flg, _ = predict_margin_selective(
        m_sup, m_con, margin_cal.primary_tau_m_sup, margin_cal.primary_tau_m_con
    )
    m = evaluate_predictions(df, acc, flg)
    assert margin_cal.primary_tau_m_con > 12.0
    assert margin_cal.primary_tau_m_con <= 22.0
    assert m["false_flag_rate"] == pytest.approx(0.0)
    assert m["false_sensitivity_raw"] == pytest.approx(1.0)
    assert not np.any(acc & flg)


def test_temperature_scaled_logit_fusion_weights_sum_to_one() -> None:
    """Convex fusion weight w_deb + w_mg == 1.0, invariant to per-row constant logit shifts."""
    rng = np.random.default_rng(7)
    z_deb = rng.normal(0.0, 2.0, size=(30, 3))
    z_mg = rng.normal(-5.0, 2.0, size=(30, 3))  # shifted generative log-probs

    # Constant shift invariance per row
    shift = np.array([[10.0], [-4.5], [2.25]] * 10)
    f1 = fuse_temperature_scaled_logits(z_deb, z_mg, temp_deb=2.0, temp_mg=3.0, w_deb=0.4)
    f2 = fuse_temperature_scaled_logits(z_deb + shift, z_mg - 2.0 * shift, temp_deb=2.0, temp_mg=3.0, w_deb=0.4)
    np.testing.assert_allclose(f1, f2, atol=1e-10)

    # Calibration selects convex weights summing to 1.0
    labels = ["TRUE"] * 18 + ["FALSE"] * 6 + ["UNCERTAIN"] * 6
    df = _make_synthetic_df(labels)
    cal = calibrate_cross_arch_system(
        df, z_deb, z_mg, mode=FUSION_MODE_ADDITIVE, enforce_no_test_leakage=False
    )
    assert 0.0 <= cal.w_deb <= 1.0
    assert 0.0 <= cal.w_mg <= 1.0
    assert cal.w_deb + cal.w_mg == pytest.approx(1.0, abs=1e-12)

    with pytest.raises(ValueError):
        fuse_temperature_scaled_logits(z_deb, z_mg, 1.0, 1.0, w_deb=1.2)


def test_cross_architecture_asymmetric_consensus_blocks_single_model_false_flags() -> None:
    """Asymmetric consensus blocks uncorrelated single-model false flags while preserving shared detections."""
    # 4 claims:
    # 0: DeBERTa flags CON strongly, MedGemma says INS -> MUST be blocked by consensus
    # 1: MedGemma flags CON strongly, DeBERTa says SUP -> MUST be blocked by consensus
    # 2: BOTH flag CON strongly -> MUST pass consensus
    # 3: BOTH say SUP strongly -> accepted, not flagged
    z_deb = np.array(
        [
            [0.0, 0.0, 6.0],   # single-model CON
            [5.0, 0.0, 0.0],   # SUP
            [0.0, 0.0, 4.0],   # shared CON
            [5.0, 0.0, 0.0],   # shared SUP
        ],
        dtype=np.float64,
    )
    z_mg = np.array(
        [
            [0.0, 4.0, 0.0],   # INS
            [0.0, 0.0, 6.0],   # single-model CON
            [0.0, 0.0, 3.5],   # shared CON
            [4.5, 0.0, 0.0],   # shared SUP
        ],
        dtype=np.float64,
    )
    # Construct a direct calibrated consensus object at T=1, tau_m_sup=0.5, tau_m_con=0.5
    df_cal = _make_synthetic_df(["TRUE", "TRUE", "FALSE", "TRUE"] * 5)
    cal_cons = calibrate_cross_arch_system(
        df_cal,
        np.tile(z_deb, (5, 1)),
        np.tile(z_mg, (5, 1)),
        mode=FUSION_MODE_CONSENSUS,
        enforce_no_test_leakage=False,
        max_ffr=0.025,
    )
    acc_c, flg_c, verd_c = predict_cross_arch_consensus(cal_cons, z_deb, z_mg)

    # Single-model false flags at indices 0 and 1 are blocked; shared CON at index 2 passes!
    assert flg_c.tolist() == [False, False, True, False]
    assert acc_c[3] is np.bool_(True)
    assert verd_c[2] == "CONTRADICTED"
    assert not np.any(acc_c & flg_c)

    # Contrast: additive fusion at equal weights would give item 0 positive CON margin (0.5*6 - 0.5*4 = +1.0)
    z_add = fuse_temperature_scaled_logits(z_deb, z_mg, 1.0, 1.0, 0.5)
    _, m_con_add = compute_class_margins(z_add, 1.0)
    assert m_con_add[0] > 0.5  # additive is vulnerable to single-model overconfident false flag


def test_bidirectional_symbolic_veto_overrides_neural_con_only_on_kb_support() -> None:
    """Backward Symbolic Veto overrides neural CON iff sym_sup is True; NEVER vetoes when KB is silent."""
    # Claims:
    # 0: neural CON + sym_sup True (KB supports claim) -> VETOED (accepted under P2, abstain under P1)
    # 1: neural CON + sym_sup False (KB silent, e.g., FDA neg study) -> MUST REMAIN CONTRADICTED!
    # 2: neural SUP + sym_con True (authoritative symbolic conflict) -> Rule 1 overrides to CONTRADICTED!
    # 3: neural INS + sym_sup True -> Rule 4 fills gap to SUPPORTED under P2, stays INS under P1
    # 4: neural INS + sym_sup False + sym_con False -> Rule 5 remains INSUFFICIENT
    n_acc = np.array([False, False, True, False, False])
    n_flg = np.array([True, True, False, False, False])
    s_sup = np.array([True, False, True, True, False])
    s_con = np.array([False, False, True, False, False])

    res_p2 = apply_bidirectional_symbolic_overlay(
        n_acc, n_flg, s_sup, s_con, policy=POLICY_P2_SUPPORT_OVERLAY, enable_symbolic_veto=True
    )
    assert res_p2.verdicts.tolist() == [
        "SUPPORTED",
        "CONTRADICTED",
        "CONTRADICTED",
        "SUPPORTED",
        "INSUFFICIENT",
    ]
    assert res_p2.n_vetoed == 1
    assert res_p2.n_sym_conflict == 1
    assert not np.any(res_p2.accepted & res_p2.flagged)

    res_p1 = apply_bidirectional_symbolic_overlay(
        n_acc, n_flg, s_sup, s_con, policy=POLICY_P1_CONFLICT_ONLY, enable_symbolic_veto=True
    )
    assert res_p1.verdicts.tolist() == [
        "INSUFFICIENT",
        "CONTRADICTED",
        "CONTRADICTED",
        "INSUFFICIENT",
        "INSUFFICIENT",
    ]
    assert res_p1.n_vetoed == 1

    # When veto is disabled, claim 0 stays CONTRADICTED
    res_no_veto = apply_bidirectional_symbolic_overlay(
        n_acc, n_flg, s_sup, s_con, policy=POLICY_P2_SUPPORT_OVERLAY, enable_symbolic_veto=False
    )
    assert res_no_veto.verdicts[0] == "CONTRADICTED"
    assert res_no_veto.n_vetoed == 0


def test_phase5_plus_phase4_symbolic_overlay_preserves_zero_extra_ffr() -> None:
    """Layering 0%-FFR symbolic rules + Backward Symbolic Veto never increases FFR and only lifts recall."""
    labels = ["TRUE"] * 20 + ["FALSE"] * 10
    df = _make_synthetic_df(labels)

    # Neural flags 2 TRUE (FFR=10%) and 4 FALSE (sens=40%)
    n_acc = np.array([i < 10 for i in range(30)], dtype=bool)
    n_flg = np.array([i in (18, 19, 20, 21, 22, 23) for i in range(30)], dtype=bool)

    # Symbolic rules: 0% FFR (only flags FALSE items 24, 25, 26), supports TRUE item 18 (vetoing false flag!)
    s_con = np.array([i in (24, 25, 26) for i in range(30)], dtype=bool)
    s_sup = np.array([i in (12, 13, 18) for i in range(30)], dtype=bool)

    m_before = evaluate_predictions(df, n_acc, n_flg)
    res = apply_bidirectional_symbolic_overlay(
        n_acc, n_flg, s_sup, s_con, policy=POLICY_P2_SUPPORT_OVERLAY, enable_symbolic_veto=True
    )
    m_after = evaluate_predictions(df, res.accepted, res.flagged)

    assert m_after["false_flag_rate"] <= m_before["false_flag_rate"]
    assert m_after["false_flag_rate"] == pytest.approx(1 / 20)  # item 18 vetoed -> FFR halved!
    assert m_after["false_sensitivity_raw"] == pytest.approx(7 / 10)  # 4 neural + 3 symbolic
    assert m_after["coverage"] > m_before["coverage"]  # items 12, 13, 18 added


def test_fast_slow_cascade_routing_and_exact_latency_accounting() -> None:
    """Fast-Slow Cascade short-circuits symbolic/confident claims and matches exact latency formula."""
    # Build 20 calibration claims with clear separation:
    # 0..7: TRUE high-conf SUP in both (DeBERTa margin huge)
    # 8..11: TRUE uncertain SUP band in DeBERTa (medium margin)
    # 12..15: UNCERTAIN clearly INS in DeBERTa (negative margin)
    # 16..19: FALSE strong CON in both
    labels = ["TRUE"] * 12 + ["UNCERTAIN"] * 4 + ["FALSE"] * 4
    df = _make_synthetic_df(labels)
    z_deb = np.zeros((20, 3), dtype=np.float64)
    z_mg = np.zeros((20, 3), dtype=np.float64)
    z_deb[0:8] = [8.0, 0.0, 0.0]
    z_mg[0:8] = [8.0, 0.0, 0.0]
    z_deb[8:12] = [1.5, 1.0, 0.0]   # small positive margin -> uncertain band
    z_mg[8:12] = [5.0, 0.0, 0.0]
    z_deb[12:16] = [0.0, 6.0, 0.0]  # strongly INS -> fast abstain
    z_mg[12:16] = [0.0, 6.0, 0.0]
    z_deb[16:20] = [0.0, 0.0, 6.0]  # strong CON -> escalate for consensus confirmation
    z_mg[16:20] = [0.0, 0.0, 6.0]

    # Mark claim 0 as sym_sup and claim 16 as sym_con (deterministic short-circuits!)
    sym_sup = np.zeros(20, dtype=bool)
    sym_sup[0] = True
    sym_con = np.zeros(20, dtype=bool)
    sym_con[16] = True

    cas_cal = calibrate_fast_slow_cascade(
        df, z_deb, z_mg, sym_sup, sym_con, enforce_no_test_leakage=False
    )
    lat_deb, lat_mg, lat_sym = 0.03, 2.00, 0.0005
    res = predict_fast_slow_cascade(
        cas_cal,
        z_deb,
        z_mg,
        sym_sup,
        sym_con,
        lat_deb=lat_deb,
        lat_mg=lat_mg,
        lat_sym=lat_sym,
    )

    # Symbolic short-circuited items (0 and 16) MUST NOT escalate
    assert not res.escalated_mask[0]
    assert not res.escalated_mask[16]
    # Strongly INS items (12..15) MUST NOT escalate
    assert not np.any(res.escalated_mask[12:16])
    # Non-symbolic CON items (17..19) MUST escalate and be caught
    assert np.all(res.escalated_mask[17:20])
    assert np.all(res.flagged[16:20])
    # Exact latency formula check
    expected_lat = lat_deb + res.escalation_rate * lat_mg + lat_sym
    assert res.verifier_sec_per_claim == pytest.approx(expected_lat, rel=1e-9, abs=1e-12)
    assert res.escalation_rate < 0.5  # strictly faster than running MedGemma on 100% of claims


def test_final_summary_and_cost_latency_schemas() -> None:
    """Schema validator enforces exact Phase 5D columns and catches any NaN in primary metrics."""
    summary_row = {c: 0.0 for c in FINAL_SUMMARY_COLUMNS}
    summary_row.update(
        {
            "system_id": "local_neuro_symbolic_consensus",
            "family": "phase5_local_neuro_symbolic",
            "deployment_mode": "local_gpu_0usd",
            "evidence_regime": "curated_plus_pubmed_joint",
            "eval_split": "cv_5fold",
            "weight_col": "cv_weight",
            "n_claims": 429,
        }
    )
    df_sum = pd.DataFrame([summary_row], columns=list(FINAL_SUMMARY_COLUMNS))
    validate_dataframe_schema(df_sum, FINAL_SUMMARY_COLUMNS, FINAL_SUMMARY_PRIMARY_NON_NAN, "final_summary")

    # Inject a NaN into a primary metric and verify it raises AssertionError
    df_bad = df_sum.copy()
    df_bad.loc[0, "precision"] = np.nan
    with pytest.raises(AssertionError, match="NaNs"):
        validate_dataframe_schema(df_bad, FINAL_SUMMARY_COLUMNS, FINAL_SUMMARY_PRIMARY_NON_NAN, "final_summary")

    cl_row = {c: 0.0 for c in COST_LATENCY_COLUMNS}
    cl_row.update(
        {
            "system_id": "local_neuro_symbolic_cascade",
            "family": "phase5_local_neuro_symbolic",
            "deployment_mode": "local_gpu_0usd",
            "vram_gb": 4.8,
            "escalation_rate": 0.25,
        }
    )
    df_cl = pd.DataFrame([cl_row], columns=list(COST_LATENCY_COLUMNS))
    validate_dataframe_schema(df_cl, COST_LATENCY_COLUMNS, COST_LATENCY_PRIMARY_NON_NAN, "cost_latency")

    # Missing required column must raise AssertionError
    with pytest.raises(AssertionError, match="missing required columns"):
        validate_dataframe_schema(df_cl.drop(columns=["vram_gb"]), COST_LATENCY_COLUMNS, COST_LATENCY_PRIMARY_NON_NAN, "cost_latency")


def test_ablation_matrix_isolates_all_phase5_components() -> None:
    """Verify ablation matrix schema carries explicit boolean flags isolating all Phase 5 novelties."""
    required_flags = {
        "has_neg_fda_mining",
        "has_dual_role_neg",
        "has_conformal_cal",
        "has_margin_conformal",
        "has_cross_arch_consensus",
        "has_phase4_symbolic",
        "has_symbolic_veto",
        "is_cascade",
        "escalation_rate",
    }
    assert required_flags.issubset(set(PHASE5_ABLATION_COLUMNS))

    # Build minimal synthetic ablation rows flipping each component independently
    rows = []
    base = {c: 0.0 for c in PHASE5_ABLATION_COLUMNS}
    base.update(
        {
            "ablation_id": "base",
            "model_family": "deberta_v3_large",
            "input_mode": "prose_plus_kb",
            "evidence_regime": "curated_plus_pubmed_joint",
            "eval_split": "cv_5fold",
            "has_neg_fda_mining": True,
            "has_dual_role_neg": True,
            "has_conformal_cal": True,
            "has_margin_conformal": True,
            "has_cross_arch_consensus": False,
            "has_phase4_symbolic": False,
            "has_symbolic_veto": False,
            "is_cascade": False,
            "escalation_rate": 0.0,
        }
    )
    rows.append(base)
    for flag in sorted(required_flags - {"escalation_rate"}):
        r = dict(base)
        r["ablation_id"] = f"toggle_{flag}"
        r[flag] = not bool(base[flag])
        rows.append(r)

    df_ab = pd.DataFrame(rows, columns=list(PHASE5_ABLATION_COLUMNS))
    validate_dataframe_schema(df_ab, PHASE5_ABLATION_COLUMNS, PHASE5_ABLATION_PRIMARY_NON_NAN, "ablation_matrix")
    for flag in required_flags - {"escalation_rate"}:
        assert df_ab[flag].nunique() == 2


def test_paired_mcnemar_vs_gpt61_and_zero_gold_mutation() -> None:
    """Verify exact two-sided McNemar p-value calculation and confirm data/gold/ files are intact."""
    # 12 improvements (0->1) and 0 regressions (1->0) -> exact binomial two-sided p = 2 * 0.5^12 = 0.00048828125
    ref = np.array([True] * 10 + [False] * 12 + [False] * 8, dtype=bool)
    alt = np.array([True] * 10 + [True] * 12 + [False] * 8, dtype=bool)
    p_val = mcnemar_two_sided_p(ref, alt)
    assert p_val == pytest.approx(2.0 * (0.5 ** 12), rel=1e-9)

    # Identical arrays -> p = 1.0
    assert mcnemar_two_sided_p(ref, ref) == pytest.approx(1.0)

    # Confirm benchmark gold files exist and are readable without mutation
    repo_root = Path(__file__).resolve().parent.parent.parent
    if (repo_root / "data/benchmark/ddi_mech_claims.csv").exists():
        gold_files = [
            repo_root / "data/benchmark/ddi_mech_claims.csv",
            repo_root / "data/benchmark/drug_pairs.csv",
            repo_root / "data/benchmark/adversarial_exam.csv",
            repo_root / "data/benchmark/metadata.json",
        ]
    else:
        gold_files = [
            repo_root / "data/gold/expert_phase_d_v1/phase_d_expert_items_all_returned_2026-10-22.xlsx",
            repo_root / "data/gold/expert_round2_v1/adjudicated.csv",
            repo_root / "data/gold/expert_round3_v1/adjudicated.csv",
            repo_root / "data/gold/judge_exam_labels_v1.csv",
        ]
    hashes_before = {}
    for gf in gold_files:
        assert gf.exists(), f"Missing gold file: {gf}"
        hashes_before[gf] = hashlib.sha256(gf.read_bytes()).hexdigest()

    # Running calibration + overlay must never touch gold files
    df_syn = _make_synthetic_df(["TRUE"] * 10 + ["FALSE"] * 5)
    z = np.tile([3.0, 0.0, 0.0], (15, 1))
    calibrate_margin_conformal_selective(df_syn, z, enforce_no_test_leakage=False)

    for gf, h0 in hashes_before.items():
        assert hashlib.sha256(gf.read_bytes()).hexdigest() == h0


def test_three_tier_edge_cloud_routing_and_exact_cost_latency_accounting() -> None:
    """3-Tier Edge-Cloud router escalates only local disagreements to cloud with exact cost/latency."""
    labels = ["TRUE"] * 12 + ["UNCERTAIN"] * 4 + ["FALSE"] * 4
    df = _make_synthetic_df(labels)
    z_deb = np.zeros((20, 3), dtype=np.float64)
    z_mg = np.zeros((20, 3), dtype=np.float64)
    # 0..7: strong SUP agreement
    z_deb[0:8] = [8.0, 0.0, 0.0]
    z_mg[0:8] = [8.0, 0.0, 0.0]
    # 8..11: uncertain SUP in DeBERTa, SUP in MedGemma (agree SUP)
    z_deb[8:12] = [1.5, 1.0, 0.0]
    z_mg[8:12] = [5.0, 0.0, 0.0]
    # 12..15: INS agreement
    z_deb[12:16] = [0.0, 6.0, 0.0]
    z_mg[12:16] = [0.0, 6.0, 0.0]
    # 16..17: CON agreement
    z_deb[16:18] = [0.0, 0.0, 6.0]
    z_mg[16:18] = [0.0, 0.0, 6.0]
    # 18..19: cross-architecture CON disagreement (DeBERTa=CON, MedGemma=INS) -> cloud tie-breaker!
    z_deb[18:20] = [0.0, 0.0, 5.0]
    z_mg[18:20] = [0.0, 4.0, 0.0]

    sym_sup = np.zeros(20, dtype=bool)
    sym_sup[0] = True
    sym_con = np.zeros(20, dtype=bool)
    sym_con[16] = True

    cloud_acc = np.zeros(20, dtype=bool)
    cloud_flg = np.zeros(20, dtype=bool)
    cloud_flg[18:20] = True  # Cloud catches both disagreed FALSE claims!

    cas_cal = calibrate_fast_slow_cascade(
        df, z_deb, z_mg, sym_sup, sym_con, enforce_no_test_leakage=False
    )
    lat_deb, lat_mg, lat_cloud, lat_sym, cost_cloud = 0.03, 2.0, 2.5, 0.0005, 0.0016

    res_all = predict_three_tier_edge_cloud(
        cas_cal, z_deb, z_mg, cloud_acc, cloud_flg, sym_sup, sym_con,
        routing_policy=EDGE_CLOUD_MODE_ALL_DISAGREE,
        lat_deb=lat_deb, lat_mg=lat_mg, lat_cloud=lat_cloud, lat_sym=lat_sym, cost_cloud=cost_cloud,
    )
    # Exactly items 18 and 19 disagreed -> tier3_cloud_rate == 2/20 == 0.10
    assert res_all.tier3_cloud_mask.tolist() == [False] * 18 + [True, True]
    assert res_all.tier3_cloud_rate == pytest.approx(0.10)
    # Cloud resolved items 18 & 19 as CONTRADICTED -> all 4 FALSE items caught!
    assert np.all(res_all.flagged[16:20])
    assert not np.any(res_all.accepted & res_all.flagged)
    # Exact cost & latency formulas
    expected_cost_1k = 1000.0 * 0.10 * cost_cloud
    expected_lat = lat_deb + lat_sym + res_all.tier2_local_llm_rate * lat_mg + res_all.tier3_cloud_rate * lat_cloud
    assert res_all.cost_usd_per_1k == pytest.approx(expected_cost_1k, rel=1e-9)
    assert res_all.verifier_sec_per_claim == pytest.approx(expected_lat, rel=1e-9)

    # Cascade-disagree skips Tier 2 on confident fast-path items too -> strictly lower Tier 2 rate
    res_cas = predict_three_tier_edge_cloud(
        cas_cal, z_deb, z_mg, cloud_acc, cloud_flg, sym_sup, sym_con,
        routing_policy=EDGE_CLOUD_MODE_CASCADE_DISAGREE,
        lat_deb=lat_deb, lat_mg=lat_mg, lat_cloud=lat_cloud, lat_sym=lat_sym, cost_cloud=cost_cloud,
    )
    assert res_cas.tier2_local_llm_rate < res_all.tier2_local_llm_rate
    assert res_cas.verifier_sec_per_claim < res_all.verifier_sec_per_claim
    assert np.all(res_cas.flagged[16:20])

    # Con-disagree mode also triggers cleanly on 18 & 19
    res_con = predict_three_tier_edge_cloud(
        cas_cal, z_deb, z_mg, cloud_acc, cloud_flg, sym_sup, sym_con,
        routing_policy=EDGE_CLOUD_MODE_CON_DISAGREE,
    )
    assert np.all(res_con.tier3_cloud_mask[18:20])


def test_clinical_triage_metrics_sum_and_bounds() -> None:
    """Clinical triage auto_resolved_rate + pharmacist_defer_rate == 1.0 and bounds are exact."""
    labels = ["TRUE"] * 6 + ["FALSE"] * 2 + ["UNCERTAIN"] * 2
    df = _make_synthetic_df(labels)
    acc = np.array([True, True, True, True, False, False, True, False, False, False])
    flg = np.array([False, False, False, False, True, False, False, True, False, False])

    m = compute_clinical_triage_metrics(df, acc, flg)
    assert m["auto_approve_rate"] == pytest.approx(0.5)
    assert m["auto_approve_precision"] == pytest.approx(4 / 5)
    assert m["auto_alert_rate"] == pytest.approx(0.2)
    assert m["alert_fatigue_ffr"] == pytest.approx(1 / 6)
    assert m["auto_resolved_rate"] == pytest.approx(0.7)
    assert m["pharmacist_defer_rate"] == pytest.approx(0.3)
    assert m["auto_resolved_rate"] + m["pharmacist_defer_rate"] == pytest.approx(1.0)
    assert m["false_claims_intercepted_rate"] == pytest.approx(0.5)
    assert m["residual_false_accept_rate"] == pytest.approx(0.1)


def test_quote_grounding_exact_ellipsis_near_verbatim_and_ungrounded() -> None:
    """Quote grounding handles exact spans, ellipsis truncation, minor typos, KB grounding, and hallucinations."""
    prose = "Coadministration of trandolapril and cimetidine showed no difference in the pharmacokinetics of trandolaprilat."
    kb = "[FDA-CYP] Rifampin is a strong clinical inducer of CYP3A4."

    # 1. Exact substring with trailing ellipsis truncation
    r1 = evaluate_quote_grounding(
        "Coadministration of trandolapril and cimetidine showed no difference in the...", prose, kb
    )
    assert r1["exact_verbatim"] is True
    assert r1["near_verbatim"] is True
    assert r1["grounded_source"] == "prose"

    # 2. Exact KB span
    r2 = evaluate_quote_grounding("[FDA-CYP] Rifampin is a strong clinical inducer of CYP3A4.", prose, kb)
    assert r2["exact_verbatim"] is True
    assert r2["grounded_source"] == "kb"

    # 3. Near-verbatim with 1-char typo at truncation point
    r3 = evaluate_quote_grounding(
        "Coadministration of trandolapril and cimetidine showed no difference in the pharmacoc...", prose, kb
    )
    assert r3["exact_verbatim"] is False
    assert r3["near_verbatim"] is True
    assert r3["best_similarity"] >= 0.90

    # 4. Completely fabricated hallucinated quote
    r4 = evaluate_quote_grounding("Warfarin strongly induces CYP2D6 in hepatic microsomes.", prose, kb)
    assert r4["exact_verbatim"] is False
    assert r4["near_verbatim"] is False
    assert r4["grounded_source"] == "ungrounded"

    # 5. Empty quote
    r5 = evaluate_quote_grounding("", prose, kb)
    assert r5["non_empty"] is False
    assert r5["grounded_source"] == "empty"

