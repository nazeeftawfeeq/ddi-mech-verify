"""Phase 5D — Bidirectional Neuro-Symbolic Integration, Margin Conformal & Fast-Slow Cascade.

Combines locally fine-tuned 3-class verifiers (`DeBERTa-v3-Large` + `MedGemma-4B-QLoRA`)
with Phase 4's deterministic symbolic engine (`Task 5 Compositional + Task 6 Role-Consistency`)
under a zero-leakage, `$0.00/1k` local inference protocol:

1. **Unbounded Log-Odds Margin Split-Conformal Calibration:**
   Computes temperature-scaled class margins
       `m_sup = z_tilde_sup - max(z_tilde_ins, z_tilde_con)`
       `m_con = z_tilde_con - max(z_tilde_sup, z_tilde_ins)`
   and calibrates exact data-driven selective thresholds with finite-sample Clopper-Pearson
   upper confidence bounds (eliminating autoregressive LLM softmax saturation near `0.9999+`).
2. **Cross-Architecture Fusion & Asymmetric Consensus (`DeBERTa ∧ MedGemma`):**
   Fuses temperature-calibrated log-probabilities (`w_deb + w_mg = 1`, chosen strictly on the
   calibration split) for acceptance, while asymmetric consensus contradiction requires BOTH
   the bidirectional encoder (`DeBERTa-v3-Large`) and causal medical LLM (`MedGemma-4B-QLoRA`)
   to agree on `CONTRADICTED` via `m_con_cons = min(m_con_deb, m_con_mg)`.
3. **Bidirectional Neuro-Symbolic Reconciliation:**
   Deterministic 5-rule precedence truth table combining Phase 4 symbolic conflicts (`0%` FFR),
   **Backward Symbolic Veto** (authoritative KB support vetoes neural false flags, never firing
   when KB is silent), neural contradictions, and symbolic support overlay (`Policy P2`).
4. **Fast-Slow Clinical Cascade (`DeBERTa -> MedGemma`):**
   Runs `DeBERTa` (`~0.03s`) + deterministic symbolic rules (`~0.0005s`) first and escalates
   only uncertain or neural-contradicted non-symbolic claims to `MedGemma-4B-QLoRA` (`~2.1s`),
   preserving consensus contradiction recall with exact empirical latency accounting.

Design invariants:
  - Zero module-level mutable global state; zero network or GPU calls.
  - Always calls `bench.assert_no_test_drug_leakage(...)` when calibrating on Dev.
  - Mutually exclusive `accepted` and `flagged` boolean masks guaranteed everywhere.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
import re
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import log_softmax

from src.v2.benchmark import UnifiedBenchmark, evaluate_predictions
from src.v2.checkers import _CORE_METRIC_COLUMNS, CV_SUMMARY_COLUMNS
from src.v2.conformal_calibration import (
    DEFAULT_ACCEPT_ALPHAS,
    DEFAULT_DELTA,
    DEFAULT_FLAG_ALPHAS,
    IDX_CONTRADICTED,
    IDX_INSUFFICIENT,
    IDX_SUPPORTED,
    ThresholdCalibrationPoint,
    _as_logits_2d,
    _as_weights,
    _effective_n,
    benchmark_labels_to_3class_targets,
    clopper_pearson_ucb,
    fit_temperature_scaling,
    weighted_nll,
)

# ---------------------------------------------------------------------------
# Constants & Canonical Output Schemas (§9)
# ---------------------------------------------------------------------------

POLICY_P1_CONFLICT_ONLY: str = "P1"
POLICY_P2_SUPPORT_OVERLAY: str = "P2"

FUSION_MODE_ADDITIVE: str = "additive_ensemble"
FUSION_MODE_CONSENSUS: str = "asymmetric_consensus"

DEFAULT_FUSION_WEIGHT_GRID: tuple[float, ...] = (0.3, 0.4, 0.5, 0.6, 0.7)

FINAL_SUMMARY_COLUMNS: tuple[str, ...] = (
    "system_id",
    "family",
    "deployment_mode",
    "evidence_regime",
    "eval_split",
    "weight_col",
    "escalation_rate",
    *_CORE_METRIC_COLUMNS,
    "delta_cov_vs_gpt61",
    "delta_cov_ci_low",
    "delta_cov_ci_high",
    "mcnemar_p_cov_vs_gpt61",
    "delta_false_sens_vs_gpt61",
    "delta_false_sens_ci_low",
    "delta_false_sens_ci_high",
    "mcnemar_p_false_sens_vs_gpt61",
    "exam_far",
    "exam_catch",
    "scifact_macro_f1",
    "sec_per_claim",
    "cost_usd_per_1k",
)

FINAL_SUMMARY_PRIMARY_NON_NAN: tuple[str, ...] = (
    "system_id",
    "family",
    "deployment_mode",
    "evidence_regime",
    "eval_split",
    "n_claims",
    "coverage",
    "precision",
    "false_sensitivity",
    "false_sensitivity_raw",
    "false_flag_rate",
    "delta_cov_vs_gpt61",
    "mcnemar_p_cov_vs_gpt61",
    "delta_false_sens_vs_gpt61",
    "mcnemar_p_false_sens_vs_gpt61",
    "sec_per_claim",
    "cost_usd_per_1k",
)

PHASE5_5FOLD_CV_COLUMNS: tuple[str, ...] = (
    *CV_SUMMARY_COLUMNS,
    "system_id",
    "family",
    "deployment_mode",
    "escalation_rate",
    "fold_pair_cov_min",
    "fold_pair_cov_max",
    "fold_pair_cov_std",
    "fold_false_sens_min",
    "fold_false_sens_max",
    "fold_false_sens_std",
    "oof_mcnemar_p_cov_vs_gpt61",
    "oof_mcnemar_p_pair_cov_vs_gpt61",
    "oof_mcnemar_p_false_sens_vs_gpt61",
    "sec_per_claim",
    "cost_usd_per_1k",
)

PHASE5_5FOLD_CV_PRIMARY_NON_NAN: tuple[str, ...] = (
    "system_id",
    "retriever_or_regime_id",
    "n_claims",
    "coverage",
    "precision",
    "false_sensitivity",
    "false_sensitivity_raw",
    "false_flag_rate",
    "fold_pair_cov_std",
    "fold_false_sens_std",
    "oof_mcnemar_p_cov_vs_gpt61",
    "oof_mcnemar_p_pair_cov_vs_gpt61",
    "oof_mcnemar_p_false_sens_vs_gpt61",
    "sec_per_claim",
    "cost_usd_per_1k",
)

COST_LATENCY_COLUMNS: tuple[str, ...] = (
    "system_id",
    "family",
    "deployment_mode",
    "vram_gb",
    "escalation_rate",
    "retrieval_ms_per_claim",
    "verifier_sec_per_claim",
    "total_sec_per_claim",
    "cost_usd_per_1k",
    "cv_coverage",
    "cv_precision",
    "cv_false_sensitivity_raw",
    "cv_ffr",
    "test_full_false_sensitivity_raw",
    "exam_far",
    "exam_catch",
)

COST_LATENCY_PRIMARY_NON_NAN: tuple[str, ...] = (
    "system_id",
    "family",
    "deployment_mode",
    "vram_gb",
    "escalation_rate",
    "retrieval_ms_per_claim",
    "verifier_sec_per_claim",
    "total_sec_per_claim",
    "cost_usd_per_1k",
    "cv_coverage",
    "cv_precision",
    "cv_false_sensitivity_raw",
    "cv_ffr",
    "test_full_false_sensitivity_raw",
    "exam_far",
    "exam_catch",
)

PHASE5_ABLATION_COLUMNS: tuple[str, ...] = (
    "ablation_id",
    "model_family",
    "input_mode",
    "has_neg_fda_mining",
    "has_dual_role_neg",
    "has_conformal_cal",
    "has_margin_conformal",
    "has_cross_arch_consensus",
    "has_phase4_symbolic",
    "has_symbolic_veto",
    "is_cascade",
    "escalation_rate",
    "evidence_regime",
    "eval_split",
    "coverage",
    "coverage_pair_interaction",
    "precision",
    "false_sensitivity",
    "false_sensitivity_raw",
    "false_flag_rate",
    "contradiction_precision",
    "exam_far",
    "exam_catch",
    "scifact_macro_f1",
    "sec_per_claim",
    "cost_usd_per_1k",
)

PHASE5_ABLATION_PRIMARY_NON_NAN: tuple[str, ...] = (
    "ablation_id",
    "model_family",
    "input_mode",
    "evidence_regime",
    "eval_split",
    "coverage",
    "precision",
    "false_sensitivity",
    "false_sensitivity_raw",
    "false_flag_rate",
    "exam_far",
    "exam_catch",
    "sec_per_claim",
    "cost_usd_per_1k",
)

REFUTABLE_CEILING_COLUMNS: tuple[str, ...] = (
    "system_id",
    "evidence_regime",
    "ceiling_set",
    "category",
    "n_items",
    "n_flagged",
    "recall",
    "recall_ci_low",
    "recall_ci_high",
)

EDGE_CLOUD_MODE_CON_DISAGREE: str = "edge_cloud_con_disagree"
EDGE_CLOUD_MODE_ALL_DISAGREE: str = "edge_cloud_all_disagree"
EDGE_CLOUD_MODE_CASCADE_DISAGREE: str = "edge_cloud_cascade_disagree"
EDGE_CLOUD_MODE_DISAGREE_PLUS_BOUNDARY: str = "edge_cloud_disagree_plus_boundary"

EDGE_CLOUD_FRONTIER_COLUMNS: tuple[str, ...] = (
    "system_id",
    "routing_policy",
    "evidence_regime",
    "eval_split",
    "weight_col",
    "tier1_symbolic_short_rate",
    "tier2_local_llm_rate",
    "tier3_cloud_rate",
    *_CORE_METRIC_COLUMNS,
    "delta_cov_vs_gpt61",
    "mcnemar_p_cov_vs_gpt61",
    "delta_false_sens_vs_gpt61",
    "mcnemar_p_false_sens_vs_gpt61",
    "verifier_sec_per_claim",
    "total_sec_per_claim",
    "cost_usd_per_1k",
    "cost_savings_pct_vs_gpt61_p4",
)

EDGE_CLOUD_PRIMARY_NON_NAN: tuple[str, ...] = (
    "system_id",
    "routing_policy",
    "evidence_regime",
    "eval_split",
    "tier1_symbolic_short_rate",
    "tier2_local_llm_rate",
    "tier3_cloud_rate",
    "coverage",
    "precision",
    "false_sensitivity",
    "false_sensitivity_raw",
    "false_flag_rate",
    "verifier_sec_per_claim",
    "total_sec_per_claim",
    "cost_usd_per_1k",
)

CLINICAL_TRIAGE_COLUMNS: tuple[str, ...] = (
    "system_id",
    "deployment_mode",
    "evidence_regime",
    "eval_split",
    "n_claims",
    "auto_approve_rate",
    "auto_approve_precision",
    "auto_alert_rate",
    "auto_alert_precision",
    "alert_fatigue_ffr",
    "auto_resolved_rate",
    "pharmacist_defer_rate",
    "false_claims_intercepted_rate",
    "residual_false_accept_rate",
    "sec_per_claim",
    "cost_usd_per_1k",
)

CLINICAL_TRIAGE_PRIMARY_NON_NAN: tuple[str, ...] = (
    "system_id",
    "deployment_mode",
    "evidence_regime",
    "eval_split",
    "n_claims",
    "auto_approve_rate",
    "auto_approve_precision",
    "auto_alert_rate",
    "alert_fatigue_ffr",
    "auto_resolved_rate",
    "pharmacist_defer_rate",
    "false_claims_intercepted_rate",
    "residual_false_accept_rate",
    "sec_per_claim",
    "cost_usd_per_1k",
)

QUOTE_GROUNDING_COLUMNS: tuple[str, ...] = (
    "model_id",
    "evidence_regime",
    "eval_split",
    "n_claims",
    "n_decided_claims",
    "n_with_nonempty_quote",
    "quote_presence_rate",
    "exact_verbatim_rate",
    "near_verbatim_rate_ge90",
    "mean_token_containment",
    "pct_grounded_in_prose",
    "pct_grounded_in_kb",
    "pct_ungrounded",
)

QUOTE_GROUNDING_PRIMARY_NON_NAN: tuple[str, ...] = (
    "model_id",
    "evidence_regime",
    "eval_split",
    "n_claims",
    "n_decided_claims",
    "quote_presence_rate",
    "exact_verbatim_rate",
    "near_verbatim_rate_ge90",
    "mean_token_containment",
)


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MarginConformalResult:
    """Temperature + unbounded log-odds margin Split-Conformal calibration artifact."""

    temperature: float
    nll_before: float
    nll_after: float
    delta: float
    primary_tau_m_sup: float
    primary_tau_m_con: float
    primary_cal_precision: float | None
    primary_cal_coverage: float | None
    primary_cal_ffr: float | None
    primary_cal_false_sensitivity: float | None
    accept_points: tuple[ThresholdCalibrationPoint, ...]
    flag_points: tuple[ThresholdCalibrationPoint, ...]
    require_strict_pos_con: bool = False


@dataclass(frozen=True)
class CrossArchCalibrationResult:
    """Calibrated cross-architecture fusion / asymmetric consensus artifact."""

    temp_deb: float
    temp_mg: float
    w_deb: float
    w_mg: float
    mode: str
    margin_cal: MarginConformalResult


@dataclass(frozen=True)
class BidirectionalOverlayResult:
    """Result of deterministic 5-rule bidirectional neuro-symbolic reconciliation."""

    accepted: np.ndarray
    flagged: np.ndarray
    verdicts: np.ndarray
    n_sym_conflict: int
    n_vetoed: int
    n_sym_support_added: int


@dataclass(frozen=True)
class CascadeCalibrationResult:
    """Calibrated Fast-Slow Clinical Cascade (`DeBERTa -> MedGemma`) routing parameters."""

    consensus_cal: CrossArchCalibrationResult
    deb_single_cal: MarginConformalResult
    tau_low_sup: float
    tau_high_sup: float
    tau_con_trigger: float
    cal_escalation_rate: float


@dataclass(frozen=True)
class CascadePredictionResult:
    """Predictions, escalation diagnostics, and exact latency for the Fast-Slow Cascade."""

    accepted: np.ndarray
    flagged: np.ndarray
    verdicts: np.ndarray
    escalated_mask: np.ndarray
    escalation_rate: float
    n_sym_short_circuit: int
    n_vetoed: int
    verifier_sec_per_claim: float


@dataclass(frozen=True)
class ThreeTierEdgeCloudResult:
    """Predictions and exact tier routing / latency / cost accounting for 3-Tier Edge-Cloud Routing."""

    accepted: np.ndarray
    flagged: np.ndarray
    verdicts: np.ndarray
    tier1_symbolic_short_mask: np.ndarray
    tier2_local_llm_mask: np.ndarray
    tier3_cloud_mask: np.ndarray
    tier1_symbolic_short_rate: float
    tier2_local_llm_rate: float
    tier3_cloud_rate: float
    n_vetoed: int
    per_claim_latency_sec: np.ndarray
    per_claim_cost_usd: np.ndarray
    verifier_sec_per_claim: float
    cost_usd_per_1k: float


# ---------------------------------------------------------------------------
# 1. Unbounded Log-Odds Margin Split-Conformal Calibration (§8.3.1)
# ---------------------------------------------------------------------------


def _enforce_dev_anti_leakage(
    cal_df: pd.DataFrame,
    bench: UnifiedBenchmark | None,
    enforce_no_test_leakage: bool,
) -> None:
    if bench is not None and enforce_no_test_leakage:
        cal_drugs: set[str] = set()
        for col in ("drug_a_id", "drug_b_id"):
            if col in cal_df.columns:
                cal_drugs.update(str(x) for x in cal_df[col].dropna() if str(x).strip())
        bench.assert_no_test_drug_leakage(cal_drugs)


def compute_class_margins(
    logits: np.ndarray | Sequence[Sequence[float]],
    temperature: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute unbounded temperature-scaled log-odds margins `(m_sup, m_con)`.

    For `z_tilde = logits / temperature`:
        `m_sup = z_tilde[:, 0] - max(z_tilde[:, 1], z_tilde[:, 2])`
        `m_con = z_tilde[:, 2] - max(z_tilde[:, 0], z_tilde[:, 1])`
    """
    if temperature <= 0.0 or not np.isfinite(temperature):
        raise ValueError(f"Temperature must be positive and finite, got {temperature}")
    z = _as_logits_2d(logits) / float(temperature)
    m_sup = z[:, IDX_SUPPORTED] - np.maximum(z[:, IDX_INSUFFICIENT], z[:, IDX_CONTRADICTED])
    m_con = z[:, IDX_CONTRADICTED] - np.maximum(z[:, IDX_SUPPORTED], z[:, IDX_INSUFFICIENT])
    return m_sup.astype(np.float64), m_con.astype(np.float64)


def build_margin_candidate_grid(
    margins: np.ndarray | Sequence[float],
    *,
    min_tau: float = 0.0,
    max_unique: int = 512,
) -> np.ndarray:
    """Build exact sorted candidate margin thresholds from calibration margins + upper sentinel."""
    arr = np.asarray(margins, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    pos = np.unique(finite[finite >= float(min_tau)])
    if len(pos) > max_unique:
        quantiles = np.linspace(0.0, 1.0, max_unique)
        pos = np.unique(np.quantile(pos, quantiles))
    upper_sentinel = float(max(float(pos[-1]) if len(pos) else float(min_tau), float(min_tau)) + 1.0)
    vals = np.unique(np.concatenate(([float(min_tau)], pos, [upper_sentinel])))
    return np.sort(vals)


def predict_margin_selective(
    m_sup: np.ndarray | Sequence[float],
    m_con: np.ndarray | Sequence[float],
    tau_m_sup: float,
    tau_m_con: float,
    *,
    require_strict_pos_con: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert unbounded margins `(m_sup, m_con)` into conservative mutually exclusive verdicts.

    Ties (`m_sup == m_con`) ALWAYS abstain (`INSUFFICIENT`), and `accepted & flagged` is
    guaranteed all-False. When `require_strict_pos_con=True`, contradiction flags also require
    `m_con > 0.0` (used for strict asymmetric consensus).
    """
    ms = np.asarray(m_sup, dtype=np.float64)
    mc = np.asarray(m_con, dtype=np.float64)
    if ms.shape != mc.shape or ms.ndim != 1:
        raise ValueError(f"Expected 1D margin arrays of equal length, got {ms.shape} and {mc.shape}")

    accepted = (ms >= float(tau_m_sup)) & (ms > mc)
    if require_strict_pos_con:
        flagged = (mc >= float(tau_m_con)) & (mc > 0.0) & (mc > ms)
    else:
        flagged = (mc >= float(tau_m_con)) & (mc > ms)

    # Defensive mutual exclusivity guard
    accepted = accepted & (~flagged)

    verdicts = np.full(len(ms), "INSUFFICIENT", dtype=object)
    verdicts[accepted] = "SUPPORTED"
    verdicts[flagged] = "CONTRADICTED"
    return accepted, flagged, verdicts


def select_margin_acceptance_threshold(
    m_sup: np.ndarray,
    m_con: np.ndarray,
    labels: np.ndarray,
    weights: np.ndarray,
    alpha_acc: float,
    *,
    delta: float = DEFAULT_DELTA,
    tau_grid: np.ndarray | None = None,
) -> ThresholdCalibrationPoint:
    """Select smallest margin `tau_m_sup` achieving Clopper-Pearson `UCB_{1-delta}(FAR) <= alpha_acc`."""
    grid = (
        build_margin_candidate_grid(m_sup, min_tau=0.0)
        if tau_grid is None
        else np.asarray(tau_grid, dtype=np.float64)
    )
    is_true = labels == "TRUE"
    is_false = labels == "FALSE"
    is_decided = is_true | is_false

    last_stats = (float(grid[-1]), 0.0, 1.0, 0.0, 0)
    for tau in grid:
        sel = (m_sup >= tau) & (m_sup > m_con) & is_decided
        w_sel = weights[sel]
        n_sel = int(sel.sum())
        n_eff = _effective_n(w_sel)
        if n_sel == 0 or n_eff <= 0.0:
            emp_far = 0.0
            ucb_far = 1.0
        else:
            emp_far = float(weights[sel & is_false].sum() / w_sel.sum())
            ucb_far = clopper_pearson_ucb(emp_far * n_eff, n_eff, delta=delta)
        last_stats = (float(tau), emp_far, ucb_far, n_eff, n_sel)
        if n_sel > 0 and ucb_far <= float(alpha_acc):
            return ThresholdCalibrationPoint(
                target_alpha=float(alpha_acc),
                tau=float(tau),
                ucb_bound_met=True,
                cal_emp_risk=emp_far,
                cal_ucb_risk=ucb_far,
                cal_n_eff=n_eff,
                cal_n_selected=n_sel,
            )

    tau_fb, emp_fb, ucb_fb, neff_fb, nsel_fb = last_stats
    return ThresholdCalibrationPoint(
        target_alpha=float(alpha_acc),
        tau=tau_fb,
        ucb_bound_met=False,
        cal_emp_risk=emp_fb,
        cal_ucb_risk=ucb_fb,
        cal_n_eff=neff_fb,
        cal_n_selected=nsel_fb,
    )


def select_margin_flagging_threshold(
    m_sup: np.ndarray,
    m_con: np.ndarray,
    labels: np.ndarray,
    weights: np.ndarray,
    alpha_flg: float,
    *,
    delta: float = DEFAULT_DELTA,
    tau_grid: np.ndarray | None = None,
    require_strict_pos_con: bool = False,
) -> ThresholdCalibrationPoint:
    """Select smallest margin `tau_m_con` achieving Clopper-Pearson `UCB_{1-delta}(FFR) <= alpha_flg`."""
    grid = (
        build_margin_candidate_grid(m_con, min_tau=0.0)
        if tau_grid is None
        else np.asarray(tau_grid, dtype=np.float64)
    )
    is_true = labels == "TRUE"
    w_true = weights[is_true]
    n_eff_true = _effective_n(w_true)
    w_true_sum = float(w_true.sum())

    last_stats = (float(grid[-1]), 0.0, 1.0, n_eff_true, 0)
    for tau in grid:
        if require_strict_pos_con:
            flg = (m_con >= tau) & (m_con > 0.0) & (m_con > m_sup)
        else:
            flg = (m_con >= tau) & (m_con > m_sup)
        flg_true = flg & is_true
        n_flg_all = int(flg.sum())
        if w_true_sum <= 0.0 or n_eff_true <= 0.0:
            emp_ffr = 0.0
            ucb_ffr = 1.0
        else:
            emp_ffr = float(weights[flg_true].sum() / w_true_sum)
            ucb_ffr = clopper_pearson_ucb(emp_ffr * n_eff_true, n_eff_true, delta=delta)
        last_stats = (float(tau), emp_ffr, ucb_ffr, n_eff_true, n_flg_all)
        if w_true_sum > 0.0 and ucb_ffr <= float(alpha_flg):
            return ThresholdCalibrationPoint(
                target_alpha=float(alpha_flg),
                tau=float(tau),
                ucb_bound_met=True,
                cal_emp_risk=emp_ffr,
                cal_ucb_risk=ucb_ffr,
                cal_n_eff=n_eff_true,
                cal_n_selected=n_flg_all,
            )

    tau_fb, emp_fb, ucb_fb, neff_fb, nsel_fb = last_stats
    return ThresholdCalibrationPoint(
        target_alpha=float(alpha_flg),
        tau=tau_fb,
        ucb_bound_met=False,
        cal_emp_risk=emp_fb,
        cal_ucb_risk=ucb_fb,
        cal_n_eff=neff_fb,
        cal_n_selected=nsel_fb,
    )


def select_dev_primary_margin_operating_point(
    cal_df: pd.DataFrame,
    m_sup: np.ndarray,
    m_con: np.ndarray,
    *,
    weight_col: str | None = None,
    min_precision: float = 0.95,
    max_ffr: float = 0.025,
    sup_grid: np.ndarray | None = None,
    con_grid: np.ndarray | None = None,
    require_strict_pos_con: bool = False,
) -> tuple[float, float, dict[str, Any]]:
    """Select frozen primary margin thresholds `(tau_m_sup*, tau_m_con*)` strictly on `cal_df`."""
    s_grid = (
        build_margin_candidate_grid(m_sup, min_tau=0.0)
        if sup_grid is None
        else np.asarray(sup_grid, dtype=np.float64)
    )
    c_grid = (
        build_margin_candidate_grid(m_con, min_tau=0.0)
        if con_grid is None
        else np.asarray(con_grid, dtype=np.float64)
    )
    labels = cal_df["label"].to_numpy()
    is_true = labels == "TRUE"
    is_false = labels == "FALSE"
    is_decided = is_true | is_false
    w = (
        np.ones(len(cal_df), dtype=np.float64)
        if weight_col is None
        else cal_df[weight_col].to_numpy(dtype=np.float64)
    )
    w_total = float(w.sum())
    w_true_total = float(w[is_true].sum())
    w_false_total = float(w[is_false].sum())
    n_false_raw = int(is_false.sum())

    # 1. Select tau_m_sup* maximizing weighted coverage subject to precision >= min_precision
    best_sup_feasible: tuple[float, float, float] | None = None
    best_sup_fallback: tuple[float, float, float] | None = None
    tau_sup_star = float(s_grid[-1])
    tau_sup_fb = float(s_grid[-1])

    for tau in s_grid:
        acc = (m_sup >= tau) & (m_sup > m_con)
        acc_dec = acc & is_decided
        w_acc_dec = float(w[acc_dec].sum())
        if w_acc_dec <= 0.0:
            continue
        prec = float(w[acc & is_true].sum() / w_acc_dec)
        cov = float(w[acc].sum() / w_total) if w_total > 0.0 else 0.0
        if prec >= float(min_precision):
            score = (round(cov, 8), round(prec, 8), -float(tau))
            if best_sup_feasible is None or score > best_sup_feasible:
                best_sup_feasible = score
                tau_sup_star = float(tau)
        fb_score = (round(prec, 8), round(cov, 8), -float(tau))
        if best_sup_fallback is None or fb_score > best_sup_fallback:
            best_sup_fallback = fb_score
            tau_sup_fb = float(tau)

    chosen_tau_sup = tau_sup_star if best_sup_feasible is not None else tau_sup_fb

    # 2. Select tau_m_con* maximizing weighted false sensitivity subject to FFR <= max_ffr
    best_con_feasible: tuple[float, float, float, float] | None = None
    best_con_fallback: tuple[float, float, float] | None = None
    tau_con_star = float(c_grid[-1])
    tau_con_fb = float(c_grid[-1])

    for tau in c_grid:
        if require_strict_pos_con:
            flg = (m_con >= tau) & (m_con > 0.0) & (m_con > m_sup)
        else:
            flg = (m_con >= tau) & (m_con > m_sup)
        ffr = float(w[flg & is_true].sum() / w_true_total) if w_true_total > 0.0 else 0.0
        w_sens = float(w[flg & is_false].sum() / w_false_total) if w_false_total > 0.0 else 0.0
        raw_sens = float((flg & is_false).sum() / n_false_raw) if n_false_raw > 0 else 0.0
        w_flg_dec = float(w[flg & is_decided].sum())
        cprec = float(w[flg & is_false].sum() / w_flg_dec) if w_flg_dec > 0.0 else 0.0
        if ffr <= float(max_ffr):
            score = (round(w_sens, 8), round(raw_sens, 8), round(cprec, 8), -float(tau))
            if best_con_feasible is None or score > best_con_feasible:
                best_con_feasible = score
                tau_con_star = float(tau)
        fb_score = (-round(ffr, 8), round(w_sens, 8), float(tau))
        if best_con_fallback is None or fb_score > best_con_fallback:
            best_con_fallback = fb_score
            tau_con_fb = float(tau)

    chosen_tau_con = tau_con_star if best_con_feasible is not None else tau_con_fb
    acc_m, flg_m, _ = predict_margin_selective(
        m_sup,
        m_con,
        chosen_tau_sup,
        chosen_tau_con,
        require_strict_pos_con=require_strict_pos_con,
    )
    metrics = evaluate_predictions(cal_df, acc_m, flg_m, weight_col=weight_col)
    return chosen_tau_sup, chosen_tau_con, metrics


def calibrate_margin_from_scores(
    cal_df: pd.DataFrame,
    m_sup: np.ndarray,
    m_con: np.ndarray,
    *,
    temperature: float = 1.0,
    nll_before: float = 0.0,
    nll_after: float = 0.0,
    weight_col: str | None = None,
    accept_alphas: Sequence[float] = DEFAULT_ACCEPT_ALPHAS,
    flag_alphas: Sequence[float] = DEFAULT_FLAG_ALPHAS,
    delta: float = DEFAULT_DELTA,
    min_precision: float = 0.95,
    max_ffr: float = 0.025,
    min_tau_sup: float = 0.0,
    min_tau_con: float = 0.0,
    require_strict_pos_con: bool = False,
) -> MarginConformalResult:
    """Calibrate Split-Conformal & primary operating thresholds directly on `(m_sup, m_con)`."""
    if len(m_sup) != len(cal_df) or len(m_con) != len(cal_df):
        raise ValueError("Margin lengths must match cal_df length")
    w = (
        np.ones(len(cal_df), dtype=np.float64)
        if weight_col is None
        else cal_df[weight_col].to_numpy(dtype=np.float64)
    )
    labels = cal_df["label"].to_numpy()
    s_grid = build_margin_candidate_grid(m_sup, min_tau=min_tau_sup)
    c_grid = build_margin_candidate_grid(m_con, min_tau=min_tau_con)

    acc_pts = tuple(
        select_margin_acceptance_threshold(m_sup, m_con, labels, w, a, delta=delta, tau_grid=s_grid)
        for a in accept_alphas
    )
    flg_pts = tuple(
        select_margin_flagging_threshold(
            m_sup,
            m_con,
            labels,
            w,
            a,
            delta=delta,
            tau_grid=c_grid,
            require_strict_pos_con=require_strict_pos_con,
        )
        for a in flag_alphas
    )

    tau_sup_star, tau_con_star, cal_metrics = select_dev_primary_margin_operating_point(
        cal_df,
        m_sup,
        m_con,
        weight_col=weight_col,
        min_precision=min_precision,
        max_ffr=max_ffr,
        sup_grid=s_grid,
        con_grid=c_grid,
        require_strict_pos_con=require_strict_pos_con,
    )

    return MarginConformalResult(
        temperature=float(temperature),
        nll_before=float(nll_before),
        nll_after=float(nll_after),
        delta=float(delta),
        primary_tau_m_sup=float(tau_sup_star),
        primary_tau_m_con=float(tau_con_star),
        primary_cal_precision=cal_metrics["precision"],
        primary_cal_coverage=cal_metrics["coverage"],
        primary_cal_ffr=cal_metrics["false_flag_rate"],
        primary_cal_false_sensitivity=cal_metrics["false_sensitivity"],
        accept_points=acc_pts,
        flag_points=flg_pts,
        require_strict_pos_con=bool(require_strict_pos_con),
    )


def calibrate_margin_conformal_selective(
    cal_df: pd.DataFrame,
    cal_logits: np.ndarray | Sequence[Sequence[float]],
    *,
    bench: UnifiedBenchmark | None = None,
    enforce_no_test_leakage: bool = True,
    weight_col: str | None = None,
    accept_alphas: Sequence[float] = DEFAULT_ACCEPT_ALPHAS,
    flag_alphas: Sequence[float] = DEFAULT_FLAG_ALPHAS,
    delta: float = DEFAULT_DELTA,
    min_precision: float = 0.95,
    max_ffr: float = 0.025,
    fit_temp: bool = True,
    min_tau_sup: float = 0.0,
    min_tau_con: float = 0.0,
) -> MarginConformalResult:
    """Fit temperature scaling + unbounded log-odds margin conformal thresholds strictly on `cal_df`."""
    _enforce_dev_anti_leakage(cal_df, bench, enforce_no_test_leakage)
    z = _as_logits_2d(cal_logits)
    if len(z) != len(cal_df):
        raise ValueError(f"Logits length {len(z)} does not match cal_df length {len(cal_df)}")

    w = _as_weights(
        len(cal_df),
        None if weight_col is None else cal_df[weight_col].to_numpy(dtype=np.float64),
    )
    targets = benchmark_labels_to_3class_targets(cal_df["label"])
    if fit_temp:
        temp, nll_before, nll_after = fit_temperature_scaling(z, targets, weights=w)
    else:
        temp = 1.0
        nll_before = weighted_nll(z, targets, temperature=1.0, weights=w)
        nll_after = nll_before

    m_sup, m_con = compute_class_margins(z, temperature=temp)
    return calibrate_margin_from_scores(
        cal_df,
        m_sup,
        m_con,
        temperature=temp,
        nll_before=nll_before,
        nll_after=nll_after,
        weight_col=weight_col,
        accept_alphas=accept_alphas,
        flag_alphas=flag_alphas,
        delta=delta,
        min_precision=min_precision,
        max_ffr=max_ffr,
        min_tau_sup=min_tau_sup,
        min_tau_con=min_tau_con,
        require_strict_pos_con=False,
    )


# ---------------------------------------------------------------------------
# 2. Cross-Architecture Fusion & Asymmetric Consensus (§8.3.2)
# ---------------------------------------------------------------------------


def fuse_temperature_scaled_logits(
    z_deb: np.ndarray | Sequence[Sequence[float]],
    z_mg: np.ndarray | Sequence[Sequence[float]],
    temp_deb: float,
    temp_mg: float,
    w_deb: float,
) -> np.ndarray:
    """Fuse temperature-normalized log-probabilities with convex weights `w_deb + w_mg = 1`.

    Normalizing each row via `log_softmax(z / T)` preserves exact single-model margins while
    removing arbitrary per-architecture constant logit offsets (e.g., generative log-probs vs.
    encoder linear logits).
    """
    if not (0.0 <= float(w_deb) <= 1.0):
        raise ValueError(f"w_deb must lie in [0, 1], got {w_deb}")
    if temp_deb <= 0.0 or temp_mg <= 0.0:
        raise ValueError(f"Temperatures must be positive, got ({temp_deb}, {temp_mg})")

    zd = _as_logits_2d(z_deb)
    zm = _as_logits_2d(z_mg)
    if zd.shape != zm.shape:
        raise ValueError(f"Logit shapes must match, got {zd.shape} vs {zm.shape}")

    u_deb = log_softmax(zd / float(temp_deb), axis=1)
    u_mg = log_softmax(zm / float(temp_mg), axis=1)
    w_d = float(w_deb)
    w_m = 1.0 - w_d
    return (w_d * u_deb + w_m * u_mg).astype(np.float64)


def select_fusion_weight_on_cal(
    cal_df: pd.DataFrame,
    z_deb: np.ndarray | Sequence[Sequence[float]],
    z_mg: np.ndarray | Sequence[Sequence[float]],
    temp_deb: float,
    temp_mg: float,
    *,
    weight_col: str | None = None,
    candidate_weights: Sequence[float] = DEFAULT_FUSION_WEIGHT_GRID,
) -> float:
    """Select scalar convex fusion weight `w_deb` minimizing weighted 3-class NLL on `cal_df`."""
    w = _as_weights(
        len(cal_df),
        None if weight_col is None else cal_df[weight_col].to_numpy(dtype=np.float64),
    )
    targets = benchmark_labels_to_3class_targets(cal_df["label"])

    best_w = 0.5
    best_key: tuple[float, float] | None = None
    for cand in candidate_weights:
        z_fused = fuse_temperature_scaled_logits(z_deb, z_mg, temp_deb, temp_mg, float(cand))
        nll = weighted_nll(z_fused, targets, temperature=1.0, weights=w)
        # Prefer lower NLL; tie-break closest to balanced 0.5
        key = (round(nll, 8), abs(float(cand) - 0.5))
        if best_key is None or key < best_key:
            best_key = key
            best_w = float(cand)
    return best_w


def compute_cross_arch_margins(
    z_deb: np.ndarray | Sequence[Sequence[float]],
    z_mg: np.ndarray | Sequence[Sequence[float]],
    temp_deb: float,
    temp_mg: float,
    w_deb: float,
    *,
    mode: str = FUSION_MODE_CONSENSUS,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute `(m_sup, m_con)` for either additive ensemble or asymmetric consensus.

    - `additive_ensemble`: both `m_sup` and `m_con` come from the temperature-normalized
      fused logits `z_ens`.
    - `asymmetric_consensus`: `m_sup` comes from `z_ens`, while `m_con = min(m_con_deb, m_con_mg)`
      enforcing strict cross-architecture agreement on `CONTRADICTED`.
    """
    if mode not in (FUSION_MODE_ADDITIVE, FUSION_MODE_CONSENSUS):
        raise ValueError(f"Unknown fusion mode: {mode!r}")

    z_ens = fuse_temperature_scaled_logits(z_deb, z_mg, temp_deb, temp_mg, w_deb)
    m_sup_ens, m_con_ens = compute_class_margins(z_ens, temperature=1.0)
    if mode == FUSION_MODE_ADDITIVE:
        return m_sup_ens, m_con_ens

    _, m_con_deb = compute_class_margins(z_deb, temperature=temp_deb)
    _, m_con_mg = compute_class_margins(z_mg, temperature=temp_mg)
    m_con_cons = np.minimum(m_con_deb, m_con_mg).astype(np.float64)
    return m_sup_ens, m_con_cons


def calibrate_cross_arch_system(
    cal_df: pd.DataFrame,
    z_deb: np.ndarray | Sequence[Sequence[float]],
    z_mg: np.ndarray | Sequence[Sequence[float]],
    *,
    mode: str = FUSION_MODE_CONSENSUS,
    bench: UnifiedBenchmark | None = None,
    enforce_no_test_leakage: bool = True,
    weight_col: str | None = None,
    candidate_weights: Sequence[float] = DEFAULT_FUSION_WEIGHT_GRID,
    accept_alphas: Sequence[float] = DEFAULT_ACCEPT_ALPHAS,
    flag_alphas: Sequence[float] = DEFAULT_FLAG_ALPHAS,
    delta: float = DEFAULT_DELTA,
    min_precision: float = 0.95,
    max_ffr: float = 0.025,
) -> CrossArchCalibrationResult:
    """Calibrate per-model temperatures, convex fusion weight, and margin conformal thresholds."""
    _enforce_dev_anti_leakage(cal_df, bench, enforce_no_test_leakage)
    zd = _as_logits_2d(z_deb)
    zm = _as_logits_2d(z_mg)
    if len(zd) != len(cal_df) or len(zm) != len(cal_df):
        raise ValueError("Logit lengths must match cal_df length")

    w = _as_weights(
        len(cal_df),
        None if weight_col is None else cal_df[weight_col].to_numpy(dtype=np.float64),
    )
    targets = benchmark_labels_to_3class_targets(cal_df["label"])

    temp_deb, _, _ = fit_temperature_scaling(zd, targets, weights=w)
    temp_mg, _, _ = fit_temperature_scaling(zm, targets, weights=w)
    w_deb = select_fusion_weight_on_cal(
        cal_df, zd, zm, temp_deb, temp_mg, weight_col=weight_col, candidate_weights=candidate_weights
    )
    w_mg = round(1.0 - w_deb, 10)

    z_ens = fuse_temperature_scaled_logits(zd, zm, temp_deb, temp_mg, w_deb)
    nll_before = weighted_nll(0.5 * log_softmax(zd, axis=1) + 0.5 * log_softmax(zm, axis=1), targets, 1.0, w)
    nll_after = weighted_nll(z_ens, targets, 1.0, w)

    m_sup, m_con = compute_cross_arch_margins(zd, zm, temp_deb, temp_mg, w_deb, mode=mode)
    margin_cal = calibrate_margin_from_scores(
        cal_df,
        m_sup,
        m_con,
        temperature=1.0,
        nll_before=nll_before,
        nll_after=nll_after,
        weight_col=weight_col,
        accept_alphas=accept_alphas,
        flag_alphas=flag_alphas,
        delta=delta,
        min_precision=min_precision,
        max_ffr=max_ffr,
        min_tau_sup=0.0,
        min_tau_con=0.0,
        require_strict_pos_con=(mode == FUSION_MODE_CONSENSUS),
    )
    return CrossArchCalibrationResult(
        temp_deb=float(temp_deb),
        temp_mg=float(temp_mg),
        w_deb=float(w_deb),
        w_mg=float(w_mg),
        mode=mode,
        margin_cal=margin_cal,
    )


def predict_cross_arch_consensus(
    cal: CrossArchCalibrationResult,
    z_deb: np.ndarray | Sequence[Sequence[float]],
    z_mg: np.ndarray | Sequence[Sequence[float]],
    *,
    tau_m_sup: float | None = None,
    tau_m_con: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predict `(accepted, flagged, verdicts)` using a calibrated cross-architecture system."""
    m_sup, m_con = compute_cross_arch_margins(
        z_deb, z_mg, cal.temp_deb, cal.temp_mg, cal.w_deb, mode=cal.mode
    )
    ts = cal.margin_cal.primary_tau_m_sup if tau_m_sup is None else float(tau_m_sup)
    tc = cal.margin_cal.primary_tau_m_con if tau_m_con is None else float(tau_m_con)
    return predict_margin_selective(
        m_sup,
        m_con,
        ts,
        tc,
        require_strict_pos_con=cal.margin_cal.require_strict_pos_con,
    )


# ---------------------------------------------------------------------------
# 3. Bidirectional Neuro-Symbolic Reconciliation (§8.3.3)
# ---------------------------------------------------------------------------


def apply_bidirectional_symbolic_overlay(
    neural_acc: Sequence[bool] | np.ndarray,
    neural_flg: Sequence[bool] | np.ndarray,
    sym_sup: Sequence[bool] | np.ndarray,
    sym_con: Sequence[bool] | np.ndarray,
    *,
    policy: str = POLICY_P2_SUPPORT_OVERLAY,
    enable_symbolic_veto: bool = True,
) -> BidirectionalOverlayResult:
    """Apply deterministic 5-rule Bidirectional Neuro-Symbolic Reconciliation (§8.3.3).

    Precedence truth table per claim:
      1. Authoritative symbolic conflict (`sym_con`) -> `CONTRADICTED` (`0%` FFR guardrail).
      2. Backward Symbolic Veto (`enable_symbolic_veto` & `neural_flg` & `sym_sup`) -> veto false
         flag (`flagged=False`; `accepted=True` under `P2`, `accepted=False` under `P1`).
         When `sym_sup` is False (KB silent), `neural_flg` is NEVER vetoed.
      3. Neural contradiction (`neural_flg`) -> `CONTRADICTED`.
      4. Neural or symbolic support (`neural_acc` or (`policy=="P2"` and `sym_sup`)) -> `SUPPORTED`.
      5. Abstain -> `INSUFFICIENT`.
    """
    if policy not in (POLICY_P1_CONFLICT_ONLY, POLICY_P2_SUPPORT_OVERLAY):
        raise ValueError(f"policy must be {POLICY_P1_CONFLICT_ONLY!r} or {POLICY_P2_SUPPORT_OVERLAY!r}, got {policy!r}")

    n_acc = np.asarray(neural_acc, dtype=bool)
    n_flg = np.asarray(neural_flg, dtype=bool)
    s_sup = np.asarray(sym_sup, dtype=bool)
    s_con = np.asarray(sym_con, dtype=bool)
    n = len(n_acc)
    if not (len(n_flg) == n and len(s_sup) == n and len(s_con) == n):
        raise ValueError("All boolean arrays in bidirectional overlay must have equal length")

    # Enforce mutual exclusivity on neural input defensively
    n_acc_clean = n_acc & (~n_flg)

    out_acc = np.zeros(n, dtype=bool)
    out_flg = np.zeros(n, dtype=bool)
    n_sym_conflict = 0
    n_vetoed = 0
    n_sym_support_added = 0

    for i in range(n):
        if s_con[i]:
            # Rule 1: Authoritative symbolic conflict (highest priority)
            out_flg[i] = True
            n_sym_conflict += 1
        elif enable_symbolic_veto and n_flg[i] and s_sup[i]:
            # Rule 2: Backward Symbolic Veto (overrides neural CON only on explicit KB support)
            n_vetoed += 1
            if policy == POLICY_P2_SUPPORT_OVERLAY:
                out_acc[i] = True
                n_sym_support_added += 1
        elif n_flg[i]:
            # Rule 3: Neural contradiction (preserved unconditionally when KB is silent)
            out_flg[i] = True
        elif n_acc_clean[i]:
            # Rule 4a: Neural support
            out_acc[i] = True
        elif policy == POLICY_P2_SUPPORT_OVERLAY and s_sup[i]:
            # Rule 4b: Symbolic support fills neural INSUFFICIENT gaps
            out_acc[i] = True
            n_sym_support_added += 1
        # Else Rule 5: Abstain (INSUFFICIENT)

    verdicts = np.full(n, "INSUFFICIENT", dtype=object)
    verdicts[out_acc] = "SUPPORTED"
    verdicts[out_flg] = "CONTRADICTED"
    return BidirectionalOverlayResult(
        accepted=out_acc,
        flagged=out_flg,
        verdicts=verdicts,
        n_sym_conflict=n_sym_conflict,
        n_vetoed=n_vetoed,
        n_sym_support_added=n_sym_support_added,
    )


# ---------------------------------------------------------------------------
# 4. Fast-Slow Clinical Cascade (`DeBERTa -> MedGemma`, §8.3.4)
# ---------------------------------------------------------------------------


def calibrate_fast_slow_cascade(
    cal_df: pd.DataFrame,
    z_deb: np.ndarray | Sequence[Sequence[float]],
    z_mg: np.ndarray | Sequence[Sequence[float]],
    sym_sup_cal: Sequence[bool] | np.ndarray,
    sym_con_cal: Sequence[bool] | np.ndarray,
    *,
    policy: str = POLICY_P2_SUPPORT_OVERLAY,
    bench: UnifiedBenchmark | None = None,
    enforce_no_test_leakage: bool = True,
    weight_col: str | None = None,
    candidate_weights: Sequence[float] = DEFAULT_FUSION_WEIGHT_GRID,
    min_precision: float = 0.95,
    max_ffr: float = 0.025,
    high_conf_min_precision: float = 0.97,
) -> CascadeCalibrationResult:
    """Calibrate Fast-Slow Cascade routing thresholds strictly on `cal_df` (§8.3.4).

    Routing logic (evaluated after Stage 1 deterministic symbolic short-circuit):
      - Contradiction confirmation trigger: `m_con_deb >= tau_con_trigger` (and `m_con_deb > 0`)
        with `tau_con_trigger = max(0.0, consensus_cal.margin_cal.primary_tau_m_con)` —
        mathematically guarantees ZERO missed consensus contradictions vs. full ensemble!
      - Uncertain acceptance band `[tau_low_sup, tau_high_sup)`:
          * `tau_high_sup`: smallest DeBERTa support margin `>= deb_single.primary_tau_m_sup`
            achieving `precision >= high_conf_min_precision` on `cal_df` (fast-path accept).
          * `tau_low_sup`: 10th percentile of `m_sup_deb` among consensus-accepted calibration
            claims (floored at `0.0` so negative-margin abstentions never waste slow LLM calls),
            clamped `<= tau_high_sup`.
    """
    _enforce_dev_anti_leakage(cal_df, bench, enforce_no_test_leakage)

    consensus_cal = calibrate_cross_arch_system(
        cal_df,
        z_deb,
        z_mg,
        mode=FUSION_MODE_CONSENSUS,
        bench=bench,
        enforce_no_test_leakage=enforce_no_test_leakage,
        weight_col=weight_col,
        candidate_weights=candidate_weights,
        min_precision=min_precision,
        max_ffr=max_ffr,
    )
    deb_single_cal = calibrate_margin_conformal_selective(
        cal_df,
        z_deb,
        bench=bench,
        enforce_no_test_leakage=enforce_no_test_leakage,
        weight_col=weight_col,
        min_precision=min_precision,
        max_ffr=max_ffr,
    )

    m_sup_deb, m_con_deb = compute_class_margins(z_deb, temperature=consensus_cal.temp_deb)
    cons_acc, _, _ = predict_cross_arch_consensus(consensus_cal, z_deb, z_mg)

    # Select tau_high_sup strictly on cal_df for Stage-1 high-confidence fast accept
    labels = cal_df["label"].to_numpy()
    is_true = labels == "TRUE"
    is_decided = is_true | (labels == "FALSE")
    w = (
        np.ones(len(cal_df), dtype=np.float64)
        if weight_col is None
        else cal_df[weight_col].to_numpy(dtype=np.float64)
    )
    s_grid = build_margin_candidate_grid(m_sup_deb, min_tau=max(0.0, deb_single_cal.primary_tau_m_sup))
    tau_high_sup = float(s_grid[-1])
    target_prec = max(float(high_conf_min_precision), float(consensus_cal.margin_cal.primary_cal_precision or min_precision))
    # Cap target_prec at 0.99 to avoid collapsing fast-path accept when consensus hit 1.00 on small Dev
    target_prec = min(target_prec, 0.985)
    for tau in s_grid:
        sel = (m_sup_deb >= tau) & (m_sup_deb > m_con_deb) & is_decided
        w_sel = float(w[sel].sum())
        if w_sel <= 0.0:
            continue
        prec = float(w[sel & is_true].sum() / w_sel)
        if prec >= target_prec:
            tau_high_sup = float(tau)
            break

    # Select tau_low_sup strictly on cal_df (below which Stage-1 cleanly abstains)
    if cons_acc.any():
        q10 = float(np.percentile(m_sup_deb[cons_acc], 10.0))
        tau_low_sup = min(max(0.0, q10), tau_high_sup)
    else:
        tau_low_sup = tau_high_sup

    # Contradiction escalation trigger: exact lower bound for consensus min(m_con_deb, m_con_mg) >= tau_m_con
    tau_con_trigger = max(0.0, float(consensus_cal.margin_cal.primary_tau_m_con))

    # Measure empirical calibration escalation rate
    s_sup = np.asarray(sym_sup_cal, dtype=bool)
    s_con = np.asarray(sym_con_cal, dtype=bool)
    sym_short = s_con | (s_sup if policy == POLICY_P2_SUPPORT_OVERLAY else np.zeros_like(s_con))
    esc_con = (m_con_deb > 0.0) & (m_con_deb >= tau_con_trigger)
    esc_sup = (m_sup_deb >= tau_low_sup) & (m_sup_deb < tau_high_sup)
    esc = (~sym_short) & (esc_con | esc_sup)
    cal_esc_rate = float(np.mean(esc)) if len(esc) else 0.0

    return CascadeCalibrationResult(
        consensus_cal=consensus_cal,
        deb_single_cal=deb_single_cal,
        tau_low_sup=float(tau_low_sup),
        tau_high_sup=float(tau_high_sup),
        tau_con_trigger=float(tau_con_trigger),
        cal_escalation_rate=cal_esc_rate,
    )


def predict_fast_slow_cascade(
    cascade_cal: CascadeCalibrationResult,
    z_deb: np.ndarray | Sequence[Sequence[float]],
    z_mg: np.ndarray | Sequence[Sequence[float]],
    sym_sup: Sequence[bool] | np.ndarray,
    sym_con: Sequence[bool] | np.ndarray,
    *,
    policy: str = POLICY_P2_SUPPORT_OVERLAY,
    enable_symbolic_veto: bool = True,
    lat_deb: float | Sequence[float] | np.ndarray = 0.031,
    lat_mg: float | Sequence[float] | np.ndarray = 2.13,
    lat_sym: float | Sequence[float] | np.ndarray = 0.0005,
) -> CascadePredictionResult:
    """Run Fast-Slow Clinical Cascade (`DeBERTa -> MedGemma`) with exact latency accounting (§8.3.4)."""
    zd = _as_logits_2d(z_deb)
    zm = _as_logits_2d(z_mg)
    s_sup = np.asarray(sym_sup, dtype=bool)
    s_con = np.asarray(sym_con, dtype=bool)
    n = len(zd)
    if not (len(zm) == n and len(s_sup) == n and len(s_con) == n):
        raise ValueError("All inputs to predict_fast_slow_cascade must have equal length")

    m_sup_deb, m_con_deb = compute_class_margins(zd, temperature=cascade_cal.consensus_cal.temp_deb)
    cons_acc, cons_flg, _ = predict_cross_arch_consensus(cascade_cal.consensus_cal, zd, zm)

    # Stage 1 deterministic symbolic short-circuit
    if policy == POLICY_P2_SUPPORT_OVERLAY:
        sym_short = s_con | s_sup
    else:
        sym_short = s_con.copy()

    # Escalation triggers among non-short-circuited claims
    esc_con = (m_con_deb > 0.0) & (m_con_deb >= cascade_cal.tau_con_trigger)
    esc_sup = (m_sup_deb >= cascade_cal.tau_low_sup) & (m_sup_deb < cascade_cal.tau_high_sup)
    escalated = (~sym_short) & (esc_con | esc_sup)

    # Assemble neural predictions before final bidirectional symbolic overlay
    neural_acc = np.zeros(n, dtype=bool)
    neural_flg = np.zeros(n, dtype=bool)

    fast_mask = (~sym_short) & (~escalated)
    neural_acc[fast_mask] = (m_sup_deb[fast_mask] >= cascade_cal.tau_high_sup) & (
        m_sup_deb[fast_mask] > m_con_deb[fast_mask]
    )
    # Fast path never emits a neural contradiction (those escalate for MedGemma consensus)
    neural_flg[fast_mask] = False

    neural_acc[escalated] = cons_acc[escalated]
    neural_flg[escalated] = cons_flg[escalated]

    overlay = apply_bidirectional_symbolic_overlay(
        neural_acc,
        neural_flg,
        s_sup,
        s_con,
        policy=policy,
        enable_symbolic_veto=enable_symbolic_veto,
    )

    # Exact empirical latency accounting: lat_deb + escalation_rate * lat_mg + lat_sym
    deb_arr = np.full(n, float(lat_deb), dtype=np.float64) if np.ndim(lat_deb) == 0 else np.asarray(lat_deb, dtype=np.float64)
    mg_arr = np.full(n, float(lat_mg), dtype=np.float64) if np.ndim(lat_mg) == 0 else np.asarray(lat_mg, dtype=np.float64)
    sym_arr = np.full(n, float(lat_sym), dtype=np.float64) if np.ndim(lat_sym) == 0 else np.asarray(lat_sym, dtype=np.float64)
    if len(deb_arr) != n or len(mg_arr) != n or len(sym_arr) != n:
        raise ValueError("Per-claim latency arrays must match N")

    per_claim_lat = deb_arr + sym_arr + np.where(escalated, mg_arr, 0.0)
    esc_rate = float(np.mean(escalated)) if n > 0 else 0.0
    mean_lat = float(np.mean(per_claim_lat)) if n > 0 else 0.0

    return CascadePredictionResult(
        accepted=overlay.accepted,
        flagged=overlay.flagged,
        verdicts=overlay.verdicts,
        escalated_mask=escalated,
        escalation_rate=esc_rate,
        n_sym_short_circuit=int(sym_short.sum()),
        n_vetoed=overlay.n_vetoed,
        verifier_sec_per_claim=mean_lat,
    )


# ---------------------------------------------------------------------------
# 5. Three-Tier Epistemic Edge-Cloud Escalation Router (Phase 5D+ Extension)
# ---------------------------------------------------------------------------


def predict_three_tier_edge_cloud(
    cascade_cal: CascadeCalibrationResult,
    z_deb: np.ndarray | Sequence[Sequence[float]],
    z_mg: np.ndarray | Sequence[Sequence[float]],
    cloud_acc: Sequence[bool] | np.ndarray,
    cloud_flg: Sequence[bool] | np.ndarray,
    sym_sup: Sequence[bool] | np.ndarray,
    sym_con: Sequence[bool] | np.ndarray,
    *,
    routing_policy: str = EDGE_CLOUD_MODE_CASCADE_DISAGREE,
    policy: str = POLICY_P2_SUPPORT_OVERLAY,
    enable_symbolic_veto: bool = True,
    lat_deb: float | Sequence[float] | np.ndarray = 0.031,
    lat_mg: float | Sequence[float] | np.ndarray = 2.13,
    lat_cloud: float | Sequence[float] | np.ndarray = 2.45,
    lat_sym: float | Sequence[float] | np.ndarray = 0.0005,
    cost_cloud: float | Sequence[float] | np.ndarray = 0.00158,
    cost_sym: float | Sequence[float] | np.ndarray = 0.0,
) -> ThreeTierEdgeCloudResult:
    """Route claims across 3 tiers: (1) Local Symbolic+DeBERTa -> (2) Local MedGemma -> (3) Frontier Cloud.

    All routing masks depend strictly on unlabeled model predictions and calibration thresholds
    (zero Test-label leakage). Deterministic Phase 4 symbolic conflicts & Backward Symbolic Veto
    remain the final authority on every claim.

    Supported `routing_policy` values:
      - `edge_cloud_cascade_disagree`: Fast-Slow local cascade (Tier 1 -> Tier 2 only on uncertain/CON),
        escalating to Tier-3 Cloud ONLY on Tier-2 claims where `DeBERTa` and `MedGemma` disagree.
      - `edge_cloud_con_disagree`: Local consensus (`DeBERTa + MedGemma` on non-symbolic claims),
        escalating to Tier-3 Cloud ONLY when architectures disagree on `CONTRADICTED` or sit on the
        sub-threshold contradiction boundary (`m_con_deb > 0` or `m_con_mg > 0` without consensus flag).
      - `edge_cloud_all_disagree`: Local consensus, escalating to Tier-3 Cloud on ANY 3-class
        argmax disagreement between `DeBERTa` and `MedGemma` on non-symbolic claims.
      - `edge_cloud_disagree_plus_boundary`: Escalates all 3-class disagreements PLUS local
        abstentions whose fused margin sits near the decision boundary (`max(m_sup_ens, m_con_ens) > -0.5`).
    """
    valid_policies = {
        EDGE_CLOUD_MODE_CASCADE_DISAGREE,
        EDGE_CLOUD_MODE_CON_DISAGREE,
        EDGE_CLOUD_MODE_ALL_DISAGREE,
        EDGE_CLOUD_MODE_DISAGREE_PLUS_BOUNDARY,
    }
    if routing_policy not in valid_policies:
        raise ValueError(f"Unknown routing_policy: {routing_policy!r}")

    zd = _as_logits_2d(z_deb)
    zm = _as_logits_2d(z_mg)
    c_acc = np.asarray(cloud_acc, dtype=bool)
    c_flg = np.asarray(cloud_flg, dtype=bool)
    s_sup = np.asarray(sym_sup, dtype=bool)
    s_con = np.asarray(sym_con, dtype=bool)
    n = len(zd)
    if not (len(zm) == n and len(c_acc) == n and len(c_flg) == n and len(s_sup) == n and len(s_con) == n):
        raise ValueError("All inputs to predict_three_tier_edge_cloud must have equal length")

    cons_cal = cascade_cal.consensus_cal
    m_sup_deb, m_con_deb = compute_class_margins(zd, temperature=cons_cal.temp_deb)
    m_sup_mg, m_con_mg = compute_class_margins(zm, temperature=cons_cal.temp_mg)
    z_ens = fuse_temperature_scaled_logits(zd, zm, cons_cal.temp_deb, cons_cal.temp_mg, cons_cal.w_deb)
    m_sup_ens, m_con_ens = compute_class_margins(z_ens, temperature=1.0)
    cons_acc, cons_flg, _ = predict_cross_arch_consensus(cons_cal, zd, zm)

    sym_short = (s_con | s_sup) if policy == POLICY_P2_SUPPORT_OVERLAY else s_con.copy()
    arg_deb = np.argmax(zd, axis=1)
    arg_mg = np.argmax(zm, axis=1)
    disagree_any = arg_deb != arg_mg
    disagree_con = ((m_con_deb > 0.0) | (m_con_mg > 0.0)) & (~cons_flg)

    neural_acc = np.zeros(n, dtype=bool)
    neural_flg = np.zeros(n, dtype=bool)

    if routing_policy == EDGE_CLOUD_MODE_CASCADE_DISAGREE:
        # Stage 1 -> Stage 2 identical to Fast-Slow Clinical Cascade
        esc_con = (m_con_deb > 0.0) & (m_con_deb >= cascade_cal.tau_con_trigger)
        esc_sup = (m_sup_deb >= cascade_cal.tau_low_sup) & (m_sup_deb < cascade_cal.tau_high_sup)
        tier2_mask = (~sym_short) & (esc_con | esc_sup)
        tier3_mask = tier2_mask & disagree_any

        fast_mask = (~sym_short) & (~tier2_mask)
        neural_acc[fast_mask] = (m_sup_deb[fast_mask] >= cascade_cal.tau_high_sup) & (
            m_sup_deb[fast_mask] > m_con_deb[fast_mask]
        )
        t2_resolved = tier2_mask & (~tier3_mask)
        neural_acc[t2_resolved] = cons_acc[t2_resolved]
        neural_flg[t2_resolved] = cons_flg[t2_resolved]
    else:
        # Run Tier 2 (MedGemma) on all non-symbolic claims for full cross-architecture comparison
        tier2_mask = ~sym_short
        if routing_policy == EDGE_CLOUD_MODE_CON_DISAGREE:
            tier3_mask = tier2_mask & disagree_con
        elif routing_policy == EDGE_CLOUD_MODE_ALL_DISAGREE:
            tier3_mask = tier2_mask & disagree_any
        else:
            # EDGE_CLOUD_MODE_DISAGREE_PLUS_BOUNDARY
            abstain_boundary = (~cons_acc) & (~cons_flg) & (np.maximum(m_sup_ens, m_con_ens) > -0.5)
            tier3_mask = tier2_mask & (disagree_any | abstain_boundary)

        t2_resolved = tier2_mask & (~tier3_mask)
        neural_acc[t2_resolved] = cons_acc[t2_resolved]
        neural_flg[t2_resolved] = cons_flg[t2_resolved]

    # Tier-3 Cloud tie-breaker resolves escalated claims (mutually exclusive defensively)
    neural_acc[tier3_mask] = c_acc[tier3_mask] & (~c_flg[tier3_mask])
    neural_flg[tier3_mask] = c_flg[tier3_mask]

    overlay = apply_bidirectional_symbolic_overlay(
        neural_acc,
        neural_flg,
        s_sup,
        s_con,
        policy=policy,
        enable_symbolic_veto=enable_symbolic_veto,
    )

    def _to_arr(val: float | Sequence[float] | np.ndarray) -> np.ndarray:
        if np.ndim(val) == 0:
            return np.full(n, float(val), dtype=np.float64)
        arr = np.asarray(val, dtype=np.float64)
        if len(arr) != n:
            raise ValueError(f"Expected array of length {n}, got {len(arr)}")
        return arr

    deb_a = _to_arr(lat_deb)
    mg_a = _to_arr(lat_mg)
    cl_a = _to_arr(lat_cloud)
    sym_a = _to_arr(lat_sym)
    cc_a = _to_arr(cost_cloud)
    cs_a = _to_arr(cost_sym)

    per_lat = deb_a + sym_a + np.where(tier2_mask, mg_a, 0.0) + np.where(tier3_mask, cl_a, 0.0)
    per_cost = cs_a + np.where(tier3_mask, cc_a, 0.0)

    return ThreeTierEdgeCloudResult(
        accepted=overlay.accepted,
        flagged=overlay.flagged,
        verdicts=overlay.verdicts,
        tier1_symbolic_short_mask=sym_short,
        tier2_local_llm_mask=tier2_mask,
        tier3_cloud_mask=tier3_mask,
        tier1_symbolic_short_rate=float(np.mean(sym_short)) if n else 0.0,
        tier2_local_llm_rate=float(np.mean(tier2_mask)) if n else 0.0,
        tier3_cloud_rate=float(np.mean(tier3_mask)) if n else 0.0,
        n_vetoed=overlay.n_vetoed,
        per_claim_latency_sec=per_lat,
        per_claim_cost_usd=per_cost,
        verifier_sec_per_claim=float(np.mean(per_lat)) if n else 0.0,
        cost_usd_per_1k=float(1000.0 * np.sum(per_cost) / max(1, n)),
    )


# ---------------------------------------------------------------------------
# 6. Clinical Pharmacist Triage Utility & Verbatim Quote-Grounding Audit
# ---------------------------------------------------------------------------


def compute_clinical_triage_metrics(
    df: pd.DataFrame,
    accepted: Sequence[bool] | np.ndarray,
    flagged: Sequence[bool] | np.ndarray,
    *,
    weight_col: str | None = None,
) -> dict[str, float | int | None]:
    """Translate verifier masks into hospital pharmacist triage workflow metrics."""
    n = len(df)
    acc = np.asarray(accepted, dtype=bool)
    flg = np.asarray(flagged, dtype=bool)
    if len(acc) != n or len(flg) != n:
        raise ValueError("accepted/flagged length must match df length")
    if np.any(acc & flg):
        raise ValueError("accepted and flagged masks must be mutually exclusive")

    m = evaluate_predictions(df, acc, flg, weight_col=weight_col)
    w = (
        np.ones(n, dtype=np.float64)
        if weight_col is None
        else df[weight_col].to_numpy(dtype=np.float64)
    )
    w_sum = float(w.sum()) if n > 0 else 0.0
    is_false = df["label"].to_numpy() == "FALSE"

    auto_approve_rate = float(m["coverage"] or 0.0)
    auto_alert_rate = float(w[flg].sum() / w_sum) if w_sum > 0.0 else 0.0
    auto_resolved_rate = float(w[acc | flg].sum() / w_sum) if w_sum > 0.0 else 0.0
    pharmacist_defer_rate = max(0.0, 1.0 - auto_resolved_rate)
    residual_false_accept_rate = float(w[acc & is_false].sum() / w_sum) if w_sum > 0.0 else 0.0

    return {
        "n_claims": int(n),
        "auto_approve_rate": auto_approve_rate,
        "auto_approve_precision": float(m["precision"]) if m["precision"] is not None else 1.0,
        "auto_alert_rate": auto_alert_rate,
        "auto_alert_precision": m["contradiction_precision"],
        "alert_fatigue_ffr": float(m["false_flag_rate"] or 0.0),
        "auto_resolved_rate": auto_resolved_rate,
        "pharmacist_defer_rate": pharmacist_defer_rate,
        "false_claims_intercepted_rate": float(m["false_sensitivity_raw"] or 0.0),
        "residual_false_accept_rate": residual_false_accept_rate,
    }


_WS_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[a-z0-9]{3,}")


def _norm_ws(text: str) -> str:
    return _WS_RE.sub(" ", text.strip().lower())


def _clean_quote_span(quote: str) -> str:
    """Strip surrounding quotes and ellipsis truncation suffixes (`...`, `…`) for span matching."""
    q = quote.strip().strip("\"'`“”‘’")
    while q.endswith("...") or q.endswith("…"):
        q = q[:-3] if q.endswith("...") else q[:-1]
        q = q.rstrip()
    return q.strip()


def _best_window_similarity(needle: str, haystack: str) -> float:
    """Compute highest SequenceMatcher ratio between `needle` and any matching-length span of `haystack`."""
    if not needle or not haystack:
        return 0.0
    if needle in haystack:
        return 1.0
    best = 0.0
    n_len = len(needle)
    for line in haystack.splitlines():
        ln = _norm_ws(line)
        if not ln:
            continue
        if needle in ln:
            return 1.0
        if len(ln) <= n_len:
            r = SequenceMatcher(None, needle, ln).ratio()
            if r > best:
                best = r
        else:
            step = max(8, n_len // 6)
            starts = list(range(0, len(ln) - n_len + 1, step))
            if starts[-1] != len(ln) - n_len:
                starts.append(len(ln) - n_len)
            for start in starts:
                win = ln[start : start + n_len]
                r = SequenceMatcher(None, needle, win).ratio()
                if r > best:
                    best = r
    return float(best)


def evaluate_quote_grounding(
    quote: str,
    prose_text: str,
    kb_text: str = "",
    *,
    near_verbatim_threshold: float = 0.90,
) -> dict[str, Any]:
    """Audit whether a generated quote is verbatim-grounded in retrieved prose or linearized KB."""
    raw = str(quote or "").strip()
    cleaned = _clean_quote_span(raw)
    if not cleaned:
        return {
            "non_empty": False,
            "exact_verbatim": False,
            "near_verbatim": False,
            "grounded_source": "empty",
            "token_containment": 0.0,
            "best_similarity": 0.0,
        }

    q_norm = _norm_ws(cleaned)
    prose_norm = _norm_ws(prose_text or "")
    kb_norm = _norm_ws(kb_text or "")
    ctx_norm = (prose_norm + "\n" + kb_norm).strip()

    in_prose = bool(prose_norm) and (q_norm in prose_norm)
    in_kb = bool(kb_norm) and (q_norm in kb_norm)
    exact = in_prose or in_kb

    q_tokens = _WORD_RE.findall(q_norm)
    ctx_tokens = set(_WORD_RE.findall(ctx_norm))
    tok_contain = float(sum(1 for t in q_tokens if t in ctx_tokens) / len(q_tokens)) if q_tokens else 0.0

    if exact:
        best_sim = 1.0
    else:
        sim_p = _best_window_similarity(q_norm, prose_text or "") if prose_norm else 0.0
        sim_k = _best_window_similarity(q_norm, kb_text or "") if kb_norm else 0.0
        best_sim = max(sim_p, sim_k)
        if best_sim >= near_verbatim_threshold:
            in_prose = sim_p >= near_verbatim_threshold
            in_kb = sim_k >= near_verbatim_threshold

    near_verb = exact or (best_sim >= float(near_verbatim_threshold))
    if in_prose and in_kb:
        src = "both"
    elif in_prose:
        src = "prose"
    elif in_kb:
        src = "kb"
    else:
        src = "ungrounded"

    return {
        "non_empty": True,
        "exact_verbatim": bool(exact),
        "near_verbatim": bool(near_verb),
        "grounded_source": src,
        "token_containment": round(tok_contain, 6),
        "best_similarity": round(best_sim, 6),
    }


# ---------------------------------------------------------------------------
# 7. Schema Validation Helper
# ---------------------------------------------------------------------------


def validate_dataframe_schema(
    df: pd.DataFrame,
    required_columns: Sequence[str],
    non_nan_columns: Sequence[str],
    table_name: str,
) -> None:
    """Assert exact column coverage and zero NaNs in required primary metric columns."""
    missing = [c for c in required_columns if c not in df.columns]
    if missing:
        raise AssertionError(f"{table_name} missing required columns: {missing}")
    if len(df) == 0:
        raise AssertionError(f"{table_name} is empty (0 rows)")
    nan_counts = {c: int(df[c].isna().sum()) for c in non_nan_columns if int(df[c].isna().sum()) > 0}
    if nan_counts:
        raise AssertionError(f"{table_name} has NaNs in primary metric columns: {nan_counts}")
