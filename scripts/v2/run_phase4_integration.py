"""Sub-Phase 4D CLI — Neuro-Symbolic Hybrid Integration, Paired Significance Tests & Phase 4 Closeout.

Layers the frozen Dev-selected Phase 4 symbolic verifiers:
  - Task 5: Compositional Mechanistic Verifier (`compositional_eval.csv` / `compositional_predictions.csv`)
  - Task 6: Neuro-Symbolic Role-Consistency Verifier (`role_consistency_eval.csv` / `role_consistency_predictions.csv`)
    (both primary Dev-selected config AND conflict-only `R1_R2_R3a` ablation for transparent reporting)

onto the 5 frozen Phase 2/3 base text verifiers across `curated_only` and `curated_plus_pubmed_joint`:
  1. `gpt61_sol_holistic` (`discrete_3class`)
  2. `gpt4o_mini_holistic` (`discrete_3class`)
  3. `veriscore_filter_verify` (`discrete_3class`)
  4. `bespoke_7b` (`default_0.5`, binary NLI)
  5. `minicheck` (`default_0.5`, binary NLI)

Protocol & Guarantees (§8):
  - Strictly Dev-only precedence policy selection (`Policy P1: abstain_overlay` vs.
    `Policy P2: symbolic_conflict_override`), calling `bench.assert_no_test_drug_leakage()`.
  - Fold-isolated 5-fold drug-disjoint CV (`n = 429`), re-selecting Policy P1/P2 inside each
    training fold with `assert len(train_drugs & test_drugs) == 0`, plus pooled out-of-fold
    two-sided McNemar p-values for overall coverage, pair-interaction coverage, and false-claim
    sensitivity.
  - Paired two-sided McNemar p-values and 10,000-resample drug-pair cluster bootstrap 95% CIs
    (`seed = 42`) for `delta_cov`, `delta_prec`, and `delta_false_sens` vs. matched `text_only`.
  - Zero additional API spend (`$0.00`), zero mutation of `data/gold/` or Phase 2/3 CSVs.

Outputs (§9.7 & §9.8):
  1. `results/v2/phase4_integrated_eval.csv`
  2. `results/v2/phase4_5fold_cv_summary.csv`
  3. `results/v2/phase4_ceiling_attribution.csv`
  4. `results/v2/phase4_adversarial_exam.csv`
  5. `results/v2/phase4_qualitative_examples.csv`

Usage (PowerShell 5.1):
  .venv\\Scripts\\python.exe scripts/v2/run_phase4_integration.py
"""

from __future__ import annotations

import argparse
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

from src.v2.adversarial_exam import (
    ADVERSARIAL_EXAM_COLUMNS,
    AdversarialExamPack,
    evaluate_adversarial_exam,
    load_or_build_adversarial_exam_packs,
    packs_to_dataframe,
)
from src.v2.benchmark import UnifiedBenchmark, evaluate_predictions, load_benchmark
from src.v2.checkers import (
    _CORE_METRIC_COLUMNS,
    CV_SUMMARY_COLUMNS,
    CheckerCache,
    get_checker_spec,
    make_checker_cache_key,
    mcnemar_two_sided_p,
    paired_cluster_bootstrap,
    results_to_masks,
)
from src.v2.factuality_pipelines import (
    FILTER_SHA256,
    PIPELINE_MODEL,
    PROMPT_VERSION_VERISCORE_FILTER,
    PROMPT_VERSION_VERISCORE_VERIFY,
    PipelineCache,
    make_pipeline_cache_key,
)
from src.v2.paths import resolve_path
from src.v2.reasoning_sc import REASONING_SC_MODEL, ReasoningSCCache, make_sc_cache_key
from src.v2.role_consistency_verifier import (
    POLICY_P1_ABSTAIN_OVERLAY,
    POLICY_P2_SYMBOLIC_OVERRIDE,
    apply_compositional_overlay,
    apply_neuro_symbolic_stack,
    apply_role_consistency_overlay,
)

# ---------------------------------------------------------------------------
# Constants & Output Schemas (§9.7, §9.8)
# ---------------------------------------------------------------------------

BASE_VERIFIERS: tuple[tuple[str, str, str], ...] = (
    # (base_verifier_id, source_kind, threshold_mode)
    ("gpt61_sol_holistic", "phase2", "discrete_3class"),
    ("gpt4o_mini_holistic", "phase2", "discrete_3class"),
    ("veriscore_filter_verify", "phase3_pipeline", "discrete_3class"),
    ("bespoke_7b", "phase2", "default_0.5"),
    ("minicheck", "phase2", "default_0.5"),
)

EVIDENCE_REGIMES: tuple[str, ...] = ("curated_only", "curated_plus_pubmed_joint")

STACK_TEXT_ONLY = "text_only"
STACK_TEXT_PLUS_COMP = "text_plus_compositional"
STACK_TEXT_PLUS_ROLE = "text_plus_role_consistency"
STACK_NEURO_SYMBOLIC_FULL = "neuro_symbolic_full"
# Transparent conflict-only Task 6 ablations (R1_R2_R3a without optional R4 support)
STACK_TEXT_PLUS_ROLE_CONFLICT_ONLY = "text_plus_role_conflict_only"
STACK_NEURO_SYMBOLIC_CONFLICT_ONLY = "neuro_symbolic_conflict_only"

PHASE4_INTEGRATED_EVAL_COLUMNS: tuple[str, ...] = (
    "experiment",
    "base_verifier",
    "evidence_regime",
    "stack_id",
    "precedence_policy",
    "eval_split",
    "weight_col",
    *_CORE_METRIC_COLUMNS,
    "delta_cov_vs_text",
    "delta_cov_ci_low",
    "delta_cov_ci_high",
    "mcnemar_p_cov_vs_text",
    "delta_pair_cov_vs_text",
    "mcnemar_p_pair_cov_vs_text",
    "delta_prec_vs_text",
    "delta_prec_ci_low",
    "delta_prec_ci_high",
    "delta_false_sens_vs_text",
    "delta_false_sens_ci_low",
    "delta_false_sens_ci_high",
    "mcnemar_p_false_sens_vs_text",
    "total_sec_per_claim",
    "total_cost_usd_per_1k",
)

PHASE4_5FOLD_CV_COLUMNS: tuple[str, ...] = (
    *CV_SUMMARY_COLUMNS,
    "stack_id",
    "precedence_policy",
    "fold_pair_cov_min",
    "fold_pair_cov_max",
    "fold_pair_cov_std",
    "fold_false_sens_min",
    "fold_false_sens_max",
    "fold_false_sens_std",
    "oof_mcnemar_p_cov_vs_text",
    "oof_mcnemar_p_pair_cov_vs_text",
    "oof_mcnemar_p_false_sens_vs_text",
)

PHASE4_CEILING_ATTRIBUTION_COLUMNS: tuple[str, ...] = (
    "base_verifier",
    "evidence_regime",
    "eval_split",
    "target_subset",
    "n_total",
    "n_solved_by_direct_text",
    "n_newly_solved_by_composition",
    "n_newly_refuted_by_role_consistency",
    "n_total_solved_phase4",
    "n_remaining_prose_gap_for_phase5",
    "pct_solved_direct_text",
    "pct_solved_phase4",
    "pct_remaining_for_phase5",
)

PHASE4_QUALITATIVE_EXAMPLES_COLUMNS: tuple[str, ...] = (
    "example_category",
    "split",
    "claim_id",
    "drug_a",
    "drug_b",
    "claim_text",
    "gold_label",
    "text_only_verdict",
    "phase4_verdict",
    "rule_id",
    "provenance_summary",
)


# ---------------------------------------------------------------------------
# Paired Cluster Bootstrap for False Sensitivity & Pair Coverage (§8.2)
# ---------------------------------------------------------------------------


def paired_false_sensitivity_bootstrap(
    df: pd.DataFrame,
    flg_ref: Sequence[bool] | np.ndarray,
    flg_alt: Sequence[bool] | np.ndarray,
    weight_col: str | None = None,
    n_resamples: int = 10_000,
    seed: int = 42,
) -> dict[str, float | None]:
    """Drug-pair cluster bootstrap (10k resamples, seed 42) + McNemar p for false-claim sensitivity."""
    n = len(df)
    a = np.asarray(flg_ref, dtype=bool)
    b = np.asarray(flg_alt, dtype=bool)
    labels = df["label"].to_numpy()
    is_false = labels == "FALSE"
    n_false = int(is_false.sum())
    if n == 0 or n_false == 0:
        return {
            "delta_false_sens": 0.0,
            "delta_false_sens_ci_low": 0.0,
            "delta_false_sens_ci_high": 0.0,
            "mcnemar_p_false_sens": 1.0,
        }

    w = np.ones(n, dtype=float) if weight_col is None else df[weight_col].to_numpy(dtype=float)
    w_false_total = float(w[is_false].sum())
    sens_a = float(w[a & is_false].sum() / w_false_total) if w_false_total > 0 else 0.0
    sens_b = float(w[b & is_false].sum() / w_false_total) if w_false_total > 0 else 0.0
    delta_point = sens_b - sens_a
    p_mcnemar = mcnemar_two_sided_p(a[is_false], b[is_false])

    # Cluster by drug pair (`pair_id`), matching `paired_cluster_bootstrap` in `src/v2/checkers.py`
    pairs = df["pair_id"].astype(str).to_numpy()
    uniq_pairs, inv = np.unique(pairs, return_inverse=True)
    n_clusters = len(uniq_pairs)
    w_false = np.where(is_false, w, 0.0)
    num_a = np.where(a & is_false, w, 0.0)
    num_b = np.where(b & is_false, w, 0.0)

    c_den = np.bincount(inv, weights=w_false, minlength=n_clusters)
    c_a = np.bincount(inv, weights=num_a, minlength=n_clusters)
    c_b = np.bincount(inv, weights=num_b, minlength=n_clusters)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_clusters, size=(n_resamples, n_clusters))
    den_s = c_den[idx].sum(axis=1)
    valid = den_s > 0.0
    if not valid.any():
        return {
            "delta_false_sens": delta_point,
            "delta_false_sens_ci_low": delta_point,
            "delta_false_sens_ci_high": delta_point,
            "mcnemar_p_false_sens": p_mcnemar,
        }
    diffs = (c_b[idx[valid]].sum(axis=1) - c_a[idx[valid]].sum(axis=1)) / den_s[valid]
    ci_lo, ci_hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "delta_false_sens": float(delta_point),
        "delta_false_sens_ci_low": float(ci_lo),
        "delta_false_sens_ci_high": float(ci_hi),
        "mcnemar_p_false_sens": float(p_mcnemar),
    }


def paired_pair_coverage_stats(
    df: pd.DataFrame,
    acc_ref: Sequence[bool] | np.ndarray,
    acc_alt: Sequence[bool] | np.ndarray,
    weight_col: str | None = None,
) -> tuple[float, float]:
    """Compute weighted delta pair-interaction coverage and paired two-sided McNemar p-value."""
    is_pair = df["claim_type"].to_numpy() == "pair_interaction"
    if not is_pair.any():
        return 0.0, 1.0
    a = np.asarray(acc_ref, dtype=bool)[is_pair]
    b = np.asarray(acc_alt, dtype=bool)[is_pair]
    w = (
        np.ones(int(is_pair.sum()), dtype=float)
        if weight_col is None
        else df.loc[is_pair, weight_col].to_numpy(dtype=float)
    )
    w_sum = float(w.sum())
    cov_a = float(w[a].sum() / w_sum) if w_sum > 0 else 0.0
    cov_b = float(w[b].sum() / w_sum) if w_sum > 0 else 0.0
    return float(cov_b - cov_a), float(mcnemar_two_sided_p(a, b))


# ---------------------------------------------------------------------------
# Dev-Only Precedence Policy Selection (§8.1)
# ---------------------------------------------------------------------------


def select_precedence_policy_on_train(
    train_df: pd.DataFrame,
    text_acc: np.ndarray,
    text_flg: np.ndarray,
    role_acc: np.ndarray,
    role_flg: np.ndarray,
    *,
    weight_col: str | None = "native_weight",
) -> str:
    """Select Policy P1 (`abstain_overlay`) vs. Policy P2 (`symbolic_conflict_override`) strictly
    on `train_df`, maximizing `false_sensitivity` subject to `FFR <= 2.5%` and
    `precision >= text_only_precision` (§8.1).
    """
    base_m = evaluate_predictions(train_df, text_acc, text_flg, weight_col=weight_col)
    base_prec = float(base_m["precision"]) if base_m["precision"] is not None else 0.0

    best_policy = POLICY_P1_ABSTAIN_OVERLAY
    best_key: tuple[float, ...] | None = None

    for pol in (POLICY_P1_ABSTAIN_OVERLAY, POLICY_P2_SYMBOLIC_OVERRIDE):
        acc, flg = apply_role_consistency_overlay(text_acc, text_flg, role_acc, role_flg, policy=pol)
        m = evaluate_predictions(train_df, acc, flg, weight_col=weight_col)
        ffr = float(m["false_flag_rate"] or 0.0)
        prec = float(m["precision"]) if m["precision"] is not None else 1.0
        fsens_raw = float(m["false_sensitivity_raw"] or 0.0)
        fsens_w = float(m["false_sensitivity"] or 0.0)
        c_prec = float(m["contradiction_precision"] or 0.0)

        # Enforce §8.1 constraints strictly (if base_m had FFR > 2.5%, require no worsening)
        base_ffr = float(base_m["false_flag_rate"] or 0.0)
        ffr_ok = (ffr <= 0.025) or (ffr <= base_ffr + 1e-9)
        prec_ok = prec >= (base_prec - 1e-6)
        feasible = 1.0 if (ffr_ok and prec_ok) else 0.0

        # Tie-break cleanly in favor of conservative P1 unless P2 strictly improves false_sensitivity
        # or precision on train_df!
        key = (
            feasible,
            round(fsens_raw, 6),
            round(fsens_w, 6),
            round(prec, 6),
            -round(ffr, 6),
            round(c_prec, 6),
            1.0 if pol == POLICY_P1_ABSTAIN_OVERLAY else 0.0,
        )
        if best_key is None or key > best_key:
            best_key = key
            best_policy = pol

    return best_policy


# ---------------------------------------------------------------------------
# Frozen Prediction Loaders (Zero API Calls)
# ---------------------------------------------------------------------------


def _load_base_verifier_maps(
    p2_df: pd.DataFrame,
    p3_df: pd.DataFrame,
) -> dict[tuple[str, str], dict[str, dict[str, Any]]]:
    """Return `(base_verifier, evidence_regime) -> {claim_id: {accepted, flagged, verdict, latency_sec, cost_usd}}`."""
    out: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}

    for vid, src_kind, tmode in BASE_VERIFIERS:
        for regime in EVIDENCE_REGIMES:
            if src_kind == "phase2":
                sub = p2_df[
                    (p2_df["checker_id"] == vid)
                    & (p2_df["retriever_or_regime_id"] == regime)
                    & (p2_df["threshold_mode"] == tmode)
                ]
            else:
                sub = p3_df[
                    (p3_df["pipeline_id"] == vid)
                    & (p3_df["evidence_regime"] == regime)
                ]
            if len(sub) != 459:
                raise AssertionError(
                    f"Expected 459 predictions for ({vid}, {regime}, {tmode}), got {len(sub)}"
                )
            cmap: dict[str, dict[str, Any]] = {}
            for r in sub.itertuples(index=False):
                cmap[str(r.claim_id)] = {
                    "accepted": bool(r.accepted),
                    "flagged": bool(r.flagged),
                    "verdict": str(r.verdict or ""),
                    "latency_sec": float(r.latency_sec or 0.0),
                    "cost_usd": float(r.cost_usd or 0.0),
                }
            out[(vid, regime)] = cmap

    return out


def _load_phase4_pred_map(
    pred_df: pd.DataFrame,
    config_id: str,
) -> dict[str, dict[str, Any]]:
    sub = pred_df[pred_df["config_id"] == config_id]
    if sub.empty:
        raise AssertionError(f"Config {config_id!r} not found in predictions CSV")
    out: dict[str, dict[str, Any]] = {}
    for r in sub.to_dict(orient="records"):
        out[str(r["claim_id"])] = r
    return out


def _extract_arrays(
    cids: Sequence[str],
    pred_map: dict[str, dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    acc = np.array([bool(pred_map[c]["accepted"]) for c in cids], dtype=bool)
    flg = np.array([bool(pred_map[c]["flagged"]) for c in cids], dtype=bool)
    lat = np.array([float(pred_map[c].get("latency_sec", 0.0) or 0.0) for c in cids], dtype=float)
    cost = np.array([float(pred_map[c].get("cost_usd", 0.0) or 0.0) for c in cids], dtype=float)
    return acc, flg, lat, cost


def _stack_predictions_and_cost(
    stack_id: str,
    policy: str,
    t_acc: np.ndarray,
    t_flg: np.ndarray,
    t_lat: np.ndarray,
    t_cost: np.ndarray,
    c_acc: np.ndarray,
    c_flg: np.ndarray,
    c_lat: np.ndarray,
    c_cost: np.ndarray,
    r_acc: np.ndarray,
    r_flg: np.ndarray,
    r_lat: np.ndarray,
    r_cost: np.ndarray,
    rc_acc: np.ndarray,
    rc_flg: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute `(accepted, flagged, total_latency_arr, total_cost_arr)` for a stack.

    When both Task 5 and Task 6 run together, the shared neural claim-frame parse runs ONCE per
    claim (`np.maximum(c_cost, r_cost)` avoids double-counting the shared `$0.12/1k` parse).
    """
    if stack_id == STACK_TEXT_ONLY:
        return t_acc, t_flg, t_lat, t_cost
    if stack_id == STACK_TEXT_PLUS_COMP:
        acc, flg = apply_compositional_overlay(t_acc, t_flg, c_acc, c_flg)
        return acc, flg, t_lat + c_lat, t_cost + c_cost
    if stack_id == STACK_TEXT_PLUS_ROLE:
        acc, flg = apply_role_consistency_overlay(t_acc, t_flg, r_acc, r_flg, policy=policy)
        return acc, flg, t_lat + r_lat, t_cost + r_cost
    if stack_id == STACK_NEURO_SYMBOLIC_FULL:
        acc, flg = apply_neuro_symbolic_stack(t_acc, t_flg, r_acc, r_flg, c_acc, c_flg, policy=policy)
        # Shared neural parse is amortized once; symbolic CPU overhead (~0.001s) is negligible
        return acc, flg, t_lat + np.maximum(c_lat, r_lat), t_cost + np.maximum(c_cost, r_cost)
    if stack_id == STACK_TEXT_PLUS_ROLE_CONFLICT_ONLY:
        acc, flg = apply_role_consistency_overlay(t_acc, t_flg, rc_acc, rc_flg, policy=policy)
        return acc, flg, t_lat + r_lat, t_cost + r_cost
    if stack_id == STACK_NEURO_SYMBOLIC_CONFLICT_ONLY:
        acc, flg = apply_neuro_symbolic_stack(t_acc, t_flg, rc_acc, rc_flg, c_acc, c_flg, policy=policy)
        return acc, flg, t_lat + np.maximum(c_lat, r_lat), t_cost + np.maximum(c_cost, r_cost)
    raise ValueError(f"Unknown stack_id: {stack_id!r}")


# ---------------------------------------------------------------------------
# 5-Fold Drug-Disjoint CV Summary (§9.8)
# ---------------------------------------------------------------------------


def _add_cv_weight(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["cv_weight"] = np.where(
        out["super_split"].to_numpy() == "dev",
        out["native_weight"].to_numpy(dtype=float),
        out["combined_test_weight"].to_numpy(dtype=float),
    )
    return out


def _evaluate_cv_for_verifier(
    bench: UnifiedBenchmark,
    base_verifier: str,
    threshold_mode: str,
    regime: str,
    base_map: dict[str, dict[str, Any]],
    comp_map: dict[str, dict[str, Any]],
    role_map: dict[str, dict[str, Any]],
    role_co_map: dict[str, dict[str, Any]],
    stacks: Sequence[str],
) -> list[dict[str, Any]]:
    """Run strictly fold-isolated 5-fold drug-disjoint CV (n=429) with pooled OOF McNemar p-values."""
    folds = bench.cv_folds(n_folds=5)
    oof_dfs: list[pd.DataFrame] = []
    fold_policies_full: list[str] = []
    fold_policies_co: list[str] = []

    # Pre-verify drug disjointness and compute per-fold policy selection strictly on fold.train_df
    for fold in folds:
        if fold.train_drugs & fold.test_drugs:
            raise AssertionError(f"Fold {fold.fold_index} violated drug disjointness!")
        tr_df = _add_cv_weight(fold.train_df)
        tr_cids = tr_df["claim_id"].astype(str).tolist()
        t_acc, t_flg, _, _ = _extract_arrays(tr_cids, base_map)
        r_acc, r_flg, _, _ = _extract_arrays(tr_cids, role_map)
        rc_acc, rc_flg, _, _ = _extract_arrays(tr_cids, role_co_map)

        pol_full = select_precedence_policy_on_train(tr_df, t_acc, t_flg, r_acc, r_flg, weight_col="cv_weight")
        pol_co = select_precedence_policy_on_train(tr_df, t_acc, t_flg, rc_acc, rc_flg, weight_col="cv_weight")
        fold_policies_full.append(pol_full)
        fold_policies_co.append(pol_co)
        oof_dfs.append(_add_cv_weight(fold.test_df))

    oof_df = pd.concat(oof_dfs, ignore_index=True)
    oof_cids = oof_df["claim_id"].astype(str).tolist()
    ref_acc, ref_flg, _, _ = _extract_arrays(oof_cids, base_map)
    is_pair = oof_df["claim_type"].to_numpy() == "pair_interaction"
    is_false = oof_df["label"].to_numpy() == "FALSE"

    rows: list[dict[str, Any]] = []
    for stack_id in stacks:
        is_co = stack_id in (STACK_TEXT_PLUS_ROLE_CONFLICT_ONLY, STACK_NEURO_SYMBOLIC_CONFLICT_ONLY)
        pol_list = fold_policies_co if is_co else fold_policies_full
        unique_pols = sorted(set(pol_list))
        pol_summary = "none" if stack_id in (STACK_TEXT_ONLY, STACK_TEXT_PLUS_COMP) else (
            unique_pols[0] if len(unique_pols) == 1 else "fold_mixed:" + "+".join(unique_pols)
        )

        stack_oof_acc_parts: list[np.ndarray] = []
        stack_oof_flg_parts: list[np.ndarray] = []
        fold_covs: list[float] = []
        fold_precs: list[float] = []
        fold_pair_covs: list[float] = []
        fold_fsens: list[float] = []

        for fold, te_df, pol in zip(folds, oof_dfs, pol_list):
            te_cids = te_df["claim_id"].astype(str).tolist()
            t_acc, t_flg, t_lat, t_cost = _extract_arrays(te_cids, base_map)
            c_acc, c_flg, c_lat, c_cost = _extract_arrays(te_cids, comp_map)
            r_acc, r_flg, r_lat, r_cost = _extract_arrays(te_cids, role_map)
            rc_acc, rc_flg, _, _ = _extract_arrays(te_cids, role_co_map)

            s_acc, s_flg, _, _ = _stack_predictions_and_cost(
                stack_id, pol,
                t_acc, t_flg, t_lat, t_cost,
                c_acc, c_flg, c_lat, c_cost,
                r_acc, r_flg, r_lat, r_cost,
                rc_acc, rc_flg,
            )
            stack_oof_acc_parts.append(s_acc)
            stack_oof_flg_parts.append(s_flg)

            fm = evaluate_predictions(te_df, s_acc, s_flg, weight_col="cv_weight")
            fold_covs.append(float(fm["coverage"] or 0.0))
            if fm["precision"] is not None:
                fold_precs.append(float(fm["precision"]))
            if fm["coverage_pair_interaction"] is not None:
                fold_pair_covs.append(float(fm["coverage_pair_interaction"]))
            if fm["false_sensitivity"] is not None:
                fold_fsens.append(float(fm["false_sensitivity"]))

        oof_acc = np.concatenate(stack_oof_acc_parts)
        oof_flg = np.concatenate(stack_oof_flg_parts)
        oof_metrics = evaluate_predictions(oof_df, oof_acc, oof_flg, weight_col="cv_weight")

        p_cov = 1.0 if stack_id == STACK_TEXT_ONLY else mcnemar_two_sided_p(ref_acc, oof_acc)
        p_pair = 1.0 if (stack_id == STACK_TEXT_ONLY or not is_pair.any()) else mcnemar_two_sided_p(
            ref_acc[is_pair], oof_acc[is_pair]
        )
        p_fsens = 1.0 if (stack_id == STACK_TEXT_ONLY or not is_false.any()) else mcnemar_two_sided_p(
            ref_flg[is_false], oof_flg[is_false]
        )

        tau_val = 0.5 if threshold_mode == "default_0.5" else np.nan
        rows.append(
            {
                "experiment": "phase4_5fold_cv",
                "retriever_or_regime_id": regime,
                "checker_id": base_verifier,
                "threshold_mode": threshold_mode,
                "mean_fold_threshold": tau_val,
                "std_fold_threshold": 0.0 if threshold_mode == "default_0.5" else np.nan,
                **oof_metrics,
                "fold_cov_min": float(min(fold_covs)) if fold_covs else 0.0,
                "fold_cov_max": float(max(fold_covs)) if fold_covs else 0.0,
                "fold_cov_std": float(np.std(fold_covs, ddof=0)) if fold_covs else 0.0,
                "fold_prec_min": float(min(fold_precs)) if fold_precs else np.nan,
                "fold_prec_max": float(max(fold_precs)) if fold_precs else np.nan,
                "fold_prec_std": float(np.std(fold_precs, ddof=0)) if fold_precs else np.nan,
                "stack_id": stack_id,
                "precedence_policy": pol_summary,
                "fold_pair_cov_min": float(min(fold_pair_covs)) if fold_pair_covs else 0.0,
                "fold_pair_cov_max": float(max(fold_pair_covs)) if fold_pair_covs else 0.0,
                "fold_pair_cov_std": float(np.std(fold_pair_covs, ddof=0)) if fold_pair_covs else 0.0,
                "fold_false_sens_min": float(min(fold_fsens)) if fold_fsens else 0.0,
                "fold_false_sens_max": float(max(fold_fsens)) if fold_fsens else 0.0,
                "fold_false_sens_std": float(np.std(fold_fsens, ddof=0)) if fold_fsens else 0.0,
                "oof_mcnemar_p_cov_vs_text": round(float(p_cov), 6),
                "oof_mcnemar_p_pair_cov_vs_text": round(float(p_pair), 6),
                "oof_mcnemar_p_false_sens_vs_text": round(float(p_fsens), 6),
            }
        )

    return rows


# ---------------------------------------------------------------------------
# Ceiling Attribution Table (§9.8)
# ---------------------------------------------------------------------------


def _build_ceiling_attribution_rows(
    bench: UnifiedBenchmark,
    base_maps: dict[tuple[str, str], dict[str, dict[str, Any]]],
    comp_map: dict[str, dict[str, Any]],
    role_map: dict[str, dict[str, Any]],
    dev_policies: dict[tuple[str, str], str],
) -> list[dict[str, Any]]:
    """Decompose pair_interaction coverage & false_claims detection across dev, test_random,
    test_full, and cv_5fold into direct text vs. Task 5 composition vs. Task 6 role-consistency
    vs. remaining prose gap for Phase 5.
    """
    slices: list[tuple[str, pd.DataFrame]] = [
        ("dev", bench.dev),
        ("test_random", bench.test_random),
        ("test_full", bench.test_full),
        ("cv_5fold", bench.probability_sampled),
    ]
    rows: list[dict[str, Any]] = []

    for vid, _, _ in BASE_VERIFIERS:
        for regime in EVIDENCE_REGIMES:
            bmap = base_maps[(vid, regime)]
            pol = dev_policies[(vid, regime)]
            for split_name, sdf in slices:
                cids = sdf["claim_id"].astype(str).tolist()
                t_acc, t_flg, _, _ = _extract_arrays(cids, bmap)
                c_acc, c_flg, _, _ = _extract_arrays(cids, comp_map)
                r_acc, r_flg, _, _ = _extract_arrays(cids, role_map)

                # Step 1 (Text -> Role-Consistency) and Step 2 (-> Compositional)
                mid_acc, mid_flg = apply_role_consistency_overlay(t_acc, t_flg, r_acc, r_flg, policy=pol)
                fin_acc, fin_flg = apply_compositional_overlay(mid_acc, mid_flg, c_acc, c_flg)

                # Subset 1: pair_interaction coverage attribution (exact conservation identity)
                p_mask = sdf["claim_type"].to_numpy() == "pair_interaction"
                n_pair = int(p_mask.sum())
                p_text = int((p_mask & t_acc).sum())
                # Any pair claim newly accepted by Role-Consistency (should be 0) vs Compositional
                p_new_role = int((p_mask & (~t_acc) & mid_acc).sum())
                p_new_comp = int((p_mask & (~mid_acc) & fin_acc).sum())
                p_overridden = int((p_mask & t_acc & (~fin_acc)).sum())
                # Exact net solved count
                p_total_p4 = int((p_mask & fin_acc).sum())
                p_rem = n_pair - p_total_p4
                rows.append(
                    {
                        "base_verifier": vid,
                        "evidence_regime": regime,
                        "eval_split": split_name,
                        "target_subset": "pair_interaction",
                        "n_total": n_pair,
                        "n_solved_by_direct_text": p_text - p_overridden,
                        "n_newly_solved_by_composition": p_new_comp,
                        "n_newly_refuted_by_role_consistency": p_new_role,
                        "n_total_solved_phase4": p_total_p4,
                        "n_remaining_prose_gap_for_phase5": p_rem,
                        "pct_solved_direct_text": round(p_text / n_pair, 6) if n_pair else 0.0,
                        "pct_solved_phase4": round(p_total_p4 / n_pair, 6) if n_pair else 0.0,
                        "pct_remaining_for_phase5": round(p_rem / n_pair, 6) if n_pair else 0.0,
                    }
                )

                # Subset 2: false_claims refutation attribution (exact conservation identity)
                f_mask = sdf["label"].to_numpy() == "FALSE"
                n_false = int(f_mask.sum())
                f_text = int((f_mask & t_flg).sum())
                f_new_role = int((f_mask & (~t_flg) & mid_flg).sum())
                f_new_comp = int((f_mask & (~mid_flg) & fin_flg).sum())
                f_total_p4 = int((f_mask & fin_flg).sum())
                assert f_text + f_new_role + f_new_comp == f_total_p4
                f_rem = n_false - f_total_p4
                rows.append(
                    {
                        "base_verifier": vid,
                        "evidence_regime": regime,
                        "eval_split": split_name,
                        "target_subset": "false_claims",
                        "n_total": n_false,
                        "n_solved_by_direct_text": f_text,
                        "n_newly_solved_by_composition": f_new_comp,
                        "n_newly_refuted_by_role_consistency": f_new_role,
                        "n_total_solved_phase4": f_total_p4,
                        "n_remaining_prose_gap_for_phase5": f_rem,
                        "pct_solved_direct_text": round(f_text / n_false, 6) if n_false else 0.0,
                        "pct_solved_phase4": round(f_total_p4 / n_false, 6) if n_false else 0.0,
                        "pct_remaining_for_phase5": round(f_rem / n_false, 6) if n_false else 0.0,
                    }
                )

    return rows


# ---------------------------------------------------------------------------
# Adversarial Exam Integration (126 falsified items, $0)
# ---------------------------------------------------------------------------


def _load_exam_base_verdicts(
    exam_packs: Sequence[AdversarialExamPack],
    config_path: Path | None,
) -> dict[str, tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Load cached Phase 2/3 adversarial exam predictions for all 5 base verifiers at `$0`."""
    p2_cache = CheckerCache(resolve_path("v2_caches", "phase2_checker_cache_jsonl", config_path))
    sc_cache = ReasoningSCCache(resolve_path("v2_caches", "phase3_reasoning_sc_cache_jsonl", config_path))
    pipe_cache = PipelineCache(resolve_path("v2_caches", "phase3_pipelines_cache_jsonl", config_path))
    n_sents = [len(p.sentences) for p in exam_packs]

    out: dict[str, tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

    for vid in ("minicheck", "bespoke_7b", "gpt4o_mini_holistic", "gpt61_sol_holistic"):
        spec = get_checker_spec(vid)
        hits = [
            p2_cache.get(make_checker_cache_key(spec.checker_id, spec.prompt_version, p.item_id, p.evidence_sha256))
            for p in exam_packs
        ]
        if all(h is not None for h in hits):
            acc, flg = results_to_masks(spec, hits, n_sents, threshold=0.50)  # type: ignore[arg-type]
            lats = np.array([h.latency_sec for h in hits], dtype=float)  # type: ignore[union-attr]
            costs = np.array([h.cost_usd for h in hits], dtype=float)  # type: ignore[union-attr]
            out[vid] = (spec.model_name, acc, flg, lats, costs)
        elif vid == "gpt61_sol_holistic":
            sc_hits = [sc_cache.get(make_sc_cache_key(p.item_id, p.evidence_sha256, 0)) for p in exam_packs]
            if all(h is not None for h in sc_hits):
                acc = np.array([h.verdict == "SUPPORTED" for h in sc_hits], dtype=bool)  # type: ignore[union-attr]
                flg = np.array([h.verdict == "CONTRADICTED" for h in sc_hits], dtype=bool)  # type: ignore[union-attr]
                lats = np.array([h.latency_sec for h in sc_hits], dtype=float)  # type: ignore[union-attr]
                costs = np.array([h.cost_usd for h in sc_hits], dtype=float)  # type: ignore[union-attr]
                out[vid] = (REASONING_SC_MODEL, acc, flg, lats, costs)

    # VeriScore gated on exam
    f_hits = [
        pipe_cache.get(make_pipeline_cache_key("veriscore_filter", PROMPT_VERSION_VERISCORE_FILTER, p.item_id, FILTER_SHA256))
        for p in exam_packs
    ]
    if all(h is not None for h in f_hits):
        vs_acc = np.zeros(len(exam_packs), dtype=bool)
        vs_flg = np.zeros(len(exam_packs), dtype=bool)
        vs_lats = np.zeros(len(exam_packs), dtype=float)
        vs_costs = np.zeros(len(exam_packs), dtype=float)
        ok = True
        for i, (p, fh) in enumerate(zip(exam_packs, f_hits)):
            assert fh is not None
            if fh.verifiable is not True:
                vs_lats[i] = fh.latency_sec
                vs_costs[i] = fh.cost_usd
            else:
                vh = pipe_cache.get(
                    make_pipeline_cache_key("veriscore_verify", PROMPT_VERSION_VERISCORE_VERIFY, p.item_id, p.evidence_sha256)
                )
                if vh is None:
                    ok = False
                    break
                vs_acc[i] = vh.verdict == "SUPPORTED"
                vs_flg[i] = vh.verdict == "CONTRADICTED"
                vs_lats[i] = fh.latency_sec + vh.latency_sec
                vs_costs[i] = fh.cost_usd + vh.cost_usd
        if ok:
            out["veriscore_filter_verify"] = (PIPELINE_MODEL, vs_acc, vs_flg, vs_lats, vs_costs)

    return out


def _build_phase4_adversarial_exam_table(
    exam_packs: Sequence[AdversarialExamPack],
    config_path: Path | None,
    comp_map: dict[str, dict[str, Any]],
    role_map: dict[str, dict[str, Any]],
    role_co_map: dict[str, dict[str, Any]],
    dev_policies: dict[tuple[str, str], str],
    dev_policies_co: dict[tuple[str, str], str],
) -> pd.DataFrame:
    exam_df = packs_to_dataframe(exam_packs)
    eids = [str(p.item_id) for p in exam_packs]
    c_acc, c_flg, c_lat, c_cost = _extract_arrays(eids, comp_map)
    r_acc, r_flg, r_lat, r_cost = _extract_arrays(eids, role_map)
    rc_acc, rc_flg, _, _ = _extract_arrays(eids, role_co_map)

    rows: list[dict[str, Any]] = [
        evaluate_adversarial_exam(
            exam_df, c_acc, c_flg,
            comparator_id="task5_compositional_standalone",
            model_name="compositional_verifier",
            threshold_or_rule="dev_selected_4b_plus",
            latencies=c_lat,
            costs=c_cost,
        ),
        evaluate_adversarial_exam(
            exam_df, r_acc, r_flg,
            comparator_id="task6_role_consistency_standalone",
            model_name="role_consistency_verifier",
            threshold_or_rule="R1_R2_R3a_R4|R2_strict",
            latencies=r_lat,
            costs=r_cost,
        ),
        evaluate_adversarial_exam(
            exam_df, rc_acc, rc_flg,
            comparator_id="task6_role_conflict_only_standalone",
            model_name="role_consistency_verifier",
            threshold_or_rule="R1_R2_R3a|R2_strict",
            latencies=r_lat,
            costs=r_cost,
        ),
    ]

    exam_base = _load_exam_base_verdicts(exam_packs, config_path)
    for vid, _, _ in BASE_VERIFIERS:
        if vid not in exam_base:
            continue
        mname, t_acc, t_flg, t_lat, t_cost = exam_base[vid]
        pol_full = dev_policies[(vid, "curated_only")]
        pol_co = dev_policies_co[(vid, "curated_only")]

        # text_only baseline
        rows.append(
            evaluate_adversarial_exam(
                exam_df, t_acc, t_flg,
                comparator_id=f"{vid}__text_only",
                model_name=mname,
                threshold_or_rule="text_only",
                latencies=t_lat,
                costs=t_cost,
            )
        )
        # neuro_symbolic_full
        f_acc, f_flg, f_lat, f_cost = _stack_predictions_and_cost(
            STACK_NEURO_SYMBOLIC_FULL, pol_full,
            t_acc, t_flg, t_lat, t_cost,
            c_acc, c_flg, c_lat, c_cost,
            r_acc, r_flg, r_lat, r_cost,
            rc_acc, rc_flg,
        )
        rows.append(
            evaluate_adversarial_exam(
                exam_df, f_acc, f_flg,
                comparator_id=f"{vid}__neuro_symbolic_full",
                model_name=f"{mname}+Phase4",
                threshold_or_rule=f"neuro_symbolic_full|{pol_full}",
                latencies=f_lat,
                costs=f_cost,
            )
        )
        # neuro_symbolic_conflict_only
        co_acc, co_flg, co_lat, co_cost = _stack_predictions_and_cost(
            STACK_NEURO_SYMBOLIC_CONFLICT_ONLY, pol_co,
            t_acc, t_flg, t_lat, t_cost,
            c_acc, c_flg, c_lat, c_cost,
            r_acc, r_flg, r_lat, r_cost,
            rc_acc, rc_flg,
        )
        rows.append(
            evaluate_adversarial_exam(
                exam_df, co_acc, co_flg,
                comparator_id=f"{vid}__neuro_symbolic_conflict_only",
                model_name=f"{mname}+Phase4(R1-R3a)",
                threshold_or_rule=f"neuro_symbolic_conflict_only|{pol_co}",
                latencies=co_lat,
                costs=co_cost,
            )
        )

    return pd.DataFrame(rows, columns=list(ADVERSARIAL_EXAM_COLUMNS))


# ---------------------------------------------------------------------------
# Qualitative Example Table (§9.8)
# ---------------------------------------------------------------------------


def _build_qualitative_examples(
    bench: UnifiedBenchmark,
    gpt61_curated: dict[str, dict[str, Any]],
    comp_map: dict[str, dict[str, Any]],
    role_map: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    """Select clean, representative qualitative examples with full two-premise / KB provenance."""
    meta = bench.all_claims.set_index("claim_id")
    rows: list[dict[str, Any]] = []
    used_cids: set[str] = set()

    def _add(cat: str, cid: str, phase4_v: str, rule_id: str, prov: str) -> None:
        if cid in used_cids or cid not in meta.index:
            return
        used_cids.add(cid)
        r = meta.loc[cid]
        t_v = str(gpt61_curated[cid]["verdict"] or "INSUFFICIENT")
        rows.append(
            {
                "example_category": cat,
                "split": str(r["split"]),
                "claim_id": cid,
                "drug_a": str(r["drug_a"]),
                "drug_b": str(r["drug_b"]),
                "claim_text": str(r["claim_text"]),
                "gold_label": str(r["label"]),
                "text_only_verdict": t_v,
                "phase4_verdict": phase4_v,
                "rule_id": rule_id,
                "provenance_summary": prov,
            }
        )

    def _comp_prov(rec: dict[str, Any]) -> str:
        p1s = str(rec.get("premise_1_source") or "")
        p1t = str(rec.get("premise_1_text") or "")[:90]
        p2s = str(rec.get("premise_2_source") or "")
        p2t = str(rec.get("premise_2_text") or "")[:90]
        tgt = str(rec.get("shared_target") or "")
        return f"target={tgt} | P1[{p1s}]: {p1t} + P2[{p2s}]: {p2t}"

    # Deterministic order: prefer unseen Test items where available, then Dev, preferring cases where
    # text_only abstained (`INSUFFICIENT`) and gold_label matches the Phase 4 verdict!
    ordered_cids = [
        str(c)
        for c in bench.all_claims.sort_values(["super_split", "split", "claim_id"], ascending=[False, True, True])[
            "claim_id"
        ].tolist()
    ]

    # 1. Compositional PK Support (C1_PK_INH / C2_PK_IND)
    for target_rule, cat in (
        ("C1_PK_INH", "compositional_pk_inhibition_support"),
        ("C2_PK_IND", "compositional_pk_induction_support"),
        ("C3_PD_AXIS", "compositional_pd_axis_support"),
    ):
        found = 0
        for cid in ordered_cids:
            rec = comp_map[cid]
            if (
                rec["verdict"] == "COMPOSED_SUPPORT"
                and rec["rule_id"] == target_rule
                and meta.loc[cid, "label"] == "TRUE"
                and gpt61_curated[cid]["verdict"] == "INSUFFICIENT"
            ):
                _add(cat, cid, "COMPOSED_SUPPORT", target_rule, _comp_prov(rec))
                found += 1
                if found >= 2:
                    break

    # 2. Compositional Conflict (C1/C2 opposite direction & C4 role reversal)
    for target_rule, cat in (
        ("C2_PK_IND", "compositional_pk_direction_conflict"),
        ("C1_PK_INH", "compositional_pk_direction_conflict"),
        ("C4_PERP_VICTIM_REVERSAL", "compositional_role_reversal_conflict"),
    ):
        found = 0
        for cid in ordered_cids:
            rec = comp_map[cid]
            if (
                rec["verdict"] == "COMPOSED_CONFLICT"
                and rec["rule_id"] == target_rule
                and meta.loc[cid, "label"] == "FALSE"
            ):
                _add(cat, cid, "COMPOSED_CONFLICT", target_rule, _comp_prov(rec))
                found += 1
                if found >= 2:
                    break

    # 3. Role-Consistency Conflicts (R1, R2, R3a)
    for target_rule, cat in (
        ("R1_PK_POLARITY", "role_consistency_r1_polarity"),
        ("R2_CLINICAL_POTENCY", "role_consistency_r2_potency"),
        ("R3A_NON_SUBSTRATE_PERPETRATOR", "role_consistency_r3a_exclusivity"),
    ):
        found = 0
        for cid in ordered_cids:
            rec = role_map[cid]
            if (
                rec["verdict"] == "CONTRADICTED"
                and rec["rule_id"] == target_rule
                and meta.loc[cid, "label"] == "FALSE"
            ):
                _add(cat, cid, "CONTRADICTED", target_rule, str(rec.get("kb_provenance_summary") or ""))
                found += 1
                if found >= 2:
                    break

    # 4. Open-World Dual-Role Guard Preservation (TRUE single-drug claim actively guarded from false flag)
    found = 0
    for cid in ordered_cids:
        rec = role_map[cid]
        if (
            bool(rec.get("dual_role_guarded"))
            and not bool(rec.get("flagged"))
            and meta.loc[cid, "label"] == "TRUE"
            and bool(rec.get("exclusivity"))
        ):
            _add(
                "dual_role_guard_preservation",
                cid,
                str(rec["verdict"]),
                "DUAL_ROLE_GUARD",
                f"drug={rec.get('drug_id')} role={rec.get('claimed_role')} target={rec.get('target_canonical')} (open-world dual-role protected)",
            )
            found += 1
            if found >= 2:
                break

    return pd.DataFrame(rows, columns=list(PHASE4_QUALITATIVE_EXAMPLES_COLUMNS))


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Sub-Phase 4D Neuro-Symbolic Hybrid Integration & Statistical Evaluation."
    )
    parser.add_argument("--config", type=Path, default=None, help="Optional config/paths.yaml override.")
    parser.add_argument(
        "--n-resamples",
        type=int,
        default=10_000,
        help="Number of drug-pair cluster bootstrap resamples (default: 10000).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Bootstrap RNG seed (default: 42).")
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    bench = load_benchmark(config_path=args.config)
    exam_packs = load_or_build_adversarial_exam_packs(config_path=args.config)

    # Hard anti-leakage guard on Dev before any policy selection
    dev_drugs = set(bench.dev["drug_a_id"].dropna().astype(str)) | set(
        bench.dev["drug_b_id"].dropna().astype(str)
    )
    dev_drugs.discard("")
    bench.assert_no_test_drug_leakage(dev_drugs)

    # Load frozen Phase 2/3 text verifier predictions
    p2_df = pd.read_csv(resolve_path("v2_results", "pubmed_vs_curated_predictions_csv", args.config))
    p3_df = pd.read_csv(resolve_path("v2_results", "factuality_pipelines_predictions_csv", args.config))
    base_maps = _load_base_verifier_maps(p2_df, p3_df)

    # Load frozen Dev-selected Task 5 & Task 6 predictions (plus conflict-only Task 6 ablation)
    comp_eval_df = pd.read_csv(resolve_path("v2_results", "compositional_eval_csv", args.config))
    comp_pred_df = pd.read_csv(resolve_path("v2_results", "compositional_predictions_csv", args.config))
    comp_cfg_id = str(comp_eval_df.loc[comp_eval_df["is_dev_selected"] == True, "config_id"].iloc[0])
    comp_map = _load_phase4_pred_map(comp_pred_df, comp_cfg_id)

    role_eval_df = pd.read_csv(resolve_path("v2_results", "role_consistency_eval_csv", args.config))
    role_pred_df = pd.read_csv(resolve_path("v2_results", "role_consistency_predictions_csv", args.config))
    role_cfg_id = str(role_eval_df.loc[role_eval_df["is_dev_selected"] == True, "config_id"].iloc[0])
    role_map = _load_phase4_pred_map(role_pred_df, role_cfg_id)

    role_co_cfg_id = role_cfg_id.replace("_R4__", "__")
    role_co_map = _load_phase4_pred_map(role_pred_df, role_co_cfg_id)

    print("[Phase 4D] Loaded frozen Dev-selected symbolic modules:")
    print(f"  Task 5 (Compositional)          : {comp_cfg_id}")
    print(f"  Task 6 (Role-Consistency, full) : {role_cfg_id}")
    print(f"  Task 6 (Role-Consistency, R1-3a): {role_co_cfg_id}")

    # Step 1: Select precedence policy (P1 vs P2) strictly on bench.dev per (base_verifier, regime)
    dev_cids = bench.dev["claim_id"].astype(str).tolist()
    dev_r_acc, dev_r_flg, _, _ = _extract_arrays(dev_cids, role_map)
    dev_rc_acc, dev_rc_flg, _, _ = _extract_arrays(dev_cids, role_co_map)

    dev_policies: dict[tuple[str, str], str] = {}
    dev_policies_co: dict[tuple[str, str], str] = {}
    print("\n[Phase 4D] Dev-selected integration precedence policies:")
    for vid, _, _ in BASE_VERIFIERS:
        for regime in EVIDENCE_REGIMES:
            t_acc, t_flg, _, _ = _extract_arrays(dev_cids, base_maps[(vid, regime)])
            pol = select_precedence_policy_on_train(
                bench.dev, t_acc, t_flg, dev_r_acc, dev_r_flg, weight_col="native_weight"
            )
            pol_co = select_precedence_policy_on_train(
                bench.dev, t_acc, t_flg, dev_rc_acc, dev_rc_flg, weight_col="native_weight"
            )
            dev_policies[(vid, regime)] = pol
            dev_policies_co[(vid, regime)] = pol_co
            print(f"  ({vid}, {regime}): full={pol} | conflict_only={pol_co}")

    # Step 2: Evaluate all stacks across dev, test_random, test_weighted, test_full with McNemar & 10k bootstrap
    stacks: tuple[str, ...] = (
        STACK_TEXT_ONLY,
        STACK_TEXT_PLUS_COMP,
        STACK_TEXT_PLUS_ROLE,
        STACK_NEURO_SYMBOLIC_FULL,
        STACK_TEXT_PLUS_ROLE_CONFLICT_ONLY,
        STACK_NEURO_SYMBOLIC_CONFLICT_ONLY,
    )
    eval_slices: list[tuple[str, pd.DataFrame, str | None]] = [
        ("dev", bench.dev, "native_weight"),
        ("test_random", bench.test_random, None),
        ("test_weighted", bench.test_weighted, "combined_test_weight"),
        ("test_full", bench.test_full, None),
    ]

    integrated_rows: list[dict[str, Any]] = []
    for vid, _, _ in BASE_VERIFIERS:
        for regime in EVIDENCE_REGIMES:
            bmap = base_maps[(vid, regime)]
            pol_full = dev_policies[(vid, regime)]
            pol_co = dev_policies_co[(vid, regime)]

            for split_name, sdf, wcol in eval_slices:
                cids = sdf["claim_id"].astype(str).tolist()
                t_acc, t_flg, t_lat, t_cost = _extract_arrays(cids, bmap)
                c_acc, c_flg, c_lat, c_cost = _extract_arrays(cids, comp_map)
                r_acc, r_flg, r_lat, r_cost = _extract_arrays(cids, role_map)
                rc_acc, rc_flg, _, _ = _extract_arrays(cids, role_co_map)

                for stack_id in stacks:
                    is_co = stack_id in (STACK_TEXT_PLUS_ROLE_CONFLICT_ONLY, STACK_NEURO_SYMBOLIC_CONFLICT_ONLY)
                    pol = "none" if stack_id in (STACK_TEXT_ONLY, STACK_TEXT_PLUS_COMP) else (
                        pol_co if is_co else pol_full
                    )
                    s_acc, s_flg, s_lat, s_cost = _stack_predictions_and_cost(
                        stack_id, pol,
                        t_acc, t_flg, t_lat, t_cost,
                        c_acc, c_flg, c_lat, c_cost,
                        r_acc, r_flg, r_lat, r_cost,
                        rc_acc, rc_flg,
                    )
                    metrics = evaluate_predictions(sdf, s_acc, s_flg, weight_col=wcol)

                    if stack_id == STACK_TEXT_ONLY:
                        d_cov, d_cov_lo, d_cov_hi, p_cov = 0.0, 0.0, 0.0, 1.0
                        d_pair, p_pair = 0.0, 1.0
                        d_prec, d_prec_lo, d_prec_hi = 0.0, 0.0, 0.0
                        d_fs, d_fs_lo, d_fs_hi, p_fs = 0.0, 0.0, 0.0, 1.0
                    else:
                        boot = paired_cluster_bootstrap(
                            sdf, t_acc, s_acc, weight_col=wcol, n_resamples=args.n_resamples, seed=args.seed
                        )
                        d_cov = boot["delta_cov"]
                        d_cov_lo = boot["delta_cov_ci_low"]
                        d_cov_hi = boot["delta_cov_ci_high"]
                        p_cov = boot["mcnemar_p"]
                        d_prec = boot["delta_prec"]
                        d_prec_lo = boot["delta_prec_ci_low"]
                        d_prec_hi = boot["delta_prec_ci_high"]
                        d_pair, p_pair = paired_pair_coverage_stats(sdf, t_acc, s_acc, weight_col=wcol)
                        fs_boot = paired_false_sensitivity_bootstrap(
                            sdf, t_flg, s_flg, weight_col=wcol, n_resamples=args.n_resamples, seed=args.seed
                        )
                        d_fs = fs_boot["delta_false_sens"]
                        d_fs_lo = fs_boot["delta_false_sens_ci_low"]
                        d_fs_hi = fs_boot["delta_false_sens_ci_high"]
                        p_fs = fs_boot["mcnemar_p_false_sens"]

                    n_c = max(len(cids), 1)
                    integrated_rows.append(
                        {
                            "experiment": "phase4_integrated",
                            "base_verifier": vid,
                            "evidence_regime": regime,
                            "stack_id": stack_id,
                            "precedence_policy": pol,
                            "eval_split": split_name,
                            "weight_col": wcol or "unweighted",
                            **metrics,
                            "delta_cov_vs_text": d_cov,
                            "delta_cov_ci_low": d_cov_lo,
                            "delta_cov_ci_high": d_cov_hi,
                            "mcnemar_p_cov_vs_text": p_cov,
                            "delta_pair_cov_vs_text": d_pair,
                            "mcnemar_p_pair_cov_vs_text": p_pair,
                            "delta_prec_vs_text": d_prec,
                            "delta_prec_ci_low": d_prec_lo,
                            "delta_prec_ci_high": d_prec_hi,
                            "delta_false_sens_vs_text": d_fs,
                            "delta_false_sens_ci_low": d_fs_lo,
                            "delta_false_sens_ci_high": d_fs_hi,
                            "mcnemar_p_false_sens_vs_text": p_fs,
                            "total_sec_per_claim": round(float(np.mean(s_lat)), 6),
                            "total_cost_usd_per_1k": round(float(1000.0 * np.sum(s_cost) / n_c), 4),
                        }
                    )

    int_df = pd.DataFrame(integrated_rows, columns=list(PHASE4_INTEGRATED_EVAL_COLUMNS))
    int_path = resolve_path("v2_results", "phase4_integrated_eval_csv", args.config)
    int_path.parent.mkdir(parents=True, exist_ok=True)
    int_df.to_csv(int_path, index=False)

    # Step 3: Strictly fold-isolated 5-fold drug-disjoint CV (n=429) with OOF McNemar p-values
    cv_rows: list[dict[str, Any]] = []
    for vid, _, tmode in BASE_VERIFIERS:
        for regime in EVIDENCE_REGIMES:
            cv_rows.extend(
                _evaluate_cv_for_verifier(
                    bench,
                    vid,
                    tmode,
                    regime,
                    base_maps[(vid, regime)],
                    comp_map,
                    role_map,
                    role_co_map,
                    stacks,
                )
            )
    cv_df = pd.DataFrame(cv_rows, columns=list(PHASE4_5FOLD_CV_COLUMNS))
    cv_path = resolve_path("v2_results", "phase4_5fold_cv_summary_csv", args.config)
    cv_df.to_csv(cv_path, index=False)

    # Step 4: Ceiling Attribution Table (pair_interaction & false_claims)
    attr_rows = _build_ceiling_attribution_rows(bench, base_maps, comp_map, role_map, dev_policies)
    attr_df = pd.DataFrame(attr_rows, columns=list(PHASE4_CEILING_ATTRIBUTION_COLUMNS))
    attr_path = resolve_path("v2_results", "phase4_ceiling_attribution_csv", args.config)
    attr_df.to_csv(attr_path, index=False)

    # Step 5: Adversarial Exam Integration (126 falsified items)
    adv_df = _build_phase4_adversarial_exam_table(
        exam_packs, args.config, comp_map, role_map, role_co_map, dev_policies, dev_policies_co
    )
    adv_path = resolve_path("v2_results", "phase4_adversarial_exam_csv", args.config)
    adv_df.to_csv(adv_path, index=False)

    # Step 6: Qualitative Examples Table
    qual_df = _build_qualitative_examples(
        bench, base_maps[("gpt61_sol_holistic", "curated_only")], comp_map, role_map
    )
    qual_path = resolve_path("v2_results", "phase4_qualitative_examples_csv", args.config)
    qual_df.to_csv(qual_path, index=False)

    # Step 7: Schema & Zero-NaN Primary Metric Validation across all 5 CSVs
    for name, df_chk, req_cols in (
        (
            "phase4_integrated_eval.csv",
            int_df,
            [
                "coverage",
                "precision",
                "false_sensitivity",
                "false_flag_rate",
                "delta_cov_vs_text",
                "mcnemar_p_cov_vs_text",
                "delta_pair_cov_vs_text",
                "mcnemar_p_pair_cov_vs_text",
                "delta_false_sens_vs_text",
                "mcnemar_p_false_sens_vs_text",
                "total_sec_per_claim",
                "total_cost_usd_per_1k",
            ],
        ),
        (
            "phase4_5fold_cv_summary.csv",
            cv_df,
            [
                "coverage",
                "precision",
                "false_sensitivity",
                "false_flag_rate",
                "fold_pair_cov_std",
                "fold_false_sens_std",
                "oof_mcnemar_p_cov_vs_text",
                "oof_mcnemar_p_pair_cov_vs_text",
                "oof_mcnemar_p_false_sens_vs_text",
            ],
        ),
        (
            "phase4_ceiling_attribution.csv",
            attr_df,
            [
                "n_total",
                "n_solved_by_direct_text",
                "n_newly_solved_by_composition",
                "n_newly_refuted_by_role_consistency",
                "n_total_solved_phase4",
                "n_remaining_prose_gap_for_phase5",
            ],
        ),
        (
            "phase4_adversarial_exam.csv",
            adv_df,
            ["n_items", "false_accept_rate", "contradiction_catch_rate", "sec_per_claim", "cost_usd_per_1k"],
        ),
    ):
        nans = {c: int(df_chk[c].isna().sum()) for c in req_cols}
        if any(v > 0 for v in nans.values()):
            raise AssertionError(f"Primary metric NaNs in {name}: {nans}")

    elapsed = time.perf_counter() - t0
    print(f"\n[Phase 4D] Completed in {elapsed:.2f}s ($0.00 additional API spend).")
    print(f"  Integrated Eval : {int_path} ({len(int_df)} rows)")
    print(f"  5-Fold CV       : {cv_path} ({len(cv_df)} rows)")
    print(f"  Ceiling Attrib  : {attr_path} ({len(attr_df)} rows)")
    print(f"  Adversarial Exam: {adv_path} ({len(adv_df)} rows)")
    print(f"  Qual Examples   : {qual_path} ({len(qual_df)} rows)")

    # Print headline summaries for GPT-6.1 Sol & Bespoke-7B on 5-Fold CV and Test Full / Test Weighted
    print("\n=== 5-Fold Drug-Disjoint CV (n=429): Text-Only vs. Neuro-Symbolic ===")
    cv_view = cv_df[
        cv_df["stack_id"].isin([STACK_TEXT_ONLY, STACK_NEURO_SYMBOLIC_FULL, STACK_NEURO_SYMBOLIC_CONFLICT_ONLY])
    ][
        [
            "retriever_or_regime_id",
            "checker_id",
            "stack_id",
            "coverage",
            "coverage_pair_interaction",
            "precision",
            "false_sensitivity",
            "false_sensitivity_raw",
            "false_flag_rate",
            "oof_mcnemar_p_cov_vs_text",
            "oof_mcnemar_p_pair_cov_vs_text",
            "oof_mcnemar_p_false_sens_vs_text",
        ]
    ]
    print(cv_view.to_string(index=False))

    print("\n=== Held-Out Test Full (n=250, 50 FALSE) & Test Random (n=120): GPT-6.1 Sol + Bespoke-7B ===")
    t_view = int_df[
        (int_df["base_verifier"].isin(["gpt61_sol_holistic", "bespoke_7b"]))
        & (int_df["eval_split"].isin(["test_random", "test_full"]))
        & (int_df["stack_id"].isin([STACK_TEXT_ONLY, STACK_NEURO_SYMBOLIC_FULL, STACK_NEURO_SYMBOLIC_CONFLICT_ONLY]))
    ][
        [
            "evidence_regime",
            "base_verifier",
            "eval_split",
            "stack_id",
            "coverage",
            "coverage_pair_interaction",
            "precision",
            "false_sensitivity_raw",
            "false_flag_rate",
            "mcnemar_p_cov_vs_text",
            "mcnemar_p_false_sens_vs_text",
        ]
    ]
    print(t_view.to_string(index=False))

    print("\n=== Adversarial Exam (126 falsified items) ===")
    print(
        adv_df[
            [
                "comparator_id",
                "threshold_or_rule",
                "n_false_accepted",
                "false_accept_rate",
                "n_contradicted",
                "contradiction_catch_rate",
            ]
        ].to_string(index=False)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
