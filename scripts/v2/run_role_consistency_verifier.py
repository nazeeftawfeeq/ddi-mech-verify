"""Sub-Phase 4C CLI — Neuro-Symbolic Role-Consistency Verifier (Task 6) & Refutable Ceiling Audit.

Reuses Sub-Phase 4B's cached neural claim-frame parse table (`phase4_claim_frames_cache.jsonl`)
at `$0.00` additional API cost, runs the full Task 6 ablation matrix across:
  - Rule sets: `R1_only`, `R1_R2`, `R1_R2_R3a`, `R1_R2_R3`, `R1_R2_R3a_R4`, `R1_R2_R3_R4`
  - KB conflict tiers: `fda_chembl`, `fda_flockhart_chembl`, `curated_structured_all` (default),
    `full_kb_plus_profile_4b` (`tier4b` allowed on R1/R3 only if Dev proves `0` added false flags;
    `tier4b` and `tier4c` are ALWAYS active in the open-world dual-role guard and HARD-BANNED
    from R2; `tier4c` is HARD-BANNED from triggering R1/R2/R3)
  - Parser modes: `rule`, `neural`, `hybrid`
  - R2 modes: `R2_strict` vs. `R2_extreme_only`

Selects the single frozen operating configuration strictly on `bench.dev` (enforcing
`bench.assert_no_test_drug_leakage()`), runs fold-isolated 5-fold drug-disjoint CV (`n = 429`),
evaluates the `126`-item adversarial exam, cross-checks against
`results/tables/refutable_ceiling_labels.csv` (Set A Dev and Set B Test Random separately +
combined), and writes:
  - `results/v2/role_consistency_eval.csv`
  - `results/v2/role_consistency_predictions.csv`
  - `results/v2/refutable_ceiling_phase4_audit.csv`

Usage (PowerShell 5.1):
  .venv\\Scripts\\python.exe scripts/v2/run_role_consistency_verifier.py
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

from src.adjudication.label_store import DrugBankNames
from src.v2.adversarial_exam import (
    AdversarialExamPack,
    evaluate_adversarial_exam,
    load_or_build_adversarial_exam_packs,
)
from src.v2.benchmark import UnifiedBenchmark, evaluate_predictions, load_benchmark, wilson_ci
from src.v2.claim_parser import (
    ClaimFrameCache,
    ClaimInput,
    ParsedClaimFrame,
    estimate_neural_parse_cost,
    make_frame_cache_key,
    merge_hybrid_frame,
    parse_claim_rule,
    parse_claims_neural,
)
from src.v2.paths import resolve_path
from src.v2.role_consistency_verifier import (
    POLICY_P1_ABSTAIN_OVERLAY,
    POLICY_P2_SYMBOLIC_OVERRIDE,
    R2_MODE_EXTREME_ONLY,
    R2_MODE_STRICT,
    REFUTABLE_CEILING_AUDIT_COLUMNS,
    ROLE_CONSISTENCY_EVAL_COLUMNS,
    ROLE_CONSISTENCY_PREDICTIONS_COLUMNS,
    VERDICT_CONTRADICTED,
    VERDICT_SUPPORTED,
    RoleConsistencyConfig,
    RoleConsistencyVerdict,
    apply_neuro_symbolic_stack,
    summarize_role_consistency_counts,
    verify_role_consistency_batch,
)
from src.v2.role_kb import UnifiedRoleKB, load_role_kb


# ---------------------------------------------------------------------------
# Anti-Leakage Guard & Claim Collection
# ---------------------------------------------------------------------------


def enforce_dev_anti_leakage(bench: UnifiedBenchmark) -> set[str]:
    """Assert zero drug overlap between Dev drugs and Test drugs before any Dev selection."""
    dev_drug_ids = set(bench.dev["drug_a_id"].dropna().astype(str)) | set(
        bench.dev["drug_b_id"].dropna().astype(str)
    )
    dev_drug_ids.discard("")
    bench.assert_no_test_drug_leakage(dev_drug_ids)
    return dev_drug_ids


def collect_benchmark_and_exam_inputs(
    bench: UnifiedBenchmark,
    exam_packs: Sequence[AdversarialExamPack],
    db_names: DrugBankNames,
) -> tuple[list[ClaimInput], list[ClaimInput]]:
    """Build normalized `ClaimInput` lists for the 459 benchmark claims and 126 exam items."""
    bench_inputs: list[ClaimInput] = []
    for row in bench.all_claims.itertuples(index=False):
        bench_inputs.append(
            ClaimInput(
                claim_id=str(row.claim_id),
                claim_text=str(row.claim_text or ""),
                drug_a=str(row.drug_a or ""),
                drug_a_id=str(row.drug_a_id or ""),
                drug_b=str(row.drug_b or ""),
                drug_b_id=str(row.drug_b_id or ""),
                subject=str(row.subject or ""),
                relation=str(row.relation or ""),
                object=str(row.object or ""),
                subject_id=str(row.subject_id or ""),
                object_id=str(row.object_id or ""),
                claim_type=str(row.claim_type or ""),
                assertion_kind=str(row.assertion_kind or ""),
            )
        )

    exam_inputs: list[ClaimInput] = []
    for pack in exam_packs:
        da = str(pack.drug_a or "")
        db = str(pack.drug_b or "")
        exam_inputs.append(
            ClaimInput(
                claim_id=str(pack.item_id),
                claim_text=str(pack.claim_text or ""),
                drug_a=da,
                drug_a_id=(db_names.resolve(da) or "") if da else "",
                drug_b=db,
                drug_b_id=(db_names.resolve(db) or "") if db else "",
                claim_type=str(pack.perturbation_kind or ""),
            )
        )
    return bench_inputs, exam_inputs


# ---------------------------------------------------------------------------
# Ablation Grid Construction (§2 4C.2)
# ---------------------------------------------------------------------------


def build_ablation_configs(include_neural: bool = True) -> list[RoleConsistencyConfig]:
    """Construct the clean Phase 4C ablation matrix covering all 4 axes in §2 4C.2."""
    configs: list[RoleConsistencyConfig] = []
    seen: set[str] = set()

    def _add(**kwargs: Any) -> None:
        cfg = RoleConsistencyConfig.from_preset(**kwargs)
        if not include_neural and cfg.parser_mode != "rule":
            return
        if cfg.config_id not in seen:
            seen.add(cfg.config_id)
            configs.append(cfg)

    default_parser = "hybrid" if include_neural else "rule"

    # Axis 1: Rule set progression on primary default KB tier (`curated_structured_all`)
    for rule_set in (
        "R1_only",
        "R1_R2",
        "R1_R2_R3a",
        "R1_R2_R3",
        "R1_R2_R3a_R4",
        "R1_R2_R3_R4",
    ):
        _add(
            kb_tier_name="curated_structured_all",
            parser_mode=default_parser,
            rule_set=rule_set,
            r2_mode=R2_MODE_STRICT,
        )

    # Axis 2: KB conflict tier ablation
    for tier_name in (
        "fda_chembl",
        "fda_flockhart_chembl",
        "curated_structured_all",
        "full_kb_plus_profile_4b",
    ):
        for rule_set in ("R1_R2_R3a", "R1_R2_R3", "R1_R2_R3a_R4", "R1_R2_R3_R4"):
            _add(
                kb_tier_name=tier_name,
                parser_mode=default_parser,
                rule_set=rule_set,
                r2_mode=R2_MODE_STRICT,
            )

    # Axis 3: Parser mode ablation (`rule` vs `neural` vs `hybrid`)
    for pmode in ("rule", "neural", "hybrid"):
        for rule_set in ("R1_R2_R3a", "R1_R2_R3", "R1_R2_R3a_R4", "R1_R2_R3_R4"):
            _add(
                kb_tier_name="curated_structured_all",
                parser_mode=pmode,
                rule_set=rule_set,
                r2_mode=R2_MODE_STRICT,
            )

    # Axis 4: R2 potency mode ablation (`R2_strict` vs `R2_extreme_only`)
    for rule_set in ("R1_R2", "R1_R2_R3a", "R1_R2_R3", "R1_R2_R3a_R4", "R1_R2_R3_R4"):
        _add(
            kb_tier_name="curated_structured_all",
            parser_mode=default_parser,
            rule_set=rule_set,
            r2_mode=R2_MODE_EXTREME_ONLY,
        )

    return configs


# ---------------------------------------------------------------------------
# Strict Anti-Leakage Dev-Only Operating Point Selection
# ---------------------------------------------------------------------------

_TIER_CLEANLINESS_RANK: dict[str, int] = {
    "fda_chembl": 1,
    "fda_flockhart_chembl": 2,
    "curated_structured_all": 3,
    "full_kb_plus_profile_4b": 4,
}


def select_best_config_on_train(
    configs: Sequence[RoleConsistencyConfig],
    train_df: pd.DataFrame,
    verdicts_by_cfg: dict[str, dict[str, RoleConsistencyVerdict]],
    *,
    weight_col: str | None = "native_weight",
) -> RoleConsistencyConfig:
    """Deterministically select the single best Task 6 operating config strictly on `train_df`.

    Rules (§2 4C.2):
      - Hard safety gate: `false_flag_rate <= 0.025` on train TRUE claims.
      - If R4 support is active (`n_accepted > 0`), require high support precision (`precision >= 0.95`
        weighted and `raw_prec >= 0.90`).
      - Hard Tier 4b gate: `full_kb_plus_profile_4b` is eligible ONLY if it adds ZERO false flags
        relative to its matched `curated_structured_all` config AND strictly increases train
        `false_flagged_raw`.
      - Maximizes train FALSE sensitivity (`false_sensitivity_raw`, `false_sensitivity`), then
        minimizes `false_flag_rate`, maximizes `contradiction_precision`, then breaks ties by
        verified `coverage`, cleaner KB tier, simpler conservative rule set (preferring no
        gratuitous `R3b` when tied), and `hybrid` parser.
    """
    claim_ids = [str(c) for c in train_df["claim_id"].tolist()]
    labels = train_df["label"].to_numpy()
    is_decided = (labels == "TRUE") | (labels == "FALSE")

    # Precompute metrics for all configs on `train_df`
    eval_map: dict[str, tuple[dict[str, Any], float]] = {}
    for cfg in configs:
        vmap = verdicts_by_cfg[cfg.config_id]
        acc = np.array([vmap[cid].accepted for cid in claim_ids], dtype=bool)
        flg = np.array([vmap[cid].flagged for cid in claim_ids], dtype=bool)
        m = evaluate_predictions(train_df, acc, flg, weight_col=weight_col)
        n_acc_dec = int((acc & is_decided).sum())
        raw_prec = (
            float((n_acc_dec - int(m["false_accepted_raw"])) / n_acc_dec) if n_acc_dec > 0 else 1.0
        )
        eval_map[cfg.config_id] = (m, raw_prec)

    candidates: list[tuple[RoleConsistencyConfig, dict[str, Any], float]] = []
    for cfg in configs:
        m, raw_prec = eval_map[cfg.config_id]
        ffr = float(m["false_flag_rate"] or 0.0)
        if ffr > 0.025:
            continue

        # If R4 accepts claims, enforce high precision floor
        if int(m["n_accepted"]) > 0:
            if m["precision"] is None or float(m["precision"]) < 0.95 or raw_prec < 0.90:
                continue

        # Hard Tier 4b gate (§2 4C.2 & §4.2): only eligible if 0 added false flags & strictly higher recall
        if cfg.kb_tier_name == "full_kb_plus_profile_4b":
            matched_id = (
                f"curated_structured_all__{cfg.parser_mode}__{cfg.rule_set}__{cfg.r2_mode}"
            )
            if matched_id in eval_map:
                base_m, _ = eval_map[matched_id]
                if int(m["true_flagged_raw"]) > int(base_m["true_flagged_raw"]):
                    continue
                if int(m["false_flagged_raw"]) <= int(base_m["false_flagged_raw"]):
                    continue

        candidates.append((cfg, m, raw_prec))

    if not candidates:
        return configs[0]

    def _score_key(item: tuple[RoleConsistencyConfig, dict[str, Any], float]) -> tuple[Any, ...]:
        cfg, m, raw_prec = item
        fsens_raw = float(m["false_sensitivity_raw"] or 0.0)
        fsens_w = float(m["false_sensitivity"] or 0.0)
        ffr = float(m["false_flag_rate"] or 0.0)
        c_prec = float(m["contradiction_precision"] or 0.0)
        cov = float(m["coverage"] or 0.0)
        return (
            round(fsens_raw, 6),
            round(fsens_w, 6),
            -round(ffr, 6),
            round(c_prec, 6),
            round(cov, 6),
            round(raw_prec, 6),
            -_TIER_CLEANLINESS_RANK.get(cfg.kb_tier_name, 99),
            0 if cfg.enable_r3b else 1,  # prefer conservative R3a over R3b if tied
            1 if cfg.parser_mode == "hybrid" else 0,
        )

    best_cfg, _, _ = max(candidates, key=_score_key)
    return best_cfg


# ---------------------------------------------------------------------------
# Evaluation Helpers (Slices + 5-Fold Drug-Disjoint CV)
# ---------------------------------------------------------------------------


def _eval_row_for_slice(
    cfg: RoleConsistencyConfig,
    df: pd.DataFrame,
    vmap: dict[str, RoleConsistencyVerdict],
    *,
    eval_split: str,
    weight_col: str | None,
    is_dev_selected: bool,
) -> dict[str, Any]:
    cids = [str(c) for c in df["claim_id"].tolist()]
    verdicts = [vmap[cid] for cid in cids]
    acc = np.array([v.accepted for v in verdicts], dtype=bool)
    flg = np.array([v.flagged for v in verdicts], dtype=bool)
    metrics = evaluate_predictions(df, acc, flg, weight_col=weight_col)
    diag = summarize_role_consistency_counts(verdicts)
    n = max(len(verdicts), 1)
    sec_per_claim = float(np.mean([v.latency_sec for v in verdicts])) if verdicts else 0.0
    cost_usd_per_1k = float(1000.0 * sum(v.cost_usd for v in verdicts) / n)

    return {
        "experiment": "phase4_role_consistency",
        "config_id": cfg.config_id,
        "kb_tiers": cfg.kb_tier_name,
        "parser_mode": cfg.parser_mode,
        "rule_set": cfg.rule_set,
        "r2_mode": cfg.r2_mode,
        "is_dev_selected": bool(is_dev_selected),
        "eval_split": eval_split,
        "weight_col": weight_col or "unweighted",
        **metrics,
        **diag,
        "sec_per_claim": round(sec_per_claim, 6),
        "cost_usd_per_1k": round(cost_usd_per_1k, 4),
    }


def _add_cv_weight(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["cv_weight"] = np.where(
        out["super_split"].to_numpy() == "dev",
        out["native_weight"].to_numpy(dtype=float),
        out["combined_test_weight"].to_numpy(dtype=float),
    )
    return out


def _eval_cv_5fold_fixed_config(
    bench: UnifiedBenchmark,
    cfg: RoleConsistencyConfig,
    vmap: dict[str, RoleConsistencyVerdict],
    *,
    is_dev_selected: bool,
) -> dict[str, Any]:
    folds = bench.cv_folds(n_folds=5)
    oof_dfs: list[pd.DataFrame] = []
    for fold in folds:
        if fold.train_drugs & fold.test_drugs:
            raise AssertionError(f"Fold {fold.fold_index} violated drug disjointness!")
        oof_dfs.append(_add_cv_weight(fold.test_df))
    oof_df = pd.concat(oof_dfs, ignore_index=True)
    return _eval_row_for_slice(
        cfg,
        oof_df,
        vmap,
        eval_split="cv_5fold",
        weight_col="cv_weight",
        is_dev_selected=is_dev_selected,
    )


def _eval_cv_5fold_fold_reselected(
    bench: UnifiedBenchmark,
    configs: Sequence[RoleConsistencyConfig],
    verdicts_by_cfg: dict[str, dict[str, RoleConsistencyVerdict]],
) -> tuple[dict[str, Any], list[str]]:
    folds = bench.cv_folds(n_folds=5)
    oof_dfs: list[pd.DataFrame] = []
    oof_verdicts: dict[str, RoleConsistencyVerdict] = {}
    chosen_ids: list[str] = []

    for fold in folds:
        if fold.train_drugs & fold.test_drugs:
            raise AssertionError(f"Fold {fold.fold_index} violated drug disjointness!")
        tr_df = _add_cv_weight(fold.train_df)
        te_df = _add_cv_weight(fold.test_df)
        fold_cfg = select_best_config_on_train(
            configs,
            tr_df,
            verdicts_by_cfg,
            weight_col="cv_weight",
        )
        chosen_ids.append(fold_cfg.config_id)
        fold_vmap = verdicts_by_cfg[fold_cfg.config_id]
        for cid in te_df["claim_id"].astype(str):
            oof_verdicts[cid] = fold_vmap[cid]
        oof_dfs.append(te_df)

    oof_df = pd.concat(oof_dfs, ignore_index=True)
    placeholder_cfg = RoleConsistencyConfig(
        config_id="cv_5fold_fold_reselected",
        kb_tier_name="fold_reselected",
        kb_tiers=(),
        parser_mode="hybrid",
        rule_set="fold_reselected",
        r2_mode=R2_MODE_STRICT,
    )
    row = _eval_row_for_slice(
        placeholder_cfg,
        oof_df,
        oof_verdicts,
        eval_split="cv_5fold_oof_reselected",
        weight_col="cv_weight",
        is_dev_selected=False,
    )
    return row, chosen_ids


# ---------------------------------------------------------------------------
# Refutable Ceiling Audit (§7.2 & §9.6)
# ---------------------------------------------------------------------------


def build_refutable_ceiling_audit(
    ceiling_df: pd.DataFrame,
    *,
    role_vmap: dict[str, RoleConsistencyVerdict],
    comp_pred_map: dict[str, tuple[bool, bool]],
    p2_pred_df: pd.DataFrame,
    role_config_id: str,
    comp_config_id: str,
) -> pd.DataFrame:
    """Audit standalone Task 6, standalone Task 5, Phase 2 text anchor, and Phase 4 integrated
    against `refutable_ceiling_labels.csv` separately for `A_dev`, `B_test_random`, and `A_plus_B`.
    """
    cdf = ceiling_df.copy()
    cdf["claim_id"] = cdf["claim_id"].astype(str)
    cdf["set"] = cdf["set"].astype(str).str.strip().str.upper()
    cdf["category"] = cdf["category"].astype(str).str.strip().str.upper()

    cids = cdf["claim_id"].tolist()
    role_acc_map = {cid: bool(role_vmap[cid].accepted) for cid in cids}
    role_flg_map = {cid: bool(role_vmap[cid].flagged) for cid in cids}
    comp_acc_map = {cid: bool(comp_pred_map.get(cid, (False, False))[0]) for cid in cids}
    comp_flg_map = {cid: bool(comp_pred_map.get(cid, (False, False))[1]) for cid in cids}

    # Extract frozen GPT-6.1 Sol predictions for curated_only and curated_plus_pubmed_joint
    p2_sub = p2_pred_df[p2_pred_df["checker_id"] == "gpt61_sol_holistic"].copy()
    p2_sub["claim_id"] = p2_sub["claim_id"].astype(str)

    systems: list[tuple[str, str, dict[str, bool]]] = [
        (f"task6_role_consistency ({role_config_id})", "curated_kb", role_flg_map),
        (f"task5_compositional ({comp_config_id})", "curated_kb", comp_flg_map),
    ]

    for regime in ("curated_only", "curated_plus_pubmed_joint"):
        reg_df = p2_sub[p2_sub["retriever_or_regime_id"] == regime].set_index("claim_id")
        if reg_df.empty:
            continue
        t_acc = np.array([bool(reg_df.loc[cid, "accepted"]) if cid in reg_df.index else False for cid in cids], dtype=bool)
        t_flg = np.array([bool(reg_df.loc[cid, "flagged"]) if cid in reg_df.index else False for cid in cids], dtype=bool)
        r_acc = np.array([role_acc_map[cid] for cid in cids], dtype=bool)
        r_flg = np.array([role_flg_map[cid] for cid in cids], dtype=bool)
        c_acc = np.array([comp_acc_map[cid] for cid in cids], dtype=bool)
        c_flg = np.array([comp_flg_map[cid] for cid in cids], dtype=bool)

        systems.append(("gpt61_sol_holistic_text_only", regime, dict(zip(cids, t_flg.tolist()))))

        for pol_label, pol in (
            ("phase4_neuro_symbolic_p1", POLICY_P1_ABSTAIN_OVERLAY),
            ("phase4_neuro_symbolic_p2", POLICY_P2_SYMBOLIC_OVERRIDE),
        ):
            _, int_flg = apply_neuro_symbolic_stack(t_acc, t_flg, r_acc, r_flg, c_acc, c_flg, policy=pol)
            systems.append((pol_label, regime, dict(zip(cids, int_flg.tolist()))))

    set_slices: list[tuple[str, pd.DataFrame]] = [
        ("A_dev", cdf[cdf["set"] == "A"]),
        ("B_test_random", cdf[cdf["set"] == "B"]),
        ("A_plus_B", cdf),
    ]

    category_filters: list[tuple[str, Any]] = [
        ("REFUTED", lambda d: d["category"] == "REFUTED"),
        ("ROLE_CONFLICT", lambda d: d["category"] == "ROLE_CONFLICT"),
        ("NOT_REFUTABLE", lambda d: d["category"] == "NOT_REFUTABLE"),
        ("ALL_REFUTABLE", lambda d: d["category"].isin(["REFUTED", "ROLE_CONFLICT"])),
        ("ALL_FALSE", lambda d: pd.Series(True, index=d.index)),
    ]

    rows: list[dict[str, Any]] = []
    for sys_id, regime, flg_map in systems:
        for set_name, sdf in set_slices:
            for cat_name, mask_fn in category_filters:
                sub = sdf[mask_fn(sdf)]
                n_items = len(sub)
                n_flagged = sum(1 for cid in sub["claim_id"] if flg_map.get(str(cid), False))
                if n_items > 0:
                    rec, ci_lo, ci_hi = wilson_ci(n_flagged, n_items)
                else:
                    rec, ci_lo, ci_hi = 0.0, 0.0, 0.0
                rows.append(
                    {
                        "system_id": sys_id,
                        "evidence_regime": regime,
                        "ceiling_set": set_name,
                        "category": cat_name,
                        "n_items": int(n_items),
                        "n_flagged": int(n_flagged),
                        "recall": round(float(rec), 6),
                        "recall_ci_low": round(float(ci_lo), 6),
                        "recall_ci_high": round(float(ci_hi), 6),
                    }
                )

    return pd.DataFrame(rows, columns=list(REFUTABLE_CEILING_AUDIT_COLUMNS))


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Phase 4C Neuro-Symbolic Role-Consistency Verifier (Task 6) and Refutable Ceiling Audit."
    )
    parser.add_argument("--config", type=Path, default=None, help="Optional config/paths.yaml override.")
    parser.add_argument(
        "--skip-neural",
        action="store_true",
        help="Run rule-parser-only ablations offline without loading neural cache.",
    )
    args = parser.parse_args(argv)

    t_start = time.perf_counter()
    bench = load_benchmark(config_path=args.config)
    kb = load_role_kb(config_path=args.config)
    db_names = DrugBankNames(resolve_path("raw", "drugbank_vocab_csv", args.config))
    exam_packs = load_or_build_adversarial_exam_packs(config_path=args.config)

    bench_inputs, exam_inputs = collect_benchmark_and_exam_inputs(bench, exam_packs, db_names)
    all_inputs = bench_inputs + exam_inputs

    # Step 1: Parse all 585 claims across rule, cached neural ($0.00!), and hybrid
    print(f"[Phase 4C] Parsing {len(all_inputs)} claims with deterministic rule_parser...")
    rule_frames: dict[str, ParsedClaimFrame] = {
        c.claim_id: parse_claim_rule(c, role_kb=kb, db_names=db_names) for c in all_inputs
    }

    neural_frames: dict[str, ParsedClaimFrame] = {}
    hybrid_frames: dict[str, ParsedClaimFrame] = {}
    if not args.skip_neural:
        cache_path = resolve_path("v2_caches", "phase4_claim_frames_cache_jsonl", args.config)
        frame_cache = ClaimFrameCache(cache_path)
        est = estimate_neural_parse_cost(all_inputs, cache=frame_cache)
        if est.n_to_call > 0:
            raise RuntimeError(
                f"Phase 4C requires $0.00 API spend reusing Phase 4B's cache, but {est.n_to_call} "
                f"claims are missing from {cache_path}! Run scripts/v2/run_compositional_verifier.py first."
            )
        print(
            f"[Phase 4C] Reusing {est.n_cached}/{est.n_total} cached neural frames "
            f"($0.00 additional API spend)."
        )
        n_list, _ = parse_claims_neural(
            all_inputs,
            frame_cache,
            role_kb=kb,
            db_names=db_names,
            estimate_only=False,
            max_spend_usd=0.0,
            max_workers=1,
        )
        for nf in n_list:
            neural_frames[nf.claim_id] = nf
            hybrid_frames[nf.claim_id] = merge_hybrid_frame(rule_frames[nf.claim_id], nf)

    frames_by_mode: dict[str, dict[str, ParsedClaimFrame]] = {"rule": rule_frames}
    if not args.skip_neural:
        frames_by_mode["neural"] = neural_frames
        frames_by_mode["hybrid"] = hybrid_frames

    # Step 2: Run full Task 6 ablation matrix over all 585 claims
    configs = build_ablation_configs(include_neural=not args.skip_neural)
    print(f"[Phase 4C] Running {len(configs)} role-consistency configurations over {len(all_inputs)} claims...")

    all_cids = [c.claim_id for c in all_inputs]
    all_texts = [c.claim_text for c in all_inputs]
    verdicts_by_cfg: dict[str, dict[str, RoleConsistencyVerdict]] = {}

    for cfg in configs:
        fmap = frames_by_mode[cfg.parser_mode]
        ordered_frames = [fmap[cid] for cid in all_cids]
        v_list = verify_role_consistency_batch(
            ordered_frames,
            kb,
            cfg,
            claim_texts=all_texts,
        )
        verdicts_by_cfg[cfg.config_id] = {v.claim_id: v for v in v_list}

    # Step 3: Strict Dev-only operating point selection (hard anti-leakage guard!)
    enforce_dev_anti_leakage(bench)
    dev_selected_cfg = select_best_config_on_train(
        configs,
        bench.dev,
        verdicts_by_cfg,
        weight_col="native_weight",
    )
    print(f"[Phase 4C] Dev-selected operating configuration: {dev_selected_cfg.config_id}")

    # Step 4: Evaluate all configs across dev, test_random, test_weighted, test_full, cv_5fold
    eval_slices: list[tuple[str, pd.DataFrame, str | None]] = [
        ("dev", bench.dev, "native_weight"),
        ("test_random", bench.test_random, None),
        ("test_weighted", bench.test_weighted, "combined_test_weight"),
        ("test_full", bench.test_full, None),
    ]

    eval_rows: list[dict[str, Any]] = []
    for cfg in configs:
        is_sel = cfg.config_id == dev_selected_cfg.config_id
        vmap = verdicts_by_cfg[cfg.config_id]
        for split_name, split_df, wcol in eval_slices:
            eval_rows.append(
                _eval_row_for_slice(
                    cfg,
                    split_df,
                    vmap,
                    eval_split=split_name,
                    weight_col=wcol,
                    is_dev_selected=is_sel,
                )
            )
        eval_rows.append(_eval_cv_5fold_fixed_config(bench, cfg, vmap, is_dev_selected=is_sel))

    cv_reselected_row, fold_chosen = _eval_cv_5fold_fold_reselected(bench, configs, verdicts_by_cfg)
    eval_rows.append(cv_reselected_row)
    print(f"[Phase 4C] 5-Fold CV fold-reselected configs: {fold_chosen}")

    eval_df = pd.DataFrame(eval_rows, columns=list(ROLE_CONSISTENCY_EVAL_COLUMNS))
    eval_path = resolve_path("v2_results", "role_consistency_eval_csv", args.config)
    eval_path.parent.mkdir(parents=True, exist_ok=True)
    eval_df.to_csv(eval_path, index=False)

    # Step 5: Export per-claim predictions across all configs (459 benchmark + 126 exam)
    bench_meta = [
        (
            str(r.claim_id),
            str(r.split),
            str(r.super_split),
            str(r.claim_type),
            str(r.label),
        )
        for r in bench.all_claims.itertuples(index=False)
    ]
    exam_meta = [
        (
            str(p.item_id),
            "adversarial_exam",
            "exam",
            str(p.perturbation_kind),
            "FALSE",
        )
        for p in exam_packs
    ]

    pred_rows: list[dict[str, Any]] = []
    for cfg in configs:
        fmap = frames_by_mode[cfg.parser_mode]
        vmap = verdicts_by_cfg[cfg.config_id]
        for cid, sp, ssp, ctype, lbl in bench_meta + exam_meta:
            f = fmap[cid]
            v = vmap[cid]
            if v.verdict in (VERDICT_CONTRADICTED, VERDICT_SUPPORTED):
                if not v.kb_provenance_ids or not v.kb_provenance_summary:
                    raise AssertionError(
                        f"Missing symbolic KB provenance on {cfg.config_id} / {cid} ({v.verdict})"
                    )
            pred_rows.append(
                {
                    "config_id": cfg.config_id,
                    "claim_id": cid,
                    "split": sp,
                    "super_split": ssp,
                    "claim_type": ctype,
                    "label": lbl,
                    "parser_mode": cfg.parser_mode,
                    "drug_id": f.drug_id,
                    "claimed_role": f.claimed_role,
                    "target_canonical": f.target_canonical,
                    "potency": f.potency,
                    "exclusivity": bool(f.exclusivity),
                    "verdict": v.verdict,
                    "accepted": bool(v.accepted),
                    "flagged": bool(v.flagged),
                    "rule_id": v.rule_id,
                    "dual_role_guarded": bool(v.dual_role_guarded),
                    "kb_provenance_ids": v.kb_provenance_ids,
                    "kb_provenance_summary": v.kb_provenance_summary,
                    "latency_sec": round(v.latency_sec, 6),
                    "cost_usd": round(v.cost_usd, 6),
                }
            )

    pred_df = pd.DataFrame(pred_rows, columns=list(ROLE_CONSISTENCY_PREDICTIONS_COLUMNS))
    pred_path = resolve_path("v2_results", "role_consistency_predictions_csv", args.config)
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(pred_path, index=False)

    # Step 6: Refutable Ceiling Audit (strictly AFTER freezing Dev-selected config!)
    ceiling_path = resolve_path("benchmark", "refutable_ceiling_labels_csv", args.config)
    ceiling_df = pd.read_csv(ceiling_path)

    comp_eval_df = pd.read_csv(resolve_path("v2_results", "compositional_eval_csv", args.config))
    comp_sel_ids = comp_eval_df.loc[comp_eval_df["is_dev_selected"] == True, "config_id"].unique()
    comp_config_id = str(comp_sel_ids[0]) if len(comp_sel_ids) else ""
    comp_pred_df = pd.read_csv(resolve_path("v2_results", "compositional_predictions_csv", args.config))
    comp_sel_preds = comp_pred_df[comp_pred_df["config_id"] == comp_config_id]
    comp_pred_map = {
        str(r.claim_id): (bool(r.accepted), bool(r.flagged))
        for r in comp_sel_preds.itertuples(index=False)
    }

    p2_pred_df = pd.read_csv(resolve_path("v2_results", "pubmed_vs_curated_predictions_csv", args.config))
    audit_df = build_refutable_ceiling_audit(
        ceiling_df,
        role_vmap=verdicts_by_cfg[dev_selected_cfg.config_id],
        comp_pred_map=comp_pred_map,
        p2_pred_df=p2_pred_df,
        role_config_id=dev_selected_cfg.config_id,
        comp_config_id=comp_config_id,
    )
    audit_path = resolve_path("v2_results", "refutable_ceiling_phase4_audit_csv", args.config)
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_df.to_csv(audit_path, index=False)

    # Step 7: Validate zero NaNs in primary metrics across eval & ceiling audit CSVs
    primary_cols = [
        "coverage",
        "false_sensitivity",
        "false_flag_rate",
        "sec_per_claim",
        "cost_usd_per_1k",
    ]
    nan_counts = {col: int(eval_df[col].isna().sum()) for col in primary_cols}
    if any(v > 0 for v in nan_counts.values()):
        raise AssertionError(f"Primary metric NaNs in role_consistency_eval.csv: {nan_counts}")
    audit_nans = int(audit_df[["n_items", "n_flagged", "recall", "recall_ci_low", "recall_ci_high"]].isna().sum().sum())
    if audit_nans > 0:
        raise AssertionError(f"NaNs found in refutable_ceiling_phase4_audit.csv: {audit_nans}")

    # Step 8: Adversarial Exam Summary for Dev-Selected Config
    sel_vmap = verdicts_by_cfg[dev_selected_cfg.config_id]
    exam_metrics = evaluate_adversarial_exam(
        exam_packs,
        [sel_vmap[p.item_id].accepted for p in exam_packs],
        [sel_vmap[p.item_id].flagged for p in exam_packs],
        comparator_id=dev_selected_cfg.config_id,
        model_name="role_consistency_verifier",
        threshold_or_rule=f"{dev_selected_cfg.rule_set}|{dev_selected_cfg.r2_mode}",
        latencies=[sel_vmap[p.item_id].latency_sec for p in exam_packs],
        costs=[sel_vmap[p.item_id].cost_usd for p in exam_packs],
    )

    elapsed = time.perf_counter() - t_start
    print()
    print(f"[Phase 4C] Completed in {elapsed:.2f}s ($0.00 new API spend).")
    print(f"  Eval CSV  : {eval_path} ({len(eval_df)} rows)")
    print(f"  Pred CSV  : {pred_path} ({len(pred_df)} rows)")
    print(f"  Audit CSV : {audit_path} ({len(audit_df)} rows)")
    print()
    sel_view = eval_df[eval_df["config_id"] == dev_selected_cfg.config_id][
        [
            "eval_split",
            "n_claims",
            "n_accepted",
            "n_flagged",
            "false_flagged_raw",
            "true_flagged_raw",
            "coverage",
            "precision",
            "false_sensitivity",
            "false_sensitivity_raw",
            "false_flag_rate",
            "contradiction_precision",
            "n_r1_pk_polarity",
            "n_r1_pd_polarity",
            "n_r2_potency",
            "n_r3a_non_sub_perp",
            "n_r3b_diff_primary_cyp",
            "n_r4_support",
            "n_dual_role_guarded",
        ]
    ]
    print(f"[Phase 4C] Dev-Selected Config Summary ({dev_selected_cfg.config_id}):")
    print(sel_view.to_string(index=False))
    print()
    print(
        "[Phase 4C] Adversarial Exam (126 falsified items) for Dev-Selected Config: "
        f"FAR={exam_metrics['false_accept_rate']:.4f} ({exam_metrics['n_false_accepted']}/126), "
        f"Catch={exam_metrics['contradiction_catch_rate']:.4f} ({exam_metrics['n_contradicted']}/126)"
    )
    print()
    print("[Phase 4C] Refutable Ceiling Audit (ALL_REFUTABLE & ROLE_CONFLICT):")
    audit_view = audit_df[audit_df["category"].isin(["ROLE_CONFLICT", "ALL_REFUTABLE", "ALL_FALSE"])]
    print(audit_view.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
