"""Sub-Phase 4B CLI — Compositional Mechanistic Verifier (Task 5) runner & ablations.

Populates the cached neural claim-frame parse table (`phase4_claim_frames_cache.jsonl`,
`gpt-4o-mini`, `--estimate-only` gated with hard `$0.15` spend cap), runs the full Task 5
ablation suite across KB tiers (`fda_only` -> `full_kb_plus_ddinter_4c` with Leave-Pair-Out),
rule families (`pk_only` vs `pk_plus_pd`), parser modes (`rule`, `neural`, `hybrid`), modality
enforcement (`weakest_modality`, `unconstrained`, `clinical_only`), and conflict promotion
(`conflict_flag_only`, `conflict_as_contradicted`, `clinical_conflict_only`).

Selects the single frozen operating configuration strictly on `bench.dev` (enforcing
`bench.assert_no_test_drug_leakage()`), runs fold-isolated 5-fold drug-disjoint CV (`n = 429`),
evaluates the `126`-item adversarial exam, and writes:
  - `results/v2/compositional_eval.csv`
  - `results/v2/compositional_predictions.csv`

Usage (PowerShell 5.1):
  .venv\\Scripts\\python.exe scripts/v2/run_compositional_verifier.py --estimate-only
  .venv\\Scripts\\python.exe scripts/v2/run_compositional_verifier.py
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
from src.v2.benchmark import UnifiedBenchmark, evaluate_predictions, load_benchmark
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
from src.v2.compositional_verifier import (
    COMPOSITIONAL_EVAL_COLUMNS,
    COMPOSITIONAL_PREDICTIONS_COLUMNS,
    CONFLICT_AS_CONTRADICTED,
    CONFLICT_CLINICAL_ONLY,
    CONFLICT_FLAG_ONLY,
    MODALITY_CLINICAL_ONLY,
    MODALITY_CLINICAL_PERP,
    MODALITY_UNCONSTRAINED,
    MODALITY_WEAKEST,
    MODALITY_WEAKEST_RANKED_PERP,
    RULE_FAMILY_PK_ONLY,
    RULE_FAMILY_PK_PLUS_PD,
    RULE_FAMILY_PK_PLUS_PD_AXIS,
    RULE_FAMILY_PK_PLUS_PD_AXIS_C4,
    VERDICT_COMPOSED_CONFLICT,
    VERDICT_COMPOSED_SUPPORT,
    CompositionalConfig,
    CompositionalVerdict,
    summarize_compositional_counts,
    verify_compositional_batch,
)
from src.v2.paths import resolve_path
from src.v2.pd_axis_kb import ClinicalPDAxisKB
from src.v2.role_kb import UnifiedRoleKB, load_role_kb


# ---------------------------------------------------------------------------
# Claim Collection & Ablation Grid Construction
# ---------------------------------------------------------------------------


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


def build_ablation_configs(include_neural: bool = True) -> list[CompositionalConfig]:
    """Construct the clean Phase 4B ablation matrix covering all 5 axes in §2 4B.3."""
    configs: list[CompositionalConfig] = []
    seen: set[str] = set()

    def _add(**kwargs: Any) -> None:
        cfg = CompositionalConfig.from_preset(**kwargs)
        if not include_neural and cfg.parser_mode != "rule":
            return
        if cfg.config_id not in seen:
            seen.add(cfg.config_id)
            configs.append(cfg)

    default_parser = "hybrid" if include_neural else "rule"

    # Axis 1: Full KB tier progression (all 6 tiers, pk_plus_pd, weakest_modality, conflict_flag_only)
    for tier_name in (
        "fda_only",
        "fda_flockhart",
        "fda_flockhart_chembl",
        "curated_structured_all",
        "full_kb_plus_profile_4b",
        "full_kb_plus_ddinter_4c",
    ):
        _add(
            kb_tier_name=tier_name,
            rule_family=RULE_FAMILY_PK_PLUS_PD,
            parser_mode=default_parser,
            modality_mode=MODALITY_WEAKEST,
            conflict_mode=CONFLICT_FLAG_ONLY,
        )

    # Axis 2: Rule family ablation (pk_only vs pk_plus_pd)
    for tier_name in ("fda_flockhart_chembl", "curated_structured_all", "full_kb_plus_ddinter_4c"):
        _add(
            kb_tier_name=tier_name,
            rule_family=RULE_FAMILY_PK_ONLY,
            parser_mode=default_parser,
            modality_mode=MODALITY_WEAKEST,
            conflict_mode=CONFLICT_FLAG_ONLY,
        )

    # Axis 3: Parser mode ablation (rule vs neural vs hybrid)
    for tier_name in ("curated_structured_all", "full_kb_plus_ddinter_4c"):
        for pmode in ("rule", "neural", "hybrid"):
            _add(
                kb_tier_name=tier_name,
                rule_family=RULE_FAMILY_PK_PLUS_PD,
                parser_mode=pmode,
                modality_mode=MODALITY_WEAKEST,
                conflict_mode=CONFLICT_FLAG_ONLY,
            )

    # Axis 4: Modality & perpetrator-grade enforcement ablation
    for tier_name in ("curated_structured_all", "full_kb_plus_ddinter_4c"):
        for mmode in (
            MODALITY_WEAKEST_RANKED_PERP,
            MODALITY_CLINICAL_PERP,
            MODALITY_UNCONSTRAINED,
            MODALITY_CLINICAL_ONLY,
        ):
            _add(
                kb_tier_name=tier_name,
                rule_family=RULE_FAMILY_PK_PLUS_PD,
                parser_mode=default_parser,
                modality_mode=mmode,
                conflict_mode=CONFLICT_FLAG_ONLY,
            )

    # Axis 5: Conflict promotion ablation (across both general and ranked-perpetrator gates)
    for tier_name in ("curated_structured_all", "full_kb_plus_ddinter_4c"):
        for mmode in (MODALITY_WEAKEST, MODALITY_WEAKEST_RANKED_PERP, MODALITY_CLINICAL_PERP):
            for cmode in (CONFLICT_AS_CONTRADICTED, CONFLICT_CLINICAL_ONLY):
                _add(
                    kb_tier_name=tier_name,
                    rule_family=RULE_FAMILY_PK_PLUS_PD,
                    parser_mode=default_parser,
                    modality_mode=mmode,
                    conflict_mode=cmode,
                )

    # Axis 6 (Phase 4B+): Convergent Clinical-Axis PD (C3_PD_AXIS), Causal Role-Reversal (C4),
    # Directionless PK entailment (alters), and Clinical Potency Dominance (strong > weak)
    for tier_name in ("curated_structured_all", "full_kb_plus_ddinter_4c"):
        # Stepwise 4B+ component ablation under the ranked-perpetrator gate
        _add(
            kb_tier_name=tier_name,
            rule_family=RULE_FAMILY_PK_PLUS_PD_AXIS,
            parser_mode=default_parser,
            modality_mode=MODALITY_WEAKEST_RANKED_PERP,
            conflict_mode=CONFLICT_AS_CONTRADICTED,
        )
        _add(
            kb_tier_name=tier_name,
            rule_family=RULE_FAMILY_PK_PLUS_PD_AXIS,
            parser_mode=default_parser,
            modality_mode=MODALITY_WEAKEST_RANKED_PERP,
            conflict_mode=CONFLICT_AS_CONTRADICTED,
            enable_directionless_pk=True,
        )
        _add(
            kb_tier_name=tier_name,
            rule_family=RULE_FAMILY_PK_PLUS_PD_AXIS,
            parser_mode=default_parser,
            modality_mode=MODALITY_WEAKEST_RANKED_PERP,
            conflict_mode=CONFLICT_AS_CONTRADICTED,
            enable_directionless_pk=True,
            enable_potency_dominance=True,
        )
        for cmode in (CONFLICT_FLAG_ONLY, CONFLICT_AS_CONTRADICTED, CONFLICT_CLINICAL_ONLY):
            _add(
                kb_tier_name=tier_name,
                rule_family=RULE_FAMILY_PK_PLUS_PD_AXIS_C4,
                parser_mode=default_parser,
                modality_mode=MODALITY_WEAKEST_RANKED_PERP,
                conflict_mode=cmode,
                enable_directionless_pk=True,
                enable_potency_dominance=True,
            )

    # Parser ablation on full 4B+ stack (rule vs neural vs hybrid)
    for pmode in ("rule", "neural", "hybrid"):
        _add(
            kb_tier_name="curated_structured_all",
            rule_family=RULE_FAMILY_PK_PLUS_PD_AXIS_C4,
            parser_mode=pmode,
            modality_mode=MODALITY_WEAKEST_RANKED_PERP,
            conflict_mode=CONFLICT_AS_CONTRADICTED,
            enable_directionless_pk=True,
            enable_potency_dominance=True,
        )

    return configs


# ---------------------------------------------------------------------------
# Strict Anti-Leakage Dev-Only Operating Point Selection
# ---------------------------------------------------------------------------

_TIER_CLEANLINESS_RANK: dict[str, int] = {
    "fda_only": 1,
    "fda_flockhart": 2,
    "fda_flockhart_chembl": 3,
    "curated_structured_all": 4,
    "full_kb_plus_profile_4b": 5,
    "full_kb_plus_ddinter_4c": 6,
}


def select_best_config_on_train(
    configs: Sequence[CompositionalConfig],
    train_df: pd.DataFrame,
    verdicts_by_cfg: dict[str, dict[str, CompositionalVerdict]],
    *,
    weight_col: str | None = "native_weight",
) -> CompositionalConfig:
    """Deterministically select the single best operating config strictly on `train_df`.

    Rules:
      - Enforces weakest-modality soundness (excludes `unconstrained` ablation from selection).
      - Conflict promotion (`conflict_as_contradicted` / `clinical_conflict_only`) is eligible
        ONLY if `false_flag_rate <= 0.025`, `false_flagged_raw >= 1`, and
        `contradiction_precision >= 0.80` on `train_df`.
      - Among precision-safe configs (`precision >= 0.95` preferred, else `>= 0.90`), maximizes
        `(coverage_pair_interaction, precision, coverage, false_sensitivity)`, breaking ties
        in favor of cleaner structured tiers, `pk_plus_pd`, and `hybrid`.
    """
    claim_ids = [str(c) for c in train_df["claim_id"].tolist()]
    labels = train_df["label"].to_numpy()
    is_decided = (labels == "TRUE") | (labels == "FALSE")
    candidates: list[tuple[CompositionalConfig, dict[str, Any], float]] = []

    for cfg in configs:
        if cfg.modality_mode == MODALITY_UNCONSTRAINED:
            continue
        vmap = verdicts_by_cfg[cfg.config_id]
        acc = np.array([vmap[cid].accepted for cid in claim_ids], dtype=bool)
        flg = np.array([vmap[cid].flagged for cid in claim_ids], dtype=bool)
        m = evaluate_predictions(train_df, acc, flg, weight_col=weight_col)

        # Gate conflict promotion strictly on train precision & FFR <= 2.5%
        if cfg.conflict_mode != CONFLICT_FLAG_ONLY:
            ffr = float(m["false_flag_rate"] or 0.0)
            c_prec = m["contradiction_precision"]
            if ffr > 0.025 or int(m["false_flagged_raw"]) < 1 or c_prec is None or float(c_prec) < 0.80:
                continue

        n_acc_dec = int((acc & is_decided).sum())
        raw_prec = (
            float((n_acc_dec - int(m["false_accepted_raw"])) / n_acc_dec) if n_acc_dec > 0 else 0.0
        )
        candidates.append((cfg, m, raw_prec))

    if not candidates:
        return configs[0]

    def _prec_ok(m: dict[str, Any], raw_prec: float, w_floor: float, raw_floor: float) -> bool:
        if int(m["n_accepted"]) == 0 or m["precision"] is None:
            return False
        return float(m["precision"]) >= w_floor and raw_prec >= raw_floor

    pool = [item for item in candidates if _prec_ok(item[1], item[2], 0.95, 0.90)]
    if not pool:
        pool = [item for item in candidates if _prec_ok(item[1], item[2], 0.90, 0.85)]
    if not pool:
        pool = candidates

    _rf_rank = {
        RULE_FAMILY_PK_ONLY: 0,
        RULE_FAMILY_PK_PLUS_PD: 1,
        RULE_FAMILY_PK_PLUS_PD_AXIS: 2,
        RULE_FAMILY_PK_PLUS_PD_AXIS_C4: 3,
    }

    def _score_key(item: tuple[CompositionalConfig, dict[str, Any], float]) -> tuple[Any, ...]:
        cfg, m, raw_prec = item
        pair_cov = float(m["coverage_pair_interaction"] or 0.0)
        overall_cov = float(m["coverage"] or 0.0)
        prec = float(m["precision"] or 0.0)
        fsens = float(m["false_sensitivity"] or 0.0)
        ffr = float(m["false_flag_rate"] or 0.0)
        return (
            round(pair_cov, 6),
            round(fsens, 6),
            round(raw_prec, 6),
            round(prec, 6),
            round(overall_cov, 6),
            -round(ffr, 6),
            -_TIER_CLEANLINESS_RANK.get(cfg.kb_tier_name, 99),
            _rf_rank.get(cfg.rule_family, 0),
            1 if cfg.parser_mode == "hybrid" else 0,
        )

    best_cfg, _, _ = max(pool, key=_score_key)
    return best_cfg


# ---------------------------------------------------------------------------
# Evaluation Helpers (Slices + 5-Fold Drug-Disjoint CV)
# ---------------------------------------------------------------------------


def _eval_row_for_slice(
    cfg: CompositionalConfig,
    df: pd.DataFrame,
    vmap: dict[str, CompositionalVerdict],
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
    diag = summarize_compositional_counts(verdicts)
    n = max(len(verdicts), 1)
    sec_per_claim = float(np.mean([v.latency_sec for v in verdicts])) if verdicts else 0.0
    cost_usd_per_1k = float(1000.0 * sum(v.cost_usd for v in verdicts) / n)

    return {
        "experiment": "phase4_compositional",
        "config_id": cfg.config_id,
        "kb_tiers": cfg.kb_tier_name,
        "rule_family": cfg.rule_family,
        "parser_mode": cfg.parser_mode,
        "modality_mode": cfg.modality_mode,
        "conflict_mode": cfg.conflict_mode,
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
    cfg: CompositionalConfig,
    vmap: dict[str, CompositionalVerdict],
    *,
    is_dev_selected: bool,
) -> dict[str, Any]:
    """Evaluate a fixed config across the 5 strictly drug-disjoint CV folds (n=429)."""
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
    configs: Sequence[CompositionalConfig],
    verdicts_by_cfg: dict[str, dict[str, CompositionalVerdict]],
) -> tuple[dict[str, Any], list[str]]:
    """Run strictly fold-isolated 5-fold CV re-selecting the operating config inside each fold."""
    folds = bench.cv_folds(n_folds=5)
    oof_dfs: list[pd.DataFrame] = []
    oof_verdicts: dict[str, CompositionalVerdict] = {}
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
    placeholder_cfg = CompositionalConfig(
        config_id="cv_5fold_fold_reselected",
        kb_tier_name="fold_reselected",
        kb_tiers=(),
        rule_family=RULE_FAMILY_PK_PLUS_PD,
        parser_mode="hybrid",
        modality_mode=MODALITY_WEAKEST,
        conflict_mode=CONFLICT_FLAG_ONLY,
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
# Main Runner
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Phase 4B Compositional Mechanistic Verifier (Task 5) and ablations."
    )
    parser.add_argument("--config", type=Path, default=None, help="Optional config/paths.yaml override.")
    parser.add_argument(
        "--estimate-only",
        action="store_true",
        help="Dry-run preview of neural claim-frame parsing spend (ZERO OpenAI calls).",
    )
    parser.add_argument(
        "--max-spend",
        type=float,
        default=0.15,
        help="Hard OpenAI spend cap in USD before aborting (default: $0.15).",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=8,
        help="ThreadPool workers for OpenAI gpt-4o-mini calls (default: 8).",
    )
    parser.add_argument(
        "--skip-neural",
        action="store_true",
        help="Run rule-parser-only ablations offline without calling OpenAI (debugging only).",
    )
    args = parser.parse_args(argv)

    t_start = time.perf_counter()
    bench = load_benchmark(config_path=args.config)
    kb = load_role_kb(config_path=args.config)
    pd_axis_kb = ClinicalPDAxisKB.load_default(config_path=args.config)
    db_names = DrugBankNames(resolve_path("raw", "drugbank_vocab_csv", args.config))
    exam_packs = load_or_build_adversarial_exam_packs(config_path=args.config)

    bench_inputs, exam_inputs = collect_benchmark_and_exam_inputs(bench, exam_packs, db_names)
    all_inputs = bench_inputs + exam_inputs

    cache_path = resolve_path("v2_caches", "phase4_claim_frames_cache_jsonl", args.config)
    frame_cache = ClaimFrameCache(cache_path)
    est = estimate_neural_parse_cost(all_inputs, cache=frame_cache)

    print("[Phase 4B] Neural Claim-Frame Cache Preview:")
    print(f"  Cache path        : {cache_path}")
    print(f"  Model             : {est.model}")
    print(f"  Total claims      : {est.n_total} (459 benchmark + 126 adversarial exam)")
    print(f"  Already cached    : {est.n_cached}")
    print(f"  Calls needed      : {est.n_to_call}")
    print(f"  Est. input tokens : {est.est_input_tokens:,}")
    print(f"  Est. output tokens: {est.est_output_tokens:,}")
    print(f"  Est. OpenAI spend : ${est.est_cost_usd:.4f} (hard cap: ${args.max_spend:.2f})")

    if args.estimate_only:
        if est.est_cost_usd > args.max_spend:
            raise AssertionError(
                f"Projected spend ${est.est_cost_usd:.4f} exceeds hard cap ${args.max_spend:.2f}!"
            )
        print("[Phase 4B] --estimate-only complete (ZERO API calls made).")
        return 0

    # Step 1: Parse all 585 claims across rule, neural (cached), and hybrid parsers
    print(f"[Phase 4B] Parsing {len(all_inputs)} claims with deterministic rule_parser...")
    rule_frames: dict[str, ParsedClaimFrame] = {
        c.claim_id: parse_claim_rule(c, role_kb=kb, db_names=db_names) for c in all_inputs
    }

    neural_frames: dict[str, ParsedClaimFrame] = {}
    hybrid_frames: dict[str, ParsedClaimFrame] = {}
    if not args.skip_neural:
        print(
            f"[Phase 4B] Populating/reusing neural claim-frame cache "
            f"(to_call={est.n_to_call}, cached={est.n_cached})..."
        )
        n_list, _ = parse_claims_neural(
            all_inputs,
            frame_cache,
            role_kb=kb,
            db_names=db_names,
            estimate_only=False,
            max_spend_usd=args.max_spend,
            max_workers=args.max_workers,
        )
        failed_ids = [f.claim_id for f in n_list if f.parse_notes == "neural_parse_failed"]
        if failed_ids:
            raise RuntimeError(
                f"Neural claim-frame parser failed on {len(failed_ids)} claims (sample: {failed_ids[:5]})"
            )

        # Verify cache completeness across all 585 claims and log exact spend
        total_actual_spend = 0.0
        missing_cache = 0
        for c in all_inputs:
            rec = frame_cache.get(make_frame_cache_key(c.claim_id, c.claim_text))
            if rec is None:
                missing_cache += 1
            else:
                total_actual_spend += rec.cost_usd
        if missing_cache > 0:
            raise AssertionError(f"Expected 585/585 cached neural frames, missing {missing_cache}")

        print(
            f"[Phase 4B] Neural frame cache verified: {len(all_inputs)}/{len(all_inputs)} valid "
            f"(0 failures; total logged spend = ${total_actual_spend:.4f} <= ${args.max_spend:.2f})."
        )
        if total_actual_spend > args.max_spend:
            raise AssertionError(
                f"Actual spend ${total_actual_spend:.4f} exceeded hard cap ${args.max_spend:.2f}!"
            )

        for nf in n_list:
            neural_frames[nf.claim_id] = nf
            hybrid_frames[nf.claim_id] = merge_hybrid_frame(rule_frames[nf.claim_id], nf)

    frames_by_mode: dict[str, dict[str, ParsedClaimFrame]] = {"rule": rule_frames}
    if not args.skip_neural:
        frames_by_mode["neural"] = neural_frames
        frames_by_mode["hybrid"] = hybrid_frames

    # Step 2: Run full ablation suite over all 459 benchmark + 126 exam claims
    configs = build_ablation_configs(include_neural=not args.skip_neural)
    print(f"[Phase 4B] Running {len(configs)} compositional verifier configurations over {len(all_inputs)} claims...")

    all_cids = [c.claim_id for c in all_inputs]
    all_texts = [c.claim_text for c in all_inputs]
    verdicts_by_cfg: dict[str, dict[str, CompositionalVerdict]] = {}

    for cfg in configs:
        fmap = frames_by_mode[cfg.parser_mode]
        ordered_frames = [fmap[cid] for cid in all_cids]
        v_list = verify_compositional_batch(
            ordered_frames,
            kb,
            cfg,
            claim_texts=all_texts,
            pd_axis_kb=pd_axis_kb,
        )
        verdicts_by_cfg[cfg.config_id] = {v.claim_id: v for v in v_list}

    # Step 3: Strict Dev-only selection (enforce anti-leakage guard!)
    dev_drug_ids = set(bench.dev["drug_a_id"].dropna().astype(str)) | set(
        bench.dev["drug_b_id"].dropna().astype(str)
    )
    dev_drug_ids.discard("")
    bench.assert_no_test_drug_leakage(dev_drug_ids)

    dev_selected_cfg = select_best_config_on_train(
        configs,
        bench.dev,
        verdicts_by_cfg,
        weight_col="native_weight",
    )
    print(f"[Phase 4B] Dev-selected operating configuration: {dev_selected_cfg.config_id}")

    # Step 4: Evaluate every config across dev, test_random, test_weighted, test_full, cv_5fold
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

    # Add strict fold-isolated re-selected 5-fold CV row
    cv_reselected_row, fold_chosen = _eval_cv_5fold_fold_reselected(bench, configs, verdicts_by_cfg)
    eval_rows.append(cv_reselected_row)
    print(f"[Phase 4B] 5-Fold CV fold-reselected configs: {fold_chosen}")

    eval_df = pd.DataFrame(eval_rows, columns=list(COMPOSITIONAL_EVAL_COLUMNS))
    eval_path = resolve_path("v2_results", "compositional_eval_csv", args.config)
    eval_path.parent.mkdir(parents=True, exist_ok=True)
    eval_df.to_csv(eval_path, index=False)

    # Step 5: Export per-claim predictions (459 benchmark + 126 exam across all configs)
    pred_rows: list[dict[str, Any]] = []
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

    for cfg in configs:
        fmap = frames_by_mode[cfg.parser_mode]
        vmap = verdicts_by_cfg[cfg.config_id]
        for cid, sp, ssp, ctype, lbl in bench_meta + exam_meta:
            f = fmap[cid]
            v = vmap[cid]
            # Provenance invariant check on every COMPOSED_SUPPORT / COMPOSED_CONFLICT row
            if v.verdict in (VERDICT_COMPOSED_SUPPORT, VERDICT_COMPOSED_CONFLICT):
                if not v.premise_1_source or not v.premise_2_source:
                    raise AssertionError(
                        f"Missing two-premise provenance on {cfg.config_id} / {cid} ({v.verdict})"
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
                    "frame_kind": f.frame_kind,
                    "verdict": v.verdict,
                    "accepted": bool(v.accepted),
                    "flagged": bool(v.flagged),
                    "rule_id": v.rule_id,
                    "shared_target": v.shared_target,
                    "chain_modality": v.chain_modality,
                    "flags": v.flags_str,
                    "premise_1_source": v.premise_1_source,
                    "premise_1_text": v.premise_1_text,
                    "premise_2_source": v.premise_2_source,
                    "premise_2_text": v.premise_2_text,
                    "latency_sec": round(v.latency_sec, 6),
                    "cost_usd": round(v.cost_usd, 6),
                }
            )

    pred_df = pd.DataFrame(pred_rows, columns=list(COMPOSITIONAL_PREDICTIONS_COLUMNS))
    pred_path = resolve_path("v2_results", "compositional_predictions_csv", args.config)
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(pred_path, index=False)

    # Step 6: Validate zero NaNs in primary metrics and summarize Dev-selected + Adversarial Exam
    primary_cols = [
        "coverage",
        "coverage_pair_interaction",
        "false_sensitivity",
        "false_flag_rate",
        "sec_per_claim",
        "cost_usd_per_1k",
    ]
    nan_counts = {col: int(eval_df[col].isna().sum()) for col in primary_cols}
    if any(v > 0 for v in nan_counts.values()):
        raise AssertionError(f"Primary metric NaNs found in compositional_eval.csv: {nan_counts}")

    # Adversarial exam summary for Dev-selected config
    sel_vmap = verdicts_by_cfg[dev_selected_cfg.config_id]
    exam_acc = [sel_vmap[p.item_id].accepted for p in exam_packs]
    exam_flg = [sel_vmap[p.item_id].flagged for p in exam_packs]
    exam_lat = [sel_vmap[p.item_id].latency_sec for p in exam_packs]
    exam_cost = [sel_vmap[p.item_id].cost_usd for p in exam_packs]
    exam_metrics = evaluate_adversarial_exam(
        exam_packs,
        exam_acc,
        exam_flg,
        comparator_id=dev_selected_cfg.config_id,
        model_name="compositional_verifier",
        threshold_or_rule=dev_selected_cfg.conflict_mode,
        latencies=exam_lat,
        costs=exam_cost,
    )

    elapsed = time.perf_counter() - t_start
    print()
    print(f"[Phase 4B] Completed in {elapsed:.2f}s.")
    print(f"  Eval CSV : {eval_path} ({len(eval_df)} rows)")
    print(f"  Pred CSV : {pred_path} ({len(pred_df)} rows)")
    print()
    sel_view = eval_df[eval_df["config_id"] == dev_selected_cfg.config_id][
        [
            "eval_split",
            "n_claims",
            "n_accepted",
            "n_flagged",
            "coverage",
            "coverage_pair_interaction",
            "precision",
            "false_sensitivity",
            "false_flag_rate",
            "n_composed_support",
            "n_composed_conflict",
            "n_composed_pk_inh",
            "n_composed_pk_ind",
            "n_composed_pd_shared",
            "n_composed_pd_axis",
            "n_composed_c4_reversal",
            "n_weakest_modality_blocked",
            "n_dual_direction_ambiguous",
        ]
    ]
    print(f"[Phase 4B] Dev-Selected Config Summary ({dev_selected_cfg.config_id}):")
    print(sel_view.to_string(index=False))
    print()
    print(
        "[Phase 4B] Adversarial Exam (126 falsified items) for Dev-Selected Config: "
        f"FAR={exam_metrics['false_accept_rate']:.4f} ({exam_metrics['n_false_accepted']}/126), "
        f"Catch={exam_metrics['contradiction_catch_rate']:.4f} ({exam_metrics['n_contradicted']}/126)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
