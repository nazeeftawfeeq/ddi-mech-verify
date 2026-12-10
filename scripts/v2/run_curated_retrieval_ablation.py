"""Task 9 CLI — Domain-Specific Dense, Hybrid & Cross-Encoder Retrieval on Curated Sources.

Stages:
  pools     Extract and freeze deduplicated curated candidate pools (`curated_pools.jsonl`).
  rank      Run curated retrievers sequentially (`bm25`, `medcpt`, `bge_m3`, `hybrid_rerank`,
            `bm25_drug_first`) -> `curated_evidence_packs.jsonl` + `curated_retrieval_diagnostics.csv`.
  score     Score evidence packs with requested checkers (cached in `phase2_checker_cache.jsonl`;
            supports `--estimate-only` for zero-call cost preview).
  evaluate  Tune binary thresholds strictly on Dev (`n=209`, leakage-guarded), evaluate across
            `dev`, `test_random`, `test_weighted`, `test_full` with paired cluster bootstrap &
            McNemar vs. `bm25` -> `curated_retrieval_ablation.csv` + `curated_retrieval_predictions.csv`.
  all       Run all four stages in order.
"""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path
from typing import Any

# Ensure repo root is on sys.path when invoked as a script.
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import pandas as pd

from src.adjudication.drug_property_store import DrugPropertyStore
from src.adjudication.evidence_store import EvidenceStore
from src.v2.benchmark import UnifiedBenchmark, evaluate_predictions, load_benchmark
from src.v2.checkers import (
    CURATED_ABLATION_COLUMNS,
    CURATED_DIAGNOSTICS_COLUMNS,
    PHASE2_ALL_CHECKERS,
    PHASE2_LOCAL_CHECKERS,
    PREDICTIONS_COLUMNS,
    CheckerCache,
    CheckerResult,
    CheckerTask,
    calibrate_binary_threshold_on_dev,
    get_checker_spec,
    paired_cluster_bootstrap,
    results_to_masks,
    score_tasks_with_checker,
)
from src.v2.paths import resolve_path
from src.v2.retrieval import (
    ALL_RETRIEVERS,
    PRIMARY_RETRIEVERS,
    CuratedPool,
    EvidencePack,
    RetrievalConfig,
    build_claim_inputs_from_tables,
    build_curated_diagnostics_df,
    extract_curated_pool,
    load_curated_pools,
    load_evidence_packs_index,
    log_memory_telemetry,
    rank_curated_pools_sequential,
    save_curated_pools,
)

DEFAULT_GPT61_RETRIEVERS: tuple[str, ...] = ("bm25", "hybrid_rerank")


def _load_arm_b_triples(config_path: str | None) -> pd.DataFrame:
    t_dev = pd.read_csv(resolve_path("benchmark", "phase_d_triples_csv", config_path))
    t_test = pd.read_csv(resolve_path("benchmark", "round2_triples_csv", config_path))
    df = pd.concat([t_dev, t_test], ignore_index=True)
    if "arm" in df.columns:
        df = df[df["arm"] == "B"].copy()
    return df


def _subset_claims(bench: UnifiedBenchmark, limit: int | None) -> pd.DataFrame:
    df = bench.all_claims
    if limit is not None and limit > 0:
        return df.head(limit).reset_index(drop=True)
    return df.reset_index(drop=True)


def run_stage_pools(
    bench: UnifiedBenchmark,
    limit: int | None,
    config_path: str | None,
    force: bool = False,
) -> list[CuratedPool]:
    pools_path = resolve_path("v2_caches", "curated_pools_jsonl", config_path)
    claims_df = _subset_claims(bench, limit)
    target_ids = list(claims_df["claim_id"].astype(str))

    if pools_path.exists() and not force:
        existing = load_curated_pools(pools_path)
        by_id = {p.claim_id: p for p in existing}
        if all(cid in by_id for cid in target_ids):
            print(f"[pools] Replaying {len(target_ids)} cached curated pools from {pools_path}", flush=True)
            return [by_id[cid] for cid in target_ids]

    log_memory_telemetry("pools_before_stores")
    triples_df = _load_arm_b_triples(config_path)
    claim_inputs = build_claim_inputs_from_tables(claims_df, triples_df)

    ddinter = EvidenceStore.load(resolve_path("processed", "ddinter_evidence_store", config_path))
    labels = EvidenceStore.load(resolve_path("processed", "label_evidence_store", config_path))
    profiles = DrugPropertyStore.load(resolve_path("processed", "drug_property_store", config_path))
    log_memory_telemetry("pools_after_stores")

    pools = [extract_curated_pool(item, ddinter, profiles, labels) for item in claim_inputs]
    save_curated_pools(pools, pools_path)

    tier_counts: dict[str, int] = {}
    total_dedup = 0
    for p in pools:
        tier_counts[p.tier] = tier_counts.get(p.tier, 0) + 1
        total_dedup += p.pool_size_dedup
    non_empty = sum(1 for p in pools if p.pool_size_dedup > 0)
    print(
        f"[pools] Saved {len(pools)} pools ({non_empty} non-empty, {total_dedup} deduped sents) -> {pools_path}",
        flush=True,
    )
    print(f"[pools] Tier counts: {tier_counts}", flush=True)

    del ddinter, labels, profiles, triples_df
    gc.collect()
    log_memory_telemetry("pools_after_free")
    return pools


def run_stage_rank(
    bench: UnifiedBenchmark,
    retrievers: list[str],
    config: RetrievalConfig,
    limit: int | None,
    config_path: str | None,
) -> dict[tuple[str, str], EvidencePack]:
    pools_path = resolve_path("v2_caches", "curated_pools_jsonl", config_path)
    packs_path = resolve_path("v2_caches", "curated_evidence_packs_jsonl", config_path)
    diag_path = resolve_path("v2_results", "curated_retrieval_diagnostics_csv", config_path)

    claims_df = _subset_claims(bench, limit)
    target_ids = set(claims_df["claim_id"].astype(str))
    pools = [p for p in load_curated_pools(pools_path) if p.claim_id in target_ids]
    pools_by_id = {p.claim_id: p for p in pools}
    ordered_pools = [pools_by_id[str(cid)] for cid in claims_df["claim_id"]]

    existing = load_evidence_packs_index(packs_path)
    packs = rank_curated_pools_sequential(
        ordered_pools,
        config=config,
        retrievers=retrievers,
        existing_packs=existing,
        out_jsonl_path=packs_path,
    )

    diag_df = build_curated_diagnostics_df(claims_df, pools_by_id, packs, retrievers=retrievers)
    diag_df = diag_df[list(CURATED_DIAGNOSTICS_COLUMNS)]
    diag_path.parent.mkdir(parents=True, exist_ok=True)
    diag_df.to_csv(diag_path, index=False)
    print(f"[rank] Wrote {len(diag_df)} diagnostic rows -> {diag_path}", flush=True)
    for ret_id in retrievers:
        sub = diag_df[diag_df["retriever_id"] == ret_id]
        if len(sub):
            chg = sub["topk_set_changed_vs_bm25"].mean() * 100.0
            print(
                f"  {ret_id:16s}: top-{config.top_k} set changed vs bm25 = {chg:5.1f}% "
                f"(mean latency {sub['latency_ms'].mean():.1f} ms/claim)",
                flush=True,
            )
    return packs


def _retrievers_for_checker(
    checker_id: str,
    requested_retrievers: list[str],
    gpt61_retrievers: list[str],
    all_retrievers_for_api: bool,
) -> list[str]:
    spec = get_checker_spec(checker_id)
    if not spec.is_api or all_retrievers_for_api:
        return list(requested_retrievers)
    if checker_id == "gpt61_sol_holistic":
        return [r for r in requested_retrievers if r in gpt61_retrievers]
    return [r for r in requested_retrievers if r in PRIMARY_RETRIEVERS]


def run_stage_score(
    bench: UnifiedBenchmark,
    retrievers: list[str],
    checkers: list[str],
    config: RetrievalConfig,
    limit: int | None,
    estimate_only: bool,
    gpt61_retrievers: list[str],
    all_retrievers_for_api: bool,
    config_path: str | None,
) -> None:
    packs_path = resolve_path("v2_caches", "curated_evidence_packs_jsonl", config_path)
    cache_path = resolve_path("v2_caches", "phase2_checker_cache_jsonl", config_path)

    claims_df = _subset_claims(bench, limit)
    claim_text_map = dict(zip(claims_df["claim_id"].astype(str), claims_df["claim_text"].astype(str)))
    target_ids = list(claims_df["claim_id"].astype(str))
    cfg_hash = config.config_hash()

    packs_idx = load_evidence_packs_index(packs_path)
    cache = CheckerCache(cache_path)

    total_est_usd = 0.0
    for checker_id in checkers:
        chk_retrievers = _retrievers_for_checker(
            checker_id, retrievers, gpt61_retrievers, all_retrievers_for_api
        )
        tasks: list[CheckerTask] = []
        for ret_id in chk_retrievers:
            for cid in target_ids:
                pack = packs_idx.get((cid, ret_id, cfg_hash))
                if pack is None:
                    raise FileNotFoundError(
                        f"Missing evidence pack for ({cid}, {ret_id}, {cfg_hash}). Run --stage rank first."
                    )
                tasks.append(
                    CheckerTask(
                        claim_id=cid,
                        claim_text=claim_text_map[cid],
                        sentences=tuple(s.sentence for s in pack.sentences),
                        evidence_sha256=pack.evidence_sha256,
                    )
                )

        results, est = score_tasks_with_checker(
            checker_id=checker_id,
            tasks=tasks,
            cache=cache,
            estimate_only=estimate_only,
        )
        total_est_usd += est["est_cost_usd"]
        print(
            f"[score] {checker_id:20s} retrievers={chk_retrievers} | total={est['n_tasks_total']} "
            f"empty={est['n_empty_packs']} cache_hits={est['n_cache_hits']} "
            f"unique_misses={est['n_unique_misses']} est_cost=${est['est_cost_usd']:.3f}",
            flush=True,
        )
        if not estimate_only:
            n_failed = sum(1 for r in results if r.failed)
            actual_cost = sum(r.cost_usd for r in results)
            print(
                f"        -> completed {len(results)} tasks (failed={n_failed}, cached_size={len(cache)}, "
                f"scored_cost=${actual_cost:.3f})",
                flush=True,
            )

    if estimate_only:
        print(f"[score] ESTIMATE ONLY TOTAL: ${total_est_usd:.3f} (0 model/API calls made)", flush=True)


def run_stage_evaluate(
    bench: UnifiedBenchmark,
    retrievers: list[str],
    checkers: list[str],
    config: RetrievalConfig,
    config_path: str | None,
) -> pd.DataFrame:
    packs_path = resolve_path("v2_caches", "curated_evidence_packs_jsonl", config_path)
    cache_path = resolve_path("v2_caches", "phase2_checker_cache_jsonl", config_path)
    ablation_out = resolve_path("v2_results", "curated_retrieval_ablation_csv", config_path)
    preds_out = resolve_path("v2_results", "curated_retrieval_predictions_csv", config_path)

    cfg_hash = config.config_hash()
    packs_idx = load_evidence_packs_index(packs_path)
    cache = CheckerCache(cache_path)

    eval_splits: list[tuple[str, pd.DataFrame, str | None]] = [
        ("dev", bench.dev, "native_weight"),
        ("test_random", bench.test_random, None),
        ("test_weighted", bench.test_weighted, "combined_test_weight"),
        ("test_full", bench.test_full, None),
    ]

    # Pre-collect cached results per `(retriever_id, checker_id)`
    collected: dict[tuple[str, str], tuple[dict[str, CheckerResult], dict[str, EvidencePack]]] = {}
    for ret_id in retrievers:
        for checker_id in checkers:
            spec = get_checker_spec(checker_id)
            res_map: dict[str, CheckerResult] = {}
            pack_map: dict[str, EvidencePack] = {}
            complete = True
            for cid in bench.all_claims["claim_id"].astype(str):
                pack = packs_idx.get((cid, ret_id, cfg_hash))
                if pack is None:
                    complete = False
                    break
                pack_map[cid] = pack
                if not pack.sentences:
                    res_map[cid] = CheckerResult(
                        cache_key="",
                        checker_id=checker_id,
                        prompt_version=spec.prompt_version,
                        claim_id=cid,
                        evidence_sha256=pack.evidence_sha256,
                        raw_prob=0.0,
                        verdict="INSUFFICIENT",
                    )
                else:
                    from src.v2.checkers import make_checker_cache_key

                    ck = make_checker_cache_key(checker_id, spec.prompt_version, cid, pack.evidence_sha256)
                    hit = cache.get(ck)
                    if hit is None:
                        complete = False
                        break
                    res_map[cid] = hit
            if complete:
                collected[(ret_id, checker_id)] = (res_map, pack_map)

    if not collected:
        raise RuntimeError("No complete (retriever, checker) pairs found in cache to evaluate.")

    # Step 1: Calibrate thresholds strictly on Dev and compute per-split accepted/flagged masks.
    ablation_rows: list[dict[str, Any]] = []
    pred_rows: list[dict[str, Any]] = []
    masks_by_key: dict[tuple[str, str, str, str], tuple[np.ndarray, np.ndarray]] = {}
    cal_by_key: dict[tuple[str, str, str], tuple[float, str]] = {}

    for (ret_id, checker_id), (res_map, pack_map) in collected.items():
        spec = get_checker_spec(checker_id)
        modes: list[tuple[str, float, str]] = []
        if spec.kind == "binary":
            dev_df = bench.dev
            dev_probs = [res_map[str(c)].raw_prob for c in dev_df["claim_id"]]
            dev_ev = [len(pack_map[str(c)].sentences) > 0 for c in dev_df["claim_id"]]
            cal = calibrate_binary_threshold_on_dev(
                dev_df, dev_probs, dev_ev, bench=bench, weight_col="native_weight"
            )
            modes.append(("default_0.5", 0.50, "fixed_0.5"))
            modes.append(("dev_tuned", cal.threshold, cal.rule_used))
        else:
            modes.append(("discrete_3class", float("nan"), "discrete_3class"))

        for mode, tau, rule_used in modes:
            cal_by_key[(ret_id, checker_id, mode)] = (tau, rule_used)
            for split_name, sdf, _ in eval_splits:
                cids = list(sdf["claim_id"].astype(str))
                s_res = [res_map[c] for c in cids]
                s_ns = [len(pack_map[c].sentences) for c in cids]
                acc, flg = results_to_masks(spec, s_res, s_ns, threshold=(0.50 if np.isnan(tau) else tau))
                masks_by_key[(ret_id, checker_id, mode, split_name)] = (acc, flg)

            # Save per-claim predictions across all 459 claims
            all_cids = list(bench.all_claims["claim_id"].astype(str))
            all_res = [res_map[c] for c in all_cids]
            all_ns = [len(pack_map[c].sentences) for c in all_cids]
            all_acc, all_flg = results_to_masks(
                spec, all_res, all_ns, threshold=(0.50 if np.isnan(tau) else tau)
            )
            for idx, r in enumerate(bench.all_claims.itertuples(index=False)):
                cid = str(r.claim_id)
                res = res_map[cid]
                pack = pack_map[cid]
                pred_rows.append(
                    {
                        "claim_id": cid,
                        "split": str(r.split),
                        "super_split": str(r.super_split),
                        "claim_type": str(r.claim_type),
                        "label": str(r.label),
                        "retriever_or_regime_id": ret_id,
                        "checker_id": checker_id,
                        "threshold_mode": mode,
                        "threshold_value": None if np.isnan(tau) else float(tau),
                        "evidence_sha256": pack.evidence_sha256,
                        "n_sentences": len(pack.sentences),
                        "raw_prob": res.raw_prob,
                        "verdict": res.verdict,
                        "accepted": bool(all_acc[idx]),
                        "flagged": bool(all_flg[idx]),
                        "latency_sec": float(res.latency_sec),
                        "cost_usd": float(res.cost_usd),
                    }
                )

    # Step 2: Evaluate each `(retriever_id, checker_id, mode, split)` with paired stats vs bm25
    for (ret_id, checker_id), (res_map, pack_map) in collected.items():
        spec = get_checker_spec(checker_id)
        mode_list = ("default_0.5", "dev_tuned") if spec.kind == "binary" else ("discrete_3class",)
        for mode in mode_list:
            tau, rule_used = cal_by_key[(ret_id, checker_id, mode)]
            for split_name, sdf, w_col in eval_splits:
                cids = list(sdf["claim_id"].astype(str))
                acc, flg = masks_by_key[(ret_id, checker_id, mode, split_name)]
                metrics = evaluate_predictions(sdf, acc, flg, weight_col=w_col)

                ref_key = ("bm25", checker_id, mode, split_name)
                if ref_key in masks_by_key:
                    ref_acc, _ = masks_by_key[ref_key]
                    paired = paired_cluster_bootstrap(
                        sdf, ref_acc, acc, weight_col=w_col, n_resamples=10_000, seed=42
                    )
                else:
                    paired = {
                        "delta_cov": None,
                        "delta_cov_ci_low": None,
                        "delta_cov_ci_high": None,
                        "delta_prec": None,
                        "delta_prec_ci_low": None,
                        "delta_prec_ci_high": None,
                        "mcnemar_p": None,
                    }

                ret_ms = float(np.mean([pack_map[c].latency_ms for c in cids])) if cids else 0.0
                chk_sec = float(np.mean([res_map[c].latency_sec for c in cids])) if cids else 0.0
                cost_1k = (float(np.mean([res_map[c].cost_usd for c in cids])) * 1000.0) if cids else 0.0

                ablation_rows.append(
                    {
                        "experiment": "task9_curated_retrieval",
                        "retriever_id": ret_id,
                        "top_k": int(config.top_k),
                        "checker_id": checker_id,
                        "threshold_mode": mode,
                        "threshold_value": None if np.isnan(tau) else float(tau),
                        "dev_rule_used": rule_used,
                        "eval_split": split_name,
                        "weight_col": w_col or "unweighted",
                        **metrics,
                        "delta_cov_vs_bm25": paired["delta_cov"],
                        "delta_cov_ci_low": paired["delta_cov_ci_low"],
                        "delta_cov_ci_high": paired["delta_cov_ci_high"],
                        "mcnemar_p_vs_bm25": paired["mcnemar_p"],
                        "delta_prec_vs_bm25": paired["delta_prec"],
                        "delta_prec_ci_low": paired["delta_prec_ci_low"],
                        "delta_prec_ci_high": paired["delta_prec_ci_high"],
                        "retrieval_ms_per_claim": ret_ms,
                        "checker_sec_per_claim": chk_sec,
                        "cost_usd_per_1k": cost_1k,
                    }
                )

    ablation_df = pd.DataFrame(ablation_rows)[list(CURATED_ABLATION_COLUMNS)]
    preds_df = pd.DataFrame(pred_rows)[list(PREDICTIONS_COLUMNS)]
    ablation_out.parent.mkdir(parents=True, exist_ok=True)
    ablation_df.to_csv(ablation_out, index=False)
    preds_df.to_csv(preds_out, index=False)
    print(f"[evaluate] Wrote {len(ablation_df)} rows -> {ablation_out}", flush=True)
    print(f"[evaluate] Wrote {len(preds_df)} rows -> {preds_out}", flush=True)

    # Select winning primary curated retriever strictly on Dev (n=209), never Test!
    # Restrict to the balanced checker set present across ALL primary retrievers so partial-arm
    # checkers (e.g. gpt61_sol_holistic on bm25/hybrid_rerank only) never skew retriever means.
    dev_primary = ablation_df[
        (ablation_df["eval_split"] == "dev")
        & (ablation_df["retriever_id"].isin(PRIMARY_RETRIEVERS))
        & (ablation_df["threshold_mode"].isin(["dev_tuned", "discrete_3class"]))
    ]
    if not dev_primary.empty:
        n_prim = dev_primary["retriever_id"].nunique()
        chk_counts = dev_primary.groupby("checker_id")["retriever_id"].nunique()
        balanced_checkers = sorted(chk_counts[chk_counts == n_prim].index.tolist())
        dev_balanced = dev_primary[dev_primary["checker_id"].isin(balanced_checkers)]
        summary = (
            dev_balanced.groupby("retriever_id")[["coverage", "precision"]]
            .mean()
            .sort_values(["precision", "coverage"], ascending=False)
        )
        print(
            f"[evaluate] Strictly Dev-only retriever summary (balanced across {len(balanced_checkers)} checkers: "
            f"{balanced_checkers}):",
            flush=True,
        )
        print(summary.to_string(), flush=True)
        print(f"[evaluate] Dev-selected curated retriever for Task 8: {summary.index[0]}", flush=True)
        partial_checkers = sorted(chk_counts[chk_counts < n_prim].index.tolist())
        if partial_checkers:
            part = dev_primary[dev_primary["checker_id"].isin(partial_checkers)][
                ["checker_id", "retriever_id", "coverage", "precision", "false_sensitivity"]
            ]
            print("[evaluate] Partial-arm Dev results (reported separately):", flush=True)
            print(part.to_string(index=False), flush=True)

    return ablation_df


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Task 9: Curated dense/hybrid retrieval ablation")
    ap.add_argument("--stage", choices=("pools", "rank", "score", "evaluate", "all"), default="all")
    ap.add_argument("--retrievers", nargs="+", default=list(ALL_RETRIEVERS))
    ap.add_argument("--checkers", nargs="+", default=list(PHASE2_LOCAL_CHECKERS))
    ap.add_argument("--gpt61-retrievers", nargs="+", default=list(DEFAULT_GPT61_RETRIEVERS))
    ap.add_argument("--all-retrievers-for-api", action="store_true")
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--estimate-only", action="store_true")
    ap.add_argument("--force-pools", action="store_true")
    ap.add_argument("--config", type=str, default=None)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args(argv)
    bench = load_benchmark(args.config)
    config = RetrievalConfig(top_k=args.top_k)

    if args.stage in ("pools", "all"):
        run_stage_pools(bench, limit=args.limit, config_path=args.config, force=args.force_pools)
    if args.stage in ("rank", "all"):
        run_stage_rank(bench, retrievers=args.retrievers, config=config, limit=args.limit, config_path=args.config)
    if args.stage in ("score", "all"):
        run_stage_score(
            bench,
            retrievers=args.retrievers,
            checkers=args.checkers,
            config=config,
            limit=args.limit,
            estimate_only=args.estimate_only,
            gpt61_retrievers=args.gpt61_retrievers,
            all_retrievers_for_api=args.all_retrievers_for_api,
            config_path=args.config,
        )
    if args.stage in ("evaluate", "all") and not args.estimate_only:
        eval_checkers = args.checkers if args.stage == "all" else list(PHASE2_ALL_CHECKERS)
        run_stage_evaluate(bench, retrievers=args.retrievers, checkers=eval_checkers, config=config, config_path=args.config)


if __name__ == "__main__":
    main()
