"""Task 8 CLI — PubMed & Europe PMC Hybrid Retrieval vs. Curated Sources + 5-Fold Drug-Disjoint CV.

Stages:
  fetch     Fetch & cache PubMed (NCBI E-utilities) + Europe PMC abstracts & capped OA full text
            into `pubmed_pmc_raw_cache.jsonl` (replays 100% offline on subsequent runs).
  rank      Build all 4 evidence regimes (`curated_only`, `pubmed_only`, `curated_plus_pubmed_joint`,
            `curated_fallback_pubmed`) -> `pubmed_evidence_packs.jsonl` + `pubmed_retrieval_diagnostics.csv`.
  score     Score regime evidence packs using shared `phase2_checker_cache.jsonl` (auto-reusing
            identical Task 9 evidence packs; supports `--estimate-only`).
  evaluate  Evaluate all scored regimes across `dev`, `test_random`, `test_weighted`, `test_full`
            with paired cluster bootstrap & McNemar vs. `curated_only`, plus fold-isolated 5-fold CV
            -> `pubmed_vs_curated.csv`, `pubmed_vs_curated_predictions.csv`, `phase2_5fold_cv_summary.csv`.
  all       Run all four stages in order.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import pandas as pd
from dotenv import load_dotenv

from src.v2.benchmark import UnifiedBenchmark, evaluate_predictions, load_benchmark
from src.v2.checkers import (
    CV_SUMMARY_COLUMNS,
    PHASE2_ALL_CHECKERS,
    PHASE2_LOCAL_CHECKERS,
    PREDICTIONS_COLUMNS,
    PUBMED_COMPARISON_COLUMNS,
    PUBMED_DIAGNOSTICS_COLUMNS,
    CheckerCache,
    CheckerResult,
    CheckerTask,
    calibrate_binary_threshold_on_dev,
    evaluate_five_fold_cv,
    get_checker_spec,
    make_checker_cache_key,
    paired_cluster_bootstrap,
    results_to_masks,
    score_tasks_with_checker,
)
from src.v2.paths import resolve_path
from src.v2.pubmed_retrieval import (
    PUBMED_REGIMES,
    PubMedClaimPool,
    PubMedEPMCClient,
    PubMedEvidencePack,
    PubMedFetchConfig,
    PubMedRawCache,
    build_pubmed_diagnostics_df,
    load_pubmed_packs_index,
    rank_pubmed_regimes_sequential,
)
from src.v2.retrieval import (
    ALL_RETRIEVERS,
    PRIMARY_RETRIEVERS,
    RetrievalConfig,
    build_claim_inputs_from_tables,
    load_curated_pools,
    load_evidence_packs_index,
)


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


def _select_dev_best_curated_retriever(config_path: str | None) -> str:
    ablation_path = resolve_path("v2_results", "curated_retrieval_ablation_csv", config_path)
    if not ablation_path.exists():
        return "hybrid_rerank"
    df = pd.read_csv(ablation_path)
    dev_sub = df[
        (df["eval_split"] == "dev")
        & (df["retriever_id"].isin(PRIMARY_RETRIEVERS))
        & (df["threshold_mode"].isin(["dev_tuned", "discrete_3class"]))
    ]
    if dev_sub.empty:
        return "hybrid_rerank"
    n_prim = dev_sub["retriever_id"].nunique()
    chk_counts = dev_sub.groupby("checker_id")["retriever_id"].nunique()
    balanced_checkers = chk_counts[chk_counts == n_prim].index.tolist()
    if balanced_checkers:
        dev_sub = dev_sub[dev_sub["checker_id"].isin(balanced_checkers)]
    ranked = (
        dev_sub.groupby("retriever_id")[["precision", "coverage"]]
        .mean()
        .sort_values(["precision", "coverage"], ascending=False)
    )
    return str(ranked.index[0])


def run_stage_fetch(
    bench: UnifiedBenchmark,
    limit: int | None,
    config_path: str | None,
    fetch_workers: int = 10,
) -> dict[str, PubMedClaimPool]:
    load_dotenv()
    raw_cache_path = resolve_path("v2_caches", "pubmed_pmc_raw_cache_jsonl", config_path)
    claims_df = _subset_claims(bench, limit)
    triples_df = _load_arm_b_triples(config_path)
    inputs = build_claim_inputs_from_tables(claims_df, triples_df)

    raw_cache = PubMedRawCache(raw_cache_path)
    client = PubMedEPMCClient(cache=raw_cache, config=PubMedFetchConfig())

    pools: dict[str, PubMedClaimPool] = {}
    if fetch_workers <= 1 or len(inputs) <= 1:
        for idx, item in enumerate(inputs, start=1):
            pools[item.claim_id] = client.fetch_for_claim(item)
            if idx % 25 == 0 or idx == len(inputs):
                print(
                    f"[fetch] {idx}/{len(inputs)} claims | HTTP requests={client.http_requests_made} | "
                    f"raw cache entries={len(raw_cache)}",
                    flush=True,
                )
    else:
        done = 0
        with ThreadPoolExecutor(max_workers=fetch_workers) as pool:
            futs = {pool.submit(client.fetch_for_claim, item): item.claim_id for item in inputs}
            for fut in as_completed(futs):
                cid = futs[fut]
                pools[cid] = fut.result()
                done += 1
                if done % 25 == 0 or done == len(inputs):
                    print(
                        f"[fetch] {done}/{len(inputs)} claims | HTTP requests={client.http_requests_made} | "
                        f"raw cache entries={len(raw_cache)}",
                        flush=True,
                    )

    non_empty = sum(1 for p in pools.values() if p.candidates)
    total_sents = sum(len(p.candidates) for p in pools.values())
    total_oa = sum(p.n_oa_fulltext_sents for p in pools.values())
    total_contam = sum(p.contamination_filtered for p in pools.values())
    print(
        f"[fetch] Done: {non_empty}/{len(pools)} claims have PubMed/PMC evidence | "
        f"{total_sents} deduped sents ({total_oa} OA fulltext) | "
        f"contamination_filtered={total_contam} | HTTP requests={client.http_requests_made}",
        flush=True,
    )
    return pools


def run_stage_rank(
    bench: UnifiedBenchmark,
    regimes: list[str],
    curated_best_retriever: str | None,
    config: RetrievalConfig,
    limit: int | None,
    config_path: str | None,
) -> dict[tuple[str, str], PubMedEvidencePack]:
    pools_path = resolve_path("v2_caches", "curated_pools_jsonl", config_path)
    curated_packs_path = resolve_path("v2_caches", "curated_evidence_packs_jsonl", config_path)
    pubmed_packs_path = resolve_path("v2_caches", "pubmed_evidence_packs_jsonl", config_path)
    diag_path = resolve_path("v2_results", "pubmed_retrieval_diagnostics_csv", config_path)

    best_ret = curated_best_retriever or _select_dev_best_curated_retriever(config_path)
    print(f"[rank] Using Dev-best curated retriever: {best_ret}", flush=True)

    claims_df = _subset_claims(bench, limit)
    claim_ids = list(claims_df["claim_id"].astype(str))
    cfg_hash = config.config_hash()

    curated_pools = {p.claim_id: p for p in load_curated_pools(pools_path)}
    curated_packs_idx = load_evidence_packs_index(curated_packs_path)
    curated_best_packs = {}
    for cid in claim_ids:
        pack = curated_packs_idx.get((cid, best_ret, cfg_hash))
        if pack is None:
            raise FileNotFoundError(
                f"Missing curated pack for ({cid}, {best_ret}, {cfg_hash}). Run Task 9 rank first."
            )
        curated_best_packs[cid] = pack

    # Rebuild PubMed pools strictly from raw cache (0 HTTP requests if fetch ran).
    pubmed_pools = run_stage_fetch(bench, limit=limit, config_path=config_path)

    existing_pm = load_pubmed_packs_index(pubmed_packs_path)
    packs = rank_pubmed_regimes_sequential(
        curated_pools=curated_pools,
        curated_best_packs=curated_best_packs,
        pubmed_pools=pubmed_pools,
        claim_ids=claim_ids,
        config=config,
        regimes=regimes,
        existing_packs=existing_pm,
        out_jsonl_path=pubmed_packs_path,
    )

    diag_df = build_pubmed_diagnostics_df(claims_df, curated_pools, pubmed_pools, packs, regimes=regimes)
    diag_df = diag_df[list(PUBMED_DIAGNOSTICS_COLUMNS)]
    diag_path.parent.mkdir(parents=True, exist_ok=True)
    diag_df.to_csv(diag_path, index=False)
    print(f"[rank] Wrote {len(diag_df)} diagnostic rows -> {diag_path}", flush=True)
    for reg in regimes:
        sub = diag_df[diag_df["regime_id"] == reg]
        if len(sub):
            has_ev = (sub["n_topk_total"] > 0).mean() * 100.0
            pair_sub = sub[sub["claim_type"] == "pair_interaction"]
            pair_ev = (pair_sub["n_topk_total"] > 0).mean() * 100.0 if len(pair_sub) else 0.0
            print(
                f"  {reg:28s}: evidence={has_ev:5.1f}% | pair_interaction evidence={pair_ev:5.1f}%",
                flush=True,
            )
    return packs


def run_stage_score(
    bench: UnifiedBenchmark,
    regimes: list[str],
    checkers: list[str],
    config: RetrievalConfig,
    limit: int | None,
    estimate_only: bool,
    config_path: str | None,
) -> None:
    pubmed_packs_path = resolve_path("v2_caches", "pubmed_evidence_packs_jsonl", config_path)
    cache_path = resolve_path("v2_caches", "phase2_checker_cache_jsonl", config_path)

    claims_df = _subset_claims(bench, limit)
    claim_text_map = dict(zip(claims_df["claim_id"].astype(str), claims_df["claim_text"].astype(str)))
    target_ids = list(claims_df["claim_id"].astype(str))
    cfg_hash = config.config_hash()

    packs_idx = load_pubmed_packs_index(pubmed_packs_path)
    cache = CheckerCache(cache_path)

    total_est_usd = 0.0
    for checker_id in checkers:
        tasks: list[CheckerTask] = []
        for reg_id in regimes:
            for cid in target_ids:
                pack = packs_idx.get((cid, reg_id, cfg_hash))
                if pack is None:
                    raise FileNotFoundError(
                        f"Missing PubMed regime pack for ({cid}, {reg_id}, {cfg_hash}). Run --stage rank first."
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
            f"[score] {checker_id:20s} regimes={regimes} | total={est['n_tasks_total']} "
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
    regimes: list[str],
    checkers: list[str],
    config: RetrievalConfig,
    config_path: str | None,
) -> pd.DataFrame:
    pubmed_packs_path = resolve_path("v2_caches", "pubmed_evidence_packs_jsonl", config_path)
    curated_packs_path = resolve_path("v2_caches", "curated_evidence_packs_jsonl", config_path)
    cache_path = resolve_path("v2_caches", "phase2_checker_cache_jsonl", config_path)
    comp_out = resolve_path("v2_results", "pubmed_vs_curated_csv", config_path)
    preds_out = resolve_path("v2_results", "pubmed_vs_curated_predictions_csv", config_path)
    cv_out = resolve_path("v2_results", "phase2_5fold_cv_summary_csv", config_path)

    cfg_hash = config.config_hash()
    pm_packs_idx = load_pubmed_packs_index(pubmed_packs_path)
    cur_packs_idx = load_evidence_packs_index(curated_packs_path)
    cache = CheckerCache(cache_path)

    eval_splits: list[tuple[str, pd.DataFrame, str | None]] = [
        ("dev", bench.dev, "native_weight"),
        ("test_random", bench.test_random, None),
        ("test_weighted", bench.test_weighted, "combined_test_weight"),
        ("test_full", bench.test_full, None),
    ]

    collected: dict[tuple[str, str], tuple[dict[str, CheckerResult], dict[str, PubMedEvidencePack]]] = {}
    for reg_id in regimes:
        for checker_id in checkers:
            spec = get_checker_spec(checker_id)
            res_map: dict[str, CheckerResult] = {}
            pack_map: dict[str, PubMedEvidencePack] = {}
            complete = True
            for cid in bench.all_claims["claim_id"].astype(str):
                pack = pm_packs_idx.get((cid, reg_id, cfg_hash))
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
                    ck = make_checker_cache_key(checker_id, spec.prompt_version, cid, pack.evidence_sha256)
                    hit = cache.get(ck)
                    if hit is None:
                        complete = False
                        break
                    res_map[cid] = hit
            if complete:
                collected[(reg_id, checker_id)] = (res_map, pack_map)

    if not collected:
        raise RuntimeError("No complete (regime, checker) pairs found in cache to evaluate.")

    masks_by_key: dict[tuple[str, str, str, str], tuple[np.ndarray, np.ndarray]] = {}
    cal_by_key: dict[tuple[str, str, str], tuple[float, str]] = {}
    pred_rows: list[dict[str, Any]] = []
    comp_rows: list[dict[str, Any]] = []
    cv_rows: list[dict[str, Any]] = []

    for (reg_id, checker_id), (res_map, pack_map) in collected.items():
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

        n_sents_map = {cid: len(pack_map[cid].sentences) for cid in pack_map}
        for mode, tau, rule_used in modes:
            cal_by_key[(reg_id, checker_id, mode)] = (tau, rule_used)
            for split_name, sdf, _ in eval_splits:
                cids = list(sdf["claim_id"].astype(str))
                s_res = [res_map[c] for c in cids]
                s_ns = [n_sents_map[c] for c in cids]
                acc, flg = results_to_masks(spec, s_res, s_ns, threshold=(0.50 if np.isnan(tau) else tau))
                masks_by_key[(reg_id, checker_id, mode, split_name)] = (acc, flg)

            # 5-fold CV row for Task 8 regime
            cv_row, _ = evaluate_five_fold_cv(
                bench=bench,
                experiment="task8_pubmed_vs_curated",
                retriever_or_regime_id=reg_id,
                checker_id=checker_id,
                results_by_claim=res_map,
                n_sents_by_claim=n_sents_map,
                threshold_mode=mode,
            )
            cv_rows.append(cv_row)

            # Per-claim predictions
            all_cids = list(bench.all_claims["claim_id"].astype(str))
            all_acc, all_flg = results_to_masks(
                spec,
                [res_map[c] for c in all_cids],
                [n_sents_map[c] for c in all_cids],
                threshold=(0.50 if np.isnan(tau) else tau),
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
                        "retriever_or_regime_id": reg_id,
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

    for (reg_id, checker_id), (res_map, pack_map) in collected.items():
        spec = get_checker_spec(checker_id)
        mode_list = ("default_0.5", "dev_tuned") if spec.kind == "binary" else ("discrete_3class",)
        for mode in mode_list:
            tau, rule_used = cal_by_key[(reg_id, checker_id, mode)]
            for split_name, sdf, w_col in eval_splits:
                cids = list(sdf["claim_id"].astype(str))
                acc, flg = masks_by_key[(reg_id, checker_id, mode, split_name)]
                metrics = evaluate_predictions(sdf, acc, flg, weight_col=w_col)

                ref_key = ("curated_only", checker_id, mode, split_name)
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

                pm_tiers = {"pubmed_abstract", "epmc_abstract", "epmc_fulltext"}
                pm_counts = [
                    sum(1 for s in pack_map[c].sentences if s.source_tier in pm_tiers) for c in cids
                ]
                cur_counts = [
                    sum(1 for s in pack_map[c].sentences if s.source_tier not in pm_tiers) for c in cids
                ]
                pct_ev = float(np.mean([len(pack_map[c].sentences) > 0 for c in cids])) if cids else 0.0
                pair_cids = list(sdf.loc[sdf["claim_type"] == "pair_interaction", "claim_id"].astype(str))
                pct_pair_ev = (
                    float(np.mean([len(pack_map[c].sentences) > 0 for c in pair_cids])) if pair_cids else None
                )

                comp_rows.append(
                    {
                        "experiment": "task8_pubmed_vs_curated",
                        "regime_id": reg_id,
                        "top_k": int(config.top_k),
                        "checker_id": checker_id,
                        "threshold_mode": mode,
                        "threshold_value": None if np.isnan(tau) else float(tau),
                        "dev_rule_used": rule_used,
                        "eval_split": split_name,
                        "weight_col": w_col or "unweighted",
                        **metrics,
                        "delta_cov_vs_curated": paired["delta_cov"],
                        "delta_cov_ci_low": paired["delta_cov_ci_low"],
                        "delta_cov_ci_high": paired["delta_cov_ci_high"],
                        "mcnemar_p_vs_curated": paired["mcnemar_p"],
                        "delta_prec_vs_curated": paired["delta_prec"],
                        "delta_prec_ci_low": paired["delta_prec_ci_low"],
                        "delta_prec_ci_high": paired["delta_prec_ci_high"],
                        "mean_pubmed_sents_in_topk": float(np.mean(pm_counts)) if pm_counts else 0.0,
                        "mean_curated_sents_in_topk": float(np.mean(cur_counts)) if cur_counts else 0.0,
                        "pct_claims_with_evidence": pct_ev,
                        "pct_pair_claims_with_evidence": pct_pair_ev,
                        "retrieval_ms_per_claim": float(np.mean([pack_map[c].latency_ms for c in cids])) if cids else 0.0,
                        "checker_sec_per_claim": float(np.mean([res_map[c].latency_sec for c in cids])) if cids else 0.0,
                        "cost_usd_per_1k": (float(np.mean([res_map[c].cost_usd for c in cids])) * 1000.0) if cids else 0.0,
                    }
                )

    # Also include 5-fold CV rows for all complete Task 9 curated retrievers in cache.
    for ret_id in ALL_RETRIEVERS:
        for checker_id in checkers:
            spec = get_checker_spec(checker_id)
            res_map_c: dict[str, CheckerResult] = {}
            ns_map_c: dict[str, int] = {}
            complete = True
            for cid in bench.probability_sampled["claim_id"].astype(str):
                pack = cur_packs_idx.get((cid, ret_id, cfg_hash))
                if pack is None:
                    complete = False
                    break
                ns_map_c[cid] = len(pack.sentences)
                if not pack.sentences:
                    res_map_c[cid] = CheckerResult(
                        cache_key="",
                        checker_id=checker_id,
                        prompt_version=spec.prompt_version,
                        claim_id=cid,
                        evidence_sha256=pack.evidence_sha256,
                        raw_prob=0.0,
                        verdict="INSUFFICIENT",
                    )
                else:
                    ck = make_checker_cache_key(checker_id, spec.prompt_version, cid, pack.evidence_sha256)
                    hit = cache.get(ck)
                    if hit is None:
                        complete = False
                        break
                    res_map_c[cid] = hit
            if not complete:
                continue
            mode_list = ("default_0.5", "dev_tuned") if spec.kind == "binary" else ("discrete_3class",)
            for mode in mode_list:
                cv_row, _ = evaluate_five_fold_cv(
                    bench=bench,
                    experiment="task9_curated_retrieval",
                    retriever_or_regime_id=ret_id,
                    checker_id=checker_id,
                    results_by_claim=res_map_c,
                    n_sents_by_claim=ns_map_c,
                    threshold_mode=mode,
                )
                cv_rows.append(cv_row)

    comp_df = pd.DataFrame(comp_rows)[list(PUBMED_COMPARISON_COLUMNS)]
    preds_df = pd.DataFrame(pred_rows)[list(PREDICTIONS_COLUMNS)]
    cv_df = pd.DataFrame(cv_rows)[list(CV_SUMMARY_COLUMNS)]

    comp_out.parent.mkdir(parents=True, exist_ok=True)
    comp_df.to_csv(comp_out, index=False)
    preds_df.to_csv(preds_out, index=False)
    cv_df.to_csv(cv_out, index=False)
    print(f"[evaluate] Wrote {len(comp_df)} rows -> {comp_out}", flush=True)
    print(f"[evaluate] Wrote {len(preds_df)} rows -> {preds_out}", flush=True)
    print(f"[evaluate] Wrote {len(cv_df)} rows -> {cv_out}", flush=True)
    return comp_df


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Task 8: PubMed/PMC hybrid retrieval vs. curated sources")
    ap.add_argument("--stage", choices=("fetch", "rank", "score", "evaluate", "all"), default="all")
    ap.add_argument("--regimes", nargs="+", default=list(PUBMED_REGIMES))
    ap.add_argument("--checkers", nargs="+", default=list(PHASE2_LOCAL_CHECKERS))
    ap.add_argument("--curated-best-retriever", type=str, default=None)
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--estimate-only", action="store_true")
    ap.add_argument("--config", type=str, default=None)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args(argv)
    bench = load_benchmark(args.config)
    config = RetrievalConfig(top_k=args.top_k)

    if args.stage in ("fetch", "all"):
        run_stage_fetch(bench, limit=args.limit, config_path=args.config)
    if args.stage in ("rank", "all"):
        run_stage_rank(
            bench,
            regimes=args.regimes,
            curated_best_retriever=args.curated_best_retriever,
            config=config,
            limit=args.limit,
            config_path=args.config,
        )
    if args.stage in ("score", "all"):
        run_stage_score(
            bench,
            regimes=args.regimes,
            checkers=args.checkers,
            config=config,
            limit=args.limit,
            estimate_only=args.estimate_only,
            config_path=args.config,
        )
    if args.stage in ("evaluate", "all") and not args.estimate_only:
        eval_checkers = args.checkers if args.stage == "all" else list(PHASE2_ALL_CHECKERS)
        run_stage_evaluate(bench, regimes=args.regimes, checkers=eval_checkers, config=config, config_path=args.config)


if __name__ == "__main__":
    main()
