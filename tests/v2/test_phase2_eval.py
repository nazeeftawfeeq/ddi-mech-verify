"""Offline unit tests for Phase 2 checkers, caching, calibration, 5-fold CV & CSV schemas."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.v2.benchmark import load_benchmark
from src.v2.checkers import (
    CURATED_ABLATION_COLUMNS,
    CURATED_DIAGNOSTICS_COLUMNS,
    CV_SUMMARY_COLUMNS,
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
    score_tasks_with_checker,
)


@pytest.fixture(scope="module")
def bench():
    return load_benchmark()


def test_dev_threshold_tuning_enforces_leakage_guard(bench):
    dev_df = bench.dev
    probs = [0.8] * len(dev_df)
    has_ev = [True] * len(dev_df)

    # Clean Dev passes leakage guard without error.
    cal = calibrate_binary_threshold_on_dev(dev_df, probs, has_ev, bench=bench, weight_col="native_weight")
    assert 0.10 <= cal.threshold <= 0.95

    # Passing any Test row into calibration must raise ValueError immediately.
    contaminated = pd.concat([dev_df.iloc[:10], bench.test_random.iloc[:1]], ignore_index=True)
    with pytest.raises(ValueError, match="Test drug leakage"):
        calibrate_binary_threshold_on_dev(
            contaminated,
            [0.8] * len(contaminated),
            [True] * len(contaminated),
            bench=bench,
            weight_col=None,
        )


def test_dev_threshold_precision_constrained_and_fallback():
    # Case 1: Clean separation where precision >= 0.90 is reachable with >=10 accepted decided items.
    df_sep = pd.DataFrame(
        {
            "claim_id": [f"c{i}" for i in range(30)],
            "pair_id": [f"p{i}" for i in range(30)],
            "drug_a_id": [f"DB{i:05d}" for i in range(30)],
            "drug_b_id": [f"DB{i + 100:05d}" for i in range(30)],
            "claim_type": ["single_drug"] * 30,
            "label": ["TRUE"] * 20 + ["FALSE"] * 10,
            "native_weight": [1.0] * 30,
        }
    )
    probs_sep = [0.80] * 15 + [0.40] * 5 + [0.45] * 9 + [0.85] * 1
    cal_sep = calibrate_binary_threshold_on_dev(df_sep, probs_sep, [True] * 30, bench=None, weight_col="native_weight")
    assert cal_sep.rule_used == "precision_constrained"
    # At tau=0.50..0.80: 15 TRUE + 1 FALSE = 15/16 = 0.9375 >= 0.90, ties broken closer to 0.50 -> 0.50.
    assert cal_sep.threshold == 0.50
    assert cal_sep.dev_precision is not None and cal_sep.dev_precision >= 0.90

    # Case 2: No threshold meets precision >= 0.90 with >= 10 decided -> triggers f05_fallback.
    df_noisy = df_sep.copy()
    probs_noisy = [0.60] * 12 + [0.10] * 8 + [0.65] * 8 + [0.10] * 2
    cal_fb = calibrate_binary_threshold_on_dev(df_noisy, probs_noisy, [True] * 30, bench=None, weight_col="native_weight")
    assert cal_fb.rule_used == "f05_fallback"
    assert cal_fb.dev_f05 > 0.0


def test_five_fold_cv_thresholds_are_fold_isolated(bench):
    # Assign deterministic synthetic probabilities across the 429 probability-sampled claims.
    spec = get_checker_spec("minicheck")
    rng = np.random.default_rng(123)
    res_map: dict[str, CheckerResult] = {}
    ns_map: dict[str, int] = {}
    for cid in bench.probability_sampled["claim_id"].astype(str):
        p = float(rng.uniform(0.05, 0.98))
        res_map[cid] = CheckerResult(
            cache_key="k",
            checker_id="minicheck",
            prompt_version=spec.prompt_version,
            claim_id=cid,
            evidence_sha256="abc",
            raw_prob=p,
            verdict="SUPPORTED" if p >= 0.5 else "INSUFFICIENT",
        )
        ns_map[cid] = 4

    row_orig, taus_orig = evaluate_five_fold_cv(
        bench=bench,
        experiment="test_cv",
        retriever_or_regime_id="bm25",
        checker_id="minicheck",
        results_by_claim=res_map,
        n_sents_by_claim=ns_map,
        threshold_mode="dev_tuned",
    )
    assert row_orig["n_claims"] == 429
    assert row_orig["n_false"] == 67
    assert len(taus_orig) == 5

    # 1. Perturb ONLY fold 0's test probabilities -> fold 0's tuned threshold MUST NOT change!
    orig_folds = bench.cv_folds(5)
    fold0_ids = set(orig_folds[0].test_df["claim_id"].astype(str))
    res_map_mut = dict(res_map)
    for cid in fold0_ids:
        res_map_mut[cid] = replace(res_map[cid], raw_prob=0.99, verdict="SUPPORTED")

    _, taus_prob_mut = evaluate_five_fold_cv(
        bench=bench,
        experiment="test_cv",
        retriever_or_regime_id="bm25",
        checker_id="minicheck",
        results_by_claim=res_map_mut,
        n_sents_by_claim=ns_map,
        threshold_mode="dev_tuned",
    )
    assert taus_prob_mut[0] == taus_orig[0]

    # 2. Perturb ONLY fold 0's test labels (holding fold partition fixed) -> fold 0's threshold MUST NOT change!
    mut_fold0_test = orig_folds[0].test_df.copy()
    mut_fold0_test.loc[mut_fold0_test["label"] == "TRUE", "label"] = "FALSE"
    mut_folds = [replace(orig_folds[0], test_df=mut_fold0_test), *orig_folds[1:]]
    _, taus_label_mut = evaluate_five_fold_cv(
        bench=bench,
        experiment="test_cv",
        retriever_or_regime_id="bm25",
        checker_id="minicheck",
        results_by_claim=res_map,
        n_sents_by_claim=ns_map,
        threshold_mode="dev_tuned",
        folds=mut_folds,
    )
    assert taus_label_mut[0] == taus_orig[0]


def test_checker_cache_deduplicates_identical_evidence_packs(tmp_path):
    cache = CheckerCache(tmp_path / "checker_cache.jsonl")
    spec = get_checker_spec("minicheck")
    calls: list[str] = []

    def fake_runner(misses):
        out = []
        for t in misses:
            calls.append(t.claim_id)
            sha = t.resolved_sha256()
            out.append(
                CheckerResult(
                    cache_key=make_checker_cache_key(spec.checker_id, spec.prompt_version, t.claim_id, sha),
                    checker_id=spec.checker_id,
                    prompt_version=spec.prompt_version,
                    claim_id=t.claim_id,
                    evidence_sha256=sha,
                    raw_prob=0.88,
                    verdict="SUPPORTED",
                )
            )
        return out

    # Same claim_id and identical sentence order across two retrievers -> only 1 runner call!
    t1 = CheckerTask("c1", "Ketoconazole inhibits CYP3A4", ("Ketoconazole inhibits CYP3A4.",))
    t2 = CheckerTask("c1", "Ketoconazole inhibits CYP3A4", ("Ketoconazole inhibits CYP3A4.",))
    t_empty = CheckerTask("c2", "Unrelated claim", ())

    results, est = score_tasks_with_checker("minicheck", [t1, t2, t_empty], cache, custom_runner=fake_runner)
    assert est["n_unique_misses"] == 1
    assert est["n_empty_packs"] == 1
    assert len(calls) == 1
    assert results[0].raw_prob == 0.88 and results[1].raw_prob == 0.88
    assert results[2].raw_prob == 0.0 and results[2].verdict == "INSUFFICIENT"

    # Reload cache from disk -> 0 new calls on replay.
    cache2 = CheckerCache(tmp_path / "checker_cache.jsonl")
    calls.clear()
    results2, est2 = score_tasks_with_checker("minicheck", [t1, t2], cache2, custom_runner=fake_runner)
    assert est2["n_cache_hits"] == 2
    assert est2["n_unique_misses"] == 0
    assert len(calls) == 0
    assert results2[0].raw_prob == 0.88


def test_failed_checker_call_not_cached(tmp_path):
    cache_path = tmp_path / "checker_cache.jsonl"
    cache = CheckerCache(cache_path)
    spec = get_checker_spec("gpt4o_mini_holistic")

    def failing_runner(misses):
        out = []
        for t in misses:
            sha = t.resolved_sha256()
            out.append(
                CheckerResult(
                    cache_key=make_checker_cache_key(spec.checker_id, spec.prompt_version, t.claim_id, sha),
                    checker_id=spec.checker_id,
                    prompt_version=spec.prompt_version,
                    claim_id=t.claim_id,
                    evidence_sha256=sha,
                    raw_prob=None,
                    verdict="",
                    reasoning="api_error: timeout",
                    failed=True,
                )
            )
        return out

    task = CheckerTask("c_fail", "Drug A inhibits CYP3A4", ("Evidence sentence.",))
    res, _ = score_tasks_with_checker("gpt4o_mini_holistic", [task], cache, custom_runner=failing_runner)
    assert res[0].failed is True
    assert len(cache) == 0
    assert not cache_path.exists()

    # Subsequent retry after recovery succeeds and caches cleanly.
    def ok_runner(misses):
        t = misses[0]
        sha = t.resolved_sha256()
        return [
            CheckerResult(
                cache_key=make_checker_cache_key(spec.checker_id, spec.prompt_version, t.claim_id, sha),
                checker_id=spec.checker_id,
                prompt_version=spec.prompt_version,
                claim_id=t.claim_id,
                evidence_sha256=sha,
                raw_prob=None,
                verdict="SUPPORTED",
                quote="Evidence sentence.",
                reasoning="Matches claim.",
                failed=False,
            )
        ]

    res2, est2 = score_tasks_with_checker("gpt4o_mini_holistic", [task], cache, custom_runner=ok_runner)
    assert est2["n_unique_misses"] == 1
    assert res2[0].failed is False
    assert res2[0].verdict == "SUPPORTED"
    assert len(cache) == 1


def test_output_csv_schemas_match_spec():
    # Exact required columns from Phase 2 Spec §10.1 & §10.2.
    assert "retriever_id" in CURATED_ABLATION_COLUMNS
    assert "delta_cov_vs_bm25" in CURATED_ABLATION_COLUMNS
    assert "mcnemar_p_vs_bm25" in CURATED_ABLATION_COLUMNS
    assert "coverage_pair_interaction" in CURATED_ABLATION_COLUMNS
    assert "cost_usd_per_1k" in CURATED_ABLATION_COLUMNS

    assert "regime_id" in PUBMED_COMPARISON_COLUMNS
    assert "delta_cov_vs_curated" in PUBMED_COMPARISON_COLUMNS
    assert "mcnemar_p_vs_curated" in PUBMED_COMPARISON_COLUMNS
    assert "mean_pubmed_sents_in_topk" in PUBMED_COMPARISON_COLUMNS
    assert "pct_pair_claims_with_evidence" in PUBMED_COMPARISON_COLUMNS

    assert CURATED_DIAGNOSTICS_COLUMNS == (
        "claim_id", "split", "super_split", "claim_type", "tier", "retriever_id", "top_k",
        "pool_size_raw", "pool_size_dedup", "truncated", "topk_set_changed_vs_bm25",
        "topk_order_changed_vs_bm25", "topk_jaccard_vs_bm25", "top1_changed_vs_bm25",
        "evidence_sha256", "latency_ms",
    )
    assert PUBMED_DIAGNOSTICS_COLUMNS == (
        "claim_id", "split", "super_split", "claim_type", "regime_id", "curated_tier",
        "curated_pool_size", "pubmed_articles_fetched", "epmc_articles_fetched",
        "epmc_oa_fulltext_articles", "pubmed_pool_size_dedup", "n_topk_total", "n_topk_curated",
        "n_topk_pubmed_abs", "n_topk_epmc_abs", "n_topk_epmc_fulltext", "contamination_filtered",
        "evidence_sha256", "latency_ms",
    )
    assert PREDICTIONS_COLUMNS == (
        "claim_id", "split", "super_split", "claim_type", "label", "retriever_or_regime_id",
        "checker_id", "threshold_mode", "threshold_value", "evidence_sha256", "n_sentences",
        "raw_prob", "verdict", "accepted", "flagged", "latency_sec", "cost_usd",
    )
    assert "mean_fold_threshold" in CV_SUMMARY_COLUMNS
    assert "std_fold_threshold" in CV_SUMMARY_COLUMNS
    assert "fold_cov_min" in CV_SUMMARY_COLUMNS
    assert "fold_prec_std" in CV_SUMMARY_COLUMNS
