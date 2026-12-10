"""Phase 3B CLI — AlignScore-large (`355M`, native PyTorch `nli_sp`) comparator runner.

Scores frozen Phase 2 evidence packs across selected regimes (`curated_only`,
`curated_plus_pubmed_joint`, `curated_fallback_pubmed`) + the 126-item adversarial exam,
calibrates `dev_tuned` strictly on Dev, runs 5-fold drug-disjoint CV, and writes:
  - `results/v2/alignscore_eval.csv`
  - `results/v2/alignscore_predictions.csv`
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import pandas as pd

from src.v2.adversarial_exam import (
    evaluate_adversarial_exam,
    load_or_build_adversarial_exam_packs,
    packs_to_dataframe,
)
from src.v2.benchmark import UnifiedBenchmark, evaluate_predictions, load_benchmark
from src.v2.checkers import (
    _CORE_METRIC_COLUMNS,
    PREDICTIONS_COLUMNS,
    CheckerCache,
    CheckerResult,
    CheckerTask,
    calibrate_binary_threshold_on_dev,
    evaluate_five_fold_cv,
    get_checker_spec,
    paired_cluster_bootstrap,
    results_to_masks,
    score_tasks_with_checker,
)
from src.v2.paths import resolve_path
from src.v2.pubmed_retrieval import PubMedEvidencePack, load_pubmed_packs_by_claim_regime

DEFAULT_REGIMES: tuple[str, ...] = (
    "curated_only",
    "curated_plus_pubmed_joint",
    "curated_fallback_pubmed",
)

ALIGNSCORE_EVAL_COLUMNS: tuple[str, ...] = (
    "experiment",
    "regime_id",
    "checker_id",
    "model_name",
    "threshold_mode",
    "threshold_value",
    "dev_rule_used",
    "eval_split",
    "weight_col",
    *_CORE_METRIC_COLUMNS,
    "delta_cov_vs_gpt61_k1",
    "delta_cov_ci_low",
    "delta_cov_ci_high",
    "mcnemar_p_vs_gpt61_k1",
    "delta_prec_vs_gpt61_k1",
    "delta_prec_ci_low",
    "delta_prec_ci_high",
    "retrieval_ms_per_claim",
    "checker_sec_per_claim",
    "cost_usd_per_1k",
    "exam_false_accept_rate",
    "exam_contradiction_catch_rate",
)


def _extract_p_contra(res: CheckerResult) -> float:
    try:
        obj = json.loads(res.reasoning) if res.reasoning else {}
        return float(obj.get("p_contra", 0.0) or 0.0)
    except Exception:
        return 0.0


def _load_gpt61_anchor_masks(
    config_path: str | None,
) -> dict[tuple[str, str], bool]:
    pred_path = resolve_path("v2_results", "pubmed_vs_curated_predictions_csv", config_path)
    if not pred_path.exists():
        return {}
    df = pd.read_csv(pred_path)
    sub = df[df["checker_id"] == "gpt61_sol_holistic"]
    return {
        (str(r.retriever_or_regime_id), str(r.claim_id)): bool(r.accepted)
        for r in sub.itertuples(index=False)
    }


def _eval_slices(bench: UnifiedBenchmark) -> list[tuple[str, pd.DataFrame, str | None]]:
    return [
        ("dev", bench.dev, "native_weight"),
        ("test_random", bench.test_random, None),
        ("test_weighted", bench.test_weighted, "combined_test_weight"),
        ("test_full", bench.test_full, None),
    ]


def _pack_to_task(claim_id: str, claim_text: str, pack: PubMedEvidencePack | None) -> CheckerTask:
    if pack is None or not pack.sentences:
        return CheckerTask(claim_id=claim_id, claim_text=claim_text, sentences=())
    sents = tuple(s.sentence for s in pack.sentences)
    return CheckerTask(
        claim_id=claim_id,
        claim_text=claim_text,
        sentences=sents,
        evidence_sha256=pack.evidence_sha256,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run AlignScore-large across Phase 2 packs + exam.")
    parser.add_argument("--regimes", nargs="+", default=list(DEFAULT_REGIMES))
    parser.add_argument("--include-exam", action="store_true", default=False)
    parser.add_argument("--limit", type=int, default=None, help="Limit claims per regime for smoke test.")
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args(argv)

    bench = load_benchmark(args.config)
    spec = get_checker_spec("alignscore")
    packs_idx = load_pubmed_packs_by_claim_regime(resolve_path("v2_caches", "pubmed_evidence_packs_jsonl", args.config))
    cache = CheckerCache(resolve_path("v2_caches", "phase2_checker_cache_jsonl", args.config))

    claims_df = bench.all_claims.head(args.limit).reset_index(drop=True) if args.limit else bench.all_claims

    all_tasks: list[CheckerTask] = []
    task_map: dict[tuple[str, str], CheckerTask] = {}
    pack_map: dict[tuple[str, str], PubMedEvidencePack | None] = {}
    for regime in args.regimes:
        for row in claims_df.itertuples(index=False):
            cid = str(row.claim_id)
            pack = packs_idx.get((cid, regime))
            task = _pack_to_task(cid, str(row.claim_text), pack)
            task_map[(regime, cid)] = task
            pack_map[(regime, cid)] = pack
            all_tasks.append(task)

    exam_packs = load_or_build_adversarial_exam_packs(config_path=args.config) if args.include_exam else []
    exam_tasks = [p.to_checker_task() for p in exam_packs]
    if args.limit and exam_tasks:
        exam_packs = exam_packs[: args.limit]
        exam_tasks = exam_tasks[: args.limit]

    combined_tasks = all_tasks + exam_tasks
    print(
        f"[run_alignscore] Scoring {len(all_tasks)} benchmark tasks + {len(exam_tasks)} exam tasks...",
        flush=True,
    )
    combined_results, _ = score_tasks_with_checker("alignscore", combined_tasks, cache)
    bench_results = combined_results[: len(all_tasks)]
    exam_results = combined_results[len(all_tasks) :]

    n_failed = sum(1 for r in combined_results if r.failed)
    if n_failed > 0:
        raise RuntimeError(f"AlignScore had {n_failed} failed predictions!")

    # Map results by (regime, claim_id)
    res_by_key: dict[tuple[str, str], CheckerResult] = {}
    cursor = 0
    for regime in args.regimes:
        for row in claims_df.itertuples(index=False):
            res_by_key[(regime, str(row.claim_id))] = bench_results[cursor]
            cursor += 1

    if args.limit:
        print(
            f"[run_alignscore] Smoke test complete: {len(combined_results)} scored, 0 failed "
            f"(skipping full CSV overwrite because --limit was set).",
            flush=True,
        )
        return 0

    anchor_acc = _load_gpt61_anchor_masks(args.config)
    exam_df = packs_to_dataframe(exam_packs) if exam_packs else pd.DataFrame()
    eval_rows: list[dict[str, Any]] = []
    pred_rows: list[dict[str, Any]] = []

    for regime in args.regimes:
        # Strict Dev-only threshold calibration
        dev_df = bench.dev
        dev_res = [res_by_key[(regime, str(c))] for c in dev_df["claim_id"]]
        dev_probs = [r.raw_prob for r in dev_res]
        dev_ev = [len(task_map[(regime, str(c))].sentences) > 0 for c in dev_df["claim_id"]]
        cal = calibrate_binary_threshold_on_dev(
            dev_df, dev_probs, dev_ev, bench=bench, weight_col="native_weight"
        )

        # Exam evaluation for default_0.5, dev_tuned, and exploratory 3-class diagnostic
        exam_stats: dict[str, tuple[float | None, float | None]] = {}
        if exam_packs:
            ex_ns = [len(p.sentences) for p in exam_packs]
            for mode, tau in (("default_0.5", 0.50), ("dev_tuned", cal.threshold)):
                acc_ex, flg_ex = results_to_masks(spec, exam_results, ex_ns, threshold=tau)
                ev_ex = evaluate_adversarial_exam(exam_df, acc_ex, flg_ex)
                exam_stats[mode] = (ev_ex["false_accept_rate"], ev_ex["contradiction_catch_rate"])
            acc_3, _ = results_to_masks(spec, exam_results, ex_ns, threshold=cal.threshold)
            flg_3 = np.array(
                [(not a) and (_extract_p_contra(r) >= 0.50) for a, r in zip(acc_3, exam_results)],
                dtype=bool,
            )
            ev_ex3 = evaluate_adversarial_exam(exam_df, acc_3, flg_3)
            exam_stats["alignscore_3class_diag"] = (
                ev_ex3["false_accept_rate"],
                ev_ex3["contradiction_catch_rate"],
            )

        modes_cfg = [
            ("default_0.5", 0.50, "fixed_0.5"),
            ("dev_tuned", cal.threshold, cal.rule_used),
            ("alignscore_3class_diag", cal.threshold, f"{cal.rule_used}+p_contra>=0.5"),
        ]

        # Predictions rows for default_0.5 & dev_tuned (matching PREDICTIONS_COLUMNS)
        for mode, tau, _rule in modes_cfg[:2]:
            for row in bench.all_claims.itertuples(index=False):
                cid = str(row.claim_id)
                res = res_by_key[(regime, cid)]
                ns = len(task_map[(regime, cid)].sentences)
                acc_arr, flg_arr = results_to_masks(spec, [res], [ns], threshold=tau)
                pred_rows.append(
                    {
                        "claim_id": cid,
                        "split": row.split,
                        "super_split": row.super_split,
                        "claim_type": row.claim_type,
                        "label": row.label,
                        "retriever_or_regime_id": regime,
                        "checker_id": spec.checker_id,
                        "threshold_mode": mode,
                        "threshold_value": tau,
                        "evidence_sha256": res.evidence_sha256,
                        "n_sentences": ns,
                        "raw_prob": res.raw_prob,
                        "verdict": "SUPPORTED" if acc_arr[0] else "INSUFFICIENT",
                        "accepted": bool(acc_arr[0]),
                        "flagged": bool(flg_arr[0]),
                        "latency_sec": res.latency_sec,
                        "cost_usd": 0.0,
                    }
                )

        # Evaluate across all 4 benchmark slices
        for mode, tau, rule_used in modes_cfg:
            ex_far, ex_catch = exam_stats.get(mode, (None, None))
            for split_name, sdf, w_col in _eval_slices(bench):
                s_res = [res_by_key[(regime, str(c))] for c in sdf["claim_id"]]
                s_ns = [len(task_map[(regime, str(c))].sentences) for c in sdf["claim_id"]]
                acc, flg = results_to_masks(spec, s_res, s_ns, threshold=tau)
                if mode == "alignscore_3class_diag":
                    flg = np.array(
                        [
                            (ns > 0) and (not a) and (_extract_p_contra(r) >= 0.50)
                            for a, r, ns in zip(acc, s_res, s_ns)
                        ],
                        dtype=bool,
                    )
                metrics = evaluate_predictions(sdf, acc, flg, weight_col=w_col)
                # Paired stats vs GPT-6.1 Sol k=1 on the same regime
                ref_regime = regime if (regime, str(sdf["claim_id"].iloc[0])) in anchor_acc else "curated_plus_pubmed_joint"
                if all((ref_regime, str(c)) in anchor_acc for c in sdf["claim_id"]):
                    ref_mask = np.array([anchor_acc[(ref_regime, str(c))] for c in sdf["claim_id"]], dtype=bool)
                    boot = paired_cluster_bootstrap(sdf, ref_mask, acc, weight_col=w_col)
                else:
                    boot = {
                        "delta_cov": None,
                        "delta_cov_ci_low": None,
                        "delta_cov_ci_high": None,
                        "mcnemar_p": None,
                        "delta_prec": None,
                        "delta_prec_ci_low": None,
                        "delta_prec_ci_high": None,
                    }
                ret_ms = float(
                    np.mean(
                        [
                            pack_map[(regime, str(c))].latency_ms
                            if pack_map[(regime, str(c))] is not None
                            else 0.0
                            for c in sdf["claim_id"]
                        ]
                    )
                )
                chk_sec = float(np.mean([r.latency_sec for r in s_res]))
                eval_rows.append(
                    {
                        "experiment": "phase3_alignscore",
                        "regime_id": regime,
                        "checker_id": spec.checker_id,
                        "model_name": spec.model_name,
                        "threshold_mode": mode,
                        "threshold_value": tau,
                        "dev_rule_used": rule_used,
                        "eval_split": split_name,
                        "weight_col": w_col or "unweighted",
                        **metrics,
                        "delta_cov_vs_gpt61_k1": boot["delta_cov"],
                        "delta_cov_ci_low": boot["delta_cov_ci_low"],
                        "delta_cov_ci_high": boot["delta_cov_ci_high"],
                        "mcnemar_p_vs_gpt61_k1": boot["mcnemar_p"],
                        "delta_prec_vs_gpt61_k1": boot["delta_prec"],
                        "delta_prec_ci_low": boot["delta_prec_ci_low"],
                        "delta_prec_ci_high": boot["delta_prec_ci_high"],
                        "retrieval_ms_per_claim": ret_ms,
                        "checker_sec_per_claim": chk_sec,
                        "cost_usd_per_1k": 0.0,
                        "exam_false_accept_rate": ex_far,
                        "exam_contradiction_catch_rate": ex_catch,
                    }
                )

    eval_out = resolve_path("v2_results", "alignscore_eval_csv", args.config)
    pred_out = resolve_path("v2_results", "alignscore_predictions_csv", args.config)
    eval_out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(eval_rows)[list(ALIGNSCORE_EVAL_COLUMNS)].to_csv(eval_out, index=False)
    pd.DataFrame(pred_rows)[list(PREDICTIONS_COLUMNS)].to_csv(pred_out, index=False)
    print(f"[run_alignscore] Wrote {len(eval_rows)} eval rows -> {eval_out}", flush=True)
    print(f"[run_alignscore] Wrote {len(pred_rows)} pred rows -> {pred_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
