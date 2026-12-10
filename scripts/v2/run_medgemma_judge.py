"""Phase 3B CLI — MedGemma-4B Judge (evidence-grounded & closed-book, HF or Ollama).

Runs `medgemma_4b_holistic` on frozen Phase 2 evidence packs + 126-item adversarial exam and/or
`medgemma_4b_closed_book` (zero evidence) across all 459 claims, writing:
  - `results/v2/medgemma_eval.csv`
  - `results/v2/medgemma_predictions.csv`
"""

from __future__ import annotations

import argparse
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
    get_checker_spec,
    paired_cluster_bootstrap,
    results_to_masks,
    score_tasks_with_checker,
)
from src.v2.paths import resolve_path
from src.v2.phase3_models import (
    CLOSED_BOOK_EVIDENCE_SHA256,
    DEFAULT_MEDGEMMA_OLLAMA_MODEL,
    MedGemmaRunner,
    resolve_medgemma_backend,
)
from src.v2.pubmed_retrieval import PubMedEvidencePack, load_pubmed_packs_by_claim_regime

DEFAULT_REGIMES: tuple[str, ...] = (
    "curated_only",
    "curated_plus_pubmed_joint",
    "curated_fallback_pubmed",
)

MEDGEMMA_EVAL_COLUMNS: tuple[str, ...] = (
    "experiment",
    "regime_id",
    "checker_id",
    "model_name",
    "backend_used",
    "threshold_mode",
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


def _load_gpt61_anchor_masks(config_path: str | None) -> dict[tuple[str, str], bool]:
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
    return CheckerTask(
        claim_id=claim_id,
        claim_text=claim_text,
        sentences=tuple(s.sentence for s in pack.sentences),
        evidence_sha256=pack.evidence_sha256,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run MedGemma-4B grounded & closed-book judge.")
    parser.add_argument("--backend", choices=["auto", "transformers", "ollama"], default="auto")
    parser.add_argument("--ollama-model", type=str, default=DEFAULT_MEDGEMMA_OLLAMA_MODEL)
    parser.add_argument("--modes", nargs="+", choices=["grounded", "closed_book"], default=["grounded", "closed_book"])
    parser.add_argument("--regimes", nargs="+", default=list(DEFAULT_REGIMES))
    parser.add_argument("--include-exam", action="store_true", default=False)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args(argv)

    bench = load_benchmark(args.config)
    packs_idx = load_pubmed_packs_by_claim_regime(resolve_path("v2_caches", "pubmed_evidence_packs_jsonl", args.config))
    p2_cache = CheckerCache(resolve_path("v2_caches", "phase2_checker_cache_jsonl", args.config))
    cb_cache = CheckerCache(resolve_path("v2_caches", "phase3_medgemma_cache_jsonl", args.config))

    claims_df = bench.all_claims.head(args.limit).reset_index(drop=True) if args.limit else bench.all_claims
    anchor_acc = _load_gpt61_anchor_masks(args.config)

    eval_rows: list[dict[str, Any]] = []
    pred_rows: list[dict[str, Any]] = []
    total_failed = 0

    if "grounded" in args.modes:
        spec_g = get_checker_spec("medgemma_4b_holistic")
        tasks_g: list[CheckerTask] = []
        task_map_g: dict[tuple[str, str], CheckerTask] = {}
        pack_map_g: dict[tuple[str, str], PubMedEvidencePack | None] = {}
        for regime in args.regimes:
            for row in claims_df.itertuples(index=False):
                cid = str(row.claim_id)
                pack = packs_idx.get((cid, regime))
                t = _pack_to_task(cid, str(row.claim_text), pack)
                task_map_g[(regime, cid)] = t
                pack_map_g[(regime, cid)] = pack
                tasks_g.append(t)

        exam_packs = load_or_build_adversarial_exam_packs(config_path=args.config) if args.include_exam else []
        if args.limit and exam_packs:
            exam_packs = exam_packs[: args.limit]
        exam_tasks = [p.to_checker_task() for p in exam_packs]
        all_g_tasks = tasks_g + exam_tasks

        backend_used_g = resolve_medgemma_backend(args.backend)

        def _run_g(misses: list[CheckerTask]) -> list[CheckerResult]:
            nonlocal backend_used_g
            with MedGemmaRunner(
                mode="grounded",
                backend=args.backend,
                ollama_model=args.ollama_model,
                batch_size=args.batch_size,
            ) as runner:
                backend_used_g = runner.resolved_backend
                return runner.score_batch(misses, on_result=p2_cache.put)

        all_g_res, _ = score_tasks_with_checker(
            "medgemma_4b_holistic",
            all_g_tasks,
            p2_cache,
            custom_runner=_run_g,
        )
        g_bench_res = all_g_res[: len(tasks_g)]
        g_exam_res = all_g_res[len(tasks_g) :]
        n_fail_g = sum(1 for r in all_g_res if r.failed)
        total_failed += n_fail_g
        print(
            f"[run_medgemma_judge] grounded ({backend_used_g}): scored={len(all_g_res)}, failed={n_fail_g}",
            flush=True,
        )

        if not args.limit:
            res_by_key_g: dict[tuple[str, str], CheckerResult] = {}
            cur = 0
            for regime in args.regimes:
                for row in bench.all_claims.itertuples(index=False):
                    res_by_key_g[(regime, str(row.claim_id))] = g_bench_res[cur]
                    cur += 1

            ex_far = ex_catch = None
            if exam_packs:
                ex_ns = [len(p.sentences) for p in exam_packs]
                acc_ex, flg_ex = results_to_masks(spec_g, g_exam_res, ex_ns)
                ev_ex = evaluate_adversarial_exam(packs_to_dataframe(exam_packs), acc_ex, flg_ex)
                ex_far, ex_catch = ev_ex["false_accept_rate"], ev_ex["contradiction_catch_rate"]

            for regime in args.regimes:
                for row in bench.all_claims.itertuples(index=False):
                    cid = str(row.claim_id)
                    res = res_by_key_g[(regime, cid)]
                    ns = len(task_map_g[(regime, cid)].sentences)
                    acc_a, flg_a = results_to_masks(spec_g, [res], [ns])
                    pred_rows.append(
                        {
                            "claim_id": cid,
                            "split": row.split,
                            "super_split": row.super_split,
                            "claim_type": row.claim_type,
                            "label": row.label,
                            "retriever_or_regime_id": regime,
                            "checker_id": spec_g.checker_id,
                            "threshold_mode": "discrete_3class",
                            "threshold_value": np.nan,
                            "evidence_sha256": res.evidence_sha256,
                            "n_sentences": ns,
                            "raw_prob": np.nan,
                            "verdict": res.verdict,
                            "accepted": bool(acc_a[0]),
                            "flagged": bool(flg_a[0]),
                            "latency_sec": res.latency_sec,
                            "cost_usd": 0.0,
                        }
                    )

                for split_name, sdf, w_col in _eval_slices(bench):
                    s_res = [res_by_key_g[(regime, str(c))] for c in sdf["claim_id"]]
                    s_ns = [len(task_map_g[(regime, str(c))].sentences) for c in sdf["claim_id"]]
                    acc, flg = results_to_masks(spec_g, s_res, s_ns)
                    metrics = evaluate_predictions(sdf, acc, flg, weight_col=w_col)
                    ref_regime = (
                        regime
                        if (regime, str(sdf["claim_id"].iloc[0])) in anchor_acc
                        else "curated_plus_pubmed_joint"
                    )
                    if all((ref_regime, str(c)) in anchor_acc for c in sdf["claim_id"]):
                        ref_m = np.array([anchor_acc[(ref_regime, str(c))] for c in sdf["claim_id"]], dtype=bool)
                        boot = paired_cluster_bootstrap(sdf, ref_m, acc, weight_col=w_col)
                    else:
                        boot = {k: None for k in ("delta_cov", "delta_cov_ci_low", "delta_cov_ci_high", "mcnemar_p", "delta_prec", "delta_prec_ci_low", "delta_prec_ci_high")}
                    ret_ms = float(
                        np.mean(
                            [
                                pack_map_g[(regime, str(c))].latency_ms
                                if pack_map_g[(regime, str(c))] is not None
                                else 0.0
                                for c in sdf["claim_id"]
                            ]
                        )
                    )
                    eval_rows.append(
                        {
                            "experiment": "phase3_medgemma",
                            "regime_id": regime,
                            "checker_id": spec_g.checker_id,
                            "model_name": spec_g.model_name,
                            "backend_used": backend_used_g,
                            "threshold_mode": "discrete_3class",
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
                            "checker_sec_per_claim": float(np.mean([r.latency_sec for r in s_res])),
                            "cost_usd_per_1k": 0.0,
                            "exam_false_accept_rate": ex_far,
                            "exam_contradiction_catch_rate": ex_catch,
                        }
                    )

    if "closed_book" in args.modes:
        spec_cb = get_checker_spec("medgemma_4b_closed_book")
        tasks_cb = [
            CheckerTask(
                claim_id=str(row.claim_id),
                claim_text=str(row.claim_text),
                sentences=(),
                evidence_sha256=CLOSED_BOOK_EVIDENCE_SHA256,
            )
            for row in claims_df.itertuples(index=False)
        ]
        backend_used_cb = resolve_medgemma_backend(args.backend)

        def _run_cb(misses: list[CheckerTask]) -> list[CheckerResult]:
            nonlocal backend_used_cb
            with MedGemmaRunner(
                mode="closed_book",
                backend=args.backend,
                ollama_model=args.ollama_model,
                batch_size=args.batch_size,
            ) as runner:
                backend_used_cb = runner.resolved_backend
                return runner.score_batch(misses, on_result=cb_cache.put)

        cb_res, _ = score_tasks_with_checker(
            "medgemma_4b_closed_book",
            tasks_cb,
            cb_cache,
            custom_runner=_run_cb,
        )
        n_fail_cb = sum(1 for r in cb_res if r.failed)
        total_failed += n_fail_cb
        print(
            f"[run_medgemma_judge] closed_book ({backend_used_cb}): scored={len(cb_res)}, failed={n_fail_cb}",
            flush=True,
        )

        if not args.limit:
            res_by_cid_cb = {str(r.claim_id): r for r in cb_res}
            for row in bench.all_claims.itertuples(index=False):
                cid = str(row.claim_id)
                res = res_by_cid_cb[cid]
                acc_a, flg_a = results_to_masks(spec_cb, [res], [0])
                pred_rows.append(
                    {
                        "claim_id": cid,
                        "split": row.split,
                        "super_split": row.super_split,
                        "claim_type": row.claim_type,
                        "label": row.label,
                        "retriever_or_regime_id": "closed_book",
                        "checker_id": spec_cb.checker_id,
                        "threshold_mode": "discrete_3class",
                        "threshold_value": np.nan,
                        "evidence_sha256": CLOSED_BOOK_EVIDENCE_SHA256,
                        "n_sentences": 0,
                        "raw_prob": np.nan,
                        "verdict": res.verdict,
                        "accepted": bool(acc_a[0]),
                        "flagged": bool(flg_a[0]),
                        "latency_sec": res.latency_sec,
                        "cost_usd": 0.0,
                    }
                )

            for split_name, sdf, w_col in _eval_slices(bench):
                s_res = [res_by_cid_cb[str(c)] for c in sdf["claim_id"]]
                acc, flg = results_to_masks(spec_cb, s_res, [0] * len(s_res))
                metrics = evaluate_predictions(sdf, acc, flg, weight_col=w_col)
                if all(("curated_plus_pubmed_joint", str(c)) in anchor_acc for c in sdf["claim_id"]):
                    ref_m = np.array(
                        [anchor_acc[("curated_plus_pubmed_joint", str(c))] for c in sdf["claim_id"]],
                        dtype=bool,
                    )
                    boot = paired_cluster_bootstrap(sdf, ref_m, acc, weight_col=w_col)
                else:
                    boot = {k: None for k in ("delta_cov", "delta_cov_ci_low", "delta_cov_ci_high", "mcnemar_p", "delta_prec", "delta_prec_ci_low", "delta_prec_ci_high")}
                eval_rows.append(
                    {
                        "experiment": "phase3_medgemma",
                        "regime_id": "closed_book",
                        "checker_id": spec_cb.checker_id,
                        "model_name": spec_cb.model_name,
                        "backend_used": backend_used_cb,
                        "threshold_mode": "discrete_3class",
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
                        "retrieval_ms_per_claim": 0.0,
                        "checker_sec_per_claim": float(np.mean([r.latency_sec for r in s_res])),
                        "cost_usd_per_1k": 0.0,
                        "exam_false_accept_rate": None,
                        "exam_contradiction_catch_rate": None,
                    }
                )

    if total_failed > 0:
        raise RuntimeError(f"MedGemma judge had {total_failed} unrecovered parse/runtime failures!")

    if args.limit:
        print("[run_medgemma_judge] Smoke test complete (skipping full CSV overwrite due to --limit).", flush=True)
        return 0

    eval_out = resolve_path("v2_results", "medgemma_eval_csv", args.config)
    pred_out = resolve_path("v2_results", "medgemma_predictions_csv", args.config)
    eval_out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(eval_rows)[list(MEDGEMMA_EVAL_COLUMNS)].to_csv(eval_out, index=False)
    pd.DataFrame(pred_rows)[list(PREDICTIONS_COLUMNS)].to_csv(pred_out, index=False)
    print(f"[run_medgemma_judge] Wrote {len(eval_rows)} eval rows -> {eval_out}", flush=True)
    print(f"[run_medgemma_judge] Wrote {len(pred_rows)} pred rows -> {pred_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
