"""Phase 3C CLI — Reasoning-Model Judge with Self-Consistency (GPT-6.1 Sol, k=5).

Reuses 100% of Phase 2's cached `gpt61_sol_holistic` (`s=0`) verdicts from
`phase2_checker_cache.jsonl`, bills only missing `s=1..k-1` samples (and `k=1` on the 126-item
adversarial exam), and exports:
  - `results/v2/reasoning_sc_eval.csv`
  - `results/v2/reasoning_sc_predictions.csv`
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
    CheckerCache,
    CheckerTask,
    paired_cluster_bootstrap,
)
from src.v2.paths import resolve_path
from src.v2.pubmed_retrieval import PubMedEvidencePack, load_pubmed_packs_by_claim_regime
from src.v2.reasoning_sc import (
    REASONING_SC_CHECKER_ID,
    REASONING_SC_EVAL_COLUMNS,
    REASONING_SC_MODEL,
    REASONING_SC_RULES,
    ReasoningSample,
    ReasoningSCCache,
    aggregate_sc_votes,
    compute_binary_auroc,
    compute_vote_diagnostics,
    run_reasoning_sc_tasks,
    select_dev_calibration_subset,
)

DEFAULT_REGIMES: tuple[str, ...] = ("curated_only", "curated_plus_pubmed_joint")
BUDGET_WARN_USD = 4.80

REASONING_SC_PRED_COLUMNS: tuple[str, ...] = (
    "claim_id",
    "split",
    "super_split",
    "claim_type",
    "label",
    "regime_id",
    "checker_id",
    "consensus_rule",
    "k_samples",
    "evidence_sha256",
    "n_sentences",
    "verdict",
    "accepted",
    "flagged",
    "agreement_rate",
    "vote_entropy",
    "p_support_votes",
    "p_contra_votes",
    "total_latency_sec",
    "parallel_wall_sec",
    "total_cost_usd",
)


def _pack_to_task(claim_id: str, claim_text: str, pack: PubMedEvidencePack | None) -> CheckerTask:
    if pack is None or not pack.sentences:
        return CheckerTask(claim_id=claim_id, claim_text=claim_text, sentences=())
    return CheckerTask(
        claim_id=claim_id,
        claim_text=claim_text,
        sentences=tuple(s.sentence for s in pack.sentences),
        evidence_sha256=pack.evidence_sha256,
    )


def _eval_slices_for_regime(
    bench: UnifiedBenchmark,
    dev_df: pd.DataFrame,
    include_dev: bool,
) -> list[tuple[str, pd.DataFrame, str | None]]:
    slices: list[tuple[str, pd.DataFrame, str | None]] = []
    if include_dev:
        w_col = "native_weight" if len(dev_df) == len(bench.dev) else None
        slices.append(("dev" if len(dev_df) == len(bench.dev) else "dev_cal60", dev_df, w_col))
    slices.extend(
        [
            ("test_random", bench.test_random, None),
            ("test_weighted", bench.test_weighted, "combined_test_weight"),
            ("test_full", bench.test_full, None),
        ]
    )
    return slices


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run GPT-6.1 Sol self-consistency (k=5).")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--dev-mode", choices=["full", "stratified60"], default="full")
    parser.add_argument("--regimes", nargs="+", default=list(DEFAULT_REGIMES))
    parser.add_argument(
        "--dev-regimes",
        nargs="+",
        default=None,
        help="Regimes to score on Dev (defaults to curated_plus_pubmed_joint if present).",
    )
    parser.add_argument("--include-exam", action="store_true", default=False)
    parser.add_argument("--estimate-only", action="store_true", default=False)
    parser.add_argument("--max-workers", type=int, default=6)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--yes-over-budget", action="store_true", default=False)
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args(argv)

    bench = load_benchmark(args.config)
    packs_idx = load_pubmed_packs_by_claim_regime(resolve_path("v2_caches", "pubmed_evidence_packs_jsonl", args.config))
    p2_cache = CheckerCache(resolve_path("v2_caches", "phase2_checker_cache_jsonl", args.config))
    sc_cache = ReasoningSCCache(resolve_path("v2_caches", "phase3_reasoning_sc_cache_jsonl", args.config))

    dev_df = bench.dev if args.dev_mode == "full" else select_dev_calibration_subset(bench, n_target=60, seed=42)
    test_df = bench.test_full
    if args.limit:
        dev_df = dev_df.head(args.limit).reset_index(drop=True)
        test_df = test_df.head(args.limit).reset_index(drop=True)

    dev_regimes = (
        set(args.dev_regimes)
        if args.dev_regimes is not None
        else ({"curated_plus_pubmed_joint"} if "curated_plus_pubmed_joint" in args.regimes else {args.regimes[-1]})
    )

    tasks_with_k: list[tuple[CheckerTask, int]] = []
    task_index: list[tuple[str, str, str]] = []  # (kind, regime_or_exam, claim_id)
    task_map: dict[tuple[str, str], CheckerTask] = {}

    for regime in args.regimes:
        dfs_for_regime = [test_df]
        if regime in dev_regimes:
            dfs_for_regime.insert(0, dev_df)
        for df_part in dfs_for_regime:
            for row in df_part.itertuples(index=False):
                cid = str(row.claim_id)
                pack = packs_idx.get((cid, regime))
                task = _pack_to_task(cid, str(row.claim_text), pack)
                task_map[(regime, cid)] = task
                tasks_with_k.append((task, int(args.k)))
                task_index.append(("bench", regime, cid))

    exam_packs = load_or_build_adversarial_exam_packs(config_path=args.config) if args.include_exam else []
    if args.limit and exam_packs:
        exam_packs = exam_packs[: args.limit]
    for p in exam_packs:
        tasks_with_k.append((p.to_checker_task(), 1))
        task_index.append(("exam", "adversarial_exam", p.item_id))

    # Always run estimate first (0 API calls).
    _, est = run_reasoning_sc_tasks(tasks_with_k, sc_cache, phase2_cache=p2_cache, estimate_only=True)
    print(
        f"[run_reasoning_sc] Estimate (k={args.k}, dev_mode={args.dev_mode}, regimes={args.regimes}, "
        f"include_exam={args.include_exam}):\n"
        f"  task_entries={est['n_task_entries']} | empty_packs={est['n_empty_packs']} | "
        f"phase2_s0_reused={est['n_phase2_s0_reused']} | sc_cache_hits={est['n_sc_cache_hits']}\n"
        f"  unique_new_api_calls={est['n_unique_api_calls']} | "
        f"est_in_tok={est['est_input_tokens']:,} | est_out_tok={est['est_output_tokens']:,} | "
        f"est_cost_usd=${est['est_cost_usd']:.2f}",
        flush=True,
    )
    if args.estimate_only:
        return 0
    if est["est_cost_usd"] > BUDGET_WARN_USD and not args.yes_over_budget:
        raise RuntimeError(
            f"Projected spend ${est['est_cost_usd']:.2f} exceeds ${BUDGET_WARN_USD:.2f} safety guard. "
            "Pass --yes-over-budget after confirming with the user."
        )

    aligned_samples, _ = run_reasoning_sc_tasks(
        tasks_with_k,
        sc_cache,
        phase2_cache=p2_cache,
        estimate_only=False,
        max_workers=args.max_workers,
    )

    n_failed = sum(1 for sl in aligned_samples for s in sl if s.failed)
    if n_failed > 0:
        raise RuntimeError(f"Reasoning SC had {n_failed} failed sample calls!")

    # Summarize unique cached sample spend (new openai_api calls vs Phase 2 s=0 reused)
    uniq_samples: dict[str, ReasoningSample] = {}
    for sl in aligned_samples:
        for s in sl:
            uniq_samples.setdefault(s.cache_key, s)
    new_api_samples = [s for s in uniq_samples.values() if s.source == "openai_api"]
    p2_reused_samples = [s for s in uniq_samples.values() if s.source == "phase2_cache"]
    print(
        f"[run_reasoning_sc] Completed 0 failures | unique_samples={len(uniq_samples)} "
        f"(new_openai_api={len(new_api_samples)}, actual_new_cost=${sum(s.cost_usd for s in new_api_samples):.4f}; "
        f"phase2_s0_reused={len(p2_reused_samples)}, reused_cost=${sum(s.cost_usd for s in p2_reused_samples):.4f})",
        flush=True,
    )

    samples_by_key: dict[tuple[str, str], list[ReasoningSample]] = {}
    exam_samples: dict[str, list[ReasoningSample]] = {}
    for (kind, regime, cid), sl in zip(task_index, aligned_samples):
        if kind == "bench":
            samples_by_key[(regime, cid)] = sl
        else:
            exam_samples[cid] = sl

    if args.limit:
        print("[run_reasoning_sc] Smoke test complete (skipping CSV write due to --limit).", flush=True)
        return 0

    eval_rows: list[dict[str, Any]] = []
    pred_rows: list[dict[str, Any]] = []

    for regime in args.regimes:
        inc_dev = regime in dev_regimes
        all_regime_df = (
            pd.concat([dev_df, test_df], ignore_index=True) if inc_dev else test_df.copy()
        )

        # Predictions per rule
        for rule in REASONING_SC_RULES:
            k_eff = 1 if rule == "k1" else int(args.k)
            for row in all_regime_df.itertuples(index=False):
                cid = str(row.claim_id)
                sl = samples_by_key[(regime, cid)]
                task = task_map[(regime, cid)]
                ns = len(task.sentences)
                used = sl[:k_eff] if ns > 0 else []
                verdicts = [s.verdict for s in used]
                agg = aggregate_sc_votes(verdicts, rule) if ns > 0 else "INSUFFICIENT"
                diag = compute_vote_diagnostics(verdicts) if ns > 0 else compute_vote_diagnostics([])
                tot_lat = float(sum(s.latency_sec for s in used))
                par_lat = float(max((s.latency_sec for s in used), default=0.0))
                tot_cost = float(sum(s.cost_usd for s in used))
                pred_rows.append(
                    {
                        "claim_id": cid,
                        "split": row.split,
                        "super_split": row.super_split,
                        "claim_type": row.claim_type,
                        "label": row.label,
                        "regime_id": regime,
                        "checker_id": REASONING_SC_CHECKER_ID,
                        "consensus_rule": rule,
                        "k_samples": k_eff,
                        "evidence_sha256": task.resolved_sha256(),
                        "n_sentences": ns,
                        "verdict": agg,
                        "accepted": agg == "SUPPORTED",
                        "flagged": agg == "CONTRADICTED",
                        "agreement_rate": diag["agreement_rate"],
                        "vote_entropy": diag["vote_entropy"],
                        "p_support_votes": diag["p_support_votes"],
                        "p_contra_votes": diag["p_contra_votes"],
                        "total_latency_sec": tot_lat,
                        "parallel_wall_sec": par_lat,
                        "total_cost_usd": tot_cost,
                    }
                )

        # Evaluate slices
        for split_name, sdf, w_col in _eval_slices_for_regime(bench, dev_df, include_dev=inc_dev):
            # Reference k=1 mask on this slice
            k1_acc = np.array(
                [
                    (len(task_map[(regime, str(c))].sentences) > 0)
                    and (aggregate_sc_votes([s.verdict for s in samples_by_key[(regime, str(c))][:1]], "k1") == "SUPPORTED")
                    for c in sdf["claim_id"]
                ],
                dtype=bool,
            )

            # Vote entropy & p_contra AUROC separating gold FALSE vs TRUE among claims with evidence
            ev_rows = [
                (str(r.claim_id), str(r.label))
                for r in sdf.itertuples(index=False)
                if len(task_map[(regime, str(r.claim_id))].sentences) > 0
                and str(r.label) in ("TRUE", "FALSE")
            ]
            if ev_rows:
                y_false = [1 if lbl == "FALSE" else 0 for _, lbl in ev_rows]
                ent_scores = [
                    compute_vote_diagnostics([s.verdict for s in samples_by_key[(regime, cid)]])["vote_entropy"]
                    for cid, _ in ev_rows
                ]
                con_scores = [
                    compute_vote_diagnostics([s.verdict for s in samples_by_key[(regime, cid)]])["p_contra_votes"]
                    for cid, _ in ev_rows
                ]
                ent_auroc = compute_binary_auroc(y_false, ent_scores)
                con_auroc = compute_binary_auroc(y_false, con_scores)
            else:
                ent_auroc = con_auroc = None

            for rule in REASONING_SC_RULES:
                k_eff = 1 if rule == "k1" else int(args.k)
                acc = np.zeros(len(sdf), dtype=bool)
                flg = np.zeros(len(sdf), dtype=bool)
                ents: list[float] = []
                agrs: list[float] = []
                lats: list[float] = []
                par_lats: list[float] = []
                costs: list[float] = []
                for idx, cid in enumerate(sdf["claim_id"].astype(str)):
                    ns = len(task_map[(regime, cid)].sentences)
                    used = samples_by_key[(regime, cid)][:k_eff] if ns > 0 else []
                    verdicts = [s.verdict for s in used]
                    agg = aggregate_sc_votes(verdicts, rule) if ns > 0 else "INSUFFICIENT"
                    acc[idx] = agg == "SUPPORTED"
                    flg[idx] = agg == "CONTRADICTED"
                    if ns > 0:
                        diag = compute_vote_diagnostics(verdicts)
                        ents.append(diag["vote_entropy"])
                        agrs.append(diag["agreement_rate"])
                    lats.append(float(sum(s.latency_sec for s in used)))
                    par_lats.append(float(max((s.latency_sec for s in used), default=0.0)))
                    costs.append(float(sum(s.cost_usd for s in used)))

                metrics = evaluate_predictions(sdf, acc, flg, weight_col=w_col)
                boot = paired_cluster_bootstrap(sdf, k1_acc, acc, weight_col=w_col)
                eval_rows.append(
                    {
                        "experiment": "phase3_reasoning_sc",
                        "regime_id": regime,
                        "checker_id": REASONING_SC_CHECKER_ID,
                        "model_name": REASONING_SC_MODEL,
                        "k_samples": k_eff,
                        "consensus_rule": rule,
                        "eval_split": split_name,
                        "weight_col": w_col or "unweighted",
                        **metrics,
                        "delta_cov_vs_k1": boot["delta_cov"],
                        "delta_cov_ci_low": boot["delta_cov_ci_low"],
                        "delta_cov_ci_high": boot["delta_cov_ci_high"],
                        "mcnemar_p_vs_k1": boot["mcnemar_p"],
                        "delta_prec_vs_k1": boot["delta_prec"],
                        "delta_prec_ci_low": boot["delta_prec_ci_low"],
                        "delta_prec_ci_high": boot["delta_prec_ci_high"],
                        "vote_entropy_mean": (float(np.mean(ents)) if ents else 0.0),
                        "agreement_rate_mean": (float(np.mean(agrs)) if agrs else 1.0),
                        "entropy_auroc_false_vs_true": ent_auroc,
                        "p_contra_auroc_false_vs_true": con_auroc,
                        "checker_sec_per_claim": float(np.mean(lats)),
                        "parallel_wall_sec_per_claim": float(np.mean(par_lats)),
                        "cost_usd_per_1k": float(1000.0 * np.sum(costs) / max(len(sdf), 1)),
                    }
                )

    if exam_packs:
        ex_acc = np.array(
            [
                aggregate_sc_votes([s.verdict for s in exam_samples[p.item_id][:1]], "k1") == "SUPPORTED"
                for p in exam_packs
            ],
            dtype=bool,
        )
        ex_flg = np.array(
            [
                aggregate_sc_votes([s.verdict for s in exam_samples[p.item_id][:1]], "k1") == "CONTRADICTED"
                for p in exam_packs
            ],
            dtype=bool,
        )
        ex_ev = evaluate_adversarial_exam(
            packs_to_dataframe(exam_packs),
            ex_acc,
            ex_flg,
            comparator_id="gpt61_sol_holistic",
            model_name=REASONING_SC_MODEL,
            threshold_or_rule="k1",
        )
        print(
            f"[run_reasoning_sc] Adversarial Exam (n={ex_ev['n_items']}): "
            f"FAR={ex_ev['false_accept_rate']:.3f}, ContradictionCatch={ex_ev['contradiction_catch_rate']:.3f}",
            flush=True,
        )

    eval_out = resolve_path("v2_results", "reasoning_sc_eval_csv", args.config)
    pred_out = resolve_path("v2_results", "reasoning_sc_predictions_csv", args.config)
    eval_out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(eval_rows)[list(REASONING_SC_EVAL_COLUMNS)].to_csv(eval_out, index=False)
    pd.DataFrame(pred_rows)[list(REASONING_SC_PRED_COLUMNS)].to_csv(pred_out, index=False)
    print(f"[run_reasoning_sc] Wrote {len(eval_rows)} eval rows -> {eval_out}", flush=True)
    print(f"[run_reasoning_sc] Wrote {len(pred_rows)} pred rows -> {pred_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
