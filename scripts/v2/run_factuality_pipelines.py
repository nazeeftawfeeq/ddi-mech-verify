"""Phase 3D CLI — Claim-Level & Explanation-Level Factuality Pipelines (FActScore, MedScore, VeriScore, SAFE).

Stages:
  claims        Run claim-level verification across the 459 benchmark claims + 126 adversarial exam.
  explanations  Run MedScore & VeriScore decomposition + verification on all 180 held-out Test explanations.
  evaluate      Evaluate cached pipeline predictions -> `factuality_pipelines_eval.csv`,
                `factuality_pipelines_predictions.csv`, and `explanation_level_pipelines.csv`.
  all           Run claims -> explanations -> evaluate (or full `--estimate-only` preview).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import pandas as pd

from src.v2.adversarial_exam import load_or_build_adversarial_exam_packs
from src.v2.benchmark import UnifiedBenchmark, evaluate_predictions, load_benchmark
from src.v2.checkers import CheckerTask, paired_cluster_bootstrap
from src.v2.factuality_pipelines import (
    CLOSED_BOOK_SHA256,
    EXPLANATION_LEVEL_COLUMNS,
    FILTER_SHA256,
    PIPELINE_MODEL,
    PIPELINES_EVAL_COLUMNS,
    PROMPT_VERSION_FACTSCORE,
    PROMPT_VERSION_MEDSCORE_DECOMPOSE,
    PROMPT_VERSION_MEDSCORE_GROUNDED,
    PROMPT_VERSION_MEDSCORE_INTERNAL,
    PROMPT_VERSION_SAFE,
    PROMPT_VERSION_VERISCORE_DECOMPOSE,
    PROMPT_VERSION_VERISCORE_FILTER,
    PROMPT_VERSION_VERISCORE_VERIFY,
    SAFE_DYNAMIC_SHA256,
    PipelineCache,
    PipelineRecord,
    SafeSearchTool,
    make_pipeline_cache_key,
    run_explanation_decomposer,
    run_factscore_binary,
    run_medscore_grounded,
    run_medscore_internal,
    run_safe_iterative,
    run_veriscore_filter_and_verify,
)
from src.v2.paths import resolve_path
from src.v2.pubmed_retrieval import PubMedEvidencePack, load_pubmed_packs_by_claim_regime
from src.v2.retrieval import bm25_scores, compute_evidence_sha256, load_curated_pools, normalize_sentence_key, tokenize

ALL_PIPELINES: tuple[str, ...] = ("factscore", "medscore", "veriscore", "safe")
DEFAULT_REGIMES: tuple[str, ...] = ("curated_only", "curated_plus_pubmed_joint")
BUDGET_WARN_USD = 2.00

PIPELINES_PRED_COLUMNS: tuple[str, ...] = (
    "claim_id",
    "split",
    "super_split",
    "claim_type",
    "label",
    "evidence_regime",
    "pipeline_id",
    "evidence_sha256",
    "n_sentences",
    "verifiable",
    "verdict",
    "accepted",
    "flagged",
    "latency_sec",
    "cost_usd",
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


def _load_local_union_pools(
    bench: UnifiedBenchmark,
    packs_idx: dict[tuple[str, str], PubMedEvidencePack],
    config_path: str | None,
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Build per-claim and per-pair local sentence union pools from curated_pools + pubmed packs."""
    curated_pools_path = resolve_path("v2_caches", "curated_pools_jsonl", config_path)
    curated_by_cid = load_curated_pools(curated_pools_path) if curated_pools_path.exists() else {}

    by_claim: dict[str, list[str]] = {}
    by_pair: dict[str, list[str]] = {}
    pair_seen: dict[str, set[str]] = {}

    for row in bench.all_claims.itertuples(index=False):
        cid = str(row.claim_id)
        pid = str(row.pair_id)
        sents: list[str] = []
        seen: set[str] = set()
        if cid in curated_by_cid:
            for c in curated_by_cid[cid].candidates:
                nk = normalize_sentence_key(c.sentence)
                if nk not in seen:
                    seen.add(nk)
                    sents.append(c.sentence)
        for reg in ("curated_only", "curated_plus_pubmed_joint", "pubmed_only"):
            pk = packs_idx.get((cid, reg))
            if pk is not None:
                for rs in pk.sentences:
                    nk = normalize_sentence_key(rs.sentence)
                    if nk not in seen:
                        seen.add(nk)
                        sents.append(rs.sentence)
        by_claim[cid] = sents

        p_seen = pair_seen.setdefault(pid, set())
        p_list = by_pair.setdefault(pid, [])
        for s in sents:
            nk = normalize_sentence_key(s)
            if nk not in p_seen:
                p_seen.add(nk)
                p_list.append(s)

    # Enrich all 60 held-out Test pairs with their curated DrugBank profile & FDA label pair sentences
    # so explanation-level verification covers pairs with 0 sampled claims (e.g., R031) or pair-only samples.
    r2_sample_path = resolve_path("benchmark", "round2_sample_csv", config_path)
    prop_path = resolve_path("processed", "drug_property_store", config_path)
    label_path = resolve_path("processed", "label_evidence_store", config_path)
    if r2_sample_path.exists():
        r2_sample = pd.read_csv(r2_sample_path)
        drug_to_sents: dict[str, list[str]] = {}
        if prop_path.exists():
            prop_df = pd.read_parquet(prop_path, columns=["drug_id", "sentence"])
            needed_drugs = set(r2_sample["id_a"].astype(str)) | set(r2_sample["id_b"].astype(str))
            sub_prop = prop_df[prop_df["drug_id"].astype(str).isin(needed_drugs)]
            for r in sub_prop.itertuples(index=False):
                drug_to_sents.setdefault(str(r.drug_id), []).append(str(r.sentence))
        pair_label_sents: dict[frozenset[str], list[str]] = {}
        if label_path.exists():
            lbl_df = pd.read_parquet(label_path, columns=["drugbank_1", "drugbank_2", "sentence"])
            needed_pairs = {frozenset((str(r.id_a), str(r.id_b))) for r in r2_sample.itertuples(index=False)}
            needed_drugs = set(r2_sample["id_a"].astype(str)) | set(r2_sample["id_b"].astype(str))
            sub_lbl = lbl_df[
                lbl_df["drugbank_1"].astype(str).isin(needed_drugs)
                & lbl_df["drugbank_2"].astype(str).isin(needed_drugs)
            ]
            for r in sub_lbl.itertuples(index=False):
                pk = frozenset((str(r.drugbank_1), str(r.drugbank_2)))
                if pk in needed_pairs:
                    pair_label_sents.setdefault(pk, []).append(str(r.sentence))
        for r in r2_sample.itertuples(index=False):
            pid = str(r.pair_id)
            id_a, id_b = str(r.id_a), str(r.id_b)
            p_seen = pair_seen.setdefault(pid, set())
            p_list = by_pair.setdefault(pid, [])
            extras = (
                pair_label_sents.get(frozenset((id_a, id_b)), [])
                + drug_to_sents.get(id_a, [])
                + drug_to_sents.get(id_b, [])
            )
            for s in extras:
                nk = normalize_sentence_key(s)
                if nk and nk not in p_seen:
                    p_seen.add(nk)
                    p_list.append(s)

    return by_claim, by_pair


def _bm25_top_k(query: str, pool: list[str], top_k: int = 8) -> tuple[str, ...]:
    if not pool:
        return ()
    q_toks = tokenize(query)
    if not q_toks:
        return tuple(pool[:top_k])
    docs = [tokenize(s) for s in pool]
    scores = bm25_scores(q_toks, docs)
    order = sorted(range(len(pool)), key=lambda i: (-scores[i], i))
    return tuple(pool[i] for i in order[:top_k])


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


def _verifiability_f1(labels: list[str], pred_verifiable: list[bool | None]) -> float | None:
    tp = fp = fn = 0
    for lbl, pv in zip(labels, pred_verifiable):
        if pv is None:
            continue
        gold_v = lbl in ("TRUE", "FALSE")
        if pv and gold_v:
            tp += 1
        elif pv and not gold_v:
            fp += 1
        elif (not pv) and gold_v:
            fn += 1
    denom = 2 * tp + fp + fn
    return float(2 * tp / denom) if denom > 0 else None


def _load_test_explanations(config_path: str | None, limit: int | None) -> pd.DataFrame:
    df = pd.read_csv(resolve_path("snapshots", "round2_explanations_csv", config_path))
    df["doc_id"] = df["pair_id"].astype(str) + "|" + df["generator"].astype(str)
    if limit:
        df = df.head(limit).reset_index(drop=True)
    return df


def _run_claims_stage(
    bench: UnifiedBenchmark,
    packs_idx: dict[tuple[str, str], PubMedEvidencePack],
    cache: PipelineCache,
    search_tool: SafeSearchTool,
    local_by_claim: dict[str, list[str]],
    pipelines: list[str],
    regimes: list[str],
    include_exam: bool,
    estimate_only: bool,
    limit: int | None,
    config_path: str | None,
) -> list[dict[str, Any]]:
    claims_df = bench.all_claims.head(limit).reset_index(drop=True) if limit else bench.all_claims
    exam_packs = load_or_build_adversarial_exam_packs(config_path=config_path) if include_exam else []
    if limit and exam_packs:
        exam_packs = exam_packs[:limit]
    exam_tasks = [p.to_checker_task() for p in exam_packs]

    regime_tasks: list[CheckerTask] = []
    for reg in regimes:
        for r in claims_df.itertuples(index=False):
            regime_tasks.append(_pack_to_task(str(r.claim_id), str(r.claim_text), packs_idx.get((str(r.claim_id), reg))))
    all_grounded_tasks = regime_tasks + exam_tasks
    all_single_tasks = [
        CheckerTask(claim_id=str(r.claim_id), claim_text=str(r.claim_text), sentences=())
        for r in claims_df.itertuples(index=False)
    ]

    estimates: list[dict[str, Any]] = []

    if "factscore" in pipelines:
        _, est = run_factscore_binary(all_grounded_tasks, cache, estimate_only=estimate_only)
        estimates.append(est)

    if "medscore" in pipelines:
        _, est_g = run_medscore_grounded(all_grounded_tasks, cache, estimate_only=estimate_only)
        _, est_i = run_medscore_internal(all_single_tasks, cache, estimate_only=estimate_only)
        estimates.extend([est_g, est_i])

    if "veriscore" in pipelines:
        _, _, est_v = run_veriscore_filter_and_verify(
            all_grounded_tasks, cache, estimate_only=estimate_only
        )
        estimates.append(est_v)

    if "safe" in pipelines:
        # Dynamic SAFE search across all 459 benchmark claims (offline-first local pool + cached PubMed)
        safe_bench_tasks = [
            CheckerTask(
                claim_id=str(r.claim_id),
                claim_text=str(r.claim_text),
                sentences=tuple(local_by_claim.get(str(r.claim_id), [])[:8]),
            )
            for r in claims_df.itertuples(index=False)
        ]
        _, est_s = run_safe_iterative(
            safe_bench_tasks,
            local_by_claim,
            cache,
            search_tool,
            allow_live_pubmed=True,
            estimate_only=estimate_only,
        )
        estimates.append(est_s)
        if exam_tasks:
            exam_pools = {p.item_id: list(p.sentences) for p in exam_packs}
            _, est_se = run_safe_iterative(
                exam_tasks,
                exam_pools,
                cache,
                search_tool,
                allow_live_pubmed=False,
                estimate_only=estimate_only,
            )
            est_se["pipeline_id"] = "safe_iterative_exam"
            estimates.append(est_se)

    return estimates


def _run_explanations_stage(
    expl_df: pd.DataFrame,
    local_by_pair: dict[str, list[str]],
    cache: PipelineCache,
    pipelines: list[str],
    estimate_only: bool,
) -> list[dict[str, Any]]:
    expl_dicts = [
        {
            "doc_id": str(r.doc_id),
            "raw_text": str(r.raw_text),
            "drug_a": str(r.drug_a),
            "drug_b": str(r.drug_b),
        }
        for r in expl_df.itertuples(index=False)
    ]
    estimates: list[dict[str, Any]] = []

    if "medscore" in pipelines:
        dec_recs, est_d = run_explanation_decomposer("medscore", expl_dicts, cache, estimate_only=estimate_only)
        estimates.append(est_d)
        if estimate_only:
            # Estimate ~8 atomic claims per explanation for grounded + internal verification.
            n_est_claims = len(expl_dicts) * 8
            est_ver_cost = n_est_claims * ((420 * 0.15 + 50 * 0.60) / 1_000_000.0)
            est_int_cost = n_est_claims * ((110 * 0.15 + 50 * 0.60) / 1_000_000.0)
            estimates.append(
                {
                    "pipeline_id": "medscore_expl_verify_est",
                    "n_unique_api_calls": n_est_claims * 2,
                    "est_cost_usd": float(est_ver_cost + est_int_cost),
                }
            )
        else:
            atomic_tasks: list[CheckerTask] = []
            for row, drec in zip(expl_df.itertuples(index=False), dec_recs):
                pool = local_by_pair.get(str(row.pair_id), [])
                for idx, ctext in enumerate(drec.claims):
                    sents = _bm25_top_k(ctext, pool, top_k=8)
                    atomic_tasks.append(
                        CheckerTask(
                            claim_id=f"ms_expl:{row.doc_id}:{idx}",
                            claim_text=ctext,
                            sentences=sents,
                            evidence_sha256=compute_evidence_sha256(sents),
                        )
                    )
            _, est_mg = run_medscore_grounded(atomic_tasks, cache, estimate_only=False)
            _, est_mi = run_medscore_internal(atomic_tasks, cache, estimate_only=False)
            estimates.extend([est_mg, est_mi])

    if "veriscore" in pipelines:
        dec_recs, est_d = run_explanation_decomposer("veriscore", expl_dicts, cache, estimate_only=estimate_only)
        estimates.append(est_d)
        if estimate_only:
            n_est_claims = len(expl_dicts) * 7
            est_ver_cost = n_est_claims * ((430 * 0.15 + 55 * 0.60) / 1_000_000.0)
            estimates.append(
                {
                    "pipeline_id": "veriscore_expl_verify_est",
                    "n_unique_api_calls": n_est_claims,
                    "est_cost_usd": float(est_ver_cost),
                }
            )
        else:
            # Verify decomposed verifiable claims directly via VeriScore stage-2 verifier
            from src.v2.factuality_pipelines import (
                _run_simple_llm_tasks,
                build_veriscore_verify_messages,
                parse_veriscore_verify_response,
            )

            ver_items: list[tuple[str, str, list[dict[str, str]], int]] = []
            for row, drec in zip(expl_df.itertuples(index=False), dec_recs):
                pool = local_by_pair.get(str(row.pair_id), [])
                for idx, ctext in enumerate(drec.claims):
                    sents = _bm25_top_k(ctext, pool, top_k=8)
                    if not sents:
                        continue
                    cid = f"vs_expl:{row.doc_id}:{idx}"
                    sha = compute_evidence_sha256(sents)
                    ver_items.append((cid, sha, build_veriscore_verify_messages(ctext, sents), 160))

            def _parse_v(raw: str) -> tuple[str, bool | None, tuple[str, ...], str] | None:
                res = parse_veriscore_verify_response(raw)
                if res is None:
                    return None
                return (res[0], True, (), res[1])

            _, est_vv = _run_simple_llm_tasks(
                "veriscore_verify",
                PROMPT_VERSION_VERISCORE_VERIFY,
                ver_items,
                cache,
                _parse_v,
                estimate_only=False,
                est_out_tokens=55,
            )
            estimates.append(est_vv)

    return estimates


def _run_evaluate_stage(
    bench: UnifiedBenchmark,
    packs_idx: dict[tuple[str, str], PubMedEvidencePack],
    local_by_pair: dict[str, list[str]],
    expl_df: pd.DataFrame,
    cache: PipelineCache,
    regimes: list[str],
    config_path: str | None,
) -> None:
    anchor_acc = _load_gpt61_anchor_masks(config_path)
    eval_rows: list[dict[str, Any]] = []
    pred_rows: list[dict[str, Any]] = []

    configs: list[tuple[str, str, str, str]] = []
    for reg in regimes:
        configs.append(("factscore_binary", PROMPT_VERSION_FACTSCORE, reg, "binary"))
        configs.append(("medscore_grounded", PROMPT_VERSION_MEDSCORE_GROUNDED, reg, "binary"))
        configs.append(("veriscore_filter_verify", PROMPT_VERSION_VERISCORE_VERIFY, reg, "3class_gated"))
    configs.append(("medscore_internal", PROMPT_VERSION_MEDSCORE_INTERNAL, "closed_book", "binary_closed"))
    configs.append(("safe_iterative", PROMPT_VERSION_SAFE, "dynamic_safe_search", "3class_safe"))

    for pid, pv, regime, kind in configs:
        recs_by_cid: dict[str, PipelineRecord] = {}
        ns_by_cid: dict[str, int] = {}
        filt_by_cid: dict[str, PipelineRecord | None] = {}
        complete = True

        for row in bench.all_claims.itertuples(index=False):
            cid = str(row.claim_id)
            if kind == "binary_closed":
                sha = CLOSED_BOOK_SHA256
                ns = 0
                hit = cache.get(make_pipeline_cache_key(pid, pv, cid, sha))
            elif kind == "3class_safe":
                sha = SAFE_DYNAMIC_SHA256
                hit = cache.get(make_pipeline_cache_key(pid, pv, cid, sha))
                ns = int(hit.extra.get("n_collected_sentences", 0)) if hit is not None else 0
            elif kind == "3class_gated":
                pack = packs_idx.get((cid, regime))
                ns = len(pack.sentences) if pack is not None else 0
                sha = pack.evidence_sha256 if (pack is not None and ns > 0) else compute_evidence_sha256(())
                f_hit = cache.get(make_pipeline_cache_key("veriscore_filter", PROMPT_VERSION_VERISCORE_FILTER, cid, FILTER_SHA256))
                filt_by_cid[cid] = f_hit
                if f_hit is None:
                    hit = None
                elif f_hit.verifiable is not True:
                    hit = PipelineRecord(
                        cache_key="",
                        pipeline_id=pid,
                        prompt_version=pv,
                        item_id=cid,
                        evidence_sha256=sha,
                        verdict="INSUFFICIENT",
                        verifiable=False,
                        latency_sec=f_hit.latency_sec,
                        cost_usd=f_hit.cost_usd,
                    )
                elif ns == 0:
                    hit = PipelineRecord(
                        cache_key="",
                        pipeline_id=pid,
                        prompt_version=pv,
                        item_id=cid,
                        evidence_sha256=sha,
                        verdict="INSUFFICIENT",
                        verifiable=True,
                        latency_sec=f_hit.latency_sec,
                        cost_usd=f_hit.cost_usd,
                    )
                else:
                    v_hit = cache.get(make_pipeline_cache_key("veriscore_verify", pv, cid, sha))
                    if v_hit is None:
                        hit = None
                    else:
                        hit = PipelineRecord(
                            cache_key=v_hit.cache_key,
                            pipeline_id=pid,
                            prompt_version=pv,
                            item_id=cid,
                            evidence_sha256=sha,
                            verdict=v_hit.verdict,
                            verifiable=True,
                            reasoning=v_hit.reasoning,
                            latency_sec=v_hit.latency_sec + f_hit.latency_sec,
                            cost_usd=v_hit.cost_usd + f_hit.cost_usd,
                        )
            else:
                pack = packs_idx.get((cid, regime))
                ns = len(pack.sentences) if pack is not None else 0
                sha = pack.evidence_sha256 if (pack is not None and ns > 0) else compute_evidence_sha256(())
                if ns == 0:
                    hit = PipelineRecord(
                        cache_key="",
                        pipeline_id=pid,
                        prompt_version=pv,
                        item_id=cid,
                        evidence_sha256=sha,
                        verdict="INSUFFICIENT",
                    )
                else:
                    hit = cache.get(make_pipeline_cache_key(pid, pv, cid, sha))

            if hit is None:
                complete = False
                break
            recs_by_cid[cid] = hit
            ns_by_cid[cid] = ns

        if not complete:
            print(f"[evaluate] Skipping incomplete pipeline ({pid}, {regime}) — not all 459 claims cached.", flush=True)
            continue

        for row in bench.all_claims.itertuples(index=False):
            cid = str(row.claim_id)
            rec = recs_by_cid[cid]
            v = rec.verdict.upper()
            acc = v == "SUPPORTED"
            flg = (v == "CONTRADICTED") if kind in ("3class_gated", "3class_safe") else False
            pred_rows.append(
                {
                    "claim_id": cid,
                    "split": row.split,
                    "super_split": row.super_split,
                    "claim_type": row.claim_type,
                    "label": row.label,
                    "evidence_regime": regime,
                    "pipeline_id": pid,
                    "evidence_sha256": rec.evidence_sha256,
                    "n_sentences": ns_by_cid[cid],
                    "verifiable": rec.verifiable,
                    "verdict": v,
                    "accepted": acc,
                    "flagged": flg,
                    "latency_sec": rec.latency_sec,
                    "cost_usd": rec.cost_usd,
                }
            )

        for split_name, sdf, w_col in _eval_slices(bench):
            s_recs = [recs_by_cid[str(c)] for c in sdf["claim_id"]]
            acc = np.array([r.verdict.upper() == "SUPPORTED" for r in s_recs], dtype=bool)
            flg = np.array(
                [(r.verdict.upper() == "CONTRADICTED") if kind in ("3class_gated", "3class_safe") else False for r in s_recs],
                dtype=bool,
            )
            metrics = evaluate_predictions(sdf, acc, flg, weight_col=w_col)
            ref_reg = regime if (regime, str(sdf["claim_id"].iloc[0])) in anchor_acc else "curated_plus_pubmed_joint"
            if all((ref_reg, str(c)) in anchor_acc for c in sdf["claim_id"]):
                ref_m = np.array([anchor_acc[(ref_reg, str(c))] for c in sdf["claim_id"]], dtype=bool)
                boot = paired_cluster_bootstrap(sdf, ref_m, acc, weight_col=w_col)
            else:
                boot = {"delta_cov": None, "mcnemar_p": None, "delta_prec": None}

            vf1 = (
                _verifiability_f1(
                    sdf["label"].astype(str).tolist(),
                    [filt_by_cid[str(c)].verifiable if filt_by_cid.get(str(c)) else None for c in sdf["claim_id"]],
                )
                if kind == "3class_gated"
                else None
            )
            mean_steps = (
                float(np.mean([int(r.extra.get("n_steps_used", 0)) for r in s_recs]))
                if kind == "3class_safe"
                else None
            )
            eval_rows.append(
                {
                    "experiment": "phase3_factuality_pipelines",
                    "pipeline_id": pid,
                    "model_name": PIPELINE_MODEL,
                    "evidence_regime": regime,
                    "eval_split": split_name,
                    "weight_col": w_col or "unweighted",
                    **metrics,
                    "delta_cov_vs_gpt61_k1": boot["delta_cov"],
                    "mcnemar_p_vs_gpt61_k1": boot["mcnemar_p"],
                    "delta_prec_vs_gpt61_k1": boot["delta_prec"],
                    "verifiable_filter_f1": vf1,
                    "mean_safe_steps": mean_steps,
                    "checker_sec_per_claim": float(np.mean([r.latency_sec for r in s_recs])),
                    "cost_usd_per_1k": float(1000.0 * np.sum([r.cost_usd for r in s_recs]) / max(len(sdf), 1)),
                }
            )

    # Explanation-level evaluation (180 Test explanations: MedScore, VeriScore, v2_atomic_reference)
    expl_rows: list[dict[str, Any]] = []
    r2_ext_path = resolve_path("snapshots", "round2_extractions_jsonl", config_path)
    if r2_ext_path.exists():
        ext_by_key: dict[tuple[str, str], dict[str, Any]] = {}
        for line in r2_ext_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            ext_by_key[(str(obj["pair_id"]), str(obj["generator"]))] = obj

        for row in expl_df.itertuples(index=False):
            key = (str(row.pair_id), str(row.generator))
            obj = ext_by_key.get(key)
            if obj is not None:
                n_tr = len(obj.get("triples", []))
                expl_rows.append(
                    {
                        "pipeline_id": "v2_atomic_reference",
                        "pair_id": str(row.pair_id),
                        "generator": str(row.generator),
                        "stratum": str(row.stratum),
                        "n_claims_extracted": n_tr,
                        "n_claims_verifiable": n_tr,
                        "verifiable_rate": 1.0 if n_tr > 0 else 0.0,
                        "n_claims_supported": np.nan,
                        "n_claims_contradicted": np.nan,
                        "explanation_support_rate": np.nan,
                        "explanation_contradiction_rate": np.nan,
                        "cost_usd": 0.0,
                        "latency_sec": 0.0,
                    }
                )

    for row in expl_df.itertuples(index=False):
        doc_id = str(row.doc_id)
        text_sha = hashlib.sha256(str(row.raw_text).encode("utf-8")).hexdigest()[:24]
        pool = local_by_pair.get(str(row.pair_id), [])

        # MedScore explanation rows (grounded + internal)
        ms_dec = cache.get(make_pipeline_cache_key("medscore_decompose", PROMPT_VERSION_MEDSCORE_DECOMPOSE, doc_id, text_sha))
        if ms_dec is not None:
            n_c = len(ms_dec.claims)
            sup_g = sup_i = 0
            cost_g = ms_dec.cost_usd
            cost_i = ms_dec.cost_usd
            lat_g = ms_dec.latency_sec
            lat_i = ms_dec.latency_sec
            all_g = all_i = True
            for idx, ctext in enumerate(ms_dec.claims):
                cid = f"ms_expl:{doc_id}:{idx}"
                sents = _bm25_top_k(ctext, pool, top_k=8)
                sha = compute_evidence_sha256(sents)
                if sents:
                    hg = cache.get(make_pipeline_cache_key("medscore_grounded", PROMPT_VERSION_MEDSCORE_GROUNDED, cid, sha))
                    if hg is None:
                        all_g = False
                    else:
                        sup_g += int(hg.verdict == "SUPPORTED")
                        cost_g += hg.cost_usd
                        lat_g += hg.latency_sec
                hi = cache.get(make_pipeline_cache_key("medscore_internal", PROMPT_VERSION_MEDSCORE_INTERNAL, cid, CLOSED_BOOK_SHA256))
                if hi is None:
                    all_i = False
                else:
                    sup_i += int(hi.verdict == "SUPPORTED")
                    cost_i += hi.cost_usd
                    lat_i += hi.latency_sec
            if all_g:
                expl_rows.append(
                    {
                        "pipeline_id": "medscore_grounded",
                        "pair_id": str(row.pair_id),
                        "generator": str(row.generator),
                        "stratum": str(row.stratum),
                        "n_claims_extracted": n_c,
                        "n_claims_verifiable": n_c,
                        "verifiable_rate": 1.0 if n_c > 0 else 0.0,
                        "n_claims_supported": sup_g,
                        "n_claims_contradicted": 0,
                        "explanation_support_rate": (sup_g / n_c if n_c > 0 else 0.0),
                        "explanation_contradiction_rate": 0.0,
                        "cost_usd": cost_g,
                        "latency_sec": lat_g,
                    }
                )
            if all_i:
                expl_rows.append(
                    {
                        "pipeline_id": "medscore_internal",
                        "pair_id": str(row.pair_id),
                        "generator": str(row.generator),
                        "stratum": str(row.stratum),
                        "n_claims_extracted": n_c,
                        "n_claims_verifiable": n_c,
                        "verifiable_rate": 1.0 if n_c > 0 else 0.0,
                        "n_claims_supported": sup_i,
                        "n_claims_contradicted": 0,
                        "explanation_support_rate": (sup_i / n_c if n_c > 0 else 0.0),
                        "explanation_contradiction_rate": 0.0,
                        "cost_usd": cost_i,
                        "latency_sec": lat_i,
                    }
                )

        # VeriScore explanation rows
        vs_dec = cache.get(make_pipeline_cache_key("veriscore_decompose", PROMPT_VERSION_VERISCORE_DECOMPOSE, doc_id, text_sha))
        if vs_dec is not None:
            n_v = len(vs_dec.claims)
            sup_v = con_v = 0
            cost_v = vs_dec.cost_usd
            lat_v = vs_dec.latency_sec
            all_v = True
            for idx, ctext in enumerate(vs_dec.claims):
                cid = f"vs_expl:{doc_id}:{idx}"
                sents = _bm25_top_k(ctext, pool, top_k=8)
                if not sents:
                    continue
                sha = compute_evidence_sha256(sents)
                hv = cache.get(make_pipeline_cache_key("veriscore_verify", PROMPT_VERSION_VERISCORE_VERIFY, cid, sha))
                if hv is None:
                    all_v = False
                else:
                    sup_v += int(hv.verdict == "SUPPORTED")
                    con_v += int(hv.verdict == "CONTRADICTED")
                    cost_v += hv.cost_usd
                    lat_v += hv.latency_sec
            if all_v:
                n_base = len(ms_dec.claims) if ms_dec is not None and len(ms_dec.claims) > 0 else max(n_v, 1)
                expl_rows.append(
                    {
                        "pipeline_id": "veriscore",
                        "pair_id": str(row.pair_id),
                        "generator": str(row.generator),
                        "stratum": str(row.stratum),
                        "n_claims_extracted": n_base,
                        "n_claims_verifiable": n_v,
                        "verifiable_rate": min(1.0, n_v / float(n_base)),
                        "n_claims_supported": sup_v,
                        "n_claims_contradicted": con_v,
                        "explanation_support_rate": (sup_v / n_v if n_v > 0 else 0.0),
                        "explanation_contradiction_rate": (con_v / n_v if n_v > 0 else 0.0),
                        "cost_usd": cost_v,
                        "latency_sec": lat_v,
                    }
                )

    eval_out = resolve_path("v2_results", "factuality_pipelines_eval_csv", config_path)
    pred_out = resolve_path("v2_results", "factuality_pipelines_predictions_csv", config_path)
    expl_out = resolve_path("v2_results", "explanation_level_pipelines_csv", config_path)
    eval_out.parent.mkdir(parents=True, exist_ok=True)
    if eval_rows:
        pd.DataFrame(eval_rows)[list(PIPELINES_EVAL_COLUMNS)].to_csv(eval_out, index=False)
        print(f"[evaluate] Wrote {len(eval_rows)} rows -> {eval_out}", flush=True)
    if pred_rows:
        pd.DataFrame(pred_rows)[list(PIPELINES_PRED_COLUMNS)].to_csv(pred_out, index=False)
        print(f"[evaluate] Wrote {len(pred_rows)} rows -> {pred_out}", flush=True)
    if expl_rows:
        pd.DataFrame(expl_rows)[list(EXPLANATION_LEVEL_COLUMNS)].to_csv(expl_out, index=False)
        print(f"[evaluate] Wrote {len(expl_rows)} rows -> {expl_out}", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Phase 3D claim- & explanation-level factuality pipelines.")
    parser.add_argument("--pipelines", nargs="+", choices=list(ALL_PIPELINES), default=list(ALL_PIPELINES))
    parser.add_argument("--stage", choices=["claims", "explanations", "evaluate", "all"], default="all")
    parser.add_argument("--regimes", nargs="+", default=list(DEFAULT_REGIMES))
    parser.add_argument("--no-exam", action="store_true", default=False)
    parser.add_argument("--estimate-only", action="store_true", default=False)
    parser.add_argument("--yes-over-budget", action="store_true", default=False)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args(argv)

    bench = load_benchmark(args.config)
    packs_idx = load_pubmed_packs_by_claim_regime(resolve_path("v2_caches", "pubmed_evidence_packs_jsonl", args.config))
    cache = PipelineCache(resolve_path("v2_caches", "phase3_pipelines_cache_jsonl", args.config))
    search_tool = SafeSearchTool(
        resolve_path("v2_caches", "phase3_safe_search_cache_jsonl", args.config),
        offline_only=args.estimate_only,
    )
    local_by_claim, local_by_pair = _load_local_union_pools(bench, packs_idx, args.config)
    expl_df = _load_test_explanations(args.config, args.limit)

    include_exam = not args.no_exam

    if args.estimate_only:
        ests: list[dict[str, Any]] = []
        if args.stage in ("claims", "all"):
            ests.extend(
                _run_claims_stage(
                    bench,
                    packs_idx,
                    cache,
                    search_tool,
                    local_by_claim,
                    args.pipelines,
                    args.regimes,
                    include_exam,
                    estimate_only=True,
                    limit=args.limit,
                    config_path=args.config,
                )
            )
        if args.stage in ("explanations", "all"):
            ests.extend(
                _run_explanations_stage(
                    expl_df,
                    local_by_pair,
                    cache,
                    args.pipelines,
                    estimate_only=True,
                )
            )
        total_usd = sum(float(e.get("est_cost_usd", 0.0)) for e in ests)
        total_calls = sum(int(e.get("n_unique_api_calls", 0)) for e in ests)
        print(f"[run_factuality_pipelines] Cost estimate (stage={args.stage}, pipelines={args.pipelines}):", flush=True)
        for e in ests:
            print(
                f"  - {e.get('pipeline_id')}: calls={e.get('n_unique_api_calls', 0)}, "
                f"est_cost=${float(e.get('est_cost_usd', 0.0)):.4f}",
                flush=True,
            )
        print(f"  TOTAL: calls={total_calls:,} | est_cost_usd=${total_usd:.2f}", flush=True)
        return 0

    # Budget check before billed calls
    if args.stage in ("claims", "explanations", "all") and not args.yes_over_budget:
        pre_ests: list[dict[str, Any]] = []
        if args.stage in ("claims", "all"):
            pre_ests.extend(
                _run_claims_stage(
                    bench, packs_idx, cache, search_tool, local_by_claim,
                    args.pipelines, args.regimes, include_exam,
                    estimate_only=True, limit=args.limit, config_path=args.config,
                )
            )
        if args.stage in ("explanations", "all"):
            pre_ests.extend(
                _run_explanations_stage(expl_df, local_by_pair, cache, args.pipelines, estimate_only=True)
            )
        tot = sum(float(e.get("est_cost_usd", 0.0)) for e in pre_ests)
        if tot > BUDGET_WARN_USD:
            raise RuntimeError(
                f"Projected spend ${tot:.2f} exceeds ${BUDGET_WARN_USD:.2f} safety guard. "
                "Pass --yes-over-budget after confirming with the user."
            )

    if args.stage in ("claims", "all"):
        _run_claims_stage(
            bench, packs_idx, cache, search_tool, local_by_claim,
            args.pipelines, args.regimes, include_exam,
            estimate_only=False, limit=args.limit, config_path=args.config,
        )
    if args.stage in ("explanations", "all"):
        _run_explanations_stage(expl_df, local_by_pair, cache, args.pipelines, estimate_only=False)
    if args.stage in ("evaluate", "all") and not args.limit:
        _run_evaluate_stage(bench, packs_idx, local_by_pair, expl_df, cache, args.regimes, args.config)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
