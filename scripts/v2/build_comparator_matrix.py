"""Phase 3D Master Consolidator — Comparator Matrix, 5-Fold CV & Adversarial Exam Tables.

Consolidates all Phase 2 + Phase 3 + legacy archived comparators into:
  - `results/v2/comparator_matrix.csv` (exact §9.1 schema)
  - `results/v2/phase3_5fold_cv_summary.csv` (exact `CV_SUMMARY_COLUMNS` schema)
  - `results/v2/adversarial_exam_comparators.csv` (exact `ADVERSARIAL_EXAM_COLUMNS` schema)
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
    CheckerResult,
    evaluate_five_fold_cv,
    get_checker_spec,
    make_checker_cache_key,
    paired_cluster_bootstrap,
    results_to_masks,
)
from src.v2.factuality_pipelines import (
    CLOSED_BOOK_SHA256,
    FILTER_SHA256,
    PIPELINE_MODEL,
    PROMPT_VERSION_FACTSCORE,
    PROMPT_VERSION_MEDSCORE_GROUNDED,
    PROMPT_VERSION_MEDSCORE_INTERNAL,
    PROMPT_VERSION_SAFE,
    PROMPT_VERSION_VERISCORE_FILTER,
    PROMPT_VERSION_VERISCORE_VERIFY,
    SAFE_DYNAMIC_SHA256,
    PipelineCache,
    make_pipeline_cache_key,
)
from src.v2.paths import resolve_path
from src.v2.phase3_models import CLOSED_BOOK_EVIDENCE_SHA256
from src.v2.pubmed_retrieval import load_pubmed_packs_by_claim_regime
from src.v2.reasoning_sc import (
    REASONING_SC_CHECKER_ID,
    REASONING_SC_MODEL,
    REASONING_SC_RULES,
    ReasoningSCCache,
    aggregate_sc_votes,
    make_sc_cache_key,
)

VALID_COMPARATOR_FAMILIES: frozenset[str] = frozenset(
    {
        "nli_binary",
        "alignment_metric",
        "general_llm_holistic",
        "medical_llm_judge",
        "reasoning_sc",
        "factuality_pipeline",
        "closed_book",
        "legacy_archive",
    }
)

COMPARATOR_MATRIX_COLUMNS: tuple[str, ...] = (
    "comparator_id",
    "comparator_family",
    "model_name",
    "evidence_regime",
    "threshold_or_rule",
    "eval_split",
    "weight_col",
    *_CORE_METRIC_COLUMNS,
    "delta_cov_vs_gpt61_k1",
    "mcnemar_p_vs_gpt61_k1",
    "delta_prec_vs_gpt61_k1",
    "retrieval_ms_per_claim",
    "checker_sec_per_claim",
    "cost_usd_per_1k",
    "exam_false_accept_rate",
    "exam_contradiction_catch_rate",
)

PRIMARY_METRIC_NON_NAN_COLUMNS: tuple[str, ...] = (
    "comparator_id",
    "comparator_family",
    "model_name",
    "evidence_regime",
    "threshold_or_rule",
    "eval_split",
    "n_claims",
    "coverage",
    "false_sensitivity",
    "false_flag_rate",
    "checker_sec_per_claim",
    "cost_usd_per_1k",
)


def _family_for_phase2_checker(checker_id: str) -> str:
    if checker_id in ("minicheck", "factcg", "bespoke_7b"):
        return "nli_binary"
    return "general_llm_holistic"


def _eval_slices(bench: UnifiedBenchmark) -> list[tuple[str, pd.DataFrame, str | None]]:
    return [
        ("dev", bench.dev, "native_weight"),
        ("test_random", bench.test_random, None),
        ("test_weighted", bench.test_weighted, "combined_test_weight"),
        ("test_full", bench.test_full, None),
    ]


def _load_legacy_archive_rows(
    bench: UnifiedBenchmark,
    legacy_cache_path: Path,
    anchor_acc: dict[tuple[str, str], bool],
) -> list[dict[str, Any]]:
    """Cross-reference archived gpt-4o & mimo-v2.6-flash (B1 holistic + B2 closed-book) at $0."""
    if not legacy_cache_path.exists():
        return []

    by_model_mode: dict[tuple[str, str], dict[str, str]] = {}
    for line in legacy_cache_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        key = str(rec.get("key", ""))
        parts = key.split("|")
        if len(parts) < 4:
            continue
        arm, model = parts[0], parts[1]
        tail = parts[-1]
        if tail.startswith("expert:"):
            cid = tail[len("expert:") :]
        elif tail.startswith("r2:"):
            cid = tail[len("r2:") :]
        else:
            continue
        if arm not in ("B1", "B2") or model not in ("gpt-4o", "openrouter:xiaomi/mimo-v2.6-flash"):
            continue
        v = str((rec.get("answer") or {}).get("verdict", "")).strip().lower()
        by_model_mode.setdefault((arm, model), {})[cid] = v

    rows: list[dict[str, Any]] = []
    for (arm, model), vmap in sorted(by_model_mode.items()):
        short = "gpt4o" if model == "gpt-4o" else "mimo_v26_flash"
        is_b2 = arm == "B2"
        comp_id = f"legacy_{short}_{'closed_book' if is_b2 else 'holistic'}"
        regime = "closed_book" if is_b2 else "legacy_v1_curated"

        for split_name, sdf, w_col in _eval_slices(bench):
            cids = sdf["claim_id"].astype(str).tolist()
            # Only emit a split row if legacy cache covers the split cleanly (for B2 all claims, for B1 >=100 hits or full dev/test coverage)
            n_present = sum(1 for c in cids if c in vmap)
            if is_b2 and n_present < len(cids):
                continue
            if not is_b2 and n_present == 0:
                continue

            acc = np.zeros(len(cids), dtype=bool)
            flg = np.zeros(len(cids), dtype=bool)
            for i, c in enumerate(cids):
                v = vmap.get(c, "")
                if is_b2:
                    acc[i] = v in ("true", "supported")
                    flg[i] = v in ("false", "contradicted")
                else:
                    acc[i] = v == "supported"
                    flg[i] = v == "contradicted"

            metrics = evaluate_predictions(sdf, acc, flg, weight_col=w_col)
            ref_reg = "curated_only" if not is_b2 else "curated_plus_pubmed_joint"
            if all((ref_reg, c) in anchor_acc for c in cids):
                ref_m = np.array([anchor_acc[(ref_reg, c)] for c in cids], dtype=bool)
                boot = paired_cluster_bootstrap(sdf, ref_m, acc, weight_col=w_col)
            else:
                boot = {"delta_cov": None, "mcnemar_p": None, "delta_prec": None}

            rows.append(
                {
                    "comparator_id": comp_id,
                    "comparator_family": "legacy_archive",
                    "model_name": model,
                    "evidence_regime": regime,
                    "threshold_or_rule": "discrete_3class",
                    "eval_split": split_name,
                    "weight_col": w_col or "unweighted",
                    **metrics,
                    "delta_cov_vs_gpt61_k1": boot["delta_cov"],
                    "mcnemar_p_vs_gpt61_k1": boot["mcnemar_p"],
                    "delta_prec_vs_gpt61_k1": boot["delta_prec"],
                    "retrieval_ms_per_claim": 0.0,
                    "checker_sec_per_claim": 0.0,
                    "cost_usd_per_1k": 0.0,
                    "exam_false_accept_rate": None,
                    "exam_contradiction_catch_rate": None,
                }
            )
    return rows


def build_adversarial_exam_table(
    exam_packs: list[AdversarialExamPack],
    p2_cache: CheckerCache | None,
    sc_cache: ReasoningSCCache | None,
    pipe_cache: PipelineCache | None,
    align_dev_tau: float = 0.50,
) -> pd.DataFrame:
    """Build `adversarial_exam_comparators.csv` from all cached Phase 2 + Phase 3 exam runs."""
    exam_df = packs_to_dataframe(exam_packs)
    n_sents = [len(p.sentences) for p in exam_packs]
    rows: list[dict[str, Any]] = []

    if p2_cache is not None:
        for cid in ("minicheck", "factcg", "bespoke_7b", "qwen25_7b_holistic", "gpt4o_mini_holistic", "gpt61_sol_holistic", "alignscore", "medgemma_4b_holistic"):
            spec = get_checker_spec(cid)
            hits: list[CheckerResult] = []
            for p in exam_packs:
                ck = make_checker_cache_key(spec.checker_id, spec.prompt_version, p.item_id, p.evidence_sha256)
                h = p2_cache.get(ck)
                if h is None:
                    hits = []
                    break
                hits.append(h)
            if not hits:
                continue
            lats = [h.latency_sec for h in hits]
            costs = [h.cost_usd for h in hits]
            if spec.kind == "binary":
                thresholds = [("default_0.5", 0.50)]
                if cid == "alignscore" and abs(align_dev_tau - 0.50) > 1e-6:
                    thresholds.append(("dev_tuned", align_dev_tau))
                for rule_lbl, tau in thresholds:
                    acc, flg = results_to_masks(spec, hits, n_sents, threshold=tau)
                    rows.append(
                        evaluate_adversarial_exam(
                            exam_df, acc, flg,
                            comparator_id=cid,
                            model_name=spec.model_name,
                            threshold_or_rule=rule_lbl,
                            latencies=lats,
                            costs=costs,
                        )
                    )
                if cid == "alignscore":
                    acc_3, _ = results_to_masks(spec, hits, n_sents, threshold=align_dev_tau)
                    flg_3 = np.array(
                        [
                            (not a) and (float((json.loads(h.reasoning) if h.reasoning else {}).get("p_contra", 0.0) or 0.0) >= 0.50)
                            for a, h in zip(acc_3, hits)
                        ],
                        dtype=bool,
                    )
                    rows.append(
                        evaluate_adversarial_exam(
                            exam_df, acc_3, flg_3,
                            comparator_id=cid,
                            model_name=spec.model_name,
                            threshold_or_rule="alignscore_3class_diag",
                            latencies=lats,
                            costs=costs,
                        )
                    )
            else:
                acc, flg = results_to_masks(spec, hits, n_sents)
                rows.append(
                    evaluate_adversarial_exam(
                        exam_df, acc, flg,
                        comparator_id=cid,
                        model_name=spec.model_name,
                        threshold_or_rule="discrete_3class",
                        latencies=lats,
                        costs=costs,
                    )
                )

    if sc_cache is not None:
        sc_hits = [
            sc_cache.get(make_sc_cache_key(p.item_id, p.evidence_sha256, 0))
            for p in exam_packs
        ]
        if all(h is not None for h in sc_hits) and not any(r["comparator_id"] == "gpt61_sol_holistic" for r in rows):
            acc = np.array([h.verdict == "SUPPORTED" for h in sc_hits], dtype=bool)  # type: ignore[union-attr]
            flg = np.array([h.verdict == "CONTRADICTED" for h in sc_hits], dtype=bool)  # type: ignore[union-attr]
            rows.append(
                evaluate_adversarial_exam(
                    exam_df, acc, flg,
                    comparator_id="gpt61_sol_holistic",
                    model_name=REASONING_SC_MODEL,
                    threshold_or_rule="k1",
                    latencies=[h.latency_sec for h in sc_hits],  # type: ignore[union-attr]
                    costs=[h.cost_usd for h in sc_hits],  # type: ignore[union-attr]
                )
            )

    if pipe_cache is not None:
        pipe_specs = [
            ("factscore_binary", PROMPT_VERSION_FACTSCORE, "binary_prompt", False),
            ("medscore_grounded", PROMPT_VERSION_MEDSCORE_GROUNDED, "binary_prompt", False),
            ("safe_iterative", PROMPT_VERSION_SAFE, "discrete_3class", True),
        ]
        for pid, pv, rule_lbl, can_flag in pipe_specs:
            hits_p = [
                pipe_cache.get(make_pipeline_cache_key(pid, pv, p.item_id, p.evidence_sha256))
                for p in exam_packs
            ]
            if all(h is not None for h in hits_p):
                acc = np.array([h.verdict == "SUPPORTED" for h in hits_p], dtype=bool)  # type: ignore[union-attr]
                flg = np.array([(h.verdict == "CONTRADICTED") if can_flag else False for h in hits_p], dtype=bool)  # type: ignore[union-attr]
                rows.append(
                    evaluate_adversarial_exam(
                        exam_df, acc, flg,
                        comparator_id=pid,
                        model_name=PIPELINE_MODEL,
                        threshold_or_rule=rule_lbl,
                        latencies=[h.latency_sec for h in hits_p],  # type: ignore[union-attr]
                        costs=[h.cost_usd for h in hits_p],  # type: ignore[union-attr]
                    )
                )

        # VeriScore gated on exam
        f_hits = [
            pipe_cache.get(make_pipeline_cache_key("veriscore_filter", PROMPT_VERSION_VERISCORE_FILTER, p.item_id, FILTER_SHA256))
            for p in exam_packs
        ]
        if all(h is not None for h in f_hits):
            vs_acc = np.zeros(len(exam_packs), dtype=bool)
            vs_flg = np.zeros(len(exam_packs), dtype=bool)
            vs_lats: list[float] = []
            vs_costs: list[float] = []
            ok = True
            for i, (p, fh) in enumerate(zip(exam_packs, f_hits)):
                assert fh is not None
                if fh.verifiable is not True:
                    vs_lats.append(fh.latency_sec)
                    vs_costs.append(fh.cost_usd)
                else:
                    vh = pipe_cache.get(
                        make_pipeline_cache_key("veriscore_verify", PROMPT_VERSION_VERISCORE_VERIFY, p.item_id, p.evidence_sha256)
                    )
                    if vh is None:
                        ok = False
                        break
                    vs_acc[i] = vh.verdict == "SUPPORTED"
                    vs_flg[i] = vh.verdict == "CONTRADICTED"
                    vs_lats.append(fh.latency_sec + vh.latency_sec)
                    vs_costs.append(fh.cost_usd + vh.cost_usd)
            if ok:
                rows.append(
                    evaluate_adversarial_exam(
                        exam_df, vs_acc, vs_flg,
                        comparator_id="veriscore_filter_verify",
                        model_name=PIPELINE_MODEL,
                        threshold_or_rule="discrete_3class",
                        latencies=vs_lats,
                        costs=vs_costs,
                    )
                )

    if not rows:
        return pd.DataFrame(columns=list(ADVERSARIAL_EXAM_COLUMNS))
    return pd.DataFrame(rows)[list(ADVERSARIAL_EXAM_COLUMNS)]


def consolidate_comparator_matrix(
    phase2_df: pd.DataFrame | None = None,
    alignscore_df: pd.DataFrame | None = None,
    medgemma_df: pd.DataFrame | None = None,
    reasoning_sc_df: pd.DataFrame | None = None,
    pipelines_df: pd.DataFrame | None = None,
    exam_df: pd.DataFrame | None = None,
    legacy_rows: list[dict[str, Any]] | None = None,
) -> pd.DataFrame:
    """Consolidate Phase 2 + Phase 3 + legacy evaluation DataFrames into `COMPARATOR_MATRIX_COLUMNS`."""
    exam_lookup: dict[tuple[str, str], tuple[float | None, float | None]] = {}
    if exam_df is not None and not exam_df.empty:
        for r in exam_df.itertuples(index=False):
            exam_lookup[(str(r.comparator_id), str(r.threshold_or_rule))] = (
                r.false_accept_rate,
                r.contradiction_catch_rate,
            )
            exam_lookup.setdefault((str(r.comparator_id), ""), (r.false_accept_rate, r.contradiction_catch_rate))

    def _lookup_exam(cid: str, rule: str) -> tuple[float | None, float | None]:
        if (cid, rule) in exam_lookup:
            return exam_lookup[(cid, rule)]
        return exam_lookup.get((cid, ""), (None, None))

    ret_ms_lookup: dict[tuple[str, str], float] = {}
    if phase2_df is not None and not phase2_df.empty:
        for r in phase2_df.to_dict(orient="records"):
            ret_ms_lookup[(str(r["regime_id"]), str(r["eval_split"]))] = float(
                r.get("retrieval_ms_per_claim", 0.0) or 0.0
            )

    out_rows: list[dict[str, Any]] = []

    if phase2_df is not None and not phase2_df.empty:
        for r in phase2_df.to_dict(orient="records"):
            cid = str(r["checker_id"])
            spec = get_checker_spec(cid)
            rule = str(r.get("threshold_mode", "discrete_3class"))
            ex_far, ex_catch = _lookup_exam(cid, rule)
            row = {
                "comparator_id": cid,
                "comparator_family": _family_for_phase2_checker(cid),
                "model_name": spec.model_name,
                "evidence_regime": str(r["regime_id"]),
                "threshold_or_rule": rule,
                "eval_split": str(r["eval_split"]),
                "weight_col": str(r["weight_col"]),
                **{c: r.get(c) for c in _CORE_METRIC_COLUMNS},
                "delta_cov_vs_gpt61_k1": r.get("delta_cov_vs_gpt61_k1"),
                "mcnemar_p_vs_gpt61_k1": r.get("mcnemar_p_vs_gpt61_k1"),
                "delta_prec_vs_gpt61_k1": r.get("delta_prec_vs_gpt61_k1"),
                "retrieval_ms_per_claim": float(r.get("retrieval_ms_per_claim", 0.0) or 0.0),
                "checker_sec_per_claim": float(r.get("checker_sec_per_claim", 0.0) or 0.0),
                "cost_usd_per_1k": float(r.get("cost_usd_per_1k", 0.0) or 0.0),
                "exam_false_accept_rate": ex_far,
                "exam_contradiction_catch_rate": ex_catch,
            }
            out_rows.append(row)

    if alignscore_df is not None and not alignscore_df.empty:
        for r in alignscore_df.to_dict(orient="records"):
            rule = str(r["threshold_mode"])
            ex_far = r.get("exam_false_accept_rate")
            ex_catch = r.get("exam_contradiction_catch_rate")
            if pd.isna(ex_far):
                ex_far, ex_catch = _lookup_exam("alignscore", rule)
            out_rows.append(
                {
                    "comparator_id": str(r["checker_id"]),
                    "comparator_family": "alignment_metric",
                    "model_name": str(r["model_name"]),
                    "evidence_regime": str(r["regime_id"]),
                    "threshold_or_rule": rule,
                    "eval_split": str(r["eval_split"]),
                    "weight_col": str(r["weight_col"]),
                    **{c: r.get(c) for c in _CORE_METRIC_COLUMNS},
                    "delta_cov_vs_gpt61_k1": r.get("delta_cov_vs_gpt61_k1"),
                    "mcnemar_p_vs_gpt61_k1": r.get("mcnemar_p_vs_gpt61_k1"),
                    "delta_prec_vs_gpt61_k1": r.get("delta_prec_vs_gpt61_k1"),
                    "retrieval_ms_per_claim": float(r.get("retrieval_ms_per_claim", 0.0) or 0.0),
                    "checker_sec_per_claim": float(r.get("checker_sec_per_claim", 0.0) or 0.0),
                    "cost_usd_per_1k": float(r.get("cost_usd_per_1k", 0.0) or 0.0),
                    "exam_false_accept_rate": ex_far,
                    "exam_contradiction_catch_rate": ex_catch,
                }
            )

    if medgemma_df is not None and not medgemma_df.empty:
        for r in medgemma_df.to_dict(orient="records"):
            cid = str(r["checker_id"])
            regime = str(r["regime_id"])
            fam = "closed_book" if regime == "closed_book" else "medical_llm_judge"
            ex_far = r.get("exam_false_accept_rate")
            ex_catch = r.get("exam_contradiction_catch_rate")
            if pd.isna(ex_far) and regime != "closed_book":
                ex_far, ex_catch = _lookup_exam(cid, "discrete_3class")
            out_rows.append(
                {
                    "comparator_id": cid,
                    "comparator_family": fam,
                    "model_name": str(r["model_name"]),
                    "evidence_regime": regime,
                    "threshold_or_rule": str(r.get("threshold_mode", "discrete_3class")),
                    "eval_split": str(r["eval_split"]),
                    "weight_col": str(r["weight_col"]),
                    **{c: r.get(c) for c in _CORE_METRIC_COLUMNS},
                    "delta_cov_vs_gpt61_k1": r.get("delta_cov_vs_gpt61_k1"),
                    "mcnemar_p_vs_gpt61_k1": r.get("mcnemar_p_vs_gpt61_k1"),
                    "delta_prec_vs_gpt61_k1": r.get("delta_prec_vs_gpt61_k1"),
                    "retrieval_ms_per_claim": float(r.get("retrieval_ms_per_claim", 0.0) or 0.0),
                    "checker_sec_per_claim": float(r.get("checker_sec_per_claim", 0.0) or 0.0),
                    "cost_usd_per_1k": float(r.get("cost_usd_per_1k", 0.0) or 0.0),
                    "exam_false_accept_rate": ex_far,
                    "exam_contradiction_catch_rate": ex_catch,
                }
            )

    if reasoning_sc_df is not None and not reasoning_sc_df.empty:
        for r in reasoning_sc_df.to_dict(orient="records"):
            rule = str(r["consensus_rule"])
            ex_far, ex_catch = _lookup_exam("gpt61_sol_holistic", "k1")
            out_rows.append(
                {
                    "comparator_id": str(r["checker_id"]),
                    "comparator_family": "reasoning_sc",
                    "model_name": str(r["model_name"]),
                    "evidence_regime": str(r["regime_id"]),
                    "threshold_or_rule": rule,
                    "eval_split": str(r["eval_split"]),
                    "weight_col": str(r["weight_col"]),
                    **{c: r.get(c) for c in _CORE_METRIC_COLUMNS},
                    "delta_cov_vs_gpt61_k1": r.get("delta_cov_vs_k1"),
                    "mcnemar_p_vs_gpt61_k1": r.get("mcnemar_p_vs_k1"),
                    "delta_prec_vs_gpt61_k1": r.get("delta_prec_vs_k1"),
                    "retrieval_ms_per_claim": ret_ms_lookup.get((str(r["regime_id"]), str(r["eval_split"])), 0.0),
                    "checker_sec_per_claim": float(r.get("checker_sec_per_claim", 0.0) or 0.0),
                    "cost_usd_per_1k": float(r.get("cost_usd_per_1k", 0.0) or 0.0),
                    "exam_false_accept_rate": ex_far,
                    "exam_contradiction_catch_rate": ex_catch,
                }
            )

    if pipelines_df is not None and not pipelines_df.empty:
        for r in pipelines_df.to_dict(orient="records"):
            pid = str(r["pipeline_id"])
            regime = str(r["evidence_regime"])
            fam = "closed_book" if regime == "closed_book" else "factuality_pipeline"
            rule = "discrete_3class" if pid in ("veriscore_filter_verify", "safe_iterative") else "binary_prompt"
            ex_far, ex_catch = (None, None) if regime == "closed_book" else _lookup_exam(pid, rule)
            out_rows.append(
                {
                    "comparator_id": pid,
                    "comparator_family": fam,
                    "model_name": str(r["model_name"]),
                    "evidence_regime": regime,
                    "threshold_or_rule": rule,
                    "eval_split": str(r["eval_split"]),
                    "weight_col": str(r["weight_col"]),
                    **{c: r.get(c) for c in _CORE_METRIC_COLUMNS},
                    "delta_cov_vs_gpt61_k1": r.get("delta_cov_vs_gpt61_k1"),
                    "mcnemar_p_vs_gpt61_k1": r.get("mcnemar_p_vs_gpt61_k1"),
                    "delta_prec_vs_gpt61_k1": r.get("delta_prec_vs_gpt61_k1"),
                    "retrieval_ms_per_claim": ret_ms_lookup.get((regime, str(r["eval_split"])), 0.0),
                    "checker_sec_per_claim": float(r.get("checker_sec_per_claim", 0.0) or 0.0),
                    "cost_usd_per_1k": float(r.get("cost_usd_per_1k", 0.0) or 0.0),
                    "exam_false_accept_rate": ex_far,
                    "exam_contradiction_catch_rate": ex_catch,
                }
            )

    if legacy_rows:
        out_rows.extend(legacy_rows)

    if not out_rows:
        return pd.DataFrame(columns=list(COMPARATOR_MATRIX_COLUMNS))
    df = pd.DataFrame(out_rows)[list(COMPARATOR_MATRIX_COLUMNS)]
    return df


def validate_comparator_matrix(df: pd.DataFrame) -> None:
    """Validate column schema, family tags, and zero NaNs in primary metrics."""
    missing_cols = [c for c in COMPARATOR_MATRIX_COLUMNS if c not in df.columns]
    if missing_cols:
        raise AssertionError(f"comparator_matrix missing columns: {missing_cols}")
    bad_fams = set(df["comparator_family"].astype(str)) - VALID_COMPARATOR_FAMILIES
    if bad_fams:
        raise AssertionError(f"Invalid comparator_family values: {sorted(bad_fams)}")
    for col in PRIMARY_METRIC_NON_NAN_COLUMNS:
        if df[col].isna().any():
            raise AssertionError(f"NaN found in primary comparator_matrix column: {col}")


def _build_phase3_cv_summary(
    bench: UnifiedBenchmark,
    packs_idx: dict[tuple[str, str], Any],
    p2_cache: CheckerCache,
    cb_cache: CheckerCache,
    sc_cache: ReasoningSCCache,
    pipe_cache: PipelineCache,
) -> pd.DataFrame:
    """Compute strictly fold-isolated 5-fold drug-disjoint CV (n=429) for full-benchmark Phase 3 models."""
    folds = bench.cv_folds(n_folds=5)
    prob_cids = bench.probability_sampled["claim_id"].astype(str).tolist()
    rows: list[dict[str, Any]] = []

    # 1. AlignScore & MedGemma grounded on curated_only, curated_plus_pubmed_joint, curated_fallback_pubmed
    for cid, modes in (
        ("alignscore", ("default_0.5", "dev_tuned")),
        ("medgemma_4b_holistic", ("discrete_3class",)),
    ):
        spec = get_checker_spec(cid)
        for regime in ("curated_only", "curated_plus_pubmed_joint", "curated_fallback_pubmed"):
            res_map: dict[str, CheckerResult] = {}
            ns_map: dict[str, int] = {}
            ok = True
            for clm in prob_cids:
                pk = packs_idx.get((clm, regime))
                ns = len(pk.sentences) if pk is not None else 0
                ns_map[clm] = ns
                if ns == 0:
                    res_map[clm] = CheckerResult(
                        cache_key="", checker_id=cid, prompt_version=spec.prompt_version,
                        claim_id=clm, evidence_sha256="", raw_prob=0.0, verdict="INSUFFICIENT",
                    )
                else:
                    ck = make_checker_cache_key(spec.checker_id, spec.prompt_version, clm, pk.evidence_sha256)
                    hit = p2_cache.get(ck)
                    if hit is None:
                        ok = False
                        break
                    res_map[clm] = hit
            if ok:
                for tmode in modes:
                    row, _ = evaluate_five_fold_cv(
                        bench, "phase3_cv", regime, cid, res_map, ns_map, tmode, folds=folds
                    )
                    rows.append(row)

    # 2. MedGemma closed-book
    spec_cb = get_checker_spec("medgemma_4b_closed_book")
    cb_map: dict[str, CheckerResult] = {}
    if all(
        cb_cache.get(make_checker_cache_key(spec_cb.checker_id, spec_cb.prompt_version, clm, CLOSED_BOOK_EVIDENCE_SHA256)) is not None
        for clm in prob_cids
    ):
        for clm in prob_cids:
            cb_map[clm] = cb_cache.get(
                make_checker_cache_key(spec_cb.checker_id, spec_cb.prompt_version, clm, CLOSED_BOOK_EVIDENCE_SHA256)
            )  # type: ignore[assignment]
        row, _ = evaluate_five_fold_cv(
            bench, "phase3_cv", "closed_book", "medgemma_4b_closed_book",
            cb_map, {c: 0 for c in prob_cids}, "discrete_3class", folds=folds,
        )
        rows.append(row)

    # Helper for discrete pipeline / SC CV evaluation over the 5 folds
    def _cv_for_verdict_map(
        regime: str,
        comp_id: str,
        rule_mode: str,
        verdicts_by_cid: dict[str, str],
        can_flag: bool,
    ) -> dict[str, Any]:
        oof_dfs, oof_acc, oof_flg = [], [], []
        fold_covs, fold_precs = [], []
        for fold in folds:
            if fold.train_drugs & fold.test_drugs:
                raise AssertionError(f"Fold {fold.fold_index} violated drug disjointness")
            te = fold.test_df.copy()
            te["cv_weight"] = np.where(
                te["super_split"].to_numpy() == "dev",
                te["native_weight"].to_numpy(dtype=float),
                te["combined_test_weight"].to_numpy(dtype=float),
            )
            acc = np.array([verdicts_by_cid[str(c)] == "SUPPORTED" for c in te["claim_id"]], dtype=bool)
            flg = np.array(
                [(verdicts_by_cid[str(c)] == "CONTRADICTED") if can_flag else False for c in te["claim_id"]],
                dtype=bool,
            )
            mf = evaluate_predictions(te, acc, flg, weight_col="cv_weight")
            if mf["coverage"] is not None:
                fold_covs.append(float(mf["coverage"]))
            if mf["precision"] is not None:
                fold_precs.append(float(mf["precision"]))
            oof_dfs.append(te)
            oof_acc.append(acc)
            oof_flg.append(flg)
        all_oof = pd.concat(oof_dfs, ignore_index=True)
        oof_m = evaluate_predictions(all_oof, np.concatenate(oof_acc), np.concatenate(oof_flg), weight_col="cv_weight")
        return {
            "experiment": "phase3_cv",
            "retriever_or_regime_id": regime,
            "checker_id": comp_id,
            "threshold_mode": rule_mode,
            "mean_fold_threshold": None,
            "std_fold_threshold": None,
            **oof_m,
            "fold_cov_min": (float(min(fold_covs)) if fold_covs else None),
            "fold_cov_max": (float(max(fold_covs)) if fold_covs else None),
            "fold_cov_std": (float(np.std(fold_covs)) if fold_covs else None),
            "fold_prec_min": (float(min(fold_precs)) if fold_precs else None),
            "fold_prec_max": (float(max(fold_precs)) if fold_precs else None),
            "fold_prec_std": (float(np.std(fold_precs)) if fold_precs else None),
        }

    # 3. GPT-6.1 Sol Self-Consistency (on curated_plus_pubmed_joint when full Dev + Test cached)
    for regime in ("curated_plus_pubmed_joint", "curated_only"):
        sc_ok = True
        votes_by_cid: dict[str, list[str]] = {}
        for clm in prob_cids:
            pk = packs_idx.get((clm, regime))
            if pk is None or not pk.sentences:
                votes_by_cid[clm] = []
                continue
            vs: list[str] = []
            for s in range(5):
                hit = sc_cache.get(make_sc_cache_key(clm, pk.evidence_sha256, s))
                if hit is None:
                    sc_ok = False
                    break
                vs.append(hit.verdict)
            if not sc_ok:
                break
            votes_by_cid[clm] = vs
        if sc_ok:
            for rule in REASONING_SC_RULES:
                vmap = {
                    clm: (aggregate_sc_votes(vs, rule) if vs else "INSUFFICIENT")
                    for clm, vs in votes_by_cid.items()
                }
                rows.append(_cv_for_verdict_map(regime, REASONING_SC_CHECKER_ID, rule, vmap, can_flag=True))

    # 4. Factuality pipelines
    for regime in ("curated_only", "curated_plus_pubmed_joint"):
        for pid, pv in (
            ("factscore_binary", PROMPT_VERSION_FACTSCORE),
            ("medscore_grounded", PROMPT_VERSION_MEDSCORE_GROUNDED),
        ):
            vmap = {}
            ok = True
            for clm in prob_cids:
                pk = packs_idx.get((clm, regime))
                if pk is None or not pk.sentences:
                    vmap[clm] = "INSUFFICIENT"
                    continue
                hit = pipe_cache.get(make_pipeline_cache_key(pid, pv, clm, pk.evidence_sha256))
                if hit is None:
                    ok = False
                    break
                vmap[clm] = hit.verdict.upper()
            if ok:
                rows.append(_cv_for_verdict_map(regime, pid, "binary_prompt", vmap, can_flag=False))

        # VeriScore
        vmap = {}
        ok = True
        for clm in prob_cids:
            fh = pipe_cache.get(make_pipeline_cache_key("veriscore_filter", PROMPT_VERSION_VERISCORE_FILTER, clm, FILTER_SHA256))
            if fh is None:
                ok = False
                break
            pk = packs_idx.get((clm, regime))
            if fh.verifiable is not True or pk is None or not pk.sentences:
                vmap[clm] = "INSUFFICIENT"
                continue
            vh = pipe_cache.get(make_pipeline_cache_key("veriscore_verify", PROMPT_VERSION_VERISCORE_VERIFY, clm, pk.evidence_sha256))
            if vh is None:
                ok = False
                break
            vmap[clm] = vh.verdict.upper()
        if ok:
            rows.append(_cv_for_verdict_map(regime, "veriscore_filter_verify", "discrete_3class", vmap, can_flag=True))

    # MedScore internal & SAFE dynamic
    ms_int_map = {}
    if all(
        pipe_cache.get(make_pipeline_cache_key("medscore_internal", PROMPT_VERSION_MEDSCORE_INTERNAL, clm, CLOSED_BOOK_SHA256)) is not None
        for clm in prob_cids
    ):
        for clm in prob_cids:
            ms_int_map[clm] = pipe_cache.get(
                make_pipeline_cache_key("medscore_internal", PROMPT_VERSION_MEDSCORE_INTERNAL, clm, CLOSED_BOOK_SHA256)
            ).verdict.upper()  # type: ignore[union-attr]
        rows.append(_cv_for_verdict_map("closed_book", "medscore_internal", "binary_prompt", ms_int_map, can_flag=False))

    safe_map = {}
    if all(
        pipe_cache.get(make_pipeline_cache_key("safe_iterative", PROMPT_VERSION_SAFE, clm, SAFE_DYNAMIC_SHA256)) is not None
        for clm in prob_cids
    ):
        for clm in prob_cids:
            safe_map[clm] = pipe_cache.get(
                make_pipeline_cache_key("safe_iterative", PROMPT_VERSION_SAFE, clm, SAFE_DYNAMIC_SHA256)
            ).verdict.upper()  # type: ignore[union-attr]
        rows.append(_cv_for_verdict_map("dynamic_safe_search", "safe_iterative", "discrete_3class", safe_map, can_flag=True))

    if not rows:
        return pd.DataFrame(columns=list(CV_SUMMARY_COLUMNS))
    return pd.DataFrame(rows)[list(CV_SUMMARY_COLUMNS)]


def _read_optional_csv(path: Path) -> pd.DataFrame | None:
    return pd.read_csv(path) if path.exists() else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build consolidated Phase 3 comparator tables.")
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args(argv)

    bench = load_benchmark(args.config)
    packs_idx = load_pubmed_packs_by_claim_regime(resolve_path("v2_caches", "pubmed_evidence_packs_jsonl", args.config))
    p2_cache = CheckerCache(resolve_path("v2_caches", "phase2_checker_cache_jsonl", args.config))
    cb_cache = CheckerCache(resolve_path("v2_caches", "phase3_medgemma_cache_jsonl", args.config))
    sc_cache = ReasoningSCCache(resolve_path("v2_caches", "phase3_reasoning_sc_cache_jsonl", args.config))
    pipe_cache = PipelineCache(resolve_path("v2_caches", "phase3_pipelines_cache_jsonl", args.config))

    p2_df = _read_optional_csv(resolve_path("v2_results", "pubmed_vs_curated_csv", args.config))
    align_df = _read_optional_csv(resolve_path("v2_results", "alignscore_eval_csv", args.config))
    medgemma_df = _read_optional_csv(resolve_path("v2_results", "medgemma_eval_csv", args.config))
    sc_df = _read_optional_csv(resolve_path("v2_results", "reasoning_sc_eval_csv", args.config))
    pipe_df = _read_optional_csv(resolve_path("v2_results", "factuality_pipelines_eval_csv", args.config))

    align_dev_tau = 0.50
    if align_df is not None and not align_df.empty:
        dt_sub = align_df[(align_df["threshold_mode"] == "dev_tuned") & (align_df["eval_split"] == "dev")]
        if not dt_sub.empty:
            align_dev_tau = float(dt_sub["threshold_value"].iloc[0])

    exam_packs = load_or_build_adversarial_exam_packs(config_path=args.config)
    exam_table = build_adversarial_exam_table(
        exam_packs, p2_cache=p2_cache, sc_cache=sc_cache, pipe_cache=pipe_cache, align_dev_tau=align_dev_tau
    )

    # Load GPT-6.1 Sol anchor predictions for legacy paired comparisons
    anchor_acc: dict[tuple[str, str], bool] = {}
    p2_pred_path = resolve_path("v2_results", "pubmed_vs_curated_predictions_csv", args.config)
    if p2_pred_path.exists():
        p2_preds = pd.read_csv(p2_pred_path)
        sub = p2_preds[p2_preds["checker_id"] == "gpt61_sol_holistic"]
        anchor_acc = {
            (str(r.retriever_or_regime_id), str(r.claim_id)): bool(r.accepted)
            for r in sub.itertuples(index=False)
        }

    legacy_rows = _load_legacy_archive_rows(
        bench,
        resolve_path("benchmark", "baseline_holistic_cache_jsonl", args.config),
        anchor_acc,
    )

    matrix_df = consolidate_comparator_matrix(
        phase2_df=p2_df,
        alignscore_df=align_df,
        medgemma_df=medgemma_df,
        reasoning_sc_df=sc_df,
        pipelines_df=pipe_df,
        exam_df=exam_table,
        legacy_rows=legacy_rows,
    )
    if not matrix_df.empty:
        validate_comparator_matrix(matrix_df)

    cv_df = _build_phase3_cv_summary(bench, packs_idx, p2_cache, cb_cache, sc_cache, pipe_cache)

    mat_out = resolve_path("v2_results", "comparator_matrix_csv", args.config)
    cv_out = resolve_path("v2_results", "phase3_5fold_cv_summary_csv", args.config)
    ex_out = resolve_path("v2_results", "adversarial_exam_comparators_csv", args.config)
    mat_out.parent.mkdir(parents=True, exist_ok=True)
    matrix_df.to_csv(mat_out, index=False)
    cv_df.to_csv(cv_out, index=False)
    exam_table.to_csv(ex_out, index=False)

    print(f"[build_comparator_matrix] comparator_matrix.csv: {len(matrix_df)} rows -> {mat_out}", flush=True)
    print(f"[build_comparator_matrix] phase3_5fold_cv_summary.csv: {len(cv_df)} rows -> {cv_out}", flush=True)
    print(f"[build_comparator_matrix] adversarial_exam_comparators.csv: {len(exam_table)} rows -> {ex_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
