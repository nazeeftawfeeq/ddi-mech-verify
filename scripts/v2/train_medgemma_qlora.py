"""Phase 5C CLI — Model B: 4-Bit QLoRA Anti-Sycophancy `MedGemma-4B-IT`.

Trains and evaluates 2 GPU runs (`$0.00` API spend) strictly on the zero-benchmark-drug
training corpus (`results/v2/caches/phase5_training_corpus.parquet`):
  1. `medgemma_4b_qlora_prose_only` (LM-only 4-bit NF4 QLoRA, `prose_only`)
  2. `medgemma_4b_qlora_prose_plus_kb` (Primary Model B: LM-only 4-bit NF4 QLoRA, `prose_plus_kb`)

Design guarantees:
  - Hard zero-benchmark-drug leakage gate (`load_and_verify_training_corpus`) runs before
    every training run AND inside `--dry-run`.
  - Vision tower & multimodal projector explicitly frozen; LoRA attached strictly to
    `language_model` linear projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`,
    `up_proj`, `down_proj`).
  - Completion-only `-100` loss masking with `1.3x` sample weight on `CONTRADICTED` and
    `kb_dual_role_insufficient` examples.
  - Exact multi-token verdict log-prob scoring + greedy JSON generation (`max_new_tokens=140`)
    cached in `results/v2/caches/phase5_medgemma_qlora_preds.jsonl` (malformed JSON never cached).
  - Calibration & Evaluation (Zero Test Leakage):
      - Temperature scaling + Split-Conformal selective thresholds calibrated strictly on
        100% of `bench.dev` (`n = 209`, `bench.assert_no_test_drug_leakage()`), applied
        unchanged to `test_random (120)`, `test_weighted (220)`, `test_full (250)`, and
        `adversarial_exam (126)`.
      - Strictly fold-isolated 5-fold drug-disjoint CV (`n = 429`).
      - Dev `B_evidence` (`67` non-UNSURE pairs) & external `SciFact claims_dev` (`340`).
      - Exports `results/v2/phase5_qlora_eval.csv`, merges Model B rows cleanly into
        `results/v2/phase5_conformal_curves.csv` and `results/v2/scifact_external_eval.csv`,
        and prints Before vs. After QLoRA anti-sycophancy deltas vs. Phase 3 off-the-shelf
        `google/medgemma-4b-it`.
"""

from __future__ import annotations

import argparse
import gc
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

try:
    from dotenv import load_dotenv

    load_dotenv(_REPO_ROOT / ".env", override=False)
except Exception:
    pass
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
import pandas as pd

from scripts.v2.train_local_encoder import (
    EVAL_REGIMES,
    _add_cv_weight,
    _argmax_masks,
    _precompute_benchmark_kb_map,
    _precompute_exam_kb_map,
    load_and_verify_training_corpus,
)
from src.adjudication.label_store import DrugBankNames
from src.v2.adversarial_exam import (
    AdversarialExamPack,
    evaluate_adversarial_exam,
    load_or_build_adversarial_exam_packs,
    packs_to_dataframe,
)
from src.v2.benchmark import UnifiedBenchmark, evaluate_predictions, load_benchmark
from src.v2.conformal_calibration import (
    CONFORMAL_CURVES_COLUMNS,
    ConformalCalibrationResult,
    apply_temperature_scaling,
    calibrate_conformal_selective,
    evaluate_conformal_curves,
    predict_selective,
)
from src.v2.kb_linearizer import MODE_PROSE_ONLY, MODE_PROSE_PLUS_KB
from src.v2.local_encoder import (
    CANONICAL_ID2LABEL,
    ENCODER_EVAL_COLUMNS,
    SCIFACT_EVAL_COLUMNS,
    compute_text_sha256,
    evaluate_scifact_predictions,
    load_b_evidence_diagnostic,
)
from src.v2.local_qlora import (
    DEFAULT_MEDGEMMA_BACKBONE,
    MedGemmaQloraVerifier,
    QloraInferenceTask,
    QloraPredictionCache,
    QloraPredictionRecord,
    QloraTrainConfig,
    make_qlora_cache_key,
)
from src.v2.paths import resolve_path
from src.v2.pd_axis_kb import ClinicalPDAxisKB
from src.v2.pubmed_retrieval import PubMedEvidencePack, load_pubmed_packs_by_claim_regime
from src.v2.role_kb import load_role_kb
from src.v2.training_corpus import load_scifact_pairs

EXPERIMENT_NAME: str = "phase5c_medgemma_qlora"


@dataclass(frozen=True)
class QloraRunSpec:
    """Declarative specification for one Model B QLoRA variant."""

    model_id: str
    input_mode: str
    save_model_key: str


DEFAULT_QLORA_RUN_SPECS: tuple[QloraRunSpec, ...] = (
    QloraRunSpec(
        model_id="medgemma_4b_qlora_prose_only",
        input_mode=MODE_PROSE_ONLY,
        save_model_key="medgemma_4b_qlora_prose_only_dir",
    ),
    QloraRunSpec(
        model_id="medgemma_4b_qlora_prose_plus_kb",
        input_mode=MODE_PROSE_PLUS_KB,
        save_model_key="medgemma_4b_qlora_prose_plus_kb_dir",
    ),
)


# ---------------------------------------------------------------------------
# Task Builders
# ---------------------------------------------------------------------------


def _build_all_qlora_eval_tasks(
    bench: UnifiedBenchmark,
    packs_idx: dict[tuple[str, str], PubMedEvidencePack],
    bench_kb_map: dict[str, str],
    exam_packs: Sequence[AdversarialExamPack],
    exam_kb_map: dict[str, str],
    scifact_dev_records: Sequence[dict[str, Any]],
    b_ev_df: pd.DataFrame,
    input_mode: str,
) -> dict[str, list[QloraInferenceTask]]:
    tasks_by_group: dict[str, list[QloraInferenceTask]] = {}

    for regime in EVAL_REGIMES:
        t_list: list[QloraInferenceTask] = []
        for row in bench.all_claims.itertuples(index=False):
            cid = str(row.claim_id)
            pack = packs_idx.get((cid, regime))
            prose = "\n".join(s.sentence for s in pack.sentences) if (pack and pack.sentences) else ""
            kb_txt = bench_kb_map.get(cid, "") if input_mode == MODE_PROSE_PLUS_KB else ""
            sha = compute_text_sha256(prose, kb_txt, input_mode)
            t_list.append(
                QloraInferenceTask(
                    claim_id=cid,
                    claim_text=str(row.claim_text),
                    prose_text=prose,
                    kb_text=kb_txt,
                    regime=regime,
                    evidence_sha256=sha,
                )
            )
        tasks_by_group[regime] = t_list

    ex_tasks: list[QloraInferenceTask] = []
    for pack in exam_packs:
        prose = "\n".join(pack.sentences) if pack.sentences else ""
        kb_txt = exam_kb_map.get(pack.item_id, "") if input_mode == MODE_PROSE_PLUS_KB else ""
        sha = compute_text_sha256(prose, kb_txt, input_mode)
        ex_tasks.append(
            QloraInferenceTask(
                claim_id=pack.item_id,
                claim_text=pack.claim_text,
                prose_text=prose,
                kb_text=kb_txt,
                regime="adversarial_exam",
                evidence_sha256=sha,
            )
        )
    tasks_by_group["adversarial_exam"] = ex_tasks

    sf_tasks: list[QloraInferenceTask] = []
    for idx, rec in enumerate(scifact_dev_records):
        cid = f"scifact_dev:{rec['scifact_claim_id']}:{rec['doc_id']}:{idx}"
        prose = str(rec["evidence_text"])
        sha = compute_text_sha256(prose, "", input_mode)
        sf_tasks.append(
            QloraInferenceTask(
                claim_id=cid,
                claim_text=str(rec["claim_text"]),
                prose_text=prose,
                kb_text="",
                regime="scifact_dev",
                evidence_sha256=sha,
            )
        )
    tasks_by_group["scifact_dev"] = sf_tasks

    be_tasks: list[QloraInferenceTask] = []
    for row in b_ev_df.itertuples(index=False):
        cid = f"b_evidence:{row.item_id}"
        prose = str(row.evidence_text)
        sha = compute_text_sha256(prose, "", input_mode)
        be_tasks.append(
            QloraInferenceTask(
                claim_id=cid,
                claim_text=str(row.claim_text),
                prose_text=prose,
                kb_text="",
                regime="b_evidence",
                evidence_sha256=sha,
            )
        )
    tasks_by_group["b_evidence"] = be_tasks

    return tasks_by_group


def _all_qlora_tasks_cached(
    cache: QloraPredictionCache,
    model_id: str,
    input_mode: str,
    tasks_by_group: dict[str, list[QloraInferenceTask]],
) -> bool:
    for t_list in tasks_by_group.values():
        for t in t_list:
            ck = make_qlora_cache_key(
                model_variant=model_id,
                input_mode=input_mode,
                regime=t.regime,
                claim_id=t.claim_id,
                evidence_sha256=t.evidence_sha256,
            )
            if cache.get(ck) is None:
                return False
    return True


def _load_cached_qlora_records(
    cache: QloraPredictionCache,
    model_id: str,
    input_mode: str,
    tasks_by_group: dict[str, list[QloraInferenceTask]],
) -> dict[str, list[QloraPredictionRecord]]:
    out: dict[str, list[QloraPredictionRecord]] = {}
    for group, t_list in tasks_by_group.items():
        recs: list[QloraPredictionRecord] = []
        for t in t_list:
            ck = make_qlora_cache_key(
                model_variant=model_id,
                input_mode=input_mode,
                regime=t.regime,
                claim_id=t.claim_id,
                evidence_sha256=t.evidence_sha256,
            )
            rec = cache.get(ck)
            if rec is None:
                raise RuntimeError(f"Expected cached QLoRA prediction for {model_id}/{input_mode}/{t.claim_id}")
            recs.append(rec)
        out[group] = recs
    return out


# ---------------------------------------------------------------------------
# Calibration & Evaluation (Identical Protocol to Phase 5B)
# ---------------------------------------------------------------------------


def _records_to_logits_map(records: Sequence[QloraPredictionRecord]) -> dict[str, np.ndarray]:
    return {r.claim_id: np.array(r.logits_tuple(), dtype=np.float64) for r in records}


def _eval_row_dict(
    *,
    model_id: str,
    backbone: str,
    input_mode: str,
    evidence_regime: str,
    calibration_mode: str,
    tau_sup: float,
    tau_con: float,
    temperature: float,
    eval_split: str,
    weight_col: str,
    metrics: dict[str, Any],
    sec_per_claim: float,
    exam_far: float,
    exam_catch: float,
    scifact_macro_f1: float,
    b_ev_stats: dict[str, Any],
) -> dict[str, Any]:
    return {
        "experiment": EXPERIMENT_NAME,
        "model_id": model_id,
        "backbone": backbone,
        "input_mode": input_mode,
        "evidence_regime": evidence_regime,
        "calibration_mode": calibration_mode,
        "tau_sup": round(float(tau_sup), 4),
        "tau_con": round(float(tau_con), 4),
        "temperature": round(float(temperature), 4),
        "eval_split": eval_split,
        "weight_col": weight_col,
        **metrics,
        "sec_per_claim": round(float(sec_per_claim), 5),
        "cost_usd_per_1k": 0.0,
        "exam_far": round(float(exam_far), 5),
        "exam_catch": round(float(exam_catch), 5),
        "scifact_macro_f1": round(float(scifact_macro_f1), 5),
        "b_evidence_macro_f1": round(float(b_ev_stats["macro_f1"]), 5),
        "b_evidence_acc": round(float(b_ev_stats["accuracy"]), 5),
        "b_evidence_contra_recall": round(float(b_ev_stats["contradict_recall"]), 5),
        "b_evidence_ffr": round(float(b_ev_stats["false_flag_rate_on_support"]), 5),
    }


def _evaluate_qlora_variant_from_records(
    *,
    model_id: str,
    backbone: str,
    input_mode: str,
    bench: UnifiedBenchmark,
    cv_folds: Sequence[Any],
    exam_df: pd.DataFrame,
    scifact_dev_records: Sequence[dict[str, Any]],
    b_ev_df: pd.DataFrame,
    recs_by_group: dict[str, list[QloraPredictionRecord]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """Run Dev->Test, 5-fold CV, conformal curves, exam, SciFact, and B_evidence evals."""
    eval_rows: list[dict[str, Any]] = []
    curve_rows: list[dict[str, Any]] = []

    # Diagnostics: parse failures & agreement between generated JSON verdict and exact logprob argmax
    all_recs = [r for grp in recs_by_group.values() for r in grp]
    n_failed = sum(1 for r in all_recs if r.failed)
    n_non_empty = sum(1 for r in all_recs if r.reasoning != "no_evidence")
    n_agree = sum(
        1
        for r in all_recs
        if (not r.failed)
        and r.generated_verdict == CANONICAL_ID2LABEL[int(np.argmax(r.logits_tuple()))]
    )
    diag = {
        "n_total": len(all_recs),
        "n_non_empty": n_non_empty,
        "n_failed": n_failed,
        "logprob_gen_agreement": float(n_agree / max(1, len(all_recs) - n_failed)),
    }

    # 1. External SciFact evaluation (raw 3-class exact logprob argmax, 340 pairs)
    sf_recs = recs_by_group["scifact_dev"]
    sf_logits = np.array([r.logits_tuple() for r in sf_recs], dtype=np.float64)
    sf_pred_labels = [CANONICAL_ID2LABEL[int(i)] for i in np.argmax(sf_logits, axis=1)]
    sf_gold_labels = [str(rec["label"]) for rec in scifact_dev_records]
    sf_sec = float(np.mean([r.latency_sec for r in sf_recs])) if sf_recs else 0.0
    sf_row_full = evaluate_scifact_predictions(
        sf_gold_labels,
        sf_pred_labels,
        model_id=model_id,
        backbone=backbone,
        input_mode=input_mode,
        sec_per_claim=sf_sec,
        cost_usd_per_1k=0.0,
    )
    scifact_row = {col: sf_row_full[col] for col in SCIFACT_EVAL_COLUMNS}

    # 2. Dev B_evidence diagnostic (67 non-UNSURE pairs)
    be_recs = recs_by_group["b_evidence"]
    be_logits = np.array([r.logits_tuple() for r in be_recs], dtype=np.float64)
    be_pred_labels = [CANONICAL_ID2LABEL[int(i)] for i in np.argmax(be_logits, axis=1)]
    be_gold_labels = [str(x) for x in b_ev_df["label"].tolist()]
    b_ev_stats = evaluate_scifact_predictions(
        be_gold_labels,
        be_pred_labels,
        model_id=model_id,
        backbone=backbone,
        input_mode=input_mode,
    )

    # 3. Adversarial exam (126 items)
    ex_recs = recs_by_group["adversarial_exam"]
    ex_logits = np.array([r.logits_tuple() for r in ex_recs], dtype=np.float64)
    ex_acc_raw, ex_flg_raw = _argmax_masks(ex_logits)
    ex_eval_raw = evaluate_adversarial_exam(exam_df, ex_acc_raw, ex_flg_raw)

    cur_recs = recs_by_group["curated_only"]
    cur_map = _records_to_logits_map(cur_recs)
    cur_dev_logits = np.stack([cur_map[str(c)] for c in bench.dev["claim_id"]], axis=0)
    cur_cal: ConformalCalibrationResult = calibrate_conformal_selective(
        bench.dev,
        cur_dev_logits,
        bench=bench,
        enforce_no_test_leakage=True,
        weight_col="native_weight",
    )
    ex_probs_cal = apply_temperature_scaling(ex_logits, cur_cal.temperature)
    ex_acc_cal, ex_flg_cal, _ = predict_selective(
        ex_probs_cal, cur_cal.primary_tau_sup, cur_cal.primary_tau_con
    )
    ex_eval_cal = evaluate_adversarial_exam(exam_df, ex_acc_cal, ex_flg_cal)

    slices: list[tuple[str, pd.DataFrame, str | None]] = [
        ("dev", bench.dev, "native_weight"),
        ("test_random", bench.test_random, None),
        ("test_weighted", bench.test_weighted, "combined_test_weight"),
        ("test_full", bench.test_full, None),
    ]

    for regime in EVAL_REGIMES:
        reg_recs = recs_by_group[regime]
        lmap = _records_to_logits_map(reg_recs)
        sec_per_claim = float(np.mean([r.latency_sec for r in reg_recs])) if reg_recs else 0.0

        dev_logits = np.stack([lmap[str(c)] for c in bench.dev["claim_id"]], axis=0)
        cal = (
            cur_cal
            if regime == "curated_only"
            else calibrate_conformal_selective(
                bench.dev,
                dev_logits,
                bench=bench,
                enforce_no_test_leakage=True,
                weight_col="native_weight",
            )
        )

        alpha_map_acc = {pt.target_alpha: pt for pt in cal.accept_points}
        alpha_map_flg = {pt.target_alpha: pt for pt in cal.flag_points}
        cal_modes: list[tuple[str, float, float, float, float, float]] = [
            (
                "raw_argmax",
                0.0,
                0.0,
                1.0,
                float(ex_eval_raw["false_accept_rate"]),
                float(ex_eval_raw["contradiction_catch_rate"]),
            ),
            (
                "dev_conformal",
                cal.primary_tau_sup,
                cal.primary_tau_con,
                cal.temperature,
                float(ex_eval_cal["false_accept_rate"]),
                float(ex_eval_cal["contradiction_catch_rate"]),
            ),
            (
                "alpha_0.01",
                alpha_map_acc[0.01].tau,
                alpha_map_flg[0.005].tau,
                cal.temperature,
                float(ex_eval_cal["false_accept_rate"]),
                float(ex_eval_cal["contradiction_catch_rate"]),
            ),
            (
                "alpha_0.02",
                alpha_map_acc[0.02].tau,
                alpha_map_flg[0.01].tau,
                cal.temperature,
                float(ex_eval_cal["false_accept_rate"]),
                float(ex_eval_cal["contradiction_catch_rate"]),
            ),
            (
                "alpha_0.05",
                alpha_map_acc[0.05].tau,
                alpha_map_flg[0.025].tau,
                cal.temperature,
                float(ex_eval_cal["false_accept_rate"]),
                float(ex_eval_cal["contradiction_catch_rate"]),
            ),
        ]

        for split_name, split_df, w_col in slices:
            s_logits = np.stack([lmap[str(c)] for c in split_df["claim_id"]], axis=0)
            s_probs_cal = apply_temperature_scaling(s_logits, cal.temperature)

            for cal_mode, tau_s, tau_c, temp_val, ex_far_v, ex_catch_v in cal_modes:
                if cal_mode == "raw_argmax":
                    acc_m, flg_m = _argmax_masks(s_logits)
                else:
                    acc_m, flg_m, _ = predict_selective(s_probs_cal, tau_s, tau_c)
                m = evaluate_predictions(split_df, acc_m, flg_m, weight_col=w_col)
                eval_rows.append(
                    _eval_row_dict(
                        model_id=model_id,
                        backbone=backbone,
                        input_mode=input_mode,
                        evidence_regime=regime,
                        calibration_mode=cal_mode,
                        tau_sup=tau_s,
                        tau_con=tau_c,
                        temperature=temp_val,
                        eval_split=split_name,
                        weight_col=w_col or "unweighted",
                        metrics=m,
                        sec_per_claim=sec_per_claim,
                        exam_far=ex_far_v,
                        exam_catch=ex_catch_v,
                        scifact_macro_f1=float(sf_row_full["macro_f1"]),
                        b_ev_stats=b_ev_stats,
                    )
                )

            curve_rows.extend(
                evaluate_conformal_curves(
                    cal,
                    split_df,
                    s_logits,
                    model_id=model_id,
                    input_mode=input_mode,
                    evidence_regime=regime,
                    eval_split=split_name,
                    weight_col=w_col,
                )
            )

        # Strictly Fold-Isolated 5-Fold Drug-Disjoint CV (n = 429)
        oof_dfs: list[pd.DataFrame] = []
        oof_masks: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {
            mode_name: ([], []) for mode_name, *_ in cal_modes
        }
        fold_stats: dict[str, list[tuple[float, float, float]]] = {
            mode_name: [] for mode_name, *_ in cal_modes
        }

        for fold in cv_folds:
            if fold.train_drugs & fold.test_drugs:
                raise AssertionError(f"Fold {fold.fold_index} violated drug disjointness!")
            tr_df = _add_cv_weight(fold.train_df)
            te_df = _add_cv_weight(fold.test_df)
            tr_logits = np.stack([lmap[str(c)] for c in tr_df["claim_id"]], axis=0)
            te_logits = np.stack([lmap[str(c)] for c in te_df["claim_id"]], axis=0)

            f_cal = calibrate_conformal_selective(
                tr_df,
                tr_logits,
                bench=None,
                enforce_no_test_leakage=False,
                weight_col="cv_weight",
            )
            te_probs = apply_temperature_scaling(te_logits, f_cal.temperature)
            f_acc_map = {pt.target_alpha: pt.tau for pt in f_cal.accept_points}
            f_flg_map = {pt.target_alpha: pt.tau for pt in f_cal.flag_points}

            fold_mode_params = {
                "raw_argmax": (0.0, 0.0, 1.0),
                "dev_conformal": (f_cal.primary_tau_sup, f_cal.primary_tau_con, f_cal.temperature),
                "alpha_0.01": (f_acc_map[0.01], f_flg_map[0.005], f_cal.temperature),
                "alpha_0.02": (f_acc_map[0.02], f_flg_map[0.01], f_cal.temperature),
                "alpha_0.05": (f_acc_map[0.05], f_flg_map[0.025], f_cal.temperature),
            }

            oof_dfs.append(te_df)
            for mode_name, (ts, tc, tv) in fold_mode_params.items():
                if mode_name == "raw_argmax":
                    a_f, fl_f = _argmax_masks(te_logits)
                else:
                    a_f, fl_f, _ = predict_selective(te_probs, ts, tc)
                oof_masks[mode_name][0].append(a_f)
                oof_masks[mode_name][1].append(fl_f)
                fold_stats[mode_name].append((ts, tc, tv))

        all_oof_df = pd.concat(oof_dfs, ignore_index=True)
        for mode_name, _, _, _, ex_far_v, ex_catch_v in cal_modes:
            all_acc = np.concatenate(oof_masks[mode_name][0])
            all_flg = np.concatenate(oof_masks[mode_name][1])
            m_cv = evaluate_predictions(all_oof_df, all_acc, all_flg, weight_col="cv_weight")
            mean_ts = float(np.mean([x[0] for x in fold_stats[mode_name]]))
            mean_tc = float(np.mean([x[1] for x in fold_stats[mode_name]]))
            mean_tv = float(np.mean([x[2] for x in fold_stats[mode_name]]))
            eval_rows.append(
                _eval_row_dict(
                    model_id=model_id,
                    backbone=backbone,
                    input_mode=input_mode,
                    evidence_regime=regime,
                    calibration_mode=mode_name,
                    tau_sup=mean_ts,
                    tau_con=mean_tc,
                    temperature=mean_tv,
                    eval_split="cv_5fold",
                    weight_col="cv_weight",
                    metrics=m_cv,
                    sec_per_claim=sec_per_claim,
                    exam_far=ex_far_v,
                    exam_catch=ex_catch_v,
                    scifact_macro_f1=float(sf_row_full["macro_f1"]),
                    b_ev_stats=b_ev_stats,
                )
            )

    return eval_rows, curve_rows, scifact_row, diag


def _merge_csv_rows(
    csv_path: Path,
    new_df: pd.DataFrame,
    columns: Sequence[str],
    key_cols: Sequence[str],
) -> pd.DataFrame:
    """Merge new rows into an existing CSV idempotently, preserving unrelated Phase 5B rows."""
    if csv_path.exists():
        old_df = pd.read_csv(csv_path)
        new_keys = set(zip(*(new_df[c].astype(str) for c in key_cols)))
        keep_mask = [
            k not in new_keys
            for k in zip(*(old_df[c].astype(str) for c in key_cols))
        ]
        merged = pd.concat([old_df.loc[keep_mask], new_df], ignore_index=True)
    else:
        merged = new_df.copy()
    merged = merged.reindex(columns=list(columns))
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(csv_path, index=False)
    return merged


def _print_before_after_medgemma_summary(
    eval_df: pd.DataFrame,
    config_path: str | None = None,
) -> None:
    """Print Before (Phase 3 off-the-shelf MedGemma) vs. After (Phase 5C QLoRA) comparison."""
    print("\n[Phase 5C Anti-Sycophancy Before vs. After Summary]", flush=True)
    try:
        p3_eval = pd.read_csv(resolve_path("v2_results", "medgemma_eval_csv", config_path))
        p3_exam = pd.read_csv(
            resolve_path("v2_results", "adversarial_exam_comparators_csv", config_path)
        )
        p3_tf = p3_eval[
            (p3_eval["checker_id"] == "medgemma_4b_holistic")
            & (p3_eval["regime_id"] == "curated_plus_pubmed_joint")
            & (p3_eval["eval_split"] == "test_full")
        ]
        p3_tr = p3_eval[
            (p3_eval["checker_id"] == "medgemma_4b_holistic")
            & (p3_eval["regime_id"] == "curated_plus_pubmed_joint")
            & (p3_eval["eval_split"] == "test_random")
        ]
        p3_ex = p3_exam[p3_exam["comparator_id"] == "medgemma_4b_holistic"]
        if len(p3_tf) and len(p3_tr) and len(p3_ex):
            print(
                f"  BEFORE (Phase 3 off-the-shelf medgemma_4b_holistic | curated+PubMed): "
                f"TestRand cov={float(p3_tr['coverage'].iloc[0]):.3f} prec={float(p3_tr['precision'].iloc[0]):.3f} | "
                f"TestFull f_sens_raw={float(p3_tf['false_sensitivity_raw'].iloc[0]):.3f} "
                f"ffr={float(p3_tf['false_flag_rate'].iloc[0]):.3f} | "
                f"Exam FAR={float(p3_ex['false_accept_rate'].iloc[0]):.3f} "
                f"Catch={float(p3_ex['contradiction_catch_rate'].iloc[0]):.3f}",
                flush=True,
            )
    except Exception as exc:
        print(f"  (Could not load Phase 3 baseline CSV for display: {exc})", flush=True)

    for mid in eval_df["model_id"].unique():
        for cal_m in ("raw_argmax", "dev_conformal"):
            sub_tr = eval_df[
                (eval_df["model_id"] == mid)
                & (eval_df["evidence_regime"] == "curated_plus_pubmed_joint")
                & (eval_df["calibration_mode"] == cal_m)
                & (eval_df["eval_split"] == "test_random")
            ]
            sub_tf = eval_df[
                (eval_df["model_id"] == mid)
                & (eval_df["evidence_regime"] == "curated_plus_pubmed_joint")
                & (eval_df["calibration_mode"] == cal_m)
                & (eval_df["eval_split"] == "test_full")
            ]
            sub_cv = eval_df[
                (eval_df["model_id"] == mid)
                & (eval_df["evidence_regime"] == "curated_plus_pubmed_joint")
                & (eval_df["calibration_mode"] == cal_m)
                & (eval_df["eval_split"] == "cv_5fold")
            ]
            if len(sub_tr) and len(sub_tf) and len(sub_cv):
                r_tr = sub_tr.iloc[0]
                r_tf = sub_tf.iloc[0]
                r_cv = sub_cv.iloc[0]
                print(
                    f"  AFTER  ({mid} | {cal_m}): "
                    f"TestRand cov={r_tr['coverage']:.3f} prec={r_tr['precision'] or 0.0:.3f} | "
                    f"TestFull f_sens_raw={r_tf['false_sensitivity_raw']:.3f} ffr={r_tf['false_flag_rate']:.3f} | "
                    f"CV5 cov={r_cv['coverage']:.3f} prec={r_cv['precision'] or 0.0:.3f} "
                    f"f_sens_raw={r_cv['false_sensitivity_raw']:.3f} ffr={r_cv['false_flag_rate']:.3f} | "
                    f"Exam FAR={r_tf['exam_far']:.3f} Catch={r_tf['exam_catch']:.3f} | "
                    f"SciFact F1={r_tf['scifact_macro_f1']:.3f}",
                    flush=True,
                )


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Phase 5C: Train & evaluate Model B (4-bit QLoRA Anti-Sycophancy MedGemma-4B-IT)."
    )
    parser.add_argument("--config", type=str, default=None, help="Path to config/paths.yaml.")
    parser.add_argument("--backbone", type=str, default=DEFAULT_MEDGEMMA_BACKBONE)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--max-length", type=int, default=768)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--variants",
        nargs="+",
        default=None,
        help="Subset of model_id variants to run (default: prose_only + prose_plus_kb).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Verify corpus anti-leakage, KB linearization, and task counts without GPU training.",
    )
    parser.add_argument(
        "--force-retrain",
        action="store_true",
        default=False,
        help="Retrain adapters & re-score even if cached predictions/adapters already exist.",
    )
    args = parser.parse_args(argv)

    bench = load_benchmark(args.config)
    corpus_path = resolve_path("v2_caches", "phase5_training_corpus_parquet", args.config)
    vocab_csv = resolve_path("raw", "drugbank_vocab_csv", args.config)

    print("[Phase 5C] Verifying strictly zero-benchmark-drug training corpus...", flush=True)
    corpus_df = load_and_verify_training_corpus(corpus_path, bench, vocab_csv)
    print(
        f"  Corpus verified: {len(corpus_df)} rows "
        f"(train={(corpus_df['val_split'] == 'train').sum()}, "
        f"val={(corpus_df['val_split'] == 'val').sum()}), 0 benchmark drug overlaps.",
        flush=True,
    )

    packs_idx = load_pubmed_packs_by_claim_regime(
        resolve_path("v2_caches", "pubmed_evidence_packs_jsonl", args.config)
    )
    kb = load_role_kb(config_path=args.config)
    pd_axis_kb = ClinicalPDAxisKB.load_default(args.config)
    exam_packs = load_or_build_adversarial_exam_packs(config_path=args.config)
    exam_df = packs_to_dataframe(exam_packs)
    scifact_dev_records, _ = load_scifact_pairs(resolve_path("raw", "scifact_dir", args.config), split="dev")
    b_ev_df = load_b_evidence_diagnostic(args.config)
    cv_folds = bench.cv_folds(n_folds=5)

    db_names = DrugBankNames(vocab_csv)
    bench_kb_map = _precompute_benchmark_kb_map(bench, kb, pd_axis_kb)
    exam_kb_map = _precompute_exam_kb_map(exam_packs, kb, pd_axis_kb, db_names)

    n_bench_with_kb = sum(1 for v in bench_kb_map.values() if v.strip())
    n_exam_with_kb = sum(1 for v in exam_kb_map.values() if v.strip())
    print(
        f"  KB linearization ready: {n_bench_with_kb}/{len(bench_kb_map)} benchmark claims, "
        f"{n_exam_with_kb}/{len(exam_kb_map)} exam items; "
        f"SciFact dev={len(scifact_dev_records)}, B_evidence={len(b_ev_df)}.",
        flush=True,
    )

    tasks_by_mode = {
        MODE_PROSE_ONLY: _build_all_qlora_eval_tasks(
            bench, packs_idx, bench_kb_map, exam_packs, exam_kb_map,
            scifact_dev_records, b_ev_df, MODE_PROSE_ONLY,
        ),
        MODE_PROSE_PLUS_KB: _build_all_qlora_eval_tasks(
            bench, packs_idx, bench_kb_map, exam_packs, exam_kb_map,
            scifact_dev_records, b_ev_df, MODE_PROSE_PLUS_KB,
        ),
    }

    # Release large setup structures before GPU loading (16 GB system RAM guard)
    del kb, pd_axis_kb, db_names, packs_idx, bench_kb_map, exam_kb_map, exam_packs
    gc.collect()

    selected_specs = (
        [s for s in DEFAULT_QLORA_RUN_SPECS if s.model_id in set(args.variants)]
        if args.variants
        else list(DEFAULT_QLORA_RUN_SPECS)
    )
    if not selected_specs:
        raise ValueError(f"No matching QLoRA run specs for --variants={args.variants}")

    if args.dry_run:
        n_tr = int((corpus_df["val_split"] == "train").sum())
        n_va = int((corpus_df["val_split"] == "val").sum())
        print("[Phase 5C DRY-RUN] Plan summary (no GPU load, no CSV writes):", flush=True)
        for spec in selected_specs:
            n_eval_total = sum(len(v) for v in tasks_by_mode[spec.input_mode].values())
            save_dir = resolve_path("v2_models", spec.save_model_key, args.config)
            print(
                f"  - {spec.model_id}: mode={spec.input_mode}, n_train={n_tr}, n_val={n_va}, "
                f"eval_tasks={n_eval_total}, save_dir={save_dir}",
                flush=True,
            )
        print("[Phase 5C DRY-RUN] PASSED all anti-leakage & task integrity checks.", flush=True)
        return 0

    cache_path = resolve_path("v2_caches", "phase5_medgemma_qlora_preds_jsonl", args.config)
    cache = QloraPredictionCache(cache_path)

    all_eval_rows: list[dict[str, Any]] = []
    all_curve_rows: list[dict[str, Any]] = []
    all_scifact_rows: list[dict[str, Any]] = []

    train_sub = corpus_df[corpus_df["val_split"] == "train"].reset_index(drop=True)
    val_sub = corpus_df[corpus_df["val_split"] == "val"].reset_index(drop=True)

    for run_idx, spec in enumerate(selected_specs, start=1):
        save_dir = resolve_path("v2_models", spec.save_model_key, args.config)
        adapter_ready = (save_dir / "adapter_config.json").exists()
        all_cached = _all_qlora_tasks_cached(
            cache, spec.model_id, spec.input_mode, tasks_by_mode[spec.input_mode]
        )

        print(
            f"\n[Phase 5C Run {run_idx}/{len(selected_specs)}] {spec.model_id} "
            f"(mode={spec.input_mode}, backbone={args.backbone})",
            flush=True,
        )

        if all_cached and adapter_ready and not args.force_retrain:
            print("  All predictions cached and adapter ready; skipping GPU run.", flush=True)
            recs_by_group = _load_cached_qlora_records(
                cache, spec.model_id, spec.input_mode, tasks_by_mode[spec.input_mode]
            )
        else:
            q_cfg = QloraTrainConfig(
                backbone=args.backbone,
                input_mode=spec.input_mode,
                max_length=args.max_length,
                batch_size=args.batch_size,
                eval_batch_size=args.eval_batch_size,
                grad_accum=args.grad_accum,
                epochs=args.epochs,
                lr=args.lr,
                seed=args.seed,
            )
            need_train = (not adapter_ready) or args.force_retrain
            load_adapter = None if need_train else save_dir

            with MedGemmaQloraVerifier(
                cfg=q_cfg, adapter_dir=load_adapter, for_training=need_train
            ) as verifier:
                print(
                    f"  Verdict token IDs verified: {verifier.verdict_token_ids}",
                    flush=True,
                )
                if need_train:
                    print(
                        f"  Training 4-bit NF4 QLoRA on {len(train_sub)} train / {len(val_sub)} val "
                        f"strictly non-benchmark examples...",
                        flush=True,
                    )
                    report = verifier.train_on_corpus(train_sub, val_sub, save_dir=save_dir)
                    print(
                        f"  Training done in {report['total_train_sec']}s "
                        f"(best_epoch={report['best_epoch']}, "
                        f"peak_vram={report['peak_vram_gb']} GiB, "
                        f"val_macro_f1={report['best_val_metrics'].get('macro_f1', 0.0):.4f}, "
                        f"val_rec_con={report['best_val_metrics'].get('recall_con', 0.0):.4f}, "
                        f"val_ffr_sup={report['best_val_metrics'].get('ffr_on_sup', 0.0):.4f}).",
                        flush=True,
                    )

                recs_by_group = {}
                for grp_name, t_list in tasks_by_mode[spec.input_mode].items():
                    recs_by_group[grp_name] = verifier.predict_tasks(
                        t_list,
                        model_variant=spec.model_id,
                        input_mode=spec.input_mode,
                        cache=cache,
                        ignore_cache=args.force_retrain,
                    )

        ev_rows, cv_rows, sf_row, diag = _evaluate_qlora_variant_from_records(
            model_id=spec.model_id,
            backbone=args.backbone,
            input_mode=spec.input_mode,
            bench=bench,
            cv_folds=cv_folds,
            exam_df=exam_df,
            scifact_dev_records=scifact_dev_records,
            b_ev_df=b_ev_df,
            recs_by_group=recs_by_group,
        )
        print(
            f"  [JSON/LogProb Diagnostics] total={diag['n_total']}, "
            f"failed_parses={diag['n_failed']}, "
            f"logprob_vs_json_verdict_agreement={diag['logprob_gen_agreement']:.4f}",
            flush=True,
        )
        if diag["n_failed"] > 0:
            raise RuntimeError(
                f"{spec.model_id} had {diag['n_failed']} failed JSON parses (exit gate requires 0)!"
            )

        all_eval_rows.extend(ev_rows)
        all_curve_rows.extend(cv_rows)
        all_scifact_rows.append(sf_row)

    # Export CSVs
    qlora_eval_csv = resolve_path("v2_results", "phase5_qlora_eval_csv", args.config)
    curves_csv = resolve_path("v2_results", "phase5_conformal_curves_csv", args.config)
    scifact_csv = resolve_path("v2_results", "scifact_external_eval_csv", args.config)

    qlora_eval_df = pd.DataFrame(all_eval_rows, columns=list(ENCODER_EVAL_COLUMNS))
    qlora_eval_csv.parent.mkdir(parents=True, exist_ok=True)
    qlora_eval_df.to_csv(qlora_eval_csv, index=False)

    new_curves_df = pd.DataFrame(all_curve_rows, columns=list(CONFORMAL_CURVES_COLUMNS))
    merged_curves = _merge_csv_rows(
        curves_csv,
        new_curves_df,
        CONFORMAL_CURVES_COLUMNS,
        key_cols=("model_id", "input_mode", "evidence_regime", "eval_split", "target_alpha_accept", "target_alpha_flag"),
    )

    new_sf_df = pd.DataFrame(all_scifact_rows, columns=list(SCIFACT_EVAL_COLUMNS))
    merged_sf = _merge_csv_rows(
        scifact_csv,
        new_sf_df,
        SCIFACT_EVAL_COLUMNS,
        key_cols=("model_id", "input_mode"),
    )

    _print_before_after_medgemma_summary(qlora_eval_df, args.config)

    print(
        f"\n[Phase 5C COMPLETE] Wrote:\n"
        f"  - {qlora_eval_csv} ({len(qlora_eval_df)} rows)\n"
        f"  - {curves_csv} ({len(merged_curves)} total rows incl. Phase 5B+5C)\n"
        f"  - {scifact_csv} ({len(merged_sf)} total rows incl. Phase 5B+5C)\n"
        f"  - {cache_path} ({len(cache)} cached records)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
