"""Phase 5B CLI — Model A: 3-Class Calibrated Encoder (`DeBERTa-v3-Large`) + Ablations.

Trains and evaluates 5 GPU runs (`$0.00` API spend) strictly on the zero-benchmark-drug
training corpus (`results/v2/caches/phase5_training_corpus.parquet`):
  1. `deberta_v3_large_zero_shot` (eval only; scored in both `prose_only` and `prose_plus_kb`)
  2. `deberta_v3_large_prose_only` (fine-tuned on full corpus, `prose_only`)
  3. `deberta_v3_large_prose_plus_kb` (Primary Model A: fine-tuned on full corpus, `prose_plus_kb`)
  4. `deberta_ablation_no_neg_fda` (Model A minus `fda_ddinter_neg_refutation` bucket)
  5. `deberta_ablation_no_dual_role` (Model A minus `kb_dual_role_insufficient` bucket)

Calibration & Evaluation (Zero Test Leakage):
  - Hard zero-benchmark-drug leakage gate (`assert_zero_benchmark_drug_leakage`) before every
    run AND inside `--dry-run`.
  - Temperature scaling + Split-Conformal selective thresholds calibrated strictly on 100% of
    `bench.dev` (`n = 209`, `bench.assert_no_test_drug_leakage()`) and applied unchanged to
    `test_random (120)`, `test_weighted (220)`, `test_full (250)`, and `adversarial_exam (126)`.
  - Fold-isolated 5-fold drug-disjoint CV (`n = 429`) re-fitting temperature + selective
    thresholds strictly inside each `fold.train_df` (`~343`) and evaluating OOF on `fold.test_df`.
  - Evaluates Dev `B_evidence` (`67` non-UNSURE pairs) and external `SciFact claims_dev` (`340`).
  - Exports:
      - `results/v2/phase5_encoder_eval.csv`
      - `results/v2/phase5_conformal_curves.csv`
      - `results/v2/scifact_external_eval.csv`
      - Checkpoints in `results/v2/models/deberta_v3_large_prose_{only,plus_kb}/`
"""

from __future__ import annotations

import argparse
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
    IDX_CONTRADICTED,
    IDX_SUPPORTED,
    ConformalCalibrationResult,
    apply_temperature_scaling,
    calibrate_conformal_selective,
    evaluate_conformal_curves,
    predict_selective,
)
from src.v2.kb_linearizer import (
    MODE_PROSE_ONLY,
    MODE_PROSE_PLUS_KB,
    linearize_kb_evidence,
)
from src.v2.local_encoder import (
    CANONICAL_ID2LABEL,
    DEFAULT_ENCODER_BACKBONE,
    ENCODER_EVAL_COLUMNS,
    SCIFACT_EVAL_COLUMNS,
    DebertaNliVerifier,
    EncoderInferenceTask,
    EncoderPredictionCache,
    EncoderPredictionRecord,
    EncoderTrainConfig,
    compute_text_sha256,
    evaluate_scifact_predictions,
    load_b_evidence_diagnostic,
)
from src.v2.paths import resolve_path
from src.v2.pd_axis_kb import ClinicalPDAxisKB
from src.v2.pubmed_retrieval import PubMedEvidencePack, load_pubmed_packs_by_claim_regime
from src.v2.role_kb import UnifiedRoleKB, load_role_kb
from src.v2.training_corpus import (
    BUCKET_KB_DUAL_ROLE,
    BUCKET_NEG_REFUTATION,
    assert_zero_benchmark_drug_leakage,
    build_benchmark_drug_blocklist,
    load_scifact_pairs,
)

EVAL_REGIMES: tuple[str, ...] = ("curated_only", "curated_plus_pubmed_joint")
EXPERIMENT_NAME: str = "phase5b_local_encoder"


@dataclass(frozen=True)
class EncoderRunSpec:
    """Declarative specification for one Model A training/evaluation variant."""

    model_id: str
    input_mode: str
    do_train: bool
    exclude_buckets: tuple[str, ...] = ()
    save_model_key: str | None = None
    also_eval_input_modes: tuple[str, ...] = ()


DEFAULT_RUN_SPECS: tuple[EncoderRunSpec, ...] = (
    EncoderRunSpec(
        model_id="deberta_v3_large_zero_shot",
        input_mode=MODE_PROSE_ONLY,
        do_train=False,
        also_eval_input_modes=(MODE_PROSE_PLUS_KB,),
    ),
    EncoderRunSpec(
        model_id="deberta_v3_large_prose_only",
        input_mode=MODE_PROSE_ONLY,
        do_train=True,
        save_model_key="deberta_v3_large_prose_only_dir",
    ),
    EncoderRunSpec(
        model_id="deberta_v3_large_prose_plus_kb",
        input_mode=MODE_PROSE_PLUS_KB,
        do_train=True,
        save_model_key="deberta_v3_large_prose_plus_kb_dir",
    ),
    EncoderRunSpec(
        model_id="deberta_ablation_no_neg_fda",
        input_mode=MODE_PROSE_PLUS_KB,
        do_train=True,
        exclude_buckets=(BUCKET_NEG_REFUTATION,),
    ),
    EncoderRunSpec(
        model_id="deberta_ablation_no_dual_role",
        input_mode=MODE_PROSE_PLUS_KB,
        do_train=True,
        exclude_buckets=(BUCKET_KB_DUAL_ROLE,),
    ),
)


# ---------------------------------------------------------------------------
# Anti-Leakage & Corpus Validation Gate (Testable Offline)
# ---------------------------------------------------------------------------


def load_and_verify_training_corpus(
    corpus_path: Path | str,
    bench: UnifiedBenchmark,
    vocab_csv: Path | str,
) -> pd.DataFrame:
    """Load `phase5_training_corpus.parquet` and run hard zero-benchmark-drug leakage gates."""
    df = pd.read_parquet(corpus_path)
    blocklist = build_benchmark_drug_blocklist(bench, vocab_csv)
    assert_zero_benchmark_drug_leakage(df, bench, blocklist)

    train_sub = df[df["val_split"] == "train"]
    val_sub = df[df["val_split"] == "val"]
    train_drugs = (
        {str(x) for x in train_sub["drug_a_id"].dropna() if str(x).strip()}
        | {str(x) for x in train_sub["drug_b_id"].dropna() if str(x).strip()}
    )
    val_drugs = (
        {str(x) for x in val_sub["drug_a_id"].dropna() if str(x).strip()}
        | {str(x) for x in val_sub["drug_b_id"].dropna() if str(x).strip()}
    )
    if train_drugs & val_drugs:
        raise ValueError(
            f"Corpus train/val drug disjointness violated: {sorted(train_drugs & val_drugs)[:10]}"
        )
    return df


# ---------------------------------------------------------------------------
# Precomputed Task Builders (Benchmark, Exam, SciFact, B_evidence)
# ---------------------------------------------------------------------------


def _precompute_benchmark_kb_map(
    bench: UnifiedBenchmark,
    kb: UnifiedRoleKB,
    pd_axis_kb: ClinicalPDAxisKB,
) -> dict[str, str]:
    out: dict[str, str] = {}
    for row in bench.all_claims.itertuples(index=False):
        cid = str(row.claim_id)
        res = linearize_kb_evidence(
            str(row.drug_a_id or ""),
            str(row.drug_b_id or ""),
            str(row.claim_text or ""),
            kb,
            pd_axis_kb,
            drug_a_name=str(row.drug_a or ""),
            drug_b_name=str(row.drug_b or ""),
            exclude_pair=(str(row.drug_a_id or ""), str(row.drug_b_id or "")),
        )
        out[cid] = res.kb_text
    return out


def _precompute_exam_kb_map(
    exam_packs: Sequence[AdversarialExamPack],
    kb: UnifiedRoleKB,
    pd_axis_kb: ClinicalPDAxisKB,
    db_names: DrugBankNames,
) -> dict[str, str]:
    out: dict[str, str] = {}
    for pack in exam_packs:
        id_a = db_names.resolve(pack.drug_a) or ""
        id_b = db_names.resolve(pack.drug_b) or ""
        res = linearize_kb_evidence(
            id_a,
            id_b,
            pack.claim_text,
            kb,
            pd_axis_kb,
            drug_a_name=pack.drug_a,
            drug_b_name=pack.drug_b,
            exclude_pair=(id_a, id_b) if (id_a and id_b) else None,
        )
        out[pack.item_id] = res.kb_text
    return out


def _build_all_eval_tasks(
    bench: UnifiedBenchmark,
    packs_idx: dict[tuple[str, str], PubMedEvidencePack],
    bench_kb_map: dict[str, str],
    exam_packs: Sequence[AdversarialExamPack],
    exam_kb_map: dict[str, str],
    scifact_dev_records: Sequence[dict[str, Any]],
    b_ev_df: pd.DataFrame,
    input_mode: str,
) -> dict[str, list[EncoderInferenceTask]]:
    tasks_by_group: dict[str, list[EncoderInferenceTask]] = {}

    # 1. Benchmark curated_only & curated_plus_pubmed_joint
    for regime in EVAL_REGIMES:
        t_list: list[EncoderInferenceTask] = []
        for row in bench.all_claims.itertuples(index=False):
            cid = str(row.claim_id)
            pack = packs_idx.get((cid, regime))
            prose = "\n".join(s.sentence for s in pack.sentences) if (pack and pack.sentences) else ""
            kb_txt = bench_kb_map.get(cid, "") if input_mode == MODE_PROSE_PLUS_KB else ""
            sha = compute_text_sha256(prose, kb_txt, input_mode)
            t_list.append(
                EncoderInferenceTask(
                    claim_id=cid,
                    claim_text=str(row.claim_text),
                    prose_text=prose,
                    kb_text=kb_txt,
                    regime=regime,
                    evidence_sha256=sha,
                )
            )
        tasks_by_group[regime] = t_list

    # 2. Adversarial exam (126 items)
    ex_tasks: list[EncoderInferenceTask] = []
    for pack in exam_packs:
        prose = "\n".join(pack.sentences) if pack.sentences else ""
        kb_txt = exam_kb_map.get(pack.item_id, "") if input_mode == MODE_PROSE_PLUS_KB else ""
        sha = compute_text_sha256(prose, kb_txt, input_mode)
        ex_tasks.append(
            EncoderInferenceTask(
                claim_id=pack.item_id,
                claim_text=pack.claim_text,
                prose_text=prose,
                kb_text=kb_txt,
                regime="adversarial_exam",
                evidence_sha256=sha,
            )
        )
    tasks_by_group["adversarial_exam"] = ex_tasks

    # 3. External SciFact claims_dev (340 pairs, kb_text = "")
    sf_tasks: list[EncoderInferenceTask] = []
    for idx, rec in enumerate(scifact_dev_records):
        cid = f"scifact_dev:{rec['scifact_claim_id']}:{rec['doc_id']}:{idx}"
        prose = str(rec["evidence_text"])
        sha = compute_text_sha256(prose, "", input_mode)
        sf_tasks.append(
            EncoderInferenceTask(
                claim_id=cid,
                claim_text=str(rec["claim_text"]),
                prose_text=prose,
                kb_text="",
                regime="scifact_dev",
                evidence_sha256=sha,
            )
        )
    tasks_by_group["scifact_dev"] = sf_tasks

    # 4. Dev B_evidence diagnostic (67 non-UNSURE pairs, kb_text = "")
    be_tasks: list[EncoderInferenceTask] = []
    for row in b_ev_df.itertuples(index=False):
        cid = f"b_evidence:{row.item_id}"
        prose = str(row.evidence_text)
        sha = compute_text_sha256(prose, "", input_mode)
        be_tasks.append(
            EncoderInferenceTask(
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


# ---------------------------------------------------------------------------
# Calibration & Metric Export (CPU < 2s from Cached Logits)
# ---------------------------------------------------------------------------


def _records_to_logits_map(records: Sequence[EncoderPredictionRecord]) -> dict[str, np.ndarray]:
    return {r.claim_id: np.array(r.logits_tuple(), dtype=np.float64) for r in records}


def _argmax_masks(logits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    preds = np.argmax(logits, axis=1)
    return (preds == IDX_SUPPORTED), (preds == IDX_CONTRADICTED)


def _add_cv_weight(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["cv_weight"] = np.where(
        out["super_split"].to_numpy() == "dev",
        out["native_weight"].to_numpy(dtype=float),
        out["combined_test_weight"].to_numpy(dtype=float),
    )
    return out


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


def _evaluate_variant_mode_from_records(
    *,
    model_id: str,
    backbone: str,
    input_mode: str,
    bench: UnifiedBenchmark,
    cv_folds: Sequence[Any],
    exam_df: pd.DataFrame,
    scifact_dev_records: Sequence[dict[str, Any]],
    b_ev_df: pd.DataFrame,
    recs_by_group: dict[str, list[EncoderPredictionRecord]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Run all Dev->Test, 5-fold CV, conformal curves, exam, SciFact, and B_evidence evals."""
    eval_rows: list[dict[str, Any]] = []
    curve_rows: list[dict[str, Any]] = []

    # 1. External SciFact evaluation (raw 3-class argmax, 340 pairs)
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

    # 2. Dev B_evidence sentence-entailment diagnostic (67 non-UNSURE pairs)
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

    # 3. Adversarial exam (126 items) logits
    ex_recs = recs_by_group["adversarial_exam"]
    ex_logits = np.array([r.logits_tuple() for r in ex_recs], dtype=np.float64)
    ex_acc_raw, ex_flg_raw = _argmax_masks(ex_logits)
    ex_eval_raw = evaluate_adversarial_exam(exam_df, ex_acc_raw, ex_flg_raw)

    # Pre-fit Dev conformal calibration on curated_only for calibrated exam scoring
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

        # Strict Dev-only calibration (100% of bench.dev = 209 claims)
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

        # Calibration modes to report in phase5_encoder_eval.csv (§9.2)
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

        # Evaluate Dev & Test slices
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

            # Conformal risk-coverage curves (§9.3)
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

    return eval_rows, curve_rows, scifact_row


def _all_tasks_cached(
    cache: EncoderPredictionCache,
    model_id: str,
    input_mode: str,
    tasks_by_group: dict[str, list[EncoderInferenceTask]],
) -> bool:
    from src.v2.local_encoder import make_encoder_cache_key

    for t_list in tasks_by_group.values():
        for t in t_list:
            ck = make_encoder_cache_key(
                model_variant=model_id,
                input_mode=input_mode,
                regime=t.regime,
                claim_id=t.claim_id,
                evidence_sha256=t.evidence_sha256,
            )
            if cache.get(ck) is None:
                return False
    return True


def _load_cached_records(
    cache: EncoderPredictionCache,
    model_id: str,
    input_mode: str,
    tasks_by_group: dict[str, list[EncoderInferenceTask]],
) -> dict[str, list[EncoderPredictionRecord]]:
    from src.v2.local_encoder import make_encoder_cache_key

    out: dict[str, list[EncoderPredictionRecord]] = {}
    for group, t_list in tasks_by_group.items():
        recs: list[EncoderPredictionRecord] = []
        for t in t_list:
            ck = make_encoder_cache_key(
                model_variant=model_id,
                input_mode=input_mode,
                regime=t.regime,
                claim_id=t.claim_id,
                evidence_sha256=t.evidence_sha256,
            )
            rec = cache.get(ck)
            if rec is None:
                raise RuntimeError(f"Expected cached prediction for {model_id}/{input_mode}/{t.claim_id}")
            recs.append(rec)
        out[group] = recs
    return out


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Phase 5B: Train & evaluate Model A (DeBERTa-v3-Large 3-class encoder + ablations)."
    )
    parser.add_argument("--config", type=str, default=None, help="Path to config/paths.yaml.")
    parser.add_argument("--backbone", type=str, default=DEFAULT_ENCODER_BACKBONE)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1.5e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--variants",
        nargs="+",
        default=None,
        help="Subset of model_id variants to run (default: all 5 Phase 5B runs).",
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
        help="Retrain even if predictions & saved checkpoints already exist.",
    )
    args = parser.parse_args(argv)

    bench = load_benchmark(args.config)
    corpus_path = resolve_path("v2_caches", "phase5_training_corpus_parquet", args.config)
    vocab_csv = resolve_path("raw", "drugbank_vocab_csv", args.config)

    print("[Phase 5B] Verifying strictly zero-benchmark-drug training corpus...", flush=True)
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
        MODE_PROSE_ONLY: _build_all_eval_tasks(
            bench, packs_idx, bench_kb_map, exam_packs, exam_kb_map,
            scifact_dev_records, b_ev_df, MODE_PROSE_ONLY,
        ),
        MODE_PROSE_PLUS_KB: _build_all_eval_tasks(
            bench, packs_idx, bench_kb_map, exam_packs, exam_kb_map,
            scifact_dev_records, b_ev_df, MODE_PROSE_PLUS_KB,
        ),
    }

    selected_specs = (
        [s for s in DEFAULT_RUN_SPECS if s.model_id in set(args.variants)]
        if args.variants
        else list(DEFAULT_RUN_SPECS)
    )
    if not selected_specs:
        raise ValueError(f"No matching run specs for --variants={args.variants}")

    if args.dry_run:
        print("[Phase 5B DRY-RUN] Plan summary (no GPU load, no CSV writes):", flush=True)
        for spec in selected_specs:
            sub = (
                corpus_df[~corpus_df["source_bucket"].isin(spec.exclude_buckets)]
                if spec.exclude_buckets
                else corpus_df
            )
            n_tr = int((sub["val_split"] == "train").sum())
            n_va = int((sub["val_split"] == "val").sum())
            modes = (spec.input_mode, *spec.also_eval_input_modes)
            print(
                f"  - {spec.model_id}: train={spec.do_train} (n_train={n_tr}, n_val={n_va}), "
                f"eval_modes={modes}, exclude={spec.exclude_buckets}",
                flush=True,
            )
        print("[Phase 5B DRY-RUN] PASSED all anti-leakage & task integrity checks.", flush=True)
        return 0

    cache_path = resolve_path("v2_caches", "phase5_encoder_preds_jsonl", args.config)
    cache = EncoderPredictionCache(cache_path)

    all_eval_rows: list[dict[str, Any]] = []
    all_curve_rows: list[dict[str, Any]] = []
    all_scifact_rows: list[dict[str, Any]] = []

    for run_idx, spec in enumerate(selected_specs, start=1):
        eval_modes = (spec.input_mode, *spec.also_eval_input_modes)
        save_dir = (
            resolve_path("v2_models", spec.save_model_key, args.config)
            if spec.save_model_key
            else None
        )

        # Check if all predictions are already cached (and checkpoint exists if requested)
        all_cached = all(
            _all_tasks_cached(cache, spec.model_id, em, tasks_by_mode[em]) for em in eval_modes
        )
        ckpt_ready = (save_dir is None) or (save_dir / "config.json").exists()

        print(
            f"\n[Phase 5B Run {run_idx}/{len(selected_specs)}] {spec.model_id} "
            f"(mode={spec.input_mode}, train={spec.do_train}, exclude={spec.exclude_buckets})",
            flush=True,
        )

        recs_by_mode: dict[str, dict[str, list[EncoderPredictionRecord]]] = {}
        if all_cached and ckpt_ready and not args.force_retrain:
            print("  All predictions cached (and checkpoint ready); skipping GPU run.", flush=True)
            for em in eval_modes:
                recs_by_mode[em] = _load_cached_records(cache, spec.model_id, em, tasks_by_mode[em])
        else:
            train_cfg = EncoderTrainConfig(
                backbone=args.backbone,
                input_mode=spec.input_mode,
                batch_size=args.batch_size,
                grad_accum=args.grad_accum,
                epochs=args.epochs,
                lr=args.lr,
                seed=args.seed,
            )

            # Reuse saved checkpoint directly if it exists and not --force-retrain;
            # otherwise prefer locally pre-fetched safetensors dir when present.
            local_pretrained = resolve_path("v2_models", "dir", args.config) / "pretrained_deberta_v3_large_nli"
            load_target: str | Path = (
                local_pretrained
                if args.backbone == DEFAULT_ENCODER_BACKBONE and (local_pretrained / "model.safetensors").exists()
                else args.backbone
            )
            need_train = spec.do_train
            if spec.do_train and save_dir is not None and (save_dir / "config.json").exists() and not args.force_retrain:
                print(f"  Loading existing fine-tuned checkpoint from {save_dir}...", flush=True)
                load_target = save_dir
                need_train = False

            with DebertaNliVerifier(load_target, cfg=train_cfg) as verifier:
                print(f"  Label head alignment permutation: {verifier.label_permutation}", flush=True)
                if need_train:
                    sub = (
                        corpus_df[~corpus_df["source_bucket"].isin(spec.exclude_buckets)]
                        if spec.exclude_buckets
                        else corpus_df
                    )
                    train_sub = sub[sub["val_split"] == "train"].reset_index(drop=True)
                    val_sub = sub[sub["val_split"] == "val"].reset_index(drop=True)
                    print(
                        f"  Training on {len(train_sub)} train / {len(val_sub)} val strictly "
                        f"non-benchmark examples...",
                        flush=True,
                    )
                    train_report = verifier.train_on_corpus(train_sub, val_sub, save_dir=save_dir)
                    print(
                        f"  Training done in {train_report['total_train_sec']}s "
                        f"(best_epoch={train_report['best_epoch']}, "
                        f"peak_vram={train_report['peak_vram_gb']} GiB, "
                        f"val_macro_f1={train_report['best_val_metrics'].get('macro_f1', 0.0):.4f}, "
                        f"val_rec_con={train_report['best_val_metrics'].get('recall_con', 0.0):.4f}, "
                        f"val_ffr_sup={train_report['best_val_metrics'].get('ffr_on_sup', 0.0):.4f}).",
                        flush=True,
                    )

                for em in eval_modes:
                    mode_recs: dict[str, list[EncoderPredictionRecord]] = {}
                    for grp_name, t_list in tasks_by_mode[em].items():
                        mode_recs[grp_name] = verifier.predict_tasks(
                            t_list,
                            model_variant=spec.model_id,
                            input_mode=em,
                            cache=cache,
                            ignore_cache=args.force_retrain,
                        )
                    recs_by_mode[em] = mode_recs

        # CPU Calibration & Full Evaluation (< 2s)
        for em in eval_modes:
            ev_rows, cv_rows, sf_row = _evaluate_variant_mode_from_records(
                model_id=spec.model_id,
                backbone=args.backbone,
                input_mode=em,
                bench=bench,
                cv_folds=cv_folds,
                exam_df=exam_df,
                scifact_dev_records=scifact_dev_records,
                b_ev_df=b_ev_df,
                recs_by_group=recs_by_mode[em],
            )
            all_eval_rows.extend(ev_rows)
            all_curve_rows.extend(cv_rows)
            all_scifact_rows.append(sf_row)

            # Print concise headline summary for this (model_id, input_mode)
            cv_cal = [
                r
                for r in ev_rows
                if r["eval_split"] == "cv_5fold"
                and r["evidence_regime"] == "curated_plus_pubmed_joint"
                and r["calibration_mode"] == "dev_conformal"
            ][0]
            tf_cal = [
                r
                for r in ev_rows
                if r["eval_split"] == "test_full"
                and r["evidence_regime"] == "curated_plus_pubmed_joint"
                and r["calibration_mode"] == "dev_conformal"
            ][0]
            print(
                f"  => [{spec.model_id} | {em} | curated+PubMed | dev_conformal] "
                f"CV5 cov={cv_cal['coverage']:.3f} prec={cv_cal['precision'] or 0.0:.3f} "
                f"f_sens_raw={cv_cal['false_sensitivity_raw']:.3f} ffr={cv_cal['false_flag_rate']:.3f} | "
                f"TestFull f_sens_raw={tf_cal['false_sensitivity_raw']:.3f} "
                f"cprec={tf_cal['contradiction_precision'] or 0.0:.3f} | "
                f"Exam FAR={tf_cal['exam_far']:.3f} Catch={tf_cal['exam_catch']:.3f} | "
                f"SciFact F1={sf_row['macro_f1']:.3f} | "
                f"B_ev F1={tf_cal['b_evidence_macro_f1']:.3f}",
                flush=True,
            )

    # Export CSVs
    eval_csv = resolve_path("v2_results", "phase5_encoder_eval_csv", args.config)
    curves_csv = resolve_path("v2_results", "phase5_conformal_curves_csv", args.config)
    scifact_csv = resolve_path("v2_results", "scifact_external_eval_csv", args.config)

    eval_df = pd.DataFrame(all_eval_rows, columns=list(ENCODER_EVAL_COLUMNS))
    curves_df = pd.DataFrame(all_curve_rows, columns=list(CONFORMAL_CURVES_COLUMNS))
    scifact_df = pd.DataFrame(all_scifact_rows, columns=list(SCIFACT_EVAL_COLUMNS))

    eval_csv.parent.mkdir(parents=True, exist_ok=True)
    eval_df.to_csv(eval_csv, index=False)
    curves_df.to_csv(curves_csv, index=False)
    scifact_df.to_csv(scifact_csv, index=False)

    print(
        f"\n[Phase 5B COMPLETE] Wrote:\n"
        f"  - {eval_csv} ({len(eval_df)} rows)\n"
        f"  - {curves_csv} ({len(curves_df)} rows)\n"
        f"  - {scifact_csv} ({len(scifact_df)} rows)\n"
        f"  - {cache_path} ({len(cache)} cached records)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
