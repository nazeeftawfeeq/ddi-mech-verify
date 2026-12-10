"""Unit tests for the unified 459-claim drug-disjoint benchmark loader (`src/v2/benchmark.py`)."""

from __future__ import annotations

import numpy as np
import pytest

from src.v2.benchmark import evaluate_predictions, load_adversarial_exam, load_benchmark


@pytest.fixture(scope="module")
def bench():
    return load_benchmark()


def test_split_counts_and_label_totals(bench):
    assert len(bench.all_claims) == 459
    assert len(bench.dev) == 209
    assert len(bench.test_random) == 120
    assert len(bench.test_flagged) == 30
    assert len(bench.test_enriched) == 100
    assert len(bench.test_weighted) == 220
    assert len(bench.test_full) == 250
    assert len(bench.probability_sampled) == 429

    # Exact total labels across all 459 claims: 253 TRUE, 82 FALSE, 124 Other.
    vc = bench.all_claims["label"].value_counts().to_dict()
    assert vc["TRUE"] == 253
    assert vc["FALSE"] == 82
    assert vc["UNCERTAIN"] + vc["NOT_CHECKABLE"] == 124

    # Per-split TRUE / FALSE counts match specs/roadmap.md.
    assert (bench.dev["label"] == "TRUE").sum() == 124
    assert (bench.dev["label"] == "FALSE").sum() == 32
    assert (bench.test_random["label"] == "TRUE").sum() == 80
    assert (bench.test_random["label"] == "FALSE").sum() == 13
    assert (bench.test_flagged["label"] == "TRUE").sum() == 12
    assert (bench.test_flagged["label"] == "FALSE").sum() == 15
    assert (bench.test_enriched["label"] == "TRUE").sum() == 37
    assert (bench.test_enriched["label"] == "FALSE").sum() == 22
    assert (bench.test_weighted["label"] == "FALSE").sum() == 35
    assert (bench.test_full["label"] == "FALSE").sum() == 50
    assert (bench.probability_sampled["label"] == "FALSE").sum() == 67


def test_strict_dev_test_drug_disjointness(bench):
    assert len(bench.dev_pairs) == 120
    assert len(bench.test_pairs) == 60
    assert len(bench.dev_drug_ids) == 227
    assert len(bench.test_drug_ids) == 115
    assert len(bench.dev_drug_ids & bench.test_drug_ids) == 0

    # Leakage guard passes on Dev drugs and raises on any Test drug.
    bench.assert_no_test_drug_leakage(bench.dev_drug_ids)
    with pytest.raises(ValueError, match="Test drug leakage"):
        bench.assert_no_test_drug_leakage([next(iter(bench.test_drug_ids))])


def test_claim_types_match_manuscript_on_test_random(bench):
    counts = bench.test_random["claim_type"].value_counts().to_dict()
    assert counts["single_drug"] == 46
    assert counts["metabolism_transport"] == 25
    assert counts["pair_interaction"] == 26


def test_design_weights_valid_and_horvitz_thompson(bench):
    # Dev native weights are all finite and >= 1.0.
    assert bench.dev["native_weight"].notna().all()
    assert (bench.dev["native_weight"] >= 1.0).all()

    # Test Enriched native weights sum to exact remaining pool size (296 + 1836 = 2132).
    assert np.isclose(bench.test_enriched["native_weight"].sum(), 2132.0, atol=1e-6)

    # Combined weighted Test (n=220) has strictly positive finite HT weights with S1 < S2.
    tw = bench.test_weighted
    assert tw["combined_test_weight"].notna().all()
    assert (tw["combined_test_weight"] > 1.0).all()
    w_s1 = tw.loc[tw["design_stratum"] == "S1", "combined_test_weight"].iloc[0]
    w_s2 = tw.loc[tw["design_stratum"] == "S2", "combined_test_weight"].iloc[0]
    assert w_s1 < w_s2

    # Flagged split is not probability-sampled.
    assert (~bench.test_flagged["is_probability_sampled"]).all()
    assert bench.test_flagged["combined_test_weight"].isna().all()


def test_five_fold_drug_disjoint_cv(bench):
    folds = bench.cv_folds(n_folds=5)
    assert len(folds) == 5

    seen_claim_ids: set[str] = set()
    fold_sizes = []
    fold_false = []
    for f in folds:
        # Zero drug overlap between train and test in every fold.
        assert len(f.train_drugs & f.test_drugs) == 0
        # Full partition of the 429 probability-sampled items.
        assert len(f.train_df) + len(f.test_df) == 429
        seen_claim_ids |= set(f.test_df["claim_id"])
        fold_sizes.append(len(f.test_df))
        fold_false.append(int((f.test_df["label"] == "FALSE").sum()))

    assert len(seen_claim_ids) == 429
    # Folds are well-balanced in both total count and FALSE count.
    assert max(fold_sizes) - min(fold_sizes) <= 6
    assert max(fold_false) - min(fold_false) <= 3


def test_adversarial_exam_loader():
    perturbed = load_adversarial_exam(perturbed_only=True)
    assert len(perturbed) == 126
    assert (perturbed["label"] == "unsupported").all()

    full_exam = load_adversarial_exam(perturbed_only=False)
    assert len(full_exam) == 223


def test_evaluate_predictions_matches_base_rate(bench):
    tr = bench.test_random
    # Accepting every claim on Test Random must match the manuscript's 86.0% base rate (80/93).
    res = evaluate_predictions(tr, np.ones(len(tr), dtype=bool))
    assert res["n_claims"] == 120
    assert res["n_decided"] == 93
    assert np.isclose(res["base_rate"], 80 / 93, atol=1e-6)
    assert np.isclose(res["precision"], 80 / 93, atol=1e-6)
    assert np.isclose(res["coverage"], 1.0, atol=1e-6)

    # Weighted evaluation on Test Weighted (n=220) runs cleanly with combined_test_weight.
    tw = bench.test_weighted
    res_w = evaluate_predictions(
        tw,
        accepted_mask=np.zeros(len(tw), dtype=bool),
        flagged_mask=(tw["label"] == "FALSE").to_numpy(),
        weight_col="combined_test_weight",
    )
    assert res_w["false_flagged_raw"] == 35
    assert np.isclose(res_w["false_sensitivity"], 1.0, atol=1e-6)
    assert np.isclose(res_w["false_flag_rate"], 0.0, atol=1e-6)
    assert np.isclose(res_w["contradiction_precision"], 1.0, atol=1e-6)
