"""Unit & integration tests for Phase 7A Clinical Error Taxonomy & Failure Analysis."""

from __future__ import annotations

import pandas as pd
import pytest

from scripts.v2.run_phase7_error_taxonomy import (
    OPERATIONAL_BUCKETS,
    SYSTEM_EDGE_CLOUD_CON,
    SYSTEM_LOCAL_CONSENSUS,
    SYSTEM_MEDGEMMA_QLORA,
    TAXONOMY_COLUMNS,
    classify_test_full_false_claim,
    compute_phase7_error_taxonomy,
    has_relevant_kb_role_miss,
    main,
    validate_taxonomy_df,
)
from src.v2.adversarial_exam import PERTURBATION_KINDS
from src.v2.paths import resolve_path


# ---------------------------------------------------------------------------
# Pure Unit Tests
# ---------------------------------------------------------------------------


def test_classify_test_full_false_claim_mutual_exclusivity() -> None:
    """Priority order must map every claim into exactly one operational bucket."""
    assert (
        classify_test_full_false_claim(
            flagged=True,
            n_prose_sentences=0,
            kb_text="",
            m_con_deb=0.5,
            m_con_mg=0.5,
            kb_role_miss=True,
        )
        == "caught_contradicted"
    )
    assert (
        classify_test_full_false_claim(
            flagged=False,
            n_prose_sentences=0,
            kb_text="   ",
            m_con_deb=0.4,
            m_con_mg=0.4,
            kb_role_miss=True,
        )
        == "no_evidence_retrieved"
    )
    assert (
        classify_test_full_false_claim(
            flagged=False,
            n_prose_sentences=8,
            kb_text="[FDA-CYP] ...",
            m_con_deb=0.15,
            m_con_mg=-0.50,
            kb_role_miss=True,
        )
        == "local_disagreement_or_below_margin"
    )
    assert (
        classify_test_full_false_claim(
            flagged=False,
            n_prose_sentences=8,
            kb_text="[FDA-CYP] ...",
            m_con_deb=-0.20,
            m_con_mg=-0.40,
            kb_role_miss=True,
        )
        == "parser_or_rule_miss"
    )
    assert (
        classify_test_full_false_claim(
            flagged=False,
            n_prose_sentences=8,
            kb_text="[FDA-CYP] ...",
            m_con_deb=-0.20,
            m_con_mg=-0.40,
            kb_role_miss=False,
        )
        == "silent_evidence_unrefutable"
    )


def test_has_relevant_kb_role_miss_criteria() -> None:
    """Verify exact KB role matching without fuzzy false positives."""
    kb_df = pd.DataFrame(
        [
            {"drugbank_id": "DB001", "target_canonical": "CYP3A4", "role": "substrate"},
            {"drugbank_id": "DB002", "target_canonical": "OAT1", "role": "substrate"},
        ]
    )
    empty_frame = {"drug_id": None, "target_canonical": None, "exclusivity": False}

    # 1. Exact parsed (drug_id, target_canonical) match
    hit, why = has_relevant_kb_role_miss(
        {"claim_text": "DrugA inhibits CYP3A4", "drug_a_id": "DB001", "drug_a": "DrugA"},
        {"drug_id": "DB001", "target_canonical": "CYP3A4", "exclusivity": False},
        empty_frame,
        kb_df,
    )
    assert hit is True
    assert why.startswith("parsed_kb_role(CYP3A4")

    # 2. Primary/exclusive CYP mismatch
    hit2, why2 = has_relevant_kb_role_miss(
        {"claim_text": "DrugA is primarily metabolized by CYP2D6", "drug_a_id": "DB001", "drug_a": "DrugA"},
        {"drug_id": "DB001", "target_canonical": "CYP2D6", "exclusivity": True},
        empty_frame,
        kb_df,
    )
    assert hit2 is True
    assert why2.startswith("primary_cyp_mismatch")

    # 3. Negated transporter claim with KB transporter fact
    hit3, why3 = has_relevant_kb_role_miss(
        {"claim_text": "DrugB has no substantial involvement of transporters", "drug_a_id": "DB002", "drug_a": "DrugB"},
        empty_frame,
        empty_frame,
        kb_df,
    )
    assert hit3 is True
    assert why3 == "negated_kb_transporter(OAT1)"

    # 4. Non-negated generic claim without matching KB role must NOT trigger
    hit4, why4 = has_relevant_kb_role_miss(
        {"claim_text": "DrugA may be a substrate of CYP2D6", "drug_a_id": "DB001", "drug_a": "DrugA"},
        {"drug_id": "DB001", "target_canonical": "CYP2D6", "exclusivity": False},
        empty_frame,
        kb_df,
    )
    assert hit4 is False
    assert why4 == ""


def test_validate_taxonomy_df_rejects_broken_conservation() -> None:
    """Validator must fail if any NaN exists or denominators are not conserved."""
    df = pd.read_csv(resolve_path("v2_results", "phase7_error_taxonomy_csv"))
    validate_taxonomy_df(df)

    bad_nan = df.copy()
    bad_nan.loc[0, "rate_pct"] = float("nan")
    with pytest.raises(ValueError, match="NaN"):
        validate_taxonomy_df(bad_nan)

    bad_exam = df.copy()
    mask_exam = (bad_exam["section"] == "adversarial_exam_far") & (
        bad_exam["system"] == SYSTEM_LOCAL_CONSENSUS
    )
    bad_exam.loc[bad_exam.index[mask_exam][0], "count"] += 1
    with pytest.raises(ValueError, match="Exam FAR conservation"):
        validate_taxonomy_df(bad_exam)

    bad_tf = df.copy()
    mask_tf = (bad_tf["section"] == "test_full_false_taxonomy") & (
        bad_tf["system"] == SYSTEM_EDGE_CLOUD_CON
    )
    bad_tf.loc[bad_tf.index[mask_tf][0], "count"] += 1
    with pytest.raises(ValueError, match="test_full FALSE conservation"):
        validate_taxonomy_df(bad_tf)


# ---------------------------------------------------------------------------
# End-to-End Frozen Cache Replay & Conservation Tests
# ---------------------------------------------------------------------------


def test_exported_csv_schema_zero_nans_and_exact_conservation() -> None:
    """Exported `phase7_error_taxonomy.csv` must satisfy all Phase 7A exit-gate invariants."""
    csv_path = resolve_path("v2_results", "phase7_error_taxonomy_csv")
    assert csv_path.exists(), f"Missing exported CSV: {csv_path}"

    df = pd.read_csv(csv_path)
    assert list(df.columns) == list(TAXONOMY_COLUMNS)
    assert not df.isna().any().any()
    validate_taxonomy_df(df)

    # Exact exam FAR conservation (9 for QLoRA, 8 for Consensus, 126 denominator)
    exam_far = df[df["section"] == "adversarial_exam_far"]
    mg_exam = exam_far[exam_far["system"] == SYSTEM_MEDGEMMA_QLORA]
    cons_exam = exam_far[exam_far["system"] == SYSTEM_LOCAL_CONSENSUS]
    assert list(mg_exam["category"]) == list(PERTURBATION_KINDS)
    assert int(mg_exam["count"].sum()) == 9
    assert int(mg_exam["denominator"].sum()) == 126
    assert int(cons_exam["count"].sum()) == 8
    assert int(cons_exam["denominator"].sum()) == 126
    assert int(cons_exam.loc[cons_exam["category"] == "direction_flip", "count"].iloc[0]) == 0

    # Exact test_full FALSE conservation (50 total; 8/42 Consensus, 13/37 Edge-Cloud)
    tf_tax = df[df["section"] == "test_full_false_taxonomy"]
    for sys_name, exp_caught, exp_unflg in (
        (SYSTEM_LOCAL_CONSENSUS, 8, 42),
        (SYSTEM_EDGE_CLOUD_CON, 13, 37),
    ):
        sub = tf_tax[tf_tax["system"] == sys_name]
        assert list(sub["category"]) == list(OPERATIONAL_BUCKETS)
        assert int(sub["count"].sum()) == 50
        assert int(sub.loc[sub["category"] == "caught_contradicted", "count"].iloc[0]) == exp_caught
        assert int(sub.loc[sub["category"] != "caught_contradicted", "count"].sum()) == exp_unflg
        assert (sub["denominator"] == 50).all()

    # Refutable-ceiling Set B cross-check: 0 expert-refutable claims in silent_evidence_unrefutable
    rc = df[
        (df["section"] == "refutable_ceiling_crosscheck")
        & (df["system"] == SYSTEM_LOCAL_CONSENSUS)
    ]
    assert int(rc["count"].sum()) == 13
    silent_note = str(rc.loc[rc["category"] == "silent_evidence_unrefutable", "notes"].iloc[0])
    assert "REFUTED=0, ROLE_CONFLICT=0" in silent_note


def test_deterministic_offline_replay_and_claim_level_exclusivity() -> None:
    """Recomputing offline from frozen caches must reproduce the exported CSV identically."""
    if not resolve_path("processed", "drug_property_store").exists():
        pytest.skip(
            "drug_property_store.parquet is excluded in the public release; "
            "run scripts/v2/rebuild_drugbank_stores.py --rebuild to replay from scratch."
        )
    csv_path = resolve_path("v2_results", "phase7_error_taxonomy_csv")
    exported = pd.read_csv(csv_path)

    recomputed, claim_df = compute_phase7_error_taxonomy()
    pd.testing.assert_frame_equal(
        exported.reset_index(drop=True),
        recomputed.reset_index(drop=True),
        check_dtype=False,
    )

    # Strict claim-level mutual exclusivity (50 unique claims, each in exactly 1 bucket)
    assert len(claim_df) == 50
    assert claim_df["claim_id"].nunique() == 50
    assert set(claim_df["bucket_local_consensus"]).issubset(set(OPERATIONAL_BUCKETS))
    assert set(claim_df["bucket_edge_cloud"]).issubset(set(OPERATIONAL_BUCKETS))

    # Claim-level bucket counts must match summary CSV row-for-row
    tf_tax = recomputed[recomputed["section"] == "test_full_false_taxonomy"]
    for sys_name, col in (
        (SYSTEM_LOCAL_CONSENSUS, "bucket_local_consensus"),
        (SYSTEM_EDGE_CLOUD_CON, "bucket_edge_cloud"),
    ):
        counts = claim_df[col].value_counts().to_dict()
        sub = tf_tax[tf_tax["system"] == sys_name]
        for _, r in sub.iterrows():
            assert int(r["count"]) == int(counts.get(str(r["category"]), 0))

    # CLI --verify-only must exit 0 cleanly
    assert main(["--verify-only"]) == 0
