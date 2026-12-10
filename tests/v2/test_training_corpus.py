"""Offline unit tests for Zero-Benchmark-Drug Training Corpus Builder (`src/v2/training_corpus.py`)."""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

import pandas as pd
import pytest

from src.v2.benchmark import UnifiedBenchmark
from src.v2.pd_axis_kb import AXIS_BLEEDING, TIER4A_DRUGBANK_PD_AXIS, ClinicalPDAxisKB, PDAxisFact
from src.v2.role_kb import (
    TIER1_FDA,
    TIER2_FLOCKHART,
    TIER3_CHEMBL,
    TIER4A_DRUGBANK_CAT,
    RoleFact,
    UnifiedRoleKB,
    make_fact_id,
)
from src.v2.training_corpus import (
    BUCKET_KB_CONTRASTIVE,
    BUCKET_KB_DUAL_ROLE,
    BUCKET_NEG_REFUTATION,
    BUCKET_POS_GROUNDED,
    EXCLUSIVE_FLIP_KINDS,
    GENERIC_DRUG_SYNONYM_STOPWORDS,
    LABEL_CONTRADICTED,
    LABEL_INSUFFICIENT,
    LABEL_SUPPORTED,
    BenchmarkDrugBlocklist,
    CorpusBuildConfig,
    TrainingExample,
    assert_zero_benchmark_drug_leakage,
    assign_drug_disjoint_train_val,
    build_benchmark_drug_blocklist,
    build_bucket_kb_contrastive,
    build_bucket_kb_dual_role,
    build_bucket_neg_refutation,
    build_bucket_pos_grounded,
    build_bucket_scifact_train,
    filter_and_log_benchmark_leakage,
)


def _dummy_bench(dev_ids: tuple[str, str] = ("DB00001", "DB00002"), test_ids: tuple[str, str] = ("DB00003", "DB00004")) -> UnifiedBenchmark:
    dev_pairs = pd.DataFrame([{"pair_id": "P1", "id_a": dev_ids[0], "id_b": dev_ids[1], "drug_a": "DevDrugA", "drug_b": "DevDrugB"}])
    test_pairs = pd.DataFrame([{"pair_id": "P2", "id_a": test_ids[0], "id_b": test_ids[1], "drug_a": "TestDrugC", "drug_b": "TestDrugD"}])
    all_claims = pd.DataFrame(columns=["claim_id", "split", "super_split", "drug_a_id", "drug_b_id", "label", "is_probability_sampled"])
    return UnifiedBenchmark(all_claims=all_claims, dev_pairs=dev_pairs, test_pairs=test_pairs, test_pool_size=10, test_s1_size=5, test_s2_size=5)


def _empty_blocklist() -> BenchmarkDrugBlocklist:
    return BenchmarkDrugBlocklist(
        bench_drug_ids=frozenset({"DB00001", "DB00002", "DB00003", "DB00004"}),
        dev_drug_ids=frozenset({"DB00001", "DB00002"}),
        test_drug_ids=frozenset({"DB00003", "DB00004"}),
        blocked_names=frozenset({"devdruga", "devdrugb", "testdrugc", "testdrugd"}),
        name_regex=re.compile(r"(?<![A-Za-z0-9])(?:devdruga|devdrugb|testdrugc|testdrugd)(?![A-Za-z0-9])", re.I),
    )


def _rf(
    did: str,
    name: str,
    *,
    domain: str = "pk",
    role: str = "inhibitor",
    polarity: str = "pk_neg",
    target: str = "CYP3A4",
    target_symbol: str = "CYP3A4",
    target_name: str = "CYP3A4",
    potency: str = "strong",
    grade: str = "clinical",
    tier: str = TIER1_FDA,
) -> RoleFact:
    prov = f"{tier}:{did}:{role}:{target}:{potency}:{grade}"
    return RoleFact(
        fact_id=make_fact_id(tier, did, role, target, potency, prov),
        drugbank_id=did,
        drug_name=name,
        domain=domain,
        role=role,
        polarity_group=polarity,
        target_canonical=target,
        target_symbol=target_symbol,
        target_name=target_name,
        target_family="CYP" if domain == "pk" else "PD",
        target_specificity="specific",
        potency=potency,
        evidence_grade=grade,
        modality="asserted",
        source_tier=tier,
        provenance_id=prov,
        provenance_text=prov,
        char_start=-1,
        char_end=-1,
    )


def _synthetic_kb_and_axes() -> tuple[UnifiedRoleKB, ClinicalPDAxisKB]:
    facts = [
        # Perpetrators (pure inhibitor, pure inducer, moderate, weak, unranked, in_vitro_only)
        _rf("DB91001", "NonBenchInhA", role="inhibitor", polarity="pk_neg", target="CYP3A4", potency="strong", tier=TIER1_FDA),
        _rf("DB91002", "NonBenchIndB", role="inducer", polarity="pk_pos", target="CYP2C9", potency="strong", tier=TIER1_FDA),
        _rf("DB91003", "NonBenchWeakC", role="inhibitor", polarity="pk_neg", target="CYP2D6", potency="weak", tier=TIER2_FLOCKHART),
        _rf("DB91004", "NonBenchUnrankedD", role="inhibitor", polarity="pk_neg", target="CYP1A2", potency="", grade="curated_database", tier=TIER4A_DRUGBANK_CAT),
        _rf("DB91005", "NonBenchInVitroE", role="inhibitor", polarity="pk_neg", target="CYP2C19", potency="", grade="in_vitro_only", tier=TIER2_FLOCKHART),
        # Pure substrates (for two-hop, paralog swap, perp-victim reversal, and dual-role INSUFFICIENT)
        _rf("DB92001", "NonBenchSubF", role="substrate", polarity="pk_sub", target="CYP3A4", potency="sensitive", tier=TIER1_FDA),
        _rf("DB92002", "NonBenchSubG", role="substrate", polarity="pk_sub", target="CYP2C9", potency="sensitive", tier=TIER1_FDA),
        _rf("DB92003", "NonBenchSubH", role="substrate", polarity="pk_sub", target="CYP2D6", potency="", grade="curated_database", tier=TIER4A_DRUGBANK_CAT),
        # ChEMBL PD facts (pure antagonist, pure agonist)
        _rf("DB93001", "NonBenchAntagI", domain="pd", role="antagonist", polarity="pd_neg", target="CHEMBL100", target_symbol="HTR2A", target_name="Serotonin 2a receptor", potency="", grade="curated_database", tier=TIER3_CHEMBL),
        _rf("DB93002", "NonBenchAgonJ", domain="pd", role="agonist", polarity="pd_pos", target="CHEMBL200", target_symbol="OPRM1", target_name="Mu opioid receptor", potency="", grade="curated_database", tier=TIER3_CHEMBL),
    ]
    pd_axes = ClinicalPDAxisKB(
        [
            PDAxisFact("ax1", "DB93001", "NonBenchAntagI", AXIS_BLEEDING, "pos", "primary", "asserted", TIER4A_DRUGBANK_PD_AXIS, "p1", "Anticoagulants"),
            PDAxisFact("ax2", "DB93002", "NonBenchAgonJ", AXIS_BLEEDING, "pos", "primary", "asserted", TIER4A_DRUGBANK_PD_AXIS, "p2", "Antiplatelet agents"),
        ]
    )
    return UnifiedRoleKB(facts), pd_axes


def test_negative_finding_fda_miner_extracts_refutations_and_controls() -> None:
    kb, axes = _synthetic_kb_and_axes()
    blocklist = _empty_blocklist()
    mined = [
        {
            "source": "fda_label",
            "record_id": "rec1",
            "drug_a_id": "DB91001",
            "drug_b_id": "DB92001",
            "drug_a": "NonBenchInhA",
            "drug_b": "NonBenchSubF",
            "sentence": "Coadministration of NonBenchInhA did not significantly alter the pharmacokinetics or AUC of NonBenchSubF in healthy volunteers.",
        },
        {
            "source": "ddinter",
            "record_id": "rec2",
            "drug_a_id": "DB91002",
            "drug_b_id": "DB92002",
            "drug_a": "NonBenchIndB",
            "drug_b": "NonBenchSubG",
            "sentence": "NonBenchIndB had no clinically meaningful effect on the plasma concentrations of NonBenchSubG.",
        },
    ]
    cfg = CorpusBuildConfig(neg_ref_sup=4, neg_ref_con=6, neg_ref_ins=4)
    examples = build_bucket_neg_refutation(
        mined,
        kb,
        axes,
        blocklist,
        [("DB93001", "NonBenchAntagI"), ("DB93002", "NonBenchAgonJ")],
        cfg,
        random.Random(42),
    )
    labels = {ex.label for ex in examples}
    assert labels == {LABEL_SUPPORTED, LABEL_CONTRADICTED, LABEL_INSUFFICIENT}
    con_ex = [ex for ex in examples if ex.label == LABEL_CONTRADICTED]
    assert len(con_ex) == 6
    # Verify both hedged ("may") and asserted positive claims are present among CONTRADICTED refutations
    assert any("may " in ex.claim_text.lower() for ex in con_ex)
    assert any("significantly" in ex.claim_text.lower() for ex in con_ex)
    # Cross-modal KB text is populated on matched pairs
    assert any(ex.kb_text != "" for ex in examples)


def test_kb_contrastive_exclusive_flips_all_seven_kinds() -> None:
    kb, axes = _synthetic_kb_and_axes()
    blocklist = _empty_blocklist()
    prose_pool = {
        "DB91001": ["NonBenchInhA is an oral small-molecule therapeutic agent used in clinical practice."],
        "DB92001": ["NonBenchSubF is prescribed for chronic outpatient management."],
    }
    cfg = CorpusBuildConfig(kb_con_sup=10, kb_con_con=28, kb_prose_attach_rate=0.6)
    examples = build_bucket_kb_contrastive(kb, axes, blocklist, prose_pool, cfg, random.Random(42))

    con_kinds = {ex.corruption_kind for ex in examples if ex.label == LABEL_CONTRADICTED}
    for required_kind in EXCLUSIVE_FLIP_KINDS:
        assert required_kind in con_kinds, f"Missing exclusive flip kind: {required_kind}"
    assert any(ex.label == LABEL_SUPPORTED for ex in examples)
    assert all(ex.kb_text != "" for ex in examples)


def test_dual_role_hard_negatives_labeled_insufficient_not_contradicted() -> None:
    kb, _ = _synthetic_kb_and_axes()
    blocklist = _empty_blocklist()
    prose_pool = {"DB92001": ["NonBenchSubF is administered once daily."]}
    cfg = CorpusBuildConfig(
        dual_sub_vs_inh=3,
        dual_inh_vs_sub=3,
        dual_wrong_cyp=3,
        dual_unranked_invitro=4,
        dual_silent_empty=3,
    )
    examples = build_bucket_kb_dual_role(kb, blocklist, prose_pool, cfg, random.Random(42))
    assert len(examples) >= 10
    # EVERY single dual-role / unranked / in-vitro / silent control MUST be INSUFFICIENT (never CONTRADICTED!)
    assert all(ex.label == LABEL_INSUFFICIENT for ex in examples)
    kinds = {ex.corruption_kind for ex in examples}
    assert "substrate_vs_inhibitor_same_cyp" in kinds
    assert "inhibitor_vs_non_exclusive_substrate" in kinds
    assert "wrong_cyp_silent_evidence" in kinds
    assert "in_vitro_only_vs_asserted" in kinds
    assert "silent_empty_evidence" in kinds
    silent = [ex for ex in examples if ex.corruption_kind == "silent_empty_evidence"]
    assert all(ex.evidence_text == "" and ex.kb_text == "" for ex in silent)


def test_cross_modal_format_alignment_across_all_pharmacology_buckets() -> None:
    kb, axes = _synthetic_kb_and_axes()
    blocklist = _empty_blocklist()
    prose_pool = {
        did: [f"Background clinical description for drug {did} with oral dosing."]
        for did in ("DB91001", "DB91002", "DB91003", "DB91004", "DB91005", "DB92001", "DB92002", "DB92003", "DB93001", "DB93002")
    }
    cfg = CorpusBuildConfig(
        neg_ref_sup=3,
        neg_ref_con=3,
        neg_ref_ins=3,
        pos_grd_sup=3,
        pos_grd_con=3,
        pos_grd_ins=3,
        kb_con_sup=10,
        kb_con_con=20,
        dual_sub_vs_inh=3,
        dual_inh_vs_sub=3,
        dual_wrong_cyp=3,
        dual_unranked_invitro=4,
        dual_silent_empty=2,
        kb_prose_attach_rate=0.75,
    )
    b1 = build_bucket_neg_refutation(
        [
            {
                "source": "fda_label",
                "record_id": "r1",
                "drug_a_id": "DB91001",
                "drug_b_id": "DB92001",
                "drug_a": "NonBenchInhA",
                "drug_b": "NonBenchSubF",
                "sentence": "NonBenchInhA did not significantly alter NonBenchSubF pharmacokinetics.",
            }
        ],
        kb,
        axes,
        blocklist,
        [("DB93001", "NonBenchAntagI")],
        cfg,
        random.Random(42),
    )
    b2 = build_bucket_pos_grounded(
        [
            {
                "source": "fda_label",
                "record_id": "p1",
                "drug_a_id": "DB91001",
                "drug_b_id": "DB92001",
                "drug_a": "NonBenchInhA",
                "drug_b": "NonBenchSubF",
                "sentence": "NonBenchInhA increases plasma concentrations of NonBenchSubF via CYP3A4.",
                "signal_kind": "inc_exposure",
                "signal_detail": "",
            }
        ],
        kb,
        axes,
        blocklist,
        [("DB93001", "NonBenchAntagI")],
        cfg,
        random.Random(42),
    )
    b3 = build_bucket_kb_contrastive(kb, axes, blocklist, prose_pool, cfg, random.Random(42))
    b4 = build_bucket_kb_dual_role(kb, blocklist, prose_pool, cfg, random.Random(42))

    # All 4 pharmacology buckets populate BOTH evidence_text AND kb_text on joint examples
    for bucket_name, exs in (
        (BUCKET_NEG_REFUTATION, b1),
        (BUCKET_POS_GROUNDED, b2),
        (BUCKET_KB_CONTRASTIVE, b3),
        (BUCKET_KB_DUAL_ROLE, b4),
    ):
        assert any(ex.evidence_text != "" and ex.kb_text != "" for ex in exs), (
            f"Bucket {bucket_name} lacked joint prose + KB examples"
        )


def test_scifact_loader_strictly_excludes_claims_dev(tmp_path: Path) -> None:
    corpus_rows = [
        {"doc_id": 100, "title": "Train Study", "abstract": ["Biomarkers predict outcome."]},
        {"doc_id": 200, "title": "Dev Only Study", "abstract": ["Secret held-out finding."]},
    ]
    train_claims = [
        {"id": 1, "claim": "Biomarkers predict outcome.", "evidence": {"100": [{"sentences": [0], "label": "SUPPORT"}]}, "cited_doc_ids": [100]}
    ]
    dev_claims = [
        {"id": 2, "claim": "Secret held-out finding.", "evidence": {"200": [{"sentences": [0], "label": "CONTRADICT"}]}, "cited_doc_ids": [200]}
    ]
    (tmp_path / "corpus.jsonl").write_text("\n".join(json.dumps(r) for r in corpus_rows), encoding="utf-8")
    (tmp_path / "claims_train.jsonl").write_text("\n".join(json.dumps(r) for r in train_claims), encoding="utf-8")
    (tmp_path / "claims_dev.jsonl").write_text("\n".join(json.dumps(r) for r in dev_claims), encoding="utf-8")

    exs, n_dev_only, doc_map = build_bucket_scifact_train(tmp_path)
    assert len(exs) == 1
    assert n_dev_only == 1
    assert exs[0].label == LABEL_SUPPORTED
    assert exs[0].kb_text == ""
    assert "Secret held-out finding." not in exs[0].claim_text
    assert doc_map[exs[0].example_id] == "100"


def test_hard_anti_leakage_blocks_all_benchmark_drug_ids_and_stopword_guarded_names(tmp_path: Path) -> None:
    bench = _dummy_bench(("DB00001", "DB00002"), ("DB00003", "DB00004"))
    vocab_csv = tmp_path / "vocab.csv"
    pd.DataFrame(
        [
            {"DrugBank ID": "DB00001", "Common name": "Warfarin", "Synonyms": "Coumadin | acid | salt"},
            {"DrugBank ID": "DB00002", "Common name": "Simvastatin", "Synonyms": "Zocor | water"},
            {"DrugBank ID": "DB00003", "Common name": "Midazolam", "Synonyms": "Versed | iron"},
            {"DrugBank ID": "DB00004", "Common name": "Rifampin", "Synonyms": "Rifampicin"},
        ]
    ).to_csv(vocab_csv, index=False)

    blocklist = build_benchmark_drug_blocklist(bench, vocab_csv)
    # Stopwords must NOT be blocked, while canonical & brand synonyms MUST be blocked
    for sw in ("acid", "salt", "water", "iron"):
        assert sw in GENERIC_DRUG_SYNONYM_STOPWORDS
        assert sw not in blocklist.blocked_names
    for must_block in ("warfarin", "coumadin", "simvastatin", "zocor", "midazolam", "versed", "rifampin", "rifampicin"):
        assert must_block in blocklist.blocked_names

    candidates = [
        # Clean non-benchmark drug mentioning generic word "acid" -> MUST be KEPT!
        TrainingExample("e_ok", BUCKET_POS_GROUNDED, "Salicylic acid inhibits COX-1.", "Non-benchmark acid study.", "", LABEL_SUPPORTED, "DB99001", "", "SalicylicAcid", "", "ok"),
        # Dev drug ID leakage -> MUST be DROPPED
        TrainingExample("e_dev_id", BUCKET_POS_GROUNDED, "Clean text.", "Clean ev.", "", LABEL_SUPPORTED, "DB00001", "", "X", "", "bad"),
        # Test drug synonym ("Versed") in evidence text -> MUST be DROPPED
        TrainingExample("e_test_syn", BUCKET_POS_GROUNDED, "DrugX inhibits CYP3A4.", "Versed levels increased.", "", LABEL_SUPPORTED, "DB99002", "", "DrugX", "", "bad"),
    ]
    kept, dropped_id, dropped_name, term_counts = filter_and_log_benchmark_leakage(candidates, blocklist)
    assert [ex.example_id for ex in kept] == ["e_ok"]
    assert dropped_id == 1
    assert dropped_name == 1
    assert term_counts["versed"] == 1

    # Hard assertion passes on clean DataFrame and raises ValueError on leaked DataFrame
    clean_df = pd.DataFrame([ex.to_row() for ex in kept])
    assert_zero_benchmark_drug_leakage(clean_df, bench, blocklist)

    leaked_df = pd.DataFrame([candidates[1].to_row()])
    with pytest.raises(ValueError):
        assert_zero_benchmark_drug_leakage(leaked_df, bench, blocklist)

    leaked_name_df = pd.DataFrame([candidates[2].to_row()])
    with pytest.raises(ValueError):
        assert_zero_benchmark_drug_leakage(leaked_name_df, bench, blocklist)


def test_corpus_train_val_drug_disjointness_and_class_balance() -> None:
    examples: list[TrainingExample] = []
    labels = (LABEL_SUPPORTED, LABEL_CONTRADICTED, LABEL_INSUFFICIENT)
    # 30 disconnected drug pairs (60 unique drugs) across 90 balanced examples
    for i in range(30):
        aid = f"DB95{i:03d}"
        bid = f"DB96{i:03d}"
        for j, lbl in enumerate(labels):
            examples.append(
                TrainingExample(
                    example_id=f"ex_{i}_{j}",
                    source_bucket=BUCKET_KB_CONTRASTIVE,
                    claim_text=f"Claim {i} {j}",
                    evidence_text="",
                    kb_text=f"[FDA-CYP] Drug {aid} role.",
                    label=lbl,
                    drug_a_id=aid,
                    drug_b_id=bid,
                    drug_a=f"DrugA{i}",
                    drug_b=f"DrugB{i}",
                    corruption_kind="test",
                )
            )
    assigned = assign_drug_disjoint_train_val(examples, val_fraction=0.15, seed=42)
    train_drugs = {d for ex in assigned if ex.val_split == "train" for d in (ex.drug_a_id, ex.drug_b_id) if d}
    val_drugs = {d for ex in assigned if ex.val_split == "val" for d in (ex.drug_a_id, ex.drug_b_id) if d}

    assert len(train_drugs & val_drugs) == 0
    n_val = sum(1 for ex in assigned if ex.val_split == "val")
    assert 9 <= n_val <= 24  # ~15% of 90 = 13.5
    # Verify class balance (>= 25% each class)
    for lbl in labels:
        frac = sum(1 for ex in assigned if ex.label == lbl) / len(assigned)
        assert frac >= 0.25
