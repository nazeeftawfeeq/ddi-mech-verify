"""Offline unit tests for Task 9 curated retrieval (`src/v2/retrieval.py`)."""

from __future__ import annotations

import inspect

import pandas as pd

from src.adjudication.drug_property_store import DrugPropertyStore
from src.adjudication.evidence_store import EvidenceStore
from src.adjudication.retrieval import bm25 as ref_bm25
from src.v2 import retrieval as ret
from src.v2.retrieval import (
    TIER_E1B_LABEL,
    TIER_E1_PAIR,
    TIER_E2_CANDIDATE,
    TIER_E5_DRUG_PROFILE,
    TIER_NONE,
    CandidateSentence,
    ClaimQueryInput,
    CuratedPool,
    RetrievalConfig,
    bm25_query_tokens,
    bm25_scores,
    build_claim_inputs_from_tables,
    compute_evidence_sha256,
    extract_curated_pool,
    rank_pool_bm25,
    rank_pool_hybrid_rerank,
    rrf_fuse,
    tokenize,
)


def test_bm25_matches_reference_ordering_and_tiebreaks():
    docs_text = [
        "Ketoconazole is a strong inhibitor of CYP3A4 metabolism.",
        "Warfarin is an oral anticoagulant affecting vitamin K.",
        "Ketoconazole inhibits CYP3A4 and increases midazolam AUC.",
        "Unrelated renal clearance statement about metformin.",
        "Unrelated renal clearance statement about metformin.",
    ]
    q = bm25_query_tokens("Ketoconazole inhibits CYP3A4", action="inhibits")
    docs = [tokenize(t) for t in docs_text]
    v2_scores = bm25_scores(q, docs)
    old_scores = ref_bm25(q, docs)
    assert len(v2_scores) == len(old_scores)
    for a, b in zip(v2_scores, old_scores):
        assert abs(a - b) < 1e-12

    # Deterministic tie-breaking by `record_id` ascending on equal scores.
    cands = (
        CandidateSentence("rec_b", "Metformin is cleared renally.", TIER_E1_PAIR, "interaction", "a", "b", 0, 29),
        CandidateSentence("rec_a", "Digoxin is cleared renally.", TIER_E1_PAIR, "interaction", "a", "b", 0, 27),
        CandidateSentence("rec_c", "Ketoconazole inhibits CYP3A4.", TIER_E1_PAIR, "interaction", "a", "b", 0, 29),
    )
    pool = CuratedPool("c1", "Ketoconazole inhibits CYP3A4", TIER_E1_PAIR, 3, 3, False, (), cands, action="inhibits")
    pack, order = rank_pool_bm25(pool, RetrievalConfig(top_k=8))
    assert order == ["rec_c", "rec_a", "rec_b"]
    assert [s.record_id for s in pack.sentences] == ["rec_c", "rec_a", "rec_b"]


def test_rrf_fusion_math_and_monotonicity():
    fused = rrf_fuse(["d1", "d2", "d3"], ["d2", "d1", "d4"], rrf_k=60)
    assert abs(fused["d1"] - (1.0 / 61.0 + 1.0 / 62.0)) < 1e-12
    assert abs(fused["d2"] - (1.0 / 62.0 + 1.0 / 61.0)) < 1e-12
    assert abs(fused["d3"] - (1.0 / 63.0)) < 1e-12
    assert abs(fused["d4"] - (1.0 / 63.0)) < 1e-12
    # Monotonicity: a document ranked higher in both lists strictly beats one ranked lower.
    assert fused["d1"] > fused["d3"]
    assert fused["d2"] > fused["d4"]

    # Deterministic tie-breaking in hybrid rerank when cross-encoder scores tie.
    cands = tuple(
        CandidateSentence(f"r{i}", f"Sentence {i} about CYP3A4.", TIER_E2_CANDIDATE, "interaction", "a", "b", 0, 25)
        for i in range(4)
    )
    pool = CuratedPool("c_rrf", "Drug inhibits CYP3A4", TIER_E2_CANDIDATE, 4, 4, False, (), cands)
    pack = rank_pool_hybrid_rerank(
        pool=pool,
        config=RetrievalConfig(top_k=3, rerank_top_n=4, rrf_k=60),
        bm25_order=["r2", "r0", "r1", "r3"],
        medcpt_order=["r2", "r1", "r0", "r3"],
        cross_encoder_score_fn=lambda q, sents: [0.5] * len(sents),
    )
    assert [s.record_id for s in pack.sentences] == ["r2", "r0", "r1"]
    assert all(s.stage1_score is not None and s.stage2_score == 0.5 for s in pack.sentences)


def test_evidence_sha256_order_sensitive_and_stable():
    s1 = ["Sentence A.", "Sentence B."]
    s2 = ["Sentence B.", "Sentence A."]
    h1_a = compute_evidence_sha256(s1)
    h1_b = compute_evidence_sha256(s1)
    h2 = compute_evidence_sha256(s2)
    assert len(h1_a) == 24
    assert h1_a == h1_b
    assert h1_a != h2
    assert compute_evidence_sha256([]) == compute_evidence_sha256(())


def test_curated_pool_tier_isolation_and_dedup():
    ddinter = EvidenceStore(
        pd.DataFrame(
            [
                {
                    "record_id": "dd:2",
                    "source": "ddinter",
                    "source_version": "v1",
                    "drug_1": "ketoconazole",
                    "drug_2": "midazolam",
                    "severity": "Major",
                    "mechanism": "CYP3A4",
                    "section": "interaction",
                    "sentence": "Ketoconazole increases midazolam exposure via CYP3A4.",
                    "char_start": 0,
                    "char_end": 53,
                    "sent_index": 0,
                },
                {
                    "record_id": "dd:1",
                    "source": "ddinter",
                    "source_version": "v1",
                    "drug_1": "ketoconazole",
                    "drug_2": "midazolam",
                    "severity": "Major",
                    "mechanism": "CYP3A4",
                    "section": "interaction",
                    "sentence": "Ketoconazole   increases midazolam exposure via CYP3A4.",  # duplicate whitespace
                    "char_start": 0,
                    "char_end": 55,
                    "sent_index": 1,
                },
                {
                    "record_id": "dd:3",
                    "source": "ddinter",
                    "source_version": "v1",
                    "drug_1": "ketoconazole",
                    "drug_2": "warfarin",
                    "severity": "Moderate",
                    "mechanism": "CYP3A4",
                    "section": "interaction",
                    "sentence": "Ketoconazole inhibits CYP450 3A4 strongly.",
                    "char_start": 0,
                    "char_end": 42,
                    "sent_index": 0,
                },
            ]
        )
    )
    labels = EvidenceStore(
        pd.DataFrame(
            [
                {
                    "record_id": "lbl:1",
                    "source": "dailymed",
                    "source_version": "l1",
                    "drug_1": "ketoconazole",
                    "drug_2": "midazolam",
                    "severity": None,
                    "mechanism": None,
                    "section": "drug_interactions",
                    "sentence": "Label sentence for ketoconazole and midazolam.",
                    "char_start": 0,
                    "char_end": 46,
                    "sent_index": 0,
                },
                {
                    "record_id": "lbl:2",
                    "source": "dailymed",
                    "source_version": "l1",
                    "drug_1": "rifampin",
                    "drug_2": "simvastatin",
                    "severity": None,
                    "mechanism": None,
                    "section": "drug_interactions",
                    "sentence": "Rifampin decreases simvastatin concentrations.",
                    "char_start": 0,
                    "char_end": 46,
                    "sent_index": 0,
                },
            ]
        )
    )
    profiles = DrugPropertyStore(
        pd.DataFrame(
            [
                {
                    "record_id": "prof:1",
                    "source": "primekg_df",
                    "source_version": "p1",
                    "drug_id": "DB01026",
                    "drug_name": "ketoconazole",
                    "field": "description",
                    "sentence": "Ketoconazole is an azole antifungal agent.",
                    "char_start": 0,
                    "char_end": 42,
                    "sent_index": 0,
                    "field_text": "Ketoconazole is an azole antifungal agent.",
                }
            ]
        )
    )

    # 1. Single-drug class claim -> strictly E5_drug_profile (never mixes E1_pair).
    q_e5 = ClaimQueryInput(
        "c_e5", "d1", "Ketoconazole", "Midazolam", "Ketoconazole is an antifungal",
        "Ketoconazole", "is an", "antifungal",
        subject_id="DB01026", subject_type="drug", subject_tier="exact",
    )
    p_e5 = extract_curated_pool(q_e5, ddinter, profiles, labels)
    assert p_e5.tier == TIER_E5_DRUG_PROFILE
    assert [c.record_id for c in p_e5.candidates] == ["prof:1"]

    # 2. Pair claim with DDInter pair record -> E1_pair only (never mixes E1b_label), dedup keeps dd:1.
    q_e1 = ClaimQueryInput(
        "c_e1", "d1", "Ketoconazole", "Midazolam", "Ketoconazole increases Midazolam exposure",
        "Ketoconazole", "increases exposure of", "Midazolam",
        subject_id="DB01026", subject_type="drug", object_id="DB00683", object_type="drug",
    )
    p_e1 = extract_curated_pool(q_e1, ddinter, profiles, labels)
    assert p_e1.tier == TIER_E1_PAIR
    assert p_e1.pool_size_raw == 2
    assert p_e1.pool_size_dedup == 1
    assert p_e1.candidates[0].record_id == "dd:1"

    # 3. Pair without DDInter record but with label record -> E1b_label.
    q_e1b = ClaimQueryInput(
        "c_e1b", "d2", "Rifampin", "Simvastatin", "Rifampin decreases Simvastatin levels",
        "Rifampin", "decreases levels of", "Simvastatin",
    )
    p_e1b = extract_curated_pool(q_e1b, ddinter, profiles, labels)
    assert p_e1b.tier == TIER_E1B_LABEL
    assert [c.record_id for c in p_e1b.candidates] == ["lbl:2"]

    # 4. Drug-enzyme claim with no pair record -> E2_candidate matching CYP3A4 / CYP450 3A4.
    q_e2 = ClaimQueryInput(
        "c_e2", "d3", "Ketoconazole", "Aspirin", "Ketoconazole inhibits CYP3A4",
        "Ketoconazole", "inhibits", "CYP3A4",
        subject_id="DB01026", subject_type="drug", object_id="1576", object_type="gene/protein",
    )
    p_e2 = extract_curated_pool(q_e2, ddinter, profiles, labels)
    assert p_e2.tier == TIER_E2_CANDIDATE
    assert p_e2.pool_size_dedup == 2  # dd:1 (deduped from dd:1/dd:2) and dd:3

    # 5. Pair claim with neither DDInter nor label -> TIER_NONE (never falls back to E2).
    q_none = ClaimQueryInput(
        "c_none", "d4", "Ketoconazole", "Aspirin", "Ketoconazole interacts with Aspirin",
        "Ketoconazole", "interacts with", "Aspirin",
    )
    p_none = extract_curated_pool(q_none, ddinter, profiles, labels)
    assert p_none.tier == TIER_NONE
    assert p_none.pool_size_dedup == 0


def test_retrieval_label_blind_anti_leakage():
    triples = pd.DataFrame(
        [
            {
                "arm": "B",
                "doc_id": "P1-G",
                "triple_index": 0,
                "drug_a": "Ketoconazole",
                "drug_b": "Midazolam",
                "subject": "Ketoconazole",
                "relation": "inhibits",
                "object": "CYP3A4",
                "subject_id": "DB01026",
                "subject_type": "drug",
                "subject_tier": "exact",
                "object_id": "1576",
                "object_type": "gene/protein",
                "object_tier": "exact",
            }
        ]
    )
    claims_true = pd.DataFrame(
        [{"claim_id": "P1-G:0", "claim_text": "Ketoconazole inhibits CYP3A4", "claim_type": "metabolism_transport",
          "label": "TRUE", "split": "dev", "super_split": "dev", "native_weight": 1.0}]
    )
    claims_false = claims_true.assign(label="FALSE", split="test_random", super_split="test", native_weight=99.0)

    inp_a = build_claim_inputs_from_tables(claims_true, triples)
    inp_b = build_claim_inputs_from_tables(claims_false, triples)
    assert inp_a == inp_b

    # Verify ClaimQueryInput has no label/split/weight attributes at all.
    field_names = {f.name for f in ClaimQueryInput.__dataclass_fields__.values()}
    assert field_names.isdisjoint({"label", "split", "super_split", "design_stratum", "weight", "native_weight"})

    # Verify public retrieval function signatures do not accept gold/split parameters.
    forbidden = {"label", "split", "super_split", "design_stratum", "weight"}
    for fn in (extract_curated_pool, rank_pool_bm25, rank_pool_hybrid_rerank):
        params = set(inspect.signature(fn).parameters.keys())
        assert params.isdisjoint(forbidden)


def test_no_module_level_mutable_globals():
    mutable_types = (list, dict, set, bytearray)
    bad: list[tuple[str, str]] = []
    for name, val in vars(ret).items():
        if name.startswith("__"):
            continue
        if isinstance(val, mutable_types):
            bad.append((name, type(val).__name__))
    assert bad == [], f"Found mutable module-level globals in src/v2/retrieval.py: {bad}"

    # Ensure retrieval module does not import legacy mutable v2_rules or adjudication.retrieval.
    src_text = inspect.getsource(ret)
    assert "v2_rules" not in src_text
    assert "_E2_DRUG_FIRST" not in src_text
