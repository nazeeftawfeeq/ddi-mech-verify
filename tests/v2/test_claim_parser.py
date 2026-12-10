"""Offline unit tests for the Neuro-Symbolic Claim-Frame Parser (Phase 4A, 8 tests)."""

from __future__ import annotations

import json
from pathlib import Path

from src.adjudication.label_store import DrugBankNames
from src.v2.claim_parser import (
    ClaimFrameCache,
    ClaimInput,
    merge_hybrid_frame,
    parse_claim_rule,
    parse_claims_neural,
)
from src.v2.paths import resolve_path
from src.v2.role_kb import TIER3_CHEMBL, RoleFact, UnifiedRoleKB, make_fact_id


def test_rule_parser_single_drug_cyp_roles_and_active_voice() -> None:
    c1 = ClaimInput(
        claim_id="c1",
        claim_text="Fluoxetine is a strong inhibitor of CYP2D6.",
        drug_a="Fluoxetine",
        drug_a_id="DB00472",
        drug_b="Metoprolol",
        drug_b_id="DB00264",
    )
    f1 = parse_claim_rule(c1)
    assert f1.frame_kind == "single_drug_role"
    assert f1.drug_id == "DB00472"
    assert f1.claimed_role == "inhibitor"
    assert f1.target_domain == "pk"
    assert f1.target_canonical == "CYP2D6"
    assert f1.target_specificity == "specific"
    assert f1.potency == "strong"

    c2 = ClaimInput(
        claim_id="c2",
        claim_text="Midazolam is primarily metabolized by CYP3A4.",
        drug_a="Clarithromycin",
        drug_a_id="DB01211",
        drug_b="Midazolam",
        drug_b_id="DB00683",
    )
    f2 = parse_claim_rule(c2)
    assert f2.frame_kind == "single_drug_role"
    assert f2.drug_id == "DB00683"
    assert f2.claimed_role == "substrate"
    assert f2.target_canonical == "CYP3A4"
    assert f2.exclusivity is True

    # Active enzyme voice: "CYP3A4 metabolizes Midazolam"
    c3 = ClaimInput(
        claim_id="c3",
        claim_text="CYP3A4 metabolizes Midazolam.",
        drug_a="Clarithromycin",
        drug_a_id="DB01211",
        drug_b="Midazolam",
        drug_b_id="DB00683",
    )
    f3 = parse_claim_rule(c3)
    assert f3.frame_kind == "single_drug_role"
    assert f3.drug_id == "DB00683"
    assert f3.claimed_role == "substrate"
    assert f3.target_canonical == "CYP3A4"


def test_rule_parser_potency_and_exclusivity_extraction() -> None:
    cases = [
        ("Ciprofloxacin is a potent inhibitor of CYP1A2.", "strong", False),
        ("Erythromycin is a moderate inhibitor of CYP3A4.", "moderate", False),
        ("Cimetidine is a mild inhibitor of CYP2D6.", "weak", False),
        ("DrugA is predominantly metabolized by CYP2C9.", "", True),
        ("DrugA is exclusively cleared via CYP2C19.", "", True),
        ("DrugA is mainly a substrate of CYP3A4.", "", True),
    ]
    for i, (text, exp_pot, exp_excl) in enumerate(cases):
        f = parse_claim_rule(
            ClaimInput(
                claim_id=f"p{i}",
                claim_text=text,
                drug_a=text.split()[0],
                drug_a_id="DB00001",
            )
        )
        assert f.potency == exp_pot, f"Failed potency on: {text}"
        assert f.exclusivity is exp_excl, f"Failed exclusivity on: {text}"


def test_rule_parser_pair_active_and_passive_perpetrator_victim() -> None:
    active = ClaimInput(
        claim_id="pair_act",
        claim_text="Clarithromycin increases plasma levels of Midazolam.",
        drug_a="Clarithromycin",
        drug_a_id="DB01211",
        drug_b="Midazolam",
        drug_b_id="DB00683",
    )
    passive = ClaimInput(
        claim_id="pair_pas",
        claim_text="Plasma levels of Midazolam are increased by Clarithromycin.",
        drug_a="Clarithromycin",
        drug_a_id="DB01211",
        drug_b="Midazolam",
        drug_b_id="DB00683",
    )
    fa = parse_claim_rule(active)
    fp = parse_claim_rule(passive)
    for f in (fa, fp):
        assert f.frame_kind == "pair_pk"
        assert f.perp_drug_id == "DB01211"
        assert f.victim_drug_id == "DB00683"
        assert f.effect_direction == "increases"
        assert f.effect_metric == "exposure"


def test_rule_parser_clearance_and_metabolism_polarity_inversion() -> None:
    c_inh = ClaimInput(
        claim_id="cl1",
        claim_text="Clarithromycin reduces clearance of Midazolam via CYP3A4.",
        drug_a="Clarithromycin",
        drug_a_id="DB01211",
        drug_b="Midazolam",
        drug_b_id="DB00683",
    )
    f_inh = parse_claim_rule(c_inh)
    assert f_inh.frame_kind == "pair_pk"
    assert f_inh.perp_drug_id == "DB01211"
    assert f_inh.victim_drug_id == "DB00683"
    assert f_inh.effect_metric == "clearance_metabolism"
    assert f_inh.raw_direction == "decreases"
    assert f_inh.effect_direction == "increases"
    assert f_inh.named_target_canonical == "CYP3A4"

    c_ind = ClaimInput(
        claim_id="cl2",
        claim_text="Rifampin increases metabolism of Midazolam.",
        drug_a="Rifampin",
        drug_a_id="DB01045",
        drug_b="Midazolam",
        drug_b_id="DB00683",
    )
    f_ind = parse_claim_rule(c_ind)
    assert f_ind.frame_kind == "pair_pk"
    assert f_ind.effect_metric == "clearance_metabolism"
    assert f_ind.raw_direction == "increases"
    assert f_ind.effect_direction == "decreases"


def test_rule_parser_negation_and_modality() -> None:
    c_neg1 = ClaimInput(
        claim_id="n1",
        claim_text="DrugA does not inhibit CYP3A4.",
        drug_a="DrugA",
        drug_a_id="DB00001",
    )
    f_neg1 = parse_claim_rule(c_neg1)
    assert f_neg1.polarity == "negated"
    assert f_neg1.modality == "asserted"

    c_neg2 = ClaimInput(
        claim_id="n2",
        claim_text="DrugA has no documented pharmacokinetic interaction with DrugB.",
        drug_a="DrugA",
        drug_a_id="DB00001",
        drug_b="DrugB",
        drug_b_id="DB00002",
    )
    f_neg2 = parse_claim_rule(c_neg2)
    assert f_neg2.polarity == "negated"

    c_hedged = ClaimInput(
        claim_id="h1",
        claim_text="DrugA may increase plasma concentrations of DrugB.",
        drug_a="DrugA",
        drug_a_id="DB00001",
        drug_b="DrugB",
        drug_b_id="DB00002",
    )
    f_hedged = parse_claim_rule(c_hedged)
    assert f_hedged.polarity == "affirmed"
    assert f_hedged.modality == "hedged"

    c_asserted = ClaimInput(
        claim_id="a1",
        claim_text="DrugA increases plasma concentrations of DrugB.",
        drug_a="DrugA",
        drug_a_id="DB00001",
        drug_b="DrugB",
        drug_b_id="DB00002",
    )
    f_asserted = parse_claim_rule(c_asserted)
    assert f_asserted.polarity == "affirmed"
    assert f_asserted.modality == "asserted"


def test_neural_parser_json_parsing_and_grounding(tmp_path: Path) -> None:
    db_names = DrugBankNames(resolve_path("raw", "drugbank_vocab_csv"))
    cache = ClaimFrameCache(tmp_path / "frames_cache.jsonl")

    claims = [
        # 1. Valid grounded response
        ClaimInput(
            claim_id="m1",
            claim_text="Clarithromycin elevates Midazolam plasma concentrations.",
            drug_a="Clarithromycin",
            drug_a_id="DB01211",
            drug_b="Midazolam",
            drug_b_id="DB00683",
        ),
        # 2. Hallucinated drug NOT in claim_text -> must be dropped cleanly
        ClaimInput(
            claim_id="m2",
            claim_text="Clarithromycin inhibits CYP3A4.",
            drug_a="Clarithromycin",
            drug_a_id="DB01211",
            drug_b="Midazolam",
            drug_b_id="DB00683",
        ),
        # 3. Malformed JSON -> must NOT be cached
        ClaimInput(
            claim_id="m3",
            claim_text="Midazolam is metabolized by CYP3A4.",
            drug_a="Clarithromycin",
            drug_a_id="DB01211",
            drug_b="Midazolam",
            drug_b_id="DB00683",
        ),
    ]

    def fake_chat(messages: list[dict[str, str]]) -> tuple[str, int, int]:
        user = messages[-1]["content"]
        if "elevates Midazolam" in user:
            return (
                json.dumps(
                    {
                        "frame_kind": "pair_pk",
                        "polarity": "affirmed",
                        "modality": "asserted",
                        "drug": "",
                        "claimed_role": "none",
                        "target_mention": "CYP3A4",
                        "potency": "none",
                        "exclusivity": False,
                        "perp_drug": "Clarithromycin",
                        "victim_drug": "Midazolam",
                        "exposure_direction": "increases",
                        "pd_relation_kind": "none",
                    }
                ),
                310,
                75,
            )
        if "inhibits CYP3A4" in user:
            return (
                json.dumps(
                    {
                        "frame_kind": "single_drug_role",
                        "polarity": "affirmed",
                        "modality": "asserted",
                        "drug": "Ketoconazole",  # hallucinated, not in claim_text!
                        "claimed_role": "inhibitor",
                        "target_mention": "CYP3A4",
                        "potency": "strong",
                        "exclusivity": False,
                        "perp_drug": "",
                        "victim_drug": "",
                        "exposure_direction": "none",
                        "pd_relation_kind": "none",
                    }
                ),
                300,
                70,
            )
        return ("NOT VALID JSON {{{", 280, 20)

    frames, _ = parse_claims_neural(
        claims,
        cache=cache,
        db_names=db_names,
        max_workers=1,
        max_retries=1,
        chat_fn=fake_chat,
    )
    assert len(frames) == 3
    # m1 grounded cleanly
    assert frames[0].frame_kind == "pair_pk"
    assert frames[0].perp_drug_id == "DB01211"
    assert frames[0].victim_drug_id == "DB00683"
    assert frames[0].effect_direction == "increases"
    assert frames[0].named_target_canonical == "CYP3A4"

    # m2 hallucinated drug dropped -> unparsed
    assert frames[1].frame_kind == "unparsed"
    assert frames[1].drug_id == ""

    # m3 malformed JSON -> unparsed AND NOT written to cache (only m1 + m2 cached)
    assert frames[2].frame_kind == "unparsed"
    assert len(cache) == 2


def test_hybrid_parser_keeps_deterministic_pk_and_fills_gaps() -> None:
    # Build tiny PD RoleKB with Thrombin
    thrombin_fact = RoleFact(
        fact_id=make_fact_id(TIER3_CHEMBL, "DB00001", "inhibitor", "CHEMBL204", "", "chembl:1"),
        drugbank_id="DB00001",
        drug_name="Lepirudin",
        domain="pd",
        role="inhibitor",
        polarity_group="pd_neg",
        target_canonical="CHEMBL204",
        target_symbol="F2",
        target_name="thrombin",
        target_family="PD_TARGET",
        target_specificity="specific",
        potency="",
        evidence_grade="curated_database",
        modality="asserted",
        source_tier=TIER3_CHEMBL,
        provenance_id="chembl:1",
        provenance_text="Thrombin inhibitor",
        char_start=-1,
        char_end=-1,
    )
    kb = UnifiedRoleKB([thrombin_fact])

    # Case 1: Deterministic PK claim -> hybrid keeps deterministic CYP2D6 even if neural says CYP3A4
    c_pk = ClaimInput(
        claim_id="h_pk",
        claim_text="Fluoxetine inhibits CYP2D6.",
        drug_a="Fluoxetine",
        drug_a_id="DB00472",
    )
    rule_pk = parse_claim_rule(c_pk, role_kb=kb)
    neural_wrong = rule_pk.__class__(
        claim_id="h_pk",
        parser_mode="neural",
        frame_kind="single_drug_role",
        polarity="affirmed",
        modality="asserted",
        drug_id="DB00472",
        drug_name="Fluoxetine",
        claimed_role="inhibitor",
        target_domain="pk",
        target_canonical="CYP3A4",
        target_surface="CYP3A4",
        target_specificity="specific",
        potency="strong",
    )
    merged_pk = merge_hybrid_frame(rule_pk, neural_wrong)
    assert merged_pk.parser_mode == "hybrid"
    assert merged_pk.target_canonical == "CYP2D6"  # deterministic PK preserved!
    assert merged_pk.potency == "strong"           # missing potency enriched

    # Case 2: Unparsed complex claim -> hybrid adopts grounded neural frame
    c_complex = ClaimInput(
        claim_id="h_unp",
        claim_text="Co-therapy with DrugA and DrugB results in mutual physiological competition.",
        drug_a="DrugA",
        drug_a_id="DB00001",
        drug_b="DrugB",
        drug_b_id="DB00002",
    )
    rule_unp = parse_claim_rule(c_complex, role_kb=kb)
    assert rule_unp.frame_kind == "unparsed"
    neural_pd = rule_pk.__class__(
        claim_id="h_unp",
        parser_mode="neural",
        frame_kind="pair_pd",
        polarity="affirmed",
        modality="asserted",
        perp_drug_id="DB00001",
        perp_drug_name="DrugA",
        victim_drug_id="DB00002",
        victim_drug_name="DrugB",
        pd_relation_kind="antagonistic_counteractive",
    )
    merged_pd = merge_hybrid_frame(rule_unp, neural_pd)
    assert merged_pd.parser_mode == "hybrid"
    assert merged_pd.frame_kind == "pair_pd"
    assert merged_pd.pd_relation_kind == "antagonistic_counteractive"


def test_parser_estimate_only_zero_api_calls(tmp_path: Path) -> None:
    cache = ClaimFrameCache(tmp_path / "empty_cache.jsonl")
    claims = [
        ClaimInput(
            claim_id=f"e{i}",
            claim_text="Clarithromycin increases plasma concentrations of Midazolam.",
            drug_a="Clarithromycin",
            drug_a_id="DB01211",
            drug_b="Midazolam",
            drug_b_id="DB00683",
        )
        for i in range(585)
    ]

    called = False

    def forbidden_chat(_messages: list[dict[str, str]]) -> tuple[str, int, int]:
        nonlocal called
        called = True
        raise AssertionError("OpenAI must NEVER be called when estimate_only=True")

    frames, est = parse_claims_neural(
        claims,
        cache=cache,
        estimate_only=True,
        chat_fn=forbidden_chat,
    )
    assert called is False
    assert frames == []
    assert est.n_total == 585
    assert est.n_to_call == 585
    assert 0.0 < est.est_cost_usd <= 0.15
    assert len(cache) == 0
