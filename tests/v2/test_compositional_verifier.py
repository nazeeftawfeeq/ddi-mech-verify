"""Offline unit tests for the Phase 4 Task 5 Compositional Mechanistic Verifier ($0, zero network).

Covers all 11 required unit tests from `specs/phase-4-spec.md` §10 plus additional guard checks:
  1. PK inhibition composition support (subfamily CYP3A <-> CYP3A4 + provenance + COMPOSED_NOT_OBSERVED)
  2. PK induction composition support & clearance/metabolism polarity inversion
  3. Transporter composition support (P-gp / ABCB1)
  4. Named-enzyme constraint blocks wrong-enzyme chain
  5. Paralog guard blocks CYP2C9 vs CYP2C19 (and CYP3A4 vs CYP3A5) composition
  6. Weakest-modality propagation (hedged / in_vitro_only vs asserted vs clinical_only)
  7. Dual-direction ambiguity guard (inhibitor + inducer -> INSUFFICIENT + COMPOSED_AMBIGUOUS_DUAL_DIRECTION)
  8. Composed conflict modes (conflict_flag_only vs conflict_as_contradicted vs clinical_conflict_only)
  9. ChEMBL PD shared-target composition (including therapeutic CYP19A1) & PK target exclusion + supra-additive guard
 10. Negated pair claim never receives COMPOSED_SUPPORT
 11. Tier 4c Leave-Pair-Out prevents circular composition from (A, B) while allowing cross-pair (A, X) + (B, Y)
"""

from __future__ import annotations

import json

from src.v2.claim_parser import ClaimInput, ParsedClaimFrame, parse_claim_rule
from src.v2.compositional_verifier import (
    CONFLICT_AS_CONTRADICTED,
    CONFLICT_CLINICAL_ONLY,
    CONFLICT_FLAG_ONLY,
    FLAG_AMBIGUOUS_DUAL_DIRECTION,
    FLAG_COMPOSED_CONFLICT,
    FLAG_COMPOSED_NOT_OBSERVED,
    FLAG_COMPOSED_POTENCY_DOMINANT,
    FLAG_COMPOSED_ROLE_REVERSAL,
    FLAG_WEAKEST_MODALITY_BLOCKED,
    MODALITY_CLINICAL_ONLY,
    MODALITY_CLINICAL_PERP,
    MODALITY_UNCONSTRAINED,
    MODALITY_WEAKEST,
    MODALITY_WEAKEST_RANKED_PERP,
    RULE_C1_PK_INH,
    RULE_C2_PK_IND,
    RULE_C3_PD_AXIS,
    RULE_C3_PD_SHARED,
    RULE_C4_PERP_VICTIM_REVERSAL,
    RULE_FAMILY_PK_ONLY,
    RULE_FAMILY_PK_PLUS_PD,
    RULE_FAMILY_PK_PLUS_PD_AXIS,
    RULE_FAMILY_PK_PLUS_PD_AXIS_C4,
    VERDICT_COMPOSED_CONFLICT,
    VERDICT_COMPOSED_SUPPORT,
    VERDICT_INSUFFICIENT,
    CompositionalConfig,
    verify_compositional_frame,
)
from src.v2.pd_axis_kb import (
    AXIS_CARDIOVASCULAR_HR,
    AXIS_CNS_DEPRESSION,
    AXIS_HYPOGLYCEMIA,
    AXIS_QTC_PROLONGATION,
    TIER4A_DRUGBANK_PD_AXIS,
    ClinicalPDAxisKB,
    PDAxisFact,
)
from src.v2.role_kb import (
    TIER1_FDA,
    TIER2_FLOCKHART,
    TIER3_CHEMBL,
    TIER4A_DRUGBANK_CAT,
    TIER4C_DDINTER_LABEL,
    RoleFact,
    UnifiedRoleKB,
    make_fact_id,
)


def _pk_fact(
    drugbank_id: str,
    drug_name: str,
    role: str,
    target: str,
    *,
    tier: str = TIER1_FDA,
    potency: str = "strong",
    evidence_grade: str = "clinical",
    modality: str = "asserted",
    specificity: str | None = None,
    provenance_id: str = "",
    provenance_text: str = "",
    source_pair_ids: tuple[str, str] = ("", ""),
    n_distinct_partners: int = 0,
) -> RoleFact:
    pol = {"inhibitor": "pk_neg", "inducer": "pk_pos", "substrate": "pk_sub"}[role]
    spec = specificity or ("subfamily" if target in ("CYP3A", "OATP1B") else "specific")
    prov = provenance_id or f"{tier}:{drug_name}:{role}:{target}"
    text = provenance_text or f"{drug_name} {role} of {target}"
    fam = "CYP" if target.startswith("CYP") else "TRANSPORTER"
    return RoleFact(
        fact_id=make_fact_id(tier, drugbank_id, role, target, potency, prov),
        drugbank_id=drugbank_id,
        drug_name=drug_name,
        domain="pk",
        role=role,
        polarity_group=pol,
        target_canonical=target,
        target_symbol=target if spec == "specific" else "",
        target_name=target,
        target_family=fam,
        target_specificity=spec,
        potency=potency,
        evidence_grade=evidence_grade,
        modality=modality,
        source_tier=tier,
        provenance_id=prov,
        provenance_text=text,
        char_start=-1,
        char_end=-1,
        source_pair_ids=source_pair_ids,
        n_distinct_partners=n_distinct_partners,
    )


def _pd_fact(
    drugbank_id: str,
    drug_name: str,
    role: str,
    polarity_group: str,
    target_chembl_id: str,
    *,
    target_symbol: str = "",
    target_name: str = "",
    provenance_id: str = "",
    provenance_text: str = "",
) -> RoleFact:
    prov = provenance_id or f"chembl:{drugbank_id}:{target_chembl_id}:{role}"
    text = provenance_text or f"{target_name or target_chembl_id} {role}"
    return RoleFact(
        fact_id=make_fact_id(TIER3_CHEMBL, drugbank_id, role, target_chembl_id, "", prov),
        drugbank_id=drugbank_id,
        drug_name=drug_name,
        domain="pd",
        role=role,
        polarity_group=polarity_group,
        target_canonical=target_chembl_id,
        target_symbol=target_symbol,
        target_name=target_name,
        target_family="PD_TARGET",
        target_specificity="specific",
        potency="",
        evidence_grade="curated_database",
        modality="asserted",
        source_tier=TIER3_CHEMBL,
        provenance_id=prov,
        provenance_text=text,
        char_start=-1,
        char_end=-1,
    )


# ---------------------------------------------------------------------------
# 1. PK inhibition composition support (subfamily CYP3A <-> CYP3A4)
# ---------------------------------------------------------------------------


def test_pk_inhibition_composition_support() -> None:
    kb = UnifiedRoleKB(
        [
            _pk_fact("DB01211", "Clarithromycin", "inhibitor", "CYP3A", tier=TIER1_FDA, potency="strong"),
            _pk_fact("DB00641", "Simvastatin", "substrate", "CYP3A4", tier=TIER4A_DRUGBANK_CAT, potency=""),
        ]
    )
    claim = ClaimInput(
        claim_id="t1",
        claim_text="Clarithromycin may increase plasma concentrations of Simvastatin.",
        drug_a="Clarithromycin",
        drug_a_id="DB01211",
        drug_b="Simvastatin",
        drug_b_id="DB00641",
    )
    frame = parse_claim_rule(claim, role_kb=kb)
    cfg = CompositionalConfig.from_preset(kb_tier_name="curated_structured_all")
    v = verify_compositional_frame(frame, kb, cfg, claim_text=claim.claim_text)

    assert v.verdict == VERDICT_COMPOSED_SUPPORT
    assert v.accepted is True
    assert v.flagged is False
    assert v.rule_id == RULE_C1_PK_INH
    assert v.shared_target == "CYP3A4"
    assert v.chain_modality == "asserted"
    assert FLAG_COMPOSED_NOT_OBSERVED in v.flags
    assert v.premise_1 is not None and v.premise_1.drugbank_id == "DB01211"
    assert v.premise_2 is not None and v.premise_2.drugbank_id == "DB00641"
    p1_obj = json.loads(v.premise_1_json)
    p2_obj = json.loads(v.premise_2_json)
    assert p1_obj["source_tier"] == TIER1_FDA
    assert p2_obj["source_tier"] == TIER4A_DRUGBANK_CAT


# ---------------------------------------------------------------------------
# 2. PK induction composition support & clearance inversion
# ---------------------------------------------------------------------------


def test_pk_induction_composition_support_and_clearance_inversion() -> None:
    kb = UnifiedRoleKB(
        [
            _pk_fact("DB01045", "Rifampin", "inducer", "CYP3A", tier=TIER1_FDA, potency="strong"),
            _pk_fact("DB00641", "Simvastatin", "substrate", "CYP3A4", tier=TIER1_FDA, potency="sensitive"),
        ]
    )
    cfg = CompositionalConfig.from_preset(kb_tier_name="fda_only")

    c_met = ClaimInput(
        claim_id="t2a",
        claim_text="Rifampin increases metabolism of Simvastatin.",
        drug_a="Rifampin",
        drug_a_id="DB01045",
        drug_b="Simvastatin",
        drug_b_id="DB00641",
    )
    f_met = parse_claim_rule(c_met, role_kb=kb)
    assert f_met.effect_direction == "decreases"
    v_met = verify_compositional_frame(f_met, kb, cfg, claim_text=c_met.claim_text)
    assert v_met.verdict == VERDICT_COMPOSED_SUPPORT
    assert v_met.rule_id == RULE_C2_PK_IND
    assert v_met.accepted is True

    c_lvl = ClaimInput(
        claim_id="t2b",
        claim_text="Rifampin reduces serum levels of Simvastatin.",
        drug_a="Rifampin",
        drug_a_id="DB01045",
        drug_b="Simvastatin",
        drug_b_id="DB00641",
    )
    f_lvl = parse_claim_rule(c_lvl, role_kb=kb)
    assert f_lvl.effect_direction == "decreases"
    v_lvl = verify_compositional_frame(f_lvl, kb, cfg, claim_text=c_lvl.claim_text)
    assert v_lvl.verdict == VERDICT_COMPOSED_SUPPORT
    assert v_lvl.rule_id == RULE_C2_PK_IND


# ---------------------------------------------------------------------------
# 3. Transporter composition support (P-gp / ABCB1)
# ---------------------------------------------------------------------------


def test_transporter_composition_support() -> None:
    kb = UnifiedRoleKB(
        [
            _pk_fact("DB00661", "Verapamil", "inhibitor", "ABCB1", tier=TIER1_FDA, potency=""),
            _pk_fact("DB00390", "Digoxin", "substrate", "ABCB1", tier=TIER1_FDA, potency=""),
        ]
    )
    claim = ClaimInput(
        claim_id="t3",
        claim_text="Verapamil may increase exposure of Digoxin via P-gp inhibition.",
        drug_a="Verapamil",
        drug_a_id="DB00661",
        drug_b="Digoxin",
        drug_b_id="DB00390",
    )
    frame = parse_claim_rule(claim, role_kb=kb)
    assert frame.named_target_canonical == "ABCB1"
    cfg = CompositionalConfig.from_preset(kb_tier_name="fda_only")
    v = verify_compositional_frame(frame, kb, cfg, claim_text=claim.claim_text)
    assert v.verdict == VERDICT_COMPOSED_SUPPORT
    assert v.rule_id == RULE_C1_PK_INH
    assert v.shared_target == "ABCB1"
    assert v.accepted is True


# ---------------------------------------------------------------------------
# 4. Named-enzyme constraint blocks wrong-enzyme chain
# ---------------------------------------------------------------------------


def test_named_enzyme_constraint_blocks_wrong_enzyme_chain() -> None:
    kb = UnifiedRoleKB(
        [
            _pk_fact("DB01211", "Clarithromycin", "inhibitor", "CYP3A4", tier=TIER1_FDA),
            _pk_fact("DB00641", "Simvastatin", "substrate", "CYP3A4", tier=TIER1_FDA),
        ]
    )
    claim = ClaimInput(
        claim_id="t4",
        claim_text="Clarithromycin increases plasma levels of Simvastatin due to CYP2D6 inhibition.",
        drug_a="Clarithromycin",
        drug_a_id="DB01211",
        drug_b="Simvastatin",
        drug_b_id="DB00641",
    )
    frame = parse_claim_rule(claim, role_kb=kb)
    assert frame.named_target_canonical == "CYP2D6"
    v = verify_compositional_frame(frame, kb, CompositionalConfig.from_preset(kb_tier_name="fda_only"))
    assert v.verdict == VERDICT_INSUFFICIENT
    assert v.accepted is False
    assert v.flagged is False


# ---------------------------------------------------------------------------
# 5. Paralog guard blocks CYP2C9 vs CYP2C19 and CYP3A4 vs CYP3A5
# ---------------------------------------------------------------------------


def test_paralog_guard_blocks_cyp2c9_vs_cyp2c19_composition() -> None:
    kb = UnifiedRoleKB(
        [
            _pk_fact("DB00196", "Fluconazole", "inhibitor", "CYP2C9", tier=TIER1_FDA),
            _pk_fact("DB00338", "Omeprazole", "substrate", "CYP2C19", tier=TIER1_FDA),
            _pk_fact("DB00001", "DrugX", "inhibitor", "CYP3A4", tier=TIER1_FDA),
            _pk_fact("DB00002", "DrugY", "substrate", "CYP3A5", tier=TIER1_FDA),
        ]
    )
    f1 = ParsedClaimFrame(
        claim_id="t5a",
        parser_mode="rule",
        frame_kind="pair_pk",
        polarity="affirmed",
        modality="hedged",
        perp_drug_id="DB00196",
        perp_drug_name="Fluconazole",
        victim_drug_id="DB00338",
        victim_drug_name="Omeprazole",
        effect_direction="increases",
    )
    v1 = verify_compositional_frame(f1, kb, CompositionalConfig.from_preset(kb_tier_name="fda_only"))
    assert v1.verdict == VERDICT_INSUFFICIENT
    assert v1.accepted is False

    f2 = ParsedClaimFrame(
        claim_id="t5b",
        parser_mode="rule",
        frame_kind="pair_pk",
        polarity="affirmed",
        modality="hedged",
        perp_drug_id="DB00001",
        perp_drug_name="DrugX",
        victim_drug_id="DB00002",
        victim_drug_name="DrugY",
        effect_direction="increases",
    )
    v2 = verify_compositional_frame(f2, kb, CompositionalConfig.from_preset(kb_tier_name="fda_only"))
    assert v2.verdict == VERDICT_INSUFFICIENT
    assert v2.accepted is False


# ---------------------------------------------------------------------------
# 6. Weakest-modality propagation (in_vitro_only / hedged vs asserted)
# ---------------------------------------------------------------------------


def test_weakest_modality_propagation() -> None:
    kb = UnifiedRoleKB(
        [
            _pk_fact(
                "DB10001",
                "DrugInVitro",
                "inhibitor",
                "CYP2D6",
                tier=TIER2_FLOCKHART,
                potency="",
                evidence_grade="in_vitro_only",
                modality="hedged",
            ),
            _pk_fact("DB10002", "DrugSub", "substrate", "CYP2D6", tier=TIER1_FDA, potency="sensitive"),
        ]
    )
    f_asserted = ParsedClaimFrame(
        claim_id="t6_asserted",
        parser_mode="rule",
        frame_kind="pair_pk",
        polarity="affirmed",
        modality="asserted",
        perp_drug_id="DB10001",
        perp_drug_name="DrugInVitro",
        victim_drug_id="DB10002",
        victim_drug_name="DrugSub",
        effect_direction="increases",
    )
    f_hedged = ParsedClaimFrame(
        claim_id="t6_hedged",
        parser_mode="rule",
        frame_kind="pair_pk",
        polarity="affirmed",
        modality="hedged",
        perp_drug_id="DB10001",
        perp_drug_name="DrugInVitro",
        victim_drug_id="DB10002",
        victim_drug_name="DrugSub",
        effect_direction="increases",
    )

    cfg_weakest = CompositionalConfig.from_preset(kb_tier_name="fda_flockhart", modality_mode=MODALITY_WEAKEST)
    v_ass = verify_compositional_frame(f_asserted, kb, cfg_weakest)
    assert v_ass.verdict == VERDICT_INSUFFICIENT
    assert v_ass.accepted is False
    assert v_ass.weakest_modality_blocked is True
    assert FLAG_WEAKEST_MODALITY_BLOCKED in v_ass.flags

    v_hdg = verify_compositional_frame(f_hedged, kb, cfg_weakest)
    assert v_hdg.verdict == VERDICT_COMPOSED_SUPPORT
    assert v_hdg.accepted is True
    assert v_hdg.chain_modality == "hedged"

    # Under clinical_only, in_vitro_only rows are excluded even for hedged claims.
    cfg_clin = CompositionalConfig.from_preset(kb_tier_name="fda_flockhart", modality_mode=MODALITY_CLINICAL_ONLY)
    v_clin = verify_compositional_frame(f_hedged, kb, cfg_clin)
    assert v_clin.verdict == VERDICT_INSUFFICIENT

    # Under unconstrained, asserted claim is accepted (ablation check).
    cfg_unc = CompositionalConfig.from_preset(kb_tier_name="fda_flockhart", modality_mode=MODALITY_UNCONSTRAINED)
    v_unc = verify_compositional_frame(f_asserted, kb, cfg_unc)
    assert v_unc.verdict == VERDICT_COMPOSED_SUPPORT


# ---------------------------------------------------------------------------
# 7. Dual-direction ambiguity guard
# ---------------------------------------------------------------------------


def test_dual_direction_ambiguity_guard() -> None:
    kb = UnifiedRoleKB(
        [
            _pk_fact("DB00503", "Ritonavir", "inhibitor", "CYP3A4", tier=TIER1_FDA, potency="strong"),
            _pk_fact("DB00503", "Ritonavir", "inducer", "CYP3A4", tier=TIER2_FLOCKHART, potency="moderate"),
            _pk_fact("DB00641", "Simvastatin", "substrate", "CYP3A4", tier=TIER1_FDA, potency="sensitive"),
        ]
    )
    frame = ParsedClaimFrame(
        claim_id="t7",
        parser_mode="rule",
        frame_kind="pair_pk",
        polarity="affirmed",
        modality="hedged",
        perp_drug_id="DB00503",
        perp_drug_name="Ritonavir",
        victim_drug_id="DB00641",
        victim_drug_name="Simvastatin",
        effect_direction="increases",
    )
    cfg = CompositionalConfig.from_preset(kb_tier_name="fda_flockhart")
    v = verify_compositional_frame(frame, kb, cfg)
    assert v.verdict == VERDICT_INSUFFICIENT
    assert v.accepted is False
    assert v.flagged is False
    assert v.dual_direction_ambiguous is True
    assert FLAG_AMBIGUOUS_DUAL_DIRECTION in v.flags


# ---------------------------------------------------------------------------
# 8. Composed conflict modes (flag_only vs contradicted vs clinical_only)
# ---------------------------------------------------------------------------


def test_composed_conflict_modes() -> None:
    kb = UnifiedRoleKB(
        [
            _pk_fact("DB01045", "Rifampin", "inducer", "CYP3A4", tier=TIER1_FDA, potency="strong"),
            _pk_fact("DB00641", "Simvastatin", "substrate", "CYP3A4", tier=TIER1_FDA, potency="sensitive"),
            _pk_fact("DB20001", "CatInducer", "inducer", "CYP2C9", tier=TIER4A_DRUGBANK_CAT, potency="", evidence_grade="curated_database"),
            _pk_fact("DB20002", "CatSub", "substrate", "CYP2C9", tier=TIER4A_DRUGBANK_CAT, potency="", evidence_grade="curated_database"),
        ]
    )
    # Claim falsely asserts Rifampin INCREASES Simvastatin (opposite of clinical induction)
    f_clin = ParsedClaimFrame(
        claim_id="t8_clin",
        parser_mode="rule",
        frame_kind="pair_pk",
        polarity="affirmed",
        modality="asserted",
        perp_drug_id="DB01045",
        perp_drug_name="Rifampin",
        victim_drug_id="DB00641",
        victim_drug_name="Simvastatin",
        effect_direction="increases",
    )
    v_flag = verify_compositional_frame(
        f_clin, kb, CompositionalConfig.from_preset(kb_tier_name="fda_only", conflict_mode=CONFLICT_FLAG_ONLY)
    )
    assert v_flag.verdict == VERDICT_COMPOSED_CONFLICT
    assert v_flag.accepted is False
    assert v_flag.flagged is False
    assert FLAG_COMPOSED_CONFLICT in v_flag.flags

    v_con = verify_compositional_frame(
        f_clin, kb, CompositionalConfig.from_preset(kb_tier_name="fda_only", conflict_mode=CONFLICT_AS_CONTRADICTED)
    )
    assert v_con.verdict == VERDICT_COMPOSED_CONFLICT
    assert v_con.accepted is False
    assert v_con.flagged is True

    v_clin_only_hit = verify_compositional_frame(
        f_clin, kb, CompositionalConfig.from_preset(kb_tier_name="curated_structured_all", conflict_mode=CONFLICT_CLINICAL_ONLY)
    )
    assert v_clin_only_hit.verdict == VERDICT_COMPOSED_CONFLICT
    assert v_clin_only_hit.flagged is True

    # Non-clinical Tier 4a conflict should NOT be promoted to flagged under clinical_conflict_only
    f_cat = ParsedClaimFrame(
        claim_id="t8_cat",
        parser_mode="rule",
        frame_kind="pair_pk",
        polarity="affirmed",
        modality="asserted",
        perp_drug_id="DB20001",
        perp_drug_name="CatInducer",
        victim_drug_id="DB20002",
        victim_drug_name="CatSub",
        effect_direction="increases",
    )
    v_clin_only_no = verify_compositional_frame(
        f_cat, kb, CompositionalConfig.from_preset(kb_tier_name="curated_structured_all", conflict_mode=CONFLICT_CLINICAL_ONLY)
    )
    assert v_clin_only_no.verdict == VERDICT_COMPOSED_CONFLICT
    assert v_clin_only_no.flagged is False


# ---------------------------------------------------------------------------
# 9. ChEMBL PD shared-target composition & PK target exclusion
# ---------------------------------------------------------------------------


def test_chembl_pd_shared_target_and_pk_exclusion() -> None:
    kb = UnifiedRoleKB(
        [
            # Therapeutic PD CYP (CYP19A1 aromatase) MUST be preserved in Rule C3!
            _pd_fact("DB01006", "Letrozole", "inhibitor", "pd_neg", "CHEMBL1978", target_symbol="CYP19A1", target_name="cytochrome p450 19a1"),
            _pd_fact("DB01217", "Anastrozole", "inhibitor", "pd_neg", "CHEMBL1978", target_symbol="CYP19A1", target_name="cytochrome p450 19a1"),
            # Opposite-polarity pair on Beta-2 adrenergic receptor
            _pd_fact("DB01001", "Salbutamol", "agonist", "pd_pos", "CHEMBL210", target_symbol="ADRB2", target_name="beta-2 adrenergic receptor"),
            _pd_fact("DB00571", "Propranolol", "antagonist", "pd_neg", "CHEMBL210", target_symbol="ADRB2", target_name="beta-2 adrenergic receptor"),
            # Drug-metabolizing PK targets in ChEMBL MUST be excluded from Rule C3!
            _pd_fact("DB01211", "Clarithromycin", "inhibitor", "pd_neg", "CHEMBL340", target_symbol="CYP3A4", target_name="cytochrome p450 3a4"),
            _pd_fact("DB00661", "Verapamil", "inhibitor", "pd_neg", "CHEMBL340", target_symbol="CYP3A4", target_name="cytochrome p450 3a4"),
            _pd_fact("DB01211", "Clarithromycin", "inhibitor", "pd_neg", "CHEMBL4302", target_symbol="ABCB1", target_name="p-glycoprotein 1"),
            _pd_fact("DB00661", "Verapamil", "inhibitor", "pd_neg", "CHEMBL4302", target_symbol="ABCB1", target_name="p-glycoprotein 1"),
        ]
    )
    cfg_pd = CompositionalConfig.from_preset(
        kb_tier_name="fda_flockhart_chembl",
        rule_family=RULE_FAMILY_PK_PLUS_PD,
        conflict_mode=CONFLICT_AS_CONTRADICTED,
    )
    cfg_pk_only = CompositionalConfig.from_preset(
        kb_tier_name="fda_flockhart_chembl",
        rule_family=RULE_FAMILY_PK_ONLY,
    )

    # Same-polarity (pd_neg, pd_neg) on CYP19A1 supports additive_overlapping and generic_pd
    f_add = ParsedClaimFrame(
        claim_id="t9_add",
        parser_mode="rule",
        frame_kind="pair_pd",
        polarity="affirmed",
        modality="asserted",
        perp_drug_id="DB01006",
        perp_drug_name="Letrozole",
        victim_drug_id="DB01217",
        victim_drug_name="Anastrozole",
        pd_relation_kind="additive_overlapping",
    )
    v_add = verify_compositional_frame(f_add, kb, cfg_pd, claim_text="Letrozole and Anastrozole have additive inhibitory effects.")
    assert v_add.verdict == VERDICT_COMPOSED_SUPPORT
    assert v_add.rule_id == RULE_C3_PD_SHARED
    assert "CHEMBL1978" in v_add.shared_target

    # Strict supra-additive synergy is NOT licensed by same-polarity shared target
    v_sup = verify_compositional_frame(f_add, kb, cfg_pd, claim_text="Letrozole and Anastrozole produce supra-additive synergy.")
    assert v_sup.verdict == VERDICT_INSUFFICIENT

    # pk_only disables Rule C3 cleanly
    v_pk_only = verify_compositional_frame(f_add, kb, cfg_pk_only)
    assert v_pk_only.verdict == VERDICT_INSUFFICIENT

    # Opposite-polarity (pd_pos, pd_neg) supports antagonistic_counteractive and flags additive_overlapping
    f_ant = ParsedClaimFrame(
        claim_id="t9_ant",
        parser_mode="rule",
        frame_kind="pair_pd",
        polarity="affirmed",
        modality="asserted",
        perp_drug_id="DB01001",
        perp_drug_name="Salbutamol",
        victim_drug_id="DB00571",
        victim_drug_name="Propranolol",
        pd_relation_kind="antagonistic_counteractive",
    )
    v_ant = verify_compositional_frame(f_ant, kb, cfg_pd)
    assert v_ant.verdict == VERDICT_COMPOSED_SUPPORT
    assert v_ant.rule_id == RULE_C3_PD_SHARED

    f_ant_bad = ParsedClaimFrame(
        claim_id="t9_ant_bad",
        parser_mode="rule",
        frame_kind="pair_pd",
        polarity="affirmed",
        modality="asserted",
        perp_drug_id="DB01001",
        perp_drug_name="Salbutamol",
        victim_drug_id="DB00571",
        victim_drug_name="Propranolol",
        pd_relation_kind="additive_overlapping",
    )
    v_ant_bad = verify_compositional_frame(f_ant_bad, kb, cfg_pd)
    assert v_ant_bad.verdict == VERDICT_COMPOSED_CONFLICT
    assert v_ant_bad.flagged is True

    # Shared PK enzymes/transporters (CYP3A4, ABCB1) in ChEMBL MUST be excluded from Rule C3
    f_pk_leak = ParsedClaimFrame(
        claim_id="t9_pk_leak",
        parser_mode="rule",
        frame_kind="pair_pd",
        polarity="affirmed",
        modality="asserted",
        perp_drug_id="DB01211",
        perp_drug_name="Clarithromycin",
        victim_drug_id="DB00661",
        victim_drug_name="Verapamil",
        pd_relation_kind="additive_overlapping",
    )
    v_pk_leak = verify_compositional_frame(f_pk_leak, kb, cfg_pd)
    assert v_pk_leak.verdict == VERDICT_INSUFFICIENT


# ---------------------------------------------------------------------------
# 10. Negated pair claim never receives COMPOSED_SUPPORT
# ---------------------------------------------------------------------------


def test_negated_pair_claim_never_composed_supported() -> None:
    kb = UnifiedRoleKB(
        [
            _pk_fact("DB01211", "Clarithromycin", "inhibitor", "CYP3A4", tier=TIER1_FDA, potency="strong"),
            _pk_fact("DB00641", "Simvastatin", "substrate", "CYP3A4", tier=TIER1_FDA, potency="sensitive"),
        ]
    )
    claim = ClaimInput(
        claim_id="t10",
        claim_text="Clarithromycin has no pharmacokinetic interaction with Simvastatin.",
        drug_a="Clarithromycin",
        drug_a_id="DB01211",
        drug_b="Simvastatin",
        drug_b_id="DB00641",
    )
    frame = parse_claim_rule(claim, role_kb=kb)
    assert frame.polarity == "negated"
    v = verify_compositional_frame(frame, kb, CompositionalConfig.from_preset(kb_tier_name="fda_only"))
    assert v.verdict == VERDICT_INSUFFICIENT
    assert v.accepted is False
    assert v.flagged is False


# ---------------------------------------------------------------------------
# 11. Tier 4c Leave-Pair-Out prevents circular composition
# ---------------------------------------------------------------------------


def test_tier4c_leave_pair_out_prevents_circular_composition() -> None:
    # Only same-pair (DB_A, DB_B) Tier 4c witnesses exist -> MUST be blocked!
    same_pair = ("DB90001", "DB90002")
    kb_circular = UnifiedRoleKB(
        [
            _pk_fact(
                "DB90001",
                "DrugA",
                "inhibitor",
                "CYP3A4",
                tier=TIER4C_DDINTER_LABEL,
                evidence_grade="text_extracted",
                modality="asserted",
                source_pair_ids=same_pair,
                n_distinct_partners=2,
            ),
            _pk_fact(
                "DB90002",
                "DrugB",
                "substrate",
                "CYP3A4",
                tier=TIER4C_DDINTER_LABEL,
                evidence_grade="text_extracted",
                modality="asserted",
                source_pair_ids=same_pair,
                n_distinct_partners=2,
            ),
        ]
    )
    frame = ParsedClaimFrame(
        claim_id="t11",
        parser_mode="rule",
        frame_kind="pair_pk",
        polarity="affirmed",
        modality="asserted",
        perp_drug_id="DB90001",
        perp_drug_name="DrugA",
        victim_drug_id="DB90002",
        victim_drug_name="DrugB",
        effect_direction="increases",
    )
    cfg = CompositionalConfig.from_preset(kb_tier_name="full_kb_plus_ddinter_4c")
    v_circ = verify_compositional_frame(frame, kb_circular, cfg)
    assert v_circ.verdict == VERDICT_INSUFFICIENT
    assert v_circ.accepted is False

    # Now add genuinely cross-pair witnesses (A, X) and (B, Y) -> MUST compose cleanly!
    kb_cross = UnifiedRoleKB(
        list(kb_circular.facts)
        + [
            _pk_fact(
                "DB90001",
                "DrugA",
                "inhibitor",
                "CYP3A4",
                tier=TIER4C_DDINTER_LABEL,
                evidence_grade="text_extracted",
                modality="asserted",
                provenance_id="ddinter:A_X:inhibitor:CYP3A4",
                source_pair_ids=("DB90001", "DB90098"),
                n_distinct_partners=2,
            ),
            _pk_fact(
                "DB90002",
                "DrugB",
                "substrate",
                "CYP3A4",
                tier=TIER4C_DDINTER_LABEL,
                evidence_grade="text_extracted",
                modality="asserted",
                provenance_id="ddinter:B_Y:substrate:CYP3A4",
                source_pair_ids=("DB90002", "DB90099"),
                n_distinct_partners=2,
            ),
        ]
    )
    v_cross = verify_compositional_frame(frame, kb_cross, cfg)
    assert v_cross.verdict == VERDICT_COMPOSED_SUPPORT
    assert v_cross.accepted is True
    assert v_cross.premise_1 is not None and v_cross.premise_1.source_pair_ids == ("DB90001", "DB90098")
    assert v_cross.premise_2 is not None and v_cross.premise_2.source_pair_ids == ("DB90002", "DB90099")


# ---------------------------------------------------------------------------
# 12. Perpetrator clinical/ranked grade gate & coadministration victim grammar
# ---------------------------------------------------------------------------


def test_perpetrator_grade_gate_and_coadministration_victim_grammar() -> None:
    kb = UnifiedRoleKB(
        [
            # Unranked DrugBank category inhibitor (strength unknown)
            _pk_fact(
                "DB00398",
                "Sorafenib",
                "inhibitor",
                "CYP3A4",
                tier=TIER4A_DRUGBANK_CAT,
                potency="",
                evidence_grade="curated_database",
            ),
            # Clinical FDA inhibitor + DrugBank substrate
            _pk_fact(
                "DB00822",
                "Disulfiram",
                "inhibitor",
                "CYP2C9",
                tier=TIER1_FDA,
                potency="weak",
                evidence_grade="clinical",
            ),
            _pk_fact(
                "DB01320",
                "Fosphenytoin",
                "substrate",
                "CYP2C9",
                tier=TIER4A_DRUGBANK_CAT,
                potency="",
                evidence_grade="curated_database",
            ),
            _pk_fact(
                "DB00683",
                "Midazolam",
                "substrate",
                "CYP3A4",
                tier=TIER1_FDA,
                potency="sensitive",
                evidence_grade="clinical",
            ),
        ]
    )
    # Unranked Tier 4a perpetrator is blocked under ranked/clinical perpetrator gates
    f_unranked = ParsedClaimFrame(
        claim_id="t12_unranked",
        parser_mode="rule",
        frame_kind="pair_pk",
        polarity="affirmed",
        modality="hedged",
        perp_drug_id="DB00398",
        perp_drug_name="Sorafenib",
        victim_drug_id="DB00683",
        victim_drug_name="Midazolam",
        effect_direction="increases",
    )
    cfg_ranked = CompositionalConfig.from_preset(
        kb_tier_name="curated_structured_all",
        modality_mode=MODALITY_WEAKEST_RANKED_PERP,
    )
    cfg_clin_perp = CompositionalConfig.from_preset(
        kb_tier_name="curated_structured_all",
        modality_mode=MODALITY_CLINICAL_PERP,
    )
    assert verify_compositional_frame(f_unranked, kb, cfg_ranked).verdict == VERDICT_INSUFFICIENT
    assert verify_compositional_frame(f_unranked, kb, cfg_clin_perp).verdict == VERDICT_INSUFFICIENT

    # Clinical perpetrator + Tier 4a substrate STILL composes cleanly under both gates!
    c_coad = ClaimInput(
        claim_id="t12_coad",
        claim_text="Co-administration of Fosphenytoin and Disulfiram increases the risk of toxicity of Fosphenytoin.",
        drug_a="Fosphenytoin",
        drug_a_id="DB01320",
        drug_b="Disulfiram",
        drug_b_id="DB00822",
    )
    f_coad = parse_claim_rule(c_coad, role_kb=kb)
    assert f_coad.perp_drug_id == "DB00822"
    assert f_coad.victim_drug_id == "DB01320"
    v_ok = verify_compositional_frame(f_coad, kb, cfg_ranked, claim_text=c_coad.claim_text)
    assert v_ok.verdict == VERDICT_COMPOSED_SUPPORT
    assert v_ok.accepted is True
    assert v_ok.shared_target == "CYP2C9"


# ---------------------------------------------------------------------------
# 13-18. Sub-Phase 4B+ Unit Tests (C3_PD_AXIS, C4 Reversal, alters, Potency Dominance)
# ---------------------------------------------------------------------------


def _pd_axis_fact(
    drugbank_id: str,
    drug_name: str,
    axis_id: str,
    polarity: str = "pos",
    strength: str = "primary",
    modality: str = "asserted",
    text: str = "",
) -> PDAxisFact:
    prov = f"primekg_df:{drugbank_id}:cat:{axis_id}"
    return PDAxisFact(
        fact_id=make_fact_id(TIER4A_DRUGBANK_PD_AXIS, drugbank_id, f"axis_{polarity}", axis_id, strength, prov),
        drugbank_id=drugbank_id,
        drug_name=drug_name,
        axis_id=axis_id,
        axis_polarity=polarity,
        strength=strength,
        modality=modality,
        source_tier=TIER4A_DRUGBANK_PD_AXIS,
        provenance_id=prov,
        provenance_text=text or f"{axis_id} ({polarity})",
    )


def test_c3_pd_axis_convergent_same_polarity_and_alignment_guard() -> None:
    pk_kb = UnifiedRoleKB([])
    axis_kb = ClinicalPDAxisKB(
        [
            _pd_axis_fact("DB01120", "Gliclazide", AXIS_HYPOGLYCEMIA, "pos", "primary", text="Blood Glucose Lowering Agents"),
            _pd_axis_fact("DB09265", "Lixisenatide", AXIS_HYPOGLYCEMIA, "pos", "primary", text="Blood Glucose Lowering Agents"),
            _pd_axis_fact("DB30001", "SedativeA", AXIS_CNS_DEPRESSION, "pos", "primary", text="Central Nervous System Depressants"),
            _pd_axis_fact("DB30002", "SedativeB", AXIS_CNS_DEPRESSION, "pos", "primary", text="Central Nervous System Depressants"),
        ]
    )
    cfg = CompositionalConfig.from_preset(
        kb_tier_name="curated_structured_all",
        rule_family=RULE_FAMILY_PK_PLUS_PD_AXIS,
    )

    # Named clinical endpoint ("hypoglycemia") matches HYPOGLYCEMIA even if parser tagged pair_pk
    c_hyp = ClaimInput(
        claim_id="t13_hyp",
        claim_text="Gliclazide may potentially increase the risk of hypoglycemia when used concomitantly with Lixisenatide.",
        drug_a="Gliclazide",
        drug_a_id="DB01120",
        drug_b="Lixisenatide",
        drug_b_id="DB09265",
    )
    f_hyp = parse_claim_rule(c_hyp, role_kb=pk_kb)
    v_hyp = verify_compositional_frame(f_hyp, pk_kb, cfg, claim_text=c_hyp.claim_text, pd_axis_kb=axis_kb)
    assert v_hyp.verdict == VERDICT_COMPOSED_SUPPORT
    assert v_hyp.rule_id == RULE_C3_PD_AXIS
    assert v_hyp.shared_target == AXIS_HYPOGLYCEMIA
    assert v_hyp.accepted is True

    # Generic PD interaction supported by primary shared axis
    f_gen = ParsedClaimFrame(
        claim_id="t13_gen",
        parser_mode="neural",
        frame_kind="pair_pd",
        polarity="affirmed",
        modality="asserted",
        perp_drug_id="DB01120",
        perp_drug_name="Gliclazide",
        victim_drug_id="DB09265",
        victim_drug_name="Lixisenatide",
        pd_relation_kind="generic_pd",
    )
    v_gen = verify_compositional_frame(
        f_gen,
        pk_kb,
        cfg,
        claim_text="Gliclazide exhibits a pharmacodynamic interaction with Lixisenatide.",
        pd_axis_kb=axis_kb,
    )
    assert v_gen.verdict == VERDICT_COMPOSED_SUPPORT
    assert v_gen.rule_id == RULE_C3_PD_AXIS

    # Axis alignment guard: two CNS depressants MUST NOT support a bleeding claim!
    f_mismatch = ParsedClaimFrame(
        claim_id="t13_mis",
        parser_mode="rule",
        frame_kind="pair_pk",
        polarity="affirmed",
        modality="hedged",
        perp_drug_id="DB30001",
        perp_drug_name="SedativeA",
        victim_drug_id="DB30002",
        victim_drug_name="SedativeB",
        effect_direction="increases",
    )
    v_mis = verify_compositional_frame(
        f_mismatch,
        pk_kb,
        cfg,
        claim_text="SedativeA and SedativeB increase the risk of bleeding.",
        pd_axis_kb=axis_kb,
    )
    assert v_mis.verdict == VERDICT_INSUFFICIENT


def test_c3_pd_axis_opposite_polarity_cardiovascular_antagonism() -> None:
    pk_kb = UnifiedRoleKB([])
    axis_kb = ClinicalPDAxisKB(
        [
            _pd_axis_fact("DB00277", "Theophylline", AXIS_CARDIOVASCULAR_HR, "pos", "primary", text="Xanthine derivatives"),
            _pd_axis_fact("DB04861", "Nebivolol", AXIS_CARDIOVASCULAR_HR, "neg", "primary", text="Adrenergic beta-Antagonists"),
        ]
    )
    cfg = CompositionalConfig.from_preset(
        kb_tier_name="curated_structured_all",
        rule_family=RULE_FAMILY_PK_PLUS_PD_AXIS,
        conflict_mode=CONFLICT_AS_CONTRADICTED,
    )
    f_ant = ParsedClaimFrame(
        claim_id="t14_ant",
        parser_mode="neural",
        frame_kind="pair_pd",
        polarity="affirmed",
        modality="hedged",
        perp_drug_id="DB00277",
        perp_drug_name="Theophylline",
        victim_drug_id="DB04861",
        victim_drug_name="Nebivolol",
        pd_relation_kind="antagonistic_counteractive",
    )
    v_ant = verify_compositional_frame(
        f_ant,
        pk_kb,
        cfg,
        claim_text="Theophylline possibly leads to counteractive effects on heart rate and blood pressure regulation when co-administered with Nebivolol.",
        pd_axis_kb=axis_kb,
    )
    assert v_ant.verdict == VERDICT_COMPOSED_SUPPORT
    assert v_ant.rule_id == RULE_C3_PD_AXIS
    assert v_ant.shared_target == AXIS_CARDIOVASCULAR_HR

    # Claiming additive heart-rate increase conflicts with primary opposite axis
    f_bad = ParsedClaimFrame(
        claim_id="t14_bad",
        parser_mode="neural",
        frame_kind="pair_pd",
        polarity="affirmed",
        modality="asserted",
        perp_drug_id="DB00277",
        perp_drug_name="Theophylline",
        victim_drug_id="DB04861",
        victim_drug_name="Nebivolol",
        pd_relation_kind="additive_overlapping",
    )
    v_bad = verify_compositional_frame(
        f_bad,
        pk_kb,
        cfg,
        claim_text="Theophylline and Nebivolol have additive heart rate effects.",
        pd_axis_kb=axis_kb,
    )
    assert v_bad.verdict == VERDICT_COMPOSED_CONFLICT
    assert v_bad.flagged is True


def test_c3_pd_axis_weakest_modality_potential_qtc() -> None:
    pk_kb = UnifiedRoleKB([])
    axis_kb = ClinicalPDAxisKB(
        [
            _pd_axis_fact("DB40001", "DrugQT1", AXIS_QTC_PROLONGATION, "pos", "primary", modality="asserted"),
            _pd_axis_fact("DB40002", "DrugQT2", AXIS_QTC_PROLONGATION, "pos", "secondary_side_effect", modality="hedged", text="Potential QTc-Prolonging Agents"),
        ]
    )
    cfg = CompositionalConfig.from_preset(
        kb_tier_name="curated_structured_all",
        rule_family=RULE_FAMILY_PK_PLUS_PD_AXIS,
        modality_mode=MODALITY_WEAKEST_RANKED_PERP,
    )
    f_ass = ParsedClaimFrame(
        claim_id="t15_ass",
        parser_mode="neural",
        frame_kind="pair_pd",
        polarity="affirmed",
        modality="asserted",
        perp_drug_id="DB40001",
        perp_drug_name="DrugQT1",
        victim_drug_id="DB40002",
        victim_drug_name="DrugQT2",
        pd_relation_kind="additive_overlapping",
    )
    v_ass = verify_compositional_frame(
        f_ass, pk_kb, cfg, claim_text="DrugQT1 and DrugQT2 cause additive QTc prolongation.", pd_axis_kb=axis_kb
    )
    assert v_ass.verdict == VERDICT_INSUFFICIENT
    assert v_ass.weakest_modality_blocked is True

    f_hdg = ParsedClaimFrame(
        claim_id="t15_hdg",
        parser_mode="neural",
        frame_kind="pair_pd",
        polarity="affirmed",
        modality="hedged",
        perp_drug_id="DB40001",
        perp_drug_name="DrugQT1",
        victim_drug_id="DB40002",
        victim_drug_name="DrugQT2",
        pd_relation_kind="additive_overlapping",
    )
    v_hdg = verify_compositional_frame(
        f_hdg, pk_kb, cfg, claim_text="DrugQT1 and DrugQT2 may increase QTc prolongation risk.", pd_axis_kb=axis_kb
    )
    assert v_hdg.verdict == VERDICT_COMPOSED_SUPPORT
    assert v_hdg.chain_modality == "hedged"


def test_c4_perp_victim_reversal_asymmetric_and_reciprocity_guard() -> None:
    # Strictly asymmetric KB: Lumefantrine inhibits CYP2D6 (not substrate); Debrisoquine is CYP2D6 substrate (not inhibitor)
    kb_asym = UnifiedRoleKB(
        [
            _pk_fact("DB06708", "Lumefantrine", "inhibitor", "CYP2D6", tier=TIER4A_DRUGBANK_CAT, potency="", evidence_grade="curated_database"),
            _pk_fact("DB04840", "Debrisoquine", "substrate", "CYP2D6", tier=TIER2_FLOCKHART, potency="major_evidence", evidence_grade="clinical"),
        ]
    )
    f_rev = ParsedClaimFrame(
        claim_id="t16_rev",
        parser_mode="hybrid",
        frame_kind="pair_pk",
        polarity="affirmed",
        modality="hedged",
        perp_drug_id="DB04840",
        perp_drug_name="Debrisoquine",
        victim_drug_id="DB06708",
        victim_drug_name="Lumefantrine",
        effect_direction="increases",
        named_target_canonical="CYP2D6",
    )
    cfg_c4 = CompositionalConfig.from_preset(
        kb_tier_name="curated_structured_all",
        rule_family=RULE_FAMILY_PK_PLUS_PD_AXIS_C4,
        modality_mode=MODALITY_WEAKEST_RANKED_PERP,
        conflict_mode=CONFLICT_AS_CONTRADICTED,
    )
    v_rev = verify_compositional_frame(f_rev, kb_asym, cfg_c4)
    assert v_rev.verdict == VERDICT_COMPOSED_CONFLICT
    assert v_rev.flagged is True
    assert v_rev.rule_id == RULE_C4_PERP_VICTIM_REVERSAL
    assert FLAG_COMPOSED_ROLE_REVERSAL in v_rev.flags

    # Open-world reciprocity guard: if Lumefantrine were ALSO a CYP2D6 substrate in Tier 4c, C4 MUST NOT fire!
    kb_recip = UnifiedRoleKB(
        list(kb_asym.facts)
        + [
            _pk_fact(
                "DB06708",
                "Lumefantrine",
                "substrate",
                "CYP2D6",
                tier=TIER4C_DDINTER_LABEL,
                evidence_grade="text_extracted",
                source_pair_ids=("DB06708", "DB99999"),
            )
        ]
    )
    v_recip = verify_compositional_frame(f_rev, kb_recip, cfg_c4)
    assert v_recip.verdict == VERDICT_INSUFFICIENT
    assert v_recip.flagged is False


def test_directionless_pk_alters_and_conditional_tautology_guard() -> None:
    kb = UnifiedRoleKB(
        [
            _pk_fact("DB01320", "Fosphenytoin", "inducer", "CYP3A", tier=TIER1_FDA, potency="strong"),
            _pk_fact("DB01023", "Felodipine", "substrate", "CYP3A4", tier=TIER1_FDA, potency="sensitive"),
        ]
    )
    cfg = CompositionalConfig.from_preset(
        kb_tier_name="curated_structured_all",
        modality_mode=MODALITY_WEAKEST_RANKED_PERP,
        enable_directionless_pk=True,
    )
    c_alt = ClaimInput(
        claim_id="t17_alt",
        claim_text="Fosphenytoin may alter the pharmacokinetics of Felodipine.",
        drug_a="Felodipine",
        drug_a_id="DB01023",
        drug_b="Fosphenytoin",
        drug_b_id="DB01320",
    )
    f_alt = parse_claim_rule(c_alt, role_kb=kb)
    assert f_alt.effect_direction == "alters"
    v_alt = verify_compositional_frame(f_alt, kb, cfg, claim_text=c_alt.claim_text)
    assert v_alt.verdict == VERDICT_COMPOSED_SUPPORT
    assert v_alt.rule_id == RULE_C2_PK_IND

    # Conditional "if ..." tautology MUST be blocked!
    c_cond = ClaimInput(
        claim_id="t17_cond",
        claim_text="Fosphenytoin can modify the pharmacokinetics of Felodipine if Fosphenytoin induces or inhibits enzymes.",
        drug_a="Felodipine",
        drug_a_id="DB01023",
        drug_b="Fosphenytoin",
        drug_b_id="DB01320",
    )
    f_cond = parse_claim_rule(c_cond, role_kb=kb)
    v_cond = verify_compositional_frame(f_cond, kb, cfg, claim_text=c_cond.claim_text)
    assert v_cond.verdict == VERDICT_INSUFFICIENT


def test_clinical_potency_dominance_strong_over_weak() -> None:
    # Strong clinical inhibitor vs weak inducer -> resolves to increases when enabled
    kb_dom = UnifiedRoleKB(
        [
            _pk_fact("DB00503", "Ritonavir", "inhibitor", "CYP3A4", tier=TIER1_FDA, potency="strong", evidence_grade="clinical"),
            _pk_fact("DB00503", "Ritonavir", "inducer", "CYP3A4", tier=TIER2_FLOCKHART, potency="weak", evidence_grade="clinical"),
            _pk_fact("DB00321", "Amitriptyline", "substrate", "CYP3A4", tier=TIER4A_DRUGBANK_CAT, potency="", evidence_grade="curated_database"),
        ]
    )
    frame = ParsedClaimFrame(
        claim_id="t18_dom",
        parser_mode="rule",
        frame_kind="pair_pk",
        polarity="affirmed",
        modality="asserted",
        perp_drug_id="DB00503",
        perp_drug_name="Ritonavir",
        victim_drug_id="DB00321",
        victim_drug_name="Amitriptyline",
        effect_direction="increases",
    )
    cfg_no_dom = CompositionalConfig.from_preset(
        kb_tier_name="curated_structured_all",
        modality_mode=MODALITY_WEAKEST_RANKED_PERP,
        enable_potency_dominance=False,
    )
    cfg_dom = CompositionalConfig.from_preset(
        kb_tier_name="curated_structured_all",
        modality_mode=MODALITY_WEAKEST_RANKED_PERP,
        enable_potency_dominance=True,
    )
    assert verify_compositional_frame(frame, kb_dom, cfg_no_dom).dual_direction_ambiguous is True
    v_dom = verify_compositional_frame(frame, kb_dom, cfg_dom)
    assert v_dom.verdict == VERDICT_COMPOSED_SUPPORT
    assert FLAG_COMPOSED_POTENCY_DOMINANT in v_dom.flags

    # Balanced strong vs moderate clinical -> MUST stay ambiguous even with potency_dominance=True!
    kb_bal = UnifiedRoleKB(
        [
            _pk_fact("DB00503", "Ritonavir", "inhibitor", "CYP3A4", tier=TIER1_FDA, potency="strong", evidence_grade="clinical"),
            _pk_fact("DB00503", "Ritonavir", "inducer", "CYP3A4", tier=TIER2_FLOCKHART, potency="moderate", evidence_grade="clinical"),
            _pk_fact("DB00321", "Amitriptyline", "substrate", "CYP3A4", tier=TIER4A_DRUGBANK_CAT, potency="", evidence_grade="curated_database"),
        ]
    )
    v_bal = verify_compositional_frame(frame, kb_bal, cfg_dom)
    assert v_bal.verdict == VERDICT_INSUFFICIENT
    assert v_bal.dual_direction_ambiguous is True
