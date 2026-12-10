"""Offline unit tests for Neuro-Symbolic Role-Consistency Verifier (Phase 4C, Task 6, §10)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from src.v2.claim_parser import ParsedClaimFrame
from src.v2.paths import resolve_path
from src.v2.role_consistency_verifier import (
    POLICY_P1_ABSTAIN_OVERLAY,
    POLICY_P2_SYMBOLIC_OVERRIDE,
    R2_MODE_EXTREME_ONLY,
    R2_MODE_STRICT,
    RULE_R1_PD_POLARITY,
    RULE_R1_PK_POLARITY,
    RULE_R2_CLINICAL_POTENCY,
    RULE_R3A_NON_SUBSTRATE_PERPETRATOR,
    RULE_R3B_DIFFERENT_PRIMARY_CYP,
    RULE_R4_STRUCTURED_SUPPORT,
    VERDICT_CONTRADICTED,
    VERDICT_INSUFFICIENT,
    VERDICT_SUPPORTED,
    RoleConsistencyConfig,
    apply_compositional_overlay,
    apply_neuro_symbolic_stack,
    apply_role_consistency_overlay,
    verify_role_consistency_claim,
)
from src.v2.role_kb import (
    TIER1_FDA,
    TIER2_FLOCKHART,
    TIER3_CHEMBL,
    TIER4A_DRUGBANK_CAT,
    TIER4B_PROFILE_TEXT,
    TIER4C_DDINTER_LABEL,
    RoleFact,
    UnifiedRoleKB,
    load_role_kb,
    make_fact_id,
)


# ---------------------------------------------------------------------------
# Helpers for Compact Synthetic KBs & Frames
# ---------------------------------------------------------------------------


def _pk_fact(
    drugbank_id: str,
    drug_name: str,
    role: str,
    target: str,
    *,
    potency: str = "",
    evidence_grade: str = "clinical",
    modality: str = "asserted",
    source_tier: str = TIER1_FDA,
    target_family: str = "CYP",
    target_specificity: str = "specific",
    prov_id: str = "",
    source_pair_ids: tuple[str, str] = ("", ""),
) -> RoleFact:
    pol = {"inhibitor": "pk_neg", "inducer": "pk_pos", "substrate": "pk_sub"}[role]
    pid = prov_id or f"{source_tier}:{drugbank_id}:{role}:{target}:{potency}:{evidence_grade}"
    return RoleFact(
        fact_id=make_fact_id(source_tier, drugbank_id, role, target, potency, pid),
        drugbank_id=drugbank_id,
        drug_name=drug_name,
        domain="pk",
        role=role,
        polarity_group=pol,
        target_canonical=target,
        target_symbol=target if target_specificity == "specific" else "",
        target_name=target,
        target_family=target_family,
        target_specificity=target_specificity,
        potency=potency,
        evidence_grade=evidence_grade,
        modality=modality,
        source_tier=source_tier,
        provenance_id=pid,
        provenance_text=f"{drug_name} {role} {target} {potency}".strip(),
        char_start=-1,
        char_end=-1,
        source_pair_ids=source_pair_ids,
    )


def _pd_fact(
    drugbank_id: str,
    drug_name: str,
    role: str,
    polarity_group: str,
    target_chembl_id: str,
    target_name: str,
    *,
    target_symbol: str = "",
    source_tier: str = TIER3_CHEMBL,
) -> RoleFact:
    pid = f"{source_tier}:{drugbank_id}:{role}:{target_chembl_id}"
    return RoleFact(
        fact_id=make_fact_id(source_tier, drugbank_id, role, target_chembl_id, "", pid),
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
        source_tier=source_tier,
        provenance_id=pid,
        provenance_text=f"{target_name} {role}",
        char_start=-1,
        char_end=-1,
    )


def _single_frame(
    claim_id: str,
    drug_id: str,
    drug_name: str,
    claimed_role: str,
    target_canonical: str,
    *,
    target_domain: str = "pk",
    target_surface: str = "",
    target_specificity: str = "specific",
    potency: str = "",
    exclusivity: bool = False,
    polarity: str = "affirmed",
    modality: str = "asserted",
) -> ParsedClaimFrame:
    return ParsedClaimFrame(
        claim_id=claim_id,
        parser_mode="hybrid",
        frame_kind="single_drug_role",
        polarity=polarity,
        modality=modality,
        drug_id=drug_id,
        drug_name=drug_name,
        claimed_role=claimed_role,
        target_domain=target_domain,
        target_canonical=target_canonical,
        target_surface=target_surface or target_canonical,
        target_specificity=target_specificity,
        potency=potency,
        exclusivity=exclusivity,
    )


# ---------------------------------------------------------------------------
# 12+ Required Offline Unit Tests (§10)
# ---------------------------------------------------------------------------


def test_r1_pk_polarity_inversion_inhibitor_vs_inducer() -> None:
    """Test 1: Claimed inhibitor when KB lists only inducer (and vice versa) fires R1_PK_POLARITY."""
    kb = UnifiedRoleKB(
        [
            _pk_fact("DB01045", "Rifampin", "inducer", "CYP3A", potency="strong", target_specificity="subfamily"),
            _pk_fact("DB00196", "Fluconazole", "inhibitor", "CYP2C9", potency="moderate"),
        ]
    )
    cfg = RoleConsistencyConfig.from_preset(rule_set="R1_only")

    v1 = verify_role_consistency_claim(
        _single_frame("c1", "DB01045", "Rifampin", "inhibitor", "CYP3A4"),
        kb,
        cfg,
    )
    assert v1.verdict == VERDICT_CONTRADICTED
    assert v1.flagged is True
    assert v1.accepted is False
    assert v1.rule_id == RULE_R1_PK_POLARITY
    assert "tier1_fda" in v1.kb_provenance_ids

    v2 = verify_role_consistency_claim(
        _single_frame("c2", "DB00196", "Fluconazole", "inducer", "CYP2C9"),
        kb,
        cfg,
    )
    assert v2.verdict == VERDICT_CONTRADICTED
    assert v2.flagged is True
    assert v2.rule_id == RULE_R1_PK_POLARITY

    # Negated claim must never fire R1
    v_neg = verify_role_consistency_claim(
        _single_frame("c3", "DB01045", "Rifampin", "inhibitor", "CYP3A4", polarity="negated"),
        kb,
        cfg,
    )
    assert v_neg.verdict == VERDICT_INSUFFICIENT
    assert v_neg.flagged is False


def test_r1_pd_chembl_polarity_inversion() -> None:
    """Test 2: Claimed agonist/activator when ChEMBL 37 lists only ANTAGONIST/BLOCKER fires R1_PD_POLARITY."""
    kb = UnifiedRoleKB(
        [
            _pd_fact(
                "DB00571",
                "Propranolol",
                "antagonist",
                "pd_neg",
                "CHEMBL210",
                "beta-2 adrenergic receptor",
                target_symbol="ADRB2",
            ),
            _pd_fact(
                "DB00351",
                "Megestrol acetate",
                "agonist",
                "pd_pos",
                "CHEMBL208",
                "progesterone receptor",
                target_symbol="PGR",
            ),
        ]
    )
    cfg = RoleConsistencyConfig.from_preset(rule_set="R1_only")

    v_direct = verify_role_consistency_claim(
        _single_frame(
            "pd1",
            "DB00571",
            "Propranolol",
            "agonist",
            "CHEMBL210",
            target_domain="pd",
            target_surface="beta-2 adrenergic receptor",
        ),
        kb,
        cfg,
        claim_text="Propranolol is a beta-2 adrenergic receptor agonist",
    )
    assert v_direct.verdict == VERDICT_CONTRADICTED
    assert v_direct.flagged is True
    assert v_direct.rule_id == RULE_R1_PD_POLARITY
    assert "tier3_chembl" in v_direct.kb_provenance_ids

    # Downstream mediation guard ("suppresses X via receptor R" is not direct antagonism)
    v_mediated = verify_role_consistency_claim(
        _single_frame(
            "pd2",
            "DB00351",
            "Megestrol acetate",
            "antagonist",
            "CHEMBL208",
            target_domain="pd",
            target_surface="progesterone receptor",
        ),
        kb,
        cfg,
        claim_text="Megestrol acetate suppresses sebaceous gland activity via progesterone receptor",
    )
    assert v_mediated.verdict == VERDICT_INSUFFICIENT
    assert v_mediated.flagged is False

    # Greek-letter transliteration, word-order equivalence, `inducer` as pd_pos, and subtype guard
    kb_greek = UnifiedRoleKB(
        [
            _pd_fact("DB00983", "Formoterol", "agonist", "pd_pos", "CHEMBL210", "beta-2 adrenergic receptor"),
            _pd_fact("DB01183", "Naloxone", "antagonist", "pd_neg", "CHEMBL233", "mu opioid receptor"),
            _pd_fact("DB00790", "Perindopril", "inhibitor", "pd_neg", "CHEMBL1808", "angiotensin-converting enzyme"),
            _pd_fact("DB01075", "Diphenhydramine", "antagonist", "pd_neg", "CHEMBL231", "histamine h1 receptor"),
        ]
    )
    assert verify_role_consistency_claim(
        _single_frame("g1", "DB00983", "Formoterol", "blocker", "β2 adrenergic receptors", target_domain="pd", target_surface="β2-adrenergic receptors", target_specificity="family"),
        kb_greek, cfg, claim_text="Formoterol blocks β2-adrenergic receptors",
    ).rule_id == RULE_R1_PD_POLARITY
    assert verify_role_consistency_claim(
        _single_frame("g2", "DB01183", "Naloxone", "agonist", "μ opioid receptor", target_domain="pd", target_surface="μ-opioid receptor", target_specificity="family"),
        kb_greek, cfg, claim_text="Naloxone is a μ-opioid receptor agonist",
    ).rule_id == RULE_R1_PD_POLARITY
    assert verify_role_consistency_claim(
        _single_frame("g3", "DB00790", "Perindopril", "inducer", "CHEMBL1808", target_domain="pd", target_surface="angiotensin-converting enzyme"),
        kb_greek, cfg, claim_text="Perindopril induces angiotensin-converting enzyme",
    ).rule_id == RULE_R1_PD_POLARITY
    assert verify_role_consistency_claim(
        _single_frame("g4", "DB01075", "Diphenhydramine", "agonist", "h1 histamine receptor", target_domain="pd", target_surface="H1 histamine receptor", target_specificity="family"),
        kb_greek, cfg, claim_text="Diphenhydramine is an H1 histamine receptor agonist",
    ).rule_id == RULE_R1_PD_POLARITY
    # Generic family ("opioid receptors") must NOT match subtype ("mu opioid receptor")
    assert verify_role_consistency_claim(
        _single_frame("g5", "DB01183", "Naloxone", "agonist", "opioid receptors", target_domain="pd", target_surface="opioid receptors", target_specificity="family"),
        kb_greek, cfg, claim_text="Naloxone activates opioid receptors",
    ).flagged is False


def test_dual_role_preservation_blocks_r1_and_r3() -> None:
    """Test 3: Dual-role drugs (inhibitor + substrate on CYP3A4) NEVER trigger R1 or R3."""
    kb = UnifiedRoleKB(
        [
            # Ritonavir: strong CYP3A4 inhibitor AND CYP3A4 substrate AND CYP3A4 inducer
            _pk_fact("DB00503", "Ritonavir", "inhibitor", "CYP3A", potency="strong", target_specificity="subfamily"),
            _pk_fact("DB00503", "Ritonavir", "substrate", "CYP3A4", source_tier=TIER4A_DRUGBANK_CAT, evidence_grade="curated_database"),
            _pk_fact("DB00503", "Ritonavir", "inducer", "CYP3A4", source_tier=TIER4A_DRUGBANK_CAT, evidence_grade="curated_database"),
            # Verapamil: moderate CYP3A inhibitor AND CYP3A4 substrate
            _pk_fact("DB00661", "Verapamil", "inhibitor", "CYP3A", potency="moderate", target_specificity="subfamily"),
            _pk_fact("DB00661", "Verapamil", "substrate", "CYP3A4", source_tier=TIER4A_DRUGBANK_CAT, evidence_grade="curated_database"),
        ]
    )
    cfg = RoleConsistencyConfig.from_preset(rule_set="R1_R2_R3")

    # Exclusive substrate claim on dual-role Verapamil must be guarded, never flagged
    v_sub = verify_role_consistency_claim(
        _single_frame("dr1", "DB00661", "Verapamil", "substrate", "CYP3A4", exclusivity=True),
        kb,
        cfg,
    )
    assert v_sub.flagged is False
    assert v_sub.dual_role_guarded is True

    # Inhibitor claim on dual-role Ritonavir (which is also inducer & substrate) must be guarded
    v_inh = verify_role_consistency_claim(
        _single_frame("dr2", "DB00503", "Ritonavir", "inhibitor", "CYP3A4"),
        kb,
        cfg,
    )
    assert v_inh.flagged is False
    assert v_inh.dual_role_guarded is True

    # Inducer claim on dual-role Ritonavir must ALSO be guarded
    v_ind = verify_role_consistency_claim(
        _single_frame("dr3", "DB00503", "Ritonavir", "inducer", "CYP3A4"),
        kb,
        cfg,
    )
    assert v_ind.flagged is False
    assert v_ind.dual_role_guarded is True


def test_r2_clinical_potency_mismatch() -> None:
    """Test 4: Claimed moderate inhibitor when FDA+Flockhart list strong fires R2_CLINICAL_POTENCY."""
    kb = UnifiedRoleKB(
        [
            _pk_fact("DB00208", "Ticlopidine", "inhibitor", "CYP2C19", potency="strong", source_tier=TIER1_FDA),
            _pk_fact("DB00208", "Ticlopidine", "inhibitor", "CYP2C19", potency="strong", source_tier=TIER2_FLOCKHART),
            # Legacy noisy DrugBank duplicate tag must NOT override unanimous clinical FDA+Flockhart!
            _pk_fact(
                "DB00208",
                "Ticlopidine",
                "inhibitor",
                "CYP2C19",
                potency="moderate",
                source_tier=TIER4A_DRUGBANK_CAT,
                evidence_grade="curated_database",
            ),
        ]
    )
    frame_mod = _single_frame("r2_1", "DB00208", "Ticlopidine", "inhibitor", "CYP2C19", potency="moderate")
    frame_weak = _single_frame("r2_2", "DB00208", "Ticlopidine", "inhibitor", "CYP2C19", potency="weak")

    cfg_strict = RoleConsistencyConfig.from_preset(rule_set="R1_R2", r2_mode=R2_MODE_STRICT)
    v_strict = verify_role_consistency_claim(frame_mod, kb, cfg_strict)
    assert v_strict.verdict == VERDICT_CONTRADICTED
    assert v_strict.flagged is True
    assert v_strict.rule_id == RULE_R2_CLINICAL_POTENCY

    cfg_extreme = RoleConsistencyConfig.from_preset(rule_set="R1_R2", r2_mode=R2_MODE_EXTREME_ONLY)
    v_ext_mod = verify_role_consistency_claim(frame_mod, kb, cfg_extreme)
    assert v_ext_mod.flagged is False  # distance 1 blocked under extreme_only
    v_ext_weak = verify_role_consistency_claim(frame_weak, kb, cfg_extreme)
    assert v_ext_weak.flagged is True  # distance 2 (strong vs weak) fires under extreme_only
    assert v_ext_weak.rule_id == RULE_R2_CLINICAL_POTENCY


def test_r2_cross_tier_span_guard_prevents_false_flag() -> None:
    """Test 5: FDA=moderate + Flockhart=strong protects both; FDA=weak + Flockhart=strong spans moderate."""
    kb = UnifiedRoleKB(
        [
            _pk_fact("DB00537", "Ciprofloxacin", "inhibitor", "CYP1A2", potency="moderate", source_tier=TIER1_FDA),
            _pk_fact("DB00537", "Ciprofloxacin", "inhibitor", "CYP1A2", potency="strong", source_tier=TIER2_FLOCKHART),
            _pk_fact("DB00208", "Ticlopidine", "inhibitor", "CYP2B6", potency="weak", source_tier=TIER1_FDA),
            _pk_fact("DB00208", "Ticlopidine", "inhibitor", "CYP2B6", potency="strong", source_tier=TIER2_FLOCKHART),
        ]
    )
    cfg = RoleConsistencyConfig.from_preset(rule_set="R1_R2", r2_mode=R2_MODE_STRICT)

    for pot in ("moderate", "strong"):
        v = verify_role_consistency_claim(
            _single_frame(f"span_{pot}", "DB00537", "Ciprofloxacin", "inhibitor", "CYP1A2", potency=pot),
            kb,
            cfg,
        )
        assert v.flagged is False

    # Weak is outside [moderate, strong] -> should flag
    v_out = verify_role_consistency_claim(
        _single_frame("span_weak", "DB00537", "Ciprofloxacin", "inhibitor", "CYP1A2", potency="weak"),
        kb,
        cfg,
    )
    assert v_out.flagged is True
    assert v_out.rule_id == RULE_R2_CLINICAL_POTENCY

    # Inter-database span [weak, strong] protects weak, moderate, and strong
    for pot in ("weak", "moderate", "strong"):
        v_wide = verify_role_consistency_claim(
            _single_frame(f"wide_{pot}", "DB00208", "Ticlopidine", "inhibitor", "CYP2B6", potency=pot),
            kb,
            cfg,
        )
        assert v_wide.flagged is False


def test_r2_ignores_in_vitro_tbd_and_tier4b_tier4c() -> None:
    """Test 6: in_vitro_only, tbd, tier4b, tier4c NEVER trigger R2 (and tier4c NEVER triggers R1/R3),
    while tier4b and tier4c STILL protect against false R1/R3 flags."""
    kb = UnifiedRoleKB(
        [
            # Flockhart purple (in_vitro_only) and blue (tbd)
            _pk_fact(
                "DB90001", "DrugIV", "inhibitor", "CYP3A4",
                potency="strong", evidence_grade="in_vitro_only", modality="hedged", source_tier=TIER2_FLOCKHART
            ),
            _pk_fact(
                "DB90002", "DrugTBD", "inducer", "CYP3A4",
                potency="strong", evidence_grade="tbd", modality="hedged", source_tier=TIER2_FLOCKHART
            ),
            # Tier 4b profile text with strong potency -> must NEVER trigger R2
            _pk_fact(
                "DB90003", "Drug4B", "inhibitor", "CYP2D6",
                potency="strong", evidence_grade="text_extracted", modality="asserted", source_tier=TIER4B_PROFILE_TEXT
            ),
            # Tier 4c DDInter/label with inhibitor -> must NEVER trigger R1/R2/R3 even if passed in kb_tiers
            _pk_fact(
                "DB90004", "Drug4C", "inhibitor", "CYP1A2",
                potency="strong", evidence_grade="text_extracted", modality="asserted",
                source_tier=TIER4C_DDINTER_LABEL, source_pair_ids=("DB90004", "DB99999")
            ),
            # Guard test: FDA lists strong inhibitor, Tier 4c attests substrate -> R3 MUST be blocked!
            _pk_fact("DB90005", "DrugGuarded4C", "inhibitor", "CYP2D6", potency="strong", source_tier=TIER1_FDA),
            _pk_fact(
                "DB90005", "DrugGuarded4C", "substrate", "CYP2D6",
                evidence_grade="text_extracted", modality="asserted",
                source_tier=TIER4C_DDINTER_LABEL, source_pair_ids=("DB90005", "DB99999")
            ),
            # Guard test: FDA lists inhibitor, Tier 4b attests inducer -> R1 MUST be blocked!
            _pk_fact("DB90006", "DrugGuarded4B", "inhibitor", "CYP3A4", potency="strong", source_tier=TIER1_FDA),
            _pk_fact(
                "DB90006", "DrugGuarded4B", "inducer", "CYP3A4",
                evidence_grade="text_extracted", modality="asserted", source_tier=TIER4B_PROFILE_TEXT
            ),
        ]
    )
    # Explicitly test even a config that includes tier4b and maliciously attempts to include tier4c
    cfg_with_4b_4c = RoleConsistencyConfig(
        config_id="test_4b_4c",
        kb_tier_name="full_kb_plus_profile_4b",
        kb_tiers=(TIER1_FDA, TIER2_FLOCKHART, TIER3_CHEMBL, TIER4A_DRUGBANK_CAT, TIER4B_PROFILE_TEXT, TIER4C_DDINTER_LABEL),
        rule_set="R1_R2_R3",
        enable_r1=True,
        enable_r2=True,
        enable_r3a=True,
        enable_r3b=True,
        enable_r4=False,
    )

    # in_vitro_only & tbd never fire R1, R2, or R3
    assert verify_role_consistency_claim(
        _single_frame("t1", "DB90001", "DrugIV", "inhibitor", "CYP3A4", potency="weak"), kb, cfg_with_4b_4c
    ).flagged is False
    assert verify_role_consistency_claim(
        _single_frame("t2", "DB90001", "DrugIV", "inducer", "CYP3A4"), kb, cfg_with_4b_4c
    ).flagged is False
    assert verify_role_consistency_claim(
        _single_frame("t3", "DB90002", "DrugTBD", "inhibitor", "CYP3A4"), kb, cfg_with_4b_4c
    ).flagged is False

    # tier4b never fires R2
    assert verify_role_consistency_claim(
        _single_frame("t4", "DB90003", "Drug4B", "inhibitor", "CYP2D6", potency="weak"), kb, cfg_with_4b_4c
    ).flagged is False

    # tier4c hard-banned from triggering R1, R2, AND R3
    assert verify_role_consistency_claim(
        _single_frame("t5", "DB90004", "Drug4C", "inducer", "CYP1A2"), kb, cfg_with_4b_4c
    ).flagged is False
    assert verify_role_consistency_claim(
        _single_frame("t6", "DB90004", "Drug4C", "inhibitor", "CYP1A2", potency="weak"), kb, cfg_with_4b_4c
    ).flagged is False
    assert verify_role_consistency_claim(
        _single_frame("t7", "DB90004", "Drug4C", "substrate", "CYP1A2", exclusivity=True), kb, cfg_with_4b_4c
    ).flagged is False

    # Both tier4b and tier4c STILL protect against false flags in open-world dual-role guard!
    cfg_struct = RoleConsistencyConfig.from_preset(kb_tier_name="curated_structured_all", rule_set="R1_R2_R3")
    v_guard_4c = verify_role_consistency_claim(
        _single_frame("t8", "DB90005", "DrugGuarded4C", "substrate", "CYP2D6", exclusivity=True), kb, cfg_struct
    )
    assert v_guard_4c.flagged is False
    assert v_guard_4c.dual_role_guarded is True

    v_guard_4b = verify_role_consistency_claim(
        _single_frame("t9", "DB90006", "DrugGuarded4B", "inducer", "CYP3A4"), kb, cfg_struct
    )
    assert v_guard_4b.flagged is False
    assert v_guard_4b.dual_role_guarded is True


def test_r3a_non_substrate_perpetrator_exclusivity_conflict() -> None:
    """Test 7: Exclusive CYP/UGT substrate claim contradicted by non-substrate perpetrator fires R3a."""
    kb = UnifiedRoleKB(
        [
            _pk_fact("DB00537", "Ciprofloxacin", "inhibitor", "CYP1A2", potency="moderate", source_tier=TIER1_FDA),
            _pk_fact(
                "DB00784",
                "Mefenamic acid",
                "inhibitor",
                "UGT1A9",
                potency="",
                target_family="UGT",
                source_tier=TIER4A_DRUGBANK_CAT,
                evidence_grade="curated_database",
            ),
        ]
    )
    cfg = RoleConsistencyConfig.from_preset(rule_set="R1_R2_R3a")

    v_cyp = verify_role_consistency_claim(
        _single_frame("r3a_1", "DB00537", "Ciprofloxacin", "substrate", "CYP1A2", exclusivity=True),
        kb,
        cfg,
    )
    assert v_cyp.verdict == VERDICT_CONTRADICTED
    assert v_cyp.flagged is True
    assert v_cyp.rule_id == RULE_R3A_NON_SUBSTRATE_PERPETRATOR

    v_ugt = verify_role_consistency_claim(
        _single_frame("r3a_2", "DB00784", "Mefenamic acid", "substrate", "UGT1A9", exclusivity=True),
        kb,
        cfg,
    )
    assert v_ugt.verdict == VERDICT_CONTRADICTED
    assert v_ugt.flagged is True
    assert v_ugt.rule_id == RULE_R3A_NON_SUBSTRATE_PERPETRATOR


def test_r3_blocked_without_exclusivity_marker() -> None:
    """Test 8: Non-exclusive substrate claim never fires R3 (protects precision on minor pathways)."""
    kb = UnifiedRoleKB(
        [
            _pk_fact("DB00537", "Ciprofloxacin", "inhibitor", "CYP1A2", potency="strong", source_tier=TIER1_FDA),
            _pk_fact("DB00537", "Ciprofloxacin", "substrate", "CYP3A", potency="sensitive", source_tier=TIER1_FDA, target_specificity="subfamily"),
        ]
    )
    cfg = RoleConsistencyConfig.from_preset(rule_set="R1_R2_R3")

    v = verify_role_consistency_claim(
        _single_frame("no_excl", "DB00537", "Ciprofloxacin", "substrate", "CYP1A2", exclusivity=False),
        kb,
        cfg,
    )
    assert v.verdict == VERDICT_INSUFFICIENT
    assert v.flagged is False


def test_r3b_different_primary_cyp_conflict() -> None:
    """Test 9: Exclusive CYP2D6 substrate claim when FDA lists sensitive CYP3A substrate fires R3b."""
    kb = UnifiedRoleKB(
        [
            _pk_fact(
                "DB06016",
                "Cariprazine",
                "substrate",
                "CYP3A",
                potency="sensitive",
                source_tier=TIER1_FDA,
                target_specificity="subfamily",
            ),
        ]
    )
    # Disabled under R1_R2_R3a
    cfg_3a = RoleConsistencyConfig.from_preset(rule_set="R1_R2_R3a")
    v_3a = verify_role_consistency_claim(
        _single_frame("r3b_0", "DB06016", "Cariprazine", "substrate", "CYP2D6", exclusivity=True),
        kb,
        cfg_3a,
    )
    assert v_3a.flagged is False

    # Fires under R1_R2_R3
    cfg_3b = RoleConsistencyConfig.from_preset(rule_set="R1_R2_R3")
    v_3b = verify_role_consistency_claim(
        _single_frame("r3b_1", "DB06016", "Cariprazine", "substrate", "CYP2D6", exclusivity=True),
        kb,
        cfg_3b,
    )
    assert v_3b.verdict == VERDICT_CONTRADICTED
    assert v_3b.flagged is True
    assert v_3b.rule_id == RULE_R3B_DIFFERENT_PRIMARY_CYP

    # Must NOT fire if the claimed CYP matches CYP3A subfamily (CYP3A4 == CYP3A)
    v_same = verify_role_consistency_claim(
        _single_frame("r3b_same", "DB06016", "Cariprazine", "substrate", "CYP3A4", exclusivity=True),
        kb,
        cfg_3b,
    )
    assert v_same.flagged is False


def test_family_level_target_never_fires_conflict() -> None:
    """Test 10: Family-level targets ('CYP450 enzymes') never trigger R1/R2/R3/R4."""
    kb = UnifiedRoleKB(
        [
            _pk_fact("DB01045", "Rifampin", "inducer", "CYP3A", potency="strong", target_specificity="subfamily"),
        ]
    )
    cfg = RoleConsistencyConfig.from_preset(rule_set="R1_R2_R3_R4")

    v = verify_role_consistency_claim(
        _single_frame(
            "fam1",
            "DB01045",
            "Rifampin",
            "inhibitor",
            "CYP",
            target_specificity="family",
            potency="strong",
        ),
        kb,
        cfg,
    )
    assert v.verdict == VERDICT_INSUFFICIENT
    assert v.flagged is False
    assert v.accepted is False


def test_r4_structured_support_respects_potency_and_exclusivity() -> None:
    """Test 11: R4 supports exact matches; refuses unranked potency, unranked exclusivity, and in_vitro_only."""
    kb = UnifiedRoleKB(
        [
            _pk_fact("DB00001", "DrugA", "inhibitor", "CYP2D6", potency="", source_tier=TIER4A_DRUGBANK_CAT, evidence_grade="curated_database"),
            _pk_fact("DB00002", "DrugB", "inhibitor", "CYP2D6", potency="strong", source_tier=TIER1_FDA),
            _pk_fact("DB00003", "DrugC", "substrate", "CYP3A4", potency="", source_tier=TIER4A_DRUGBANK_CAT, evidence_grade="curated_database"),
            _pk_fact("DB00004", "DrugD", "substrate", "CYP3A", potency="sensitive", source_tier=TIER1_FDA, target_specificity="subfamily"),
            _pk_fact("DB00005", "DrugE", "inhibitor", "CYP3A4", potency="", evidence_grade="in_vitro_only", modality="hedged", source_tier=TIER2_FLOCKHART),
            _pd_fact("DB00006", "DrugF", "agonist", "pd_pos", "CHEMBL5936", "toll-like receptor 7"),
        ]
    )
    cfg = RoleConsistencyConfig.from_preset(rule_set="R1_R2_R3_R4")

    # 1. Exact unranked match supports unranked claim
    v_ok = verify_role_consistency_claim(
        _single_frame("s1", "DB00001", "DrugA", "inhibitor", "CYP2D6"), kb, cfg
    )
    assert v_ok.verdict == VERDICT_SUPPORTED and v_ok.accepted is True and v_ok.rule_id == RULE_R4_STRUCTURED_SUPPORT

    # 2. Unranked KB row NEVER supports "strong inhibitor"
    v_pot_block = verify_role_consistency_claim(
        _single_frame("s2", "DB00001", "DrugA", "inhibitor", "CYP2D6", potency="strong"), kb, cfg
    )
    assert v_pot_block.verdict == VERDICT_INSUFFICIENT and v_pot_block.accepted is False

    # 3. Ranked FDA strong supports "strong inhibitor"
    v_pot_ok = verify_role_consistency_claim(
        _single_frame("s3", "DB00002", "DrugB", "inhibitor", "CYP2D6", potency="strong"), kb, cfg
    )
    assert v_pot_ok.verdict == VERDICT_SUPPORTED and v_pot_ok.accepted is True

    # 4. Unranked substrate NEVER supports "primarily metabolized by"
    v_excl_block = verify_role_consistency_claim(
        _single_frame("s4", "DB00003", "DrugC", "substrate", "CYP3A4", exclusivity=True), kb, cfg
    )
    assert v_excl_block.verdict == VERDICT_INSUFFICIENT and v_excl_block.accepted is False

    # 5. Sensitive FDA substrate supports "primarily metabolized by CYP3A4"
    v_excl_ok = verify_role_consistency_claim(
        _single_frame("s5", "DB00004", "DrugD", "substrate", "CYP3A4", exclusivity=True), kb, cfg
    )
    assert v_excl_ok.verdict == VERDICT_SUPPORTED and v_excl_ok.accepted is True

    # 6. in_vitro_only NEVER supports asserted claim
    v_iv_block = verify_role_consistency_claim(
        _single_frame("s6", "DB00005", "DrugE", "inhibitor", "CYP3A4"), kb, cfg
    )
    assert v_iv_block.verdict == VERDICT_INSUFFICIENT and v_iv_block.accepted is False

    # 7. Compatible PD polarity (activator <-> ChEMBL agonist) supports PD role
    v_pd_ok = verify_role_consistency_claim(
        _single_frame("s7", "DB00006", "DrugF", "activator", "CHEMBL5936", target_domain="pd", target_surface="toll-like receptor 7"),
        kb,
        cfg,
    )
    assert v_pd_ok.verdict == VERDICT_SUPPORTED and v_pd_ok.accepted is True


def test_integration_precedence_policies_and_anti_leakage() -> None:
    """Test 12: Direct text outranks composition; Policy P1 vs P2 math; anti-leakage guard invoked."""
    # Case indices:
    # 0: text accepted, comp flagged, role flagged (tests text > comp AND P1 vs P2!)
    # 1: text flagged, comp accepted, role accepted (tests text > comp/role)
    # 2: text abstained, comp accepted, role abstained (composition fills gap)
    # 3: text abstained, comp abstained, role flagged (role flags abstained)
    # 4: text abstained, comp accepted, role flagged (role runs before comp -> flagged)
    text_acc = np.array([True, False, False, False, False])
    text_flg = np.array([False, True, False, False, False])
    comp_acc = np.array([False, True, True, False, True])
    comp_flg = np.array([True, False, False, False, False])
    role_acc = np.array([False, True, False, False, False])
    role_flg = np.array([True, False, False, True, True])

    # Direct text ALWAYS outranks composition
    c_acc, c_flg = apply_compositional_overlay(text_acc, text_flg, comp_acc, comp_flg)
    assert c_acc.tolist() == [True, False, True, False, True]
    assert c_flg.tolist() == [False, True, False, False, False]

    # Policy P1 (abstain_overlay): role_flg does NOT override text_acc at index 0
    p1_acc, p1_flg = apply_role_consistency_overlay(
        text_acc, text_flg, role_acc, role_flg, policy=POLICY_P1_ABSTAIN_OVERLAY
    )
    assert p1_acc.tolist() == [True, False, False, False, False]
    assert p1_flg.tolist() == [False, True, False, True, True]

    # Policy P2 (symbolic_conflict_override): role_flg DOES override text_acc at index 0
    p2_acc, p2_flg = apply_role_consistency_overlay(
        text_acc, text_flg, role_acc, role_flg, policy=POLICY_P2_SYMBOLIC_OVERRIDE
    )
    assert p2_acc.tolist() == [False, False, False, False, False]
    assert p2_flg.tolist() == [True, True, False, True, True]

    # Full stack (Text -> Role -> Comp): index 4 flagged by role blocks comp_acc; index 2 filled by comp
    full_acc, full_flg = apply_neuro_symbolic_stack(
        text_acc, text_flg, role_acc, role_flg, comp_acc, comp_flg, policy=POLICY_P2_SYMBOLIC_OVERRIDE
    )
    assert full_acc.tolist() == [False, False, True, False, False]
    assert full_flg.tolist() == [True, True, False, True, True]

    # Verify Dev-only selection helper enforces `assert_no_test_drug_leakage()`
    from scripts.v2.run_role_consistency_verifier import enforce_dev_anti_leakage
    from src.v2.benchmark import UnifiedBenchmark

    mock_bench = MagicMock(spec=UnifiedBenchmark)
    mock_bench.dev = pd.DataFrame({"drug_a_id": ["DB001", "DB002"], "drug_b_id": ["DB003", ""]})
    enforce_dev_anti_leakage(mock_bench)
    mock_bench.assert_no_test_drug_leakage.assert_called_once()
    passed_ids = mock_bench.assert_no_test_drug_leakage.call_args[0][0]
    assert passed_ids == {"DB001", "DB002", "DB003"}


def test_real_kb_dual_role_drugs_zero_false_flags() -> None:
    """Exit-gate test: Real UnifiedRoleKB yields 0 false flags on classic dual-role drugs."""
    kb_path = resolve_path("v2_caches", "unified_role_kb_parquet")
    if not Path(kb_path).exists():
        pytest.skip("unified_role_kb.parquet not materialized")
    kb = load_role_kb(kb_path)
    cfg = RoleConsistencyConfig.from_preset(kb_tier_name="curated_structured_all", rule_set="R1_R2_R3")

    # Classic dual-role drugs: Ritonavir, Verapamil, Clarithromycin (CYP3A4), Fluoxetine (CYP2D6)
    dual_cases = [
        ("rit_sub", "DB00503", "Ritonavir", "substrate", "CYP3A4", True),
        ("rit_inh", "DB00503", "Ritonavir", "inhibitor", "CYP3A4", False),
        ("ver_sub", "DB00661", "Verapamil", "substrate", "CYP3A4", True),
        ("ver_inh", "DB00661", "Verapamil", "inhibitor", "CYP3A4", False),
        ("cla_sub", "DB01211", "Clarithromycin", "substrate", "CYP3A4", True),
        ("cla_inh", "DB01211", "Clarithromycin", "inhibitor", "CYP3A4", False),
        ("flu_sub", "DB00472", "Fluoxetine", "substrate", "CYP2D6", True),
        ("flu_inh", "DB00472", "Fluoxetine", "inhibitor", "CYP2D6", False),
    ]
    for cid, dbid, name, role, tgt, excl in dual_cases:
        v = verify_role_consistency_claim(
            _single_frame(cid, dbid, name, role, tgt, exclusivity=excl),
            kb,
            cfg,
        )
        assert v.flagged is False, f"Unexpected false flag on dual-role drug {name} ({role} {tgt}): {v}"
