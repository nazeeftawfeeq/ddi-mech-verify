"""Offline unit tests for Cross-Modal KB Evidence Linearizer (`src/v2/kb_linearizer.py`)."""

from __future__ import annotations

from src.v2.kb_linearizer import (
    MODE_PROSE_ONLY,
    MODE_PROSE_PLUS_KB,
    build_augmented_evidence_text,
    linearize_kb_evidence,
)
from src.v2.pd_axis_kb import (
    AXIS_QTC_PROLONGATION,
    TIER4A_DRUGBANK_PD_AXIS,
    ClinicalPDAxisKB,
    PDAxisFact,
)
from src.v2.role_kb import (
    ALL_TIERS,
    TIER1_FDA,
    TIER2_FLOCKHART,
    TIER3_CHEMBL,
    TIER4A_DRUGBANK_CAT,
    TIER4C_DDINTER_LABEL,
    RoleFact,
    UnifiedRoleKB,
    make_fact_id,
)


def _rf(
    drug_id: str,
    drug_name: str,
    *,
    domain: str = "pk",
    role: str = "inhibitor",
    polarity: str = "pk_neg",
    target: str = "CYP3A4",
    target_symbol: str = "CYP3A4",
    target_name: str = "CYP3A4",
    target_family: str = "CYP",
    potency: str = "strong",
    grade: str = "clinical",
    tier: str = TIER1_FDA,
    source_pair_ids: tuple[str, str] = ("", ""),
) -> RoleFact:
    prov = f"{tier}:{drug_id}:{role}:{target}:{potency}"
    return RoleFact(
        fact_id=make_fact_id(tier, drug_id, role, target, potency, prov),
        drugbank_id=drug_id,
        drug_name=drug_name,
        domain=domain,
        role=role,
        polarity_group=polarity,
        target_canonical=target,
        target_symbol=target_symbol,
        target_name=target_name,
        target_family=target_family,
        target_specificity="specific",
        potency=potency,
        evidence_grade=grade,
        modality="asserted",
        source_tier=tier,
        provenance_id=prov,
        provenance_text=prov,
        char_start=-1,
        char_end=-1,
        source_pair_ids=source_pair_ids,
    )


def test_linearizer_formats_fda_flockhart_chembl_and_pd_axis() -> None:
    facts = [
        _rf("DB90001", "DrugAlpha", role="inhibitor", target="CYP3A4", potency="strong", grade="clinical", tier=TIER1_FDA),
        _rf("DB90002", "DrugBeta", role="substrate", target="CYP3A4", potency="sensitive", grade="clinical", tier=TIER2_FLOCKHART),
        _rf(
            "DB90001",
            "DrugAlpha",
            domain="pd",
            role="antagonist",
            polarity="pd_neg",
            target="CHEMBL210",
            target_symbol="ADRB1",
            target_name="Beta-1 adrenergic receptor",
            target_family="PD",
            potency="",
            grade="curated_database",
            tier=TIER3_CHEMBL,
        ),
    ]
    kb = UnifiedRoleKB(facts)
    pd_axis_kb = ClinicalPDAxisKB(
        [
            PDAxisFact(
                fact_id="ax1",
                drugbank_id="DB90001",
                drug_name="DrugAlpha",
                axis_id=AXIS_QTC_PROLONGATION,
                axis_polarity="pos",
                strength="primary",
                modality="asserted",
                source_tier=TIER4A_DRUGBANK_PD_AXIS,
                provenance_id="p1",
                provenance_text="QTc prolonging agents",
            ),
            PDAxisFact(
                fact_id="ax2",
                drugbank_id="DB90002",
                drug_name="DrugBeta",
                axis_id=AXIS_QTC_PROLONGATION,
                axis_polarity="pos",
                strength="primary",
                modality="asserted",
                source_tier=TIER4A_DRUGBANK_PD_AXIS,
                provenance_id="p2",
                provenance_text="QTc prolonging agents",
            ),
        ]
    )

    res = linearize_kb_evidence(
        "DB90001",
        "DB90002",
        "DrugAlpha inhibits CYP3A4, antagonizes ADRB1, and increases QT interval prolongation with DrugBeta.",
        kb,
        pd_axis_kb,
    )
    assert res.n_facts == 4
    joined = res.kb_text
    assert "[FDA-CYP] DrugAlpha is a strong clinical inhibitor of CYP3A4." in joined
    assert "[Flockhart-CYP] DrugBeta is a sensitive clinical substrate of CYP3A4." in joined
    assert "[ChEMBL-37] DrugAlpha is an antagonist of Beta-1 adrenergic receptor (ADRB1)." in joined
    assert "[PD-Axis] DrugAlpha (pos) and DrugBeta (pos) share clinical axis QTC_PROLONGATION." in joined


def test_linearizer_respects_leave_pair_out_and_excludes_tbd() -> None:
    facts = [
        # tbd Flockhart row MUST be excluded
        _rf("DB90001", "DrugAlpha", role="inhibitor", target="CYP2C9", potency="", grade="tbd", tier=TIER2_FLOCKHART),
        # Tier 4c row derived from the exact evaluated pair (DB90001, DB90002) MUST be excluded via Leave-Pair-Out
        _rf(
            "DB90001",
            "DrugAlpha",
            role="inhibitor",
            target="CYP3A4",
            potency="",
            grade="text_extracted",
            tier=TIER4C_DDINTER_LABEL,
            source_pair_ids=("DB90001", "DB90002"),
        ),
        # Tier 4c row from a DIFFERENT pair is kept when allowed_tiers includes Tier 4c
        _rf(
            "DB90002",
            "DrugBeta",
            role="substrate",
            target="CYP2D6",
            potency="",
            grade="text_extracted",
            tier=TIER4C_DDINTER_LABEL,
            source_pair_ids=("DB90002", "DB99999"),
        ),
    ]
    kb = UnifiedRoleKB(facts)
    res = linearize_kb_evidence(
        "DB90001",
        "DB90002",
        "DrugAlpha inhibits CYP2C9 and CYP3A4 while DrugBeta is metabolized by CYP2D6.",
        kb,
        allowed_tiers=ALL_TIERS,
        exclude_pair=("DB90001", "DB90002"),
    )
    assert "CYP2C9" not in res.kb_text
    assert "CYP3A4" not in res.kb_text
    assert "CYP2D6" in res.kb_text
    assert res.n_facts == 1


def test_linearizer_enforces_fact_and_char_budget_cap() -> None:
    facts = [
        _rf("DB90001", "DrugAlphaVeryLongName", role="inhibitor", target=f"CYP{i}A1", potency="strong", tier=TIER1_FDA)
        for i in range(1, 12)
    ]
    kb = UnifiedRoleKB(facts)
    res_facts = linearize_kb_evidence(
        "DB90001",
        "",
        "DrugAlphaVeryLongName inhibits CYP enzymes.",
        kb,
        max_kb_facts=4,
        max_kb_chars=900,
    )
    assert res_facts.n_facts <= 4
    assert res_facts.truncated is True

    res_chars = linearize_kb_evidence(
        "DB90001",
        "",
        "DrugAlphaVeryLongName inhibits CYP enzymes.",
        kb,
        max_kb_facts=10,
        max_kb_chars=180,
    )
    assert res_chars.n_chars <= 180
    assert res_chars.truncated is True


def test_linearizer_prioritizes_claim_mentioned_enzyme() -> None:
    facts = [
        # High-authority FDA CYP1A2 fact (not mentioned in claim)
        _rf("DB90001", "DrugAlpha", role="inhibitor", target="CYP1A2", potency="strong", tier=TIER1_FDA),
        # Lower-tier DrugBank CYP2C19 fact (EXPLICITLY mentioned in claim!)
        _rf(
            "DB90001",
            "DrugAlpha",
            role="substrate",
            target="CYP2C19",
            potency="",
            grade="curated_database",
            tier=TIER4A_DRUGBANK_CAT,
        ),
    ]
    kb = UnifiedRoleKB(facts)
    res = linearize_kb_evidence(
        "DB90001",
        "",
        "DrugAlpha is metabolized by CYP2C19.",
        kb,
        max_kb_facts=1,
    )
    assert res.n_facts == 1
    assert "CYP2C19" in res.sentences[0]
    assert "CYP1A2" not in res.kb_text
    assert "CYP2C19" in res.matched_pk_targets


def test_augmented_evidence_prose_only_vs_prose_plus_kb() -> None:
    prose = ["Sentence one about DrugAlpha.", "Sentence two about clearance."]
    kb_lines = ["[FDA-CYP] DrugAlpha is a strong clinical inhibitor of CYP3A4."]

    only = build_augmented_evidence_text(prose, kb_lines, mode=MODE_PROSE_ONLY)
    assert only == "Sentence one about DrugAlpha. Sentence two about clearance."
    assert "[STRUCTURED PHARMACOLOGY KB]" not in only

    joint = build_augmented_evidence_text(prose, kb_lines, mode=MODE_PROSE_PLUS_KB)
    assert joint.startswith("[RETRIEVED EVIDENCE]\n")
    assert "\n[STRUCTURED PHARMACOLOGY KB]\n" in joint
    assert "[FDA-CYP] DrugAlpha is a strong clinical inhibitor of CYP3A4." in joint

    # Empty KB falls back cleanly to [RETRIEVED EVIDENCE]
    no_kb = build_augmented_evidence_text(prose, [], mode=MODE_PROSE_PLUS_KB)
    assert no_kb.startswith("[RETRIEVED EVIDENCE]\n")
    assert "[STRUCTURED PHARMACOLOGY KB]" not in no_kb


def test_linearizer_handles_empty_kb_gracefully_for_scifact() -> None:
    res_none = linearize_kb_evidence("", "", "0-dimensional biomaterials lack inductive properties.", None, None)
    assert res_none.sentences == ()
    assert res_none.kb_text == ""
    assert res_none.n_facts == 0
    assert res_none.truncated is False

    res_empty = linearize_kb_evidence("", "", "T-cells express CD4.", UnifiedRoleKB([]), ClinicalPDAxisKB([]))
    assert res_empty.kb_text == ""
    assert res_empty.n_facts == 0

    formatted = build_augmented_evidence_text(
        ["Abstract sentence about biomaterials."],
        res_none.sentences,
        mode=MODE_PROSE_PLUS_KB,
    )
    assert formatted == "[RETRIEVED EVIDENCE]\nAbstract sentence about biomaterials."
