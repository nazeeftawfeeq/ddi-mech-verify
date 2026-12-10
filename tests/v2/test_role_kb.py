"""Offline unit tests for the Unified Structured Pharmacological Role KB (Phase 4A, 12 tests)."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.adjudication.label_store import DrugBankNames
from src.v2.paths import resolve_path
from src.v2.role_kb import (
    ROLE_KB_COLUMNS,
    TIER1_FDA,
    TIER2_FLOCKHART,
    TIER3_CHEMBL,
    TIER4A_DRUGBANK_CAT,
    TIER4B_PROFILE_TEXT,
    TIER4C_DDINTER_LABEL,
    GeneSymbolIndex,
    RoleFact,
    UnifiedRoleKB,
    build_tier4c_from_records,
    extract_profile_text_facts,
    load_role_kb,
    load_tier1_fda,
    load_tier2_flockhart,
    load_tier3_chembl,
    make_fact_id,
    parse_drugbank_category_sentence,
    same_pk_target,
    save_role_kb,
    strip_chembl_action_suffix,
)


@pytest.fixture(scope="module")
def db_names() -> DrugBankNames:
    return DrugBankNames(resolve_path("raw", "drugbank_vocab_csv"))


@pytest.fixture(scope="module")
def gene_index() -> GeneSymbolIndex:
    return GeneSymbolIndex.load(
        hgnc_tsv=resolve_path("raw", "hgnc_tsv"),
        gene_synonym_json=resolve_path("processed", "gene_synonym_dict"),
    )


def test_fda_loader_counts_and_specificity(db_names: DrugBankNames) -> None:
    facts, audit = load_tier1_fda(resolve_path("snapshots", "fda_enzyme_roles_csv"), db_names=db_names)
    assert audit["total_rows"] == 419
    assert len({f.drugbank_id for f in facts}) == 222
    assert audit["unmapped_entries_logged"] == 40
    assert all(f.source_tier == TIER1_FDA and f.evidence_grade == "clinical" for f in facts)

    cyp3a = [f for f in facts if f.target_canonical == "CYP3A"]
    cyp2d6 = [f for f in facts if f.target_canonical == "CYP2D6"]
    oatp1b = [f for f in facts if f.target_canonical == "OATP1B"]
    assert cyp3a and all(f.target_specificity == "subfamily" for f in cyp3a)
    assert oatp1b and all(f.target_specificity == "subfamily" for f in oatp1b)
    assert cyp2d6 and all(f.target_specificity == "specific" for f in cyp2d6)

    potencies = {f.potency for f in facts}
    assert {"strong", "moderate", "weak", "sensitive", "moderate_sensitive", ""} <= potencies


def test_flockhart_parser_verified_color_legend(db_names: DrugBankNames, tmp_path: Path) -> None:
    mini_html = """
    <html><body>
      <img src="img/red.jpg"/><button data-toggle="popover" title="ciprofloxacin (Inhibitor - 1A2)">ciprofloxacin</button>
      <img src="img/orange.jpg"/><button data-toggle="popover" title="erythromycin (Inhibitor - 3A4/5)">erythromycin</button>
      <img src="img/green.jpg"/><button data-toggle="popover" title="cimetidine (Inhibitor - 2D6)">cimetidine</button>
      <img src="img/purple.jpg"/><button data-toggle="popover" title="fluoxetine (Inhibitor - 2C9)">fluoxetine</button>
      <img src="img/blue.jpg"/><button data-toggle="popover" title="rifampin (Inducer - 2B6)">rifampin</button>
      <img src="img/red.jpg"/><button data-toggle="popover" title="midazolam (Substrate - 3A4/5)">midazolam</button>
      <img src="img/orange.jpg"/><button data-toggle="popover" title="st. john">st. john's wort</button>
    </body></html>
    """
    p = tmp_path / "mini_flockhart.html"
    p.write_text(mini_html, encoding="utf-8")

    facts, audit = load_tier2_flockhart(p, db_names=db_names)
    assert audit["matched_buttons"] == 6
    assert audit["unmapped_entries_logged"] == 1  # st. john skipped cleanly without crash

    by_key = {(f.drug_name.lower(), f.role, f.target_canonical): f for f in facts}
    assert by_key[("ciprofloxacin", "inhibitor", "CYP1A2")].potency == "strong"
    assert by_key[("ciprofloxacin", "inhibitor", "CYP1A2")].evidence_grade == "clinical"

    ery = by_key[("erythromycin", "inhibitor", "CYP3A")]
    assert ery.potency == "moderate"
    assert ery.evidence_grade == "clinical"
    assert ery.target_specificity == "subfamily"

    assert by_key[("cimetidine", "inhibitor", "CYP2D6")].potency == "weak"
    assert by_key[("cimetidine", "inhibitor", "CYP2D6")].evidence_grade == "clinical"

    fluox = by_key[("fluoxetine", "inhibitor", "CYP2C9")]
    assert fluox.potency == ""
    assert fluox.evidence_grade == "in_vitro_only"
    assert fluox.effective_modality == "hedged"

    rif = by_key[("rifampicin", "inducer", "CYP2B6")]
    assert rif.drugbank_id == "DB01045"
    assert rif.potency == ""
    assert rif.evidence_grade == "tbd"
    assert rif.effective_modality == "hedged"

    midaz = by_key[("midazolam", "substrate", "CYP3A")]
    assert midaz.potency == "major_evidence"
    assert midaz.evidence_grade == "clinical"
    assert midaz.target_specificity == "subfamily"


def test_flockhart_ignores_nested_popover_tables(db_names: DrugBankNames) -> None:
    facts, audit = load_tier2_flockhart(resolve_path("raw", "flockhart_cyp_html"), db_names=db_names)
    assert audit["matched_buttons"] == 575
    assert len({f.drugbank_id for f in facts}) >= 330
    assert all(f.source_tier == TIER2_FLOCKHART for f in facts)
    # Ensure CYP2E1 is captured from Flockhart (not in FDA table)
    assert any(f.target_canonical == "CYP2E1" for f in facts)
    # Ensure no in_vitro_only or tbd entry carries a clinical potency string
    for f in facts:
        if f.evidence_grade in ("in_vitro_only", "tbd"):
            assert f.potency == ""


def test_chembl_loader_polarity_and_target_mapping(
    db_names: DrugBankNames,
    gene_index: GeneSymbolIndex,
) -> None:
    facts, audit = load_tier3_chembl(
        resolve_path("snapshots", "chembl_mechanisms_csv"),
        db_names=db_names,
        gene_index=gene_index,
    )
    assert len(facts) == 6094
    assert audit["total_rows"] == 6094
    assert len({f.drugbank_id for f in facts}) == 4390
    assert all(f.drugbank_id and f.role for f in facts)

    assert strip_chembl_action_suffix("Epidermal growth factor receptor erbB1 inhibitor", "INHIBITOR") == (
        "Epidermal growth factor receptor erbB1"
    )
    assert strip_chembl_action_suffix("Serotonin transporter inhibitor", "INHIBITOR") == "Serotonin transporter"

    neg_roles = {f.role for f in facts if f.polarity_group == "pd_neg"}
    pos_roles = {f.role for f in facts if f.polarity_group == "pd_pos"}
    assert {"inhibitor", "antagonist", "blocker"} <= neg_roles
    assert {"agonist", "activator", "opener"} <= pos_roles
    # Verify normalisation/HGNC cross-linking populated target_symbol for well-known targets
    symbols = {f.target_symbol for f in facts if f.target_symbol}
    assert {"PTGS2", "SLC6A4"} <= symbols


def test_drugbank_category_parser_potency_and_offsets() -> None:
    sent = (
        "Clarithromycin is part of Cytochrome P-450 CYP3A4 Inhibitors (strong) ; "
        "Cytochrome P-450 CYP3A4 Substrates ; "
        "Cytochrome P-450 CYP2C19 Inhibitors (strength unknown) ; "
        "Cytochrome P-450 Substrates ; "
        "P-glycoprotein inhibitors ; "
        "OATP1B1/SLCO1B1 Inhibitors ; "
        "UGT1A1 Substrates with a Narrow Therapeutic Index ; "
        "MATE 1 Inhibitors ; MATE inhibitors."
    )
    facts = parse_drugbank_category_sentence(
        record_id="primekg_df:DB01211:category:0",
        drug_id="DB01211",
        drug_name="Clarithromycin",
        sentence=sent,
    )
    by_key = {(f.target_canonical, f.role): f for f in facts}
    assert ("CYP3A4", "inhibitor") in by_key
    assert by_key[("CYP3A4", "inhibitor")].potency == "strong"
    assert by_key[("CYP3A4", "inhibitor")].target_specificity == "specific"

    assert ("CYP3A4", "substrate") in by_key
    assert by_key[("CYP2C19", "inhibitor")].potency == ""
    assert by_key[("CYP", "substrate")].target_specificity == "family"
    assert by_key[("ABCB1", "inhibitor")].target_family == "P-gp"
    assert by_key[("SLCO1B1", "inhibitor")].target_family == "OATP"
    assert by_key[("UGT1A1", "substrate")].target_family == "UGT"
    assert by_key[("SLC47A1", "inhibitor")].target_specificity == "specific"
    assert by_key[("MATE", "inhibitor")].target_specificity == "family"

    # Verify exact character offsets slice back to verbatim provenance_text
    for f in facts:
        assert sent[f.char_start : f.char_end] == f.provenance_text
        assert f.source_tier == TIER4A_DRUGBANK_CAT


def test_profile_text_extractor_negation_and_hedge_guards() -> None:
    # Negated sentence must be skipped
    neg = extract_profile_text_facts(
        "rec:1", "DB00001", "Atorvastatin", "Atorvastatin is not metabolized by CYP2D6."
    )
    assert neg == []

    # Sentence whose subject is another drug must be skipped
    other_subj = extract_profile_text_facts(
        "rec:2", "DB00001", "Atorvastatin", "Rifampin is a strong inducer of CYP3A4."
    )
    assert other_subj == []

    # In-vitro / hedged sentence must be marked hedged + in_vitro_only
    invitro = extract_profile_text_facts(
        "rec:3", "DB00001", "Atorvastatin", "Atorvastatin may inhibit CYP3A4 in vitro."
    )
    assert len(invitro) == 1
    assert invitro[0].role == "inhibitor"
    assert invitro[0].target_canonical == "CYP3A4"
    assert invitro[0].evidence_grade == "in_vitro_only"
    assert invitro[0].modality == "hedged"
    assert invitro[0].source_tier == TIER4B_PROFILE_TEXT

    # Clean subject-anchored primary substrate sentence
    pos = extract_profile_text_facts(
        "rec:4", "DB00001", "Atorvastatin", "It is primarily metabolized by CYP3A4."
    )
    assert len(pos) == 1
    assert pos[0].role == "substrate"
    assert pos[0].potency == "major_evidence"
    assert pos[0].modality == "asserted"


def test_ddinter_label_tier4c_clause_anchoring_and_consensus(db_names: DrugBankNames) -> None:
    # Use real DrugBank names: lorlatinib (DB12130), amiodarone (DB01118), erythromycin (DB00199), ketoconazole (DB01026)
    records = [
        # Pronoun-only sentence must NOT extract anything
        {
            "source_kind": "ddinter",
            "record_id": "ddinter:1:interaction:0",
            "drug_1": "amiodarone",
            "drug_2": "lorlatinib",
            "sentence": "It is primarily metabolized by CYP450 3A4.",
            "char_start": 0,
            "char_end": 41,
        },
        # Single-partner DDInter -> hedged (n_distinct_partners == 1)
        {
            "source_kind": "ddinter",
            "record_id": "ddinter:2:interaction:0",
            "drug_1": "ketoconazole",
            "drug_2": "amiodarone",
            "sentence": "Ketoconazole is a strong inhibitor of CYP3A4.",
            "char_start": 0,
            "char_end": 45,
        },
        # Two distinct partners in DDInter -> asserted (n_distinct_partners == 2)
        {
            "source_kind": "ddinter",
            "record_id": "ddinter:3:interaction:0",
            "drug_1": "amiodarone",
            "drug_2": "lorlatinib",
            "sentence": "Coadministration may increase concentrations of lorlatinib, which is metabolized primarily by CYP450 3A4.",
            "char_start": 0,
            "char_end": 105,
        },
        {
            "source_kind": "ddinter",
            "record_id": "ddinter:4:interaction:0",
            "drug_1": "erythromycin",
            "drug_2": "lorlatinib",
            "sentence": "Coadministration increases concentrations of lorlatinib, which is metabolized primarily by CYP450 3A4.",
            "char_start": 0,
            "char_end": 102,
        },
        # In-vitro sentence -> always hedged + in_vitro_only
        {
            "source_kind": "ddinter",
            "record_id": "ddinter:5:interaction:0",
            "drug_1": "amiodarone",
            "drug_2": "erythromycin",
            "sentence": "Erythromycin inhibits CYP2C9 in vitro.",
            "char_start": 0,
            "char_end": 38,
        },
        # DailyMed label sentence -> asserted even with 1 partner
        {
            "source_kind": "dailymed",
            "record_id": "dailymed:abc",
            "drug_1": "amiodarone",
            "drug_2": "erythromycin",
            "drugbank_1": db_names.resolve("amiodarone"),
            "drugbank_2": db_names.resolve("erythromycin"),
            "sentence": "Amiodarone inhibits CYP2C9.",
            "char_start": 0,
            "char_end": 27,
        },
        # Canonical DDInter "inhibition of <CYP> activity by <D>" & "which is primarily metabolized by the isoenzyme"
        {
            "source_kind": "ddinter",
            "record_id": "ddinter:6:interaction:0",
            "drug_1": "amiodarone",
            "drug_2": "macitentan",
            "sentence": "Coadministration with inhibitors of CYP450 3A4 may increase the plasma concentrations of macitentan, which is primarily metabolized by the isoenzyme.",
            "char_start": 0,
            "char_end": 149,
        },
        {
            "source_kind": "ddinter",
            "record_id": "ddinter:7:interaction:0",
            "drug_1": "erythromycin",
            "drug_2": "macitentan",
            "sentence": "The mechanism is decreased clearance due to inhibition of CYP450 3A4 activity by erythromycin.",
            "char_start": 0,
            "char_end": 94,
        },
    ]

    facts, _ = build_tier4c_from_records(records, db_names=db_names)
    lor_id = db_names.resolve("lorlatinib")
    keto_id = db_names.resolve("ketoconazole")
    amio_id = db_names.resolve("amiodarone")
    ery_id = db_names.resolve("erythromycin")
    mac_id = db_names.resolve("macitentan")
    assert all(x is not None for x in (lor_id, keto_id, amio_id, ery_id, mac_id))

    # Lorlatinib CYP3A4 substrate has 2 distinct partners -> asserted (no cross-drug bleed to amiodarone/erythromycin)
    lor_sub = [f for f in facts if f.drugbank_id == lor_id and f.role == "substrate" and f.target_canonical == "CYP3A4"]
    assert len(lor_sub) == 2
    assert all(f.n_distinct_partners == 2 and f.modality == "asserted" for f in lor_sub)
    assert not any(f.drugbank_id == amio_id and f.role == "substrate" for f in facts)

    # Macitentan back-referenced "by the isoenzyme" -> CYP3A4 substrate (hedged with 1 partner)
    mac_sub = [f for f in facts if f.drugbank_id == mac_id and f.role == "substrate" and f.target_canonical == "CYP3A4"]
    assert len(mac_sub) == 1
    assert mac_sub[0].potency == "major_evidence"
    assert mac_sub[0].modality == "hedged"

    # Erythromycin "inhibition of CYP450 3A4 activity by erythromycin" -> CYP3A4 inhibitor
    ery_3a4 = [f for f in facts if f.drugbank_id == ery_id and f.role == "inhibitor" and f.target_canonical == "CYP3A4"]
    assert len(ery_3a4) == 1

    # Ketoconazole CYP3A4 inhibitor has only 1 DDInter partner -> hedged
    keto_inh = [f for f in facts if f.drugbank_id == keto_id and f.role == "inhibitor" and f.target_canonical == "CYP3A4"]
    assert len(keto_inh) == 1
    assert keto_inh[0].n_distinct_partners == 1
    assert keto_inh[0].modality == "hedged"

    # Erythromycin in vitro -> in_vitro_only + hedged
    ery_inh = [f for f in facts if f.drugbank_id == ery_id and f.role == "inhibitor" and f.target_canonical == "CYP2C9"]
    assert len(ery_inh) == 1
    assert ery_inh[0].evidence_grade == "in_vitro_only"
    assert ery_inh[0].modality == "hedged"

    # Amiodarone DailyMed label -> asserted even with 1 partner
    amio_inh = [f for f in facts if f.drugbank_id == amio_id and f.role == "inhibitor" and f.target_canonical == "CYP2C9"]
    assert len(amio_inh) == 1
    assert amio_inh[0].modality == "asserted"


def test_ddinter_label_tier4c_leave_pair_out_filter() -> None:
    f_ab = RoleFact(
        fact_id=make_fact_id(TIER4C_DDINTER_LABEL, "DB00001", "inhibitor", "CYP3A4", "", "dd:ab"),
        drugbank_id="DB00001",
        drug_name="DrugA",
        domain="pk",
        role="inhibitor",
        polarity_group="pk_neg",
        target_canonical="CYP3A4",
        target_symbol="CYP3A4",
        target_name="CYP3A4",
        target_family="CYP",
        target_specificity="specific",
        potency="",
        evidence_grade="text_extracted",
        modality="asserted",
        source_tier=TIER4C_DDINTER_LABEL,
        provenance_id="dd:ab",
        provenance_text="DrugA inhibits CYP3A4.",
        char_start=0,
        char_end=22,
        source_pair_ids=("DB00001", "DB00002"),
        n_distinct_partners=2,
    )
    f_ax = RoleFact(
        fact_id=make_fact_id(TIER4C_DDINTER_LABEL, "DB00001", "inhibitor", "CYP3A4", "", "dd:ax"),
        drugbank_id="DB00001",
        drug_name="DrugA",
        domain="pk",
        role="inhibitor",
        polarity_group="pk_neg",
        target_canonical="CYP3A4",
        target_symbol="CYP3A4",
        target_name="CYP3A4",
        target_family="CYP",
        target_specificity="specific",
        potency="",
        evidence_grade="text_extracted",
        modality="asserted",
        source_tier=TIER4C_DDINTER_LABEL,
        provenance_id="dd:ax",
        provenance_text="DrugA inhibits CYP3A4.",
        char_start=0,
        char_end=22,
        source_pair_ids=("DB00001", "DB00099"),
        n_distinct_partners=2,
    )
    kb = UnifiedRoleKB([f_ab, f_ax])

    # Unfiltered returns both
    assert len(kb.facts_for("DB00001")) == 2
    # Excluding (DB00001, DB00002) or reversed (DB00002, DB00001) drops f_ab and retains f_ax
    kept = kb.facts_for("DB00001", exclude_pair=("DB00002", "DB00001"))
    assert [f.provenance_id for f in kept] == ["dd:ax"]


def test_same_pk_target_paralog_and_subfamily_semantics() -> None:
    assert same_pk_target("CYP3A", "CYP3A4") is True
    assert same_pk_target("CYP3A4", "CYP3A") is True
    assert same_pk_target("CYP3A", "CYP3A5") is True
    assert same_pk_target("CYP3A4", "CYP3A5") is False
    assert same_pk_target("CYP2C9", "CYP2C19") is False
    assert same_pk_target("CYP", "CYP3A4") is False
    assert same_pk_target("OATP1B", "SLCO1B1") is True
    assert same_pk_target("OATP1B", "SLCO1B3") is True
    assert same_pk_target("SLCO1B1", "SLCO1B3") is False
    assert same_pk_target("", "CYP3A4") is False


def test_kb_tier_filtering_is_pure_and_deterministic() -> None:
    f1 = RoleFact(
        fact_id=make_fact_id(TIER1_FDA, "DB001", "inhibitor", "CYP3A", "strong", "fda:1"),
        drugbank_id="DB001",
        drug_name="Alpha",
        domain="pk",
        role="inhibitor",
        polarity_group="pk_neg",
        target_canonical="CYP3A",
        target_symbol="",
        target_name="CYP3A",
        target_family="CYP",
        target_specificity="subfamily",
        potency="strong",
        evidence_grade="clinical",
        modality="asserted",
        source_tier=TIER1_FDA,
        provenance_id="fda:1",
        provenance_text="3A strong inhibitor",
        char_start=-1,
        char_end=-1,
    )
    f2 = RoleFact(
        fact_id=make_fact_id(TIER3_CHEMBL, "DB001", "antagonist", "CHEMBL204", "", "chembl:1"),
        drugbank_id="DB001",
        drug_name="Alpha",
        domain="pd",
        role="antagonist",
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
        provenance_text="Thrombin antagonist",
        char_start=-1,
        char_end=-1,
    )
    kb = UnifiedRoleKB([f1, f2])
    sub = kb.filter_tiers([TIER1_FDA])
    assert len(kb) == 2  # original untouched
    assert len(sub) == 1
    assert sub.facts[0].fact_id == f1.fact_id
    assert make_fact_id(TIER1_FDA, "DB001", "inhibitor", "CYP3A", "strong", "fda:1") == f1.fact_id


def test_kb_parquet_roundtrip(tmp_path: Path) -> None:
    f1 = RoleFact(
        fact_id=make_fact_id(TIER4C_DDINTER_LABEL, "DB00537", "inhibitor", "CYP1A2", "strong", "dd:1"),
        drugbank_id="DB00537",
        drug_name="Ciprofloxacin",
        domain="pk",
        role="inhibitor",
        polarity_group="pk_neg",
        target_canonical="CYP1A2",
        target_symbol="CYP1A2",
        target_name="CYP1A2",
        target_family="CYP",
        target_specificity="specific",
        potency="strong",
        evidence_grade="text_extracted",
        modality="asserted",
        source_tier=TIER4C_DDINTER_LABEL,
        provenance_id="dd:1",
        provenance_text="Ciprofloxacin is a strong inhibitor of CYP1A2.",
        char_start=0,
        char_end=46,
        source_pair_ids=("DB00537", "DB00999"),
        n_distinct_partners=3,
    )
    kb = UnifiedRoleKB([f1])
    out = save_role_kb(kb, tmp_path / "kb.parquet")
    loaded = load_role_kb(out)
    assert len(loaded) == 1
    assert loaded.facts[0] == f1


def test_kb_contains_zero_benchmark_labels() -> None:
    forbidden = {"label", "gold_label", "split", "super_split", "claim_id", "item_id", "verdict"}
    assert forbidden.isdisjoint(set(ROLE_KB_COLUMNS))
    for col in ROLE_KB_COLUMNS:
        assert "test" not in col.lower()
        assert "gold" not in col.lower()
