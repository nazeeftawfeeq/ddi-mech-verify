"""Curated Clinical Pharmacodynamic (PD) Axis Knowledge Base (Phase 4B+, v2).

Lifts two-hop PD composition from exact protein targets (`target_chembl_id`, which has near-zero
overlap across drug pairs because clinical PD DDIs act across *convergent physiological pathways*
rather than identical proteins) to a fixed, FDA/clinical-standard 13-axis PD taxonomy grounded in:
  1. DrugBank structured clinical categories (`drug_property_store.parquet`, `field == "category"`,
     preserving verbatim character offsets `(char_start, char_end)`).
  2. WHO ATC therapeutic classes (`dailymed_atc_lookup_csv`, mapped via exact `DrugBankNames`).

Design invariants:
  - Exact normalized category-name & ATC-prefix matching (zero fuzzy/substring leakage such as
    confusing "Non-Sedating" with sedatives or "Antifibrinolytic" with fibrinolytics).
  - Explicit `strength` separation (`"primary"` mechanism/DDI-list categories vs.
    `"secondary_side_effect"` broad adverse-event lists) so generic *"pharmacodynamic interaction"*
    claims require primary shared mechanisms on both drugs.
  - Zero module-level mutable global state; zero benchmark or test-set inspection.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from src.adjudication.label_store import DrugBankNames
from src.v2.paths import resolve_path
from src.v2.role_kb import RoleFact, make_fact_id

TIER4A_DRUGBANK_PD_AXIS = "tier4a_drugbank_pd_axis"
TIER4A_WHO_ATC_PD_AXIS = "tier4a_who_atc_pd_axis"

AXIS_HYPOGLYCEMIA = "HYPOGLYCEMIA"
AXIS_BLEEDING = "BLEEDING"
AXIS_QTC_PROLONGATION = "QTC_PROLONGATION"
AXIS_SEROTONERGIC = "SEROTONERGIC"
AXIS_CNS_DEPRESSION = "CNS_DEPRESSION"
AXIS_ANTICHOLINERGIC = "ANTICHOLINERGIC"
AXIS_HYPERKALEMIA = "HYPERKALEMIA"
AXIS_CARDIOVASCULAR_BP = "CARDIOVASCULAR_BP"
AXIS_CARDIOVASCULAR_HR = "CARDIOVASCULAR_HR"
AXIS_SEIZURE_THRESHOLD = "SEIZURE_THRESHOLD"
AXIS_NEPHROTOXICITY = "NEPHROTOXICITY"
AXIS_HEPATOTOXICITY = "HEPATOTOXICITY"
AXIS_MYELOSUPPRESSION = "MYELOSUPPRESSION"

ALL_PD_AXES: tuple[str, ...] = (
    AXIS_HYPOGLYCEMIA,
    AXIS_BLEEDING,
    AXIS_QTC_PROLONGATION,
    AXIS_SEROTONERGIC,
    AXIS_CNS_DEPRESSION,
    AXIS_ANTICHOLINERGIC,
    AXIS_HYPERKALEMIA,
    AXIS_CARDIOVASCULAR_BP,
    AXIS_CARDIOVASCULAR_HR,
    AXIS_SEIZURE_THRESHOLD,
    AXIS_NEPHROTOXICITY,
    AXIS_HEPATOTOXICITY,
    AXIS_MYELOSUPPRESSION,
)

# Exact normalized DrugBank category label -> (axis_id, axis_polarity, strength, modality)
# Every string below is verified against `drug_property_store.parquet` (`field == "category"`).
DRUGBANK_CATEGORY_TO_PD_AXIS: dict[str, tuple[str, str, str, str]] = {
    # 1. Hypoglycemia / Blood glucose regulation
    "blood glucose lowering agents": (AXIS_HYPOGLYCEMIA, "pos", "primary", "asserted"),
    "hypoglycemia-associated agents": (AXIS_HYPOGLYCEMIA, "pos", "primary", "asserted"),
    "hyperglycemia-associated agents": (AXIS_HYPOGLYCEMIA, "neg", "secondary_side_effect", "asserted"),
    # 2. Bleeding / Hemostasis
    "anticoagulants": (AXIS_BLEEDING, "pos", "primary", "asserted"),
    "miscellaneous anticoagulants": (AXIS_BLEEDING, "pos", "primary", "asserted"),
    "antiplatelet agents": (AXIS_BLEEDING, "pos", "primary", "asserted"),
    "platelet aggregation inhibitors excl": (AXIS_BLEEDING, "pos", "primary", "asserted"),
    "decreased platelet aggregation": (AXIS_BLEEDING, "pos", "primary", "asserted"),
    "fibrinolytic agents": (AXIS_BLEEDING, "pos", "primary", "asserted"),
    "antifibrinolytic agents": (AXIS_BLEEDING, "neg", "primary", "asserted"),
    # 3. QTc Prolongation
    "qtc prolonging agents": (AXIS_QTC_PROLONGATION, "pos", "primary", "asserted"),
    "highest risk qtc-prolonging agents": (AXIS_QTC_PROLONGATION, "pos", "primary", "asserted"),
    "moderate risk qtc-prolonging agents": (AXIS_QTC_PROLONGATION, "pos", "primary", "asserted"),
    "potential qtc-prolonging agents": (AXIS_QTC_PROLONGATION, "pos", "secondary_side_effect", "hedged"),
    # 4. Serotonergic toxicity
    "serotonergic drugs shown to increase risk of serotonin syndrome": (AXIS_SEROTONERGIC, "pos", "primary", "asserted"),
    # 5. CNS Depression / Sedation vs CNS Stimulation
    "central nervous system depressants": (AXIS_CNS_DEPRESSION, "pos", "primary", "asserted"),
    "hypnotics and sedatives": (AXIS_CNS_DEPRESSION, "pos", "primary", "asserted"),
    "benzodiazepine hypnotics and sedatives": (AXIS_CNS_DEPRESSION, "pos", "primary", "asserted"),
    "miscellaneous anxiolytics sedatives and hypnotics": (AXIS_CNS_DEPRESSION, "pos", "primary", "asserted"),
    "opioids": (AXIS_CNS_DEPRESSION, "pos", "primary", "asserted"),
    "opioid agonist": (AXIS_CNS_DEPRESSION, "pos", "primary", "asserted"),
    "high-risk opioids": (AXIS_CNS_DEPRESSION, "pos", "primary", "asserted"),
    "semi-synthetic opioids": (AXIS_CNS_DEPRESSION, "pos", "primary", "asserted"),
    "central nervous system stimulants": (AXIS_CNS_DEPRESSION, "neg", "primary", "asserted"),
    "opioid antagonists": (AXIS_CNS_DEPRESSION, "neg", "primary", "asserted"),
    # 6. Anticholinergic vs Cholinergic
    "anticholinergic agents": (AXIS_ANTICHOLINERGIC, "pos", "primary", "asserted"),
    "antimuscarinics antispasmodics": (AXIS_ANTICHOLINERGIC, "pos", "primary", "asserted"),
    "synthetic anticholinergics, quaternary ammonium compounds": (AXIS_ANTICHOLINERGIC, "pos", "primary", "asserted"),
    "synthetic anticholinergics, esters with tertiary amino group": (AXIS_ANTICHOLINERGIC, "pos", "primary", "asserted"),
    "cholinergic agents": (AXIS_ANTICHOLINERGIC, "neg", "primary", "asserted"),
    "cholinergic agonists": (AXIS_ANTICHOLINERGIC, "neg", "primary", "asserted"),
    # 7. Hyperkalemia / Potassium homeostasis
    "agents causing hyperkalemia": (AXIS_HYPERKALEMIA, "pos", "secondary_side_effect", "asserted"),
    "potassium-sparing diuretics": (AXIS_HYPERKALEMIA, "pos", "primary", "asserted"),
    "low-ceiling diuretics and potassium-sparing agents": (AXIS_HYPERKALEMIA, "pos", "primary", "asserted"),
    "non potassium sparing diuretics": (AXIS_HYPERKALEMIA, "neg", "primary", "asserted"),
    # 8. Cardiovascular Blood Pressure (Hypotensive/Antihypertensive vs Hypertensive/Vasoconstrictor)
    "antihypertensive agents": (AXIS_CARDIOVASCULAR_BP, "pos", "primary", "asserted"),
    "antihypertensive agents indicated for hypertension": (AXIS_CARDIOVASCULAR_BP, "pos", "primary", "asserted"),
    "hypotensive agents": (AXIS_CARDIOVASCULAR_BP, "pos", "primary", "asserted"),
    "vasodilating agents": (AXIS_CARDIOVASCULAR_BP, "pos", "primary", "asserted"),
    "peripheral vasodilators": (AXIS_CARDIOVASCULAR_BP, "pos", "primary", "asserted"),
    "direct vasodilators": (AXIS_CARDIOVASCULAR_BP, "pos", "primary", "asserted"),
    "vasoconstrictor agents": (AXIS_CARDIOVASCULAR_BP, "neg", "primary", "asserted"),
    "agents that produce hypertension": (AXIS_CARDIOVASCULAR_BP, "neg", "secondary_side_effect", "asserted"),
    # 9. Cardiovascular Heart Rate / Adrenergic Chronotropy & Bronchodilation
    "adrenergic beta-agonists": (AXIS_CARDIOVASCULAR_HR, "pos", "primary", "asserted"),
    "adrenergic beta-1 receptor agonists": (AXIS_CARDIOVASCULAR_HR, "pos", "primary", "asserted"),
    "adrenergic beta-2 receptor agonists": (AXIS_CARDIOVASCULAR_HR, "pos", "primary", "asserted"),
    "alpha-and beta-adrenergic agonists": (AXIS_CARDIOVASCULAR_HR, "pos", "primary", "asserted"),
    "non-selective beta-adrenergic agonists": (AXIS_CARDIOVASCULAR_HR, "pos", "primary", "asserted"),
    "xanthine derivatives": (AXIS_CARDIOVASCULAR_HR, "pos", "primary", "asserted"),
    "xanthines and adrenergics": (AXIS_CARDIOVASCULAR_HR, "pos", "primary", "asserted"),
    "agents producing tachycardia": (AXIS_CARDIOVASCULAR_HR, "pos", "secondary_side_effect", "asserted"),
    "adrenergic beta-antagonists": (AXIS_CARDIOVASCULAR_HR, "neg", "primary", "asserted"),
    "adrenergic beta-1 receptor antagonists": (AXIS_CARDIOVASCULAR_HR, "neg", "primary", "asserted"),
    "beta-blockers (beta1 selective)": (AXIS_CARDIOVASCULAR_HR, "neg", "primary", "asserted"),
    "bradycardia-causing agents": (AXIS_CARDIOVASCULAR_HR, "neg", "secondary_side_effect", "asserted"),
    # 10. Seizure Threshold Reduction
    "agents that reduce seizure threshold": (AXIS_SEIZURE_THRESHOLD, "pos", "secondary_side_effect", "asserted"),
    # 11. Nephrotoxicity
    "nephrotoxic agents": (AXIS_NEPHROTOXICITY, "pos", "secondary_side_effect", "asserted"),
    # 12. Hepatotoxicity
    "hepatotoxic agents": (AXIS_HEPATOTOXICITY, "pos", "secondary_side_effect", "asserted"),
    # 13. Myelosuppression / Immunosuppression
    "myelosuppressive agents": (AXIS_MYELOSUPPRESSION, "pos", "primary", "asserted"),
    "immunosuppressive agents": (AXIS_MYELOSUPPRESSION, "pos", "primary", "asserted"),
    "selective immunosuppressants": (AXIS_MYELOSUPPRESSION, "pos", "primary", "asserted"),
}

# Verified WHO ATC therapeutic class prefixes -> (axis_id, axis_polarity, strength, modality, label)
WHO_ATC_PREFIX_TO_PD_AXIS: tuple[tuple[str, str, str, str, str, str], ...] = (
    ("A10", AXIS_HYPOGLYCEMIA, "pos", "primary", "asserted", "ATC A10: Drugs used in diabetes"),
    ("B01A", AXIS_BLEEDING, "pos", "primary", "asserted", "ATC B01A: Antithrombotic agents"),
    ("B02AA", AXIS_BLEEDING, "neg", "primary", "asserted", "ATC B02AA: Antifibrinolytic amino acids"),
    ("C07", AXIS_CARDIOVASCULAR_HR, "neg", "primary", "asserted", "ATC C07: Beta blocking agents"),
    ("C07", AXIS_CARDIOVASCULAR_BP, "pos", "primary", "asserted", "ATC C07: Beta blocking agents (antihypertensive)"),
    ("R03A", AXIS_CARDIOVASCULAR_HR, "pos", "primary", "asserted", "ATC R03A: Adrenergics, inhalants"),
    ("R03CC", AXIS_CARDIOVASCULAR_HR, "pos", "primary", "asserted", "ATC R03CC: Selective beta-2-adrenoreceptor agonists"),
    ("R03DA", AXIS_CARDIOVASCULAR_HR, "pos", "primary", "asserted", "ATC R03DA: Xanthines"),
    ("C02", AXIS_CARDIOVASCULAR_BP, "pos", "primary", "asserted", "ATC C02: Antihypertensives"),
    ("C08", AXIS_CARDIOVASCULAR_BP, "pos", "primary", "asserted", "ATC C08: Calcium channel blockers"),
    ("C09", AXIS_CARDIOVASCULAR_BP, "pos", "primary", "asserted", "ATC C09: Agents acting on the renin-angiotensin system"),
    ("C03D", AXIS_HYPERKALEMIA, "pos", "primary", "asserted", "ATC C03D: Aldosterone antagonists / potassium-sparing"),
    ("N02A", AXIS_CNS_DEPRESSION, "pos", "primary", "asserted", "ATC N02A: Opioids"),
    ("N05BA", AXIS_CNS_DEPRESSION, "pos", "primary", "asserted", "ATC N05BA: Benzodiazepine derivatives"),
    ("N05C", AXIS_CNS_DEPRESSION, "pos", "primary", "asserted", "ATC N05C: Hypnotics and sedatives"),
    ("V03AB15", AXIS_CNS_DEPRESSION, "neg", "primary", "asserted", "ATC V03AB15: Naloxone (opioid antagonist)"),
    ("L04A", AXIS_MYELOSUPPRESSION, "pos", "primary", "asserted", "ATC L04A: Immunosuppressants"),
)

_CAT_PREFIX_RE = re.compile(r"^.+?\s+is\s+part\s+of\s+", re.IGNORECASE)
_WS_RE = re.compile(r"\s+")

# Claim-text endpoint alignment regexes (axis_id -> pattern)
_CLAIM_AXIS_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (AXIS_HYPOGLYCEMIA, re.compile(r"\b(?:hypoglyc[ae]mi(?:a|c)|hyperglyc[ae]mi(?:a|c)|blood\s+glucose|glyc[ae]mic|blood\s+sugar)\b", re.I)),
    (AXIS_BLEEDING, re.compile(r"\b(?:bleeding|h[ae]morrhag(?:e|ic)|anticoagul(?:ant|ation)|antiplatelet|coagulopathy|inr\b)\b", re.I)),
    (AXIS_QTC_PROLONGATION, re.compile(r"\b(?:qtc?|qt\s+interval|torsades|arrhythmi(?:a|as|c)|proarrhythmic)\b", re.I)),
    (AXIS_SEROTONERGIC, re.compile(r"\b(?:serotonin\s+syndrome|serotonergic)\b", re.I)),
    (AXIS_CNS_DEPRESSION, re.compile(r"\b(?:cns\s+depress(?:ion|ant)|central\s+nervous\s+system\s+depress|sedat(?:ion|ive)|drowsiness|somnolence|respiratory\s+depression)\b", re.I)),
    (AXIS_ANTICHOLINERGIC, re.compile(r"\b(?:anticholinergic|antimuscarinic|cholinergic\s+(?:effects?|antagonism|toxicity))\b", re.I)),
    (AXIS_HYPERKALEMIA, re.compile(r"\b(?:hyperkal[ae]mi(?:a|c)|serum\s+potassium|potassium\s+levels?)\b", re.I)),
    (AXIS_CARDIOVASCULAR_BP, re.compile(r"\b(?:blood\s+pressure|hypotens(?:ion|ive)|hypertens(?:ion|ive)|antihypertensive|vasodilat|vasoconstr|cardiovascular)\b", re.I)),
    (AXIS_CARDIOVASCULAR_HR, re.compile(r"\b(?:heart\s+rate|bradycardi(?:a|c)|tachycardi(?:a|c)|chronotrop|bronchodilat|beta[-\s]?adrenergic|cardiovascular)\b", re.I)),
    (AXIS_SEIZURE_THRESHOLD, re.compile(r"\b(?:seizure(?:s|\s+threshold)?|convulsion(?:s)?)\b", re.I)),
    (AXIS_NEPHROTOXICITY, re.compile(r"\b(?:nephrotox(?:icity|ic)|renal\s+(?:toxicity|injury|impairment)|kidney\s+(?:toxicity|injury))\b", re.I)),
    (AXIS_HEPATOTOXICITY, re.compile(r"\b(?:hepatotox(?:icity|ic)|liver\s+(?:toxicity|injury))\b", re.I)),
    (AXIS_MYELOSUPPRESSION, re.compile(r"\b(?:myelosuppress(?:ion|ive)|bone\s+marrow\s+suppression|immunosuppress(?:ion|ive)|neutropenia|pancytopenia|cytopenia)\b", re.I)),
)

_EXPLICIT_PD_INTERACTION_RE = re.compile(
    r"\b(?:pharmacodynamic\s+(?:interaction|effect|effects|synerg|antagon|overlap)|pd\s+interaction)\b",
    re.IGNORECASE,
)
_PD_AXIS_ANTAG_RE = re.compile(
    r"\b(?:antagoni[sz](?:e|es|ed|ing|istic)|counteract(?:s|ed|ing|ive)?|oppos(?:e|es|ed|ing)|"
    r"blunt(?:s|ed|ing)?|offset(?:s|ting)?|revers(?:e|es|ed|ing)|"
    r"reduc(?:e|es|ed|ing)\s+(?:the\s+)?(?:efficacy|effectiveness|therapeutic\s+effect|response)|"
    r"diminish(?:e|es|ed|ing)?\s+(?:the\s+)?(?:efficacy|effectiveness|response)|"
    r"altered\s+cardiovascular\s+response)\b",
    re.IGNORECASE,
)
_PD_AXIS_ADDITIVE_RE = re.compile(
    r"\b(?:additive|overlapping|combined|increas(?:e|es|ed|ing)\s+(?:the\s+)?risk\s+of|"
    r"heightened\s+risk\s+of|greater\s+risk\s+of|elevated\s+risk\s+of|enhanc(?:e|es|ed|ing)|"
    r"prolong(?:s|ed|ing)?|potentiate(?:s|d|ing)?|both\s+(?:cause|increase|prolong|depress|lower))\b",
    re.IGNORECASE,
)
_EXPLICIT_PK_MECHANISM_RE = re.compile(
    r"\b(?:plasma\s+(?:levels?|concentrations?)|serum\s+(?:levels?|concentrations?)|"
    r"blood\s+(?:levels?|concentrations?)|systemic\s+exposure|auc\b|cmax\b|"
    r"clearance|metabolism|metaboli[sz]ed|cytochrome|cyp\d|p-?gp\b|p-?glycoprotein|bcrp\b|oatp|pharmacokinetic)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class PDAxisFact:
    """One curated drug -> clinical PD axis membership fact with verbatim provenance."""

    fact_id: str
    drugbank_id: str
    drug_name: str
    axis_id: str
    axis_polarity: str        # "pos" | "neg"
    strength: str             # "primary" | "secondary_side_effect"
    modality: str             # "asserted" | "hedged"
    source_tier: str          # TIER4A_DRUGBANK_PD_AXIS | TIER4A_WHO_ATC_PD_AXIS
    provenance_id: str
    provenance_text: str
    char_start: int = -1
    char_end: int = -1

    def to_role_fact(self) -> RoleFact:
        """Convert to a `RoleFact` so two-premise provenance is uniform across all Task 5 rules."""
        return RoleFact(
            fact_id=self.fact_id,
            drugbank_id=self.drugbank_id,
            drug_name=self.drug_name,
            domain="pd_axis",
            role=f"axis_{self.axis_polarity}",
            polarity_group=f"pd_axis_{self.axis_polarity}",
            target_canonical=self.axis_id,
            target_symbol=self.axis_id,
            target_name=self.axis_id.lower().replace("_", " "),
            target_family="PD_AXIS",
            target_specificity="specific",
            potency=self.strength,
            evidence_grade="curated_database",
            modality=self.modality,
            source_tier=self.source_tier,
            provenance_id=self.provenance_id,
            provenance_text=self.provenance_text,
            char_start=self.char_start,
            char_end=self.char_end,
        )


@dataclass(frozen=True)
class ClaimedPDAxes:
    """Extracted clinical PD axis alignment metadata for a claim text."""

    axes: tuple[str, ...]
    relation_kind: str        # "additive_overlapping" | "antagonistic_counteractive" | "generic_pd" | ""
    is_generic_pd_only: bool
    has_pk_mechanism_cue: bool


def extract_claimed_pd_axes(claim_text: str) -> ClaimedPDAxes:
    """Deterministically detect claimed clinical PD axes and directional PD relation in `claim_text`."""
    text = _WS_RE.sub(" ", str(claim_text or "").strip())
    if not text:
        return ClaimedPDAxes((), "", False, False)

    has_pk = bool(_EXPLICIT_PK_MECHANISM_RE.search(text))
    matched: list[str] = []
    for axis_id, pat in _CLAIM_AXIS_PATTERNS:
        if pat.search(text):
            matched.append(axis_id)

    rel = ""
    if _PD_AXIS_ANTAG_RE.search(text):
        rel = "antagonistic_counteractive"
    elif _PD_AXIS_ADDITIVE_RE.search(text):
        rel = "additive_overlapping"
    elif _EXPLICIT_PD_INTERACTION_RE.search(text):
        rel = "generic_pd"

    is_generic_only = (len(matched) == 0) and bool(_EXPLICIT_PD_INTERACTION_RE.search(text))
    if is_generic_only and not rel:
        rel = "generic_pd"

    return ClaimedPDAxes(
        axes=tuple(matched),
        relation_kind=rel,
        is_generic_pd_only=is_generic_only,
        has_pk_mechanism_cue=has_pk,
    )


def _norm_cat(raw: str) -> str:
    return _WS_RE.sub(" ", str(raw or "").strip().rstrip(".")).lower()


def load_drugbank_pd_axis_facts(
    drug_property_parquet: Path | str,
    db_names: DrugBankNames | None = None,
) -> list[PDAxisFact]:
    """Extract verified clinical PD axis memberships from DrugBank structured categories."""
    df = pd.read_parquet(
        drug_property_parquet,
        columns=["record_id", "drug_id", "drug_name", "field", "sentence"],
    )
    cats = df[df["field"] == "category"]

    facts: list[PDAxisFact] = []
    seen: set[tuple[str, str, str, str]] = set()

    for row in cats.itertuples(index=False):
        dbid = str(row.drug_id or "").strip()
        sent = str(row.sentence or "")
        if not dbid or not sent:
            continue
        rec_id = str(row.record_id or "")
        dname = str(row.drug_name or "").strip() or (db_names.common.get(dbid, dbid) if db_names else dbid)

        m_pref = _CAT_PREFIX_RE.match(sent)
        body_start = m_pref.end() if m_pref else 0
        cursor = body_start
        for raw_chunk in sent[body_start:].split(";"):
            chunk_len = len(raw_chunk)
            stripped = raw_chunk.strip()
            if stripped:
                key = _norm_cat(stripped)
                mapping = DRUGBANK_CATEGORY_TO_PD_AXIS.get(key)
                if mapping is not None:
                    axis_id, pol, strength, mod = mapping
                    dedup_key = (dbid, axis_id, pol, strength)
                    if dedup_key not in seen:
                        seen.add(dedup_key)
                        lead_ws = len(raw_chunk) - len(raw_chunk.lstrip())
                        c_start = cursor + lead_ws
                        c_end = c_start + len(stripped)
                        prov_id = f"{rec_id}:{c_start}:{c_end}"
                        facts.append(
                            PDAxisFact(
                                fact_id=make_fact_id(
                                    TIER4A_DRUGBANK_PD_AXIS, dbid, f"axis_{pol}", axis_id, strength, prov_id
                                ),
                                drugbank_id=dbid,
                                drug_name=dname,
                                axis_id=axis_id,
                                axis_polarity=pol,
                                strength=strength,
                                modality=mod,
                                source_tier=TIER4A_DRUGBANK_PD_AXIS,
                                provenance_id=prov_id,
                                provenance_text=stripped,
                                char_start=c_start,
                                char_end=c_end,
                            )
                        )
            cursor += chunk_len + 1

    return facts


def load_who_atc_pd_axis_facts(
    atc_csv: Path | str,
    db_names: DrugBankNames,
) -> list[PDAxisFact]:
    """Extract verified clinical PD axis memberships from WHO ATC therapeutic codes."""
    path = Path(atc_csv)
    if not path.exists():
        return []
    df = pd.read_csv(path, dtype=str).fillna("")
    facts: list[PDAxisFact] = []
    seen: set[tuple[str, str, str, str]] = set()

    for row in df.itertuples(index=False):
        codes_raw = str(getattr(row, "atc_codes", "") or "").strip()
        if not codes_raw:
            continue
        # Resolve DrugBank ID via exact name match against DrugBankNames
        dbid = ""
        for cand_col in ("chembl_pref_name", "matched_query", "representative_names"):
            raw_val = str(getattr(row, cand_col, "") or "").strip()
            if not raw_val:
                continue
            for part in raw_val.split("|"):
                resolved = db_names.resolve(part.strip())
                if resolved:
                    dbid = resolved
                    break
            if dbid:
                break
        if not dbid:
            continue
        dname = db_names.common.get(dbid, dbid)

        codes = [c.strip().upper() for c in re.split(r"[|;,/\s]+", codes_raw) if c.strip()]
        for code in codes:
            for prefix, axis_id, pol, strength, mod, label in WHO_ATC_PREFIX_TO_PD_AXIS:
                if code.startswith(prefix):
                    dedup_key = (dbid, axis_id, pol, prefix)
                    if dedup_key in seen:
                        continue
                    seen.add(dedup_key)
                    prov_id = f"who_atc:{dbid}:{code}"
                    facts.append(
                        PDAxisFact(
                            fact_id=make_fact_id(
                                TIER4A_WHO_ATC_PD_AXIS, dbid, f"axis_{pol}", axis_id, strength, prov_id
                            ),
                            drugbank_id=dbid,
                            drug_name=dname,
                            axis_id=axis_id,
                            axis_polarity=pol,
                            strength=strength,
                            modality=mod,
                            source_tier=TIER4A_WHO_ATC_PD_AXIS,
                            provenance_id=prov_id,
                            provenance_text=f"{code} ({label})",
                            char_start=-1,
                            char_end=-1,
                        )
                    )
    return facts


class ClinicalPDAxisKB:
    """Immutable indexed container for drug -> clinical PD axis memberships."""

    def __init__(self, facts: Sequence[PDAxisFact]):
        self._facts: tuple[PDAxisFact, ...] = tuple(facts)
        by_drug: dict[str, list[PDAxisFact]] = defaultdict(list)
        for f in self._facts:
            by_drug[f.drugbank_id].append(f)
        self._by_drug: dict[str, tuple[PDAxisFact, ...]] = {k: tuple(v) for k, v in by_drug.items()}

    @property
    def facts(self) -> tuple[PDAxisFact, ...]:
        return self._facts

    def __len__(self) -> int:
        return len(self._facts)

    def unique_drugs(self) -> set[str]:
        return set(self._by_drug.keys())

    def facts_for(
        self,
        drugbank_id: str,
        *,
        axes: Iterable[str] | None = None,
        primary_only: bool = False,
    ) -> list[PDAxisFact]:
        rows = self._by_drug.get(drugbank_id, ())
        if not rows:
            return []
        axis_set = frozenset(axes) if axes is not None else None
        out: list[PDAxisFact] = []
        for f in rows:
            if axis_set is not None and f.axis_id not in axis_set:
                continue
            if primary_only and f.strength != "primary":
                continue
            out.append(f)
        return out

    @classmethod
    def load_default(cls, config_path: Path | str | None = None) -> "ClinicalPDAxisKB":
        db_names = DrugBankNames(resolve_path("raw", "drugbank_vocab_csv", config_path))
        f_db = load_drugbank_pd_axis_facts(
            resolve_path("processed", "drug_property_store", config_path),
            db_names=db_names,
        )
        f_atc = load_who_atc_pd_axis_facts(
            resolve_path("raw", "dailymed_atc_lookup_csv", config_path),
            db_names=db_names,
        )
        return cls([*f_db, *f_atc])
