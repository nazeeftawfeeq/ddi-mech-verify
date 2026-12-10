"""Unified Structured Pharmacological Role Knowledge Base (Phase 4, v2).

Unifies typed single-drug pharmacological facts across six provenance-tagged tiers:
  - Tier 1 (`tier1_fda`): FDA clinical CYP/transporter table (`419` rows, `222` DrugBank IDs).
  - Tier 2 (`tier2_flockhart`): Indiana University Flockhart CYP table (`575` entries, verified
    color-coded clinical potency vs. in-vitro-only / TBD distinction).
  - Tier 3 (`tier3_chembl`): ChEMBL 37 drug mechanisms (`6,094` rows, `4,390` DrugBank IDs;
    directional PD `action_type` mapped to canonical targets + HGNC symbols).
  - Tier 4a (`tier4a_drugbank_cat`): Structured DrugBank CYP/UGT/transporter categories from
    `drug_property_store.parquet` (`field == "category"`, exact character offsets + potency tags).
  - Tier 4b (`tier4b_profile_text`): Subject-anchored high-precision single-drug PK role
    extraction from `drug_property_store.parquet` prose with verbatim offsets and negation/hedge
    guards.
  - Tier 4c (`tier4c_ddinter_label`): Explicit drug-name-anchored single-drug PK roles extracted
    from `ddinter_evidence_store.parquet` and `label_evidence_store.parquet` with Leave-Pair-Out
    `source_pair_ids` provenance and `>= 2`-partner consensus gating.

Design invariants:
  - Zero module-level mutable global state (never touches `src.adjudication.v2_rules`).
  - Zero benchmark labels or test-set inspection anywhere in this module.
  - Pure, deterministic tier filtering and Leave-Pair-Out pair exclusion (`exclude_pair`).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from bs4 import BeautifulSoup

from src.adjudication.label_store import DrugBankNames, norm as norm_drug_name, strip_salt
from src.adjudication.normalisation import SPECIFIC as NORM_SPECIFIC
from src.adjudication.normalisation import resolve as resolve_pk_mention
from src.v2.paths import resolve_path

# ---------------------------------------------------------------------------
# Tier & Schema Constants
# ---------------------------------------------------------------------------

TIER1_FDA = "tier1_fda"
TIER2_FLOCKHART = "tier2_flockhart"
TIER3_CHEMBL = "tier3_chembl"
TIER4A_DRUGBANK_CAT = "tier4a_drugbank_cat"
TIER4B_PROFILE_TEXT = "tier4b_profile_text"
TIER4C_DDINTER_LABEL = "tier4c_ddinter_label"

ALL_TIERS: tuple[str, ...] = (
    TIER1_FDA,
    TIER2_FLOCKHART,
    TIER3_CHEMBL,
    TIER4A_DRUGBANK_CAT,
    TIER4B_PROFILE_TEXT,
    TIER4C_DDINTER_LABEL,
)

STRUCTURED_TIERS: frozenset[str] = frozenset(
    {TIER1_FDA, TIER2_FLOCKHART, TIER3_CHEMBL, TIER4A_DRUGBANK_CAT}
)

TIER_AUTHORITY_RANK: dict[str, int] = {
    TIER1_FDA: 1,
    TIER2_FLOCKHART: 2,
    TIER3_CHEMBL: 3,
    TIER4A_DRUGBANK_CAT: 4,
    TIER4B_PROFILE_TEXT: 5,
    TIER4C_DDINTER_LABEL: 6,
}

PK_ROLE_TO_POLARITY: dict[str, str] = {
    "inhibitor": "pk_neg",
    "inducer": "pk_pos",
    "substrate": "pk_sub",
}

CHEMBL_ACTION_MAP: dict[str, tuple[str, str]] = {
    # pd_neg
    "INHIBITOR": ("inhibitor", "pd_neg"),
    "ANTAGONIST": ("antagonist", "pd_neg"),
    "ALLOSTERIC ANTAGONIST": ("antagonist", "pd_neg"),
    "BLOCKER": ("blocker", "pd_neg"),
    "INVERSE AGONIST": ("inverse_agonist", "pd_neg"),
    "NEGATIVE ALLOSTERIC MODULATOR": ("negative_modulator", "pd_neg"),
    "NEGATIVE MODULATOR": ("negative_modulator", "pd_neg"),
    "ANTISENSE INHIBITOR": ("inhibitor", "pd_neg"),
    "RNAI INHIBITOR": ("inhibitor", "pd_neg"),
    "DEGRADER": ("negative_modulator", "pd_neg"),
    "DISRUPTING AGENT": ("negative_modulator", "pd_neg"),
    "SEQUESTERING AGENT": ("negative_modulator", "pd_neg"),
    "CHELATING AGENT": ("negative_modulator", "pd_neg"),
    # pd_pos
    "AGONIST": ("agonist", "pd_pos"),
    "ACTIVATOR": ("activator", "pd_pos"),
    "OPENER": ("opener", "pd_pos"),
    "PARTIAL AGONIST": ("partial_agonist", "pd_pos"),
    "POSITIVE ALLOSTERIC MODULATOR": ("positive_modulator", "pd_pos"),
    "POSITIVE MODULATOR": ("positive_modulator", "pd_pos"),
    "STABILISER": ("positive_modulator", "pd_pos"),
    "RELEASING AGENT": ("positive_modulator", "pd_pos"),
}

# Drug-metabolizing PK targets excluded from ChEMBL PD shared-target Rule C3
# (preserves therapeutic PD CYPs such as CYP19A1, CYP17A1, CYP51A1, CYP11B2).
PK_METABOLIZING_SYMBOLS: frozenset[str] = frozenset(
    {
        "CYP1A2",
        "CYP2A6",
        "CYP2B6",
        "CYP2C8",
        "CYP2C9",
        "CYP2C18",
        "CYP2C19",
        "CYP2D6",
        "CYP2E1",
        "CYP3A",
        "CYP3A4",
        "CYP3A5",
        "CYP3A7",
        "ABCB1",
        "ABCG2",
        "SLCO1B1",
        "SLCO1B3",
        "OATP1B",
        "OAT1",
        "OAT3",
        "SLC22A6",
        "SLC22A8",
        "OCT1",
        "OCT2",
        "SLC22A1",
        "SLC22A2",
        "SLC47A1",
        "SLC47A2",
        "ABCB11",
        "BSEP",
    }
)

_PK_TARGET_NAME_EXCLUDE_RE = re.compile(
    r"(?:^cytochrome\s+p[-\s]?450(?:\s+(?:1a2|2a6|2b6|2c8|2c9|2c18|2c19|2d6|2e1|3a\d?))?$"
    r"|\bp[-\s]?glycoprotein\b|\bmultidrug\s+resistance\s+protein\b"
    r"|\bbreast\s+cancer\s+resistance\s+protein\b"
    r"|\borganic\s+anion[-\s]transporting\s+polypeptide\s+1b"
    r"|\borganic\s+(?:anion|cation)\s+transporter\b"
    r"|\bmultidrug\s+and\s+toxin\s+extrusion\b"
    r"|\bbile\s+salt\s+export\s+pump\b"
    r"|\budp[-\s]?glucuronosyltransferase\b|\bugt\d[a-z]\d+\b)",
    re.IGNORECASE,
)

ROLE_KB_COLUMNS: tuple[str, ...] = (
    "fact_id",
    "drugbank_id",
    "drug_name",
    "domain",
    "role",
    "polarity_group",
    "target_canonical",
    "target_symbol",
    "target_name",
    "target_family",
    "target_specificity",
    "potency",
    "evidence_grade",
    "modality",
    "source_tier",
    "provenance_id",
    "provenance_text",
    "char_start",
    "char_end",
    "source_pair_id_1",
    "source_pair_id_2",
    "n_distinct_partners",
)

ROLE_KB_SUMMARY_COLUMNS: tuple[str, ...] = (
    "source_tier",
    "domain",
    "n_facts",
    "n_unique_drugs",
    "n_unique_targets",
    "n_clinical_grade",
    "n_in_vitro_or_tbd",
    "n_with_potency",
    "dev_drug_overlap",
    "dev_drug_coverage_rate",
    "unmapped_entries_logged",
)

_WS_RE = re.compile(r"\s+")


# ---------------------------------------------------------------------------
# Immutable RoleFact Dataclass
# ---------------------------------------------------------------------------


def make_fact_id(
    source_tier: str,
    drugbank_id: str,
    role: str,
    target_canonical: str,
    potency: str,
    provenance_id: str,
) -> str:
    payload = f"{source_tier}|{drugbank_id}|{role}|{target_canonical}|{potency}|{provenance_id}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class RoleFact:
    """One normalized, provenance-tracked pharmacological role fact."""

    fact_id: str
    drugbank_id: str
    drug_name: str
    domain: str
    role: str
    polarity_group: str
    target_canonical: str
    target_symbol: str
    target_name: str
    target_family: str
    target_specificity: str
    potency: str
    evidence_grade: str
    modality: str
    source_tier: str
    provenance_id: str
    provenance_text: str
    char_start: int
    char_end: int
    source_pair_ids: tuple[str, str] = ("", "")
    n_distinct_partners: int = 0

    @property
    def effective_modality(self) -> str:
        """Downgrade `in_vitro_only` and `tbd` premises to `hedged` for composition safety."""
        if self.evidence_grade in ("in_vitro_only", "tbd"):
            return "hedged"
        return self.modality

    def to_row(self) -> dict[str, Any]:
        return {
            "fact_id": self.fact_id,
            "drugbank_id": self.drugbank_id,
            "drug_name": self.drug_name,
            "domain": self.domain,
            "role": self.role,
            "polarity_group": self.polarity_group,
            "target_canonical": self.target_canonical,
            "target_symbol": self.target_symbol,
            "target_name": self.target_name,
            "target_family": self.target_family,
            "target_specificity": self.target_specificity,
            "potency": self.potency,
            "evidence_grade": self.evidence_grade,
            "modality": self.modality,
            "source_tier": self.source_tier,
            "provenance_id": self.provenance_id,
            "provenance_text": self.provenance_text,
            "char_start": int(self.char_start),
            "char_end": int(self.char_end),
            "source_pair_id_1": self.source_pair_ids[0],
            "source_pair_id_2": self.source_pair_ids[1],
            "n_distinct_partners": int(self.n_distinct_partners),
        }

    @classmethod
    def from_row(cls, row: dict[str, Any]) -> "RoleFact":
        p1 = str(row.get("source_pair_id_1") or "")
        p2 = str(row.get("source_pair_id_2") or "")
        return cls(
            fact_id=str(row["fact_id"]),
            drugbank_id=str(row["drugbank_id"]),
            drug_name=str(row.get("drug_name") or ""),
            domain=str(row["domain"]),
            role=str(row["role"]),
            polarity_group=str(row["polarity_group"]),
            target_canonical=str(row.get("target_canonical") or ""),
            target_symbol=str(row.get("target_symbol") or ""),
            target_name=str(row.get("target_name") or ""),
            target_family=str(row.get("target_family") or ""),
            target_specificity=str(row.get("target_specificity") or ""),
            potency=str(row.get("potency") or ""),
            evidence_grade=str(row.get("evidence_grade") or ""),
            modality=str(row.get("modality") or "asserted"),
            source_tier=str(row["source_tier"]),
            provenance_id=str(row.get("provenance_id") or ""),
            provenance_text=str(row.get("provenance_text") or ""),
            char_start=int(row.get("char_start", -1)),
            char_end=int(row.get("char_end", -1)),
            source_pair_ids=(p1, p2),
            n_distinct_partners=int(row.get("n_distinct_partners", 0)),
        )


# ---------------------------------------------------------------------------
# Target Matching & Normalization Helpers (§4.3)
# ---------------------------------------------------------------------------


def same_pk_target(a: str, b: str) -> bool:
    """Strict PK target match preserving paralog boundaries and CYP3A/OATP1B subfamily semantics."""
    if not a or not b:
        return False
    if a == b:
        return True
    if {a, b} <= {"CYP3A", "CYP3A4", "CYP3A5"} and "CYP3A" in (a, b):
        return True
    if {a, b} <= {"OATP1B", "SLCO1B1", "SLCO1B3"} and "OATP1B" in (a, b):
        return True
    return False


def is_pk_metabolizing_target(
    target_canonical: str,
    target_symbol: str = "",
    target_name: str = "",
) -> bool:
    """Return True if a target is a drug-metabolizing PK enzyme or transporter.

    Used by Rule C3 (ChEMBL PD shared-target composition) so two CYP/transporter inhibitors are
    never misclassified as a PD shared-target interaction, while preserving therapeutic PD CYPs
    such as CYP19A1 (aromatase), CYP17A1, CYP51A1, and CYP11B2.
    """
    for sym in (target_canonical, target_symbol):
        up = str(sym or "").strip().upper()
        if not up:
            continue
        if up in PK_METABOLIZING_SYMBOLS:
            return True
        if up.startswith("UGT") and len(up) >= 4:
            return True
        if up.startswith("MRP") and len(up) >= 4:
            return True
        if up in {"ABCC1", "ABCC2", "ABCC3", "ABCC4"}:
            return True
    if target_name and _PK_TARGET_NAME_EXCLUDE_RE.search(target_name.strip()):
        return True
    return False


def normalize_pd_phrase(text: str) -> str:
    """Normalize a pharmacological target phrase for exact/synonym matching."""
    s = str(text or "").strip().lower()
    if not s:
        return ""
    s = s.replace("-", " ").replace("/", " ")
    s = re.sub(r"[^\w\s]", " ", s)
    s = _WS_RE.sub(" ", s).strip()
    return s


def same_pd_target(
    claim_target_canonical: str,
    claim_target_surface: str,
    fact: RoleFact,
) -> bool:
    """Return True iff a claim's PD target matches a ChEMBL `RoleFact` target cleanly."""
    if fact.domain != "pd" or not fact.target_canonical:
        return False
    c_canon = str(claim_target_canonical or "").strip()
    c_surf = normalize_pd_phrase(claim_target_surface)
    f_canon = fact.target_canonical.strip()
    f_sym = fact.target_symbol.strip().upper()
    f_name = normalize_pd_phrase(fact.target_name)

    if c_canon and c_canon.upper() == f_canon.upper():
        return True
    if c_canon and f_sym and c_canon.upper() == f_sym:
        return True
    if c_surf and f_sym and len(f_sym) >= 2 and c_surf.upper() == f_sym:
        return True
    c_canon_norm = normalize_pd_phrase(c_canon)
    if c_canon_norm and len(c_canon_norm) >= 4 and f_name and c_canon_norm == f_name:
        return True
    if c_surf and len(c_surf) >= 4 and f_name and c_surf == f_name:
        return True
    return False


# ---------------------------------------------------------------------------
# HGNC + Gene Synonym Unambiguous Lookup (Zero External API Calls)
# ---------------------------------------------------------------------------


class GeneSymbolIndex:
    """Case-insensitive unambiguous target phrase -> HGNC symbol resolver."""

    def __init__(self, exact_map: dict[str, str]):
        self._map = exact_map

    @classmethod
    def load(
        cls,
        hgnc_tsv: Path | str | None = None,
        gene_synonym_json: Path | str | None = None,
    ) -> "GeneSymbolIndex":
        candidates: dict[str, set[str]] = defaultdict(set)
        entrez_to_symbol: dict[str, str] = {}

        if hgnc_tsv and Path(hgnc_tsv).exists():
            df = pd.read_csv(
                hgnc_tsv,
                sep="\t",
                usecols=["symbol", "name", "alias_symbol", "alias_name", "prev_symbol", "entrez_id"],
                dtype=str,
                low_memory=False,
            ).fillna("")
            for row in df.itertuples(index=False):
                sym = row[0].strip().upper()
                if not sym:
                    continue
                name = row[1].strip()
                alias_syms = row[2].strip()
                alias_names = row[3].strip()
                prev_syms = row[4].strip()
                entrez = row[5].strip()
                if entrez:
                    entrez_to_symbol[entrez] = sym
                candidates[normalize_pd_phrase(sym)].add(sym)
                if name:
                    candidates[normalize_pd_phrase(name)].add(sym)
                for chunk in (alias_syms, alias_names, prev_syms):
                    if not chunk:
                        continue
                    for part in chunk.strip('"').split("|"):
                        k = normalize_pd_phrase(part)
                        if k:
                            candidates[k].add(sym)

        if gene_synonym_json and Path(gene_synonym_json).exists() and entrez_to_symbol:
            raw = json.loads(Path(gene_synonym_json).read_text(encoding="utf-8"))
            for term, entries in raw.items():
                k = normalize_pd_phrase(term)
                if not k or len(k) < 3:
                    continue
                syms: set[str] = set()
                for item in entries:
                    if isinstance(item, list) and item:
                        entrez = str(item[0]).strip()
                        if entrez in entrez_to_symbol:
                            syms.add(entrez_to_symbol[entrez])
                if len(syms) == 1:
                    candidates[k].update(syms)

        # Keep strictly unambiguous 1-to-1 mappings (never guess across paralogs!).
        exact = {k: next(iter(v)) for k, v in candidates.items() if k and len(v) == 1}
        return cls(exact)

    def resolve(self, phrase: str) -> str:
        k = normalize_pd_phrase(phrase)
        if not k:
            return ""
        return self._map.get(k, "")


# ---------------------------------------------------------------------------
# Tier 1 — FDA Clinical CYP/Transporter Table (`tier1_fda`)
# ---------------------------------------------------------------------------


def load_tier1_fda(
    fda_csv: Path | str,
    db_names: DrugBankNames | None = None,
) -> tuple[list[RoleFact], dict[str, Any]]:
    df = pd.read_csv(fda_csv, dtype=str).fillna("")
    facts: list[RoleFact] = []
    unmapped = 0

    for row in df.itertuples(index=False):
        dbid = str(row.drugbank_id).strip()
        target = str(row.target).strip()
        role = str(row.role).strip().lower()
        if not dbid or not target or role not in PK_ROLE_TO_POLARITY:
            unmapped += 1
            continue

        fda_name = str(row.fda_name).strip()
        drug_name = str(row.drug_name).strip() or (db_names.common.get(dbid, fda_name) if db_names else fda_name)
        potency = str(row.potency).strip().lower()
        target_family = str(row.target_family).strip() or ("CYP" if target.startswith("CYP") else "TRANSPORTER")
        specificity = "subfamily" if target in {"CYP3A", "OATP1B"} else "specific"
        target_symbol = target if specificity == "specific" else ""
        fda_col = str(row.fda_column).strip()
        fda_cell = str(row.fda_cell).strip()
        prov_id = f"fda:{fda_name}:{fda_col}:{target}"

        facts.append(
            RoleFact(
                fact_id=make_fact_id(TIER1_FDA, dbid, role, target, potency, prov_id),
                drugbank_id=dbid,
                drug_name=drug_name,
                domain="pk",
                role=role,
                polarity_group=PK_ROLE_TO_POLARITY[role],
                target_canonical=target,
                target_symbol=target_symbol,
                target_name=target,
                target_family=target_family,
                target_specificity=specificity,
                potency=potency,
                evidence_grade="clinical",
                modality="asserted",
                source_tier=TIER1_FDA,
                provenance_id=prov_id,
                provenance_text=fda_cell,
                char_start=-1,
                char_end=-1,
            )
        )

    audit = {
        "source_tier": TIER1_FDA,
        "total_rows": len(df),
        "kept_facts": len(facts),
        "unmapped_entries_logged": unmapped,
    }
    return facts, audit


# ---------------------------------------------------------------------------
# Tier 2 — Flockhart CYP Table (`tier2_flockhart`)
# ---------------------------------------------------------------------------

_FLOCKHART_TITLE_RE = re.compile(
    r"^(.+?)\s*\(\s*(Substrate|Inhibitor|Inducer)\s*-\s*([0-9A-Za-z,/\s]+?)\s*\)$"
)

_FLOCKHART_COLOR_PERPETRATOR: dict[str, tuple[str, str]] = {
    "red.jpg": ("strong", "clinical"),
    "orange.jpg": ("moderate", "clinical"),
    "green.jpg": ("weak", "clinical"),
    "purple.jpg": ("", "in_vitro_only"),
    "blue.jpg": ("", "tbd"),
    "": ("", "curated_database"),
}

_FLOCKHART_COLOR_SUBSTRATE: dict[str, tuple[str, str]] = {
    "red.jpg": ("major_evidence", "clinical"),
    "orange.jpg": ("moderate_evidence", "clinical"),
    "green.jpg": ("weak_evidence", "clinical"),
    "purple.jpg": ("", "in_vitro_only"),
    "blue.jpg": ("", "tbd"),
    "": ("", "curated_database"),
}


def load_tier2_flockhart(
    html_path: Path | str,
    db_names: DrugBankNames,
) -> tuple[list[RoleFact], dict[str, Any]]:
    html = Path(html_path).read_text(encoding="utf-8", errors="replace")
    soup = BeautifulSoup(html, "html.parser")

    facts: list[RoleFact] = []
    seen_ids: set[str] = set()
    unmapped_entries: list[str] = []
    matched_buttons = 0

    for btn in soup.find_all("button", attrs={"data-toggle": "popover"}):
        # Strictly exclude any popover button nested inside a hidden popover content div.
        if btn.find_parent("div", class_="hidden") is not None:
            continue
        title = str(btn.get("title") or "").strip()
        m = _FLOCKHART_TITLE_RE.match(title)
        if not m:
            unmapped_entries.append(title or btn.get_text(" ", strip=True))
            continue
        matched_buttons += 1
        raw_drug = m.group(1).strip()
        role = m.group(2).strip().lower()
        iso_raw = _WS_RE.sub("", m.group(3).strip()).upper()

        prev_img = btn.find_previous_sibling("img")
        img_name = Path(str(prev_img.get("src"))).name.lower() if (prev_img and prev_img.get("src")) else ""

        color_map = _FLOCKHART_COLOR_SUBSTRATE if role == "substrate" else _FLOCKHART_COLOR_PERPETRATOR
        potency, evidence_grade = color_map.get(img_name, ("", "curated_database"))
        modality = "hedged" if evidence_grade in ("in_vitro_only", "tbd") else "asserted"

        if iso_raw in {"3A4/5", "3A4/3A5", "3A"}:
            target_canonical = "CYP3A"
            target_specificity = "subfamily"
            target_symbol = ""
        else:
            target_canonical = f"CYP{iso_raw}"
            target_specificity = "specific"
            target_symbol = target_canonical

        dbid = db_names.resolve(raw_drug)
        if not dbid:
            unmapped_entries.append(f"{raw_drug} ({role}-{iso_raw})")
            continue

        drug_name = db_names.common.get(dbid, raw_drug)
        prov_id = f"flockhart:{norm_drug_name(raw_drug)}:{role.capitalize()}-{iso_raw}"
        fid = make_fact_id(TIER2_FLOCKHART, dbid, role, target_canonical, potency, prov_id)
        if fid in seen_ids:
            continue
        seen_ids.add(fid)

        facts.append(
            RoleFact(
                fact_id=fid,
                drugbank_id=dbid,
                drug_name=drug_name,
                domain="pk",
                role=role,
                polarity_group=PK_ROLE_TO_POLARITY[role],
                target_canonical=target_canonical,
                target_symbol=target_symbol,
                target_name=target_canonical,
                target_family="CYP",
                target_specificity=target_specificity,
                potency=potency,
                evidence_grade=evidence_grade,
                modality=modality,
                source_tier=TIER2_FLOCKHART,
                provenance_id=prov_id,
                provenance_text=f"{title} [img={img_name or 'none'}]",
                char_start=-1,
                char_end=-1,
            )
        )

    audit = {
        "source_tier": TIER2_FLOCKHART,
        "matched_buttons": matched_buttons,
        "kept_facts": len(facts),
        "unmapped_entries_logged": len(unmapped_entries),
    }
    return facts, audit


# ---------------------------------------------------------------------------
# Tier 3 — ChEMBL 37 Drug Mechanisms (`tier3_chembl`)
# ---------------------------------------------------------------------------

_CHEMBL_TRAILING_ACTIONS: tuple[str, ...] = (
    "positive allosteric modulator",
    "negative allosteric modulator",
    "allosteric antagonist",
    "antisense inhibitor",
    "rnai inhibitor",
    "partial agonist",
    "inverse agonist",
    "positive modulator",
    "negative modulator",
    "hydrolytic enzyme",
    "proteolytic enzyme",
    "oxidative enzyme",
    "cross-linking agent",
    "cross linking agent",
    "disrupting agent",
    "sequestering agent",
    "chelating agent",
    "releasing agent",
    "binding agent",
    "reducing agent",
    "exogenous protein",
    "exogenous gene",
    "vaccine antigen",
    "inhibitor",
    "antagonist",
    "agonist",
    "blocker",
    "activator",
    "opener",
    "modulator",
    "stabiliser",
    "stabilizer",
    "substrate",
    "degrader",
)


def strip_chembl_action_suffix(mechanism_of_action: str, action_type: str = "") -> str:
    """Deterministically strip the trailing `action_type` phrase from ChEMBL `mechanism_of_action`."""
    text = _WS_RE.sub(" ", str(mechanism_of_action or "").strip())
    if not text:
        return ""
    low = text.lower()
    candidates = []
    if action_type:
        candidates.append(_WS_RE.sub(" ", action_type.strip().lower()))
    candidates.extend(_CHEMBL_TRAILING_ACTIONS)
    for suffix in candidates:
        if not suffix:
            continue
        if low.endswith(" " + suffix):
            return text[: -(len(suffix) + 1)].strip(" ,;-")
        if low == suffix:
            return ""
    return text


def load_tier3_chembl(
    chembl_csv: Path | str,
    db_names: DrugBankNames,
    gene_index: GeneSymbolIndex | None = None,
) -> tuple[list[RoleFact], dict[str, Any]]:
    df = pd.read_csv(chembl_csv, dtype=str).fillna("")
    facts: list[RoleFact] = []
    unmapped = 0

    for row in df.itertuples(index=False):
        dbid = str(row.drugbank_id).strip()
        if not dbid:
            unmapped += 1
            continue
        mec_id = str(row.mec_id).strip()
        moa = str(row.mechanism_of_action).strip()
        action_raw = str(row.action_type).strip().upper()
        target_chembl_id = str(row.target_chembl_id).strip()

        if action_raw in CHEMBL_ACTION_MAP:
            role, polarity_group = CHEMBL_ACTION_MAP[action_raw]
        elif action_raw:
            role = action_raw.lower().replace(" ", "_").replace("-", "_")
            polarity_group = "pd_neutral"
        else:
            role = "unknown"
            polarity_group = "pd_neutral"

        target_phrase = strip_chembl_action_suffix(moa, action_raw)
        target_name = target_phrase.lower()

        # Resolve target_symbol cleanly via normalisation.resolve() -> HGNC/gene synonyms.
        target_symbol = ""
        if target_phrase:
            pk_key = resolve_pk_mention(target_phrase)
            if pk_key is not None and pk_key.specificity == NORM_SPECIFIC:
                target_symbol = pk_key.canonical
            elif gene_index is not None:
                target_symbol = gene_index.resolve(target_phrase)

        target_canonical = target_chembl_id
        target_specificity = "specific" if target_chembl_id else "family"
        drug_name = db_names.common.get(dbid, dbid)
        prov_id = f"chembl:mec_{mec_id}"

        facts.append(
            RoleFact(
                fact_id=make_fact_id(TIER3_CHEMBL, dbid, role, target_canonical or f"mec_{mec_id}", "", prov_id),
                drugbank_id=dbid,
                drug_name=drug_name,
                domain="pd",
                role=role,
                polarity_group=polarity_group,
                target_canonical=target_canonical,
                target_symbol=target_symbol,
                target_name=target_name,
                target_family="PD_TARGET",
                target_specificity=target_specificity,
                potency="",
                evidence_grade="curated_database",
                modality="asserted",
                source_tier=TIER3_CHEMBL,
                provenance_id=prov_id,
                provenance_text=moa,
                char_start=-1,
                char_end=-1,
            )
        )

    audit = {
        "source_tier": TIER3_CHEMBL,
        "total_rows": len(df),
        "kept_facts": len(facts),
        "unmapped_entries_logged": unmapped,
    }
    return facts, audit


# ---------------------------------------------------------------------------
# Tier 4a — DrugBank Structured CYP/UGT/Transporter Categories (`tier4a_drugbank_cat`)
# ---------------------------------------------------------------------------

_CAT_PREFIX_RE = re.compile(r"^.+?\s+is\s+part\s+of\s+", re.IGNORECASE)

_CAT_CYP_SPECIFIC_RE = re.compile(
    r"^Cytochrome\s+P-?450\s+(?:CYP)?(1A2|2A6|2B6|2C8|2C9|2C18|2C19|2D6|2E1|3A4|3A5|3A7|3A)\s+"
    r"(Substrates?|Inhibitors?|Inducers?)"
    r"(?:\s+with\s+a\s+Narrow\s+Therapeutic\s+Index)?"
    r"(?:\s*\((strong|moderate|weak|strength\s+unknown)\))?$",
    re.IGNORECASE,
)

_CAT_CYP_FAMILY_RE = re.compile(
    r"^Cytochrome\s+P-?450\s+(?:Enzyme\s+)?(Substrates?|Inhibitors?|Inducers?)$",
    re.IGNORECASE,
)

_CAT_UGT_RE = re.compile(
    r"^UGT(\d+[A-Z]\d+)\s+(Substrates?|Inhibitors?|Inducers?)"
    r"(?:\s+with\s+a\s+Narrow\s+Therapeutic\s+Index)?$",
    re.IGNORECASE,
)

_CAT_TRANSPORTER_RULES: tuple[tuple[re.Pattern[str], str, str, str], ...] = (
    (re.compile(r"^P-glycoprotein\s+(Substrates?|Inhibitors?|Inducers?)(?:\s+with\s+a\s+Narrow\s+Therapeutic\s+Index)?$", re.IGNORECASE), "ABCB1", "P-gp", "specific"),
    (re.compile(r"^BCRP(?:/ABCG2)?\s+(Substrates?|Inhibitors?|Inducers?)(?:\s+with\s+a\s+Narrow\s+Therapeutic\s+Index)?$", re.IGNORECASE), "ABCG2", "BCRP", "specific"),
    (re.compile(r"^BSEP(?:/ABCB11)?\s+(Substrates?|Inhibitors?|Inducers?)(?:\s+with\s+a\s+Narrow\s+Therapeutic\s+Index)?$", re.IGNORECASE), "ABCB11", "BSEP", "specific"),
    (re.compile(r"^OATP1B1(?:/SLCO1B1)?\s+(Substrates?|Inhibitors?|Inducers?)(?:\s+with\s+a\s+Narrow\s+Therapeutic\s+Index)?$", re.IGNORECASE), "SLCO1B1", "OATP", "specific"),
    (re.compile(r"^OATP1B3(?:/SLCO1B3)?\s+(Substrates?|Inhibitors?|Inducers?)(?:\s+with\s+a\s+Narrow\s+Therapeutic\s+Index)?$", re.IGNORECASE), "SLCO1B3", "OATP", "specific"),
    (re.compile(r"^OAT1(?:/SLC22A6)?\s+(Substrates?|Inhibitors?|Inducers?)(?:\s+with\s+a\s+Narrow\s+Therapeutic\s+Index)?$", re.IGNORECASE), "OAT1", "OAT", "specific"),
    (re.compile(r"^OAT3(?:/SLC22A8)?\s+(Substrates?|Inhibitors?|Inducers?)(?:\s+with\s+a\s+Narrow\s+Therapeutic\s+Index)?$", re.IGNORECASE), "OAT3", "OAT", "specific"),
    (re.compile(r"^OCT1\s+(Substrates?|Inhibitors?|Inducers?)(?:\s+with\s+a\s+Narrow\s+Therapeutic\s+Index)?$", re.IGNORECASE), "OCT1", "OCT", "specific"),
    (re.compile(r"^OCT2\s+(Substrates?|Inhibitors?|Inducers?)(?:\s+with\s+a\s+Narrow\s+Therapeutic\s+Index)?$", re.IGNORECASE), "OCT2", "OCT", "specific"),
    (re.compile(r"^MATE\s*1\s+(Substrates?|Inhibitors?|Inducers?)(?:\s+with\s+a\s+Narrow\s+Therapeutic\s+Index)?$", re.IGNORECASE), "SLC47A1", "MATE", "specific"),
    (re.compile(r"^MATE\s*2(?:-?K)?\s+(Substrates?|Inhibitors?|Inducers?)(?:\s+with\s+a\s+Narrow\s+Therapeutic\s+Index)?$", re.IGNORECASE), "SLC47A2", "MATE", "specific"),
    (re.compile(r"^MATE\s+(Substrates?|Inhibitors?|Inducers?)$", re.IGNORECASE), "MATE", "MATE", "family"),
)


def _norm_cat_role(raw: str) -> str:
    low = raw.strip().lower()
    if low.startswith("substrate"):
        return "substrate"
    if low.startswith("inhibitor"):
        return "inhibitor"
    if low.startswith("inducer"):
        return "inducer"
    return ""


def parse_drugbank_category_sentence(
    record_id: str,
    drug_id: str,
    drug_name: str,
    sentence: str,
) -> list[RoleFact]:
    """Parse one DrugBank `field == "category"` sentence into typed `RoleFact` items with offsets."""
    if not sentence or not drug_id:
        return []
    m_pref = _CAT_PREFIX_RE.match(sentence)
    body_start = m_pref.end() if m_pref else 0
    body = sentence[body_start:]

    facts: list[RoleFact] = []
    seen_ids: set[str] = set()
    cursor = 0
    parts = body.split(";")

    for part in parts:
        raw_len = len(part)
        lead_ws = len(part) - len(part.lstrip())
        stripped = part.strip()
        item_clean = stripped.rstrip(".")
        item_start = body_start + cursor + lead_ws
        item_end = item_start + len(item_clean)
        cursor += raw_len + 1  # +1 for ';'

        if not item_clean:
            continue

        parsed: tuple[str, str, str, str, str] | None = None
        # (role, target_canonical, target_family, target_specificity, potency)
        m = _CAT_CYP_SPECIFIC_RE.match(item_clean)
        if m:
            iso = m.group(1).upper()
            role = _norm_cat_role(m.group(2))
            pot_raw = (m.group(3) or "").strip().lower()
            potency = pot_raw if pot_raw in {"strong", "moderate", "weak"} else ""
            target = f"CYP{iso}"
            spec = "subfamily" if target == "CYP3A" else "specific"
            parsed = (role, target, "CYP", spec, potency)
        else:
            m_fam = _CAT_CYP_FAMILY_RE.match(item_clean)
            if m_fam:
                parsed = (_norm_cat_role(m_fam.group(1)), "CYP", "CYP", "family", "")
            else:
                m_ugt = _CAT_UGT_RE.match(item_clean)
                if m_ugt:
                    parsed = (_norm_cat_role(m_ugt.group(2)), f"UGT{m_ugt.group(1).upper()}", "UGT", "specific", "")
                else:
                    for pat, canon, fam, spec in _CAT_TRANSPORTER_RULES:
                        mt = pat.match(item_clean)
                        if mt:
                            parsed = (_norm_cat_role(mt.group(1)), canon, fam, spec, "")
                            break

        if parsed is None:
            continue

        role, target_canonical, target_family, target_specificity, potency = parsed
        if role not in PK_ROLE_TO_POLARITY:
            continue
        prov_id = f"{record_id}:{item_start}:{item_end}"
        fid = make_fact_id(TIER4A_DRUGBANK_CAT, drug_id, role, target_canonical, potency, prov_id)
        if fid in seen_ids:
            continue
        seen_ids.add(fid)

        facts.append(
            RoleFact(
                fact_id=fid,
                drugbank_id=drug_id,
                drug_name=drug_name,
                domain="pk",
                role=role,
                polarity_group=PK_ROLE_TO_POLARITY[role],
                target_canonical=target_canonical,
                target_symbol=target_canonical if target_specificity == "specific" else "",
                target_name=target_canonical,
                target_family=target_family,
                target_specificity=target_specificity,
                potency=potency,
                evidence_grade="curated_database",
                modality="asserted",
                source_tier=TIER4A_DRUGBANK_CAT,
                provenance_id=prov_id,
                provenance_text=item_clean,
                char_start=item_start,
                char_end=item_end,
            )
        )

    return facts


def load_tier4a_drugbank_cat(
    drug_property_parquet: Path | str,
    db_names: DrugBankNames,
) -> tuple[list[RoleFact], dict[str, Any]]:
    df = pd.read_parquet(
        drug_property_parquet,
        columns=["record_id", "drug_id", "drug_name", "field", "sentence"],
    )
    cats = df[df["field"] == "category"]
    facts: list[RoleFact] = []
    for row in cats.itertuples(index=False):
        dbid = str(row.drug_id or "").strip()
        if not dbid:
            continue
        dname = db_names.common.get(dbid, str(row.drug_name or dbid))
        facts.extend(
            parse_drugbank_category_sentence(
                record_id=str(row.record_id),
                drug_id=dbid,
                drug_name=dname,
                sentence=str(row.sentence or ""),
            )
        )

    audit = {
        "source_tier": TIER4A_DRUGBANK_CAT,
        "category_rows_scanned": len(cats),
        "kept_facts": len(facts),
        "unmapped_entries_logged": 0,
    }
    return facts, audit


# ---------------------------------------------------------------------------
# Tier 4b — Subject-Anchored Verified Single-Drug Profile Prose (`tier4b_profile_text`)
# ---------------------------------------------------------------------------

_PROSE_PK_TOKEN_RE = re.compile(
    r"(?:(?:cytochrome\s+)?P[-\s]?450\s*[-]?\s*(?:1A2|2A6|2B6|2C8|2C9|2C18|2C19|2D6|2E1|3A4/5|3A4|3A5|3A7|3A)\b"
    r"|CYP\s*(?:450)?\s*[-]?\s*(?:1A2|2A6|2B6|2C8|2C9|2C18|2C19|2D6|2E1|3A4/5|3A4|3A5|3A7|3A)\b"
    r"|\bP[-\s]?gp\b|\bP[-\s]?glycoprotein\b|\bABCB1\b|\bMDR-?1\b"
    r"|\bBCRP\b|\bABCG2\b|\bOATP[-\s]?1B1\b|\bSLCO1B1\b|\bOATP[-\s]?1B3\b|\bSLCO1B3\b"
    r"|\bOAT[-\s]?1\b|\bOAT[-\s]?3\b|\bOCT[-\s]?1\b|\bOCT[-\s]?2\b"
    r"|\bMATE[-\s]?1\b|\bSLC47A1\b|\bMATE[-\s]?2-?K?\b|\bSLC47A2\b"
    r"|\bUGT\s*[-]?\s*(?:1A1|1A3|1A4|1A6|1A9|2B7|2B15)\b"
    r"|\bBSEP\b|\bABCB11\b)",
    re.IGNORECASE,
)

_CLAUSE_NEGATION_RE = re.compile(
    r"\b(?:not|no|neither|nor|without|minimal(?:ly)?|unlikely|never|cannot|can\s+not|"
    r"does\s+not|do\s+not|did\s+not|lacks?|lacking|non-?substrate|non-?inhibitor|non-?inducer)\b",
    re.IGNORECASE,
)

_HEDGE_RE = re.compile(
    r"\b(?:may|might|can|could|possibl[ey]|potential(?:ly)?|appears?\s+to|suggests?|"
    r"thought\s+to|believed\s+to|likely)\b",
    re.IGNORECASE,
)

_IN_VITRO_RE = re.compile(r"\bin\s+vitro\b", re.IGNORECASE)

_CLAUSE_BREAK_RE = re.compile(r"[.;]|,\s*(?:which|whereas|while|although|but|however)\b|\b(?:but|however|whereas|although)\b", re.IGNORECASE)

_PROFILE_SUBSTRATE_RE = re.compile(
    r"\b(?:is|are)\s+(?:also\s+)?(?:a\s+)?"
    r"(?:(?P<major1>primarily|predominantly|mainly|major|largely|exclusively|sensitive)\s+)?"
    r"(?:substrate\s+of|"
    r"(?:metaboli[sz]ed|biotransformed|cleared|eliminated|hydroly[sz]ed)\s+"
    r"(?:(?P<major2>primarily|predominantly|mainly|largely|exclusively)\s+)?(?:by|via|through)|"
    r"transported\s+(?:(?P<major3>primarily|predominantly|mainly)\s+)?by)\s+"
    r"(?P<span_text>[^.;]{3,140})",
    re.IGNORECASE,
)

_PROFILE_PERP_NOUN_RE = re.compile(
    r"\b(?:is|are|acts?\s+as)\s+(?:also\s+)?(?:a\s+|an\s+)?"
    r"(?:(?P<pot>strong|potent|moderate|weak|mild)\s+)?"
    r"(?P<role>inhibitor|inducer)\s+of\s+"
    r"(?P<span_text>[^.;]{3,140})",
    re.IGNORECASE,
)

_PROFILE_PERP_VERB_RE = re.compile(
    r"\b(?:(?:may|might|can|could)\s+)?"
    r"(?:(?P<pot>strongly|potently|moderately|weakly|mildly)\s+)?"
    r"(?P<role>inhibits?|induces?)\s+"
    r"(?P<span_text>[^.;]{3,140})",
    re.IGNORECASE,
)

_PRONOUN_SUBJECT_RE = re.compile(
    r"^(?:it|this\s+(?:drug|agent|compound|medication|medicine))\b",
    re.IGNORECASE,
)

_POTENCY_ADV_MAP: dict[str, str] = {
    "strong": "strong",
    "strongly": "strong",
    "potent": "strong",
    "potently": "strong",
    "moderate": "moderate",
    "moderately": "moderate",
    "weak": "weak",
    "weakly": "weak",
    "mild": "weak",
    "mildly": "weak",
}


def _extract_pk_targets_from_span(span_text: str) -> list[tuple[str, str, str]]:
    """Extract ordered unique `(target_canonical, target_family, target_specificity)` from a clause span."""
    cut = _CLAUSE_BREAK_RE.split(span_text, maxsplit=1)[0]
    found: list[tuple[str, str, str]] = []
    seen: set[str] = set()
    for m in _PROSE_PK_TOKEN_RE.finditer(cut):
        surf = m.group(0)
        if re.search(r"3A4/5\b", surf, re.IGNORECASE):
            item = ("CYP3A", "CYP", "subfamily")
        elif re.search(r"\bBSEP\b|\bABCB11\b", surf, re.IGNORECASE):
            item = ("ABCB11", "BSEP", "specific")
        else:
            key = resolve_pk_mention(surf)
            if key is None or key.specificity != NORM_SPECIFIC:
                continue
            spec = "subfamily" if key.canonical in {"CYP3A", "OATP1B"} else "specific"
            item = (key.canonical, key.family, spec)
        if item[0] not in seen:
            seen.add(item[0])
            found.append(item)
    return found


def _has_negation_before(sentence: str, match_start: int, max_tokens: int = 6) -> bool:
    prefix = sentence[:match_start]
    # Stop at previous clause punctuation so negation in an earlier unrelated clause doesn't leak.
    prefix = re.split(r"[.;:]", prefix)[-1]
    tokens = prefix.strip().split()
    window = " ".join(tokens[-max_tokens:])
    return bool(_CLAUSE_NEGATION_RE.search(window))


def _sentence_subject_matches_drug(sentence: str, drug_name: str) -> bool:
    s = sentence.strip()
    if not s:
        return False
    if _PRONOUN_SUBJECT_RE.match(s):
        return True
    s_low = s.lower()
    for cand in {norm_drug_name(drug_name), strip_salt(drug_name)}:
        if not cand or len(cand) < 3:
            continue
        if re.match(rf"^(?:the\s+)?{re.escape(cand)}(?![a-z0-9])", s_low):
            return True
    return False


def extract_profile_text_facts(
    record_id: str,
    drug_id: str,
    drug_name: str,
    sentence: str,
    char_start: int = 0,
    char_end: int = -1,
) -> list[RoleFact]:
    """Extract strict subject-anchored single-drug PK roles from one DrugBank profile sentence."""
    if not sentence or not drug_id:
        return []
    if not _PROSE_PK_TOKEN_RE.search(sentence):
        return []
    if not _sentence_subject_matches_drug(sentence, drug_name):
        return []

    is_in_vitro = bool(_IN_VITRO_RE.search(sentence))
    is_hedged = is_in_vitro or bool(_HEDGE_RE.search(sentence))
    evidence_grade = "in_vitro_only" if is_in_vitro else "text_extracted"
    modality = "hedged" if is_hedged else "asserted"
    actual_end = char_end if char_end >= 0 else char_start + len(sentence)

    raw_hits: list[tuple[str, str, str, str, str]] = []
    # (role, potency, target_canonical, target_family, target_specificity)

    for m in _PROFILE_SUBSTRATE_RE.finditer(sentence):
        if _has_negation_before(sentence, m.start()):
            continue
        if _CLAUSE_NEGATION_RE.search(m.group(0)[: m.start("span_text") - m.start()]):
            continue
        is_major = bool(m.group("major1") or m.group("major2") or m.group("major3"))
        pot = "major_evidence" if is_major else ""
        for tc, tf, ts in _extract_pk_targets_from_span(m.group("span_text")):
            raw_hits.append(("substrate", pot, tc, tf, ts))

    for pat in (_PROFILE_PERP_NOUN_RE, _PROFILE_PERP_VERB_RE):
        for m in pat.finditer(sentence):
            if _has_negation_before(sentence, m.start()):
                continue
            role_tok = m.group("role").lower()
            role = "inhibitor" if role_tok.startswith("inhibit") else "inducer"
            pot = _POTENCY_ADV_MAP.get((m.group("pot") or "").lower(), "")
            for tc, tf, ts in _extract_pk_targets_from_span(m.group("span_text")):
                raw_hits.append((role, pot, tc, tf, ts))

    facts: list[RoleFact] = []
    seen: set[tuple[str, str]] = set()
    for role, pot, tc, tf, ts in raw_hits:
        key = (role, tc)
        if key in seen:
            continue
        seen.add(key)
        prov_id = f"{record_id}:{role}:{tc}"
        facts.append(
            RoleFact(
                fact_id=make_fact_id(TIER4B_PROFILE_TEXT, drug_id, role, tc, pot, prov_id),
                drugbank_id=drug_id,
                drug_name=drug_name,
                domain="pk",
                role=role,
                polarity_group=PK_ROLE_TO_POLARITY[role],
                target_canonical=tc,
                target_symbol=tc if ts == "specific" else "",
                target_name=tc,
                target_family=tf,
                target_specificity=ts,
                potency=pot,
                evidence_grade=evidence_grade,
                modality=modality,
                source_tier=TIER4B_PROFILE_TEXT,
                provenance_id=prov_id,
                provenance_text=sentence.strip(),
                char_start=char_start,
                char_end=actual_end,
            )
        )
    return facts


def load_tier4b_profile_text(
    drug_property_parquet: Path | str,
    db_names: DrugBankNames,
) -> tuple[list[RoleFact], dict[str, Any]]:
    df = pd.read_parquet(
        drug_property_parquet,
        columns=["record_id", "drug_id", "drug_name", "field", "sentence", "char_start", "char_end"],
    )
    prose = df[df["field"].isin(["mechanism_of_action", "pharmacodynamics", "description"])]
    mask = prose["sentence"].str.contains(
        r"CYP|P-?450|P-?gp|P-?glycoprotein|ABCB1|BCRP|ABCG2|OATP|UGT|OAT[13]|OCT[12]|MATE|BSEP",
        case=False,
        regex=True,
        na=False,
    )
    cand = prose[mask]

    facts: list[RoleFact] = []
    seen_drug_role_target: set[tuple[str, str, str, str]] = set()
    for row in cand.itertuples(index=False):
        dbid = str(row.drug_id or "").strip()
        if not dbid:
            continue
        dname = db_names.common.get(dbid, str(row.drug_name or dbid))
        extracted = extract_profile_text_facts(
            record_id=str(row.record_id),
            drug_id=dbid,
            drug_name=dname,
            sentence=str(row.sentence or ""),
            char_start=int(row.char_start) if pd.notna(row.char_start) else 0,
            char_end=int(row.char_end) if pd.notna(row.char_end) else -1,
        )
        for f in extracted:
            dedup_key = (f.drugbank_id, f.role, f.target_canonical, f.modality)
            if dedup_key in seen_drug_role_target:
                continue
            seen_drug_role_target.add(dedup_key)
            facts.append(f)

    audit = {
        "source_tier": TIER4B_PROFILE_TEXT,
        "prose_rows_scanned": len(prose),
        "pk_candidate_rows": len(cand),
        "kept_facts": len(facts),
        "unmapped_entries_logged": 0,
    }
    return facts, audit


# ---------------------------------------------------------------------------
# Tier 4c — Leave-Pair-Out Verified Single-Drug DDInter & DailyMed Facts (`tier4c_ddinter_label`)
# ---------------------------------------------------------------------------

_PAIR_CLAUSE_SUBSTRATE_TAIL = (
    r"(?:,\s*(?:which|both\s+of\s+which)\s+(?:is|are|has\s+been\s+(?:found|shown|reported)\s+to\s+be)|"
    r"\s+(?:is|are|has\s+been\s+(?:found|shown|reported)\s+to\s+be))\s+"
    r"(?:also\s+)?(?:a\s+)?"
    r"(?:(?P<major1>primarily|predominantly|mainly|major|largely|exclusively|sensitive)\s+)?"
    r"(?:substrate\s+of|"
    r"(?:metaboli[sz]ed|biotransformed|cleared|eliminated)\s+"
    r"(?:(?P<major2>primarily|predominantly|mainly|largely|exclusively)\s+)?(?:by|via|through)|"
    r"transported\s+(?:(?P<major3>primarily|predominantly|mainly)\s+)?by)\s+"
    r"(?P<span_text>[^.;]{3,140})"
)

_PAIR_CLAUSE_PERP_NOUN_TAIL = (
    r",?\s+(?:which\s+(?:is|are)\s+|is\s+|are\s+)"
    r"(?:also\s+)?(?:a\s+|an\s+)?"
    r"(?:(?:known|modest)\s+)?"
    r"(?:(?P<pot>strong|potent|moderate|weak|mild)\s+)?"
    r"(?P<role>inhibitor|inducer)s?\s+of\s+"
    r"(?P<span_text>[^.;]{3,140})"
)

_PAIR_CLAUSE_PERP_VERB_TAIL = (
    r"\s+(?:(?:may|might|can|could|has\s+been\s+(?:shown|found)\s+to|is\s+known\s+to)\s+)?"
    r"(?:(?P<pot>strongly|potently|moderately|weakly|mildly)\s+)?"
    r"(?P<role>inhibits?|induces?)\s+"
    r"(?P<span_text>[^.;]{3,140})"
)

# Canonical DDInter mechanism templates (drug-name-anchored, zero cross-drug bleed):
# 1. "inhibition/induction of <CYP> activity by <D>"
_DDINTER_ACT_BY_PREFIX_RE = re.compile(
    r"\b(?P<role>inhibition|induction)\s+of\s+(?:(?:intestinal\s+and\s+hepatic|hepatic|intestinal|renal)\s+)?"
    r"(?P<span_text>[^.;]{3,90}?)\s+(?:activity\s+)?by\s+",
    re.IGNORECASE,
)
# 2. "inhibition/induction by <D> of <CYP>"
_DDINTER_BY_OF_TAIL_RE = (
    r"\s+of\s+(?:(?:intestinal\s+and\s+hepatic|hepatic|intestinal|renal)\s+)?"
    r"(?P<span_text>[^.;]{3,120})"
)
# 3. "Coadministration with [potent] inhibitors/inducers of <E> may ... concentrations of <D>, which is [primarily] metabolized by the/this isoenzyme"
_DDINTER_COADMIN_PREFIX_RE = re.compile(
    r"\bCoadministration\s+with\s+(?:(?:strong|potent|moderate|weak|known)\s+)?(?:inhibitors|inducers)\s+of\s+"
    r"(?:the\s+)?(?P<e_span>[^.;]{3,100}?)\s+may\s+(?:(?:significantly|markedly|substantially)\s+)?"
    r"(?:increase|decrease)\s+the\s+(?:(?:plasma|serum|blood)\s+)?(?:concentrations?|levels?|exposure)\s+of\s+",
    re.IGNORECASE,
)
_DDINTER_ISOENZYME_BACKREF_TAIL = (
    r"(?:\s+and\s+its\s+active\s+metabolites?)?,\s*(?:which|both\s+of\s+which)\s+"
    r"(?:is|are|has\s+been\s+(?:found|shown|reported)\s+to\s+be)\s+"
    r"(?:(?P<major>primarily|predominantly|mainly|largely|exclusively)\s+)?"
    r"(?:metaboli[sz]ed\s+(?:(?P<major2>primarily|predominantly|mainly|largely|exclusively)\s+)?by|"
    r"(?:a\s+)?substrate\s+of)\s+"
    r"(?:the|this|these)\s+(?:isoenzymes?|enzymes?|transporters?|pathways?)\b"
)

_PAIR_PK_PREFILTER_RE = re.compile(
    r"CYP|P-?450|P-?gp|P-?glycoprotein|ABCB1|BCRP|ABCG2|OATP|UGT|OAT[13]|OCT[12]|MATE|BSEP",
    re.IGNORECASE,
)

# Max distinct partner-pair witnesses kept per (drug, role, target) in unified_role_kb.parquet.
# Keeping up to 5 distinct pairs guarantees Leave-Pair-Out always retains cross-pair witnesses!
TIER4C_MAX_WITNESSES_PER_KEY = 5


def extract_pair_sentence_drug_roles(
    sentence: str,
    drug_name: str,
    other_drug_name: str,
) -> list[tuple[str, str, str, str, str, bool, bool]]:
    """Extract explicit drug-name-anchored PK roles for `drug_name` from a pair sentence.

    Never matches pronouns (`"It"`/`"This drug"`), rejects negated clauses, and rejects any match
    whose span crosses `other_drug_name`.

    Returns tuples of:
      `(role, potency, target_canonical, target_family, target_specificity, is_hedged_clause, is_in_vitro)`
    """
    d_clean = norm_drug_name(drug_name)
    if not sentence or len(d_clean) < 4:
        return []
    s_low = sentence.lower()
    if d_clean not in s_low:
        return []
    if not _PAIR_PK_PREFILTER_RE.search(sentence):
        return []

    other_clean = norm_drug_name(other_drug_name)
    d_esc = re.escape(drug_name.strip())
    anchor = rf"(?<![A-Za-z0-9]){d_esc}(?![A-Za-z0-9])"

    hits: list[tuple[str, str, str, str, str, bool, bool]] = []
    seen: set[tuple[str, str]] = set()
    is_in_vitro = bool(_IN_VITRO_RE.search(sentence))

    # 1. Substrate pattern
    for m in re.finditer(anchor + _PAIR_CLAUSE_SUBSTRATE_TAIL, sentence, re.IGNORECASE):
        full_seg = m.group(0)
        head_seg = full_seg[: m.start("span_text") - m.start()]
        if _CLAUSE_NEGATION_RE.search(head_seg):
            continue
        if other_clean and len(other_clean) >= 4 and other_clean in head_seg.lower():
            continue
        clause_span = _CLAUSE_BREAK_RE.split(m.group("span_text"), maxsplit=1)[0]
        if other_clean and len(other_clean) >= 4 and other_clean in clause_span.lower():
            continue
        is_major = bool(m.group("major1") or m.group("major2") or m.group("major3"))
        pot = "major_evidence" if is_major else ""
        hedged = is_in_vitro or bool(_HEDGE_RE.search(head_seg + " " + clause_span))
        for tc, tf, ts in _extract_pk_targets_from_span(clause_span):
            if ("substrate", tc) not in seen:
                seen.add(("substrate", tc))
                hits.append(("substrate", pot, tc, tf, ts, hedged, is_in_vitro))

    # 2. Perpetrator noun / verb patterns
    for tail in (_PAIR_CLAUSE_PERP_NOUN_TAIL, _PAIR_CLAUSE_PERP_VERB_TAIL):
        for m in re.finditer(anchor + tail, sentence, re.IGNORECASE):
            full_seg = m.group(0)
            head_seg = full_seg[: m.start("span_text") - m.start()]
            if _CLAUSE_NEGATION_RE.search(head_seg):
                continue
            if other_clean and len(other_clean) >= 4 and other_clean in head_seg.lower():
                continue
            clause_span = _CLAUSE_BREAK_RE.split(m.group("span_text"), maxsplit=1)[0]
            if other_clean and len(other_clean) >= 4 and other_clean in clause_span.lower():
                continue
            role_tok = m.group("role").lower()
            role = "inhibitor" if role_tok.startswith("inhibit") else "inducer"
            pot = _POTENCY_ADV_MAP.get((m.group("pot") or "").lower(), "")
            hedged = is_in_vitro or bool(_HEDGE_RE.search(head_seg + " " + clause_span))
            for tc, tf, ts in _extract_pk_targets_from_span(clause_span):
                if (role, tc) not in seen:
                    seen.add((role, tc))
                    hits.append((role, pot, tc, tf, ts, hedged, is_in_vitro))

    # 3. Canonical DDInter: "inhibition/induction of <E> activity by <D>"
    if "inhibition" in s_low or "induction" in s_low:
        for m in _DDINTER_ACT_BY_PREFIX_RE.finditer(sentence):
            tail_after = sentence[m.end() :]
            m_d = re.match(anchor, tail_after, re.IGNORECASE)
            if not m_d:
                continue
            seg = m.group(0) + m_d.group(0)
            if _CLAUSE_NEGATION_RE.search(seg):
                continue
            if other_clean and len(other_clean) >= 4 and other_clean in seg.lower():
                continue
            role = "inhibitor" if m.group("role").lower().startswith("inhibit") else "inducer"
            hedged = is_in_vitro or bool(_HEDGE_RE.search(seg))
            for tc, tf, ts in _extract_pk_targets_from_span(m.group("span_text")):
                if (role, tc) not in seen:
                    seen.add((role, tc))
                    hits.append((role, "", tc, tf, ts, hedged, is_in_vitro))

        # 4. Canonical DDInter: "inhibition/induction by <D> of <E>"
        if " by " in s_low:
            for m in re.finditer(
                r"\b(?P<role>inhibition|induction)\s+by\s+" + anchor + _DDINTER_BY_OF_TAIL_RE,
                sentence,
                re.IGNORECASE,
            ):
                seg = m.group(0)
                if _CLAUSE_NEGATION_RE.search(seg):
                    continue
                clause_span = _CLAUSE_BREAK_RE.split(m.group("span_text"), maxsplit=1)[0]
                if other_clean and len(other_clean) >= 4 and other_clean in clause_span.lower():
                    continue
                role = "inhibitor" if m.group("role").lower().startswith("inhibit") else "inducer"
                hedged = is_in_vitro or bool(_HEDGE_RE.search(seg))
                for tc, tf, ts in _extract_pk_targets_from_span(clause_span):
                    if (role, tc) not in seen:
                        seen.add((role, tc))
                        hits.append((role, "", tc, tf, ts, hedged, is_in_vitro))

    # 5. Canonical DDInter: "Coadministration with inhibitors/inducers of <E> may increase/decrease
    #    concentrations of <D>, which is [primarily] metabolized by the isoenzyme."
    if "coadministration" in s_low and ("isoenzyme" in s_low or "enzyme" in s_low or "transporter" in s_low):
        m_coad = _DDINTER_COADMIN_PREFIX_RE.search(sentence)
        if m_coad:
            rest = sentence[m_coad.end() :]
            m_back = re.match(anchor + _DDINTER_ISOENZYME_BACKREF_TAIL, rest, re.IGNORECASE)
            if m_back and not _CLAUSE_NEGATION_RE.search(m_back.group(0)):
                if not (other_clean and len(other_clean) >= 4 and other_clean in m_back.group(0).lower()):
                    is_major = bool(m_back.group("major") or m_back.group("major2"))
                    pot = "major_evidence" if is_major else ""
                    # Note: "may increase concentrations" hedges the DDI outcome, NOT the factual
                    # relative clause "which is primarily metabolized by the isoenzyme"; only mark
                    # hedged if the relative clause itself is hedged or sentence says "in vitro".
                    hedged = is_in_vitro or bool(_HEDGE_RE.search(m_back.group(0)))
                    for tc, tf, ts in _extract_pk_targets_from_span(m_coad.group("e_span")):
                        if ("substrate", tc) not in seen:
                            seen.add(("substrate", tc))
                            hits.append(("substrate", pot, tc, tf, ts, hedged, is_in_vitro))

    return hits


def build_tier4c_from_records(
    records: Iterable[dict[str, Any]],
    db_names: DrugBankNames,
    max_witnesses_per_key: int = TIER4C_MAX_WITNESSES_PER_KEY,
) -> tuple[list[RoleFact], dict[str, Any]]:
    """Build Leave-Pair-Out Tier 4c facts from an iterable of pair sentence records.

    Each record dict must contain: `source_kind` (`"dailymed"` or `"ddinter"`), `record_id`,
    `drug_1`, `drug_2`, `drugbank_1` (optional), `drugbank_2` (optional), `sentence`,
    `char_start`, `char_end`.
    """
    # Map unique drug names once to avoid repeated DrugBankNames lookups.
    name_cache: dict[str, str | None] = {}

    def _resolve_id(name: str, preset_id: str) -> str | None:
        if preset_id:
            return preset_id
        k = norm_drug_name(name)
        if k not in name_cache:
            name_cache[k] = db_names.resolve(name)
        return name_cache[k]

    # Group candidate witnesses by (drugbank_id, role, target_canonical).
    # Each witness: (source_priority, pair_ids, partner_id, rec_id, sentence, c_start, c_end,
    #                potency, target_family, target_specificity, hedged_clause, is_in_vitro, is_dailymed)
    grouped: dict[tuple[str, str, str], dict[tuple[str, str], tuple[Any, ...]]] = defaultdict(dict)
    n_scanned = 0
    n_unmapped_pairs = 0

    for rec in records:
        n_scanned += 1
        sent = str(rec.get("sentence") or "")
        if not sent or not _PAIR_PK_PREFILTER_RE.search(sent):
            continue
        d1 = str(rec.get("drug_1") or "").strip()
        d2 = str(rec.get("drug_2") or "").strip()
        id1 = _resolve_id(d1, str(rec.get("drugbank_1") or "").strip())
        id2 = _resolve_id(d2, str(rec.get("drugbank_2") or "").strip())
        if not id1 or not id2 or id1 == id2:
            n_unmapped_pairs += 1
            continue

        pair_ids: tuple[str, str] = (id1, id2) if id1 < id2 else (id2, id1)
        is_dailymed = str(rec.get("source_kind") or "") == "dailymed"
        src_prio = 0 if is_dailymed else 1
        rec_id = str(rec.get("record_id") or "")
        c_start = int(rec.get("char_start", -1))
        c_end = int(rec.get("char_end", -1))

        for focal_name, focal_id, other_name, other_id in ((d1, id1, d2, id2), (d2, id2, d1, id1)):
            hits = extract_pair_sentence_drug_roles(sent, focal_name, other_name)
            for role, pot, tc, tf, ts, hedged_clause, is_in_vitro in hits:
                key = (focal_id, role, tc)
                cand = (
                    src_prio,
                    1 if is_in_vitro else 0,
                    1 if hedged_clause else 0,
                    pair_ids,
                    other_id,
                    rec_id,
                    sent.strip(),
                    c_start,
                    c_end,
                    pot,
                    tf,
                    ts,
                    hedged_clause,
                    is_in_vitro,
                    is_dailymed,
                )
                prev = grouped[key].get(pair_ids)
                if prev is None or (cand[0], cand[1], cand[2], cand[5]) < (prev[0], prev[1], prev[2], prev[5]):
                    grouped[key][pair_ids] = cand

    facts: list[RoleFact] = []
    for (dbid, role, tc), pair_map in sorted(grouped.items()):
        witnesses = sorted(pair_map.values(), key=lambda x: (x[0], x[1], x[2], x[3], x[5]))
        distinct_partners = {w[4] for w in witnesses}
        n_partners = len(distinct_partners)
        has_dailymed = any(w[14] for w in witnesses)
        drug_name = db_names.common.get(dbid, dbid)

        for w in witnesses[:max_witnesses_per_key]:
            pair_ids = w[3]
            rec_id = w[5]
            sent = w[6]
            c_start = w[7]
            c_end = w[8]
            pot = w[9]
            tf = w[10]
            ts = w[11]
            hedged_clause = w[12]
            is_in_vitro = w[13]
            is_dailymed = w[14]

            if is_in_vitro:
                ev_grade = "in_vitro_only"
                modality = "hedged"
            elif hedged_clause:
                ev_grade = "text_extracted"
                modality = "hedged"
            elif is_dailymed or has_dailymed or n_partners >= 2:
                ev_grade = "text_extracted"
                modality = "asserted"
            else:
                ev_grade = "text_extracted"
                modality = "hedged"

            prov_id = f"{rec_id}:{role}:{tc}"
            facts.append(
                RoleFact(
                    fact_id=make_fact_id(TIER4C_DDINTER_LABEL, dbid, role, tc, pot, prov_id),
                    drugbank_id=dbid,
                    drug_name=drug_name,
                    domain="pk",
                    role=role,
                    polarity_group=PK_ROLE_TO_POLARITY[role],
                    target_canonical=tc,
                    target_symbol=tc if ts == "specific" else "",
                    target_name=tc,
                    target_family=tf,
                    target_specificity=ts,
                    potency=pot,
                    evidence_grade=ev_grade,
                    modality=modality,
                    source_tier=TIER4C_DDINTER_LABEL,
                    provenance_id=prov_id,
                    provenance_text=sent,
                    char_start=c_start,
                    char_end=c_end,
                    source_pair_ids=pair_ids,
                    n_distinct_partners=n_partners,
                )
            )

    audit = {
        "source_tier": TIER4C_DDINTER_LABEL,
        "pair_rows_scanned": n_scanned,
        "unmapped_entries_logged": n_unmapped_pairs,
        "unique_drug_role_target_keys": len(grouped),
        "kept_facts": len(facts),
    }
    return facts, audit


def load_tier4c_ddinter_label(
    ddinter_parquet: Path | str,
    label_parquet: Path | str,
    db_names: DrugBankNames,
) -> tuple[list[RoleFact], dict[str, Any]]:
    def _iter_records() -> Iterable[dict[str, Any]]:
        # 1. FDA DailyMed labels (highest-priority Tier 4c witnesses)
        lbl = pd.read_parquet(
            label_parquet,
            columns=["record_id", "drug_1", "drug_2", "drugbank_1", "drugbank_2", "sentence", "char_start", "char_end"],
        )
        lbl_mask = lbl["sentence"].str.contains(
            r"CYP|P-?450|P-?gp|P-?glycoprotein|ABCB1|BCRP|ABCG2|OATP|UGT|OAT[13]|OCT[12]|MATE|BSEP",
            case=False,
            regex=True,
            na=False,
        )
        for row in lbl[lbl_mask].itertuples(index=False):
            yield {
                "source_kind": "dailymed",
                "record_id": str(row.record_id),
                "drug_1": str(row.drug_1 or ""),
                "drug_2": str(row.drug_2 or ""),
                "drugbank_1": str(row.drugbank_1 or ""),
                "drugbank_2": str(row.drugbank_2 or ""),
                "sentence": str(row.sentence or ""),
                "char_start": int(row.char_start) if pd.notna(row.char_start) else -1,
                "char_end": int(row.char_end) if pd.notna(row.char_end) else -1,
            }

        # 2. DDInter evidence store (vectorized PK prefilter keeps runtime < 3s on 1.32M rows)
        ddi = pd.read_parquet(
            ddinter_parquet,
            columns=["record_id", "drug_1", "drug_2", "section", "sentence", "char_start", "char_end"],
        )
        ddi = ddi[ddi["section"] == "interaction"]
        ddi_mask = ddi["sentence"].str.contains(
            r"CYP|P-?450|P-?gp|P-?glycoprotein|ABCB1|BCRP|ABCG2|OATP|UGT|OAT[13]|OCT[12]|MATE|BSEP",
            case=False,
            regex=True,
            na=False,
        )
        for row in ddi[ddi_mask].itertuples(index=False):
            yield {
                "source_kind": "ddinter",
                "record_id": str(row.record_id),
                "drug_1": str(row.drug_1 or ""),
                "drug_2": str(row.drug_2 or ""),
                "drugbank_1": "",
                "drugbank_2": "",
                "sentence": str(row.sentence or ""),
                "char_start": int(row.char_start) if pd.notna(row.char_start) else -1,
                "char_end": int(row.char_end) if pd.notna(row.char_end) else -1,
            }

    return build_tier4c_from_records(_iter_records(), db_names=db_names)


# ---------------------------------------------------------------------------
# UnifiedRoleKB Container & Query API
# ---------------------------------------------------------------------------


class UnifiedRoleKB:
    """Immutable indexed container for unified pharmacological role facts across Tiers 1–4c."""

    def __init__(
        self,
        facts: Sequence[RoleFact],
        audits: dict[str, dict[str, Any]] | None = None,
    ):
        self._facts: tuple[RoleFact, ...] = tuple(facts)
        self.audits: dict[str, dict[str, Any]] = dict(audits or {})
        self._by_drug: dict[str, tuple[RoleFact, ...]] = {}
        self._pd_phrase_to_targets: dict[str, set[tuple[str, str, str]]] = defaultdict(set)

        by_drug_tmp: dict[str, list[RoleFact]] = defaultdict(list)
        for f in self._facts:
            by_drug_tmp[f.drugbank_id].append(f)
            if f.domain == "pd" and f.target_canonical:
                t_tuple = (f.target_canonical, f.target_symbol, f.target_name)
                if f.target_name:
                    self._pd_phrase_to_targets[normalize_pd_phrase(f.target_name)].add(t_tuple)
                if f.target_symbol:
                    self._pd_phrase_to_targets[normalize_pd_phrase(f.target_symbol)].add(t_tuple)

        self._by_drug = {k: tuple(v) for k, v in by_drug_tmp.items()}

    @property
    def facts(self) -> tuple[RoleFact, ...]:
        return self._facts

    def __len__(self) -> int:
        return len(self._facts)

    def unique_drugs(self, domain: str | None = None) -> set[str]:
        if domain is None:
            return set(self._by_drug.keys())
        return {f.drugbank_id for f in self._facts if f.domain == domain}

    def filter_tiers(self, tiers: Iterable[str]) -> "UnifiedRoleKB":
        """Pure filter returning a new `UnifiedRoleKB` restricted to `tiers`."""
        allowed = frozenset(tiers)
        filtered = [f for f in self._facts if f.source_tier in allowed]
        sub_audits = {k: v for k, v in self.audits.items() if k in allowed}
        return UnifiedRoleKB(filtered, audits=sub_audits)

    def facts_for(
        self,
        drugbank_id: str,
        *,
        domain: str | None = None,
        tiers: Iterable[str] | None = None,
        exclude_pair: tuple[str, str] | None = None,
    ) -> list[RoleFact]:
        """Return matching `RoleFact` rows for `drugbank_id`, with optional tier and Leave-Pair-Out filtering."""
        rows = self._by_drug.get(drugbank_id, ())
        if not rows:
            return []
        tier_set = frozenset(tiers) if tiers is not None else None
        excluded_sorted: tuple[str, str] | None = None
        if exclude_pair and exclude_pair[0] and exclude_pair[1]:
            a, b = exclude_pair
            excluded_sorted = (a, b) if a < b else (b, a)

        out: list[RoleFact] = []
        for f in rows:
            if domain is not None and f.domain != domain:
                continue
            if tier_set is not None and f.source_tier not in tier_set:
                continue
            if (
                excluded_sorted is not None
                and f.source_tier == TIER4C_DDINTER_LABEL
                and f.source_pair_ids == excluded_sorted
            ):
                continue
            out.append(f)
        return out

    def match_pd_facts(
        self,
        drugbank_id: str,
        target_canonical: str,
        target_surface: str = "",
        *,
        tiers: Iterable[str] | None = None,
    ) -> list[RoleFact]:
        """Return PD `RoleFact` rows for `drugbank_id` matching the given PD target."""
        pd_rows = self.facts_for(drugbank_id, domain="pd", tiers=tiers)
        return [f for f in pd_rows if same_pd_target(target_canonical, target_surface, f)]

    def resolve_pd_target(self, surface: str) -> tuple[str, str, str]:
        """Resolve a free-text PD target mention to `(target_canonical, target_symbol, target_name)`.

        Checks `normalisation.resolve()` for specific symbols (e.g. PTGS1/2, MAOA/B, SLC6A4), then
        exact unambiguous matches in the loaded ChEMBL target phrase/symbol index.
        """
        raw = str(surface or "").strip()
        if not raw:
            return ("", "", "")
        pk_key = resolve_pk_mention(raw)
        if pk_key is not None and pk_key.specificity == NORM_SPECIFIC:
            sym = pk_key.canonical
            matches = self._pd_phrase_to_targets.get(normalize_pd_phrase(sym), set())
            if len(matches) == 1:
                return next(iter(matches))
            return (sym, sym, normalize_pd_phrase(raw))

        norm_s = normalize_pd_phrase(raw)
        if not norm_s:
            return ("", "", "")
        matches = self._pd_phrase_to_targets.get(norm_s, set())
        if len(matches) == 1:
            return next(iter(matches))
        if len(matches) > 1:
            # Prefer a unique target_chembl_id if all share the same canonical target.
            canons = {m[0] for m in matches}
            if len(canons) == 1:
                return sorted(matches)[0]
        return ("", "", norm_s)

    def to_dataframe(self) -> pd.DataFrame:
        if not self._facts:
            return pd.DataFrame(columns=list(ROLE_KB_COLUMNS))
        df = pd.DataFrame([f.to_row() for f in self._facts], columns=list(ROLE_KB_COLUMNS))
        return df

    @classmethod
    def from_dataframe(cls, df: pd.DataFrame) -> "UnifiedRoleKB":
        facts = [RoleFact.from_row(rec) for rec in df.to_dict(orient="records")]
        return cls(facts)

    def build_summary_dataframe(self, dev_drug_ids: Iterable[str] | None = None) -> pd.DataFrame:
        """Build `results/v2/role_kb_summary.csv` conforming to §9.1."""
        dev_set = set(dev_drug_ids or ())
        n_dev = len(dev_set)

        by_tier_domain: dict[tuple[str, str], list[RoleFact]] = defaultdict(list)
        for f in self._facts:
            by_tier_domain[(f.source_tier, f.domain)].append(f)

        rows: list[dict[str, Any]] = []
        order = {t: i for i, t in enumerate(ALL_TIERS)}
        for (tier, domain), items in sorted(by_tier_domain.items(), key=lambda kv: (order.get(kv[0][0], 99), kv[0][1])):
            drugs = {f.drugbank_id for f in items}
            targets = {f.target_canonical for f in items if f.target_canonical}
            overlap = len(drugs & dev_set) if n_dev else 0
            cov_rate = (overlap / n_dev) if n_dev else 0.0
            unmapped = int(self.audits.get(tier, {}).get("unmapped_entries_logged", 0))
            rows.append(
                {
                    "source_tier": tier,
                    "domain": domain,
                    "n_facts": len(items),
                    "n_unique_drugs": len(drugs),
                    "n_unique_targets": len(targets),
                    "n_clinical_grade": sum(1 for f in items if f.evidence_grade == "clinical"),
                    "n_in_vitro_or_tbd": sum(1 for f in items if f.evidence_grade in ("in_vitro_only", "tbd")),
                    "n_with_potency": sum(1 for f in items if bool(f.potency)),
                    "dev_drug_overlap": overlap,
                    "dev_drug_coverage_rate": round(cov_rate, 4),
                    "unmapped_entries_logged": unmapped,
                }
            )

        # Add rolled-up ALL_PK and ALL_TIERS summary rows for easy inspection.
        for label, pred in (("ALL_PK", lambda f: f.domain == "pk"), ("ALL_TIERS", lambda f: True)):
            subset = [f for f in self._facts if pred(f)]
            drugs = {f.drugbank_id for f in subset}
            targets = {f.target_canonical for f in subset if f.target_canonical}
            overlap = len(drugs & dev_set) if n_dev else 0
            cov_rate = (overlap / n_dev) if n_dev else 0.0
            rows.append(
                {
                    "source_tier": label,
                    "domain": "pk" if label == "ALL_PK" else "all",
                    "n_facts": len(subset),
                    "n_unique_drugs": len(drugs),
                    "n_unique_targets": len(targets),
                    "n_clinical_grade": sum(1 for f in subset if f.evidence_grade == "clinical"),
                    "n_in_vitro_or_tbd": sum(1 for f in subset if f.evidence_grade in ("in_vitro_only", "tbd")),
                    "n_with_potency": sum(1 for f in subset if bool(f.potency)),
                    "dev_drug_overlap": overlap,
                    "dev_drug_coverage_rate": round(cov_rate, 4),
                    "unmapped_entries_logged": sum(
                        int(a.get("unmapped_entries_logged", 0)) for a in self.audits.values()
                    ),
                }
            )

        return pd.DataFrame(rows, columns=list(ROLE_KB_SUMMARY_COLUMNS))


# ---------------------------------------------------------------------------
# Save / Load / End-to-End Materialization
# ---------------------------------------------------------------------------


def save_role_kb(kb: UnifiedRoleKB, parquet_path: Path | str) -> Path:
    out = Path(parquet_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df = kb.to_dataframe()
    df.to_parquet(out, index=False)
    return out


def load_role_kb(parquet_path: Path | str | None = None, config_path: Path | str | None = None) -> UnifiedRoleKB:
    if parquet_path is None:
        parquet_path = resolve_path("v2_caches", "unified_role_kb_parquet", config_path)
    df = pd.read_parquet(parquet_path)
    return UnifiedRoleKB.from_dataframe(df)


def build_unified_role_kb(
    config_path: Path | str | None = None,
    include_tier4c: bool = True,
) -> UnifiedRoleKB:
    """Build the full Unified Pharmacological Role KB from paths declared in `config/paths.yaml`."""
    db_names = DrugBankNames(resolve_path("raw", "drugbank_vocab_csv", config_path))
    gene_index = GeneSymbolIndex.load(
        hgnc_tsv=resolve_path("raw", "hgnc_tsv", config_path),
        gene_synonym_json=resolve_path("processed", "gene_synonym_dict", config_path),
    )

    f1, a1 = load_tier1_fda(resolve_path("snapshots", "fda_enzyme_roles_csv", config_path), db_names=db_names)
    f2, a2 = load_tier2_flockhart(resolve_path("raw", "flockhart_cyp_html", config_path), db_names=db_names)
    f3, a3 = load_tier3_chembl(
        resolve_path("snapshots", "chembl_mechanisms_csv", config_path),
        db_names=db_names,
        gene_index=gene_index,
    )
    f4a, a4a = load_tier4a_drugbank_cat(resolve_path("processed", "drug_property_store", config_path), db_names=db_names)
    f4b, a4b = load_tier4b_profile_text(resolve_path("processed", "drug_property_store", config_path), db_names=db_names)

    all_facts: list[RoleFact] = [*f1, *f2, *f3, *f4a, *f4b]
    audits: dict[str, dict[str, Any]] = {
        TIER1_FDA: a1,
        TIER2_FLOCKHART: a2,
        TIER3_CHEMBL: a3,
        TIER4A_DRUGBANK_CAT: a4a,
        TIER4B_PROFILE_TEXT: a4b,
    }

    if include_tier4c:
        f4c, a4c = load_tier4c_ddinter_label(
            ddinter_parquet=resolve_path("processed", "ddinter_evidence_store", config_path),
            label_parquet=resolve_path("processed", "label_evidence_store", config_path),
            db_names=db_names,
        )
        all_facts.extend(f4c)
        audits[TIER4C_DDINTER_LABEL] = a4c

    return UnifiedRoleKB(all_facts, audits=audits)


def build_and_save_role_kb(
    dev_drug_ids: Iterable[str] | None = None,
    config_path: Path | str | None = None,
    include_tier4c: bool = True,
) -> tuple[UnifiedRoleKB, pd.DataFrame, Path, Path]:
    """Build, save `unified_role_kb.parquet`, and write `role_kb_summary.csv`."""
    kb = build_unified_role_kb(config_path=config_path, include_tier4c=include_tier4c)
    parquet_path = save_role_kb(kb, resolve_path("v2_caches", "unified_role_kb_parquet", config_path))
    summary_df = kb.build_summary_dataframe(dev_drug_ids=dev_drug_ids)
    summary_path = resolve_path("v2_results", "role_kb_summary_csv", config_path)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(summary_path, index=False)
    return kb, summary_df, parquet_path, summary_path
