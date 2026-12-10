"""Neuro-Symbolic Role-Consistency Verifier (Phase 4C, Task 6, v2).

Pairs structured claim frames (`ParsedClaimFrame` from `rule_parser`, `neural_parser`, or
`hybrid_parser`) with a 100% deterministic symbolic pharmacological reasoner over
`UnifiedRoleKB` (FDA CYP + Flockhart CYP + ChEMBL 37 + DrugBank categories + open-world
profile/DDInter dual-role guard).

Formal epistemic rules (§1.2 & §7.1):
  - Open-World Dual-Role Guard (applied unconditionally across ALL KB tiers `1–4c`):
    Never fire R1 or R3 when ANY curated tier attests `(drug_id, claimed_role, target)`,
    protecting valid co-existing dual-role drugs (e.g., CYP3A4 substrate + inhibitor).
    Never fire any conflict on family-only targets (`target_specificity == "family"`).
  - Rule R1 (`R1_PK_POLARITY`, `R1_PD_POLARITY`): Action polarity inversion on the exact same
    PK enzyme/transporter (`inhibitor` vs `inducer`) or ChEMBL 37 PD target (`pd_neg` vs `pd_pos`).
  - Rule R2 (`R2_CLINICAL_POTENCY`): Clinical potency-tier mismatch (`strong` vs `moderate` vs
    `weak`) using authoritative clinical hierarchy (`FDA CYP` & `Flockhart clinical` > `DrugBank`
    explicit tags) with conservative inter-database span guard. Hard-bans `tier4b_profile_text`,
    `tier4c_ddinter_label`, `in_vitro_only`, `tbd`, and unranked rows.
  - Rule R3 (`R3A_NON_SUBSTRATE_PERPETRATOR`, `R3B_DIFFERENT_PRIMARY_CYP`): Exclusivity /
    primary-pathway conflict for AFFIRMED exclusive substrate claims (`exclusivity == True`)
    with ZERO substrate attestations across ALL open-world tiers `1–4c`.
  - Rule R4 (`R4_STRUCTURED_SUPPORT`): Optional direct structured role support when an affirmed
    single-drug claim matches an authoritative curated KB fact with compatible potency and
    exclusivity ranking and no active R1/R2/R3 conflict.

Also provides deterministic neuro-symbolic integration precedence helpers (Policies P1 & P2)
shared by Sub-Phase 4C tests and Sub-Phase 4D integration.

Design invariants:
  - Zero module-level mutable global state; zero test-set leakage.
  - `tier4c_ddinter_label` is HARD-BANNED from triggering R1/R2/R3 conflicts and R4 support.
  - `tier4b_profile_text` is HARD-BANNED from R2 potency conflicts and R4 support, and only
    eligible for R1/R3 in explicit ablation configs.
"""

from __future__ import annotations

import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.v2.checkers import _CORE_METRIC_COLUMNS
from src.v2.claim_parser import ParsedClaimFrame
from src.v2.role_kb import (
    TIER1_FDA,
    TIER2_FLOCKHART,
    TIER3_CHEMBL,
    TIER4A_DRUGBANK_CAT,
    TIER4B_PROFILE_TEXT,
    TIER4C_DDINTER_LABEL,
    TIER_AUTHORITY_RANK,
    RoleFact,
    UnifiedRoleKB,
    same_pk_target,
)

# ---------------------------------------------------------------------------
# Verdicts, Rule IDs, Presets & Schema Constants
# ---------------------------------------------------------------------------

VERDICT_CONTRADICTED = "CONTRADICTED"
VERDICT_SUPPORTED = "SUPPORTED"
VERDICT_INSUFFICIENT = "INSUFFICIENT"

RULE_R1_PK_POLARITY = "R1_PK_POLARITY"
RULE_R1_PD_POLARITY = "R1_PD_POLARITY"
RULE_R2_CLINICAL_POTENCY = "R2_CLINICAL_POTENCY"
RULE_R3A_NON_SUBSTRATE_PERPETRATOR = "R3A_NON_SUBSTRATE_PERPETRATOR"
RULE_R3B_DIFFERENT_PRIMARY_CYP = "R3B_DIFFERENT_PRIMARY_CYP"
RULE_R4_STRUCTURED_SUPPORT = "R4_STRUCTURED_SUPPORT"

R2_MODE_STRICT = "R2_strict"
R2_MODE_EXTREME_ONLY = "R2_extreme_only"
_VALID_R2_MODES: frozenset[str] = frozenset({R2_MODE_STRICT, R2_MODE_EXTREME_ONLY})

# Integration precedence policies (§8.1)
POLICY_P1_ABSTAIN_OVERLAY = "abstain_overlay"
POLICY_P2_SYMBOLIC_OVERRIDE = "symbolic_conflict_override"

# Rule-set presets (§2 4C.2)
RULE_SET_PRESETS: dict[str, tuple[bool, bool, bool, bool, bool]] = {
    # name: (r1, r2, r3a, r3b, r4)
    "R1_only": (True, False, False, False, False),
    "R1_R2": (True, True, False, False, False),
    "R1_R2_R3a": (True, True, True, False, False),
    "R1_R2_R3": (True, True, True, True, False),
    "R1_R2_R3a_R4": (True, True, True, False, True),
    "R1_R2_R3_R4": (True, True, True, True, True),
}

# Conflict-triggering KB tier presets (§2 4C.2)
# NOTE: tier4c_ddinter_label is ALWAYS hard-banned from conflict triggers, while BOTH tier4b and
# tier4c are ALWAYS active in the open-world dual-role preservation guard.
ROLE_KB_CONFLICT_PRESETS: dict[str, tuple[str, ...]] = {
    "fda_chembl": (TIER1_FDA, TIER3_CHEMBL),
    "fda_flockhart_chembl": (TIER1_FDA, TIER2_FLOCKHART, TIER3_CHEMBL),
    "curated_structured_all": (
        TIER1_FDA,
        TIER2_FLOCKHART,
        TIER3_CHEMBL,
        TIER4A_DRUGBANK_CAT,
    ),
    "full_kb_plus_profile_4b": (
        TIER1_FDA,
        TIER2_FLOCKHART,
        TIER3_CHEMBL,
        TIER4A_DRUGBANK_CAT,
        TIER4B_PROFILE_TEXT,
    ),
}

CLINICAL_TIERS: frozenset[str] = frozenset({TIER1_FDA, TIER2_FLOCKHART})
STRUCTURED_SUPPORT_TIERS: frozenset[str] = frozenset(
    {TIER1_FDA, TIER2_FLOCKHART, TIER3_CHEMBL, TIER4A_DRUGBANK_CAT}
)
POTENCY_RANK: dict[str, int] = {"weak": 1, "moderate": 2, "strong": 3}
PRIMARY_SUBSTRATE_POTENCIES: frozenset[str] = frozenset(
    {"sensitive", "moderate_sensitive", "major_evidence"}
)

PD_NEG_ROLES: frozenset[str] = frozenset(
    {
        "inhibitor",
        "antagonist",
        "blocker",
        "inverse_agonist",
        "negative_allosteric_modulator",
        "negative_modulator",
    }
)
PD_POS_ROLES: frozenset[str] = frozenset(
    {
        "agonist",
        "activator",
        "opener",
        "inducer",
        "partial_agonist",
        "positive_allosteric_modulator",
        "positive_modulator",
    }
)
PD_NEUTRAL_ROLES: frozenset[str] = frozenset({"modulator", "binder"})

# Linguistic guard for R1_PD_POLARITY: downstream mediation ("suppresses X via receptor R")
# does not assert direct antagonism of receptor R.
_DIRECT_PD_ACTION_RE = re.compile(
    r"\b(?:inhibitors?|inhibits?|inhibiting|antagonists?|antagoni[sz]es?|antagoni[sz]ing|"
    r"blockers?|blocks?|blocking|agonists?|agoni[sz]es?|activators?|activates?|activating|"
    r"openers?|opens?|opening|stimulates?|stimulating|inverse\s+agonist)\b",
    re.IGNORECASE,
)
_MEDIATION_PREP_RE = re.compile(r"\b(?:via|through|mediated\s+by)\b", re.IGNORECASE)

_GREEK_TRANSLIT: dict[str, str] = {
    "α": " alpha ",
    "β": " beta ",
    "γ": " gamma ",
    "δ": " delta ",
    "ε": " epsilon ",
    "κ": " kappa ",
    "μ": " mu ",
    "σ": " sigma ",
}
_GREEK_DIGIT_RE = re.compile(r"\b(alpha|beta|gamma|delta|epsilon|kappa|mu|sigma)(\d+[a-z]?)\b")
_PLURAL_BIO_RE = re.compile(r"\b(receptor|channel|transporter|enzyme|kinase|synthase|protease)s\b")


def _biomed_pd_tokens(phrase: str) -> frozenset[str]:
    """Normalize a PD target phrase into exact subtype-preserving biomedical tokens.

    Handles standard Greek transliteration (`β2` -> `beta 2`, `μ` -> `mu`), singularization
    (`receptors` -> `receptor`), and word-order equivalence (`H1 histamine receptor` ==
    `histamine H1 receptor`) while strictly preserving every subtype token (`beta 1` != `beta 2`,
    `opioid receptor` != `mu opioid receptor`).
    """
    s = str(phrase or "").strip().lower()
    if not s:
        return frozenset()
    for ch, rep in _GREEK_TRANSLIT.items():
        if ch in s:
            s = s.replace(ch, rep)
    s = s.replace("-", " ").replace("/", " ")
    s = re.sub(r"[^\w\s]", " ", s)
    s = _GREEK_DIGIT_RE.sub(r"\1 \2", s)
    s = _PLURAL_BIO_RE.sub(r"\1", s)
    tokens = [t for t in s.split() if t and t != "the"]
    return frozenset(tokens)


def _match_pd_facts_strict(
    kb: UnifiedRoleKB,
    drug_id: str,
    target_canonical: str,
    target_surface: str,
) -> list[RoleFact]:
    """Match ChEMBL PD facts via exact `kb.match_pd_facts()` plus subtype-preserving token equality."""
    exact = kb.match_pd_facts(drug_id, target_canonical, target_surface)
    if exact:
        return exact
    claim_tokens_list = [
        toks
        for toks in (_biomed_pd_tokens(target_surface), _biomed_pd_tokens(target_canonical))
        if len(toks) >= 2
    ]
    if not claim_tokens_list:
        return []
    out: list[RoleFact] = []
    for f in kb.facts_for(drug_id, domain="pd"):
        if not f.target_name:
            continue
        f_toks = _biomed_pd_tokens(f.target_name)
        if len(f_toks) >= 2 and any(ct == f_toks for ct in claim_tokens_list):
            out.append(f)
    return out


_EVIDENCE_GRADE_RANK: dict[str, int] = {
    "clinical": 0,
    "curated_database": 1,
    "text_extracted": 2,
    "in_vitro_only": 3,
    "tbd": 4,
}

# Output CSV Schemas (§9.4, §9.5, §9.6)
ROLE_CONSISTENCY_EVAL_COLUMNS: tuple[str, ...] = (
    "experiment",
    "config_id",
    "kb_tiers",
    "parser_mode",
    "rule_set",
    "r2_mode",
    "is_dev_selected",
    "eval_split",
    "weight_col",
    *_CORE_METRIC_COLUMNS,
    "n_r1_pk_polarity",
    "n_r1_pd_polarity",
    "n_r2_potency",
    "n_r3a_non_sub_perp",
    "n_r3b_diff_primary_cyp",
    "n_r4_support",
    "n_dual_role_guarded",
    "sec_per_claim",
    "cost_usd_per_1k",
)

ROLE_CONSISTENCY_PREDICTIONS_COLUMNS: tuple[str, ...] = (
    "config_id",
    "claim_id",
    "split",
    "super_split",
    "claim_type",
    "label",
    "parser_mode",
    "drug_id",
    "claimed_role",
    "target_canonical",
    "potency",
    "exclusivity",
    "verdict",
    "accepted",
    "flagged",
    "rule_id",
    "dual_role_guarded",
    "kb_provenance_ids",
    "kb_provenance_summary",
    "latency_sec",
    "cost_usd",
)

REFUTABLE_CEILING_AUDIT_COLUMNS: tuple[str, ...] = (
    "system_id",
    "evidence_regime",
    "ceiling_set",
    "category",
    "n_items",
    "n_flagged",
    "recall",
    "recall_ci_low",
    "recall_ci_high",
)


# ---------------------------------------------------------------------------
# Configuration & Verdict Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RoleConsistencyConfig:
    """Explicit, immutable configuration for Task 6 role-consistency verification."""

    config_id: str
    kb_tier_name: str = "curated_structured_all"
    kb_tiers: tuple[str, ...] = ROLE_KB_CONFLICT_PRESETS["curated_structured_all"]
    parser_mode: str = "hybrid"
    rule_set: str = "R1_R2_R3a"
    r2_mode: str = R2_MODE_STRICT
    enable_r1: bool = True
    enable_r2: bool = True
    enable_r3a: bool = True
    enable_r3b: bool = False
    enable_r4: bool = False

    def __post_init__(self) -> None:
        if self.r2_mode not in _VALID_R2_MODES:
            raise ValueError(f"Unsupported r2_mode: {self.r2_mode!r}")

    @classmethod
    def from_preset(
        cls,
        *,
        kb_tier_name: str = "curated_structured_all",
        parser_mode: str = "hybrid",
        rule_set: str = "R1_R2_R3a",
        r2_mode: str = R2_MODE_STRICT,
    ) -> "RoleConsistencyConfig":
        if kb_tier_name not in ROLE_KB_CONFLICT_PRESETS:
            raise ValueError(f"Unknown kb_tier_name: {kb_tier_name!r}")
        if rule_set not in RULE_SET_PRESETS:
            raise ValueError(f"Unknown rule_set: {rule_set!r}")
        if r2_mode not in _VALID_R2_MODES:
            raise ValueError(f"Unknown r2_mode: {r2_mode!r}")

        r1, r2, r3a, r3b, r4 = RULE_SET_PRESETS[rule_set]
        cid = f"{kb_tier_name}__{parser_mode}__{rule_set}__{r2_mode}"
        return cls(
            config_id=cid,
            kb_tier_name=kb_tier_name,
            kb_tiers=ROLE_KB_CONFLICT_PRESETS[kb_tier_name],
            parser_mode=parser_mode,
            rule_set=rule_set,
            r2_mode=r2_mode,
            enable_r1=r1,
            enable_r2=r2,
            enable_r3a=r3a,
            enable_r3b=r3b,
            enable_r4=r4,
        )


@dataclass(frozen=True)
class RoleConsistencyVerdict:
    """Symbolic role-consistency verdict with full KB provenance."""

    claim_id: str
    verdict: str = VERDICT_INSUFFICIENT
    accepted: bool = False
    flagged: bool = False
    rule_id: str = ""
    dual_role_guarded: bool = False
    kb_provenance_ids: str = ""
    kb_provenance_summary: str = ""
    notes: str = ""
    latency_sec: float = 0.0
    cost_usd: float = 0.0


# ---------------------------------------------------------------------------
# Role Compatibility & Authority Ranking Helpers
# ---------------------------------------------------------------------------


def canonical_pk_role(role: str) -> str:
    """Normalize a claimed PK role (`blocker` -> `inhibitor`)."""
    r = str(role or "").strip().lower()
    if r == "blocker":
        return "inhibitor"
    return r


def claimed_pd_polarity(role: str) -> str:
    """Map a claimed PD role onto `pd_neg`, `pd_pos`, `pd_neutral`, or `""`."""
    r = str(role or "").strip().lower()
    if r in PD_NEG_ROLES:
        return "pd_neg"
    if r in PD_POS_ROLES:
        return "pd_pos"
    if r in PD_NEUTRAL_ROLES:
        return "pd_neutral"
    return ""


def roles_compatible(kb_fact: RoleFact, claimed_role: str, target_domain: str) -> bool:
    """Return True if `kb_fact` attests a role compatible with `claimed_role`."""
    if target_domain == "pk":
        return kb_fact.role == canonical_pk_role(claimed_role)
    if target_domain == "pd":
        c_role = str(claimed_role or "").strip().lower()
        if kb_fact.role == c_role:
            return True
        c_pol = claimed_pd_polarity(c_role)
        if c_pol in ("pd_neg", "pd_pos") and kb_fact.polarity_group == c_pol:
            return True
        return False
    return False


def _sort_facts_by_authority(facts: Sequence[RoleFact]) -> list[RoleFact]:
    """Deterministically sort KB facts preferring highest clinical/curated authority."""
    return sorted(
        facts,
        key=lambda f: (
            TIER_AUTHORITY_RANK.get(f.source_tier, 99),
            _EVIDENCE_GRADE_RANK.get(f.evidence_grade, 99),
            0 if f.potency in ("strong", "sensitive", "major_evidence") else (
                1 if f.potency in ("moderate", "moderate_sensitive", "moderate_evidence") else (
                    2 if f.potency in ("weak", "weak_evidence") else 3
                )
            ),
            f.provenance_id,
            f.fact_id,
        ),
    )


def _format_provenance(facts: Sequence[RoleFact], max_items: int = 4) -> tuple[str, str]:
    """Format compact, deterministic provenance IDs and human-readable summary strings."""
    ordered = _sort_facts_by_authority(facts)
    ids: list[str] = []
    summaries: list[str] = []
    seen_ids: set[str] = set()

    for f in ordered:
        pid = f"{f.source_tier}:{f.provenance_id or f.fact_id}"
        if pid in seen_ids:
            continue
        seen_ids.add(pid)
        ids.append(pid)
        pot_tag = f",pot={f.potency}" if f.potency else ""
        tgt_label = f.target_canonical
        if f.domain == "pd" and f.target_name:
            tgt_label = f"{f.target_canonical}({f.target_name})"
        summaries.append(f"[{f.source_tier}|{f.evidence_grade}] {f.drug_name}:{f.role}:{tgt_label}{pot_tag}")
        if len(ids) >= max_items:
            break

    return "; ".join(ids), " | ".join(summaries)


def _select_authoritative_potency_facts(
    same_target_facts: Sequence[RoleFact],
    *,
    claimed_pk_role: str,
    r2_tiers: frozenset[str],
) -> list[RoleFact]:
    """Select authoritative clinical potency facts obeying `FDA & Flockhart clinical > DrugBank`.

    Hard-bans `tier4b_profile_text`, `tier4c_ddinter_label`, `in_vitro_only`, `tbd`, and unranked
    entries unconditionally. If authoritative clinical tiers (`tier1_fda` or `tier2_flockhart`
    clinical) carry potency ratings for `(drug, role, target)`, returns ONLY those clinical facts
    so noisy legacy DrugBank category duplicates cannot mask or corrupt clinical AUC tiers, while
    still preserving inter-database span overlap between FDA and Flockhart.
    """
    allowed = r2_tiers - {TIER4B_PROFILE_TEXT, TIER4C_DDINTER_LABEL}
    clinical_facts = [
        f
        for f in same_target_facts
        if f.source_tier in allowed
        and f.source_tier in CLINICAL_TIERS
        and f.role == claimed_pk_role
        and f.evidence_grade == "clinical"
        and f.potency in POTENCY_RANK
    ]
    if clinical_facts:
        return _sort_facts_by_authority(clinical_facts)

    cat_facts = [
        f
        for f in same_target_facts
        if f.source_tier in allowed
        and f.source_tier == TIER4A_DRUGBANK_CAT
        and f.role == claimed_pk_role
        and f.evidence_grade == "curated_database"
        and f.potency in POTENCY_RANK
    ]
    return _sort_facts_by_authority(cat_facts)


def _is_r3a_qualifying_perpetrator(
    fact: RoleFact,
    conflict_tiers: frozenset[str],
) -> bool:
    """Return True if `fact` is an authoritative perpetrator role eligible to trigger R3a."""
    if fact.role not in ("inhibitor", "inducer"):
        return False
    if fact.source_tier not in conflict_tiers or fact.source_tier == TIER4C_DDINTER_LABEL:
        return False
    if fact.evidence_grade in ("in_vitro_only", "tbd"):
        return False

    if fact.source_tier == TIER1_FDA:
        return fact.evidence_grade == "clinical"
    if fact.source_tier == TIER2_FLOCKHART:
        return fact.evidence_grade == "clinical"
    if fact.source_tier == TIER4A_DRUGBANK_CAT:
        if fact.evidence_grade != "curated_database":
            return False
        # CYPs carry explicit potency tags in DrugBank categories (require strong/moderate);
        # UGTs and transporters never carry potency tags in DrugBank categories.
        if fact.target_family == "CYP":
            return fact.potency in ("strong", "moderate")
        return True
    if fact.source_tier == TIER4B_PROFILE_TEXT:
        return fact.evidence_grade == "text_extracted" and fact.modality == "asserted"
    return False


# ---------------------------------------------------------------------------
# Core Symbolic Verifier (§7.1)
# ---------------------------------------------------------------------------


def verify_role_consistency_claim(
    frame: ParsedClaimFrame,
    kb: UnifiedRoleKB,
    config: RoleConsistencyConfig,
    *,
    claim_text: str = "",
) -> RoleConsistencyVerdict:
    """Run deterministic neuro-symbolic role-consistency verification on one `ParsedClaimFrame`."""
    t0 = time.perf_counter()

    def _finish(
        verdict: str = VERDICT_INSUFFICIENT,
        *,
        accepted: bool = False,
        flagged: bool = False,
        rule_id: str = "",
        dual_role_guarded: bool = False,
        prov_facts: Sequence[RoleFact] = (),
        notes: str = "",
    ) -> RoleConsistencyVerdict:
        prov_ids, prov_summary = _format_provenance(prov_facts) if prov_facts else ("", "")
        return RoleConsistencyVerdict(
            claim_id=frame.claim_id,
            verdict=verdict,
            accepted=accepted,
            flagged=flagged,
            rule_id=rule_id,
            dual_role_guarded=dual_role_guarded,
            kb_provenance_ids=prov_ids,
            kb_provenance_summary=prov_summary,
            notes=notes,
            latency_sec=frame.latency_sec + (time.perf_counter() - t0),
            cost_usd=frame.cost_usd,
        )

    # Gate 0: Only affirmed single-drug role claims with resolved drug & specific/subfamily target.
    if frame.frame_kind != "single_drug_role":
        return _finish(notes="not_single_drug_role")
    if frame.polarity != "affirmed":
        return _finish(notes="negated_claim_skipped")
    if not frame.drug_id or not frame.claimed_role or not frame.target_canonical:
        return _finish(notes="incomplete_frame_slots")
    if frame.target_domain not in ("pk", "pd"):
        return _finish(notes="unsupported_domain")
    if frame.target_domain == "pk" and frame.target_specificity == "family":
        return _finish(notes="family_level_target_guarded")

    # Enforce hard invariant: Tier 4c is NEVER allowed to trigger conflicts or support.
    conflict_tiers = frozenset(t for t in config.kb_tiers if t != TIER4C_DDINTER_LABEL)

    # Step 1: Collect FULL open-world evidence union across ALL tiers (1-4c) for dual-role guard.
    if frame.target_domain == "pk":
        all_pk_open = kb.facts_for(frame.drug_id, domain="pk")
        open_same_target = [
            f for f in all_pk_open if same_pk_target(f.target_canonical, frame.target_canonical)
        ]
    else:
        all_pk_open = []
        open_same_target = _match_pd_facts_strict(
            kb,
            frame.drug_id,
            frame.target_canonical,
            frame.target_surface,
        )
        if not open_same_target and frame.target_specificity == "family":
            return _finish(notes="family_level_target_guarded")

    # Step 2: Strict Open-World Dual-Role Preservation Guard.
    # Any non-TBD attestation of the claimed role across Tiers 1-4c hard-blocks R1 and R3.
    attested_facts = [
        f
        for f in open_same_target
        if f.evidence_grade != "tbd"
        and roles_compatible(f, frame.claimed_role, frame.target_domain)
    ]
    claimed_role_attested = bool(attested_facts)

    # Record whether dual-role preservation actively protected a co-existing role claim.
    dual_role_guarded = False
    if claimed_role_attested:
        if frame.target_domain == "pk":
            pk_role = canonical_pk_role(frame.claimed_role)
            other_roles = {
                f.role for f in open_same_target if f.evidence_grade != "tbd" and f.role != pk_role
            }
            if other_roles or (pk_role == "substrate" and frame.exclusivity):
                dual_role_guarded = True
        else:
            c_pol = claimed_pd_polarity(frame.claimed_role)
            if c_pol in ("pd_neg", "pd_pos"):
                opp_pol = "pd_pos" if c_pol == "pd_neg" else "pd_neg"
                if any(
                    f.polarity_group == opp_pol and f.evidence_grade != "tbd"
                    for f in open_same_target
                ):
                    dual_role_guarded = True

    # Conflict-eligible facts on the same target (excluding in_vitro_only, tbd, and tier4c).
    def _is_conflict_eligible(f: RoleFact) -> bool:
        if f.source_tier not in conflict_tiers or f.source_tier == TIER4C_DDINTER_LABEL:
            return False
        if f.evidence_grade in ("in_vitro_only", "tbd"):
            return False
        if f.source_tier == TIER4B_PROFILE_TEXT and f.modality != "asserted":
            return False
        return True

    conflict_same_target = [f for f in open_same_target if _is_conflict_eligible(f)]

    # Step 3: Rule R1 — Action Polarity Inversion (HARD-BLOCKED if claimed_role_attested).
    if config.enable_r1 and not claimed_role_attested:
        if frame.target_domain == "pk":
            pk_role = canonical_pk_role(frame.claimed_role)
            if pk_role in ("inhibitor", "inducer"):
                opp_role = "inducer" if pk_role == "inhibitor" else "inhibitor"
                opp_facts = [f for f in conflict_same_target if f.role == opp_role]
                if opp_facts:
                    return _finish(
                        VERDICT_CONTRADICTED,
                        accepted=False,
                        flagged=True,
                        rule_id=RULE_R1_PK_POLARITY,
                        dual_role_guarded=False,
                        prov_facts=opp_facts,
                        notes=f"claimed={pk_role} vs kb={opp_role}",
                    )
        else:
            c_pol = claimed_pd_polarity(frame.claimed_role)
            if c_pol in ("pd_neg", "pd_pos"):
                # Guard against indirect physiological mediation ("suppresses X via receptor R")
                skip_mediated = bool(
                    claim_text
                    and _MEDIATION_PREP_RE.search(claim_text)
                    and not _DIRECT_PD_ACTION_RE.search(claim_text)
                )
                if not skip_mediated:
                    opp_pol = "pd_pos" if c_pol == "pd_neg" else "pd_neg"
                    opp_facts = [f for f in conflict_same_target if f.polarity_group == opp_pol]
                    if opp_facts:
                        return _finish(
                            VERDICT_CONTRADICTED,
                            accepted=False,
                            flagged=True,
                            rule_id=RULE_R1_PD_POLARITY,
                            dual_role_guarded=False,
                            prov_facts=opp_facts,
                            notes=f"claimed={c_pol} vs kb={opp_pol}",
                        )

    # Step 4: Rule R2 — Clinical Potency-Tier Mismatch (runs even when claimed_role_attested).
    if (
        config.enable_r2
        and frame.target_domain == "pk"
        and canonical_pk_role(frame.claimed_role) in ("inhibitor", "inducer")
        and frame.potency in POTENCY_RANK
    ):
        pk_role = canonical_pk_role(frame.claimed_role)
        pot_facts = _select_authoritative_potency_facts(
            open_same_target,
            claimed_pk_role=pk_role,
            r2_tiers=conflict_tiers,
        )
        if pot_facts:
            kb_ranks = [POTENCY_RANK[f.potency] for f in pot_facts]
            claim_rank = POTENCY_RANK[frame.potency]
            # Conservative cross-tier span guard: no conflict if claim lies within [min, max].
            if not (min(kb_ranks) <= claim_rank <= max(kb_ranks)):
                min_dist = min(abs(claim_rank - r) for r in kb_ranks)
                threshold = 2 if config.r2_mode == R2_MODE_EXTREME_ONLY else 1
                if min_dist >= threshold:
                    kb_pots = sorted({f.potency for f in pot_facts}, key=lambda p: -POTENCY_RANK[p])
                    return _finish(
                        VERDICT_CONTRADICTED,
                        accepted=False,
                        flagged=True,
                        rule_id=RULE_R2_CLINICAL_POTENCY,
                        dual_role_guarded=dual_role_guarded,
                        prov_facts=pot_facts,
                        notes=f"claimed_potency={frame.potency} vs kb_potencies={','.join(kb_pots)}",
                    )

    # Step 5: Rule R3 — Exclusivity / Primary-Pathway Conflict (HARD-BLOCKED if substrate attested).
    if (
        (config.enable_r3a or config.enable_r3b)
        and frame.target_domain == "pk"
        and canonical_pk_role(frame.claimed_role) == "substrate"
        and frame.exclusivity
        and not claimed_role_attested
    ):
        # Double-check zero substrate attestations across ALL open-world tiers (1-4c).
        has_any_substrate = any(
            f.role == "substrate" and f.evidence_grade != "tbd" for f in open_same_target
        )
        if not has_any_substrate:
            # R3a: Non-Substrate Perpetrator Confusion
            if config.enable_r3a:
                r3a_facts = [
                    f for f in open_same_target if _is_r3a_qualifying_perpetrator(f, conflict_tiers)
                ]
                if r3a_facts:
                    return _finish(
                        VERDICT_CONTRADICTED,
                        accepted=False,
                        flagged=True,
                        rule_id=RULE_R3A_NON_SUBSTRATE_PERPETRATOR,
                        dual_role_guarded=False,
                        prov_facts=r3a_facts,
                        notes=f"exclusive_substrate_vs_perpetrator({frame.target_canonical})",
                    )

            # R3b: Authoritative Different Primary CYP Substrate Pathway
            if config.enable_r3b and frame.target_canonical.startswith("CYP"):
                r3b_facts = [
                    f
                    for f in all_pk_open
                    if f.source_tier in conflict_tiers
                    and f.source_tier in CLINICAL_TIERS
                    and f.evidence_grade == "clinical"
                    and f.role == "substrate"
                    and f.potency in PRIMARY_SUBSTRATE_POTENCIES
                    and f.target_canonical.startswith("CYP")
                    and f.target_specificity in ("specific", "subfamily")
                    and not same_pk_target(frame.target_canonical, f.target_canonical)
                ]
                if r3b_facts:
                    alt_targets = sorted({f.target_canonical for f in r3b_facts})
                    return _finish(
                        VERDICT_CONTRADICTED,
                        accepted=False,
                        flagged=True,
                        rule_id=RULE_R3B_DIFFERENT_PRIMARY_CYP,
                        dual_role_guarded=False,
                        prov_facts=r3b_facts,
                        notes=f"claimed_primary={frame.target_canonical} vs kb_primary={','.join(alt_targets)}",
                    )

    # Step 6: Rule R4 — Direct Structured Role Support (optional positive mode).
    if config.enable_r4 and claimed_role_attested:
        support_tiers = conflict_tiers & STRUCTURED_SUPPORT_TIERS
        supp_facts = [
            f
            for f in attested_facts
            if f.source_tier in support_tiers
            and f.evidence_grade in ("clinical", "curated_database")
            and f.modality == "asserted"
        ]
        if supp_facts:
            # Potency compatibility guard: never support a potency-qualified claim from an
            # unranked row or from a lower tier contradicted by clinical FDA/Flockhart tiers.
            if frame.potency in POTENCY_RANK:
                if frame.target_domain != "pk" or canonical_pk_role(frame.claimed_role) not in (
                    "inhibitor",
                    "inducer",
                ):
                    supp_facts = []
                else:
                    auth_pots = _select_authoritative_potency_facts(
                        open_same_target,
                        claimed_pk_role=canonical_pk_role(frame.claimed_role),
                        r2_tiers=support_tiers,
                    )
                    supp_facts = [f for f in auth_pots if f.potency == frame.potency]

            # Exclusivity guard: never support "primarily metabolized by E" from an unranked row.
            if supp_facts and frame.exclusivity:
                if frame.target_domain == "pk" and canonical_pk_role(frame.claimed_role) == "substrate":
                    supp_facts = [
                        f for f in supp_facts if f.potency in PRIMARY_SUBSTRATE_POTENCIES
                    ]
                else:
                    supp_facts = []

            if supp_facts:
                return _finish(
                    VERDICT_SUPPORTED,
                    accepted=True,
                    flagged=False,
                    rule_id=RULE_R4_STRUCTURED_SUPPORT,
                    dual_role_guarded=dual_role_guarded,
                    prov_facts=supp_facts,
                    notes=f"structured_support({frame.target_domain}:{frame.target_canonical})",
                )

    return _finish(
        VERDICT_INSUFFICIENT,
        accepted=False,
        flagged=False,
        rule_id="",
        dual_role_guarded=dual_role_guarded,
        notes="dual_role_guarded" if dual_role_guarded else "insufficient",
    )


def verify_role_consistency_batch(
    frames: Sequence[ParsedClaimFrame],
    kb: UnifiedRoleKB,
    config: RoleConsistencyConfig,
    *,
    claim_texts: Sequence[str] | None = None,
) -> list[RoleConsistencyVerdict]:
    """Verify a batch of parsed claim frames deterministically under `config`."""
    if claim_texts is not None and len(claim_texts) != len(frames):
        raise ValueError("claim_texts length must match frames length")
    out: list[RoleConsistencyVerdict] = []
    for idx, frame in enumerate(frames):
        text = claim_texts[idx] if claim_texts is not None else ""
        out.append(verify_role_consistency_claim(frame, kb, config, claim_text=text))
    return out


def summarize_role_consistency_counts(
    verdicts: Sequence[RoleConsistencyVerdict],
) -> dict[str, int]:
    """Compute per-rule diagnostic counts matching `ROLE_CONSISTENCY_EVAL_COLUMNS` (§9.4)."""
    return {
        "n_r1_pk_polarity": sum(1 for v in verdicts if v.rule_id == RULE_R1_PK_POLARITY),
        "n_r1_pd_polarity": sum(1 for v in verdicts if v.rule_id == RULE_R1_PD_POLARITY),
        "n_r2_potency": sum(1 for v in verdicts if v.rule_id == RULE_R2_CLINICAL_POTENCY),
        "n_r3a_non_sub_perp": sum(
            1 for v in verdicts if v.rule_id == RULE_R3A_NON_SUBSTRATE_PERPETRATOR
        ),
        "n_r3b_diff_primary_cyp": sum(
            1 for v in verdicts if v.rule_id == RULE_R3B_DIFFERENT_PRIMARY_CYP
        ),
        "n_r4_support": sum(1 for v in verdicts if v.rule_id == RULE_R4_STRUCTURED_SUPPORT),
        "n_dual_role_guarded": sum(1 for v in verdicts if v.dual_role_guarded),
    }


# ---------------------------------------------------------------------------
# Neuro-Symbolic Integration Precedence Helpers (§8.1 — shared by 4C tests & 4D)
# ---------------------------------------------------------------------------


def apply_compositional_overlay(
    text_acc: np.ndarray | Sequence[bool],
    text_flg: np.ndarray | Sequence[bool],
    comp_acc: np.ndarray | Sequence[bool],
    comp_flg: np.ndarray | Sequence[bool],
) -> tuple[np.ndarray, np.ndarray]:
    """Overlay Task 5 Compositional verdicts strictly where `text_only` abstained (§8.1).

    Direct text ALWAYS outranks composition (neither accepted nor flagged text is overwritten).
    """
    ta = np.asarray(text_acc, dtype=bool)
    tf = np.asarray(text_flg, dtype=bool)
    ca = np.asarray(comp_acc, dtype=bool)
    cf = np.asarray(comp_flg, dtype=bool)
    abstained = (~ta) & (~tf)
    out_acc = ta | (abstained & ca)
    out_flg = tf | (abstained & cf)
    return out_acc, out_flg


def apply_role_consistency_overlay(
    text_acc: np.ndarray | Sequence[bool],
    text_flg: np.ndarray | Sequence[bool],
    role_acc: np.ndarray | Sequence[bool],
    role_flg: np.ndarray | Sequence[bool],
    *,
    policy: str = POLICY_P1_ABSTAIN_OVERLAY,
) -> tuple[np.ndarray, np.ndarray]:
    """Overlay Task 6 Role-Consistency verdicts under Policy P1 or Policy P2 (§8.1).

    - Policy P1 (`abstain_overlay`): Symbolic conflicts (`role_flg`) fire ONLY when direct text
      did NOT accept (`~text_acc`); optional `role_acc` (R4) fires ONLY when text abstained.
    - Policy P2 (`symbolic_conflict_override`): High-precision symbolic conflicts (`role_flg`)
      override even a false text acceptance (`acc = False, flg = True`); optional `role_acc` (R4)
      still fires ONLY when text abstained and no symbolic conflict fired.
    """
    ta = np.asarray(text_acc, dtype=bool)
    tf = np.asarray(text_flg, dtype=bool)
    ra = np.asarray(role_acc, dtype=bool)
    rf = np.asarray(role_flg, dtype=bool)
    abstained = (~ta) & (~tf)

    if policy == POLICY_P1_ABSTAIN_OVERLAY:
        out_flg = tf | ((~ta) & rf)
        out_acc = ta | (abstained & (~rf) & ra)
        return out_acc, out_flg
    if policy == POLICY_P2_SYMBOLIC_OVERRIDE:
        out_flg = tf | rf
        out_acc = (ta & (~rf)) | (abstained & (~rf) & ra)
        return out_acc, out_flg
    raise ValueError(f"Unsupported precedence policy: {policy!r}")


def apply_neuro_symbolic_stack(
    text_acc: np.ndarray | Sequence[bool],
    text_flg: np.ndarray | Sequence[bool],
    role_acc: np.ndarray | Sequence[bool],
    role_flg: np.ndarray | Sequence[bool],
    comp_acc: np.ndarray | Sequence[bool],
    comp_flg: np.ndarray | Sequence[bool],
    *,
    policy: str = POLICY_P1_ABSTAIN_OVERLAY,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply full Phase 4 neuro-symbolic stack: Text -> Role-Consistency -> Compositional (§8.1)."""
    mid_acc, mid_flg = apply_role_consistency_overlay(
        text_acc, text_flg, role_acc, role_flg, policy=policy
    )
    return apply_compositional_overlay(mid_acc, mid_flg, comp_acc, comp_flg)
