"""Compositional Mechanistic Verifier (Phase 4B & 4B+, Task 5, v2).

Infers pair-interaction claims deterministically from verified single-drug pharmacological
facts in `UnifiedRoleKB` and `ClinicalPDAxisKB` via five typed two-hop rule families:
  - Rule C1 (`C1_PK_INH`): `inhibitor(A, E) & substrate(B, E) => A increases exposure of B`
  - Rule C2 (`C2_PK_IND`): `inducer(A, E) & substrate(B, E) => A decreases exposure of B`
    (also licenses directionless `"A may alter the pharmacokinetics of B"` when enabled,
    guarding out conditional `"if ..."` tautologies).
  - Rule C3 (`C3_PD_SHARED`): shared ChEMBL 37 therapeutic target `T` (excluding drug-metabolizing
    PK enzymes/transporters, preserving therapeutic PD CYPs like CYP19A1/CYP17A1/CYP51A1).
  - Rule C3-Axis (`C3_PD_AXIS`, Phase 4B+): convergent clinical-axis PD composition over
    DrugBank structured clinical categories and WHO ATC classes across 13 fixed FDA/clinical
    PD axes (with strict textual axis-claim alignment and primary-mechanism gating for generic
    `"pharmacodynamic interaction"` claims).
  - Rule C4 (`C4_PERP_VICTIM_REVERSAL`, Phase 4B+): asymmetric perpetrator-victim role-reversal
    refutation detecting causal direction swaps (`X -> Y` claimed when zero open-world `X -> Y`
    chain exists and curated structured tiers establish strictly non-reciprocal `Y -> X`).

Safety & epistemic soundness invariants:
  - Leave-Pair-Out anti-circularity guard on Tier 4c (`exclude_pair=(perp_id, victim_id)`).
  - Named-enzyme constraint & paralog boundary guard via `same_pk_target()`.
  - Weakest-modality propagation (`HEDGED < ASSERTED`; `in_vitro_only`/`tbd` -> `hedged`)
    and perpetrator clinical-grade gating (`weakest_modality_ranked_perp` / `clinical_only_perp`).
  - Dual-direction ambiguity guard (with optional ablated `strong > weak` clinical potency
    dominance tie-break).
  - Negated pair claims never receive `COMPOSED_SUPPORT`.
  - Full two-premise provenance on every `COMPOSED_SUPPORT` and `COMPOSED_CONFLICT` verdict.
  - Zero module-level mutable global state; zero test-set leakage.
"""

from __future__ import annotations

import json
import re
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from src.v2.checkers import _CORE_METRIC_COLUMNS
from src.v2.claim_parser import ParsedClaimFrame
from src.v2.pd_axis_kb import (
    ClinicalPDAxisKB,
    PDAxisFact,
    extract_claimed_pd_axes,
)
from src.v2.role_kb import (
    ALL_TIERS,
    TIER1_FDA,
    TIER2_FLOCKHART,
    TIER3_CHEMBL,
    TIER4A_DRUGBANK_CAT,
    TIER4B_PROFILE_TEXT,
    TIER4C_DDINTER_LABEL,
    TIER_AUTHORITY_RANK,
    RoleFact,
    UnifiedRoleKB,
    is_pk_metabolizing_target,
    same_pk_target,
)

# ---------------------------------------------------------------------------
# Verdicts, Rule IDs, Flags & Presets
# ---------------------------------------------------------------------------

VERDICT_COMPOSED_SUPPORT = "COMPOSED_SUPPORT"
VERDICT_COMPOSED_CONFLICT = "COMPOSED_CONFLICT"
VERDICT_INSUFFICIENT = "INSUFFICIENT"

RULE_C1_PK_INH = "C1_PK_INH"
RULE_C2_PK_IND = "C2_PK_IND"
RULE_C3_PD_SHARED = "C3_PD_SHARED"
RULE_C3_PD_AXIS = "C3_PD_AXIS"
RULE_C4_PERP_VICTIM_REVERSAL = "C4_PERP_VICTIM_REVERSAL"

FLAG_COMPOSED_NOT_OBSERVED = "COMPOSED_NOT_OBSERVED"
FLAG_COMPOSED_CONFLICT = "COMPOSED_CONFLICT"
FLAG_COMPOSED_ROLE_REVERSAL = "COMPOSED_ROLE_REVERSAL"
FLAG_COMPOSED_POTENCY_DOMINANT = "COMPOSED_POTENCY_DOMINANT"
FLAG_AMBIGUOUS_DUAL_DIRECTION = "COMPOSED_AMBIGUOUS_DUAL_DIRECTION"
FLAG_WEAKEST_MODALITY_BLOCKED = "WEAKEST_MODALITY_BLOCKED"
FLAG_NEGATED_PAIR_CONFLICT = "NEGATED_PAIR_CONFLICT"

MODALITY_WEAKEST = "weakest_modality"
MODALITY_WEAKEST_RANKED_PERP = "weakest_modality_ranked_perp"
MODALITY_CLINICAL_PERP = "clinical_only_perp"
MODALITY_UNCONSTRAINED = "unconstrained"
MODALITY_CLINICAL_ONLY = "clinical_only"

_VALID_MODALITY_MODES: frozenset[str] = frozenset(
    {
        MODALITY_WEAKEST,
        MODALITY_WEAKEST_RANKED_PERP,
        MODALITY_CLINICAL_PERP,
        MODALITY_UNCONSTRAINED,
        MODALITY_CLINICAL_ONLY,
    }
)
_RANKED_PERP_POTENCIES: frozenset[str] = frozenset({"strong", "moderate", "weak"})

CONFLICT_FLAG_ONLY = "conflict_flag_only"
CONFLICT_AS_CONTRADICTED = "conflict_as_contradicted"
CONFLICT_CLINICAL_ONLY = "clinical_conflict_only"

RULE_FAMILY_PK_ONLY = "pk_only"
RULE_FAMILY_PK_PLUS_PD = "pk_plus_pd"
RULE_FAMILY_PK_PLUS_PD_AXIS = "pk_plus_pd_axis"
RULE_FAMILY_PK_PLUS_PD_AXIS_C4 = "pk_plus_pd_axis_c4"

_VALID_RULE_FAMILIES: frozenset[str] = frozenset(
    {
        RULE_FAMILY_PK_ONLY,
        RULE_FAMILY_PK_PLUS_PD,
        RULE_FAMILY_PK_PLUS_PD_AXIS,
        RULE_FAMILY_PK_PLUS_PD_AXIS_C4,
    }
)

KB_TIER_PRESETS: dict[str, tuple[str, ...]] = {
    "fda_only": (TIER1_FDA,),
    "fda_flockhart": (TIER1_FDA, TIER2_FLOCKHART),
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
    "full_kb_plus_ddinter_4c": (
        TIER1_FDA,
        TIER2_FLOCKHART,
        TIER3_CHEMBL,
        TIER4A_DRUGBANK_CAT,
        TIER4B_PROFILE_TEXT,
        TIER4C_DDINTER_LABEL,
    ),
}

CLINICAL_AUTHORITY_TIERS: frozenset[str] = frozenset({TIER1_FDA, TIER2_FLOCKHART})
STRUCTURED_PK_TIERS: tuple[str, ...] = (TIER1_FDA, TIER2_FLOCKHART, TIER4A_DRUGBANK_CAT)

_EVIDENCE_GRADE_RANK: dict[str, int] = {
    "clinical": 0,
    "curated_database": 1,
    "text_extracted": 2,
    "in_vitro_only": 3,
    "tbd": 4,
}

_POTENCY_RANK: dict[str, int] = {
    "strong": 0,
    "sensitive": 0,
    "major_evidence": 0,
    "primary": 0,
    "moderate": 1,
    "moderate_sensitive": 1,
    "moderate_evidence": 1,
    "secondary_side_effect": 1,
    "weak": 2,
    "weak_evidence": 2,
    "": 3,
}

_SUPRA_ADDITIVE_RE = re.compile(r"\bsupra[-\s]?additive\b", re.IGNORECASE)
_STRICT_SYNERGY_RE = re.compile(r"\bsynerg(?:y|istic|ism|istically)\b", re.IGNORECASE)
_ADDITIVE_OVERLAP_RE = re.compile(
    r"\b(?:additive|overlapping|combined|both\s+(?:inhibit|block|antagoni[sz]e|activate|stimulate|prolong|cause|depress))\b",
    re.IGNORECASE,
)
_CONDITIONAL_IF_RE = re.compile(r"\bif\b", re.IGNORECASE)

# Output CSV schemas (§9.2, §9.3)
COMPOSITIONAL_EVAL_COLUMNS: tuple[str, ...] = (
    "experiment",
    "config_id",
    "kb_tiers",
    "rule_family",
    "parser_mode",
    "modality_mode",
    "conflict_mode",
    "is_dev_selected",
    "eval_split",
    "weight_col",
    *_CORE_METRIC_COLUMNS,
    "n_composed_support",
    "n_composed_conflict",
    "n_composed_pk_inh",
    "n_composed_pk_ind",
    "n_composed_pd_shared",
    "n_composed_pd_axis",
    "n_composed_c4_reversal",
    "n_weakest_modality_blocked",
    "n_dual_direction_ambiguous",
    "sec_per_claim",
    "cost_usd_per_1k",
)

COMPOSITIONAL_PREDICTIONS_COLUMNS: tuple[str, ...] = (
    "config_id",
    "claim_id",
    "split",
    "super_split",
    "claim_type",
    "label",
    "parser_mode",
    "frame_kind",
    "verdict",
    "accepted",
    "flagged",
    "rule_id",
    "shared_target",
    "chain_modality",
    "flags",
    "premise_1_source",
    "premise_1_text",
    "premise_2_source",
    "premise_2_text",
    "latency_sec",
    "cost_usd",
)


# ---------------------------------------------------------------------------
# Configuration & Verdict Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CompositionalConfig:
    """Explicit, immutable configuration for Task 5 compositional verification."""

    config_id: str
    kb_tier_name: str = "curated_structured_all"
    kb_tiers: tuple[str, ...] = KB_TIER_PRESETS["curated_structured_all"]
    rule_family: str = RULE_FAMILY_PK_PLUS_PD
    parser_mode: str = "hybrid"
    modality_mode: str = MODALITY_WEAKEST
    conflict_mode: str = CONFLICT_FLAG_ONLY
    flag_negated_pair_conflict: bool = False
    enable_directionless_pk: bool = False
    enable_potency_dominance: bool = False
    enable_c4_reversal: bool = False

    def __post_init__(self) -> None:
        if self.rule_family not in _VALID_RULE_FAMILIES:
            raise ValueError(f"Unsupported rule_family: {self.rule_family!r}")
        if self.modality_mode not in _VALID_MODALITY_MODES:
            raise ValueError(f"Unsupported modality_mode: {self.modality_mode!r}")
        if self.conflict_mode not in (CONFLICT_FLAG_ONLY, CONFLICT_AS_CONTRADICTED, CONFLICT_CLINICAL_ONLY):
            raise ValueError(f"Unsupported conflict_mode: {self.conflict_mode!r}")

    @property
    def enforce_weakest_modality(self) -> bool:
        return self.modality_mode != MODALITY_UNCONSTRAINED

    @property
    def clinical_only_premises(self) -> bool:
        return self.modality_mode == MODALITY_CLINICAL_ONLY

    @property
    def perpetrator_grade_filter(self) -> str:
        if self.modality_mode == MODALITY_CLINICAL_PERP:
            return "clinical_only"
        if self.modality_mode == MODALITY_WEAKEST_RANKED_PERP:
            return "clinical_or_ranked"
        return "any"

    @property
    def use_chembl_pd(self) -> bool:
        return self.rule_family in (
            RULE_FAMILY_PK_PLUS_PD,
            RULE_FAMILY_PK_PLUS_PD_AXIS,
            RULE_FAMILY_PK_PLUS_PD_AXIS_C4,
        )

    @property
    def use_pd_axis(self) -> bool:
        return self.rule_family in (
            RULE_FAMILY_PK_PLUS_PD_AXIS,
            RULE_FAMILY_PK_PLUS_PD_AXIS_C4,
        )

    @property
    def use_c4_reversal(self) -> bool:
        return self.enable_c4_reversal or (self.rule_family == RULE_FAMILY_PK_PLUS_PD_AXIS_C4)

    @classmethod
    def from_preset(
        cls,
        *,
        kb_tier_name: str = "curated_structured_all",
        rule_family: str = RULE_FAMILY_PK_PLUS_PD,
        parser_mode: str = "hybrid",
        modality_mode: str = MODALITY_WEAKEST,
        conflict_mode: str = CONFLICT_FLAG_ONLY,
        flag_negated_pair_conflict: bool = False,
        enable_directionless_pk: bool = False,
        enable_potency_dominance: bool = False,
        enable_c4_reversal: bool = False,
        config_id: str | None = None,
    ) -> "CompositionalConfig":
        if kb_tier_name not in KB_TIER_PRESETS:
            raise KeyError(f"Unknown kb_tier_name {kb_tier_name!r}; expected one of {sorted(KB_TIER_PRESETS)}")
        suffix_parts: list[str] = []
        if enable_directionless_pk:
            suffix_parts.append("alters")
        if enable_potency_dominance:
            suffix_parts.append("potdom")
        if enable_c4_reversal and rule_family != RULE_FAMILY_PK_PLUS_PD_AXIS_C4:
            suffix_parts.append("c4")
        suffix = ("__" + "_".join(suffix_parts)) if suffix_parts else ""
        cid = (
            config_id
            or f"{kb_tier_name}__{rule_family}__{parser_mode}__{modality_mode}__{conflict_mode}{suffix}"
        )
        return cls(
            config_id=cid,
            kb_tier_name=kb_tier_name,
            kb_tiers=KB_TIER_PRESETS[kb_tier_name],
            rule_family=rule_family,
            parser_mode=parser_mode,
            modality_mode=modality_mode,
            conflict_mode=conflict_mode,
            flag_negated_pair_conflict=flag_negated_pair_conflict,
            enable_directionless_pk=enable_directionless_pk,
            enable_potency_dominance=enable_potency_dominance,
            enable_c4_reversal=enable_c4_reversal,
        )


def premise_to_dict(fact: RoleFact | None) -> dict[str, Any]:
    """Serialize a `RoleFact` premise into structured provenance metadata."""
    if fact is None:
        return {}
    return {
        "fact_id": fact.fact_id,
        "source_tier": fact.source_tier,
        "drugbank_id": fact.drugbank_id,
        "drug_name": fact.drug_name,
        "domain": fact.domain,
        "role": fact.role,
        "polarity_group": fact.polarity_group,
        "target_canonical": fact.target_canonical,
        "target_symbol": fact.target_symbol,
        "target_name": fact.target_name,
        "potency": fact.potency,
        "evidence_grade": fact.evidence_grade,
        "modality": fact.modality,
        "effective_modality": fact.effective_modality,
        "provenance_id": fact.provenance_id,
        "provenance_text": fact.provenance_text,
        "char_start": fact.char_start,
        "char_end": fact.char_end,
        "source_pair_ids": list(fact.source_pair_ids),
    }


def format_premise_source(fact: RoleFact | None) -> str:
    if fact is None:
        return ""
    pot = f" ({fact.potency})" if fact.potency else ""
    return f"{fact.source_tier}|{fact.provenance_id}|{fact.drug_name}:{fact.role}:{fact.target_canonical}{pot}"


def format_premise_text(fact: RoleFact | None) -> str:
    if fact is None:
        return ""
    return fact.provenance_text


@dataclass(frozen=True)
class CompositionalVerdict:
    """Deterministic two-hop compositional verdict with full two-premise provenance."""

    claim_id: str
    verdict: str
    accepted: bool
    flagged: bool
    rule_id: str = ""
    shared_target: str = ""
    chain_modality: str = ""
    flags: tuple[str, ...] = ()
    premise_1: RoleFact | None = None
    premise_2: RoleFact | None = None
    weakest_modality_blocked: bool = False
    dual_direction_ambiguous: bool = False
    note: str = ""
    latency_sec: float = 0.0
    cost_usd: float = 0.0

    @property
    def premise_1_source(self) -> str:
        return format_premise_source(self.premise_1)

    @property
    def premise_1_text(self) -> str:
        return format_premise_text(self.premise_1)

    @property
    def premise_2_source(self) -> str:
        return format_premise_source(self.premise_2)

    @property
    def premise_2_text(self) -> str:
        return format_premise_text(self.premise_2)

    @property
    def premise_1_json(self) -> str:
        return json.dumps(premise_to_dict(self.premise_1), ensure_ascii=False) if self.premise_1 else ""

    @property
    def premise_2_json(self) -> str:
        return json.dumps(premise_to_dict(self.premise_2), ensure_ascii=False) if self.premise_2 else ""

    @property
    def flags_str(self) -> str:
        return ";".join(self.flags)


# ---------------------------------------------------------------------------
# Internal Chain Ranking & Modality Helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _CandidateChain:
    rule_id: str
    direction_or_rel: str
    shared_target: str
    chain_modality: str
    premise_1: RoleFact
    premise_2: RoleFact


def _combine_chain_modality(p1: RoleFact, p2: RoleFact) -> str:
    """Weakest-modality propagation: `HEDGED < ASSERTED`, with `in_vitro_only`/`tbd` -> `hedged`."""
    if p1.effective_modality == "asserted" and p2.effective_modality == "asserted":
        return "asserted"
    return "hedged"


def _chain_rank_key(chain: _CandidateChain) -> tuple[Any, ...]:
    """Lower tuple sorts first (highest authority & strongest clinical provenance)."""
    p1 = chain.premise_1
    p2 = chain.premise_2
    r1 = TIER_AUTHORITY_RANK.get(p1.source_tier, 99)
    r2 = TIER_AUTHORITY_RANK.get(p2.source_tier, 99)
    g1 = _EVIDENCE_GRADE_RANK.get(p1.evidence_grade, 9)
    g2 = _EVIDENCE_GRADE_RANK.get(p2.evidence_grade, 9)
    pot1 = _POTENCY_RANK.get(p1.potency, 3)
    pot2 = _POTENCY_RANK.get(p2.potency, 3)
    return (
        0 if chain.chain_modality == "asserted" else 1,
        max(r1, r2),
        r1 + r2,
        max(g1, g2),
        g1 + g2,
        0 if p1.target_canonical == p2.target_canonical else 1,
        pot1 + pot2,
        chain.shared_target,
        p1.fact_id,
        p2.fact_id,
    )


def _best_chain(chains: Sequence[_CandidateChain]) -> _CandidateChain:
    return min(chains, key=_chain_rank_key)


def _is_clinical_authority_pair(p1: RoleFact, p2: RoleFact) -> bool:
    return (
        p1.source_tier in CLINICAL_AUTHORITY_TIERS
        and p2.source_tier in CLINICAL_AUTHORITY_TIERS
        and p1.evidence_grade == "clinical"
        and p2.evidence_grade == "clinical"
    )


def _should_flag_conflict(chain: _CandidateChain, conflict_mode: str) -> bool:
    if conflict_mode == CONFLICT_AS_CONTRADICTED:
        return True
    if conflict_mode == CONFLICT_CLINICAL_ONLY:
        return _is_clinical_authority_pair(chain.premise_1, chain.premise_2)
    return False


def _shared_pk_target_label(t1: str, t2: str) -> str:
    if t1 == t2:
        return t1
    if t1 in ("CYP3A", "OATP1B"):
        return t2
    if t2 in ("CYP3A", "OATP1B"):
        return t1
    return f"{t1}/{t2}"


def _is_strict_supra_additive_claim(claim_text: str) -> bool:
    """Return True if claim explicitly asserts strict supra-additive synergy without additive wording."""
    if not claim_text:
        return False
    if _SUPRA_ADDITIVE_RE.search(claim_text):
        return True
    if _STRICT_SYNERGY_RE.search(claim_text) and not _ADDITIVE_OVERLAP_RE.search(claim_text):
        return True
    return False


def _is_strong_clinical_perp(chain: _CandidateChain) -> bool:
    p1 = chain.premise_1
    return (
        p1.source_tier in CLINICAL_AUTHORITY_TIERS
        and p1.evidence_grade == "clinical"
        and p1.potency == "strong"
    )


def _is_strong_or_mod_clinical_perp(chain: _CandidateChain) -> bool:
    p1 = chain.premise_1
    return (
        p1.source_tier in CLINICAL_AUTHORITY_TIERS
        and p1.evidence_grade == "clinical"
        and p1.potency in ("strong", "moderate")
    )


def _has_any_open_world_pk_chain(
    perp_id: str,
    victim_id: str,
    kb: UnifiedRoleKB,
    named: str = "",
) -> bool:
    """Check whether ANY forward PK chain exists across ALL open-world tiers (Leave-Pair-Out)."""
    pair_guard = (perp_id, victim_id)
    p_facts = kb.facts_for(perp_id, domain="pk", tiers=ALL_TIERS, exclude_pair=pair_guard)
    v_facts = kb.facts_for(victim_id, domain="pk", tiers=ALL_TIERS, exclude_pair=pair_guard)
    for p1 in p_facts:
        if p1.role not in ("inhibitor", "inducer") or p1.target_specificity not in ("specific", "subfamily"):
            continue
        if named and not same_pk_target(p1.target_canonical, named):
            continue
        for p2 in v_facts:
            if p2.role != "substrate" or p2.target_specificity not in ("specific", "subfamily"):
                continue
            if not same_pk_target(p1.target_canonical, p2.target_canonical):
                continue
            if named and not same_pk_target(p2.target_canonical, named):
                continue
            return True
    return False


# ---------------------------------------------------------------------------
# Rule C4 — Asymmetric Perpetrator-Victim Role-Reversal Refutation (Phase 4B+)
# ---------------------------------------------------------------------------


def _check_perp_victim_reversal(
    frame: ParsedClaimFrame,
    kb: UnifiedRoleKB,
    config: CompositionalConfig,
    t0: float,
) -> CompositionalVerdict | None:
    """Detect causal direction swaps (`X -> Y` claimed when strictly non-reciprocal `Y -> X` holds).

    All four epistemic guards MUST pass:
      1. Claim is AFFIRMED `pair_pk` with distinct `(perp=X, victim=Y)` and a directional/exposure
         or enzyme-named mechanism.
      2. ZERO forward chains `X -> Y` exist across ALL open-world KB tiers (`Tiers 1-4c`, LPO).
      3. Structured KB tiers (`Tiers 1-4a`, active within `config.kb_tiers`) contain a curated
         reverse chain `Y (inhibitor|inducer, E) -> X (substrate, E)` (matching `named` if present,
         excluding `in_vitro_only` and `tbd`).
      4. Strict open-world non-reciprocity holds on `E` across ALL tiers (`1-4c`, LPO):
         `X` has ZERO `(inhibitor|inducer)` facts on `E` AND `Y` has ZERO `substrate` facts on `E`.
    """
    if not config.use_c4_reversal or frame.polarity != "affirmed":
        return None
    perp_id = frame.perp_drug_id
    victim_id = frame.victim_drug_id
    if not perp_id or not victim_id or perp_id == victim_id:
        return None

    named = frame.named_target_canonical
    has_actionable_pk = (
        bool(named)
        or frame.effect_direction in ("increases", "decreases")
        or frame.effect_metric in ("exposure", "clearance_metabolism")
    )
    if not has_actionable_pk:
        return None

    # Guard 2: ZERO forward chains anywhere in open-world KB (Tiers 1-4c, Leave-Pair-Out)
    if _has_any_open_world_pk_chain(perp_id, victim_id, kb, named=named):
        return None

    pair_guard = (perp_id, victim_id)
    active_struct = tuple(t for t in STRUCTURED_PK_TIERS if t in config.kb_tiers)
    if not active_struct:
        return None

    rev_perp_facts = [
        f
        for f in kb.facts_for(victim_id, domain="pk", tiers=active_struct)
        if f.role in ("inhibitor", "inducer")
        and f.target_specificity in ("specific", "subfamily")
        and f.evidence_grade in ("clinical", "curated_database")
    ]
    rev_vic_facts = [
        f
        for f in kb.facts_for(perp_id, domain="pk", tiers=active_struct)
        if f.role == "substrate"
        and f.target_specificity in ("specific", "subfamily")
        and f.evidence_grade in ("clinical", "curated_database")
    ]
    if not rev_perp_facts or not rev_vic_facts:
        return None

    # Open-world facts for strict non-reciprocity check on E
    x_open_pk = kb.facts_for(perp_id, domain="pk", tiers=ALL_TIERS, exclude_pair=pair_guard)
    y_open_pk = kb.facts_for(victim_id, domain="pk", tiers=ALL_TIERS, exclude_pair=pair_guard)

    rev_chains: list[_CandidateChain] = []
    for rp1 in rev_perp_facts:
        if named and not same_pk_target(rp1.target_canonical, named):
            continue
        for rp2 in rev_vic_facts:
            if not same_pk_target(rp1.target_canonical, rp2.target_canonical):
                continue
            if named and not same_pk_target(rp2.target_canonical, named):
                continue

            # Guard 4: strict open-world non-reciprocity on E
            x_is_perp_on_e = any(
                f.role in ("inhibitor", "inducer")
                and f.target_specificity in ("specific", "subfamily")
                and same_pk_target(f.target_canonical, rp1.target_canonical)
                for f in x_open_pk
            )
            if x_is_perp_on_e:
                continue
            y_is_sub_on_e = any(
                f.role == "substrate"
                and f.target_specificity in ("specific", "subfamily")
                and same_pk_target(f.target_canonical, rp2.target_canonical)
                for f in y_open_pk
            )
            if y_is_sub_on_e:
                continue

            chain_mod = _combine_chain_modality(rp1, rp2)
            if config.enforce_weakest_modality and frame.modality == "asserted" and chain_mod != "asserted":
                continue

            rev_chains.append(
                _CandidateChain(
                    rule_id=RULE_C4_PERP_VICTIM_REVERSAL,
                    direction_or_rel="reversed",
                    shared_target=_shared_pk_target_label(rp1.target_canonical, rp2.target_canonical),
                    chain_modality=chain_mod,
                    premise_1=rp1,
                    premise_2=rp2,
                )
            )

    if not rev_chains:
        return None

    best = _best_chain(rev_chains)
    flagged = _should_flag_conflict(best, config.conflict_mode)
    return CompositionalVerdict(
        claim_id=frame.claim_id,
        verdict=VERDICT_COMPOSED_CONFLICT,
        accepted=False,
        flagged=flagged,
        rule_id=RULE_C4_PERP_VICTIM_REVERSAL,
        shared_target=best.shared_target,
        chain_modality=best.chain_modality,
        flags=(FLAG_COMPOSED_ROLE_REVERSAL,),
        premise_1=best.premise_1,
        premise_2=best.premise_2,
        note=(
            f"perp_victim_reversal:claimed={frame.perp_drug_name}->{frame.victim_drug_name},"
            f"kb_asymmetric={best.premise_1.drug_name}({best.premise_1.role})->{best.premise_2.drug_name}(sub):{best.shared_target}"
        ),
        latency_sec=frame.latency_sec + (time.perf_counter() - t0),
        cost_usd=frame.cost_usd,
    )


# ---------------------------------------------------------------------------
# Rule Family A — Two-Hop PK Composition (C1 & C2)
# ---------------------------------------------------------------------------


def _verify_pair_pk(
    frame: ParsedClaimFrame,
    kb: UnifiedRoleKB,
    config: CompositionalConfig,
    claim_text: str,
    t0: float,
) -> CompositionalVerdict:
    # Negated pair claims NEVER receive COMPOSED_SUPPORT (§6.2.1).
    if frame.polarity == "negated":
        if config.flag_negated_pair_conflict and frame.perp_drug_id and frame.victim_drug_id:
            return _check_negated_pair_conflict(frame, kb, config, t0)
        return CompositionalVerdict(
            claim_id=frame.claim_id,
            verdict=VERDICT_INSUFFICIENT,
            accepted=False,
            flagged=False,
            note="negated_pair_claim",
            latency_sec=frame.latency_sec + (time.perf_counter() - t0),
            cost_usd=frame.cost_usd,
        )

    perp_id = frame.perp_drug_id
    victim_id = frame.victim_drug_id
    want_dir = frame.effect_direction
    valid_dirs = ("increases", "decreases", "alters") if config.enable_directionless_pk else ("increases", "decreases")
    if not perp_id or not victim_id or perp_id == victim_id or want_dir not in valid_dirs:
        # Even if direction is missing/alters, check C4 role-reversal when enabled (e.g. named enzyme)
        rev = _check_perp_victim_reversal(frame, kb, config, t0)
        if rev is not None:
            return rev
        return CompositionalVerdict(
            claim_id=frame.claim_id,
            verdict=VERDICT_INSUFFICIENT,
            accepted=False,
            flagged=False,
            note="incomplete_pair_pk_frame",
            latency_sec=frame.latency_sec + (time.perf_counter() - t0),
            cost_usd=frame.cost_usd,
        )

    pair_guard = (perp_id, victim_id)
    perp_facts = kb.facts_for(perp_id, domain="pk", tiers=config.kb_tiers, exclude_pair=pair_guard)
    victim_facts = kb.facts_for(victim_id, domain="pk", tiers=config.kb_tiers, exclude_pair=pair_guard)

    if config.clinical_only_premises:
        perp_facts = [f for f in perp_facts if f.evidence_grade not in ("in_vitro_only", "tbd")]
        victim_facts = [f for f in victim_facts if f.evidence_grade not in ("in_vitro_only", "tbd")]

    perp_filter = config.perpetrator_grade_filter
    if perp_filter == "clinical_only":
        perp_facts = [
            f
            for f in perp_facts
            if f.source_tier in CLINICAL_AUTHORITY_TIERS and f.evidence_grade == "clinical"
        ]
    elif perp_filter == "clinical_or_ranked":
        perp_facts = [
            f
            for f in perp_facts
            if (f.source_tier in CLINICAL_AUTHORITY_TIERS and f.evidence_grade == "clinical")
            or (f.source_tier == TIER4A_DRUGBANK_CAT and f.potency in _RANKED_PERP_POTENCIES)
        ]

    named = frame.named_target_canonical
    all_chains: dict[str, list[_CandidateChain]] = {"increases": [], "decreases": []}
    valid_chains: dict[str, list[_CandidateChain]] = {"increases": [], "decreases": []}

    for p1 in perp_facts:
        if p1.role not in ("inhibitor", "inducer"):
            continue
        if p1.target_specificity not in ("specific", "subfamily"):
            continue
        if named and not same_pk_target(p1.target_canonical, named):
            continue

        for p2 in victim_facts:
            if p2.role != "substrate":
                continue
            if p2.target_specificity not in ("specific", "subfamily"):
                continue
            if not same_pk_target(p1.target_canonical, p2.target_canonical):
                continue
            if named and not same_pk_target(p2.target_canonical, named):
                continue

            pred_dir = "increases" if p1.role == "inhibitor" else "decreases"
            rule_id = RULE_C1_PK_INH if p1.role == "inhibitor" else RULE_C2_PK_IND
            chain_mod = _combine_chain_modality(p1, p2)
            chain = _CandidateChain(
                rule_id=rule_id,
                direction_or_rel=pred_dir,
                shared_target=_shared_pk_target_label(p1.target_canonical, p2.target_canonical),
                chain_modality=chain_mod,
                premise_1=p1,
                premise_2=p2,
            )
            all_chains[pred_dir].append(chain)

            if config.enforce_weakest_modality and frame.modality == "asserted" and chain_mod != "asserted":
                continue
            valid_chains[pred_dir].append(chain)

    elapsed = frame.latency_sec + (time.perf_counter() - t0)

    # Directionless PK entailment ("A may alter the pharmacokinetics of B") — Phase 4B+
    if want_dir == "alters":
        combined_valid = valid_chains["increases"] + valid_chains["decreases"]
        # Guard against conditional tautologies ("can modify PK if X induces or inhibits...")
        if combined_valid and not _CONDITIONAL_IF_RE.search(claim_text or ""):
            best = _best_chain(combined_valid)
            return CompositionalVerdict(
                claim_id=frame.claim_id,
                verdict=VERDICT_COMPOSED_SUPPORT,
                accepted=True,
                flagged=False,
                rule_id=best.rule_id,
                shared_target=best.shared_target,
                chain_modality=best.chain_modality,
                flags=(FLAG_COMPOSED_NOT_OBSERVED,),
                premise_1=best.premise_1,
                premise_2=best.premise_2,
                note=f"composed_support_alters:{best.rule_id}:{best.shared_target}",
                latency_sec=elapsed,
                cost_usd=frame.cost_usd,
            )
        if not (all_chains["increases"] or all_chains["decreases"]):
            rev = _check_perp_victim_reversal(frame, kb, config, t0)
            if rev is not None:
                return rev
        if (all_chains["increases"] or all_chains["decreases"]) and not _CONDITIONAL_IF_RE.search(claim_text or ""):
            best_b = _best_chain(all_chains["increases"] + all_chains["decreases"])
            return CompositionalVerdict(
                claim_id=frame.claim_id,
                verdict=VERDICT_INSUFFICIENT,
                accepted=False,
                flagged=False,
                rule_id=best_b.rule_id,
                shared_target=best_b.shared_target,
                chain_modality=best_b.chain_modality,
                flags=(FLAG_WEAKEST_MODALITY_BLOCKED,),
                premise_1=best_b.premise_1,
                premise_2=best_b.premise_2,
                weakest_modality_blocked=True,
                note="weakest_modality_blocked",
                latency_sec=elapsed,
                cost_usd=frame.cost_usd,
            )
        return CompositionalVerdict(
            claim_id=frame.claim_id,
            verdict=VERDICT_INSUFFICIENT,
            accepted=False,
            flagged=False,
            note="conditional_or_no_pk_chain",
            latency_sec=elapsed,
            cost_usd=frame.cost_usd,
        )

    other_dir = "decreases" if want_dir == "increases" else "increases"
    potency_dominant_flag = False

    # Dual-direction ambiguity guard (§6.2.3) + optional clinical potency dominance (4B+)
    if valid_chains["increases"] and valid_chains["decreases"]:
        resolved = False
        if config.enable_potency_dominance:
            inc_strong = any(_is_strong_clinical_perp(c) for c in valid_chains["increases"])
            dec_strong = any(_is_strong_clinical_perp(c) for c in valid_chains["decreases"])
            inc_sm = any(_is_strong_or_mod_clinical_perp(c) for c in valid_chains["increases"])
            dec_sm = any(_is_strong_or_mod_clinical_perp(c) for c in valid_chains["decreases"])
            if inc_strong and not dec_sm:
                valid_chains["decreases"] = []
                potency_dominant_flag = True
                resolved = True
            elif dec_strong and not inc_sm:
                valid_chains["increases"] = []
                potency_dominant_flag = True
                resolved = True

        if not resolved:
            inc_best = _best_chain(valid_chains["increases"])
            dec_best = _best_chain(valid_chains["decreases"])
            return CompositionalVerdict(
                claim_id=frame.claim_id,
                verdict=VERDICT_INSUFFICIENT,
                accepted=False,
                flagged=False,
                shared_target=(
                    inc_best.shared_target
                    if inc_best.shared_target == dec_best.shared_target
                    else f"{inc_best.shared_target};{dec_best.shared_target}"
                ),
                flags=(FLAG_AMBIGUOUS_DUAL_DIRECTION,),
                dual_direction_ambiguous=True,
                note=f"dual_direction_ambiguous: inc={inc_best.shared_target} vs dec={dec_best.shared_target}",
                latency_sec=elapsed,
                cost_usd=frame.cost_usd,
            )

    # Support: valid chain matches claimed exposure direction.
    if valid_chains[want_dir]:
        best = _best_chain(valid_chains[want_dir])
        flags = (
            (FLAG_COMPOSED_NOT_OBSERVED, FLAG_COMPOSED_POTENCY_DOMINANT)
            if potency_dominant_flag
            else (FLAG_COMPOSED_NOT_OBSERVED,)
        )
        return CompositionalVerdict(
            claim_id=frame.claim_id,
            verdict=VERDICT_COMPOSED_SUPPORT,
            accepted=True,
            flagged=False,
            rule_id=best.rule_id,
            shared_target=best.shared_target,
            chain_modality=best.chain_modality,
            flags=flags,
            premise_1=best.premise_1,
            premise_2=best.premise_2,
            note=f"composed_support:{best.rule_id}:{best.shared_target}",
            latency_sec=elapsed,
            cost_usd=frame.cost_usd,
        )

    # Conflict: valid chain(s) predict ONLY the opposite direction AND zero chains match want_dir.
    if valid_chains[other_dir] and not all_chains[want_dir]:
        best = _best_chain(valid_chains[other_dir])
        flagged = _should_flag_conflict(best, config.conflict_mode)
        return CompositionalVerdict(
            claim_id=frame.claim_id,
            verdict=VERDICT_COMPOSED_CONFLICT,
            accepted=False,
            flagged=flagged,
            rule_id=best.rule_id,
            shared_target=best.shared_target,
            chain_modality=best.chain_modality,
            flags=(FLAG_COMPOSED_CONFLICT,),
            premise_1=best.premise_1,
            premise_2=best.premise_2,
            note=f"composed_conflict:claimed={want_dir},predicted={other_dir}:{best.shared_target}",
            latency_sec=elapsed,
            cost_usd=frame.cost_usd,
        )

    # Weakest-modality blocked diagnostic
    if all_chains[want_dir]:
        best_blocked = _best_chain(all_chains[want_dir])
        return CompositionalVerdict(
            claim_id=frame.claim_id,
            verdict=VERDICT_INSUFFICIENT,
            accepted=False,
            flagged=False,
            rule_id=best_blocked.rule_id,
            shared_target=best_blocked.shared_target,
            chain_modality=best_blocked.chain_modality,
            flags=(FLAG_WEAKEST_MODALITY_BLOCKED,),
            premise_1=best_blocked.premise_1,
            premise_2=best_blocked.premise_2,
            weakest_modality_blocked=True,
            note="weakest_modality_blocked",
            latency_sec=elapsed,
            cost_usd=frame.cost_usd,
        )

    # Rule C4: Asymmetric Perpetrator-Victim Reversal Refutation (when zero forward chain exists)
    rev = _check_perp_victim_reversal(frame, kb, config, t0)
    if rev is not None:
        return rev

    return CompositionalVerdict(
        claim_id=frame.claim_id,
        verdict=VERDICT_INSUFFICIENT,
        accepted=False,
        flagged=False,
        note="no_pk_chain",
        latency_sec=elapsed,
        cost_usd=frame.cost_usd,
    )


def _check_negated_pair_conflict(
    frame: ParsedClaimFrame,
    kb: UnifiedRoleKB,
    config: CompositionalConfig,
    t0: float,
) -> CompositionalVerdict:
    """Optional diagnostic (off by default): check if a negated PK interaction claim conflicts
    with an authoritative clinical strong inhibitor/inducer + sensitive substrate pair."""
    a_id, b_id = frame.perp_drug_id, frame.victim_drug_id
    elapsed = frame.latency_sec + (time.perf_counter() - t0)
    if not a_id or not b_id or a_id == b_id:
        return CompositionalVerdict(
            claim_id=frame.claim_id,
            verdict=VERDICT_INSUFFICIENT,
            accepted=False,
            flagged=False,
            note="negated_pair_claim",
            latency_sec=elapsed,
            cost_usd=frame.cost_usd,
        )

    clinical_tiers = tuple(t for t in config.kb_tiers if t in CLINICAL_AUTHORITY_TIERS)
    if not clinical_tiers:
        return CompositionalVerdict(
            claim_id=frame.claim_id,
            verdict=VERDICT_INSUFFICIENT,
            accepted=False,
            flagged=False,
            note="negated_pair_claim",
            latency_sec=elapsed,
            cost_usd=frame.cost_usd,
        )

    strong_chains: list[_CandidateChain] = []
    for perp_id, vic_id in ((a_id, b_id), (b_id, a_id)):
        p_facts = [
            f
            for f in kb.facts_for(perp_id, domain="pk", tiers=clinical_tiers)
            if f.role in ("inhibitor", "inducer")
            and f.evidence_grade == "clinical"
            and f.potency == "strong"
            and f.target_specificity in ("specific", "subfamily")
        ]
        v_facts = [
            f
            for f in kb.facts_for(vic_id, domain="pk", tiers=clinical_tiers)
            if f.role == "substrate"
            and f.evidence_grade == "clinical"
            and f.potency in ("sensitive", "major_evidence")
            and f.target_specificity in ("specific", "subfamily")
        ]
        for p1 in p_facts:
            for p2 in v_facts:
                if same_pk_target(p1.target_canonical, p2.target_canonical):
                    if frame.named_target_canonical and not (
                        same_pk_target(p1.target_canonical, frame.named_target_canonical)
                        and same_pk_target(p2.target_canonical, frame.named_target_canonical)
                    ):
                        continue
                    strong_chains.append(
                        _CandidateChain(
                            rule_id=RULE_C1_PK_INH if p1.role == "inhibitor" else RULE_C2_PK_IND,
                            direction_or_rel="increases" if p1.role == "inhibitor" else "decreases",
                            shared_target=_shared_pk_target_label(p1.target_canonical, p2.target_canonical),
                            chain_modality="asserted",
                            premise_1=p1,
                            premise_2=p2,
                        )
                    )

    if strong_chains:
        best = _best_chain(strong_chains)
        return CompositionalVerdict(
            claim_id=frame.claim_id,
            verdict=VERDICT_COMPOSED_CONFLICT,
            accepted=False,
            flagged=_should_flag_conflict(best, config.conflict_mode),
            rule_id=best.rule_id,
            shared_target=best.shared_target,
            chain_modality=best.chain_modality,
            flags=(FLAG_NEGATED_PAIR_CONFLICT,),
            premise_1=best.premise_1,
            premise_2=best.premise_2,
            note=f"negated_pair_conflict:{best.shared_target}",
            latency_sec=elapsed,
            cost_usd=frame.cost_usd,
        )

    return CompositionalVerdict(
        claim_id=frame.claim_id,
        verdict=VERDICT_INSUFFICIENT,
        accepted=False,
        flagged=False,
        note="negated_pair_claim",
        latency_sec=elapsed,
        cost_usd=frame.cost_usd,
    )


# ---------------------------------------------------------------------------
# Rule Family B — Two-Hop ChEMBL PD Shared-Target Composition (C3)
# ---------------------------------------------------------------------------


def _verify_pair_pd_chembl(
    frame: ParsedClaimFrame,
    kb: UnifiedRoleKB,
    config: CompositionalConfig,
    claim_text: str,
    t0: float,
) -> CompositionalVerdict:
    elapsed = frame.latency_sec + (time.perf_counter() - t0)
    if not config.use_chembl_pd or TIER3_CHEMBL not in config.kb_tiers:
        return CompositionalVerdict(
            claim_id=frame.claim_id,
            verdict=VERDICT_INSUFFICIENT,
            accepted=False,
            flagged=False,
            note="pd_rule_disabled",
            latency_sec=elapsed,
            cost_usd=frame.cost_usd,
        )

    if frame.polarity == "negated":
        return CompositionalVerdict(
            claim_id=frame.claim_id,
            verdict=VERDICT_INSUFFICIENT,
            accepted=False,
            flagged=False,
            note="negated_pd_claim",
            latency_sec=elapsed,
            cost_usd=frame.cost_usd,
        )

    a_id = frame.perp_drug_id
    b_id = frame.victim_drug_id
    pd_kind = frame.pd_relation_kind
    if (
        not a_id
        or not b_id
        or a_id == b_id
        or pd_kind not in ("additive_overlapping", "antagonistic_counteractive", "generic_pd")
    ):
        return CompositionalVerdict(
            claim_id=frame.claim_id,
            verdict=VERDICT_INSUFFICIENT,
            accepted=False,
            flagged=False,
            note="incomplete_pair_pd_frame",
            latency_sec=elapsed,
            cost_usd=frame.cost_usd,
        )

    facts_a = kb.facts_for(a_id, domain="pd", tiers=(TIER3_CHEMBL,))
    facts_b = kb.facts_for(b_id, domain="pd", tiers=(TIER3_CHEMBL,))

    def _eligible_pd(facts: Sequence[RoleFact]) -> dict[str, list[RoleFact]]:
        by_target: dict[str, list[RoleFact]] = defaultdict(list)
        for f in facts:
            if not f.target_canonical or f.target_specificity != "specific":
                continue
            if f.polarity_group not in ("pd_neg", "pd_pos"):
                continue
            if config.clinical_only_premises and f.evidence_grade in ("in_vitro_only", "tbd"):
                continue
            if is_pk_metabolizing_target(f.target_canonical, f.target_symbol, f.target_name):
                continue
            by_target[f.target_canonical].append(f)
        return by_target

    by_a = _eligible_pd(facts_a)
    by_b = _eligible_pd(facts_b)
    shared_ids = sorted(set(by_a) & set(by_b))
    if not shared_ids:
        return CompositionalVerdict(
            claim_id=frame.claim_id,
            verdict=VERDICT_INSUFFICIENT,
            accepted=False,
            flagged=False,
            note="no_shared_chembl_pd_target",
            latency_sec=frame.latency_sec + (time.perf_counter() - t0),
            cost_usd=frame.cost_usd,
        )

    all_chains: dict[str, list[_CandidateChain]] = {"same": [], "opposite": []}
    valid_chains: dict[str, list[_CandidateChain]] = {"same": [], "opposite": []}

    for tid in shared_ids:
        for fa in by_a[tid]:
            for fb in by_b[tid]:
                rel = "same" if fa.polarity_group == fb.polarity_group else "opposite"
                chain_mod = _combine_chain_modality(fa, fb)
                target_label = f"{tid} ({fa.target_symbol})" if fa.target_symbol else tid
                chain = _CandidateChain(
                    rule_id=RULE_C3_PD_SHARED,
                    direction_or_rel=rel,
                    shared_target=target_label,
                    chain_modality=chain_mod,
                    premise_1=fa,
                    premise_2=fb,
                )
                all_chains[rel].append(chain)
                if config.enforce_weakest_modality and frame.modality == "asserted" and chain_mod != "asserted":
                    continue
                valid_chains[rel].append(chain)

    elapsed = frame.latency_sec + (time.perf_counter() - t0)

    if pd_kind == "generic_pd":
        combined = valid_chains["same"] + valid_chains["opposite"]
        if combined:
            best = _best_chain(combined)
            return CompositionalVerdict(
                claim_id=frame.claim_id,
                verdict=VERDICT_COMPOSED_SUPPORT,
                accepted=True,
                flagged=False,
                rule_id=RULE_C3_PD_SHARED,
                shared_target=best.shared_target,
                chain_modality=best.chain_modality,
                flags=(FLAG_COMPOSED_NOT_OBSERVED,),
                premise_1=best.premise_1,
                premise_2=best.premise_2,
                note=f"composed_pd_generic:{best.shared_target}",
                latency_sec=elapsed,
                cost_usd=frame.cost_usd,
            )
        all_any = all_chains["same"] + all_chains["opposite"]
        if all_any:
            best_b = _best_chain(all_any)
            return CompositionalVerdict(
                claim_id=frame.claim_id,
                verdict=VERDICT_INSUFFICIENT,
                accepted=False,
                flagged=False,
                rule_id=RULE_C3_PD_SHARED,
                shared_target=best_b.shared_target,
                chain_modality=best_b.chain_modality,
                flags=(FLAG_WEAKEST_MODALITY_BLOCKED,),
                premise_1=best_b.premise_1,
                premise_2=best_b.premise_2,
                weakest_modality_blocked=True,
                note="weakest_modality_blocked",
                latency_sec=elapsed,
                cost_usd=frame.cost_usd,
            )
        return CompositionalVerdict(
            claim_id=frame.claim_id,
            verdict=VERDICT_INSUFFICIENT,
            accepted=False,
            flagged=False,
            note="no_valid_pd_chain",
            latency_sec=elapsed,
            cost_usd=frame.cost_usd,
        )

    want_rel = "same" if pd_kind == "additive_overlapping" else "opposite"
    other_rel = "opposite" if want_rel == "same" else "same"

    if valid_chains["same"] and valid_chains["opposite"]:
        b_same = _best_chain(valid_chains["same"])
        b_opp = _best_chain(valid_chains["opposite"])
        return CompositionalVerdict(
            claim_id=frame.claim_id,
            verdict=VERDICT_INSUFFICIENT,
            accepted=False,
            flagged=False,
            shared_target=f"{b_same.shared_target};{b_opp.shared_target}",
            flags=(FLAG_AMBIGUOUS_DUAL_DIRECTION,),
            dual_direction_ambiguous=True,
            note="dual_pd_polarity_ambiguous",
            latency_sec=elapsed,
            cost_usd=frame.cost_usd,
        )

    if valid_chains[want_rel]:
        if want_rel == "same" and _is_strict_supra_additive_claim(claim_text):
            return CompositionalVerdict(
                claim_id=frame.claim_id,
                verdict=VERDICT_INSUFFICIENT,
                accepted=False,
                flagged=False,
                note="supra_additive_synergy_not_licensed",
                latency_sec=elapsed,
                cost_usd=frame.cost_usd,
            )
        best = _best_chain(valid_chains[want_rel])
        return CompositionalVerdict(
            claim_id=frame.claim_id,
            verdict=VERDICT_COMPOSED_SUPPORT,
            accepted=True,
            flagged=False,
            rule_id=RULE_C3_PD_SHARED,
            shared_target=best.shared_target,
            chain_modality=best.chain_modality,
            flags=(FLAG_COMPOSED_NOT_OBSERVED,),
            premise_1=best.premise_1,
            premise_2=best.premise_2,
            note=f"composed_pd_support:{pd_kind}:{best.shared_target}",
            latency_sec=elapsed,
            cost_usd=frame.cost_usd,
        )

    if valid_chains[other_rel] and not all_chains[want_rel]:
        best = _best_chain(valid_chains[other_rel])
        flagged = _should_flag_conflict(best, config.conflict_mode)
        return CompositionalVerdict(
            claim_id=frame.claim_id,
            verdict=VERDICT_COMPOSED_CONFLICT,
            accepted=False,
            flagged=flagged,
            rule_id=RULE_C3_PD_SHARED,
            shared_target=best.shared_target,
            chain_modality=best.chain_modality,
            flags=(FLAG_COMPOSED_CONFLICT,),
            premise_1=best.premise_1,
            premise_2=best.premise_2,
            note=f"composed_pd_conflict:claimed={pd_kind},predicted={other_rel}:{best.shared_target}",
            latency_sec=elapsed,
            cost_usd=frame.cost_usd,
        )

    if all_chains[want_rel]:
        best_b = _best_chain(all_chains[want_rel])
        return CompositionalVerdict(
            claim_id=frame.claim_id,
            verdict=VERDICT_INSUFFICIENT,
            accepted=False,
            flagged=False,
            rule_id=RULE_C3_PD_SHARED,
            shared_target=best_b.shared_target,
            chain_modality=best_b.chain_modality,
            flags=(FLAG_WEAKEST_MODALITY_BLOCKED,),
            premise_1=best_b.premise_1,
            premise_2=best_b.premise_2,
            weakest_modality_blocked=True,
            note="weakest_modality_blocked",
            latency_sec=elapsed,
            cost_usd=frame.cost_usd,
        )

    return CompositionalVerdict(
        claim_id=frame.claim_id,
        verdict=VERDICT_INSUFFICIENT,
        accepted=False,
        flagged=False,
        note="no_valid_pd_chain",
        latency_sec=elapsed,
        cost_usd=frame.cost_usd,
    )


# ---------------------------------------------------------------------------
# Rule C3-Axis — Convergent Clinical-Axis PD Composition (Phase 4B+)
# ---------------------------------------------------------------------------


def _verify_pair_pd_axis(
    frame: ParsedClaimFrame,
    pd_axis_kb: ClinicalPDAxisKB | None,
    config: CompositionalConfig,
    claim_text: str,
    t0: float,
) -> CompositionalVerdict | None:
    """Verify convergent clinical-axis PD pair claims using DrugBank categories + WHO ATC.

    Returns a `CompositionalVerdict` if a PD axis match/conflict/block occurs, or `None` if
    the claim is not an eligible PD axis claim (allowing PK/ChEMBL rules to handle it).
    """
    if not config.use_pd_axis or pd_axis_kb is None or TIER4A_DRUGBANK_CAT not in config.kb_tiers:
        return None
    if frame.polarity == "negated":
        return None

    a_id = frame.perp_drug_id
    b_id = frame.victim_drug_id
    if not a_id or not b_id or a_id == b_id:
        return None

    claimed = extract_claimed_pd_axes(claim_text)

    # Determine whether this claim qualifies as a clinical PD axis claim
    is_named_axis_claim = bool(claimed.axes) and not claimed.has_pk_mechanism_cue
    is_generic_pd_claim = (
        claimed.is_generic_pd_only
        and not claimed.has_pk_mechanism_cue
        and (frame.frame_kind == "pair_pd" or claimed.relation_kind == "generic_pd")
    )
    if not is_named_axis_claim and not is_generic_pd_claim:
        return None

    # Resolve target axes & primary_only requirement
    target_axes = claimed.axes if is_named_axis_claim else None
    primary_only = is_generic_pd_claim  # Generic "PD interaction" MUST rest on primary shared axes!

    fa_list = pd_axis_kb.facts_for(a_id, axes=target_axes, primary_only=primary_only)
    fb_list = pd_axis_kb.facts_for(b_id, axes=target_axes, primary_only=primary_only)
    if not fa_list or not fb_list:
        return None

    by_a: dict[str, list[PDAxisFact]] = defaultdict(list)
    by_b: dict[str, list[PDAxisFact]] = defaultdict(list)
    for f in fa_list:
        by_a[f.axis_id].append(f)
    for f in fb_list:
        by_b[f.axis_id].append(f)

    shared_axes = sorted(set(by_a) & set(by_b))
    if not shared_axes:
        return None

    # Determine claimed PD relation direction
    pd_kind = claimed.relation_kind or frame.pd_relation_kind
    if not pd_kind and frame.frame_kind == "pair_pk":
        if frame.effect_direction == "increases":
            pd_kind = "additive_overlapping"
        elif frame.effect_direction == "decreases":
            pd_kind = "antagonistic_counteractive"
    if not pd_kind:
        return None

    all_chains: dict[str, list[_CandidateChain]] = {"same": [], "opposite": []}
    valid_chains: dict[str, list[_CandidateChain]] = {"same": [], "opposite": []}

    for axis_id in shared_axes:
        for fa in by_a[axis_id]:
            for fb in by_b[axis_id]:
                rel = "same" if fa.axis_polarity == fb.axis_polarity else "opposite"
                rf_a = fa.to_role_fact()
                rf_b = fb.to_role_fact()
                chain_mod = _combine_chain_modality(rf_a, rf_b)
                chain = _CandidateChain(
                    rule_id=RULE_C3_PD_AXIS,
                    direction_or_rel=rel,
                    shared_target=axis_id,
                    chain_modality=chain_mod,
                    premise_1=rf_a,
                    premise_2=rf_b,
                )
                all_chains[rel].append(chain)
                if config.enforce_weakest_modality and frame.modality == "asserted" and chain_mod != "asserted":
                    continue
                valid_chains[rel].append(chain)

    elapsed = frame.latency_sec + (time.perf_counter() - t0)

    # Generic PD claim: supported by any valid primary asserted shared axis
    if pd_kind == "generic_pd":
        combined = valid_chains["same"] + valid_chains["opposite"]
        if combined:
            best = _best_chain(combined)
            return CompositionalVerdict(
                claim_id=frame.claim_id,
                verdict=VERDICT_COMPOSED_SUPPORT,
                accepted=True,
                flagged=False,
                rule_id=RULE_C3_PD_AXIS,
                shared_target=best.shared_target,
                chain_modality=best.chain_modality,
                flags=(FLAG_COMPOSED_NOT_OBSERVED,),
                premise_1=best.premise_1,
                premise_2=best.premise_2,
                note=f"composed_pd_axis_generic:{best.shared_target}",
                latency_sec=elapsed,
                cost_usd=frame.cost_usd,
            )
        return None

    # For directional named-axis claims: prefer primary-primary pairs when both primary and secondary exist
    def _prefer_primary(chains: list[_CandidateChain]) -> list[_CandidateChain]:
        prim = [c for c in chains if c.premise_1.potency == "primary" and c.premise_2.potency == "primary"]
        return prim if prim else chains

    same_valid = _prefer_primary(valid_chains["same"])
    opp_valid = _prefer_primary(valid_chains["opposite"])

    # If one polarity has a primary-primary chain and the other only has secondary side-effect chains,
    # let the primary-primary mechanism govern!
    same_has_prim = any(c.premise_1.potency == "primary" and c.premise_2.potency == "primary" for c in same_valid)
    opp_has_prim = any(c.premise_1.potency == "primary" and c.premise_2.potency == "primary" for c in opp_valid)
    if same_has_prim and not opp_has_prim:
        opp_valid = []
    elif opp_has_prim and not same_has_prim:
        same_valid = []

    if same_valid and opp_valid:
        b_same = _best_chain(same_valid)
        b_opp = _best_chain(opp_valid)
        return CompositionalVerdict(
            claim_id=frame.claim_id,
            verdict=VERDICT_INSUFFICIENT,
            accepted=False,
            flagged=False,
            shared_target=f"{b_same.shared_target};{b_opp.shared_target}",
            flags=(FLAG_AMBIGUOUS_DUAL_DIRECTION,),
            dual_direction_ambiguous=True,
            note="dual_pd_axis_polarity_ambiguous",
            latency_sec=elapsed,
            cost_usd=frame.cost_usd,
        )

    want_rel = "same" if pd_kind == "additive_overlapping" else "opposite"
    other_rel = "opposite" if want_rel == "same" else "same"
    chosen_valid = {"same": same_valid, "opposite": opp_valid}

    if chosen_valid[want_rel]:
        if want_rel == "same" and _is_strict_supra_additive_claim(claim_text):
            return CompositionalVerdict(
                claim_id=frame.claim_id,
                verdict=VERDICT_INSUFFICIENT,
                accepted=False,
                flagged=False,
                note="supra_additive_synergy_not_licensed",
                latency_sec=elapsed,
                cost_usd=frame.cost_usd,
            )
        best = _best_chain(chosen_valid[want_rel])
        return CompositionalVerdict(
            claim_id=frame.claim_id,
            verdict=VERDICT_COMPOSED_SUPPORT,
            accepted=True,
            flagged=False,
            rule_id=RULE_C3_PD_AXIS,
            shared_target=best.shared_target,
            chain_modality=best.chain_modality,
            flags=(FLAG_COMPOSED_NOT_OBSERVED,),
            premise_1=best.premise_1,
            premise_2=best.premise_2,
            note=f"composed_pd_axis_support:{pd_kind}:{best.shared_target}",
            latency_sec=elapsed,
            cost_usd=frame.cost_usd,
        )

    # Conflict on PD axis: ONLY when both opposing premises are primary mechanisms!
    prim_other = [
        c for c in chosen_valid[other_rel]
        if c.premise_1.potency == "primary" and c.premise_2.potency == "primary"
    ]
    if prim_other and not all_chains[want_rel]:
        best = _best_chain(prim_other)
        flagged = _should_flag_conflict(best, config.conflict_mode)
        return CompositionalVerdict(
            claim_id=frame.claim_id,
            verdict=VERDICT_COMPOSED_CONFLICT,
            accepted=False,
            flagged=flagged,
            rule_id=RULE_C3_PD_AXIS,
            shared_target=best.shared_target,
            chain_modality=best.chain_modality,
            flags=(FLAG_COMPOSED_CONFLICT,),
            premise_1=best.premise_1,
            premise_2=best.premise_2,
            note=f"composed_pd_axis_conflict:claimed={pd_kind},predicted={other_rel}:{best.shared_target}",
            latency_sec=elapsed,
            cost_usd=frame.cost_usd,
        )

    if all_chains[want_rel]:
        best_b = _best_chain(all_chains[want_rel])
        return CompositionalVerdict(
            claim_id=frame.claim_id,
            verdict=VERDICT_INSUFFICIENT,
            accepted=False,
            flagged=False,
            rule_id=RULE_C3_PD_AXIS,
            shared_target=best_b.shared_target,
            chain_modality=best_b.chain_modality,
            flags=(FLAG_WEAKEST_MODALITY_BLOCKED,),
            premise_1=best_b.premise_1,
            premise_2=best_b.premise_2,
            weakest_modality_blocked=True,
            note="weakest_modality_blocked",
            latency_sec=elapsed,
            cost_usd=frame.cost_usd,
        )

    return None


# ---------------------------------------------------------------------------
# Public Entry Points
# ---------------------------------------------------------------------------


def verify_compositional_frame(
    frame: ParsedClaimFrame,
    kb: UnifiedRoleKB,
    config: CompositionalConfig | None = None,
    *,
    claim_text: str = "",
    pd_axis_kb: ClinicalPDAxisKB | None = None,
) -> CompositionalVerdict:
    """Evaluate a single `ParsedClaimFrame` with deterministic two-hop PK/PD composition."""
    t0 = time.perf_counter()
    cfg = config or CompositionalConfig.from_preset()

    if frame.frame_kind == "pair_pk":
        # If claim explicitly targets a clinical PD axis without PK mechanism wording
        # (e.g., "increases the risk of hypoglycemia"), try Rule C3_PD_AXIS first when enabled.
        if cfg.use_pd_axis and pd_axis_kb is not None and claim_text:
            pd_axis_res = _verify_pair_pd_axis(frame, pd_axis_kb, cfg, claim_text=claim_text, t0=t0)
            if pd_axis_res is not None:
                return pd_axis_res
        return _verify_pair_pk(frame, kb, cfg, claim_text=claim_text, t0=t0)

    if frame.frame_kind == "pair_pd":
        chembl_res = _verify_pair_pd_chembl(frame, kb, cfg, claim_text=claim_text, t0=t0)
        if chembl_res.verdict != VERDICT_INSUFFICIENT or chembl_res.dual_direction_ambiguous:
            return chembl_res
        if cfg.use_pd_axis and pd_axis_kb is not None:
            pd_axis_res = _verify_pair_pd_axis(frame, pd_axis_kb, cfg, claim_text=claim_text, t0=t0)
            if pd_axis_res is not None:
                return pd_axis_res
        return chembl_res

    return CompositionalVerdict(
        claim_id=frame.claim_id,
        verdict=VERDICT_INSUFFICIENT,
        accepted=False,
        flagged=False,
        note=f"non_pair_frame:{frame.frame_kind}",
        latency_sec=frame.latency_sec + (time.perf_counter() - t0),
        cost_usd=frame.cost_usd,
    )


def verify_compositional_batch(
    frames: Sequence[ParsedClaimFrame],
    kb: UnifiedRoleKB,
    config: CompositionalConfig | None = None,
    *,
    claim_texts: Sequence[str] | None = None,
    pd_axis_kb: ClinicalPDAxisKB | None = None,
) -> list[CompositionalVerdict]:
    """Evaluate a sequence of `ParsedClaimFrame` objects deterministically."""
    cfg = config or CompositionalConfig.from_preset()
    texts = claim_texts if claim_texts is not None else [""] * len(frames)
    if len(texts) != len(frames):
        raise ValueError("claim_texts length must match frames length")
    return [
        verify_compositional_frame(frame, kb, cfg, claim_text=ct, pd_axis_kb=pd_axis_kb)
        for frame, ct in zip(frames, texts)
    ]


def summarize_compositional_counts(verdicts: Sequence[CompositionalVerdict]) -> dict[str, int]:
    """Aggregate compositional diagnostic counts required by `compositional_eval.csv` (§9.2)."""
    return {
        "n_composed_support": sum(1 for v in verdicts if v.verdict == VERDICT_COMPOSED_SUPPORT),
        "n_composed_conflict": sum(1 for v in verdicts if v.verdict == VERDICT_COMPOSED_CONFLICT),
        "n_composed_pk_inh": sum(
            1 for v in verdicts if v.verdict == VERDICT_COMPOSED_SUPPORT and v.rule_id == RULE_C1_PK_INH
        ),
        "n_composed_pk_ind": sum(
            1 for v in verdicts if v.verdict == VERDICT_COMPOSED_SUPPORT and v.rule_id == RULE_C2_PK_IND
        ),
        "n_composed_pd_shared": sum(
            1 for v in verdicts if v.verdict == VERDICT_COMPOSED_SUPPORT and v.rule_id == RULE_C3_PD_SHARED
        ),
        "n_composed_pd_axis": sum(
            1 for v in verdicts if v.verdict == VERDICT_COMPOSED_SUPPORT and v.rule_id == RULE_C3_PD_AXIS
        ),
        "n_composed_c4_reversal": sum(
            1 for v in verdicts if v.verdict == VERDICT_COMPOSED_CONFLICT and v.rule_id == RULE_C4_PERP_VICTIM_REVERSAL
        ),
        "n_weakest_modality_blocked": sum(1 for v in verdicts if v.weakest_modality_blocked),
        "n_dual_direction_ambiguous": sum(1 for v in verdicts if v.dual_direction_ambiguous),
    }
