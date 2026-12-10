"""Cross-Modal KB Evidence Linearizer (Phase 5A, Novelty 1, v2).

Deterministically selects and verbalizes matched `UnifiedRoleKB` (Tiers 1–4a) and
`ClinicalPDAxisKB` facts plus candidate two-hop PK/PD chains for `(drug_a_id, drug_b_id, claim_text)`
into concise, provenance-tagged structured evidence lines fed jointly with retrieved prose
into our locally fine-tuned 3-class verifiers.

Design invariants:
  - Strict structured tiers (`tier1_fda`, `tier2_flockhart`, `tier3_chembl`, `tier4a_drugbank_cat`)
    by default; always excludes `evidence_grade == "tbd"` rows.
  - Honors Leave-Pair-Out `exclude_pair=(drug_a_id, drug_b_id)` on `kb.facts_for(...)`.
  - Hard token/character budget cap (`max_kb_facts=6`, `max_kb_chars=900`) so retrieved prose
    is never crowded out.
  - Deduplicates by `(drugbank_id, role, target_canonical, potency)` keeping highest clinical
    authority tier first.
  - Clean `prose_only` vs. `prose_plus_kb` ablation helper that degrades gracefully on empty KB
    (e.g., SciFact abstracts or drugs absent from curated tables).
  - Zero module-level mutable global state; zero network or GPU calls.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from src.adjudication.normalisation import (
    FAMILY as NORM_FAMILY,
    SPECIFIC as NORM_SPECIFIC,
    TargetKey,
    _CYP_SPECIFIC,
    _NAMED,
    _NAMED_FAMILY,
    _NUMBERED_FAMILY,
    resolve as resolve_pk_mention,
)
from src.v2.pd_axis_kb import ClinicalPDAxisKB, PDAxisFact, extract_claimed_pd_axes
from src.v2.role_kb import (
    STRUCTURED_TIERS,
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
# Constants & Ranking Tables
# ---------------------------------------------------------------------------

DEFAULT_MAX_KB_FACTS: int = 6
DEFAULT_MAX_KB_CHARS: int = 900

MODE_PROSE_ONLY = "prose_only"
MODE_PROSE_PLUS_KB = "prose_plus_kb"
VALID_AUGMENT_MODES: frozenset[str] = frozenset({MODE_PROSE_ONLY, MODE_PROSE_PLUS_KB})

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
    "major_evidence": 1,
    "moderate": 2,
    "moderate_sensitive": 2,
    "moderate_evidence": 3,
    "weak": 4,
    "weak_evidence": 5,
    "": 6,
}

_TIER_PREFIX: dict[str, str] = {
    TIER1_FDA: "[FDA-CYP]",
    TIER2_FLOCKHART: "[Flockhart-CYP]",
    TIER3_CHEMBL: "[ChEMBL-37]",
    TIER4A_DRUGBANK_CAT: "[DrugBank-PK]",
    TIER4B_PROFILE_TEXT: "[Profile-PK]",
    TIER4C_DDINTER_LABEL: "[Label-PK]",
}

_POTENCY_DISPLAY: dict[str, str] = {
    "strong": "strong",
    "moderate": "moderate",
    "weak": "weak",
    "sensitive": "sensitive",
    "moderate_sensitive": "moderately sensitive",
    "major_evidence": "major",
    "moderate_evidence": "moderate",
    "weak_evidence": "weak",
}

_VOWEL_START_RE = re.compile(r"^[aeiou]", re.IGNORECASE)
_WS_RE = re.compile(r"\s+")
_CYP_FAMILY_MENTION_RE = re.compile(
    r"\b(?:cytochrome\s+p[-\s]?450|cyp\s*(?:450)?)\s*(?:enzymes?|isoenzymes?|isoforms?|system|pathways?)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class KBLinearizationResult:
    """Deterministic output of cross-modal KB evidence linearization."""

    sentences: tuple[str, ...]
    kb_text: str
    n_facts: int
    n_chars: int
    matched_pk_targets: tuple[str, ...]
    matched_pd_axes: tuple[str, ...]
    truncated: bool


# ---------------------------------------------------------------------------
# Target & Mention Extraction Helpers
# ---------------------------------------------------------------------------


def _indefinite_article(phrase: str) -> str:
    clean = phrase.strip()
    if not clean:
        return "a"
    return "an" if _VOWEL_START_RE.match(clean) else "a"


def extract_claim_pk_targets(claim_text: str) -> tuple[TargetKey, ...]:
    """Extract all distinct specific and family-level PK targets mentioned in `claim_text`."""
    text = _WS_RE.sub(" ", str(claim_text or "").strip())
    if not text:
        return ()

    found: list[TargetKey] = []
    seen: set[tuple[str, str]] = set()

    def _add(tk: TargetKey | None) -> None:
        if tk is None:
            return
        k = (tk.canonical, tk.specificity)
        if k not in seen:
            seen.add(k)
            found.append(tk)

    # 1. Specific CYP isoforms (all occurrences, e.g. "CYP3A4 and CYP2C9")
    for m in _CYP_SPECIFIC.finditer(text):
        iso = (m.group(1) or m.group(2) or "").upper()
        if iso:
            _add(TargetKey(f"CYP{iso}", "CYP", NORM_SPECIFIC, m.group(0)))

    # 2. Named specific transporters / enzymes (P-gp, BCRP, OATP1B1, COX-1/2, MAO-A/B, etc.)
    for canonical, (family, pattern) in _NAMED.items():
        m = re.search(pattern, text, re.IGNORECASE)
        if m:
            _add(TargetKey(canonical, family, NORM_SPECIFIC, m.group(0)))

    # 3. Numbered family members (UGT1A1, OAT3, OCT2, SLC..., ABC...)
    for m in _NUMBERED_FAMILY.finditer(text):
        fam = m.group(1).upper()
        iso = m.group(2).upper()
        _add(TargetKey(f"{fam}{iso}", fam, NORM_SPECIFIC, m.group(0)))

    # 4. Family-level CYP / transporter mentions (only if no specific member of that family found)
    specific_families = {t.family for t in found if t.specificity == NORM_SPECIFIC}
    if "CYP" not in specific_families:
        m_fam = _CYP_FAMILY_MENTION_RE.search(text)
        if m_fam:
            _add(TargetKey("CYP", "CYP", NORM_FAMILY, m_fam.group(0)))
    for family, pattern in _NAMED_FAMILY.items():
        if family not in specific_families:
            m = re.search(pattern, text, re.IGNORECASE)
            if m:
                _add(TargetKey(family, family, NORM_FAMILY, m.group(0)))

    # Fallback via resolve_pk_mention for edge phrasings
    if not found:
        _add(resolve_pk_mention(text))

    return tuple(found)


def _pk_fact_matches_claim_targets(fact: RoleFact, targets: Sequence[TargetKey]) -> bool:
    if fact.domain != "pk" or not targets:
        return False
    for tk in targets:
        if tk.specificity == NORM_SPECIFIC:
            if same_pk_target(tk.canonical, fact.target_canonical):
                return True
        elif tk.specificity == NORM_FAMILY:
            if fact.target_family.upper() == tk.family.upper():
                return True
    return False


def _pd_fact_matches_claim_text(fact: RoleFact, claim_lower: str) -> bool:
    """Return True if a ChEMBL PD fact's target symbol or target name appears in `claim_lower`."""
    if fact.domain != "pd" or not claim_lower:
        return False
    sym = (fact.target_symbol or "").strip().lower()
    if len(sym) >= 3 and re.search(rf"\b{re.escape(sym)}\b", claim_lower):
        return True
    tname = _WS_RE.sub(" ", (fact.target_name or "").strip().lower())
    if len(tname) >= 5:
        if tname in claim_lower:
            return True
        # Match informative head phrase before comma/parenthesis (e.g., "beta-1 adrenergic receptor")
        head = re.split(r"[,(;]", tname, maxsplit=1)[0].strip()
        if len(head) >= 6 and head in claim_lower:
            return True
    return False


# ---------------------------------------------------------------------------
# Deterministic Fact Verbalization
# ---------------------------------------------------------------------------


def _fact_sort_key(fact: RoleFact) -> tuple[int, int, int, str, str, str]:
    """Deterministic clinical-authority ordering (lower tuple = higher priority)."""
    return (
        TIER_AUTHORITY_RANK.get(fact.source_tier, 99),
        _EVIDENCE_GRADE_RANK.get(fact.evidence_grade, 99),
        _POTENCY_RANK.get(fact.potency, 99),
        fact.drugbank_id,
        fact.target_canonical,
        fact.role,
    )


def verbalize_role_fact(fact: RoleFact, drug_display_name: str = "") -> str:
    """Render a single `RoleFact` as a concise, provenance-tagged sentence (§5.1)."""
    drug = (drug_display_name or fact.drug_name or fact.drugbank_id).strip()
    prefix = _TIER_PREFIX.get(fact.source_tier, "[KB]")
    role_disp = (fact.role or "agent").replace("_", " ").strip()
    pot_disp = _POTENCY_DISPLAY.get(fact.potency, "").strip()

    if fact.domain == "pd":
        t_name = (fact.target_name or fact.target_canonical or "unknown target").strip()
        t_sym = (fact.target_symbol or "").strip()
        art = _indefinite_article(role_disp)
        if t_sym and t_sym.lower() != t_name.lower():
            return f"{prefix} {drug} is {art} {role_disp} of {t_name} ({t_sym})."
        return f"{prefix} {drug} is {art} {role_disp} of {t_name}."

    # PK fact formatting
    target = (fact.target_canonical or fact.target_symbol or fact.target_name or "unknown enzyme").strip()
    parts: list[str] = []
    if pot_disp:
        parts.append(pot_disp)
    if fact.source_tier == TIER1_FDA:
        parts.append("clinical")
    elif fact.source_tier == TIER2_FLOCKHART:
        if fact.evidence_grade == "in_vitro_only":
            parts.append("in vitro")
        elif fact.evidence_grade == "clinical":
            parts.append("clinical")
    parts.append(role_disp)
    descriptor = " ".join(parts)
    art = _indefinite_article(descriptor)
    return f"{prefix} {drug} is {art} {descriptor} of {target}."


def verbalize_pd_axis_pair(
    axis_id: str,
    drug_a_name: str,
    pol_a: str,
    drug_b_name: str,
    pol_b: str,
) -> str:
    """Render a shared `ClinicalPDAxisKB` pair fact (§5.1)."""
    return (
        f"[PD-Axis] {drug_a_name.strip()} ({pol_a}) and "
        f"{drug_b_name.strip()} ({pol_b}) share clinical axis {axis_id}."
    )


# ---------------------------------------------------------------------------
# Main Linearizer
# ---------------------------------------------------------------------------


def _filter_allowed_facts(
    kb: UnifiedRoleKB,
    drugbank_id: str,
    *,
    allowed_tiers: frozenset[str],
    exclude_pair: tuple[str, str] | None,
) -> list[RoleFact]:
    if not drugbank_id:
        return []
    rows = kb.facts_for(drugbank_id, tiers=allowed_tiers, exclude_pair=exclude_pair)
    # Always exclude `tbd` rows and uninformative `unknown` ChEMBL roles
    return [
        f
        for f in rows
        if f.evidence_grade != "tbd" and (f.domain != "pd" or f.role not in ("", "unknown"))
    ]


def _select_two_hop_pk_facts(
    facts_a: Sequence[RoleFact],
    facts_b: Sequence[RoleFact],
    claim_pk_targets: Sequence[TargetKey],
) -> list[RoleFact]:
    """Find candidate two-hop PK chains (inhibitor/inducer on one drug + substrate on the other)."""
    pk_a = [f for f in facts_a if f.domain == "pk" and f.target_specificity == NORM_SPECIFIC]
    pk_b = [f for f in facts_b if f.domain == "pk" and f.target_specificity == NORM_SPECIFIC]
    if not pk_a or not pk_b:
        return []

    chains: list[tuple[tuple[int, int, int, int], RoleFact, RoleFact]] = []
    for perp_list, sub_list in ((pk_a, pk_b), (pk_b, pk_a)):
        perps = [f for f in perp_list if f.role in ("inhibitor", "inducer")]
        subs = [f for f in sub_list if f.role == "substrate"]
        for p in perps:
            for s in subs:
                if not same_pk_target(p.target_canonical, s.target_canonical):
                    continue
                claim_bonus = 0 if _pk_fact_matches_claim_targets(p, claim_pk_targets) else 1
                rank = (
                    claim_bonus,
                    TIER_AUTHORITY_RANK.get(p.source_tier, 99) + TIER_AUTHORITY_RANK.get(s.source_tier, 99),
                    _EVIDENCE_GRADE_RANK.get(p.evidence_grade, 99) + _EVIDENCE_GRADE_RANK.get(s.evidence_grade, 99),
                    _POTENCY_RANK.get(p.potency, 99) + _POTENCY_RANK.get(s.potency, 99),
                )
                chains.append((rank, p, s))

    chains.sort(key=lambda x: (x[0], _fact_sort_key(x[1]), _fact_sort_key(x[2])))
    out: list[RoleFact] = []
    for _, p, s in chains:
        out.append(p)
        out.append(s)
    return out


def _select_shared_pd_target_facts(
    facts_a: Sequence[RoleFact],
    facts_b: Sequence[RoleFact],
) -> list[RoleFact]:
    """Find shared ChEMBL 37 therapeutic PD targets (excluding drug-metabolizing PK CYPs)."""
    pd_a = [
        f for f in facts_a
        if f.domain == "pd" and f.target_canonical and not is_pk_metabolizing_target(f)
    ]
    pd_b = [
        f for f in facts_b
        if f.domain == "pd" and f.target_canonical and not is_pk_metabolizing_target(f)
    ]
    if not pd_a or not pd_b:
        return []

    by_target_b: dict[str, list[RoleFact]] = {}
    for fb in sorted(pd_b, key=_fact_sort_key):
        by_target_b.setdefault(fb.target_canonical, []).append(fb)

    out: list[RoleFact] = []
    for fa in sorted(pd_a, key=_fact_sort_key):
        matches_b = by_target_b.get(fa.target_canonical)
        if matches_b:
            out.append(fa)
            out.append(matches_b[0])
    return out


def _select_shared_pd_axis_lines(
    pd_axis_kb: ClinicalPDAxisKB | None,
    drug_a_id: str,
    drug_b_id: str,
    drug_a_name: str,
    drug_b_name: str,
    claimed_axes: Sequence[str],
) -> list[tuple[tuple[str, str, str], str]]:
    """Find shared clinical PD axes between `drug_a_id` and `drug_b_id`, prioritized by claim match."""
    if pd_axis_kb is None or not drug_a_id or not drug_b_id or drug_a_id == drug_b_id:
        return []
    ax_a = pd_axis_kb.facts_for(drug_a_id)
    ax_b = pd_axis_kb.facts_for(drug_b_id)
    if not ax_a or not ax_b:
        return []

    by_axis_a: dict[str, list[PDAxisFact]] = {}
    for fa in ax_a:
        by_axis_a.setdefault(fa.axis_id, []).append(fa)
    by_axis_b: dict[str, list[PDAxisFact]] = {}
    for fb in ax_b:
        by_axis_b.setdefault(fb.axis_id, []).append(fb)

    shared_axes = sorted(set(by_axis_a) & set(by_axis_b))
    if not shared_axes:
        return []

    claimed_set = set(claimed_axes)
    ranked: list[tuple[tuple[int, int, str], tuple[str, str, str], str]] = []
    for axis_id in shared_axes:
        best_a = sorted(by_axis_a[axis_id], key=lambda x: (0 if x.strength == "primary" else 1, x.axis_polarity))[0]
        best_b = sorted(by_axis_b[axis_id], key=lambda x: (0 if x.strength == "primary" else 1, x.axis_polarity))[0]
        is_claimed = axis_id in claimed_set
        both_primary = (best_a.strength == "primary") and (best_b.strength == "primary")
        # Include if claim explicitly mentions this axis OR both drugs share a primary clinical mechanism axis
        if not is_claimed and not both_primary:
            continue
        name_a = drug_a_name or best_a.drug_name or drug_a_id
        name_b = drug_b_name or best_b.drug_name or drug_b_id
        line = verbalize_pd_axis_pair(axis_id, name_a, best_a.axis_polarity, name_b, best_b.axis_polarity)
        rank = (0 if is_claimed else 1, 0 if both_primary else 1, axis_id)
        dedup_key = (axis_id, best_a.axis_polarity, best_b.axis_polarity)
        ranked.append((rank, dedup_key, line))

    ranked.sort(key=lambda x: x[0])
    return [(k, line) for _, k, line in ranked]


def linearize_kb_evidence(
    drug_a_id: str,
    drug_b_id: str,
    claim_text: str,
    kb: UnifiedRoleKB | None,
    pd_axis_kb: ClinicalPDAxisKB | None = None,
    *,
    drug_a_name: str = "",
    drug_b_name: str = "",
    exclude_pair: tuple[str, str] | None = None,
    max_kb_facts: int = DEFAULT_MAX_KB_FACTS,
    max_kb_chars: int = DEFAULT_MAX_KB_CHARS,
    allowed_tiers: Iterable[str] | None = None,
) -> KBLinearizationResult:
    """Select and verbalize structured KB facts relevant to `(drug_a_id, drug_b_id, claim_text)`.

    Prioritization order (§5.1):
      1. Direct target-matched single-drug facts (PK enzyme/transporter or ChEMBL PD target).
      2. Candidate two-hop shared PK chains, shared ChEMBL PD targets, and shared PD axes.
      3. Authoritative primary clinical roles (FDA/Flockhart clinical perpetrators or sensitive
         substrates, then primary ChEMBL targets) when budget remains.
    """
    claim_pk_targets = extract_claim_pk_targets(claim_text)
    claimed_pd = extract_claimed_pd_axes(claim_text)
    pk_target_names = tuple(t.canonical for t in claim_pk_targets)
    pd_axis_names = tuple(claimed_pd.axes)

    if (kb is None or len(kb) == 0) and (pd_axis_kb is None or len(pd_axis_kb) == 0):
        return KBLinearizationResult(
            sentences=(),
            kb_text="",
            n_facts=0,
            n_chars=0,
            matched_pk_targets=pk_target_names,
            matched_pd_axes=pd_axis_names,
            truncated=False,
        )

    tier_set = frozenset(allowed_tiers) if allowed_tiers is not None else STRUCTURED_TIERS
    eff_exclude = exclude_pair
    if eff_exclude is None and drug_a_id and drug_b_id:
        eff_exclude = (drug_a_id, drug_b_id)

    facts_a = (
        _filter_allowed_facts(kb, drug_a_id, allowed_tiers=tier_set, exclude_pair=eff_exclude)
        if kb is not None and drug_a_id
        else []
    )
    facts_b = (
        _filter_allowed_facts(kb, drug_b_id, allowed_tiers=tier_set, exclude_pair=eff_exclude)
        if kb is not None and drug_b_id and drug_b_id != drug_a_id
        else []
    )

    # Resolve display names
    name_map: dict[str, str] = {}
    if drug_a_id:
        name_map[drug_a_id] = drug_a_name or (facts_a[0].drug_name if facts_a else drug_a_id)
    if drug_b_id:
        name_map[drug_b_id] = drug_b_name or (facts_b[0].drug_name if facts_b else drug_b_id)

    claim_lower = _WS_RE.sub(" ", str(claim_text or "").strip().lower())
    combined_facts = sorted([*facts_a, *facts_b], key=_fact_sort_key)

    # Priority 1: Direct target-matched single-drug facts
    p1_facts: list[RoleFact] = [
        f
        for f in combined_facts
        if _pk_fact_matches_claim_targets(f, claim_pk_targets) or _pd_fact_matches_claim_text(f, claim_lower)
    ]

    # Priority 2: Two-hop shared PK chains, shared ChEMBL PD targets, and shared clinical PD axes
    p2_pk_facts = _select_two_hop_pk_facts(facts_a, facts_b, claim_pk_targets)
    p2_pd_facts = _select_shared_pd_target_facts(facts_a, facts_b)
    p2_pd_axes = _select_shared_pd_axis_lines(
        pd_axis_kb,
        drug_a_id,
        drug_b_id,
        name_map.get(drug_a_id, drug_a_name),
        name_map.get(drug_b_id, drug_b_name),
        claimed_pd.axes,
    )

    # Priority 3: Authoritative primary clinical roles (FDA/Flockhart clinical first, then primary PD)
    p3_clinical = [
        f
        for f in combined_facts
        if (
            f.source_tier in (TIER1_FDA, TIER2_FLOCKHART)
            and f.evidence_grade == "clinical"
            and (f.role in ("inhibitor", "inducer") or f.potency in ("sensitive", "moderate_sensitive", "major_evidence"))
        )
    ]
    p3_other_clinical = [
        f
        for f in combined_facts
        if f.source_tier in (TIER1_FDA, TIER2_FLOCKHART) and f.evidence_grade == "clinical"
    ]
    p3_chembl = [f for f in combined_facts if f.source_tier == TIER3_CHEMBL]
    p3_db_ranked = [
        f for f in combined_facts if f.source_tier == TIER4A_DRUGBANK_CAT and bool(f.potency)
    ]

    # Build ordered candidate list of (dedup_key, sentence)
    candidates: list[tuple[tuple[str, ...], str]] = []
    seen_keys: set[tuple[str, ...]] = set()

    def _enqueue_fact(fact: RoleFact) -> None:
        # Deduplicate strictly by (drugbank_id, role, target_canonical, potency) keeping highest authority first
        key = ("role", fact.drugbank_id, fact.role, fact.target_canonical, fact.potency)
        if key in seen_keys:
            return
        seen_keys.add(key)
        candidates.append((key, verbalize_role_fact(fact, name_map.get(fact.drugbank_id, ""))))

    def _enqueue_axis(axis_key: tuple[str, str, str], line: str) -> None:
        key = ("pd_axis", *axis_key)
        if key in seen_keys:
            return
        seen_keys.add(key)
        candidates.append((key, line))

    # Claim-matched PD axes get priority right alongside Priority 1 when explicitly claimed
    claimed_axis_set = set(claimed_pd.axes)
    for f in p1_facts:
        _enqueue_fact(f)
    for ak, line in p2_pd_axes:
        if ak[0] in claimed_axis_set:
            _enqueue_axis(ak, line)
    for f in p2_pk_facts:
        _enqueue_fact(f)
    for f in p2_pd_facts:
        _enqueue_fact(f)
    for ak, line in p2_pd_axes:
        if ak[0] not in claimed_axis_set:
            _enqueue_axis(ak, line)
    for f in p3_clinical:
        _enqueue_fact(f)
    for f in p3_other_clinical:
        _enqueue_fact(f)
    for f in p3_chembl:
        _enqueue_fact(f)
    for f in p3_db_ranked:
        _enqueue_fact(f)

    # Enforce hard budget caps: max_kb_facts and max_kb_chars
    selected: list[str] = []
    truncated = False
    for _, line in candidates:
        if len(selected) >= max_kb_facts:
            truncated = True
            break
        trial = "\n".join([*selected, line])
        if len(trial) <= max_kb_chars:
            selected.append(line)
        else:
            if not selected and max_kb_chars > 4:
                selected.append(line[: max_kb_chars - 3].rstrip() + "...")
            truncated = True
            break

    kb_text = "\n".join(selected)
    return KBLinearizationResult(
        sentences=tuple(selected),
        kb_text=kb_text,
        n_facts=len(selected),
        n_chars=len(kb_text),
        matched_pk_targets=pk_target_names,
        matched_pd_axes=pd_axis_names,
        truncated=truncated,
    )


# ---------------------------------------------------------------------------
# Cross-Modal Input Formatter (prose_only vs. prose_plus_kb)
# ---------------------------------------------------------------------------


def _normalize_lines(items: Sequence[str] | str | None) -> list[str]:
    if items is None:
        return []
    if isinstance(items, str):
        return [ln.strip() for ln in items.splitlines() if ln.strip()]
    return [str(s).strip() for s in items if str(s or "").strip()]


def build_augmented_evidence_text(
    prose_sentences: Sequence[str] | str | None,
    kb_sentences: Sequence[str] | str | None,
    mode: str = MODE_PROSE_PLUS_KB,
) -> str:
    """Format evidence for `prose_only` vs. `prose_plus_kb` ablation (§5.1).

    - `prose_only`: `" ".join(prose_sentences)`
    - `prose_plus_kb`:
        `[RETRIEVED EVIDENCE]\\n...\\n[STRUCTURED PHARMACOLOGY KB]\\n...` when KB is non-empty;
        falls back cleanly to `[RETRIEVED EVIDENCE]\\n...` when KB is empty (e.g. SciFact),
        `[STRUCTURED PHARMACOLOGY KB]\\n...` when prose is empty, or `""` when both are empty.
    """
    if mode not in VALID_AUGMENT_MODES:
        raise ValueError(f"Unsupported mode {mode!r}; expected one of {sorted(VALID_AUGMENT_MODES)}")

    clean_prose = _normalize_lines(prose_sentences)
    if mode == MODE_PROSE_ONLY:
        return " ".join(clean_prose)

    clean_kb = _normalize_lines(kb_sentences)
    if clean_prose and clean_kb:
        return (
            "[RETRIEVED EVIDENCE]\n"
            + "\n".join(clean_prose)
            + "\n[STRUCTURED PHARMACOLOGY KB]\n"
            + "\n".join(clean_kb)
        )
    if clean_prose:
        return "[RETRIEVED EVIDENCE]\n" + "\n".join(clean_prose)
    if clean_kb:
        return "[STRUCTURED PHARMACOLOGY KB]\n" + "\n".join(clean_kb)
    return ""
