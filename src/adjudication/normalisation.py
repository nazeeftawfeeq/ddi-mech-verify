"""Enzyme / transporter name normalisation for evidence retrieval.

**Why this module carries so much weight for its size.** DDInter's narratives and Component
6's extracted claims name the same enzyme differently -- the corpus writes `CYP450 3A4`, our
claims write `CYP3A4`. Measured on real drug->protein claims, exact surface matching reached
**6.3%** retrieval recall; adding the CYP rule alone lifted it to **70.5%**
(`docs/decisions_log.md` 2026-08-21). On the 30-document slice, family rules carried 11 of 19
E2-candidate matches. It is the single highest-leverage transformation in the retrieval stage.

**The granularity distinction is the part that prevents false evidence, and it is not
optional.** `CYP3A4` names one enzyme; `cytochrome P450 enzymes` names a class. Treating the
second as the first is exactly how a claim gets "supported" by a sentence about a different
enzyme entirely -- and this project has already measured that failure twice, in two separate
components:

  - retrieval: a `Quetiapine -> CYP3A4` claim matched a record about *abametapir* that merely
    listed CYP3A4 substrates generically (`docs/C2_REBUILD_IMPLEMENTATION_PLAN.md` §2.1);
  - entity linking: the whole 2026-08-21 process-mention investigation turned on family-level
    mentions being resolved to specific nodes.

So `resolve()` reports `specificity` and callers must respect it. A FAMILY-level claim can be
supported by a family-level statement, never by a statement about one member; a SPECIFIC claim
is not supported by a statement about the family. Enforcing that is the adjudicator's job
(`verdict.py`); this module's job is to make the distinction visible rather than silently
collapsing it, which is what a bare string match does.

Pure functions, no I/O, no model calls -- so it is cheap to test exhaustively and cannot drift
with a checkpoint the way `SEMANTIC_CANDIDATE_FLOOR` can.
"""

import re
from dataclasses import dataclass

from src.adjudication import v2_rules

SPECIFIC = "specific"      # names one enzyme/transporter, e.g. CYP3A4, ABCB1
FAMILY = "family"          # names a class, e.g. "cytochrome P450 enzymes", "CYP450 isoforms"


@dataclass(frozen=True)
class TargetKey:
    """`canonical` is the comparison key. `family` groups members for family-level reasoning.
    `specificity` decides what a match is allowed to license -- see the module docstring."""

    canonical: str
    family: str
    specificity: str
    surface: str  # the original mention, kept for the audit trail


# --- CYP -------------------------------------------------------------------------------
# Matches CYP3A4, CYP 3A4, CYP-3A4, CYP450 3A4, CYP4503A4, cytochrome P450 3A4,
# cytochrome P-450 2C19. The isoform group is deliberately (\d+[A-Z]?\d*) rather than \w+:
# it must accept 3A4 / 2C19 / 1A2 / 2E1 and reject a trailing word.
_CYP_SPECIFIC = re.compile(
    r"(?:cytochrome\s+)?P[-\s]?450\s*[-]?\s*(\d+[A-Z]{1,2}\d*)\b"
    r"|CYP\s*(?:450)?\s*[-]?\s*(\d+[A-Z]{1,2}\d*)\b",
    re.IGNORECASE,
)
# Family-level CYP: names the class with NO isoform. "CYP450 isoforms", "CYP enzymes",
# "cytochrome P450 enzymes", "the CYP system".
_CYP_FAMILY = re.compile(
    r"(?:cytochrome\s+P[-\s]?450|CYP\s*(?:450)?)\s*"
    r"(?:enzymes?|isoenzymes?|isoforms?|system|pathways?|superfamily)?\s*$",
    re.IGNORECASE,
)

# v2 (`family_adjectives`, 2026-10-22): descriptive words before a CYP family name. "hepatic
# CYP450 enzymes" and "major CYP enzymes" named the family but failed the anchored match, which
# left the endpoint unresolved and the claim blocked. Only DESCRIPTIVE words are stripped: a
# phrase that changes the referent ("inhibitors of CYP450 enzymes") still does not resolve.
_FAMILY_ADJECTIVES = re.compile(
    r"^(?:(?:the|these|several|multiple|various|certain|other|specific|relevant|key|major|main|"
    r"primary|important|most|many|hepatic|liver|intestinal|microsomal|drug-metaboli[sz]ing|"
    r"metaboli[sz]ing)\s+){1,3}", re.IGNORECASE)

# --- named transporters / conjugating enzymes -------------------------------------------
# Each entry: canonical -> (family, regex matching how DDInter and our claims write it).
# Aliases include the gene symbol, because a claim may name either.
_NAMED: dict[str, tuple[str, str]] = {
    "ABCB1": ("P-gp", r"\bP[-\s]?gp\b|\bP[-\s]?glycoprotein\b|\bABCB1\b|\bMDR-?1\b"),
    "ABCG2": ("BCRP", r"\bBCRP\b|\bABCG2\b|breast\s+cancer\s+resistance\s+protein"),
    "SLCO1B1": ("OATP", r"\bOATP[-\s]?1B1\b|\bSLCO1B1\b"),
    "SLCO1B3": ("OATP", r"\bOATP[-\s]?1B3\b|\bSLCO1B3\b"),
    # Added 2026-08-21 from the unresolved census (`target_normalisation_coverage.csv`): these
    # are genuine drug-metabolising / transport proteins that appear in real claims and were
    # falling through. COX is the largest single miss at 28 mentions.
    "PTGS1": ("COX", r"\bCOX[-\s]?1\b|\bPTGS1\b|cyclo-?oxygenase[-\s]?1\b"),
    "PTGS2": ("COX", r"\bCOX[-\s]?2\b|\bPTGS2\b|cyclo-?oxygenase[-\s]?2\b"),
    "MAOA": ("MAO", r"\bMAO[-\s]?A\b|monoamine\s+oxidase[-\s]?A\b"),
    "MAOB": ("MAO", r"\bMAO[-\s]?B\b|monoamine\s+oxidase[-\s]?B\b"),
    "SLC47A1": ("MATE", r"\bMATE[-\s]?1\b|\bSLC47A1\b"),
    "SLC47A2": ("MATE", r"\bMATE[-\s]?2K?\b|\bSLC47A2\b"),
    "SLC6A2": ("NET", r"\bNET\b|norepinephrine\s+transporter|\bSLC6A2\b"),
    "SLC6A4": ("SERT", r"\bSERT\b|serotonin\s+transporter|\bSLC6A4\b"),
    "SLC6A3": ("DAT", r"\bDAT\b|dopamine\s+transporter|\bSLC6A3\b"),
}
# Family-level transporter phrases -- a mention with no member named.
_NAMED_FAMILY: dict[str, str] = {
    "OATP": r"\bOATPs?\b|organic\s+anion[-\s]transporting\s+polypeptides?",
    "OAT": r"\bOATs?\b|organic\s+anion\s+transporters?",
    "OCT": r"\bOCTs?\b|organic\s+cation\s+transporters?",
    "UGT": r"\bUGTs?\b|UDP[-\s]?glucuronosyltransferases?|glucuronosyltransferases?",
    "P-gp": r"\befflux\s+transporters?\b",
    # Family-level forms of the enzymes added above. `cyclooxygenase (COX) enzymes` names the
    # class, not COX-1 or COX-2, and must not be collapsed onto either -- the same granularity
    # rule that governs CYP.
    "COX": r"\bCOX\s+enzymes?\b|\bCOX\b(?!\s*[-\s]?\d)|cyclo-?oxygenases?\b",
    "MAO": r"\bMAOs?\b(?!\s*[-\s]?[AB]\b)|monoamine\s+oxidases?\b(?!\s*[-\s]?[AB]\b)",
}
# Numbered members of families that follow a SYMBOL+DIGITS shape (UGT1A1, OAT3, OCT2).
_NUMBERED_FAMILY = re.compile(r"\b(UGT|OATP|OAT|OCT|SLC|ABC)\s*[-]?\s*(\d+[A-Z]?\d*)\b", re.IGNORECASE)


def resolve(mention: str) -> TargetKey | None:
    """Canonical key for an enzyme/transporter mention, or None if it does not name one.

    Order matters: a SPECIFIC isoform is checked before the FAMILY pattern, because
    "CYP450 3A4" satisfies both readings and the specific one is correct."""
    if mention is None:
        return None
    text = str(mention).strip()
    if not text:
        return None

    m = _CYP_SPECIFIC.search(text)
    if m:
        iso = (m.group(1) or m.group(2)).upper()
        return TargetKey(f"CYP{iso}", "CYP", SPECIFIC, text)

    for canonical, (family, pattern) in _NAMED.items():
        if re.search(pattern, text, re.IGNORECASE):
            return TargetKey(canonical, family, SPECIFIC, text)

    m = _NUMBERED_FAMILY.search(text)
    if m:
        fam = m.group(1).upper()
        return TargetKey(f"{fam}{m.group(2).upper()}", fam, SPECIFIC, text)

    # Family-level checks run LAST: they are the weakest reading and must not pre-empt a
    # specific match elsewhere in the same string.
    if _CYP_FAMILY.match(text) or (v2_rules.on("family_adjectives")
                                    and _CYP_FAMILY.match(_FAMILY_ADJECTIVES.sub("", text))):
        return TargetKey("CYP", "CYP", FAMILY, text)
    for family, pattern in _NAMED_FAMILY.items():
        if re.search(pattern, text, re.IGNORECASE):
            return TargetKey(family, family, FAMILY, text)
    return None


def surface_patterns(key: TargetKey) -> list[str]:
    """Regex alternatives matching how `key` is written in DDInter prose.

    For a SPECIFIC CYP this is the whole point of the module: `CYP3A4` must also match
    `CYP450 3A4`, which is the form DDInter overwhelmingly uses."""
    if key.family == "CYP" and key.specificity == SPECIFIC:
        iso = re.escape(key.canonical[3:])
        return [rf"(?:cytochrome\s+)?(?:CYP|P)[-\s]?(?:450)?\s*[-]?\s*{iso}\b"]
    if key.specificity == SPECIFIC and key.canonical in _NAMED:
        return [_NAMED[key.canonical][1]]
    if key.specificity == SPECIFIC:
        fam = re.escape(key.family)
        num = re.escape(key.canonical[len(key.family):])
        return [rf"\b{fam}\s*[-]?\s*{num}\b"]
    if key.family == "CYP":
        return [r"(?:cytochrome\s+)?(?:CYP|P)[-\s]?450"]
    return [_NAMED_FAMILY[key.family]] if key.family in _NAMED_FAMILY else []


def same_target(a: TargetKey | None, b: TargetKey | None) -> bool:
    """True iff two keys name the SAME entity at the same granularity.

    Deliberately strict, and this is the paralog guard: `CYP2C9` and `CYP2C19` are different
    enzymes, and a claim naming one is CONTRADICTED -- not weakly supported -- by evidence
    naming the other (plan §8). A family key never equals a specific key; use
    `family_contains` for that relation, which licenses strictly less."""
    if a is None or b is None:
        return False
    return a.canonical == b.canonical and a.specificity == b.specificity


def family_contains(family_key: TargetKey | None, specific_key: TargetKey | None) -> bool:
    """True iff `family_key` is the family that `specific_key` belongs to.

    Exists so the adjudicator can express the ASYMMETRY the plan requires: a family-level
    claim ("metabolised by CYP enzymes") may be supported by evidence about a member, but a
    SPECIFIC claim ("metabolised by CYP3A4") is NOT supported by a family-level statement --
    the evidence simply does not reach the specificity the claim asserts."""
    if family_key is None or specific_key is None:
        return False
    return (
        family_key.specificity == FAMILY
        and specific_key.specificity == SPECIFIC
        and family_key.family == specific_key.family
    )
