"""Component 2: negative-claim handling — the dependency Component 6's v4 extractor created.

**Why this exists.** Until 2026-08-19 the extractor silently deleted roughly half of all
explicit "these drugs do NOT interact" statements (`docs/decisions_log.md` 2026-08-19). The
rebuilt v4 prompt recovers them at 0.882. That is a real improvement — those statements are the
evidence that a `no_connection` explanation behaved HONESTLY rather than fabricating — but
feeding them to Component 2 unchanged makes the faithfulness numbers WORSE:

    (Fanolesomab | shows no direct pharmacokinetic interaction with Physostigmine via | CYP450 isoforms)

Component 2 looks for a PrimeKG edge, finds none, scores ~0, and files a **true** claim as
*unsupported* — indistinguishable from a fabricated positive claim. Better extraction would have
looked like worse faithfulness.

**The treatment is ASYMMETRIC, and deliberately not a score inversion.** Inverting — "no edge
found, therefore the negative claim is confirmed" — would treat PrimeKG's silence as positive
evidence that no interaction exists. That is the closed-world assumption, and it is wrong here
for a documented reason: PrimeKG is incomplete, its drug-drug vocabulary collapses to a single
generic `synergistic interaction` label across all 2.67M such edges (`docs/PROBLEMS.md`
Component 2 Problem 2a), and a 2025 audit of widely-used KG benchmarks put average factual
correctness near 57% (`docs/EXECUTION_PLAN.md` Part 3, item 12). This project is careful
everywhere else about not reading KG absence as evidence; it must not start here.

What the graph CAN establish differs by direction:

| claim polarity | path found | no path found |
|---|---|---|
| affirmed  ("A inhibits B")        | supported (scored normally) | unsupported (scored normally) |
| negated   ("A does not affect B") | **CONTRADICTED** — real, informative | **consistent, unverifiable** |

A negated claim with a documented path is a genuine faithfulness failure and is scored as one:
the model asserted an absence the graph contradicts. A negated claim with no path is *consistent
with* the graph but not confirmed by it, so it is marked unadjudicable and EXCLUDED from the
faithfulness mean — exactly the treatment `linkable=False` already receives, and for the same
reason: "we cannot check this" is categorically different from "we checked and it failed"
(`src/verification/aggregate.py`, the 2026-07-26 fix).

**Relationship to `polarity_checkability.py`.** That module answers a different question: can
PrimeKG's schema represent the DIRECTION of an affirmed relation (activates vs inhibits)? Answer:
essentially never for DDI claims — 100% not-checkable across all 6,338 real linkable claims. This
module answers whether the CLAIM ITSELF asserts an absence, which is a property of the extracted
text, not of the graph. Both are honest per-claim signals reported alongside the score rather
than folded into it; neither determines whether a direction is correct.
"""

import re
from dataclasses import dataclass

POLARITY_AFFIRMED = "affirmed"
POLARITY_NEGATED = "negated"

# Negation strength, added 2026-08-20 after external review. "does not interact" ASSERTS an
# absence; "an interaction is unlikely" / "evidence is limited" ESTIMATES one as improbable, or
# reports a gap in the literature. Collapsing the two would let a hedged non-assertion be scored
# as a hard factual error.
NEGATION_EXPLICIT = "explicit"
NEGATION_HEDGED = "hedged"

VERDICT_NOT_APPLICABLE = "not_applicable"          # affirmed claim -- score means what it always meant
VERDICT_CONTRADICTED = "contradicted_by_graph"     # negated claim, but the graph documents a path
VERDICT_CONSISTENT_UNVERIFIED = "consistent_unverified"  # negated claim, no path -- cannot confirm an absence

# Negation cues, matched against the RELATION only. The C6 output contract requires negation to
# be preserved inside the relation ("keep negation INSIDE the relation", recall_extract.py rule
# 7), so that is where it lives; a negation appearing only in an endpoint would be a contract
# violation and is caught by contract_check.py instead.
#
# Word boundaries are load-bearing: "non-selective beta-adrenergic antagonist" and "nonspecific
# plasma esterases" are real relations in this corpus and are NOT negations of the relation.
_NEGATION = re.compile(
    r"(?:"
    r"\bdoes\s+not\b|\bdo\s+not\b|\bdid\s+not\b|\bis\s+not\b|\bare\s+not\b|\bwas\s+not\b"
    r"|\bhas\s+no\b|\bhave\s+no\b|\bshows?\s+no\b|\bshowing\s+no\b|\bwith\s+no\b"
    r"|\bno\s+(?:direct|significant|known|well-|established|evidence|shared)"
    r"|\bnot\s+(?:a\s+substrate|significantly|substantially|evidenced|primarily|known|well)"
    r"|\bcannot\b|\bcan\s+not\b|\bnever\b|\bneither\b|\bnor\b"
    r"|\bunlikely\b|\blacks?\b|\blacking\b|\babsence\s+of\b|\bfails?\s+to\b"
    r"|\bwithout\b|\bminimal\b|\blimited\s+evidence\b"
    r")",
    re.IGNORECASE,
)

# HEDGED negation: the claim estimates an absence as improbable, or reports that the literature
# is thin -- it does not assert that no relationship exists. A hedged negation is never scored
# as contradicted, however strong the graph evidence, because the model did not commit to the
# absence in the first place.
_HEDGED_NEGATION = re.compile(
    r"(?:\bunlikely\b|\bminimal\b|\blimited\s+evidence\b|\bnot\s+well[-\s]?(?:documented|defined|characteri[sz]ed|established)\b"
    r"|\bno\s+well[-\s]?(?:documented|defined|characteri[sz]ed|established)\b|\blittle\s+evidence\b)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class PolarityResult:
    """Attached to a scored triple alongside its score, never folded into it — the same
    flag-beside-the-score pattern `polarity_checkable` already uses.

    `adjudicable` is False only for a negated claim the graph cannot speak to. Such a triple
    must be excluded from the faithfulness mean rather than averaged in as 0.0, because
    PrimeKG's silence is not evidence that an absence is real."""

    polarity: str
    verdict: str
    adjudicable: bool
    note: str
    negation_strength: str | None = None


def detect_negation_strength(relation: str) -> str | None:
    """NEGATION_HEDGED / NEGATION_EXPLICIT for a negated relation, None if affirmed."""
    if detect_polarity(relation) != POLARITY_NEGATED:
        return None
    return NEGATION_HEDGED if _HEDGED_NEGATION.search(str(relation or "")) else NEGATION_EXPLICIT


def detect_polarity(relation: str) -> str:
    """POLARITY_NEGATED iff the relation asserts an absence. Deterministic, no model call.

    Deliberately conservative: an unrecognised phrasing defaults to `affirmed`, which preserves
    today's behaviour exactly. A missed negation costs what the pipeline already costs today; a
    false positive would wrongly exclude a real affirmed claim from scoring, which is worse."""
    return POLARITY_NEGATED if _NEGATION.search(str(relation or "")) else POLARITY_AFFIRMED


def assess_polarity(relation: str, path_found: bool, direct_edge: bool | None = None) -> PolarityResult:
    """The asymmetric treatment described in this module's docstring.

    `direct_edge` — whether the evidence is a DIRECT (1-hop) PrimeKG edge rather than a
    multi-hop path. **Tightened 2026-08-20 after external review, and the review was right:** a
    generic 2-hop path does not contradict a qualified claim like "no *direct* pharmacokinetic
    interaction". Routing A→intermediate→B says nothing about a direct relationship between A
    and B, so treating it as a contradiction would manufacture faithfulness failures out of
    exactly the multi-hop evidence this project already found to be 90.2% spurious
    (`docs/decisions_log.md` 2026-07-27, the drug-intermediate exclusion). Only a direct edge
    can contradict an asserted absence. When `direct_edge` is None the value falls back to
    `path_found`, preserving the pre-2026-08-20 behaviour for callers that cannot supply it.

    **Residual limitation, stated rather than hidden:** even a direct edge is weaker evidence
    than it looks. PrimeKG has ONE drug-drug relation type (`synergistic interaction`, all 2.67M
    edges), so a direct edge establishes that *some* relationship is documented — not that it is
    the pharmacokinetic one the claim denied. `contradicted_by_graph` should therefore be read as
    "the graph documents a direct relationship the claim denies existing", never as proof the
    specific mechanism named is real."""
    polarity = detect_polarity(relation)

    if polarity == POLARITY_AFFIRMED:
        return PolarityResult(
            polarity=POLARITY_AFFIRMED,
            verdict=VERDICT_NOT_APPLICABLE,
            adjudicable=True,
            note="affirmed claim; the graph score carries its usual meaning",
        )

    strength = detect_negation_strength(relation)
    contradicting = path_found if direct_edge is None else direct_edge

    # A HEDGED negation ("unlikely", "limited evidence") is never contradicted: the claim
    # estimated an absence as improbable or reported thin literature, it did not assert that no
    # relationship exists. Scoring it as a hard error would penalise appropriate caution.
    if contradicting and strength == NEGATION_EXPLICIT:
        return PolarityResult(
            polarity=POLARITY_NEGATED,
            verdict=VERDICT_CONTRADICTED,
            adjudicable=True,
            negation_strength=strength,
            note=(
                "claim asserts an absence, but PrimeKG documents a DIRECT edge between exactly "
                "these entities -- a real faithfulness failure, scored as one. Note PrimeKG's "
                "single generic drug-drug relation type means this shows a documented "
                "relationship, not necessarily the specific mechanism denied"
            ),
        )

    return PolarityResult(
        polarity=POLARITY_NEGATED,
        verdict=VERDICT_CONSISTENT_UNVERIFIED,
        adjudicable=False,
        negation_strength=strength,
        note=(
            "hedged absence claim; never treated as contradicted regardless of graph evidence, "
            "since the claim did not assert the absence outright"
            if strength == NEGATION_HEDGED
            else "claim asserts an absence and PrimeKG documents no DIRECT edge -- consistent "
            "with the claim but NOT confirmation of it, since KG silence is not evidence of "
            "absence; excluded from the faithfulness mean rather than counted as unsupported"
        ),
    )
