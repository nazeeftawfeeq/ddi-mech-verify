"""The assessability gate: can this claim be adjudicated at all, and on what basis?

`docs/C2_REBUILD_IMPLEMENTATION_PLAN.md` §6.2.

**This runs BEFORE retrieval, and that ordering is the point.** The frozen scorer's central
defect is that it produces a number for everything -- a failed entity link, an unanswerable
negation and a genuinely refuted claim all approach 0.0 and become indistinguishable
downstream. Deciding checkability first, and reporting it as its own outcome, is what stops
"we could not check this" from being read as "this is unsupported."

**Ordered per assertion kind, and that correction came from data, not design.** The first
version of this gate was uniform: any unlinked endpoint disqualified a claim before evidence
was consulted. Run against real output it discarded **35 claims for which DDInter held a pair
record** -- because E1 retrieval keys on the DOCUMENT's drug pair, which is always known (it is
what the explanation was generated about), and never on linked entity ids. Requiring both
endpoints to link imposed a precondition E1 does not have.

So a `pair_interaction` claim with an unresolvable endpoint is still adjudicable *at pair
level*, and gets its own state saying exactly that. It is deliberately NOT merged into
`ASSESSABLE`, because it licenses strictly less: a statement about the pair, never about the
specific enzyme the unlinked endpoint named.

**A verifier outage disqualifies in every branch.** An outage is the ABSENCE of a decision, not
a decision -- no evidence tier compensates for not knowing what the entity is. That is why it
is checked first and why it is never softened by a relaxed branch.
"""

from dataclasses import dataclass

from src.adjudication import v2_rules

from src.adjudication.claim_frame import (
    ACTION_UNKNOWN,
    DIR_NONE,
    DIR_UNKNOWN,
    KIND_BACKGROUND_FACT,
    KIND_PAIR_INTERACTION,
    KIND_UNKNOWN,
    SINGLE_DRUG_KINDS,
    ClaimFrame,
)
from src.verification.claim_polarity import POLARITY_NEGATED

ASSESSABLE = "assessable"
ASSESSABLE_PAIR_ONLY = "assessable_pair_only"
# A single-drug claim whose OBJECT is a class, effect or target phrase rather than a linked
# graph entity. Licenses adjudication against the DRUG's own curated profile only.
ASSESSABLE_PROFILE_ONLY = "assessable_profile_only"
NOT_ASSESSABLE = "not_assessable"

REASON_VERIFIER_OUTAGE = "verifier_outage"
REASON_UNLINKED_ENDPOINT = "unlinked_endpoint"
REASON_TYPE_MISMATCH = "type_mismatch"
REASON_UNFRAMEABLE = "unframeable"
REASON_HEDGED_ABSENCE = "hedged_absence_unverifiable"
REASON_RELATION_UNRESOLVED = "relation_unresolved"

# Tiers that mean Component 3 did not reach a decision. `new_pipeline_fallback` is the
# SUPERSEDED pre-2026-08-21 behaviour in which an API failure returned the shortlist's
# mechanical top pick at full confidence; it is listed here so that any corpus linked before
# that fix is still handled correctly rather than trusted.
_OUTAGE_TIER_PREFIXES = ("verification_failed",)
_OUTAGE_TIERS = frozenset({"new_pipeline_fallback"})

# Types that cannot carry the object role of a mechanism claim. A disease typed as a
# gene/protein is a Component 3 mislink, and it is the most dangerous kind: it yields a real
# PrimeKG id, which finds a real edge, which manufactures support (`Dexmethylphenidate ->
# ADHD`, found in the corpus 2026-08-21).
_MECHANISM_OBJECT_TYPES = frozenset({
    "gene/protein", "molecular_function", "biological_process", "pathway", "cellular_component",
})


@dataclass(frozen=True)
class GateResult:
    status: str
    reason: str | None
    note: str

    @property
    def adjudicable(self) -> bool:
        return self.status in (ASSESSABLE, ASSESSABLE_PAIR_ONLY, ASSESSABLE_PROFILE_ONLY)


def _is_outage(tier: str | None) -> bool:
    t = str(tier or "")
    return t in _OUTAGE_TIERS or any(t.startswith(p) for p in _OUTAGE_TIER_PREFIXES)


def assess(frame: ClaimFrame, has_pair_record: bool = False) -> GateResult:
    """Decide whether `frame` can be adjudicated, and on what basis.

    `has_pair_record` -- whether the evidence store holds any record for this claim's DOCUMENT
    drug pair. Supplied by the caller rather than looked up here so the gate stays pure and
    testable, and so a retrieval failure can never masquerade as an assessability decision."""

    # 1. Verifier outage -- disqualifying in every branch, checked first.
    for side, tier in (("subject", frame.subject_tier), ("object", frame.object_tier)):
        if _is_outage(tier):
            return GateResult(
                NOT_ASSESSABLE, REASON_VERIFIER_OUTAGE,
                f"{side} endpoint carries tier {tier!r}: verification did not return a decision, "
                "so the entity is unknown rather than absent. No evidence tier compensates for that.",
            )

    # 2. Type mismatch -- a linked id of the WRONG kind is worse than no id, because it is
    #    confidently wrong and will find real graph evidence for the wrong thing.
    if frame.object_id is not None and frame.object_target is not None:
        if frame.object_type not in _MECHANISM_OBJECT_TYPES:
            return GateResult(
                NOT_ASSESSABLE, REASON_TYPE_MISMATCH,
                f"object names an enzyme/transporter ({frame.object_target.canonical}) but linked "
                f"to type {frame.object_type!r} -- a mislink that would retrieve evidence for the "
                "wrong entity",
            )

    # 3. Hedged absence -- "an interaction is unlikely" estimates an absence rather than
    #    asserting one. No source can confirm it and (per claim_polarity) it must never be
    #    contradicted, so there is nothing to adjudicate either way.
    if frame.polarity == POLARITY_NEGATED and frame.negation_strength == "hedged":
        return GateResult(
            NOT_ASSESSABLE, REASON_HEDGED_ABSENCE,
            "claim hedges an absence; it neither asserts nor denies something a source can "
            "settle, so scoring it in either direction would misrepresent what was said",
        )

    # 4. Unframeable -- no assertion kind AND no action means there is no proposition to check.
    if frame.assertion_kind == KIND_UNKNOWN and frame.action == ACTION_UNKNOWN:
        return GateResult(
            NOT_ASSESSABLE, REASON_UNFRAMEABLE,
            f"no assertion kind and no action could be extracted from {frame.relation_text!r}",
        )

    # 5. Nothing checkable, AND nothing to check it against. A background fact whose ACTION and
    #    DIRECTION both failed to extract, neither of whose endpoints is a recognisable
    #    enzyme/transporter, AND for whose drug pair the store holds no record, has no route to
    #    an answer by any path this component owns. Reporting it as `INSUFFICIENT_EVIDENCE`
    #    would say "we looked and found nothing"; the truth is that there was nothing to look
    #    for and nowhere to look.
    #
    #    **BOTH halves of that condition were paid for.** Two earlier versions were measured
    #    against real output and were worse:
    #
    #    (a) Gating EVERY `background_fact` claim -- the plan's scope statement taken literally.
    #        That removed 24 of the 69 scored claims, a third of the scored population, and
    #        among them `Carvedilol | primarily undergoes metabolism through | CYP2D6` and
    #        `Ifosfamide | is activated by | CYP2B6` -- real drug->enzyme mechanism claims,
    #        squarely in scope, filed here only because `_ACTION_PATTERNS` misses those
    #        phrasings. `background_fact` is a RESIDUAL BUCKET, not a claim type, and must never
    #        be gated as though it were one.
    #
    #    (b) Dropping the `has_pair_record` condition. That still discarded 6 claims holding
    #        genuine DDInter evidence over two regex gaps -- "reduction" as a noun, "blockade"
    #        as a bare noun -- including `Triprolidine | leads to a reduction in | inflammation
    #        responses`, which had been correctly adjudicated at 0.5. An unresolved action
    #        became a HARD exclusion where it had been a soft downgrade, which is the wrong
    #        trade in a component whose action extraction is only ~56% complete
    #        (`docs/PROBLEMS.md` Component 2 v2 Problem 3).
    #
    #    So the leak this rule was written for -- `Pentosan polysulfate | may have overlapping
    #    pathways related to | hemostasis` scoring a full 1.0 -- is NOT fixed here at all. It is
    #    fixed structurally in `verdict._needs_action`, which caps any non-pair claim with an
    #    unresolved action below SUPPORTED and does not depend on a pattern firing. This rule
    #    now does only what a gate should: it refuses claims with no route to an answer, and
    #    leaves every claim that has one to be adjudicated and capped on its merits.
    if (
        frame.assertion_kind == KIND_BACKGROUND_FACT
        and frame.action == ACTION_UNKNOWN
        and frame.effect_direction in (DIR_UNKNOWN, DIR_NONE)
        and frame.subject_target is None
        and frame.object_target is None
        and not has_pair_record
    ):
        return GateResult(
            NOT_ASSESSABLE, REASON_RELATION_UNRESOLVED,
            f"no action, no effect direction and no enzyme/transporter endpoint could be "
            f"resolved from {frame.relation_text!r}, and the evidence store holds no record "
            "for this document's drug pair -- there is no proposition to check and no source "
            "that could check it",
        )

    # 6. Unlinked endpoints -- the branch corrected 2026-08-21. Relaxed ONLY for pair-level
    #    claims, and only when a pair record actually exists to adjudicate against.
    unlinked = [s for s, v in (("subject", frame.subject_id), ("object", frame.object_id)) if v is None]
    # 6a. Single-drug claims need only their DRUG linked. Their object is a class ("an
    #     anticholinergic agent"), an effect ("vasodilation") or a target named in prose -- none
    #     of which is a PrimeKG entity, so requiring it to link would reject the claim for a
    #     reason unrelated to whether it can be checked. This is the second half of recovering
    #     them: fixing framing alone moved 143 such claims from `unframeable` straight into
    #     `unlinked_endpoint` (measured on the lost-claim taxonomy, 2026-10-02).
    #     The drug is linked by construction -- `classify_assertion_kind` assigns these kinds
    #     only to a linked drug subject -- and evidence is retrieved by that drug's identity.
    if frame.assertion_kind in SINGLE_DRUG_KINDS and "subject" not in unlinked:
        if unlinked:
            return GateResult(
                ASSESSABLE_PROFILE_ONLY, None,
                f"single-drug {frame.assertion_kind} claim: the drug is linked and the object "
                f"{frame.object_text!r} is checked as text against that drug's curated profile, "
                "not as a graph entity. Licenses a claim about this drug ONLY.",
            )
        return GateResult(ASSESSABLE, None, "both endpoints resolved; claim is fully adjudicable")
    if unlinked:
        if frame.assertion_kind == KIND_PAIR_INTERACTION and has_pair_record:
            return GateResult(
                ASSESSABLE_PAIR_ONLY, None,
                f"{'/'.join(unlinked)} unlinked, but this is a pair-level claim and the evidence "
                "store holds a record for the document's drug pair -- retrieved by pair, not by "
                "entity id. Licenses a pair-level assertion ONLY.",
            )
        # v2 (`enzyme_gate`, 2026-10-22): an unlinked endpoint that NAMES an enzyme/transporter
        # is not an unknown entity -- `normalisation.resolve` identifies it, and E2 retrieval keys
        # on that target, not on a PrimeKG id. Measured on Phase D: 95 of 309 unlinked claims
        # (39 substrate, 30 enzyme-action) were refused here only because "cytochrome P450
        # enzymes" or "CYP450" has no PrimeKG node. Only when EVERY unlinked side is such a
        # target, so the drug side is always linked.
        targets = {"subject": frame.subject_target, "object": frame.object_target}
        if v2_rules.on("enzyme_gate") and all(targets[s] is not None for s in unlinked):
            names = ", ".join(targets[s].canonical for s in unlinked)
            return GateResult(
                ASSESSABLE, None,
                f"{'/'.join(unlinked)} unlinked but names {names}; retrieved by target, not by "
                "entity id",
            )
        return GateResult(
            NOT_ASSESSABLE, REASON_UNLINKED_ENDPOINT,
            f"{'/'.join(unlinked)} did not resolve to a known entity, and this claim's evidence "
            "is keyed on the linked entities",
        )

    return GateResult(ASSESSABLE, None, "both endpoints resolved; claim is fully adjudicable")
