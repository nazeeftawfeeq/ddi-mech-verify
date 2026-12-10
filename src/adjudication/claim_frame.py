"""Typed claims: turning a Component 6 triple into slots that can be checked one at a time.

`docs/C2_REBUILD_IMPLEMENTATION_PLAN.md` §6.1.

**Why slots rather than sentence similarity.** The live case that motivates the whole module:
for the claim `Haloperidol | is primarily metabolized by | CYP2D6`, retrieval returns a real
DDInter sentence reading *"Haloperidol may increase the serum concentrations of tricyclic
antidepressants by inhibiting CYP2D6"*. Right drug, right enzyme, **wrong action** -- inhibiting
an enzyme and being metabolised by it are different pharmacological relationships. Any
similarity score over that pair is high. Only comparing the ACTION slot rejects it.

This is the same failure the frozen scorer cannot see at all: `S(p,t)` compares wording against
PrimeKG's relation labels, and PrimeKG's four drug-protein labels do not encode action, so
"inhibits CYP3A4" and "is metabolised by CYP3A4" are indistinguishable to it.

**Design constraints, all from the plan:**
  - Component 6's triple is the immutable source record; a frame is ADDITIVE and never
    rewrites `relation_text`.
  - Every populated slot must be evidenced by offsets into `relation_text`, so a frame can be
    audited without re-running the extractor.
  - `unknown` is always a legal value. Forcing a slot is how a frame invents a claim the text
    never made -- and an invented slot cannot be contradicted, only spuriously confirmed.
  - Rules first. A constrained LLM fallback is deliberately deferred: rules are deterministic,
    free, and auditable, and the plan requires frame extraction to be evaluated INDEPENDENTLY
    of verdict accuracy (§9.2 item 2) so a frame bug is never mistaken for a judge bug.
"""

import re
from dataclasses import dataclass, field

from src.adjudication import v2_rules
from src.adjudication.normalisation import TargetKey, resolve
from src.verification.claim_polarity import (
    NEGATION_HEDGED,
    POLARITY_AFFIRMED,
    POLARITY_NEGATED,
    detect_negation_strength,
    detect_polarity,
)

# --- slot vocabularies ------------------------------------------------------------------
ACTION_INHIBITS = "inhibits"
ACTION_INDUCES = "induces"
ACTION_ACTIVATES = "activates"
ACTION_BLOCKS = "blocks"
ACTION_METABOLISED_BY = "metabolised_by"
ACTION_SUBSTRATE_OF = "substrate_of"
ACTION_TRANSPORTED_BY = "transported_by"
ACTION_BINDS = "binds"
ACTION_NO_EFFECT = "no_effect"
# Directionless: "targets", "acts on", "is directed against". It names WHAT the drug acts on
# without saying whether it inhibits or activates it -- "Ustekinumab targets IL-23" is true
# while saying nothing about blockade. Kept distinct from the directional actions so a verdict
# never credits a direction the claim did not state.
ACTION_TARGETS = "targets"
ACTION_UNKNOWN = "unknown"
# CONVERSE actions: the same pharmacological relation stated with the ENZYME as subject.
# `CYP3A4 metabolizes Ibrutinib` and `Ibrutinib is metabolized by CYP3A4` are one fact in two
# voices, and Component 6 emits both (374 gene/protein->drug claims in the old corpus). Missing
# the active voice silently files a real mechanism claim as unframeable -- found 2026-08-21 by
# reading the gate's own rejects rather than trusting the count.
ACTION_METABOLISES = "metabolises"
ACTION_TRANSPORTS = "transports"

# converse -> (passive equivalent) so downstream can compare a claim against evidence written
# in the other voice without re-deriving the mapping.
CONVERSE_OF = {
    ACTION_METABOLISES: ACTION_METABOLISED_BY,
    ACTION_TRANSPORTS: ACTION_TRANSPORTED_BY,
}

DIR_INCREASES = "increases"
DIR_DECREASES = "decreases"
DIR_NONE = "none"
DIR_UNKNOWN = "unknown"

MOD_ASSERTED = "asserted"
MOD_MAY = "may"
MOD_SUGGESTS = "suggests"
MOD_UNKNOWN = "unknown"

KIND_PAIR_INTERACTION = "pair_interaction"
KIND_DRUG_ENZYME_ACTION = "drug_enzyme_action"
KIND_SUBSTRATE_OF = "substrate_of"
KIND_TRANSPORT = "transport"
KIND_EXPOSURE_CHANGE = "exposure_change"
KIND_CLINICAL_OUTCOME = "clinical_outcome"
KIND_BACKGROUND_FACT = "background_fact"

# Single-drug kinds: claims about ONE drug's own properties rather than about the pair or an
# enzyme it shares with the pair. DDInter holds only pair records, so it can never settle these;
# they are adjudicated against the drug's curated profile (`drug_property_store`, tier E5).
#
# **Why they exist at all.** Of the 242 claims the gate rejected as `unframeable` or
# `relation_unresolved`, a hand reading found 106 that are checkable single-drug assertions --
# and among them the generator's clearest errors: "Epirizole is an SSRI" (it is an NSAID),
# "Sonepcizumab targets platelet factor 4" (it targets sphingosine 1-phosphate). The previous
# design could not see any of them (`data/gold/lost_claim_taxonomy_v1.csv`).
KIND_CLASS_MEMBERSHIP = "class_membership"
KIND_DRUG_TARGET = "drug_target"
KIND_PD_EFFECT = "pd_effect"
KIND_ELIMINATION = "elimination"
SINGLE_DRUG_KINDS = frozenset({KIND_CLASS_MEMBERSHIP, KIND_DRUG_TARGET, KIND_PD_EFFECT,
                               KIND_ELIMINATION})
KIND_UNKNOWN = "unknown"

# --- patterns ---------------------------------------------------------------------------
# Ordered: the FIRST match wins, so more specific patterns precede more general ones.
# "is metabolized by" must beat a bare "metaboli" that would also fire on "metabolises".
_ACTION_PATTERNS: list[tuple[str, str]] = [
    # The adverb AFTER the verb ("metabolized primarily by", "metabolized extensively in the liver
    # by") was a gap found by the 2026-10-22 audit (F1).
    (ACTION_METABOLISED_BY, r"\b(?:is|are|being|gets?)\s+(?:\w+\s+){0,2}metaboli[sz]ed\s+(?:\w+\s+){0,4}?(?:by|via|through)\b"
                            r"|\bmetaboli[sz]ed\s+(?:\w+\s+){0,2}?(?:by|via|through)\b"
                            r"|\bundergoes?\s+metabolism\s+(?:by|via|through)\b"),
    (ACTION_SUBSTRATE_OF, r"\bis\s+a\s+substrate\s+(?:of|for)\b|\bsubstrate\s+(?:of|for)\b"),
    # Active voice, enzyme-as-subject. Must follow the passive patterns above so
    # "is metabolized by" is never captured here. The bare and -ing forms were added
    # 2026-10-02: "CYP450 isoforms are responsible for METABOLIZING Carvedilol" and "cytochrome
    # P450 enzymes METABOLIZE Ustekinumab" were filed as unframeable for want of them.
    (ACTION_METABOLISES, r"\bmetaboli[sz](?:e|es|ing)\b|\bcatal(?:y[sz]es|ysis\s+of)\b"
                         r"|\binvolved\s+in\s+(?:the\s+)?metabolism\s+of\b"),
    (ACTION_TRANSPORTS, r"\btransports\b|\beffluxes\b|\bsecretes\b"),
    (ACTION_TRANSPORTED_BY, r"\b(?:is|are)\s+transported\s+by\b|\btransported\s+(?:by|via)\b"
                            r"|\befflux(?:ed)?\s+by\b"),
    # "inactivates factor Va" is inhibition of a coagulation factor's activity.
    (ACTION_INHIBITS, r"\binhibit(?:s|ing|ion\s+of)?\b|\binhibitor\s+of\b|\bsuppress(?:es|ing)?\b"
                      r"|\binactivat(?:es|ing|ion\s+of)\b"),
    # Bare infinitives ("may induce", "could antagonize", "may stimulate") added 2026-10-22 (audit
    # F1), for the reason given above `_DIRECTION_PATTERNS`: hedged claims use the base form.
    (ACTION_INDUCES, r"\binduc(?:e|es|ing|tion\s+of)\b|\binducer\s+of\b|\bupregulat(?:e|es|ing|ion)\b"),
    (ACTION_BLOCKS, r"\bblock(?:s|ing|ade\s+of)?\b|\bantagoni[sz](?:e|es|ing)\b|\bantagonist\s+(?:of|at)\b"),
    (ACTION_ACTIVATES, r"\bactivat(?:e|es|ing|ion\s+of)\b|\bagonist\s+(?:of|at)\b|\bstimulat(?:e|es|ing)\b"),
    (ACTION_BINDS, r"\bbinds?\s+to\b|\bbinding\s+to\b"),
    (ACTION_NO_EFFECT, r"\bno\s+(?:significant\s+)?effect\s+on\b|\bdoes\s+not\s+affect\b"),
    # LAST, so every directional action above wins when both appear. Deliberately excludes
    # "affects" and "impacts": they name no relationship at all, and accepting them would turn
    # "Patritumab primarily affects signaling pathways" into a checkable target claim.
    (ACTION_TARGETS, r"\btargets?\b|\btargeting\b|\bdirected\s+against\b"
                     r"|\bacts?\s+(?:primarily\s+|mainly\s+)?(?:on|at)\b"
                     r"|\bexhibits\s+activity\s+on\b|\bactivity\s+on\b|\bmodulates\b"
                     r"|\bexerts\s+(?:\w+\s+){0,4}effects\s+through\b"),
]

# The four patterns as they were before the 2026-10-22 vocabulary additions (audit F1), so
# `use_action_vocabulary_f1(False)` reproduces every earlier run's frames exactly.
_BEFORE_F1 = {
    ACTION_METABOLISED_BY: r"\b(?:is|are|being|gets?)\s+(?:\w+\s+){0,2}metaboli[sz]ed\s+(?:by|via|through)\b"
                           r"|\bmetaboli[sz]ed\s+(?:by|via|through)\b"
                           r"|\bundergoes?\s+metabolism\s+(?:by|via|through)\b",
    ACTION_INDUCES: r"\binduc(?:es|ing|tion\s+of)\b|\binducer\s+of\b|\bupregulat(?:es|ing|ion)\b",
    ACTION_BLOCKS: r"\bblock(?:s|ing|ade\s+of)?\b|\bantagoni[sz](?:es|ing)\b|\bantagonist\s+(?:of|at)\b",
    ACTION_ACTIVATES: r"\bactivat(?:es|ing|ion\s+of)\b|\bagonist\s+(?:of|at)\b|\bstimulat(?:es|ing)\b",
}
_ACTION_PATTERNS_BEFORE_F1 = [(a, _BEFORE_F1.get(a, p)) for a, p in _ACTION_PATTERNS]
_ACTION_VOCABULARY_F1 = True


def use_action_vocabulary_f1(on: bool) -> None:
    global _ACTION_VOCABULARY_F1
    _ACTION_VOCABULARY_F1 = bool(on)

# Actions that describe what a drug does TO a pharmacological target. Excludes metabolism and
# transport, which describe what an enzyme or transporter does to the drug.
_TARGET_ACTIONS = frozenset({ACTION_TARGETS, ACTION_INHIBITS, ACTION_INDUCES, ACTION_ACTIVATES,
                             ACTION_BLOCKS, ACTION_BINDS})

# Relation shapes that assert a drug's CLASS: "is", "is a/an <class>", "acts as", "serves as".
# A class is named by its noun phrase, so these carry no action of their own.
_CLASS_RELATION = re.compile(
    r"^\s*(?:is|are)(?:\s+(?:a|an|the))?\s*$"
    r"|^\s*(?:is|are)\s+(?:a|an)\s+\S"
    r"|\b(?:acts|serves)\s+(?:primarily\s+|mainly\s+|mostly\s+)?as\b"
    r"|\bprimarily\s+acts\s+as\b|\bused\s+as\b",
    re.IGNORECASE,
)
# When the extractor folds the class into the relation and leaves the object empty
# ("Clozapine | is an atypical antipsychotic | nan"), the class phrase is recovered from here.
_CLASS_IN_RELATION = re.compile(r"^\s*(?:is|are)\s+(?:a|an)\s+(.+?)\s*$", re.IGNORECASE)

# Relation shapes that assert a PHYSIOLOGICAL effect of a single drug.
# Every stem includes the BARE INFINITIVE, for the reason given above `_DIRECTION_PATTERNS`:
# hedged claims read "may enhance", not "may enhances". Omitting it here left
# `Xamoterol | may enhance | cardiac rate` unframed (found on first measurement, 2026-10-02).
_EFFECT_RELATION = re.compile(
    r"\bleads?\s+to\b|\bpromot(?:e|es|ing)\b|\beffects?\s+include\b|\benhanc(?:e|es|ing)\b"
    r"|\bfacilitat(?:e|es|ing)\b|\bincreas(?:e|es|ing)\b|\bdecreas(?:e|es|ing)\b"
    r"|\bcaus(?:e|es|ing)\b"
    r"|\bresults?\s+in\b|\bproduc(?:e|es|ing)\b|\b(?:plays|has)\s+(?:a\s+)?(?:\w+\s+){0,2}role\s+in\b"
    r"|\bcofactor\s+in\b|\balter(?:s|ing)?\b|\baffects?\s+the\s+levels?\s+of\b",
    re.IGNORECASE,
)
# v2 (`effect_verbs`, 2026-10-22): specific effect verbs the list above lacked, read from Phase
# D's blocked claims ("Morphine | potentiates | sedation", "Anagrelide | reduces | platelet
# counts"). Directional only; the vague ones (affect, influence, modulate) stay out by design.
_EFFECT_RELATION_V2 = re.compile(
    r"\breduc(?:e|es|ing)\b|\bpotentiat(?:e|es|ing)\b|\bprolong(?:s|ing)?\b|\belevat(?:e|es|ing)\b"
    r"|\blower(?:s|ing)?\b|\brais(?:e|es|ing)\b|\bexacerbat(?:e|es|ing)\b|\bdepress(?:es|ing)?\b",
    re.IGNORECASE,
)
# v2 (`metabolism_phrases`): metabolism written around the verb.
_METABOLISM_V2 = re.compile(
    r"\bundergo(?:es)?\s+(?:\w+\s+){0,2}metabolism\s+(?:by|via|through)\b"
    r"|\bhydroly[sz]ed\s+(?:\w+\s+){0,2}?by\b",
    re.IGNORECASE,
)

# Relation shapes that assert a drug's ELIMINATION route.
_ELIMINATION_RELATION = re.compile(r"\b(?:excreted|eliminated|cleared)\b|\bexcretion\b",
                                   re.IGNORECASE)

# The BARE INFINITIVE must be included in every stem. A hedged claim reads "may increase",
# not "may increases", and hedged claims are the majority shape in this corpus -- omitting the
# bare form silently drops the direction slot on exactly the claims that most need it, leaving
# them under-specified rather than wrong (found by test, 2026-08-21).
#
# **NOMINALISED forms are included on BOTH sides, and the asymmetry that made this necessary is
# worth recording.** `increas(?:e|...)` catches the noun "increase" for free, because the noun
# and the verb stem coincide. The decrease side had no such luck: `reduc(?:e|es|ing|ed)` does
# NOT match "reduction", and `elevat(...)` does not match "elevation". So the auditor detected
# stated INCREASES more reliably than stated DECREASES -- a directional blind spot rather than
# an even gap, which is the worse kind for a faithfulness auditor. Measured on the 30-document
# slice: 4 claims, all of the form `leads to a reduction in` (2026-08-22).
_DIRECTION_PATTERNS: list[tuple[str, str]] = [
    (DIR_INCREASES, r"\bincreas(?:e|es|ing|ed)\b|\belevat(?:e|es|ing|ed|ion)\b|\braise[sd]?\b"
                    r"|\benhanc(?:e|es|ing|ed|ement)\b|\bhigher\b|\bpotentiat(?:e|es|ing|ed|ion)\b"
                    r"|\baccumulat(?:e|es|ing|ion)\b|\bupregulation\b|\binduction\b"),
    (DIR_DECREASES, r"\bdecreas(?:e|es|ing|ed)\b|\breduc(?:e|es|ing|ed|tion)\b|\blower(?:s|ing|ed)?\b"
                    r"|\bdiminish(?:es|ing|ed)?\b|\battenuat(?:e|es|ing|ed|ion)\b|\bdampen(?:s|ing)?\b"
                    r"|\bclear(?:s|ance)\b|\binhibit(?:s|ing)?\s+the\s+(?:metabolism|clearance)\b"
                    r"|\bsuppression\b|\bdecline\b|\bdownregulation\b"),
]

# Modality. Checked against the relation text; `asserted` is the default ONLY when no hedge
# appears, because over-reading a hedge as an assertion makes the auditor harsher than the
# model actually was.
_MODALITY_PATTERNS: list[tuple[str, str]] = [
    (MOD_MAY, r"\bmay\b|\bmight\b|\bcan\b|\bcould\b|\bpotential(?:ly)?\b|\bpossibl[ey]\b"),
    (MOD_SUGGESTS, r"\bsuggest(?:s|ed|ing)?\b|\bthought\s+to\b|\bbelieved\s+to\b|\bappears?\s+to\b"
                   r"|\btheoretical(?:ly)?\b"),
]

_EXPOSURE_TERMS = re.compile(
    r"\bplasma\s+concentrations?\b|\bserum\s+concentrations?\b|\bexposure\b|\bAUC\b|\bCmax\b"
    r"|\bbioavailability\b|\bclearance\b|\blevels?\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class SlotEvidence:
    """Where in `relation_text` a slot's value came from. Without this a frame is an
    unfalsifiable assertion about the claim."""

    slot: str
    value: str
    start: int
    end: int
    matched_text: str


@dataclass(frozen=True)
class ClaimFrame:
    claim_id: str
    doc_id: str
    drug_a: str
    drug_b: str
    subject_mention: str
    relation_text: str
    object_mention: str
    subject_id: str | None = None
    subject_type: str | None = None
    subject_tier: str | None = None
    object_id: str | None = None
    object_type: str | None = None
    object_tier: str | None = None
    subject_target: TargetKey | None = None
    object_target: TargetKey | None = None
    assertion_kind: str = KIND_UNKNOWN
    action: str = ACTION_UNKNOWN
    effect_direction: str = DIR_UNKNOWN
    modality: str = MOD_UNKNOWN
    polarity: str = POLARITY_AFFIRMED
    negation_strength: str | None = None
    slot_evidence: tuple[SlotEvidence, ...] = field(default_factory=tuple)
    # The class phrase recovered from the RELATION when the extractor left the object empty
    # ("Clozapine | is an atypical antipsychotic | nan"). Additive: `object_mention` keeps the
    # source triple's value untouched, per the module's no-rewrite rule.
    object_phrase: str | None = None
    # "rules" unless `framing_fallback` re-sorted a claim the rules could not (2026-10-03), so
    # every result the LLM fallback touched can be reported separately.
    framing_source: str = "rules"

    @property
    def object_text(self) -> str:
        """What the object slot asserts, as the judge and the referent check should read it."""
        return self.object_phrase or self.object_mention

    @property
    def drug_mention(self) -> str:
        """The drug endpoint of a single-drug claim -- always the subject for those kinds."""
        return self.subject_mention

    @property
    def material_slots(self) -> tuple[str, ...]:
        """The slots a verdict must adjudicate for THIS claim. Deliberately claim-specific:
        demanding a direction slot on a claim that asserts none would make every substrate
        claim permanently under-supported."""
        slots = ["subject", "object"]
        if self.action != ACTION_UNKNOWN:
            slots.append("action")
        if self.effect_direction not in (DIR_UNKNOWN, DIR_NONE):
            slots.append("effect_direction")
        return tuple(slots)


def _clean_link(link: dict | None) -> dict:
    """Normalise a Component 3 link dict, coercing MISSING VALUES OF EVERY FLAVOUR to None.

    **This is not defensive boilerplate; it fixes a measured silent defect.** Callers read
    Component 3's output from CSV, where an unlinked endpoint arrives as `float('nan')`, and
    `nan is None` is False. Without this coercion an unlinked endpoint reads as LINKED: the
    assessability gate waves it through, and retrieval then looks up the literal id `"nan"` and
    finds nothing -- silently converting "we could not identify this entity" into "we checked
    and found no evidence", which is precisely the conflation this whole component exists to
    end. Caught 2026-08-21 by running the gate on real pipeline output: it reported ZERO
    unlinked endpoints across 395 claims, 141 of which have an unlinked object."""
    out: dict = {}
    for k, v in (link or {}).items():
        if v is None:
            out[k] = None
            continue
        # NaN is the only value that is not equal to itself -- true for float('nan') and
        # numpy.nan alike, so this needs no pandas import.
        if isinstance(v, float) and v != v:
            out[k] = None
            continue
        if isinstance(v, str) and v.strip().lower() in ("", "nan", "none"):
            out[k] = None
            continue
        out[k] = v
    return out


def _first_match(text: str, patterns: list[tuple[str, str]], slot: str) -> tuple[str | None, SlotEvidence | None]:
    for value, pattern in patterns:
        m = re.search(pattern, text, re.IGNORECASE)
        if m:
            return value, SlotEvidence(slot, value, m.start(), m.end(), m.group(0))
    return None, None


def classify_assertion_kind(frame_bits: dict) -> str:
    """What KIND of claim this is, which decides both the evidence route (§6.3) and how the
    assessability gate treats an unlinked endpoint (§6.2). A pair-level claim is adjudicable
    from a DDInter pair record even when an endpoint failed to link, because that record is
    retrieved by the document's drug pair -- never by entity id."""
    s_type, o_type = frame_bits.get("subject_type"), frame_bits.get("object_type")
    action = frame_bits.get("action", ACTION_UNKNOWN)
    direction = frame_bits.get("effect_direction", DIR_UNKNOWN)
    has_exposure = frame_bits.get("has_exposure_term", False)
    o_target = frame_bits.get("object_target")
    names_both_pair_drugs = frame_bits.get("names_both_pair_drugs", False)

    # A claim naming BOTH of the document's drugs is pair-level regardless of whether either
    # endpoint linked. Keying this on linked TYPES alone was a real bug: an unlinked object
    # made the claim unclassifiable, which then made the gate's pair-level relaxation
    # unreachable -- defeating the very correction it exists for, since E1 evidence is
    # retrieved by the document's drug pair and never by entity id (found by test 2026-08-21).
    if names_both_pair_drugs or (s_type == "drug" and o_type == "drug"):
        return KIND_EXPOSURE_CHANGE if (has_exposure and direction != DIR_UNKNOWN) else KIND_PAIR_INTERACTION
    # A converse claim names the enzyme as SUBJECT, so the target sits on the other side.
    # Checking only `o_target` would leave `CYP3A4 metabolizes Ibrutinib` unclassified.
    s_target = frame_bits.get("subject_target")
    if s_target is not None and action in CONVERSE_OF:
        return KIND_SUBSTRATE_OF if action == ACTION_METABOLISES else KIND_TRANSPORT
    if o_target is not None:
        if action in (ACTION_METABOLISED_BY, ACTION_SUBSTRATE_OF):
            return KIND_SUBSTRATE_OF
        if action == ACTION_TRANSPORTED_BY:
            return KIND_TRANSPORT
        if action in (ACTION_INHIBITS, ACTION_INDUCES, ACTION_ACTIVATES, ACTION_BLOCKS, ACTION_BINDS):
            return KIND_DRUG_ENZYME_ACTION
    if has_exposure and direction != DIR_UNKNOWN:
        return KIND_EXPOSURE_CHANGE
    # Fallback, deliberately AFTER every mechanism kind: the partner drug is named only inside
    # the relation phrase. See `pair_in_relation` in `build_frame`.
    if frame_bits.get("pair_named_in_relation", False):
        return KIND_PAIR_INTERACTION
    # Single-drug kinds, after every pair and mechanism kind has had its chance. They require a
    # LINKED DRUG subject: the evidence for them is keyed on that drug's identity, and a claim
    # whose subject is an enzyme or an unidentifiable phrase ("this interplay") has no profile
    # to be checked against. An enzyme-named object keeps its existing route (E2, DDInter), so a
    # claim like "X modulates CYP3A4" is not moved off the evidence source that covers it.
    if s_type == "drug" and s_target is None:
        # Pharmacological TARGET actions only. Metabolism and transport are ENZYME claims: they
        # need a resolvable enzyme on the other side, and a drug's profile is not the evidence
        # for "Haloperidol is metabolized by <an unresolvable phrase>". Including them routed
        # exactly that claim to the profile tier -- caught by the existing gate test
        # `test_a_mechanism_claim_is_not_relaxed_by_a_pair_record` on the first run.
        if action in _TARGET_ACTIONS and o_target is None:
            return KIND_DRUG_TARGET
        # A class claim names a class and carries no action of its own. "is a" also opens
        # "is a substrate of metabolic enzymes", which asserts METABOLISM against an enzyme
        # phrase that did not resolve -- filed as a class claim, the judge was then asked
        # whether Acrivastine IS "metabolic enzymes" (EVAL-24:8, 2026-10-02). So a resolved
        # non-target action (metabolism, transport, substrate, no-effect) rules the class out.
        if frame_bits.get("class_relation", False) and action == ACTION_UNKNOWN:
            return KIND_CLASS_MEMBERSHIP
        if frame_bits.get("effect_relation", False):
            return KIND_PD_EFFECT
        if frame_bits.get("elimination_relation", False):
            return KIND_ELIMINATION
    if s_type == "drug" and o_type is not None:
        return KIND_BACKGROUND_FACT
    return KIND_UNKNOWN


def build_frame(
    claim_id: str, doc_id: str, drug_a: str, drug_b: str,
    subject: str, relation: str, obj: str,
    subject_link: dict | None = None, object_link: dict | None = None,
) -> ClaimFrame:
    """Deterministic frame extraction. No model call, no network, fully reproducible.

    `subject_link`/`object_link` are Component 3's output as dicts
    (`{primekg_id, entity_type, tier}`); omitting them yields a frame with unlinked endpoints,
    which the gate then handles per assertion kind."""
    rel = str(relation or "")
    evidence: list[SlotEvidence] = []

    action, ev = _first_match(
        rel, _ACTION_PATTERNS if _ACTION_VOCABULARY_F1 else _ACTION_PATTERNS_BEFORE_F1, "action")
    # A bare "induce"/"activate"/"antagonize"/"stimulate" names the action only against a
    # resolvable enzyme, transporter or target. Otherwise it usually means CAUSE: on Phase D
    # (2026-10-22) "Neomycin | can induce | malabsorption" and "Binodenoson | could induce |
    # vasodilatory effects" became enzyme-induction claims. Such a claim keeps its earlier frame.
    if (_ACTION_VOCABULARY_F1 and action in (ACTION_INDUCES, ACTION_ACTIVATES, ACTION_BLOCKS)
            and resolve(obj) is None and resolve(subject) is None):
        before, before_ev = _first_match(rel, _ACTION_PATTERNS_BEFORE_F1, "action")
        if before != action:
            action, ev = before, before_ev
    # v2 (`metabolism_phrases`): metabolism written around the verb ("undergoes hepatic
    # metabolism via", "is hydrolyzed by"). Only when no action resolved otherwise.
    if action is None and v2_rules.on("metabolism_phrases"):
        m = _METABOLISM_V2.search(rel)
        if m:
            action, ev = ACTION_METABOLISED_BY, SlotEvidence("action", ACTION_METABOLISED_BY, m.start(), m.end(), m.group(0))
    if ev:
        evidence.append(ev)
    direction, ev = _first_match(rel, _DIRECTION_PATTERNS, "effect_direction")
    if ev:
        evidence.append(ev)
    modality, ev = _first_match(rel, _MODALITY_PATTERNS, "modality")
    if ev:
        evidence.append(ev)

    polarity = detect_polarity(rel)
    strength = detect_negation_strength(rel)
    # A hedged negation is a HEDGE about an absence, so modality must not read as asserted --
    # otherwise the auditor treats "an interaction is unlikely" as a flat denial and can
    # contradict it, penalising exactly the caution the plan says to protect.
    if modality is None and polarity == POLARITY_NEGATED and strength == NEGATION_HEDGED:
        modality = MOD_MAY

    s_link = _clean_link(subject_link)
    o_link = _clean_link(object_link)

    # Does this claim name both of the document's drugs? Matched on WORD BOUNDARIES, not as a
    # bare substring: a drug name is often short, and plain containment makes "A" match inside
    # "CYP3A4" -- the same shape as the truncated-span mislink already documented in Component
    # 3 (`docs/PROBLEMS.md` Problem 6). Boundaries still allow the possessive and inflected
    # forms Component 6 legitimately writes ("Haloperidol's blockade"), which matters because
    # the pair is what E1 retrieval keys on and a near-miss here costs real evidence.
    mentions = f"{subject} {obj}"
    names_both = all(
        p and re.search(rf"\b{re.escape(p)}\b", mentions, re.IGNORECASE)
        for p in (str(drug_a).strip(), str(drug_b).strip())
    )
    # **The partner drug can sit inside the RELATION, and that cost 30 claims.** The extractor
    # writes `Clozapine | when used with Tamsulosin can lead to | additive hypotensive effects`:
    # an interaction claim about the document's own drug pair, with the second drug buried in
    # the relation phrase. Matching over subject + object alone missed it, so the claim fell to
    # `unframeable` and never reached the DDInter pair record that settles it
    # (`data/gold/lost_claim_taxonomy_v1.csv`, type `pair_misframed`).
    #
    # Kept SEPARATE from `names_both` and used only as a FALLBACK in `classify_assertion_kind`,
    # after every mechanism kind has had its chance: a claim already framed as a drug->enzyme
    # action must not be reclassified as pair-level because its relation happens to mention the
    # partner. Negated claims are excluded -- absence claims are out of scope here, and routing
    # them to a pair record would invite a contradiction from a record describing SOME other
    # interaction.
    pair_in_relation = (
        not names_both
        and polarity != POLARITY_NEGATED
        and all(
            p and re.search(rf"\b{re.escape(p)}\b", f"{subject} {rel} {obj}", re.IGNORECASE)
            for p in (str(drug_a).strip(), str(drug_b).strip())
        )
    )

    bits = {
        "names_both_pair_drugs": names_both,
        "pair_named_in_relation": pair_in_relation,
        "subject_type": s_link.get("entity_type"),
        "object_type": o_link.get("entity_type"),
        "action": action or ACTION_UNKNOWN,
        "effect_direction": direction or DIR_UNKNOWN,
        "has_exposure_term": bool(_EXPOSURE_TERMS.search(rel)),
        "object_target": resolve(obj),
        "subject_target": resolve(subject),
        "class_relation": bool(_CLASS_RELATION.search(rel)),
        "effect_relation": bool(_EFFECT_RELATION.search(rel)
                                or (v2_rules.on("effect_verbs") and _EFFECT_RELATION_V2.search(rel))),
        "elimination_relation": bool(_ELIMINATION_RELATION.search(rel)),
    }

    # An empty object with the class folded into the relation: recover the class phrase so the
    # judge and the referent check have something real to read instead of "nan".
    object_phrase = None
    if _clean_link({"o": obj}).get("o") is None:
        m = _CLASS_IN_RELATION.match(rel)
        if m:
            object_phrase = m.group(1)

    return ClaimFrame(
        claim_id=claim_id, doc_id=doc_id, drug_a=drug_a, drug_b=drug_b,
        subject_mention=str(subject), relation_text=rel, object_mention=str(obj),
        subject_id=s_link.get("primekg_id"), subject_type=s_link.get("entity_type"),
        subject_tier=s_link.get("tier"),
        object_id=o_link.get("primekg_id"), object_type=o_link.get("entity_type"),
        object_tier=o_link.get("tier"),
        subject_target=resolve(subject), object_target=bits["object_target"],
        assertion_kind=classify_assertion_kind(bits),
        action=action or ACTION_UNKNOWN,
        effect_direction=direction or DIR_UNKNOWN,
        modality=modality or MOD_ASSERTED,
        polarity=polarity,
        negation_strength=strength,
        slot_evidence=tuple(evidence),
        object_phrase=object_phrase,
    )
