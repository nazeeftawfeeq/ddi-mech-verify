"""Slot-level adjudication, verdict combination, scoring and flags.

`docs/C2_REBUILD_IMPLEMENTATION_PLAN.md` §6.4, §7.

**This is the only module in the package that calls a model, and the narrowness is the point.**
Everything upstream -- normalisation, the evidence store, claim frames, the gate, retrieval --
is deterministic, free and auditable. By the time a sentence reaches the judge, the question has
been reduced to: *given this claim's slots and this one sentence, is each slot entailed,
contradicted, or unaddressed?* The model is never asked "is this explanation faithful", which is
how confident nonsense gets produced.

**Why a model is unavoidable here.** The live case: for `Haloperidol | is primarily metabolized
by | CYP2D6`, retrieval returns *"Haloperidol may increase the serum concentrations of tricyclic
antidepressants by inhibiting CYP450 2D6"*. Right drug, right enzyme, wrong action. Rules can
see that the claim's action is `metabolised_by` and that the sentence contains `inhibiting`, but
deciding that the sentence therefore does NOT support the claim is a language judgement. A local
NLI model was considered and rejected: this project already measured one failing on exactly this
kind of biomedical inference ("Warfarin binds to serum albumin" judged NOT to entail "Albumin
transports warfarin in the blood").

**Combination accumulates before deciding.** An earlier draft evaluated rules first-match-wins
with SUPPORTED first, which meant a claim carrying both entailing and contradicting evidence
returned SUPPORTED and never reached CONFLICTING. Corrected after cross-check; see `combine`.

**The four weights are ordinal placeholders, not probabilities.** A GRAPH_CONSISTENT claim
scoring 0.25 does not mean "25% likely true" -- it means "third rung of a four-rung evidence
ladder". That is why the reported field is `conditional_evidence_score` and not
`conditional_faithfulness`: a name outlives the caveat attached to it.
"""

import json
import re
from dataclasses import dataclass, field, replace

from src.adjudication.claim_frame import (
    ACTION_UNKNOWN,
    CONVERSE_OF,
    DIR_NONE,
    DIR_UNKNOWN,
    KIND_CLASS_MEMBERSHIP,
    KIND_DRUG_TARGET,
    KIND_ELIMINATION,
    KIND_EXPOSURE_CHANGE,
    KIND_PAIR_INTERACTION,
    KIND_PD_EFFECT,
    ClaimFrame,
)
from src.adjudication.normalisation import family_contains, resolve, same_target
from src.adjudication.retrieval import (
    TIER_E1_PAIR,
    TIER_E1B_LABEL,
    TIER_E5_DRUG_PROFILE,
    RetrievalResult,
    RetrievedSentence,
)
from src.adjudication.term_synonyms import stem, stems_of
from src.extraction.atomic.json_utils import parse_json_object
from src.verification.claim_polarity import POLARITY_NEGATED

# --- verdicts ---------------------------------------------------------------------------
SUPPORTED = "SUPPORTED"
COMPOSED_MECHANISTIC_SUPPORT = "COMPOSED_MECHANISTIC_SUPPORT"
PARTIALLY_SUPPORTED = "PARTIALLY_SUPPORTED"
GRAPH_CONSISTENT = "GRAPH_CONSISTENT"
CONTRADICTED = "CONTRADICTED"
CONFLICTING = "CONFLICTING"
INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
NOT_ASSESSABLE = "NOT_ASSESSABLE"

# PROVISIONAL ordinal placeholders pending calibration (plan §7.5). Ordered correctly; NOT
# measured. Every consumer must label them as provisional, and no downstream logic may treat
# them as probabilities.
VERDICT_WEIGHTS = {
    SUPPORTED: 1.00,
    COMPOSED_MECHANISTIC_SUPPORT: 0.75,
    PARTIALLY_SUPPORTED: 0.50,
    GRAPH_CONSISTENT: 0.25,
    CONTRADICTED: 0.00,
}
# Excluded from the mean rather than scored 0 -- the category error the whole rebuild exists to
# fix. "We could not check this" is not "we checked and it failed".
UNSCORED_VERDICTS = frozenset({CONFLICTING, INSUFFICIENT_EVIDENCE, NOT_ASSESSABLE})

# --- slot judgements --------------------------------------------------------------------
ENTAILS = "entails"
CONTRADICTS = "contradicts"
UNADDRESSED = "unaddressed"
_VALID_SLOT_JUDGEMENTS = frozenset({ENTAILS, CONTRADICTS, UNADDRESSED})

# --- flags ------------------------------------------------------------------------------
FLAG_CONTRADICTION_PRESENT = "CONTRADICTION_PRESENT"
FLAG_DIRECTION_UNVERIFIED = "DIRECTION_UNVERIFIED"
FLAG_PARALOG_MISMATCH = "PARALOG_MISMATCH"
FLAG_COMPOSED_NOT_OBSERVED = "COMPOSED_NOT_OBSERVED"
FLAG_HEDGED_NEGATIVE_UNVERIFIABLE = "HEDGED_NEGATIVE_UNVERIFIABLE"
FLAG_LOW_COVERAGE = "LOW_COVERAGE"
FLAG_LINK_QUALITY_SUSPECT = "LINK_QUALITY_SUSPECT"
FLAG_VERIFIER_OUTAGE = "VERIFIER_OUTAGE"
FLAG_CONFLICTING_EVIDENCE = "CONFLICTING_EVIDENCE"
FLAG_CURATED_SOURCE_SILENT = "CURATED_SOURCE_SILENT"
# Raised when entities were confirmed but the claim's ACTION was never extracted, so the
# relationship it asserts went unchecked. Distinct from DIRECTION_UNVERIFIED: that one says the
# SOURCE could not settle the action; this one says WE never asked.
FLAG_ACTION_UNRESOLVED = "ACTION_UNRESOLVED"
# The judge's prose and its label disagreed. Measured on real output: a claim whose reasoning
# read "this directly entails the claim" was labelled `unaddressed`. The model understood and
# ticked the wrong box -- the same format-compliance failure that disqualified v4-pro in the
# bake-off, appearing in the shipped model on real prose.
FLAG_JUDGE_SELF_CONTRADICTION = "JUDGE_SELF_CONTRADICTION"
# A slot's citation failed the quality check (whole-sentence quote, or a span reused across
# slots). The judgement is demoted to `unaddressed`, so the flag records that support was
# WITHDRAWN for want of a usable citation -- not that no evidence was found.
FLAG_UNUSABLE_CITATION = "UNUSABLE_CITATION"
# The judge cited the IDENTICAL span for a slot as both entailing and contradicting it (on two
# sentences that share it). Words cannot do both, so the claim is left unscored as
# INSUFFICIENT_EVIDENCE rather than reported as two sources disagreeing -- see `combine`.
# Found on EVAL-16:4 (2026-10-02), "weak inhibitors that also inhibit CYP450 2D6 (e.g.,
# abiraterone" read both ways, which surfaced as CONFLICTING.
FLAG_JUDGE_INCONSISTENT_QUOTE = "JUDGE_INCONSISTENT_QUOTE"
# The graph holds a direct edge between these entities while the claim asserts there is NO such
# relationship. Reported as metadata, never as a score -- see the negated branch in `combine`.
FLAG_GRAPH_PRESENT_NONADJUDICATIVE = "GRAPH_PRESENT_NONADJUDICATIVE"
# A single-drug claim conflicts with the drug's own curated profile: the profile assigns the
# drug a class, target or effect INCOMPATIBLE with the one claimed ("Sonepcizumab targets
# platelet factor 4" against a profile reading "monoclonal antibody directed against
# sphingosine 1-phosphate").
#
# **A flag, deliberately, and not CONTRADICTED -- a decision taken with the user, 2026-10-02.**
# CONTRADICTED in this component means a quoted span asserts the opposite of THE CLAIM. A profile
# disagreement is one step weaker: it shows the curated record describes the drug differently,
# and drugs legitimately carry several classes and targets, so a profile naming one does not by
# itself rule out another. Keeping it a separate, separately-counted flag preserves the rule that
# absence is not contradiction, while still surfacing the generator's clearest errors -- which
# the expert-labelled set will later tell us how often are real.
FLAG_CONFLICTS_WITH_CURATED_PROFILE = "CONFLICTS_WITH_CURATED_PROFILE"
# Three CONTRADICTION guards (2026-10-04, `_contradiction_guard`). Each marks a contradicting
# quote the judge over-read and that was therefore demoted to `unaddressed`; each is its own flag
# so a run can count how often each failure occurred. Found by reading Phase D's negative
# verdicts; validated on development data only (decision log 2026-10-04).
#   ROLE_NOT_EXCLUSIVE   "X inhibits CYP2D6" cited against "X is metabolised by CYP2D6" -- a drug
#                        can be both; only inhibitor vs inducer are opposites.
#   DIRECTION_NOT_OPPOSED "did not increase midazolam exposure" cited against a claim that
#                        midazolam exposure FALLS -- denying a rise does not deny a fall.
#   NAMES_OTHER_DRUG     "serum theophylline levels may be increased" cited against a claim about
#                        NEBIVOLOL's clearance -- the quote is about the wrong drug's exposure.
FLAG_CONTRADICTION_ROLE_NOT_EXCLUSIVE = "CONTRADICTION_ROLE_NOT_EXCLUSIVE"
FLAG_CONTRADICTION_DIRECTION_NOT_OPPOSED = "CONTRADICTION_DIRECTION_NOT_OPPOSED"
FLAG_CONTRADICTION_NAMES_OTHER_DRUG = "CONTRADICTION_NAMES_OTHER_DRUG"
# Partial credit withheld (2026-10-22, `_identity_only`): the only slots the evidence confirmed
# are the NAME of one of the pair's drugs ("Sorafenib | may affect | OATP1B1", with the label
# sentence quoted only for "sorafenib"). Naming the drug is not evidence about what the claim
# says about it. Measured on Phase D before the rule existed: 79 claims supported on the subject
# alone and 16 on a drug-named object alone scored PARTIALLY_SUPPORTED (0.5).
FLAG_IDENTITY_ONLY_MATCH = "IDENTITY_ONLY_MATCH"
FLAG_NEGATION_NOT_SCORED = "NEGATION_NOT_SCORED"
FLAG_CONTRADICTION_PARTIAL_CITATION = "CONTRADICTION_PARTIAL_CITATION"
FLAG_VAGUE_RELATION = "VAGUE_RELATION"
# A vague verb names no particular relation; "modulators?" as a NOUN is excluded (a class name).
_VAGUE_VERB = re.compile(r"\b(?:affect|influenc|alter|impact)\w*|\bmodulat(?!ors?\b)\w*", re.I)
CONTRADICTION_GUARD_FLAGS = (FLAG_CONTRADICTION_ROLE_NOT_EXCLUSIVE,
                             FLAG_CONTRADICTION_DIRECTION_NOT_OPPOSED,
                             FLAG_CONTRADICTION_NAMES_OTHER_DRUG)

# Single-drug kinds whose whole content is the OBJECT (a class, an effect, an elimination route).
# They need no separate action slot to be meaningful, so the action cap in `_needs_action` does
# not apply: "Prifinium | is | an anticholinergic agent" is fully checked once the class is.
_OBJECT_CARRIES_CLAIM = frozenset({KIND_CLASS_MEMBERSHIP, KIND_PD_EFFECT, KIND_ELIMINATION})

LOW_COVERAGE_THRESHOLD = 0.5

# Curated synonyms (MeSH, HGNC) the referent check may consult after its lexical rule fails --
# see `src/adjudication/term_synonyms.py`. None by default, so behaviour without it is exactly
# the lexical rule; the production runner installs it with `--term-synonyms`.
_TERM_SYNONYMS = None


def use_term_synonyms(synonyms) -> None:
    """Install (or, with None, remove) the synonym source for the referent check."""
    global _TERM_SYNONYMS
    _TERM_SYNONYMS = synonyms


# The contradiction guards are ON by default (they are part of the production rules from
# 2026-10-04). The switch exists so a replay can reproduce runs made before them exactly.
_CONTRADICTION_GUARDS = True


def use_contradiction_guards(on: bool) -> None:
    """Enable or disable `_contradiction_guard` (replays of pre-2026-10-04 runs disable it)."""
    global _CONTRADICTION_GUARDS
    _CONTRADICTION_GUARDS = bool(on)


# Citation-rule RELAXATIONS (2026-10-22 pipeline audit). Each loosens one rule that the audit
# showed was discarding correct evidence, and each was validated on development data on its own
# (decision log 2026-10-22). Named so a replay can enable any subset; `use_relaxations(set())`
# reproduces the rules before them exactly.
#   salt        a drug's salt or ester word is not its key word ("Lithium carbonate" -> "lithium")
#   reuse       one span cited for several slots is allowed when it independently names EACH slot
#               and no third drug ("rifabutin induction of ... via CYP450 3A4")
#   whole       a whole-sentence quote is allowed on a short drug-profile sentence when it names
#               the slot ("It is an estrogen receptor agonist.")
#   pairclass   on a pair's OWN record, a class word names a pair drug if that drug's profile
#               places it in the class and the other drug's does not ("by the anticonvulsants")
#   paraphrase  the key word may match a longer or shorter form ("synthesis"/"biosynthesis",
#               "osteoclast"/"osteoclastogenesis"), and an acronym may match ("MMP"/"MMPs")
ALL_RELAXATIONS = frozenset({"salt", "reuse", "whole", "pairclass", "paraphrase"})
_RELAXATIONS = set(ALL_RELAXATIONS)
# Drug-class provider for `pairclass` (`drug_classes.DrugClasses`), installed by the runner.
_DRUG_CLASSES = None


def use_relaxations(names) -> None:
    """Enable exactly these relaxations (a subset of ALL_RELAXATIONS); empty = the older rules."""
    unknown = set(names) - ALL_RELAXATIONS
    if unknown:
        raise ValueError(f"unknown relaxations: {sorted(unknown)}")
    _RELAXATIONS.clear()
    _RELAXATIONS.update(names)


def use_drug_classes(provider) -> None:
    """Install (or, with None, remove) the drug-class source used by the `pairclass` relaxation."""
    global _DRUG_CLASSES
    _DRUG_CLASSES = provider


# The identity-only rule (`_identity_only`) is ON by default from 2026-10-22; the switch lets a
# replay reproduce runs made before it exactly.
_IDENTITY_ONLY_RULE = True


def use_identity_only_rule(on: bool) -> None:
    """Enable or disable the identity-only partial-credit rule (pre-2026-10-22 replays disable it)."""
    global _IDENTITY_ONLY_RULE
    _IDENTITY_ONLY_RULE = bool(on)

# A citation must LOCATE something. Two degenerate forms slip past a bare verbatim check and
# were both found by reading real output (2026-08-21):
#
#   whole-sentence quoting -- the judge quotes the entire sentence for a slot. It is verbatim,
#       so the substring check passes, but it points at nothing. Caught on
#       `Ardeparin | may have overlapping pathways related to | hemostasis`, "supported" by
#       *"Close clinical and laboratory observation for hematologic complications is
#       recommended"* -- a sentence naming neither the drug nor hemostasis.
#
#   identical quotes across slots -- one short span reused for subject, object AND action.
#       Caught on `Formoterol | exerts its effects through activation of | β2-adrenergic
#       receptors`, where all three slots quoted "beta-2 agonists". A beta-2 agonist is a DRUG
#       CLASS; a β2-adrenergic receptor is a PROTEIN. The judge matched the token "beta-2".
#
# **This deliberately costs recall.** It also rejects `CYP3A4 | metabolizes | Ibrutinib`, whose
# verdict was CORRECT but whose quotes were the whole sentence. That is the plan's own principle
# applied honestly (§5: "uncitable => not supported"): a true claim we cannot cite is not a
# supported claim. Precision over recall is the right trade for an auditor, but it IS a trade.
MAX_QUOTE_SENTENCE_RATIO = 0.8
MIN_QUOTE_CHARS = 3

_SYSTEM_PROMPT = """You are auditing one claim from an AI-generated drug-interaction explanation against ONE sentence of curated evidence.

You are NOT judging whether the claim is true in general. You are judging ONLY whether THIS SENTENCE says it.

For each slot you are given, answer exactly one of:
  "entails"     - this sentence states this, about these entities
  "contradicts" - this sentence states something incompatible with it
  "unaddressed" - this sentence does not speak to it either way

Rules that decide most cases:
1. The sentence must be ABOUT the claim's drug. A sentence listing enzyme substrates generically, or describing a DIFFERENT drug's behaviour, is "unaddressed" - even when it names the same enzyme.
2. Actions are distinct. "inhibits X" does NOT entail "is metabolised by X"; they are different pharmacological relationships. If the sentence asserts a different action than the claim, that slot is "contradicts".
3. A different enzyme is a contradiction, not a near-miss. CYP2C9 and CYP2C19 are different enzymes.
4. Direction matters. "increases exposure" is contradicted by "decreases exposure".
5. If the sentence is weaker than the claim (it hedges, or covers only a special case), the slot is "unaddressed", not "entails".
6. Quote your evidence. For any slot you mark "entails" or "contradicts", quote the exact substring of the sentence that decides it.
7. CRITICAL - the phrase "X inhibitors" (e.g. "CYP450 3A4 inhibitors") means OTHER DRUGS that inhibit enzyme X. It does NOT mean the enzyme inhibits something, and it does NOT mean the claim's drug is an inhibitor.
   A sentence like "caution is advised if DRUG is prescribed with CYP450 3A4 inhibitors" presupposes that DRUG is METABOLISED BY CYP3A4 - that is why an inhibitor would matter. Treat it as "entails" for a claim that DRUG is metabolised by (or is a substrate of) that enzyme.
   Only mark "contradicts" if the sentence states that the CLAIM'S OWN DRUG performs a different action on that enzyme.

Return ONLY JSON:
{"slots": {"<slot>": {"judgement": "entails|contradicts|unaddressed", "quote": "<exact substring or empty>"}}, "reasoning": "<one sentence>"}"""

# The E5 judge reads a drug's OWN profile, not a pair record, so it needs different rules.
# Versioned separately and folded into the E5 cache key (`pipeline._cache_key`), so changing it
# re-asks only E5 questions and never invalidates the DDInter judgements already cached.
#
# **The examples deliberately avoid every drug and class in the evaluation set.** Writing, say,
# "antimuscarinic entails anticholinergic" or "an NSAID is not an SSRI" into this prompt would
# hand the judge the answers to the acceptance test (Prifinium, Epirizole) and make that test
# measure the prompt rather than the judge.
PROFILE_PROMPT_VERSION = "p1"

_PROFILE_SYSTEM_PROMPT = """You are auditing one claim from an AI-generated drug explanation against ONE sentence from the curated reference PROFILE of a single drug.

The sentence comes from that drug's own profile record, so it is ABOUT that drug even when it does not repeat the drug's name. You are NOT judging whether the claim is true in general. You are judging ONLY whether THIS SENTENCE says it.

For each slot you are given, answer exactly one of:
  "entails"     - this sentence states this property of the drug
  "contradicts" - this sentence states a property of the drug that is INCOMPATIBLE with this slot
  "unaddressed" - this sentence does not speak to it either way

Rules that decide most cases:
1. A profile records only SOME of a drug's properties. A sentence that is silent on the claimed class, target or effect is "unaddressed", never "contradicts".
2. Mark "contradicts" only when the sentence gives the drug something that cannot ALSO be true: a different single target for an antibody (one directed against TNF-alpha is not one directed against IL-6), a different class on the same axis (a proton-pump inhibitor is not an H2-receptor antagonist), or the opposite effect. A drug can belong to several classes and act on several targets, so an ADDITIONAL class or target is not a contradiction.
3. A broader statement does not entail a narrower one: "a corticosteroid" does not entail "a topical corticosteroid". Mark it "unaddressed".
4. A narrower or synonymous statement does entail: "an HMG-CoA reductase inhibitor" entails "a statin"; "directed against an enzyme" entails "targets that enzyme".
5. Quote your evidence. For any slot you mark "entails" or "contradicts", quote the exact substring of the sentence that decides it.

Return ONLY JSON:
{"slots": {"<slot>": {"judgement": "entails|contradicts|unaddressed", "quote": "<exact substring or empty>"}}, "reasoning": "<one sentence>"}"""


@dataclass(frozen=True)
class SlotJudgement:
    slot: str
    judgement: str
    quote: str
    record_id: str


@dataclass(frozen=True)
class SentenceVerdict:
    record_id: str
    tier: str
    slots: tuple[SlotJudgement, ...]
    reasoning: str
    failed: bool = False
    note: str = ""
    # True when at least one slot's label disagreed with the model's own prose (see
    # `_reasoning_disagrees`). Surfaced as a flag rather than silently dropped, so a run can
    # report how often its judge ticked the wrong box.
    self_contradicted: bool = False
    # True when at least one slot's citation was rejected as unusable (see
    # MAX_QUOTE_SENTENCE_RATIO). Surfaced so a run can report how often support was withdrawn
    # for want of a citation rather than for want of evidence.
    unusable_citation: bool = False
    # The judge's labels and quotes exactly as returned, BEFORE any citation guard ran. Kept so
    # the cache can store the raw answer: a guard that rewrites a slot to `unaddressed` erases
    # the quote it rejected, and a later, more tolerant guard could then never reconsider it
    # without re-billing the call (164 of 1,217 cached judgements had lost theirs, 2026-10-03).
    # None on entries cached before this field existed, whose `slots` are already guarded.
    raw_slots: tuple[SlotJudgement, ...] | None = field(default=None, compare=False)
    # Contradicting readings withdrawn by `_contradiction_guard`, as (flag, slot, quote); derived
    # by the guards on every read, never cached. Kept so `combine` can still see that the judge
    # read a span as contradicting (its identical-span check must not be disarmed by them).
    demoted: tuple[tuple[str, str, str], ...] = field(default=(), compare=False)

    def judgement_for(self, slot: str) -> str:
        for s in self.slots:
            if s.slot == slot:
                return s.judgement
        return UNADDRESSED


@dataclass(frozen=True)
class ClaimVerdict:
    claim_id: str
    verdict: str
    score: float | None
    evidence_tier: str
    supported_slots: tuple[str, ...] = field(default_factory=tuple)
    contradicted_slots: tuple[str, ...] = field(default_factory=tuple)
    unverified_slots: tuple[str, ...] = field(default_factory=tuple)
    citations: tuple[SlotJudgement, ...] = field(default_factory=tuple)
    flags: tuple[str, ...] = field(default_factory=tuple)
    note: str = ""

    @property
    def scored(self) -> bool:
        return self.verdict not in UNSCORED_VERDICTS


# Phrases in the model's own reasoning that assert a definite reading. Matched only against
# UNADDRESSED labels: an "entails"/"contradicts" label already agrees with assertive prose, and
# hedged reasoning beside an unaddressed label is perfectly consistent.
#
# **These MUST stay raw string literals edited directly into this file.** Authoring them through
# a shell heredoc turns \b into the BACKSPACE escape (0x08) rather than a regex word boundary:
# the pattern then requires a literal backspace byte, matches nothing, and this guard silently
# never fires. Not hypothetical -- it happened while writing this module, and it is the SECOND
# occurrence in this repo (`docs/decisions_log.md` 2026-08-20, `c6_score_against_inventory.py`,
# where the identical mistake reported 0.000 for every system and read as a dramatic finding).
# Backspace is invisible when printed, so the pattern looks correct on inspection; only
# repr(pattern) reveals it.
_ASSERTS_ENTAIL = re.compile(
    r"\b(?:directly\s+)?entails?\b|\bexplicitly\s+(?:states|lists|says)\b|\bdoes\s+support\b"
    r"|\bwhich\s+supports\s+the\s+claim\b|\bconfirms\s+the\s+claim\b", re.IGNORECASE)
_ASSERTS_CONTRA = re.compile(
    r"\bcontradicts?\b|\bis\s+the\s+opposite\b|\brefutes?\b|\bincompatible\s+with\b",
    re.IGNORECASE)


def _reasoning_disagrees(reasoning: str, label: str) -> bool:
    """True when the model's prose asserts a definite reading its LABEL does not match.

    Per-slot test only. On its own it OVER-FIRES on multi-slot reasoning -- see
    `_reasoning_asserts` and the caller in `judge_sentence`, which is what actually decides."""
    if label != UNADDRESSED or not reasoning:
        return False
    return bool(_ASSERTS_ENTAIL.search(reasoning) or _ASSERTS_CONTRA.search(reasoning))


def _reasoning_asserts(reasoning: str) -> str | None:
    """Which definite reading the prose asserts (ENTAILS / CONTRADICTS), or None."""
    if not reasoning:
        return None
    if _ASSERTS_ENTAIL.search(reasoning):
        return ENTAILS
    if _ASSERTS_CONTRA.search(reasoning):
        return CONTRADICTS
    return None


def _verdict_self_contradicts(reasoning: str, raw_labels: list[str]) -> bool:
    """True only when the prose asserts a reading that NO slot in this verdict carries.

    **This narrowing is a correction, found 2026-08-22 while restoring the flag to the cache
    (item 5) rather than by testing.** The per-slot test matches its phrase against the WHOLE
    reasoning string and was then applied to EVERY unaddressed slot -- so one sentence covering
    several slots at once flagged itself. The real case:

        reasoning: "The sentence mentions 'asparaginase', which ENTAILS the subject, but it
                    does not address CYP3A4 activity, so the object is unaddressed."
        slots:     subject=entails   object=unaddressed

    The prose agrees with both labels exactly. It was flagged because "entails" appears in it
    and `object` is unaddressed. Four of the five flagged judgements in the live run are this
    shape; the guard was reporting its own parsing as the judge's error.

    If some slot already carries the asserted reading, the prose is ACCOUNTED FOR and there is
    no disagreement to report. Only when nothing in the verdict carries it does the model's
    prose genuinely contradict its own labels -- which is the case the guard was built for:

        reasoning: "...which DIRECTLY ENTAILS the claim"     all slots: unaddressed

    Flag-only either way. The guard rewrites an `unaddressed` label to `unaddressed`, so it has
    never changed a verdict and this correction cannot change one either -- deliberately, since
    guessing which side the model 'meant' would invent an answer it did not give."""
    asserted = _reasoning_asserts(reasoning)
    if asserted is None:
        return False
    return asserted not in raw_labels


def apply_citation_guards(verdict: "SentenceVerdict", sentence_text: str,
                          frame: "ClaimFrame | None" = None,
                          participants: tuple = ()) -> "SentenceVerdict":
    """Every citation rule, applied to a judgement's RAW slots. The single implementation used
    both for a fresh judge answer (`judge_sentence`) and for one read back from the cache.

    **Why one function, applied on the way out of the cache.** The cache used to store
    POST-PROCESSED slots, so a cached entry never re-entered `judge_sentence` -- a change to the
    rules silently did not apply on reload, and a run looked unchanged when it should not. Found
    immediately: adding the guard produced byte-identical output because all 229 judgements came
    from cache. Running the same rules at both points keeps a cached run and a fresh run in
    agreement, which is the whole reason the cache is safe to use.

    **Raw slots in, guarded slots out (2026-10-03).** New cache entries store the judge's raw
    answer (`raw_slots`), so loosening or tightening a guard is a free re-run, never a re-billed
    one. Entries cached before that carry only guarded slots; re-applying the rules to them is
    idempotent (a demoted slot is `unaddressed` with no quote), and their stored
    `unusable_citation` is kept because the evidence for it was erased with the quote.

    Order is load-bearing: duplicate spans are found from the RAW set before any guard demotes a
    slot -- otherwise one guard disarms another (`_reused_quotes`).

    `frame` enables the REFERENT check (`_citation_names_referent`) alongside the form checks.
    It is optional so the form rules stay usable without one.

    `participants` are the two drugs the evidence RECORD is about (`RetrievedSentence.drug_1/2`).
    Only the `reuse` relaxation reads them, to refuse a span that names a third drug; without
    them it stays off, which is the conservative default."""
    slots = verdict.raw_slots if verdict.raw_slots is not None else verdict.slots
    dupes = _reused_quotes(slots, frame, verdict.tier, participants)
    kept = []
    demoted: list[tuple[str, str, str]] = []
    unusable = verdict.raw_slots is None and verdict.unusable_citation
    for j in slots:
        if j.judgement not in (ENTAILS, CONTRADICTS):
            kept.append(SlotJudgement(j.slot, UNADDRESSED, "", j.record_id)
                        if verdict.self_contradicted else j)
            continue
        quote = j.quote
        # A citation that is not verbatim in the sentence is a hallucinated citation. Demote
        # rather than discard, so the claim can still be adjudicated on its other slots -- but
        # never let an unquotable judgement license support (plan §5 principle 6).
        if quote and not _is_verbatim(quote, sentence_text) and quote.strip().lower() not in dupes:
            kept.append(SlotJudgement(j.slot, UNADDRESSED, "", j.record_id))
            continue
        # Does the quote name the thing the slot asserts? A drug CLASS standing in for the
        # named drug passes every FORM check there is (see `_citation_names_referent`).
        whole_ok = verdict.record_id.startswith("chembl:") or (
            frame is not None and _whole_profile_sentence_ok(j, quote, sentence_text, frame,
                                                             verdict.tier))
        if (quote.strip().lower() in dupes
                or not _citation_is_usable(quote, sentence_text, whole_ok=whole_ok)
                or (frame is not None and not _citation_names_referent(
                    j.slot, quote, frame, j.judgement, verdict.tier))):
            unusable = True
            kept.append(SlotJudgement(j.slot, UNADDRESSED, "", j.record_id))
            continue
        # v3 (`no_class_list_support`, off in the frozen pipeline): a ";"-separated class list
        # (a profile's MeSH categories) names categories, not an action or a direction.
        from src.adjudication import v3_rules
        if (v3_rules.on("no_class_list_support") and j.judgement == ENTAILS
                and j.slot in ("action", "effect_direction") and _CLASS_LIST.search(quote)):
            unusable = True
            kept.append(SlotJudgement(j.slot, UNADDRESSED, "", j.record_id))
            continue
        # A usable, on-referent quote may still not CONTRADICT what the judge says it does.
        # Contradictions only: these rules can withdraw a negative reading, never add support.
        if j.judgement == CONTRADICTS and frame is not None and _CONTRADICTION_GUARDS:
            reason = _contradiction_guard(quote, frame)
            if reason:
                demoted.append((reason, j.slot, quote))
                kept.append(SlotJudgement(j.slot, UNADDRESSED, "", j.record_id))
                continue
        kept.append(j)
    return SentenceVerdict(
        verdict.record_id, verdict.tier, tuple(kept), verdict.reasoning,
        failed=verdict.failed, note=verdict.note,
        self_contradicted=verdict.self_contradicted, unusable_citation=unusable,
        raw_slots=slots if verdict.raw_slots is not None else None,
        demoted=tuple(demoted),
    )


# The name pipeline.py and older diagnostics import.
enforce_citation_quality = apply_citation_guards


_ELLIPSIS = re.compile(r"\s*(?:\.{3}|…)\s*")


def _is_verbatim(quote: str, sentence: str) -> bool:
    """The quote is in the sentence word for word -- or, if it elides with "..." / "…", every
    piece is, in order.

    **The elided form was added 2026-10-03, after the judge exam.** Newer judges shorten long
    spans with an ellipsis ("norepinephrine and dopamine ... release of these monoamines"); the
    plain substring test rejected every such quote as hallucinated, though each piece is
    verbatim. Pieces must be at least three characters and appear in order, so an ellipsis can
    never stitch a span together from words the sentence does not contain."""
    if quote in sentence:
        return True
    pieces = [p for p in _ELLIPSIS.split(quote.strip()) if p]
    if len(pieces) < 2 or any(len(p) < 3 for p in pieces):
        return False
    pos = 0
    for p in pieces:
        i = sentence.find(p, pos)
        if i < 0:
            return False
        pos = i + len(p)
    return True


def _citation_is_usable(quote: str, sentence: str, whole_ok: bool = False) -> bool:
    """A quote must LOCATE something within the sentence, not restate it.

    `whole_ok` lifts the length ratio for ChEMBL mechanism lines (2026-10-03). The ratio exists
    because a whole-sentence quote from PROSE points at nothing; a ChEMBL line is a single
    curated phrase ("Serotonin 6 (5-HT6) receptor antagonist"), so naming the class IS quoting
    all of it. Measured on the first ChEMBL run: the judge correctly read that line as
    contradicting "Cerlapirdine is a selective serotonin reuptake inhibitor", and the ratio
    discarded the citation. The verbatim, reuse and referent rules all still apply."""
    q, sent = quote.strip(), sentence.strip()
    if len(q) < MIN_QUOTE_CHARS:
        return False
    return whole_ok or len(q) <= MAX_QUOTE_SENTENCE_RATIO * len(sent)


_NAME_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9]{3,}")


# Words that name no particular thing, so they are never chosen as the word a quote must contain.
# Measured 2026-10-03: the longest-token rule demanded "levels" of `cAMP levels`, "protein" of
# `protein kinase A` and "responses" of `allergy responses` -- a quote naming cAMP, the kinase or
# the allergy was rejected for omitting the filler word. Stems, compared through `stem`.
# "receptor" is here because the distinctive word sits beside it ("opioid", "adrenergic"); it is
# still required when it is the ONLY word (`PD-1 receptor`), via the fallback below.
_GENERIC_HEADS = frozenset({"receptor", "response", "level", "protein", "pathway", "property",
                            "activity", "effect", "dynamic", "agent"})


def _names_entity(quote: str, mention: str, allow_paraphrase: bool = False) -> bool:
    """Does `quote` actually NAME the entity `mention` refers to?

    Matched on the mention's LONGEST DISTINCTIVE name token, as a whole word. Longest rather
    than any, because short leading tokens are exactly where a CLASS overlaps a SPECIFIC entity:
    `beta-2 adrenergic receptors` shares "beta" with `beta-2 agonists`, which is a drug class
    and not the protein -- the documented conflation this project already hit once. Matching on
    "adrenergic" rejects it; matching on any token would accept it. "Distinctive" excludes
    `_GENERIC_HEADS` unless nothing else is left.

    Deliberately tolerant in the other direction, because these are all the SAME entity named
    at different lengths and rejecting them would cost real recall:
        "asparaginase treatment"     for `Asparaginase Escherichia coli`  -> accepted
        "pentosan polysulfate sodium" for `Pentosan polysulfate`          -> accepted

    **Plural-insensitive (2026-10-03).** "antagonists" names what "antagonist" names; the
    whole-word match had rejected it, blocking 8 profile claims. Both sides go through the same
    `stem`, so the comparison stays symmetric.

    **Curated synonyms, last.** Only when the word itself is absent, and only if synonyms are
    installed (`use_term_synonyms`): MeSH/HGNC equivalents and narrower concepts, never broader
    ones (`term_synonyms`). They can only accept a quote, never reject one."""
    m = str(mention or "").lower()
    toks = _NAME_TOKEN.findall(m)
    if not toks:
        # Nothing distinctive enough to check against -- do not invent a rejection.
        return True
    distinctive = [t for t in toks if stem(t) not in _GENERIC_HEADS] or toks
    if "salt" in _RELAXATIONS:
        # A salt or ester word names the formulation, not the drug ("Lithium carbonate" is
        # named by "lithium"). Only dropped when something else is left.
        distinctive = [t for t in distinctive if stem(t) not in _SALT_WORDS] or distinctive
    key = stem(max(distinctive, key=len))
    quote_stems = stems_of(quote)
    if key in quote_stems:
        return True
    if (allow_paraphrase and "paraphrase" in _RELAXATIONS
            and _paraphrase_match(quote, str(mention or ""), key, quote_stems)):
        return True
    return _TERM_SYNONYMS is not None and _TERM_SYNONYMS.quote_names(quote, mention)


# Salt and ester words: the formulation, never the active moiety.
_SALT_WORDS = frozenset(stem(w) for w in (
    "carbonate", "bicarbonate", "phosphate", "sulfate", "sulphate", "hydrochloride",
    "hydrobromide", "chloride", "hydroxide", "oxide", "acetate", "citrate", "gluconate", "lactate",
    "fumarate", "succinate", "tartrate", "maleate", "mesylate", "besylate", "tosylate",
    "propionate", "dipropionate", "furoate", "valerate", "butyrate", "palmitate", "stearate",
    "etexilate", "disoproxil", "alafenamide", "mofetil", "monohydrate", "dihydrate"))
_ACRONYM = re.compile(r"\b([A-Z][A-Z0-9]{2,})\b")


def _paraphrase_match(quote: str, mention: str, key: str, quote_stems) -> bool:
    """`paraphrase` relaxation: the key word in a longer or shorter form, or an acronym.

    - The key word and a quote word are the same word at different lengths, the shorter having at
      least 6 letters. A PREFIX either way ("osteoclast" / "osteoclastogenesis", "steroid" /
      "steroidogenesis"); a SUFFIX only when the QUOTE's word is the longer one ("biosynthesis"
      for "synthesis"). A shorter suffix is usually a BROADER term -- measured on Phase D (post
      hoc): "cholinesterase" for "acetylcholinesterase", "glycemic" for "hypoglycemic",
      "adrenergic" for "noradrenergic" -- and narrower may satisfy broader, never the reverse
      (the `term_synonyms` rule). Never a mere shared fragment.
    - An all-capitals acronym of 3+ characters in the mention appears in the quote as a whole
      word, optionally plural ("MMP" / "MMPs", "RANKL").
    Only the KEY word is compared, so a claim is never matched on an incidental shared word.
    Called only for ENTAILING OBJECT quotes that are not a pair drug (`_citation_names_referent`).
    Linsitinib (P094-D:8) went INSUFFICIENT -> CONFLICTING on Phase D through it, correctly: the
    new object quote "[redacted receptor-inhibitor example]" entails
    the IGF-1R half of the claim, and a contradicting reading the judge had already given
    ("selectively inhibits IGF-1R") now meets it. Unscored either way."""
    for w in quote_stems:
        short, long_ = sorted((w, key), key=len)
        if len(short) < 6:
            continue
        if long_.startswith(short) or (w == long_ and long_.endswith(short)):
            return True
    # EVERY acronym of the mention, not any: "IGF-1 receptor and insulin receptor substrate 1
    # (IRS1) inhibitor" was matched on "IGF" alone (Phase D P094-G:5, post hoc), leaving the false
    # IRS1 half unchecked.
    acronyms = _ACRONYM.findall(mention)
    return bool(acronyms) and all(re.search(r"\b" + re.escape(a) + r"s?\b", quote) for a in acronyms)


def _mechanism_drug_mention(frame: ClaimFrame) -> str | None:
    """The DRUG endpoint of a drug-enzyme/transporter claim: the side that did not resolve to a
    target. None when neither or both sides did, i.e. when there is no single drug to name."""
    if frame.object_target is not None and frame.subject_target is None:
        return frame.subject_mention
    if frame.subject_target is not None and frame.object_target is None:
        return frame.object_text
    return None


def _citation_names_referent(slot: str, quote: str, frame: ClaimFrame,
                             judgement: str | None = None, tier: str | None = None) -> bool:
    """True if this slot's quote names the thing the slot asserts.

    **The gap this closes: the existing guards check a citation's FORM, never its REFERENT.**
    A quote had to be verbatim, shorter than the sentence, and not reused across slots -- all
    of which `"hepatically metabolized beta-blockers"` satisfies while standing in for the drug
    `Penbutolol`. A drug CLASS was accepted as evidence about a specific drug, which is the
    same substitution as the beta-2-agonist/beta-2-receptor conflation.

    **Only `subject` and `object` are checked for what they express, and that restriction is
    deliberate.** Deciding whether a phrase expresses the claimed ACTION rather than its opposite
    is a language judgement -- it is the entire reason a model is in this pipeline at all, and a
    keyword rule for it would misfire on exactly the paraphrases the judge exists to read. Entity
    identity is different in kind: it is decidable from a name.

    **One entity check on the action, added 2026-10-03: a CONTRADICTING action quote on a
    drug-enzyme claim must name the claim's own drug.** That asks WHOSE action the quote
    describes, not what the action is. The judge's oldest systematic error is reading a THIRD
    drug's action as the claim drug's: for `Penbutolol | is metabolized by | CYP2D6` it cited
    "competitive inhibition of CYP450 2D6 activity by ritonavir" as contradicting the claim
    (EVAL-10:3), and for Carvedilol "alpelisib-mediated induction of CYP450 2C9" (EVAL-30:4).
    Both surfaced as CONFLICTING. The prompt rule and the switch to gpt-4o fixed the cases they
    were tested on (2026-08-22) but not these two. Contradictions only, so no support is ever
    withdrawn by it, and the profile tier is exempt (a profile is about its own drug by key).

    Enzyme and transporter endpoints go through `normalisation.resolve()` rather than string
    matching, so `CYP450 3A4` correctly evidences a claim about `CYP3A4` while `CYP2C19` does
    not -- the paralog rule already enforced everywhere else in this package."""
    if slot == "action":
        if judgement == CONTRADICTS and tier != TIER_E5_DRUG_PROFILE:
            drug = _mechanism_drug_mention(frame)
            if drug is not None:
                return _names_entity(quote, drug)
        return True
    if slot not in ("subject", "object"):
        return True
    # **A contradicting OBJECT quote on a drug's own profile names the OTHER property, by
    # definition** -- "Epirizole is an SSRI" is contradicted by "nonsteroidal anti-inflammatory
    # drug", which cannot contain "serotonin". Applying the name check here demoted every such
    # quote to `unaddressed`, so the profile tier could never raise
    # FLAG_CONFLICTS_WITH_CURATED_PROFILE at all (caught by
    # `test_a_profile_mismatch_is_flagged_and_never_contradicted`, 2026-10-02). On E5 the
    # referent question -- "is this sentence about the claim's drug?" -- is already answered by
    # the record key, and the outcome is an unscored flag. Entailing quotes, and every other
    # tier, keep the full check.
    if tier == TIER_E5_DRUG_PROFILE and judgement == CONTRADICTS and slot == "object":
        return True
    mention = frame.subject_mention if slot == "subject" else frame.object_text
    target = frame.subject_target if slot == "subject" else frame.object_target

    if target is not None:
        quoted = resolve(quote)
        if quoted is None:
            return False
        # A FAMILY-level claim may be evidenced by a statement about a member; a SPECIFIC claim
        # is never evidenced by a family-level one (`normalisation.family_contains`).
        return same_target(quoted, target) or family_contains(target, quoted)

    # Paraphrase matching ("biosynthesis" for "synthesis") is for what a claim says ABOUT a drug
    # -- an object naming an effect, process or target -- never for a drug's NAME, where a
    # shared stem is a different drug ("Ifosfamidex" is not "Ifosfamide"). Entailing quotes
    # only, like every relaxation: a contradiction is the costliest error, so no loosened match
    # may create one. (Profile contradictions skip the name check anyway, above.)
    names_pair_drug = any(_names_drug(str(mention), d) for d in (frame.drug_a, frame.drug_b)
                          if isinstance(d, str) and d.strip())
    if _names_entity(quote, mention, allow_paraphrase=(slot == "object" and not names_pair_drug
                                                       and judgement == ENTAILS)):
        return True
    return _pair_record_class_names(slot, quote, frame, judgement, tier, mention)


def _pair_record_class_names(slot, quote, frame, judgement, tier, mention) -> bool:
    """`pairclass` relaxation: on a pair's OWN record, a drug CLASS can only mean a pair drug.

    DDInter writes its pair records in class words -- the fosphenytoin + felodipine record says
    "CYP450 enzyme induction by the anticonvulsants" and "Loss of antihypertensive efficacy" and
    never names either drug (44% of S1 pair-record sentences name neither). The referent rule
    rightly refuses a class for a drug on a GENERIC sentence; on the pair's own record the class
    word refers to one of the two pair drugs. Accepted only when ALL hold:
      - the tier is a pair record (E1 DDInter, E1b FDA label) and the judgement is ENTAILS;
      - the slot's mention is one of the pair's drugs;
      - the quote names a class listed in THAT drug's profile, and not in the other drug's
        (`drug_classes.DrugClasses`); a class both drugs share cannot say which one is meant."""
    if ("pairclass" not in _RELAXATIONS or _DRUG_CLASSES is None or judgement != ENTAILS
            or tier not in (TIER_E1_PAIR, TIER_E1B_LABEL) or slot not in ("subject", "object")):
        return False
    a, b = str(frame.drug_a), str(frame.drug_b)
    if _names_drug(str(mention), a) and not _names_drug(str(mention), b):
        drug, other = a, b
    elif _names_drug(str(mention), b) and not _names_drug(str(mention), a):
        drug, other = b, a
    else:
        return False
    return _DRUG_CLASSES.quote_names_class(quote, drug, other)


# --- contradiction guards (2026-10-04) -----------------------------------------------------
# Deterministic checks on a quote the judge labelled CONTRADICTS. They can only withdraw a
# negative reading. Each is narrow by design: it fires only on the specific shape of over-reading
# it names, and keeps the contradiction whenever the quote could genuinely refute the claim.
#
# **These MUST stay raw string literals edited directly into this file** (see `_ASSERTS_ENTAIL`).

_NEG_WORD = re.compile(r"\b(?:not|no|nor|neither|without|lacks?|lacking|unlikely)\b|n't\b", re.I)
_ROLE_PATTERNS = {
    "inhibitor": re.compile(r"\binhibit\w*", re.I),
    "inducer": re.compile(r"\binduc(?:e|es|ed|ing|er|ers|tion)\b", re.I),
    "substrate": re.compile(r"\bsubstrates?\b|\bmetaboli[sz]\w*|\bbiotransform\w*|\bglucuronid\w*"
                            r"|\bexcreted\b|\beliminated\b|\bclearance\b|\bcleared\b", re.I),
}
_STRENGTH = re.compile(r"\b(weak|mild|moderate|strong|potent)\w*", re.I)
_ROLE_OF_CLAIM_ACTION = {"inhibits": "inhibitor", "induces": "inducer",
                         "metabolised_by": "substrate", "substrate_of": "substrate",
                         "transported_by": "substrate", "metabolises": "substrate",
                         "transports": "substrate"}
# Exposure direction of the AFFECTED drug implied by a claim's relation. Clearance-type objects
# come first because they invert it: more metabolism means LESS drug.
_MORE_CLEARANCE = re.compile(r"\b(?:increas|enhanc|accelerat|promot|rais)\w*\s+(?:\S+\s+){0,3}?"
                             r"(?:metabolism|clearance|elimination|excretion|secretion|breakdown)",
                             re.I)
_LESS_CLEARANCE = re.compile(r"\b(?:decreas|reduc|inhibit|impair|slow|lower|diminish)\w*\s+"
                             r"(?:\S+\s+){0,3}?(?:metabolism|clearance|elimination|excretion|"
                             r"secretion|breakdown)", re.I)
_UP_WORD = re.compile(r"\b(?:increas|elevat|rais|boost|higher|greater)\w*", re.I)
_DOWN_WORD = re.compile(r"\b(?:decreas|reduc|lower|diminish|attenuat)\w*", re.I)
_CLEARANCE_WORD = re.compile(r"\b(?:metabolism|clearance|elimination|excretion|secretion|"
                             r"metaboli[sz]\w*)\b", re.I)
_NO_CHANGE = re.compile(r"\bno\s+(?:\S+\s+){0,3}?(?:difference|change|effect|alteration|influence)"
                        r"|\bnot\s+(?:\S+\s+){0,2}?(?:alter|affect|change|influence|modif)\w*"
                        r"|\bunchanged\b|\bunaffected\b", re.I)
_EXPOSURE_WORD = re.compile(r"\b(?:levels?|concentrations?|exposure|auc|cmax|plasma|serum|"
                            r"pharmacokinetics?|clearance|bioavailability)\b", re.I)
_PASSIVE_EFFECT = re.compile(r"\b(?:increased|decreased|raised|lowered|reduced|elevated)\s+by\b",
                             re.I)


def _negated_at(text: str, start: int, window: int = 4) -> bool:
    """A negation word among the `window` words before position `start`."""
    return bool(_NEG_WORD.search(" ".join(text[:start].split()[-window:])))


_PLURAL_ROLE = re.compile(r"\b(inhibitors|inducers)\b", re.I)
_LIST_INTRO = re.compile(r"^[^.;]{0,60}?(?:\bsuch\s+as\b|\be\.g\.|\bincluding\b|\blike\b)", re.I)
_DISPOSITION_OF = re.compile(r"\b(?:metabolism|clearance|elimination|excretion)\s+of\s+(?:the\s+)?"
                             r"([A-Za-z][\w-]*)", re.I)
_ACTS_ON_DISPOSITION = re.compile(r"\b((?:inhibit|induc)\w*(?:\s+\S+){0,4}?)\s+"
                                  r"(?:metabolism|clearance|elimination)\b", re.I)
# "medications that undergo metabolism by CYP450 3A4", "drugs that are primarily metabolized by"
# (v3 `other_drug_disposition`): the clause describes OTHER drugs' disposition.
_OTHER_DRUGS_DISPOSITION = re.compile(
    r"\b(?:medications|drugs|agents|substrates|compounds)\s+(?:that|which)\s+(?:are|undergo|is)\s+"
    r"[^.;]{0,40}?(?:metaboli\w*|substrates?|cleared|transported)\b[^.;,]{0,40}", re.I)
_CLASS_LIST = re.compile(r";[^;]*;")


def _roles_in(quote: str, drug: str | None = None) -> tuple[set, set]:
    """(roles stated affirmatively, roles stated under negation) in a quote.

    With the claim's `drug`, two role words that belong to OTHER drugs are re-read (2026-10-22,
    found when R1 brought each drug's own E2 sentences forward on Phase D, post hoc):
    - a plural "inhibitors"/"inducers" names a class of OTHER drugs unless the claim's drug is
      listed among them ("inhibitors of CYP450 1A2 such as ciprofloxacin"); "ponatinib in
      combination with potent CYP450 3A4 inducers" makes ponatinib the drug AFFECTED -- substrate
      evidence -- and had been read as ponatinib being an inducer, the opposite of the claimed
      inhibitor, keeping a false contradiction;
    - "metabolism of X" is X's disposition: in "ciprofloxacin inhibition of theophylline
      metabolism" it is theophylline's, and had been read as ciprofloxacin being a substrate."""
    q = quote
    if drug:
        q = _DISPOSITION_OF.sub(lambda m: m.group(0) if _names_drug(m.group(1), drug) else "", q)
        # v3 (`other_drug_disposition`, off in the frozen pipeline): "... used concomitantly with
        # medications that undergo metabolism by CYP450 3A4" is other drugs' metabolism, not X's
        # (set B: boceprevir, mirabegron contradicted on such sentences).
        from src.adjudication import v3_rules
        if v3_rules.on("other_drug_disposition"):
            q = _OTHER_DRUGS_DISPOSITION.sub(
                lambda m: m.group(0) if _names_drug(m.group(0), drug) else "", q)
        # "inhibition of theophylline metabolism": the metabolism is what the drug acts ON, so it
        # reads as the inhibitor. "cobicistat inhibition of RIFABUTIN metabolism" is the claim
        # drug's own metabolism being acted on by another drug, so it reads as the substrate.
        q = _ACTS_ON_DISPOSITION.sub(
            lambda m: "metabolism" if _names_drug(m.group(1), drug) else m.group(1), q)

        def plural(m):
            listed = _LIST_INTRO.match(q[m.end():])
            # The list runs to the end of the clause: "(e.g., azole antifungals, ..., ritonavir)".
            tail = re.split(r"[.;]", q[m.end() + listed.end():], maxsplit=1)[0] if listed else ""
            if listed and _names_drug(tail, drug):
                return m.group(0)
            # "mefenamic acid and other inhibitors of UGT1A9" (Phase D P071-G:6) names it too.
            before = q[:m.start()]
            joined = re.search(r"([^.;,]{0,60}?)\b(?:and|or|among|like)\s+other\s+(?:\S+\s+){0,3}$",
                               before)
            if joined and _names_drug(joined.group(1), drug):
                return m.group(0)
            # v2 (`role_copula`): "cobicistat and ritonavir ARE potent inhibitors of CYP450 3A4"
            # names them too -- caught on the negation exam (NC10, NC11), where the check refused
            # two correct contradictions because the drug stood before a plural role noun.
            from src.adjudication import v2_rules
            if v2_rules.on("role_copula"):
                cop = re.search(r"([^.;]{0,160}?)\b(?:are|were|is|was)\s+(?:\S+\s+){0,2}$", before)
                if cop and _names_drug(cop.group(1), drug):
                    return m.group(0)
            return "substrates"  # the claim's drug is the one these act ON
        q = _PLURAL_ROLE.sub(plural, q)
    pos, neg = set(), set()
    for role, pat in _ROLE_PATTERNS.items():
        for m in pat.finditer(q):
            (neg if _negated_at(q, m.start()) else pos).add(role)
    return pos, neg


def _claimed_role(frame: ClaimFrame) -> str | None:
    """The enzyme/transporter ROLE a claim asserts for its drug, or None. Only claims that name
    an enzyme or transporter (what `normalisation.resolve` recognises) have a role here."""
    if not (frame.subject_target or frame.object_target or resolve(frame.object_text or "")
            or resolve(frame.relation_text or "")):
        return None
    role = _ROLE_OF_CLAIM_ACTION.get(frame.action)
    if role:
        return role
    rel = str(frame.relation_text or "")
    if re.search(r"\binduc", rel, re.I):
        return "inducer"
    if re.search(r"\binhibit", rel, re.I):
        return "inhibitor"
    if re.search(r"metaboli[sz]|substrate|\bcleared\b|transported", rel, re.I):
        return "substrate"
    return None


def _exposure_direction(frame: ClaimFrame) -> str | None:
    """'up' / 'down' for the exposure of the drug a claim says is AFFECTED, or None."""
    rel = str(frame.relation_text or "")
    if _MORE_CLEARANCE.search(rel):
        return "down"
    if _LESS_CLEARANCE.search(rel):
        return "up"
    if re.search(r"\binduc", rel, re.I):
        return "down"
    up, down = bool(_UP_WORD.search(rel)), bool(_DOWN_WORD.search(rel))
    if up != down:
        return "up" if up else "down"
    return None


def _names_drug(quote: str, name: str) -> bool:
    """A quote names a drug by its name, or by a word beginning with the name's first word
    (`trandolapril` in "trandolaprilat"), or through the referent check's own matcher."""
    first = (str(name or "").lower().split() or [""])[0]
    if len(first) >= 5 and re.search(r"\b" + re.escape(first), quote, re.I):
        return True
    return _names_entity(quote, name)


def _affected_and_acting(frame: ClaimFrame) -> tuple[str, str] | None:
    """(affected drug, acting drug) of a pair claim -- the subject acts on the other pair drug,
    unless the relation is passive ("... is increased by ...")."""
    a, b, subj = str(frame.drug_a), str(frame.drug_b), str(frame.subject_mention)
    in_a, in_b = _names_drug(subj, a), _names_drug(subj, b)
    if in_a == in_b:
        return None
    acting, affected = (a, b) if in_a else (b, a)
    if _PASSIVE_EFFECT.search(str(frame.relation_text or "")):
        acting, affected = affected, acting
    return affected, acting


def _contradiction_guard(quote: str, frame: ClaimFrame) -> str | None:
    """The guard flag that withdraws this contradicting quote, or None to keep it.

    1. ROLE (enzyme/transporter claims). A quote refutes a claimed role only by NEGATING it ("is
       not known to inhibit"), by stating the OPPOSITE role (inhibitor vs inducer), by a
       different STRENGTH of the same role ("weak" vs "potent"), or -- for a substrate claim -- by
       describing the drug's own disposition ("primarily metabolized by CYP3A4"). A quote that
       only shows a different, compatible role (inhibitor evidence against a substrate claim, or
       the reverse) cannot refute it: a drug can be both.
    2. DIRECTION (claims that the affected drug's exposure rises or falls). A quote whose only
       directional content denies the OPPOSITE change ("did not increase exposure" against
       "lowers exposure") cannot refute it. "No difference" and an affirmed opposite still do.
       Quotes about clearance are left alone: they invert direction, and the judge reads those.
    3. REFERENT (the same claims). A quote stating an exposure change must name the AFFECTED
       drug; one that names only the acting drug is about the acting drug's own levels."""
    role = _claimed_role(frame)
    if role:
        pos, neg = _roles_in(quote, _mechanism_drug_mention(frame) or frame.subject_mention)
        # v3 (`role_needs_role`, off in the frozen pipeline): a quote stating no role at all of the
        # claim's drug cannot refute a claimed role.
        from src.adjudication import v3_rules
        if v3_rules.on("role_needs_role") and not pos and not neg:
            return FLAG_CONTRADICTION_ROLE_NOT_EXCLUSIVE
        if role not in neg and pos:
            if role == "substrate":
                if "substrate" not in pos:
                    return FLAG_CONTRADICTION_ROLE_NOT_EXCLUSIVE
            else:
                opposite = "inducer" if role == "inhibitor" else "inhibitor"
                if opposite not in pos:
                    if role not in pos:
                        return FLAG_CONTRADICTION_ROLE_NOT_EXCLUSIVE
                    qs = {m.lower()[:4] for m in _STRENGTH.findall(quote)}
                    cs = {m.lower()[:4] for m in _STRENGTH.findall(str(frame.relation_text))}
                    if not (qs and cs and qs != cs):
                        return FLAG_CONTRADICTION_ROLE_NOT_EXCLUSIVE

    direction = _exposure_direction(frame)
    if direction is None:
        return None
    if not _NO_CHANGE.search(quote) and not _CLEARANCE_WORD.search(quote):
        said = [("up", _negated_at(quote, m.start())) for m in _UP_WORD.finditer(quote)]
        said += [("down", _negated_at(quote, m.start())) for m in _DOWN_WORD.finditer(quote)]
        opposite = "down" if direction == "up" else "up"
        if said and all(neg and d == opposite for d, neg in said):
            return FLAG_CONTRADICTION_DIRECTION_NOT_OPPOSED

    # Only for claims that name the affected drug themselves -- a single-drug claim with a
    # direction ("Mitotane | reduces | cortisol levels") has no affected PAIR drug.
    roles = _affected_and_acting(frame)
    if roles and _EXPOSURE_WORD.search(quote):
        affected, acting = roles
        claim_tail = f"{frame.relation_text} {frame.object_text}"
        if (_names_drug(claim_tail, affected) and not _names_drug(quote, affected)
                and _names_drug(quote, acting)):
            return FLAG_CONTRADICTION_NAMES_OTHER_DRUG
    return None


def _identity_only(frame: ClaimFrame, entailed_slots, tier: str | None) -> bool:
    """True when every slot the evidence confirmed only NAMES one of the pair's drugs.

    A confirmed subject or object that is a pair drug establishes WHICH drug the sentence is
    about -- not anything the claim says about it. "Sorafenib | may affect | OATP1B1" against a
    label sentence quoted only for "sorafenib" confirms the name and nothing else, yet scored
    PARTIALLY_SUPPORTED (0.5). Action and direction slots are always content, and so is a
    subject or object naming anything other than a pair drug (an enzyme, a target, an effect).

    **One exception, kept deliberately:** a pair-level claim ("A affects B") against a PAIR record
    (DDInter or FDA label for exactly this pair) with BOTH drugs confirmed. That record documents
    an interaction between the two, which is what a pair claim asserts -- the same reasoning that
    exempts pair claims from the action cap (`_needs_action`)."""
    slots = set(entailed_slots)
    if not slots or slots - {"subject", "object"}:
        return False
    mention = {"subject": frame.subject_mention, "object": frame.object_text}
    drugs = [d for d in (frame.drug_a, frame.drug_b) if isinstance(d, str) and d.strip()]
    if not all(any(_names_drug(str(mention[s]), d) for d in drugs) for s in slots):
        return False  # a confirmed slot names something other than a pair drug: real content
    # Not for a NEGATED pair claim: a record documenting an interaction is no support for "A does
    # not affect B" (Phase D P015-D:5, post hoc: "Calcium phosphate does not inhibit or induce the
    # metabolism of Nifedipine" earned 0.5 on both names confirmed).
    if (slots == {"subject", "object"} and tier in (TIER_E1_PAIR, TIER_E1B_LABEL)
            and frame.assertion_kind in (KIND_PAIR_INTERACTION, KIND_EXPOSURE_CHANGE)
            and frame.polarity != POLARITY_NEGATED):
        return False
    return True


def _is_pair_drug_slot(slot: str, frame: ClaimFrame) -> bool:
    """Does this subject/object slot's mention name one of the pair's drugs? (as in `_identity_only`)"""
    mention = frame.subject_mention if slot == "subject" else frame.object_text
    return any(_names_drug(str(mention), d) for d in (frame.drug_a, frame.drug_b)
               if isinstance(d, str) and d.strip())


# Word stems that express each claimed action (`reuse` and `whole` relaxations). A span "carries"
# the action slot only if it contains one of these for the CLAIMED action.
_ACTION_STEMS = {
    "inhibits": ("inhibit", "suppress", "inactivat"),
    "induces": ("induc", "upregulat"),
    "activates": ("activat", "agonis", "stimulat"),
    "blocks": ("block", "antagonis"),
    "metabolised_by": ("metaboli", "substrate", "biotransform", "hydroxylat", "glucuronid"),
    "substrate_of": ("substrate", "metaboli", "transport"),
    "metabolises": ("metaboli", "catalys", "catalyz"),
    "transported_by": ("transport", "efflux", "substrate"),
    "transports": ("transport", "efflux"),
    "binds": ("bind",),
    "targets": ("target", "directed against", "bind", "inhibit", "antagonis", "agonis", "block"),
}


def _carries_action(quote: str, frame: ClaimFrame) -> bool:
    stems = _ACTION_STEMS.get(frame.action, ())
    q = quote.lower()
    return any(s in q for s in stems)


def _span_carries_slot(slot: str, quote: str, frame: ClaimFrame, tier) -> bool:
    """Does this one span independently evidence `slot`? (the `reuse` relaxation)"""
    if slot in ("subject", "object"):
        return _citation_names_referent(slot, quote, frame, ENTAILS, tier)
    if slot == "action":
        return _carries_action(quote, frame)
    if slot == "effect_direction":
        from src.adjudication.claim_frame import _DIRECTION_PATTERNS, _first_match
        direction, _ = _first_match(quote, _DIRECTION_PATTERNS, "effect_direction")
        return direction is not None and direction == frame.effect_direction
    return False


def _names_third_drug(quote: str, frame: ClaimFrame, participants) -> bool:
    """Does the span name a drug of the evidence record that is NOT one of the claim's own drugs?
    ("fluvoxamine inhibition of ropivacaine metabolism" is fluvoxamine's action.) Unknown
    participants count as a third drug, so the relaxation stays off without them."""
    known = [p for p in (participants or ()) if isinstance(p, str) and p.strip()]
    if not known:
        # Blank or missing record drugs (constructed test sentences) are UNKNOWN, not "none":
        # caught on the judge exam's third-drug trap, where the check had passed on blanks.
        return True
    own = [str(frame.subject_mention), str(frame.object_text), str(frame.drug_a), str(frame.drug_b)]
    for p in known:
        if any(_names_drug(o, p) or _names_drug(p, o) for o in own):
            continue
        if _names_drug(quote, p):
            return True
    return False


def _whole_profile_sentence_ok(j, quote: str, sentence: str, frame: ClaimFrame, tier) -> bool:
    """`whole` relaxation: on a SHORT drug-profile sentence (<= 25 words) the whole sentence may be
    the OBJECT's quote, if it names the object's entity. "Pegaptanib is a polynucleotide aptamer."
    is a single fact; there is no shorter span to point at. Entailing quotes only, and never on
    pair or candidate sentences, where whole-sentence quotes are the 'points at nothing' failure
    the length rule exists for.

    **Object only.** The first version also let a whole sentence stand for the ACTION when it
    contained the action's word, and on Phase D (post hoc) all 4 resulting partials were wrong:
    "Delafloxacin inhibits the activity of bacterial DNA topoisomerase IV ..." stood for
    "Delafloxacin | ... via inhibition of | hERG potassium channel" -- the right verb about the
    wrong target. A whole sentence names no particular action span, so it cannot be one."""
    if ("whole" not in _RELAXATIONS or tier != TIER_E5_DRUG_PROFILE or j.judgement != ENTAILS
            or len(sentence.split()) > 25):
        return False
    if j.slot == "object":
        return _citation_names_referent("object", quote, frame, ENTAILS, tier)
    return False


def _reused_quotes(raw_slots, frame: ClaimFrame | None = None, tier: str | None = None,
                   participants: tuple = ()) -> set:
    """Spans cited for more than one slot, computed from the RAW judgement set.

    **Must be computed BEFORE any other guard demotes a slot, and that ordering is a fix, not a
    detail.** Running it afterwards lets one guard silently disarm another: on
    `Formoterol | exerts its effects primarily through activation of | beta-2 adrenergic
    receptors`, all three slots quoted "beta-2 agonists". The referent check rejects the subject
    and object (a drug CLASS, not the drug and not the protein) -- and that alone removed those
    two quotes from the duplicate pool, so the ACTION slot's identical quote was no longer a
    reuse and survived as support. Removing bad citations UNMASKED a citation already judged to
    be about the wrong entity, turning the component's most-documented failure into a 0.5.

    The same interaction promoted `Tamsulosin | ... | CYP2D6` from PARTIALLY_SUPPORTED to
    CONTRADICTED by unmasking a suppressed contradicting quote -- a FALSE contradiction, the
    most expensive error this component can make.

    Reuse is evidence about the quote itself: if one span was cited for three different slots,
    it is not specific evidence for any of them, and that stays true however the other guards
    rule.

    **One exemption, 2026-10-03: an E5 target claim's action and object may share a span.**
    For `Ustekinumab | targets | interleukin-12` the profile reads "directed against
    interleukin-12", and that one phrase genuinely carries both the action ("directed against")
    and the target -- there is no shorter quote for either. Rejecting it left true target claims
    unsupported. Scoped narrowly: profile tier, drug_target claims, exactly the {action, object}
    pair, and the object quote must still pass the referent check. A span shared with any other
    slot, on any other tier or claim kind, is still a reuse."""
    by_quote: dict[str, list] = {}
    for j in raw_slots:
        if j.judgement in (ENTAILS, CONTRADICTS) and j.quote.strip():
            by_quote.setdefault(j.quote.strip().lower(), []).append(getattr(j, "slot", None))
    one_span_ok = (tier == TIER_E5_DRUG_PROFILE and frame is not None
                   and frame.assertion_kind == KIND_DRUG_TARGET)
    judgements: dict[str, set] = {}
    for j in raw_slots:
        if j.judgement in (ENTAILS, CONTRADICTS) and j.quote.strip():
            judgements.setdefault(j.quote.strip().lower(), set()).add(j.judgement)
    raw_text = {j.quote.strip().lower(): j.quote for j in raw_slots if j.quote.strip()}

    def complete_span(q, slots) -> bool:
        """`reuse` relaxation (2026-10-22): a span cited for several slots is NOT a reuse when it
        independently evidences EVERY one of them and names no third drug -- "rifabutin
        induction of etravirine metabolism via CYP450 3A4" vs "moderate inhibitors of CYP450 1A2
        such as ciprofloxacin". The Formoterol "beta-2 agonists" span still fails: it names
        neither the drug nor the receptor. Entailing spans only."""
        if "reuse" not in _RELAXATIONS or frame is None or judgements.get(q) != {ENTAILS}:
            return False
        text = raw_text[q]
        # A span naming an enzyme or transporter must name the CLAIM's one. Caught on the slice
        # (EVAL-16:4): "weak inhibitors that also inhibit CYP450 2D6 (e.g., abiraterone" passed
        # as subject + action for "Abiraterone | may inhibit | CYP3A4", the object then came from
        # another span, and the claim was SUPPORTED on evidence about CYP2D6.
        named = resolve(text)
        claimed = frame.object_target or frame.subject_target
        if named is not None and (claimed is None or not (same_target(named, claimed)
                                                          or family_contains(claimed, named))):
            return False
        # A span standing for the ACTION must name the claim's own drug as the actor. Caught on
        # the judge exam: "inhibition of CYP450 2D6 hepatic metabolism" carried the action and
        # object for the broken "Carvedilol | inhibits | CYP2D6" -- in the sentence the
        # inhibitor is a third drug and carvedilol the substrate, but the span does not say who.
        drug = _mechanism_drug_mention(frame) or frame.subject_mention
        if "action" in slots and not _names_entity(text, str(drug)):
            return False
        # A span standing only for the two drug NAMES says nothing beyond which drugs the sentence
        # is about. Caught on Phase D (post hoc): "Orlistat may reduce propafenone exposure."
        # served as subject + object for "Orlistat | does not have a direct pharmacokinetic
        # interaction with | Propafenone" and for "... may have a potential pharmacodynamic
        # interaction with ...", and both became SUPPORTED. Exempt only if the span also carries
        # some content slot (the action, the direction, or an object that is not a pair drug).
        if all(s in ("subject", "object") and _is_pair_drug_slot(s, frame) for s in slots):
            return False
        return (all(_span_carries_slot(s, text, frame, tier) for s in set(slots))
                and not _names_third_drug(text, frame, participants))

    return {q for q, slots in by_quote.items()
            if len(slots) > 1 and not (one_span_ok and sorted(slots) == ["action", "object"])
            and not complete_span(q, slots)}


def _needs_action(frame: ClaimFrame) -> bool:
    """True for claims whose entire content IS the relationship they name.

    `Ifosfamide is activated by CYP2B6` says nothing at all if you drop the action.
    `Drug A interacts with Drug B` still says something -- the co-administration consequence IS
    the proposition, and a curated pair record settles it directly. So PAIR-LEVEL claims are
    exempt and everything else is capped.

    **Widened 2026-08-22 from "one endpoint is a recognised enzyme/transporter", which was too
    narrow and let the defect through.** `Pentosan polysulfate | may have overlapping pathways
    related to | hemostasis` scored a full 1.0 with `action=unknown`: "hemostasis" is a
    biological process, not a target `normalisation.resolve()` knows, so the cap never fired and
    "supported" meant no more than "both entities appear in one sentence". The claim gestures at
    a mechanism ("pathways") and names none -- exactly what the cap exists to catch.

    **This replaces a gate rule that was tried first and measured worse.** Rejecting such claims
    outright at the gate cost 6 real adjudications, because an unresolved action then became a
    HARD exclusion rather than a soft downgrade -- and frame extraction resolves an action on
    only ~56% of claims that need one (`docs/PROBLEMS.md` Component 2 v2 Problem 3). Six claims
    with genuine DDInter evidence were discarded over two regex gaps ("reduction" as a noun,
    "blockade" as a bare noun), including `Triprolidine | leads to a reduction in |
    inflammation responses`, which had been correctly adjudicated at 0.5.

    Capping instead of gating is the structural version of the same rule: it does not depend on
    a pattern firing, so a regex gap costs precision in the verdict rather than the claim.

    **Single-drug class, effect and elimination claims are exempt (2026-10-02).** Their whole
    content is the object -- the class, the effect, the route -- so entailing the object IS
    checking the relationship. The cap exists to stop "supported" meaning "both entities appear
    in one sentence"; for "Prifinium | is | an anticholinergic agent" there is no second entity
    to co-occur with, only the class itself to establish."""
    return frame.assertion_kind not in (KIND_PAIR_INTERACTION, *_OBJECT_CARRIES_CLAIM)


def _slot_values(frame: ClaimFrame, tier: str | None = None) -> dict[str, str]:
    """The concrete assertion each material slot makes, as the judge will see it.

    For an E5 profile sentence the DRUG slot (the subject) is not asked: the record is that
    drug's own profile, so its identity is established by the record key -- the same way a
    DDInter pair record licenses a pair claim by the pair it is keyed on. Asking the judge to
    quote the name would reject the many profile sentences that never repeat it."""
    vals = {"subject": frame.subject_mention, "object": frame.object_text}
    if tier == TIER_E5_DRUG_PROFILE:
        del vals["subject"]
    if frame.action != ACTION_UNKNOWN:
        action = frame.action
        # Present a converse claim in its passive form: evidence is overwhelmingly written
        # that way, and asking about "metabolises" invites the judge to hunt the wrong voice.
        vals["action"] = CONVERSE_OF.get(action, action).replace("_", " ")
    if frame.effect_direction != DIR_UNKNOWN:
        vals["effect_direction"] = frame.effect_direction
    return vals


def evidence_source(sentence: RetrievedSentence) -> dict:
    """How a sentence's source is described to a judge (shared by the per-sentence judge and the
    decomposed single-call judge, so both see identical source information)."""
    if sentence.tier == TIER_E5_DRUG_PROFILE and sentence.record_id.startswith("chembl:"):
        # The ChEMBL gap-fill rows of the profile store (`drug_property_store._chembl_gap_fill`):
        # same tier and prompt, honest source name.
        return {"source": "ChEMBL curated drug mechanism", "mechanism_of": sentence.drug_1}
    if sentence.tier == TIER_E5_DRUG_PROFILE:
        return {"source": "PrimeKG drug profile (DrugBank-derived)",
                "profile_of": sentence.drug_1, "field": sentence.section}
    if sentence.tier == TIER_E1B_LABEL:
        # The same system prompt as DDInter -- it speaks of "curated evidence" generically -- so
        # no cached DDInter judgement is invalidated. Only the source description differs; the
        # dataset's own interaction label is NOT shown (it is wrong on some rows).
        return {"source": "FDA drug label (DailyMed), drug interactions section",
                "record_drugs": [sentence.drug_1, sentence.drug_2], "section": sentence.section}
    return {"source": "DDInter", "record_drugs": [sentence.drug_1, sentence.drug_2],
            "section": sentence.section, "severity": sentence.severity}


def judge_sentence(frame: ClaimFrame, sentence: RetrievedSentence,
                   call_fn=None) -> SentenceVerdict:
    """Adjudicate ONE sentence against ONE claim's slots.

    The judge sees only the frame's slots, the original claim text, this single sentence and
    its source metadata -- never the graph, never a score, never other candidate sentences.
    Restricting the context is what keeps the answer checkable: every affirmative judgement
    must quote a substring of a sentence the caller already holds."""
    if call_fn is None:
        # Imported lazily: pipeline imports this module, so a top-level import would cycle.
        from src.adjudication.pipeline import call_gpt4o_judge
        call_fn = call_gpt4o_judge
    profile = sentence.tier == TIER_E5_DRUG_PROFILE
    slots = _slot_values(frame, sentence.tier)
    source = evidence_source(sentence)
    user = json.dumps({
        "claim_text": f"{frame.subject_mention} | {frame.relation_text} | {frame.object_text}",
        "slots": slots,
        "evidence_sentence": sentence.sentence,
        "evidence_source": source,
    }, ensure_ascii=False)

    try:
        raw = call_fn([{"role": "system",
                        "content": _PROFILE_SYSTEM_PROMPT if profile else _SYSTEM_PROMPT},
                       {"role": "user", "content": user}], max_tokens=400)
    except Exception as e:
        return SentenceVerdict(sentence.record_id, sentence.tier, (), "", failed=True,
                               note=f"judge call failed: {e}")

    parsed = parse_json_object(raw)
    if parsed is None or "slots" not in parsed:
        return SentenceVerdict(sentence.record_id, sentence.tier, (), "", failed=True,
                               note="malformed judge response")

    reasoning = str(parsed.get("reasoning", ""))
    # FIRST PASS: collect the raw labels. The self-contradiction guard needs to see the whole
    # verdict before it can tell a real disagreement from one sentence covering several slots
    # -- see `_verdict_self_contradicts`.
    raw: list[tuple[str, str, str]] = []
    for slot, payload in (parsed.get("slots") or {}).items():
        if slot not in slots or not isinstance(payload, dict):
            continue
        j = str(payload.get("judgement", "")).lower()
        if j not in _VALID_SLOT_JUDGEMENTS:
            continue
        raw.append((slot, j, str(payload.get("quote", "") or "")))

    # **Self-contradiction guard.** Measured on real output: a judgement whose reasoning read
    # "the sentence explicitly lists abiraterone as a weak inhibitor of CYP450 3A4, which
    # DIRECTLY ENTAILS the claim" was labelled `unaddressed`. The model understood the case and
    # ticked the wrong box -- the same format-compliance failure that disqualified v4-pro in the
    # bake-off. We consume the LABEL, so a wrong label is a wrong verdict however sound the
    # prose. Discard rather than trust either side: guessing which one the model "meant" would
    # be inventing an answer it did not give.
    self_contradicted = _verdict_self_contradicts(reasoning, [j for _, j, _ in raw])

    raw_slots = tuple(SlotJudgement(slot, j, q, sentence.record_id) for slot, j, q in raw)
    return apply_citation_guards(
        SentenceVerdict(sentence.record_id, sentence.tier, raw_slots, reasoning,
                        self_contradicted=self_contradicted, raw_slots=raw_slots),
        sentence.sentence, frame, participants=(sentence.drug_1, sentence.drug_2))


def combine(frame: ClaimFrame, retrieval: RetrievalResult,
            sentence_verdicts: list[SentenceVerdict],
            graph_direct_edge: bool = False) -> ClaimVerdict:
    """Deterministic combination over the FULL accumulated evidence set (plan §7.2).

    Order matters and is the corrected one: conflict is checked before support, because
    evaluating first-match-wins with SUPPORTED first would return SUPPORTED for a claim
    carrying credible evidence in both directions.

    **A claim whose contradiction a guard withdrew gets no partial credit (2026-10-04).** The
    guard says the quote does not REFUTE the claim; it does not make the claim's relation
    supported. Without this rule `Tamsulosin | has been shown to inhibit | CYP2D6`, refuted
    only weakly by a sentence showing tamsulosin is a CYP2D6 SUBSTRATE, became
    PARTIALLY_SUPPORTED (drug and enzyme confirmed) -- credit for a false claim from the very
    sentence that failed to show it. Such a claim is left unscored, as INSUFFICIENT_EVIDENCE.
    A verdict reached on other grounds (SUPPORTED by other evidence, a contradiction that
    survived, a graph edge) stands."""
    v = _combine(frame, retrieval, sentence_verdicts, graph_direct_edge)
    guarded = any(getattr(s, "demoted", ()) for s in sentence_verdicts if not s.failed)
    if guarded and v.verdict == PARTIALLY_SUPPORTED:
        return ClaimVerdict(
            v.claim_id, INSUFFICIENT_EVIDENCE, None, v.evidence_tier, v.supported_slots,
            v.contradicted_slots, v.unverified_slots, v.citations, v.flags,
            "a contradiction guard withdrew the evidence's negative reading of this claim; the "
            "same evidence does not support it either, so it is not scored")
    # v2 (`negated_no_credit`, 2026-10-22): a NEGATED claim never earns positive credit from slot
    # entailment. Entailing its subject and object ("Vandetanib", "CYP3A4") says nothing for "does
    # not show direct CYP3A4-based competition with Talazoparib"; absence needs its own path (v2
    # item 2.7). Measured: as-run Phase D gave 17 negated claims PARTIALLY_SUPPORTED, polished 2,
    # and the v2 enzyme gate surfaced a third ("Levonorgestrel | does not significantly induce or
    # inhibit | CYP450 isoforms").
    from src.adjudication import v2_rules
    # v2 (`vague_cap`): the joint judge's vague-verb cap, applied everywhere. "Nebivolol | can
    # influence | heart rate" and "Pentoxifylline | could affect | blood flow" reached SUPPORTED
    # on the typed path once the framing fallback framed them; a vague verb with no direction
    # says THAT a relation exists, not which, so it earns PARTIALLY at most. Class claims and the
    # noun "modulator" ("a selective estrogen receptor modulator") are not vague verbs; pair
    # claims keep their exemption from the action cap (`_needs_action`): "A could lead to altered
    # effects with B" asserts only the interaction, which the pair's own record settles.
    if (v2_rules.on("vague_cap") and v.verdict == SUPPORTED and frame.action == ACTION_UNKNOWN
            and frame.effect_direction in (DIR_UNKNOWN, DIR_NONE)
            and frame.assertion_kind not in (KIND_CLASS_MEMBERSHIP, KIND_PAIR_INTERACTION)
            and _VAGUE_VERB.search(str(frame.relation_text or ""))):
        v = replace(v, verdict=PARTIALLY_SUPPORTED, score=VERDICT_WEIGHTS[PARTIALLY_SUPPORTED],
                    flags=tuple(dict.fromkeys(v.flags + (FLAG_VAGUE_RELATION,))))
    # v2 (`contradiction_citation_flag`): a shipped negative whose contradicting sentence does not
    # cover every material slot is FLAGGED, not changed. The expert task-B reading (2026-10-22):
    # complete contradicting citations convinced the experts 5/12 times, partial ones 0/13 -- yet
    # 79% of contradicted CLAIMS were false, so dropping them would lose correct verdicts.
    if v2_rules.on("contradiction_citation_flag") and v.verdict in (CONTRADICTED, CONFLICTING):
        material = set(frame.material_slots)
        complete = any(
            any(j.judgement == CONTRADICTS for j in s.slots)
            and material <= {j.slot for j in s.slots if j.judgement in (ENTAILS, CONTRADICTS)}
            for s in sentence_verdicts if not s.failed)
        if not complete:
            v = replace(v, flags=tuple(dict.fromkeys(v.flags + (FLAG_CONTRADICTION_PARTIAL_CITATION,))))
    if (v2_rules.on("negated_no_credit") and frame.polarity == POLARITY_NEGATED
            and v.verdict in (SUPPORTED, PARTIALLY_SUPPORTED)):
        return ClaimVerdict(
            v.claim_id, INSUFFICIENT_EVIDENCE, None, v.evidence_tier, v.supported_slots,
            v.contradicted_slots, v.unverified_slots, v.citations,
            tuple(dict.fromkeys(v.flags + (FLAG_NEGATION_NOT_SCORED,))),
            f"was {v.verdict}: the claim asserts an ABSENCE, and entailing its parts does not "
            "support an absence; negated claims are not scored on this path")
    return v


def _combine(frame: ClaimFrame, retrieval: RetrievalResult,
             sentence_verdicts: list[SentenceVerdict],
             graph_direct_edge: bool = False) -> ClaimVerdict:
    material = frame.material_slots
    profile_tier = retrieval.tier == TIER_E5_DRUG_PROFILE
    if profile_tier:
        # The drug is established by the profile record's key, not by a quote -- see
        # `_slot_values`. Every remaining slot still needs verbatim support.
        material = tuple(s for s in material if s != "subject")
    flags: list[str] = []
    if retrieval.curated_source_silent:
        flags.append(FLAG_CURATED_SOURCE_SILENT)
    if str(frame.subject_tier or "").startswith("new_pipeline_ambiguous") or \
       str(frame.object_tier or "").startswith("new_pipeline_ambiguous"):
        flags.append(FLAG_LINK_QUALITY_SUSPECT)

    if any(getattr(v, "self_contradicted", False) for v in sentence_verdicts):
        flags.append(FLAG_JUDGE_SELF_CONTRADICTION)
    if any(getattr(v, "unusable_citation", False) for v in sentence_verdicts):
        flags.append(FLAG_UNUSABLE_CITATION)
    for v in sentence_verdicts:
        for reason, _, _ in getattr(v, "demoted", ()):
            if reason not in flags:
                flags.append(reason)

    live = [v for v in sentence_verdicts if not v.failed]
    if sentence_verdicts and not live:
        # Every judge call failed. That is an outage, not an absence of evidence, and must
        # never be scored -- the same principle as Component 3's verification_failed tier.
        return ClaimVerdict(frame.claim_id, NOT_ASSESSABLE, None, retrieval.tier,
                            flags=tuple(flags + [FLAG_VERIFIER_OUTAGE]),
                            note="every judge call failed; no decision was reached")

    # The IDENTICAL span judged both entailing and contradicting on one slot: words cannot do
    # both, so the judge has shown it cannot read this claim reliably. Without this rule it
    # surfaced as CONFLICTING, "the sources disagree", when the sources said the same thing and
    # the judge disagreed with itself (EVAL-16:4).
    #
    # **The whole claim becomes unscored, not just the span -- and that is a measured choice.**
    # The first version dropped only the two readings of the identical span and let the slot's
    # other evidence decide. On EVAL-16:4 that UNMASKED a second contradiction the CONFLICTING
    # verdict had been hiding -- "ketoconazole ... had no clinically relevant effect on the
    # pharmacokinetics of abiraterone", which is about abiraterone being AFFECTED, not about it
    # inhibiting CYP3A4 -- and turned the claim into a FALSE CONTRADICTED (offline replay,
    # 2026-10-03). The same guard-unmasks-guard shape as `_reused_quotes` documents. A judge
    # that read identical words both ways on a claim is not trusted for the rest of that claim.
    readings: dict[tuple[str, str], set] = {}
    for v in live:
        for sj in v.slots:
            if sj.slot in material and sj.judgement in (ENTAILS, CONTRADICTS) and sj.quote.strip():
                readings.setdefault((sj.slot, sj.quote.strip().lower()), set()).add(sj.judgement)
        # A reading a contradiction guard withdrew is still a reading the judge MADE: dropping
        # it here would let one guard disarm this one (the `_reused_quotes` trap).
        for _, slot, quote in getattr(v, "demoted", ()):
            if slot in material and quote.strip():
                readings.setdefault((slot, quote.strip().lower()), set()).add(CONTRADICTS)
    inconsistent = sorted({slot for (slot, _), js in readings.items() if len(js) > 1})
    if inconsistent:
        return ClaimVerdict(
            frame.claim_id, INSUFFICIENT_EVIDENCE, None, retrieval.tier, (), (), material, (),
            tuple(flags + [FLAG_JUDGE_INCONSISTENT_QUOTE]),
            f"the judge read the IDENTICAL quoted span as both entailing and contradicting "
            f"{inconsistent}; its readings of this claim are not trusted, so it is not scored. "
            "Not a disagreement between sources.")

    # Accumulate per slot across ALL sentences before deciding anything.
    entailed: dict[str, SlotJudgement] = {}
    contradicted: dict[str, SlotJudgement] = {}
    for v in live:
        for sj in v.slots:
            if sj.slot not in material:
                continue
            if sj.judgement == ENTAILS:
                entailed.setdefault(sj.slot, sj)
            elif sj.judgement == CONTRADICTS:
                contradicted.setdefault(sj.slot, sj)
    # A slot may legitimately appear in BOTH maps -- that is precisely what a genuine conflict
    # is, and the same-slot intersection below is what detects it.

    supported = tuple(s for s in material if s in entailed)
    refuted = tuple(s for s in material if s in contradicted)
    unverified = tuple(s for s in material if s not in entailed and s not in contradicted)
    citations = tuple(list(entailed.values()) + list(contradicted.values()))

    if "effect_direction" in unverified or ("action" in unverified and frame.action != ACTION_UNKNOWN):
        flags.append(FLAG_DIRECTION_UNVERIFIED)
    if refuted:
        flags.append(FLAG_CONTRADICTION_PRESENT)
        if "object" in refuted and frame.object_target is not None:
            flags.append(FLAG_PARALOG_MISMATCH)

    # 1. Credible evidence BOTH ways ON THE SAME SLOT -- never averaged, never resolved by
    #    majority.
    #
    #    **The same-slot restriction is a correction, found by the perturbation battery
    #    2026-08-21.** The rule previously fired whenever ANY slot was entailed and ANY OTHER
    #    was contradicted -- so a claim whose subject and object were confirmed while its ACTION
    #    was refuted came back CONFLICTING. That is not a conflict: the sources agree completely,
    #    and they agree the claim is wrong about its action. It is the clearest kind of
    #    contradiction there is, and reporting it as "sources disagree" would hide a real
    #    faithfulness failure behind an unscored verdict. Measured: 9 of 14 deliberately
    #    corrupted claims were mislabelled this way, including every action flip.
    #
    #    A genuine conflict looks like the real `Clozapine | is primarily metabolized by |
    #    CYP1A2` case, where one sentence entails `action` and another contradicts the SAME
    #    slot -- two sources that cannot both be right.
    conflicted_slots = set(entailed) & set(contradicted)
    if conflicted_slots:
        return ClaimVerdict(frame.claim_id, CONFLICTING, None, retrieval.tier,
                            supported, refuted, unverified, citations,
                            tuple(flags + [FLAG_CONFLICTING_EVIDENCE]),
                            f"sources disagree on {sorted(conflicted_slots)}: the same slot is "
                            "both entailed and contradicted. Not resolved by averaging.")
    # 2a. A drug's own profile describes it INCOMPATIBLY with the claim. Reported as a flag on an
    #     unscored INSUFFICIENT_EVIDENCE, never as CONTRADICTED -- see
    #     FLAG_CONFLICTS_WITH_CURATED_PROFILE for why the distinction was kept.
    if contradicted and profile_tier:
        return ClaimVerdict(
            frame.claim_id, INSUFFICIENT_EVIDENCE, None, retrieval.tier,
            supported, refuted, unverified, citations,
            tuple(flags + [FLAG_CONFLICTS_WITH_CURATED_PROFILE]),
            f"the drug's curated profile describes it incompatibly with the claim on "
            f"{sorted(contradicted)}. A profile-level disagreement, reported as a flag: not "
            "scored, and not CONTRADICTED, because a profile naming one class or target does "
            "not by itself rule out another.",
        )
    # 2. Contradiction of any material slot.
    if contradicted:
        return ClaimVerdict(frame.claim_id, CONTRADICTED, VERDICT_WEIGHTS[CONTRADICTED],
                            retrieval.tier, supported, refuted, unverified, citations,
                            tuple(flags), "a material slot is contradicted by direct evidence")
    # 3. Every material slot entailed by direct textual evidence.
    #
    #    **SUPPORTED additionally requires a RESOLVED ACTION on a mechanism claim, and that
    #    guard is structural rather than a pattern fix.** `material_slots` only includes
    #    `action` when frame extraction resolved one, so an UNRESOLVED action silently removed
    #    the requirement -- and "supported" then meant no more than "both entities appear in
    #    one sentence", while scoring a full 1.0.
    #
    #    Measured on the first live run: 4 of 5 SUPPORTED claims had `action=unknown`. The
    #    worst, `Ifosfamide | is activated by | CYP2B6`, scored 1.0 against evidence saying
    #    ifosfamide is a CYP2B6 SUBSTRATE -- being metabolised by an enzyme is not being
    #    bioactivated by it, and the claim's actual assertion was never checked.
    #
    #    Adding the missing phrases to `_ACTION_PATTERNS` is worth doing and is NOT sufficient:
    #    rules will always have gaps, so the cap is what actually protects the verdict.
    if entailed and not unverified:
        if _needs_action(frame) and frame.action == ACTION_UNKNOWN:
            return ClaimVerdict(
                frame.claim_id, PARTIALLY_SUPPORTED, VERDICT_WEIGHTS[PARTIALLY_SUPPORTED],
                retrieval.tier, supported, refuted, ("action",), citations,
                tuple(flags + [FLAG_ACTION_UNRESOLVED]),
                "entities confirmed, but the claim's ACTION could not be extracted, so the "
                "relationship it asserts was never checked -- capped below SUPPORTED",
            )
        return ClaimVerdict(frame.claim_id, SUPPORTED, VERDICT_WEIGHTS[SUPPORTED],
                            retrieval.tier, supported, refuted, unverified, citations,
                            tuple(flags), "all material slots entailed by direct evidence")
    # 4. Some slots entailed, others unreached -- unless all that was confirmed is a drug's NAME
    #    (`_identity_only`, 2026-10-22). Then the claim falls through to the graph / insufficient
    #    branches below, exactly as if the sentence had said nothing about it, with a flag.
    if entailed and _IDENTITY_ONLY_RULE and _identity_only(frame, entailed, retrieval.tier):
        flags.append(FLAG_IDENTITY_ONLY_MATCH)
    elif entailed:
        return ClaimVerdict(frame.claim_id, PARTIALLY_SUPPORTED, VERDICT_WEIGHTS[PARTIALLY_SUPPORTED],
                            retrieval.tier, supported, refuted, unverified, citations,
                            tuple(flags),
                            f"entailed {list(supported)}; unresolved {list(unverified)}")
    # 5. No textual evidence, but the graph carries a DIRECT typed edge. Establishes that the
    #    entities and relationship are real -- never the action or direction.
    if graph_direct_edge:
        # **A NEGATED claim is never scored from a graph edge, and this branch is a REGRESSION
        # FIX, not a new rule.** `Perindopril | shows no direct pharmacokinetic interaction with
        # | Lisdexamfetamine` was scoring GRAPH_CONSISTENT 0.25 purely because PrimeKG holds an
        # edge for the pair: the claim asserts an ABSENCE and was given partial credit because
        # the graph documents a PRESENCE. Backwards, not merely un-adjudicative.
        #
        # This project already owns the correct rule. `src/verification/claim_polarity.py`
        # implements the asymmetric treatment (negated + direct edge -> contradicted; negated +
        # no edge -> consistent but EXCLUDED from the mean), and Component 2 v2 imported only
        # its DETECTION half -- `detect_polarity` / `detect_negation_strength` -- while
        # `assess_polarity`, which carries the verdict logic, has no caller anywhere in the
        # package. The 2026-08-21 cross-check said "detection reused, verdict logic re-homed
        # onto evidence"; the re-homing was never done and negated claims fell through to here.
        #
        # **We do NOT restore `assess_polarity`'s `contradicted_by_graph` either**, and that
        # module's own docstring says why: PrimeKG has ONE drug-drug relation label across all
        # 2.67M edges, so a direct edge shows that *some* relationship is documented -- never
        # that the specific mechanism the claim denied is real. Scoring 0.0 would assert the
        # claim is wrong on evidence that cannot establish it; scoring 0.25 asserts it is partly
        # right on evidence that cuts against it. Both read a generic edge as more than it is.
        # The edge is real and worth reporting, so it becomes a FLAG and the claim leaves the
        # mean -- the same treatment `INSUFFICIENT_EVIDENCE` already gives every other
        # "we could not settle this" outcome.
        #
        # Adjudicating a negated claim properly needs TEXT (a curated pair record describing an
        # actual interaction genuinely does contradict "shows no direct interaction"), which is
        # negation-as-a-material-slot -- deliberately deferred, see the plan's DEFERRED list.
        if frame.polarity == POLARITY_NEGATED:
            return ClaimVerdict(
                frame.claim_id, INSUFFICIENT_EVIDENCE, None, retrieval.tier,
                (), (), material, (),
                tuple(flags + [FLAG_GRAPH_PRESENT_NONADJUDICATIVE, FLAG_DIRECTION_UNVERIFIED]),
                "claim asserts an ABSENCE and PrimeKG documents a direct edge between these "
                "entities. Recorded as metadata, NOT scored: PrimeKG's single generic "
                "drug-drug label shows that some relationship is documented, never that the "
                "specific mechanism denied here is real. Settling this needs textual evidence.",
            )
        return ClaimVerdict(frame.claim_id, GRAPH_CONSISTENT, VERDICT_WEIGHTS[GRAPH_CONSISTENT],
                            retrieval.tier, (), (), material, (),
                            tuple(flags + [FLAG_DIRECTION_UNVERIFIED]),
                            "a direct PrimeKG edge links these entities; action and direction "
                            "remain unverified -- the schema cannot encode them")
    return ClaimVerdict(frame.claim_id, INSUFFICIENT_EVIDENCE, None, retrieval.tier,
                        (), (), material, (), tuple(flags),
                        "no retrieved source settles any material slot; this is NOT evidence "
                        "the claim is false")


@dataclass(frozen=True)
class ExplanationReport:
    doc_id: str
    conditional_evidence_score: float | None
    evidence_coverage: float
    all_claim_evidence_score: float | None
    n_claims: int
    n_scored: int
    verdict_counts: dict
    flags: tuple[str, ...]


def score_explanation(doc_id: str, verdicts: list[ClaimVerdict]) -> ExplanationReport:
    """The reporting vector (plan §7.3). Never one number.

    `conditional_evidence_score` is deliberately NOT nulled below a claim threshold: an
    arbitrary cutoff chosen before calibration is guesswork. Instead `evidence_coverage` is
    always published beside it and `LOW_COVERAGE` is raised below 0.5, so a confident-looking
    score computed off two claims cannot be mistaken for a thorough audit."""
    n = len(verdicts)
    scored = [v for v in verdicts if v.scored and v.score is not None]
    counts: dict[str, int] = {}
    for v in verdicts:
        counts[v.verdict] = counts.get(v.verdict, 0) + 1

    conditional = (sum(v.score for v in scored) / len(scored)) if scored else None
    coverage = (len(scored) / n) if n else 0.0
    # All-claim read: unknowns weigh 0 rather than being excluded. The pessimistic companion
    # to `conditional`, so a reader can see both framings rather than trusting one.
    assessable = [v for v in verdicts if v.verdict != NOT_ASSESSABLE]
    all_claim = (sum(v.score or 0.0 for v in assessable) / len(assessable)) if assessable else None

    flags = {f for v in verdicts for f in v.flags}
    if coverage < LOW_COVERAGE_THRESHOLD:
        flags.add(FLAG_LOW_COVERAGE)

    return ExplanationReport(
        doc_id=doc_id, conditional_evidence_score=conditional, evidence_coverage=coverage,
        all_claim_evidence_score=all_claim, n_claims=n, n_scored=len(scored),
        verdict_counts=counts, flags=tuple(sorted(flags)),
    )
