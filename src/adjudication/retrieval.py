"""Staged evidence retrieval: deterministic filters first, ranking last.

`docs/C2_REBUILD_IMPLEMENTATION_PLAN.md` §6.4.

**The measurement this whole module is shaped by.** On real drug->protein claims, exact
protein-string matching reached 6.3% recall; one normalisation rule lifted it to 70.5%. But the
sentences it returned were mostly the WRONG ones -- a `Quetiapine -> CYP3A4` claim retrieved a
record about *abametapir* that merely listed CYP3A4 substrates, and a CYP2D6 claim retrieved a
serotonin-syndrome record with no metabolic content at all. Live example from the store:
asking for Haloperidol sentences naming CYP2D6 returns *"Haloperidol may increase the serum
concentrations of tricyclic antidepressants by inhibiting CYP2D6"* -- right drug, right enzyme,
**wrong action**.

So the governing rule is **retrieve wide, adjudicate strict**. This module's job is recall and
provenance, NOT correctness. It must never decide that a sentence supports a claim; it decides
which sentences a judge should read. Ranking here is a reading ORDER, never a verdict, and no
threshold in this file may cause a sentence to be treated as evidence.

This project already learned the same lesson the expensive way in Component 3: query expansion
recovered 5/5 candidates and resolved 1/5 end to end.

**Why BM25 rather than embeddings first.** The plan calls for BM25 then a dense rerank. BM25 is
implemented here because it is deterministic, needs no model, and its scores are inspectable --
so a retrieval regression is diagnosable. The dense rerank is a deliberate later stage: the
existing SapBERT/MedCPT indexes embed PrimeKG NODES, not DDInter sentences, so reranking
narrative text requires a purpose-built index that does not yet exist (plan §6.4, corrected
after cross-check). Retrieval must be benchmarked with Recall@k before that is added, or its
contribution cannot be attributed.
"""

import math
import re
from collections import Counter
from dataclasses import dataclass, field

import pandas as pd

from src.adjudication.claim_frame import (
    ACTION_UNKNOWN,
    CONVERSE_OF,
    KIND_PAIR_INTERACTION,
    SINGLE_DRUG_KINDS,
    ClaimFrame,
)
from src.adjudication.evidence_store import EvidenceStore
from src.adjudication import v2_rules
from src.adjudication.normalisation import surface_patterns

TIER_E1_PAIR = "E1_pair"
# An FDA drug-label sentence naming both of the document's drugs (`label_store`). Pair evidence
# like E1, from a second source; consulted only when DDInter holds no record for the pair, and
# never ranked against DDInter sentences.
TIER_E1B_LABEL = "E1b_label"
TIER_E2_CANDIDATE = "E2_candidate"
# The drug's OWN curated profile (`drug_property_store`). Licenses a claim about that one drug's
# properties -- its class, target, effect or elimination -- and nothing about the pair.
TIER_E5_DRUG_PROFILE = "E5_drug_profile"
TIER_NONE = "none"

DEFAULT_TOP_K = 8
WIDE_TOP_K = 12

_TOKEN = re.compile(r"[a-z0-9]+")
# Words carrying no discriminative signal in DDInter prose, where nearly every sentence
# concerns drugs interacting. Kept short and domain-specific rather than a generic stoplist:
# over-pruning would strip the mechanism verbs the judge needs to see.
_STOP = frozenset({
    "the", "a", "an", "of", "and", "or", "to", "in", "with", "for", "by", "on", "is", "are",
    "be", "been", "may", "can", "could", "that", "this", "these", "those", "as", "at", "from",
    "it", "its", "which", "when", "if", "not", "other", "such", "also", "have", "has", "had",
})


def _tokens(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(str(text).lower()) if t not in _STOP and len(t) > 1]


@dataclass(frozen=True)
class RetrievedSentence:
    """One candidate for the judge. `tier` records HOW it was found, which bounds what it can
    license: E1 by drug pair, E2-candidate by drug + named target. `score` is a reading order,
    never a confidence."""

    record_id: str
    sentence: str
    tier: str
    score: float
    drug_1: str
    drug_2: str
    severity: str | None
    mechanism: str | None
    section: str
    char_start: int
    char_end: int
    matched_target: str | None = None


@dataclass(frozen=True)
class RetrievalResult:
    frame_id: str
    tier: str
    sentences: tuple[RetrievedSentence, ...]
    pool_size: int
    curated_source_silent: bool = False
    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def found(self) -> bool:
        return bool(self.sentences)


def bm25(query_tokens: list[str], docs: list[list[str]], k1: float = 1.5, b: float = 0.75) -> list[float]:
    """Standard BM25 over an already-filtered candidate pool.

    Fitted on the POOL, not the whole store, and that is deliberate: IDF computed across 1.3M
    sentences would be dominated by global corpus statistics and would rank almost identically
    for every claim, since DDInter prose is highly repetitive. Pool-local IDF is what makes
    "which of THIS drug's sentences is most about this target" a meaningful question."""
    n = len(docs)
    if n == 0:
        return []
    avg_len = sum(len(d) for d in docs) / n
    df = Counter()
    for d in docs:
        df.update(set(d))
    scores = []
    for d in docs:
        tf = Counter(d)
        dl = len(d) or 1
        s = 0.0
        for q in query_tokens:
            f = tf.get(q, 0)
            if not f:
                continue
            idf = math.log(1 + (n - df[q] + 0.5) / (df[q] + 0.5))
            s += idf * (f * (k1 + 1)) / (f + k1 * (1 - b + b * dl / avg_len))
        scores.append(s)
    return scores


def _query_tokens(frame: ClaimFrame) -> list[str]:
    """The judge needs sentences about the ACTION as well as the entities, so action words are
    part of the query -- including the converse voice, because `CYP3A4 metabolizes Ibrutinib`
    and `Ibrutinib is metabolized by CYP3A4` are one fact and evidence may use either."""
    parts = [frame.subject_mention, frame.relation_text, frame.object_text]
    if frame.action != ACTION_UNKNOWN:
        parts.append(frame.action.replace("_", " "))
        if frame.action in CONVERSE_OF:
            parts.append(CONVERSE_OF[frame.action].replace("_", " "))
    return _tokens(" ".join(parts))


def dedupe_by_text(sentences: list[RetrievedSentence]) -> list[RetrievedSentence]:
    """Collapse sentences with IDENTICAL text, keeping the highest-ranked record.

    **Measured, not anticipated.** DDInter repeats boilerplate verbatim across pair records:
    the same `nimodipine, which is primarily metabolized by CYP450 3A4` sentence appears in
    every nimodipine pairing. On the first live run, 231 judge calls covered only **82 distinct
    sentences**, and 33 calls (14%) re-judged text already judged FOR THE SAME CLAIM.

    Two costs, and the second is worse than the money. Re-judging identical text is wasted
    spend; but it also inflates apparent corroboration -- eight copies of one sentence look like
    eight independent sources agreeing, when they are one source repeated. The kept record's id
    still cites correctly, and the duplicates add nothing a reader could check."""
    seen: dict[str, RetrievedSentence] = {}
    for s in sentences:
        key = " ".join(s.sentence.split()).lower()
        if key not in seen:
            seen[key] = s
    return list(seen.values())


def _to_sentences(rows: pd.DataFrame, tier: str, scores: list[float],
                  matched_target: str | None = None) -> list[RetrievedSentence]:
    out = []
    for (_, r), s in zip(rows.iterrows(), scores):
        out.append(RetrievedSentence(
            record_id=r.record_id, sentence=r.sentence, tier=tier, score=float(s),
            drug_1=r.drug_1, drug_2=r.drug_2, severity=r.severity, mechanism=r.mechanism,
            section=r.section, char_start=int(r.char_start), char_end=int(r.char_end),
            matched_target=matched_target,
        ))
    return out


def _retrieve_profile(frame: ClaimFrame, profile_store, top_k: int) -> RetrievalResult | None:
    """E5: the drug's own profile sentences, BM25-ranked within that pool.

    Returns None when the drug has no profile, so the caller falls back to the pair route --
    a fallback on EMPTINESS, exactly as E1 falls back to E2. Never a mix by score: a profile
    sentence and a pair-record sentence answer different questions and are not ranked together.

    Keyed on the linked DrugBank id. `classify_assertion_kind` assigns single-drug kinds only to
    a linked drug subject, so the id is the linker's decision rather than a string guess."""
    pool = profile_store.records_for_drug(frame.subject_id)
    if pool.empty:
        return None
    docs = [_tokens(s) for s in pool.sentence]
    scores = bm25(_query_tokens(frame), docs)
    out = []
    for (_, r), s in zip(pool.iterrows(), scores):
        out.append(RetrievedSentence(
            record_id=r.record_id, sentence=r.sentence, tier=TIER_E5_DRUG_PROFILE,
            score=float(s), drug_1=r.drug_name, drug_2="", severity=None, mechanism=None,
            section=r.field, char_start=int(r.char_start), char_end=int(r.char_end),
        ))
    ranked = dedupe_by_text(sorted(out, key=lambda x: x.score, reverse=True))[:top_k]
    return RetrievalResult(
        frame.claim_id, TIER_E5_DRUG_PROFILE, tuple(ranked), len(pool), False,
        (f"E5 drug profile: {len(pool)} curated sentences about {frame.subject_mention!r}. "
         "Licenses a claim about this drug's own properties only.",),
    )


# E2: sentences that NAME the claim's drug are read first, BM25 order within each group (audit
# R1, 2026-10-22). The pool is every sentence of a record the drug takes part in, and most of
# them are about the OTHER drug of that record ("inhibitors of CYP3A4 may increase the plasma
# concentrations of eliglustat" in ciprofloxacin's pool): on Phase D only 27% of retrieved E2
# sentences named the claim's drug, and 43% of E2 claims got none that did, while 64% of claims
# hit the top-k cap -- so the sentences that could settle the claim were often never read.
# `use_e2_drug_first(False)` reproduces every earlier run.
_E2_DRUG_FIRST = True


def use_e2_drug_first(on: bool) -> None:
    global _E2_DRUG_FIRST
    _E2_DRUG_FIRST = bool(on)


def _drug_name_pattern(drug) -> re.Pattern:
    """The drug's first word as a word prefix ("trandolapril" also matches "trandolaprilat")."""
    first = (str(drug or "").lower().split() or [""])[0]
    if len(first) < 4:
        return re.compile(r"(?!x)x")  # matches nothing: too short to be a name
    return re.compile(r"\b" + re.escape(first), re.IGNORECASE)


def retrieve(frame: ClaimFrame, store: EvidenceStore, top_k: int = DEFAULT_TOP_K,
             profile_store=None, label_store=None) -> RetrievalResult:
    """Candidate sentences for one claim, tiered by how they were found.

    Stage 1 (E1) -- records whose PARTICIPANTS are the document's drug pair. Keyed on the pair,
    never on entity ids, which is why a pair-level claim survives an unlinked endpoint.

    Stage 2 (E2-candidate) -- only when the claim names a normalisable target: records involving
    the claim's drug whose text also names that target. **A hit here is a retrieval event and
    nothing more** -- the drug being a participant does not make the sentence be ABOUT that
    drug, which is exactly the abametapir failure.

    E1 is preferred when present: a record curated for this exact pair is the most direct
    evidence available, and mixing tiers by score would let a generic drug-level sentence
    outrank the pair record actually written about these two drugs.

    Stage 0 (E5) -- single-drug claims only, and only when a profile store is supplied: the
    drug's own curated profile. A pair record is the wrong source for "X is an anticholinergic
    agent"; the drug's profile is the right one. Without a profile store the function behaves
    exactly as before, which keeps every earlier experiment reproducible.

    Stage 1b (E1b) -- only when DDInter holds NO record for the pair, and only when a label store
    is supplied: FDA drug-label sentences naming both drugs. DDInter stays first because it is
    curated per pair; the label store is a filtered extraction (precision measured at ~95% on
    hand-read items, `scripts/diagnostics/label_store_precision.py`). The two are never mixed
    or ranked against each other."""
    notes: list[str] = []
    # v2 (`wider_topk`, 2026-10-22): drug-profile (E5) and drug+enzyme (E2) pools are read to 12
    # sentences instead of 8 -- 64% of Phase D claims with evidence hit the cap, so sentences able
    # to settle a claim were never read. Pair records (E1/E1b) are short and keep the cap.
    wide = WIDE_TOP_K if (v2_rules.on("wider_topk") and top_k == DEFAULT_TOP_K) else top_k

    if profile_store is not None and frame.assertion_kind in SINGLE_DRUG_KINDS:
        profiled = _retrieve_profile(frame, profile_store, wide)
        if profiled is not None:
            return profiled
        notes.append("single-drug claim, but this drug has no curated profile")

    pair_rows = store.records_for_pair(frame.drug_a, frame.drug_b)
    both_curated = store.knows_drug(frame.drug_a) and store.knows_drug(frame.drug_b)
    # Source-availability metadata ONLY (plan §7.4): both drugs curated, no record for the
    # pair. Never evidence, never scored, never a reason to support or contradict anything.
    silent = bool(both_curated and pair_rows.empty)

    q = _query_tokens(frame)

    if not pair_rows.empty:
        docs = [_tokens(s) for s in pair_rows.sentence]
        scores = bm25(q, docs)
        ranked = dedupe_by_text(sorted(_to_sentences(pair_rows, TIER_E1_PAIR, scores),
                                       key=lambda x: x.score, reverse=True))[:top_k]
        return RetrievalResult(frame.claim_id, TIER_E1_PAIR, tuple(ranked), len(pair_rows),
                               silent, tuple(notes))

    if label_store is not None:
        label_rows = label_store.records_for_pair(frame.drug_a, frame.drug_b)
        if not label_rows.empty:
            docs = [_tokens(s) for s in label_rows.sentence]
            scores = bm25(q, docs)
            ranked = dedupe_by_text(sorted(_to_sentences(label_rows, TIER_E1B_LABEL, scores),
                                           key=lambda x: x.score, reverse=True))[:top_k]
            # DDInter's silence is no longer the whole story once a label speaks to the pair,
            # so CURATED_SOURCE_SILENT is not raised.
            notes.append("no DDInter record for this pair; FDA-label sentences used")
            return RetrievalResult(frame.claim_id, TIER_E1B_LABEL, tuple(ranked),
                                   len(label_rows), False, tuple(notes))

    # A pair-level claim with no pair record has nowhere else to go: drug-level sentences
    # about one member cannot settle what the PAIR does.
    if frame.assertion_kind == KIND_PAIR_INTERACTION:
        notes.append("pair-level claim with no curated record for this pair")
        return RetrievalResult(frame.claim_id, TIER_NONE, (), 0, silent, tuple(notes))

    target = frame.object_target or frame.subject_target
    if target is None:
        notes.append("no normalisable enzyme/transporter target to retrieve on")
        return RetrievalResult(frame.claim_id, TIER_NONE, (), 0, silent, tuple(notes))

    # The drug endpoint is whichever side is NOT the target -- a converse claim
    # (`CYP3A4 metabolizes Ibrutinib`) puts the drug in the object slot.
    drug = frame.object_mention if frame.subject_target is target else frame.subject_mention
    pool = store.records_for_drug(drug)
    if pool.empty:
        notes.append(f"{drug!r} is not curated in the evidence store")
        return RetrievalResult(frame.claim_id, TIER_NONE, (), 0, silent, tuple(notes))

    pats = surface_patterns(target)
    mask = pd.Series(False, index=pool.index)
    for p in pats:
        mask = mask | pool.sentence.str.contains(p, case=False, regex=True, na=False)
    named = pool[mask]
    if named.empty:
        notes.append(f"no sentence involving {drug!r} names {target.canonical}")
        return RetrievalResult(frame.claim_id, TIER_NONE, (), len(pool), silent, tuple(notes))

    docs = [_tokens(s) for s in named.sentence]
    scores = bm25(q, docs)
    cands = _to_sentences(named, TIER_E2_CANDIDATE, scores, target.canonical)
    if _E2_DRUG_FIRST:
        names = _drug_name_pattern(drug)
        key = lambda x: (bool(names.search(x.sentence)), x.score)  # noqa: E731
    else:
        key = lambda x: x.score  # noqa: E731
    ranked = dedupe_by_text(sorted(cands, key=key, reverse=True))[:wide]
    notes.append(
        f"E2-CANDIDATE: {len(named)} of {len(pool)} {drug!r} sentences name {target.canonical}. "
        "Naming both is NOT evidence -- the judge must confirm the sentence asserts this claim "
        "about this drug."
    )
    return RetrievalResult(frame.claim_id, TIER_E2_CANDIDATE, tuple(ranked), len(named),
                           silent, tuple(notes))
