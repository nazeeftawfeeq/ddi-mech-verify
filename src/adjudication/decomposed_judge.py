"""The decomposed single call: one judge call per claim, a separate answer per slot (2026-10-25).

**Why.** The per-sentence judge (`verdict.judge_sentence`) asks one call per retrieved sentence
-- up to 12 per claim -- and each call sees ONE sentence, so a claim whose parts are spread over
two sentences is never settled. The holistic baseline (one call, all sentences, one verdict) sees
everything at a sixth of the cost, matched SLATE on SUPPORTED, but its negative verdicts were far
less precise (54-63% vs 82%) and it gives no per-slot citation. This design keeps both strengths:
ONE call reads ALL the sentences together and answers SLOT BY SLOT, naming for each slot the one
sentence (S1..Sn) that decides it and quoting it.

**Nothing downstream changes.** The answer is converted into one `SentenceVerdict` per cited
sentence and goes through the existing `apply_citation_guards` (verbatim, referent, reuse,
contradiction guards, ...) and `combine` (identity rule, caps, v2 rules) exactly as per-sentence
answers do. An answer citing a sentence id that does not exist is re-homed only if its quote is
verbatim in exactly one sentence; otherwise that slot is dropped.

Selected with `pipeline.adjudicate_claim(..., judge_mode="decomposed")` / runner
`--judge-mode decomposed`; the default stays per-sentence, so earlier runs reproduce exactly.
Raw answers are cached (keyed on the slots and the exact sentence set), so every guard change
replays for free.
"""

from __future__ import annotations

import hashlib
import json

from src.adjudication.retrieval import TIER_E5_DRUG_PROFILE
from src.adjudication.verdict import (
    _VALID_SLOT_JUDGEMENTS,
    SentenceVerdict,
    SlotJudgement,
    _is_verbatim,
    _slot_values,
    _verdict_self_contradicts,
    apply_citation_guards,
    evidence_source,
)
from src.extraction.atomic.json_utils import parse_json_object

DSC_PROMPT_VERSION = "dsc1"

_RULES_PAIR = """Rules that decide most cases:
1. A sentence counts only if it is ABOUT the claim's drug. A sentence listing enzyme substrates generically, or describing a DIFFERENT drug's behaviour, does not address the slot - even when it names the same enzyme.
2. Actions are distinct. "inhibits X" does NOT entail "is metabolised by X". If the sentences assert a different action of THIS drug than the claim, that slot is "contradicts".
3. A different enzyme is a contradiction, not a near-miss. CYP2C9 and CYP2C19 are different enzymes.
4. Direction matters. "increases exposure" is contradicted by "decreases exposure".
5. If the sentences are weaker than the claim (they hedge, or cover only a special case), the slot is "unaddressed", not "entails".
6. The phrase "X inhibitors" (e.g. "CYP450 3A4 inhibitors") means OTHER DRUGS that inhibit enzyme X; it does not mean the claim's drug is an inhibitor. "Caution if DRUG is prescribed with CYP450 3A4 inhibitors" presupposes that DRUG is METABOLISED BY CYP3A4. Only mark "contradicts" if a sentence states that the CLAIM'S OWN DRUG performs a different action on that enzyme."""

_RULES_PROFILE = """The sentences come from the drug's own reference profile, so they are ABOUT that drug even when they do not repeat its name.
Rules that decide most cases:
1. A profile records only SOME of a drug's properties. Sentences silent on the claimed class, target or effect leave it "unaddressed", never "contradicts".
2. Mark "contradicts" only when a sentence gives the drug something that cannot ALSO be true: a different single target for an antibody, a different class on the same axis, or the opposite effect. An ADDITIONAL class or target is not a contradiction.
3. A broader statement does not entail a narrower one ("a corticosteroid" does not entail "a topical corticosteroid"); a narrower or synonymous one does ("an HMG-CoA reductase inhibitor" entails "a statin")."""

_PROMPT = """You are auditing one claim from an AI-generated drug explanation against curated evidence.

You see the claim, its slots, and ALL the evidence sentences retrieved for it, numbered S1, S2, ... Read them TOGETHER. You are NOT judging whether the claim is true in general; you are judging ONLY whether these sentences say it.

For EACH slot you are given, answer:
  "entails"     - a sentence states this, about these entities
  "contradicts" - a sentence states something incompatible with it
  "unaddressed" - no sentence speaks to it either way
For "entails" or "contradicts", give the id of the ONE sentence that decides the slot and quote the exact substring of THAT sentence that decides it. Different slots may cite different sentences.

{rules}

Return ONLY JSON:
{{"slots": {{"<slot>": {{"judgement": "entails|contradicts|unaddressed", "sentence": "S<n> or empty", "quote": "<exact substring of that sentence, or empty>"}}}}, "reasoning": "<one sentence>"}}"""


def system_prompt(tier: str | None) -> str:
    return _PROMPT.format(rules=_RULES_PROFILE if tier == TIER_E5_DRUG_PROFILE else _RULES_PAIR)


def cache_key(frame, sentences, tier) -> str:
    slots = _slot_values(frame, tier)
    body = json.dumps([DSC_PROMPT_VERSION, f"{frame.subject_mention} | {frame.relation_text} | {frame.object_text}",
                       slots, [(s.record_id, s.sentence) for s in sentences]], ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(body.encode()).hexdigest()[:24]


def ask(frame, sentences, tier, call_fn) -> dict | None:
    """The raw answer ({"slots": {...}, "reasoning": ...}), or None on a malformed response.
    Exceptions from `call_fn` propagate (a failed call is never an answer)."""
    user = json.dumps({
        "claim_text": f"{frame.subject_mention} | {frame.relation_text} | {frame.object_text}",
        "slots": _slot_values(frame, tier),
        "evidence": [{"id": f"S{i}", "sentence": s.sentence, "source": evidence_source(s)}
                     for i, s in enumerate(sentences, 1)],
    }, ensure_ascii=False)
    raw = call_fn([{"role": "system", "content": system_prompt(tier)},
                   {"role": "user", "content": user}], max_tokens=600)
    parsed = parse_json_object(raw)
    if parsed is None or not isinstance(parsed.get("slots"), dict):
        return None
    return {"slots": parsed["slots"], "reasoning": str(parsed.get("reasoning", ""))}


def _home(payload: dict, sentences) -> int | None:
    """Index of the sentence a slot answer cites, or None."""
    sid = str(payload.get("sentence", "") or "").strip().upper().lstrip("S")
    if sid.isdigit() and 1 <= int(sid) <= len(sentences):
        return int(sid) - 1
    quote = str(payload.get("quote", "") or "")
    hits = [i for i, s in enumerate(sentences) if quote.strip() and _is_verbatim(quote, s.sentence)]
    return hits[0] if len(hits) == 1 else None


def verdicts_from_answer(frame, sentences, tier, answer: dict) -> list[SentenceVerdict]:
    """One guarded `SentenceVerdict` per cited sentence (pure: used live and on cache replay)."""
    slots = _slot_values(frame, tier)
    reasoning = answer.get("reasoning", "")
    by_sentence: dict[int, list[SlotJudgement]] = {}
    labels = []
    for slot, payload in (answer.get("slots") or {}).items():
        if slot not in slots or not isinstance(payload, dict):
            continue
        j = str(payload.get("judgement", "")).lower()
        if j not in _VALID_SLOT_JUDGEMENTS:
            continue
        labels.append(j)
        if j == "unaddressed":
            continue
        i = _home(payload, sentences)
        if i is None:
            continue  # a slot answer that cannot be tied to a retrieved sentence licenses nothing
        by_sentence.setdefault(i, []).append(
            SlotJudgement(slot, j, str(payload.get("quote", "") or ""), sentences[i].record_id))
    self_contradicted = _verdict_self_contradicts(reasoning, labels)
    out = []
    for i, raw in sorted(by_sentence.items()):
        s = sentences[i]
        sv = SentenceVerdict(s.record_id, s.tier, tuple(raw), reasoning,
                             self_contradicted=self_contradicted, raw_slots=tuple(raw))
        out.append(apply_citation_guards(sv, s.sentence, frame, participants=(s.drug_1, s.drug_2)))
    return out


def _failed(sentences, note: str) -> SentenceVerdict:
    """A failure is recorded like the per-sentence judge's (`failed=True`), never as an answer."""
    s = sentences[0]
    return SentenceVerdict(s.record_id, s.tier, (), "", failed=True, note=note)


def judge_claim(frame, sentences, tier, call_fn, cache: dict | None = None):
    """(verdicts, failed). Serves from `cache` when possible; stores raw answers in it."""
    if not sentences:
        return [], False
    k = cache_key(frame, sentences, tier)
    if cache is not None and k in cache:
        return verdicts_from_answer(frame, sentences, tier, cache[k]), False
    try:
        answer = ask(frame, sentences, tier, call_fn)
    except Exception as e:
        return [_failed(sentences, f"judge call failed: {e}")], True
    if answer is None:
        return [_failed(sentences, "malformed judge response")], True
    if cache is not None:
        cache[k] = answer
    return verdicts_from_answer(frame, sentences, tier, answer), False
