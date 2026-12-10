"""Component 2 v2, wired end to end: claim -> frame -> gate -> evidence -> verdict.

`docs/C2_REBUILD_IMPLEMENTATION_PLAN.md`. This is the module a caller uses; everything else in
the package is a stage it composes.

**The order is the design.** Each stage can reject a claim, and rejecting early is cheaper and
more honest than scoring late:

    build_frame   deterministic   what is this claim actually asserting?
    assess        deterministic   can it be checked at all, and on what basis?
    retrieve      deterministic   which sentences should a judge read?
    graph lookup  deterministic   does PrimeKG at least connect these entities?
    judge         ONE model call  does THIS sentence say THIS slot?
    combine       deterministic   accumulate all evidence, then decide

Only the judge calls a model, and only after the question has been reduced to a single slot
against a single sentence. It is never asked "is this explanation faithful" -- the question that
produces confident nonsense.

**Judge results are cached for the same reason Component 3's links are.** The call is billed and
non-deterministic, so re-running would both re-bill and silently re-decide -- making a scoring
change indistinguishable from a judge re-roll in any later experiment. The cache is
config-fingerprinted so a prompt or model change is a MISS rather than a stale hit.
"""

import hashlib
import json
from dataclasses import dataclass

from src.adjudication.claim_frame import ClaimFrame, build_frame
from src.adjudication.evidence_store import EvidenceStore
from src.adjudication.gate import GateResult, assess
from src.adjudication.graph_evidence import GraphEvidence, GraphEvidenceIndex
from src.adjudication.retrieval import (
    DEFAULT_TOP_K,
    TIER_E5_DRUG_PROFILE,
    RetrievalResult,
    retrieve,
)
from src.adjudication.verdict import (
    NOT_ASSESSABLE,
    PROFILE_PROMPT_VERSION,
    enforce_citation_quality,
    ClaimVerdict,
    SentenceVerdict,
    combine,
    judge_sentence,
)

# **The judge is MiMo-V2.6-Flash since 2026-10-03, chosen by a known-answer exam** (decision log
# 2026-10-03; `scripts/diagnostics/judge_exam.py`). On 126 mechanically broken claims it
# supported none (gpt-4o supported one, via the third-drug trap), it called no verified-true
# claim wrong, and it caught 8 of 9 known generator errors (gpt-4o 5), at about a twentieth of
# gpt-4o's price. gpt-4o remains selectable (`LEGACY_JUDGE_MODEL`) so every earlier run, whose
# cache is fingerprinted to gpt-4o, still replays byte-for-byte.
JUDGE_MODEL = "openrouter:xiaomi/mimo-v2.6-flash"
LEGACY_JUDGE_MODEL = "gpt-4o"
JUDGE_PROMPT_VERSION = "v2"
# OpenRouter serves MiMo from eight hosts at different precisions, one of them 4-bit. Prefer
# Xiaomi's own endpoint and allow only 8- or 16-bit fallbacks, so a run is not silently answered
# by a lower-precision copy of the model. (The exam itself ran unpinned.)
OPENROUTER_PROVIDER = {"order": ["xiaomi"], "quantizations": ["fp8", "bf16"],
                       "allow_fallbacks": True}
# Bumped whenever the SHAPE of a cache entry changes (fields serialised, how the key is
# derived). Distinct from the prompt version: that says the judge would answer differently,
# this says an old entry cannot be read correctly even if the answer is still valid.
CACHE_SCHEMA_VERSION = 2


def call_gpt4o_judge(messages: list[dict], model: str = JUDGE_MODEL, max_tokens: int = 400) -> str:
    """The production judge.

    **Why gpt-4o rather than DeepSeek V4 Flash, which the bake-off originally selected.** Flash
    won a 19-case constructed reference set 44/44. Then reading all 231 judgements from the first
    live run found every CONTRADICTED verdict was FALSE -- 0/3 on the safety-critical output --
    all three sharing one cause: DDInter writes "coadministration with CYP450 3A4 inhibitors"
    meaning THIRD-PARTY drugs, and Flash read it as the enzyme or the claim's own drug being an
    inhibitor. The bake-off missed it because sentences I wrote were cleaner than real prose.

    Isolating those exact cases (`scripts/diagnostics/c2_inhibitor_construction_test.py`):

        arm         the 4 real failures     controls
        flash-v1              0%              100%
        flash-v2 (+rule)     50%              100%
        pro-v2               75%              100%
        gpt4o-v2            100%              100%

    A prompt rule alone only half-fixes Flash -- consistent with this project's two prior
    prompt-fix results (C6 v5 rejected; C3 mechanism 1 at 0 gained / 0 regressed). No control
    regressed in any arm, which rules out the degenerate "fix" of a judge that simply stops
    saying `contradicts`.

    Independent second reason: the self-contradiction guard fired 3-5 times per arm on Flash and
    v4-pro (label disagreeing with the model's own prose) and **zero** times on gpt-4o.

    Cost: ~60x Flash per call. Trivial for the 30-document slice (~$1.20 vs ~$0.02); a real but
    affordable ~$60 at corpus scale, and judge results are cached.

    `temperature=0.0` pinned for the same reason as everywhere else in this project -- it does
    not make the call deterministic, but it makes repeated runs comparable.

    **Superseded as the default judge 2026-10-03** (see `JUDGE_MODEL`). The name is kept because
    callers import it; it now routes through `call_model`, and `model` selects the backend."""
    return call_model(messages, model=model, max_tokens=max_tokens)


def call_model(messages: list[dict], model: str = JUDGE_MODEL, max_tokens: int = 400,
               response_format: dict | None = None) -> str:
    """One entry point for every model this package calls. `model` is `gpt-4o`-style (OpenAI),
    `openai:<model>` or `openrouter:<model>`.

    Settings are exactly those the judge exam measured (`scripts/diagnostics/judge_exam.py`),
    so the exam's numbers describe this code path:
    - OpenAI non-reasoning models (gpt-4o, gpt-4o-mini): `temperature=0`, `max_tokens` as given.
    - OpenAI reasoning models (gpt-5*, gpt-6*, o*): reasoning effort `medium`, a 6,000-token
      budget so hidden reasoning cannot truncate the JSON; they reject `temperature`.
    - OpenRouter: `temperature=0`, a 4,000-token budget, and the provider preference above.
    `response_format` (a JSON schema) is passed through when given; the judge never uses it, so
    the judge's calls are byte-identical to the ones the exam measured."""
    import re
    from openai import OpenAI
    provider, _, name = model.partition(":") if ":" in model else ("openai", "", model)
    if provider == "openrouter":
        import os
        client = OpenAI(base_url="https://openrouter.ai/api/v1",
                        api_key=os.environ.get("OPENROUTER_API_KEY", ""))
        extra = {"response_format": response_format} if response_format else {}
        return client.chat.completions.create(
            model=name, messages=messages, max_tokens=4000, temperature=0.0,
            extra_body={"provider": OPENROUTER_PROVIDER}, **extra).choices[0].message.content
    if re.match(r"(gpt-5|gpt-6|o\d)", name):
        extra = {"response_format": response_format} if response_format else {}
        return OpenAI().chat.completions.create(
            model=name, messages=messages, max_completion_tokens=6000,
            reasoning_effort="medium", **extra).choices[0].message.content
    extra = {"response_format": response_format} if response_format else {}
    return OpenAI().chat.completions.create(
        model=name, messages=messages, max_completion_tokens=max_tokens,
        temperature=0.0, **extra).choices[0].message.content


@dataclass(frozen=True)
class AdjudicatedClaim:
    """Everything needed to audit one decision without re-running anything."""

    frame: ClaimFrame
    gate: GateResult
    retrieval: RetrievalResult | None
    graph: GraphEvidence | None
    sentence_verdicts: tuple[SentenceVerdict, ...]
    verdict: ClaimVerdict


def judge_cache_fingerprint(model: str = JUDGE_MODEL, prompt_version: str = JUDGE_PROMPT_VERSION,
                            extra: dict | None = None) -> str:
    """Anything that changes what the judge DECIDES must change the fingerprint, or a cached
    answer from a different judge would be served silently -- the config-drift shape this
    project has been bitten by three times."""
    payload = {"model": model, "prompt_version": prompt_version,
               "cache_schema": CACHE_SCHEMA_VERSION, **(extra or {})}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def sentence_hash(text: str) -> str:
    """Content hash of the exact sentence a judgement was made about.

    Whitespace-normalised so a cosmetic reflow of the source narrative is not treated as new
    evidence, but any change to the WORDS is."""
    return hashlib.sha256(" ".join(str(text or "").split()).encode()).hexdigest()[:16]


def _cache_key(frame: ClaimFrame, record_id: str, sentence_text: str,
               tier: str | None = None) -> str:
    """Keyed on the SLOTS, the record id AND the sentence's content hash.

    Two claims asserting the same thing about the same sentence have the same answer, and a
    re-run with different claim numbering must still hit -- hence slots rather than claim id.

    **The content hash closes this project's fourth instance of the config-drift shape.**
    `record_id` is deliberately stable across store rebuilds (`evidence_store.EvidenceRecord`
    derives it from the source row and sentence index, never from the text), which is what
    makes a citation survive regeneration -- and is exactly why it is NOT sufficient as a cache
    key. Rebuild the store from a newer DDInter release and a surviving `record_id` would serve
    a judgement made about text that has since changed, silently.

    The hash is in the KEY rather than the fingerprint on purpose: putting the store version in
    the fingerprint would invalidate every entry whenever any sentence anywhere changed. Keyed
    per sentence, only the entries whose own evidence moved become misses.

    **E5 profile judgements carry their own prompt version in the key.** They are asked under a
    different system prompt (`verdict._PROFILE_SYSTEM_PROMPT`). Putting that version into the
    GLOBAL fingerprint would have invalidated every DDInter judgement already cached -- re-billing
    them and, worse, re-rolling a non-deterministic judge under verdicts already reported. Keyed
    here, a profile-prompt change re-asks only profile questions. Non-E5 keys are byte-identical
    to before (`object_text` equals `object_mention` whenever no class phrase was recovered, and
    the only frames that recover one were previously unframeable and never judged)."""
    slots = json.dumps({
        "subject": frame.subject_mention, "object": frame.object_text,
        "action": frame.action, "direction": frame.effect_direction,
    }, sort_keys=True)
    tag = f"\x00profile:{PROFILE_PROMPT_VERSION}" if tier == TIER_E5_DRUG_PROFILE else ""
    return hashlib.sha256(
        f"{slots}\x00{record_id}\x00{sentence_hash(sentence_text)}{tag}".encode()
    ).hexdigest()[:24]


def adjudicate_claim(
    frame: ClaimFrame,
    store: EvidenceStore,
    graph_index: GraphEvidenceIndex | None = None,
    call_fn=call_gpt4o_judge,
    top_k: int = DEFAULT_TOP_K,
    judge_cache: dict | None = None,
    max_sentences: int | None = None,
    profile_store=None,
    label_store=None,
    judge_mode: str = "per_sentence",
    dsc_cache: dict | None = None,
) -> AdjudicatedClaim:
    """Adjudicate one claim. Makes at most `max_sentences` model calls, and often zero.

    `judge_mode="decomposed"` (2026-10-25) judges the claim in ONE call over all its sentences
    (`decomposed_judge`), answers cached in `dsc_cache`; the default per-sentence mode is unchanged.

    `max_sentences` bounds spend per claim. Defaults to no cap because retrieval already caps
    at `top_k`; a caller running a corpus may want it lower.

    `profile_store` enables tier E5 (single-drug claims against the drug's curated profile).
    Omitted, behaviour is exactly the pre-E5 pipeline, so earlier runs stay reproducible.

    `label_store` enables tier E1b (FDA-label pair sentences) for pairs DDInter does not hold;
    a label record then counts as a pair record for the gate, exactly as a DDInter one does."""
    has_pair = _has_pair_record(frame, store, label_store)
    gate = assess(frame, has_pair_record=has_pair)
    if not gate.adjudicable:
        return AdjudicatedClaim(
            frame, gate, None, None, (),
            ClaimVerdict(frame.claim_id, NOT_ASSESSABLE, None, "none",
                         note=f"{gate.reason}: {gate.note}"),
        )

    result = retrieve(frame, store, top_k=top_k, profile_store=profile_store,
                      label_store=label_store)

    graph = None
    if graph_index is not None:
        graph = graph_index.lookup(frame.subject_id, frame.subject_type,
                                   frame.object_id, frame.object_type)

    sentences = result.sentences[:max_sentences] if max_sentences else result.sentences
    verdicts: list[SentenceVerdict] = []
    if judge_mode == "decomposed":
        from src.adjudication import decomposed_judge
        verdicts, _ = decomposed_judge.judge_claim(frame, list(sentences), result.tier, call_fn,
                                                   dsc_cache)
        sentences = ()
    for s in sentences:
        key = _cache_key(frame, s.record_id, s.sentence, s.tier)
        if judge_cache is not None and key in judge_cache:
            # Citation quality AND referent checks are re-applied on the way OUT of the cache:
            # cached entries store post-processed slots, so a rule change would otherwise never
            # reach them. Passing the frame is what lets the referent rules apply to cached
            # judgements without re-billing a single call.
            verdicts.append(enforce_citation_quality(judge_cache[key], s.sentence, frame,
                                                      participants=(s.drug_1, s.drug_2)))
            continue
        v = judge_sentence(frame, s, call_fn=call_fn)
        if judge_cache is not None and not v.failed:
            # Failures are deliberately NOT cached: a timeout is not an answer, and caching it
            # would make an outage permanent for that claim.
            judge_cache[key] = v
        verdicts.append(v)

    verdict = combine(frame, result, verdicts,
                      graph_direct_edge=bool(graph and graph.direct))
    return AdjudicatedClaim(frame, gate, result, graph, tuple(verdicts), verdict)


def frames_from_linked_triples(rows) -> list[ClaimFrame]:
    """Build frames from Component 3's linked output (a DataFrame of the slice/corpus schema).

    Missing ids arrive from CSV as NaN, which `build_frame` coerces -- see `_clean_link`, and
    the measured defect behind it."""
    frames = []
    for r in rows.itertuples(index=False):
        frames.append(build_frame(
            f"{r.doc_id}:{r.triple_index}", r.doc_id, r.drug_a, r.drug_b,
            r.subject, r.relation, r.object,
            subject_link={"primekg_id": r.subject_id, "entity_type": r.subject_type,
                          "tier": r.subject_tier},
            object_link={"primekg_id": r.object_id, "entity_type": r.object_type,
                         "tier": r.object_tier},
        ))
    return frames


def _has_pair_record(frame: ClaimFrame, store: EvidenceStore, label_store=None) -> bool:
    if not store.records_for_pair(frame.drug_a, frame.drug_b).empty:
        return True
    return label_store is not None and \
        not label_store.records_for_pair(frame.drug_a, frame.drug_b).empty


def prefetch_decomposed(frames: list[ClaimFrame], store: EvidenceStore, dsc_cache: dict,
                        call_fn=call_gpt4o_judge, top_k: int = DEFAULT_TOP_K,
                        profile_store=None, label_store=None, workers: int = 8,
                        on_result=None) -> dict:
    """`prefetch_judgements` for `judge_mode="decomposed"`: one call per adjudicable claim with
    evidence, `workers` at a time, answers stored in `dsc_cache` (failures never cached)."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from src.adjudication import decomposed_judge as dj
    todo: dict = {}
    for f in frames:
        if not assess(f, has_pair_record=_has_pair_record(f, store, label_store)).adjudicable:
            continue
        r = retrieve(f, store, top_k=top_k, profile_store=profile_store, label_store=label_store)
        if r.sentences:
            k = dj.cache_key(f, r.sentences, r.tier)
            if k not in dsc_cache and k not in todo:
                todo[k] = (f, list(r.sentences), r.tier)
    stats = {"requested": len(todo), "answered": 0, "failed": 0}

    def work(k, f, sents, tier):
        try:
            return k, dj.ask(f, sents, tier, call_fn)
        except Exception:
            return k, None
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        for fut in as_completed([ex.submit(work, k, *v) for k, v in todo.items()]):
            k, ans = fut.result()
            if ans is None:
                stats["failed"] += 1
                continue
            dsc_cache[k] = ans
            stats["answered"] += 1
            if on_result is not None:
                on_result(k, ans)
    return stats


def prefetch_judgements(frames: list[ClaimFrame], store: EvidenceStore, judge_cache: dict,
                        call_fn=call_gpt4o_judge, top_k: int = DEFAULT_TOP_K,
                        profile_store=None, label_store=None, workers: int = 8,
                        on_result=None) -> dict:
    """Fill `judge_cache` with every judgement the run will need, `workers` calls at a time.

    **Why (2026-10-03).** The judge was called one sentence at a time: ~2-3 s of network latency
    each, so the 1,150-call routing check took ~45 minutes and the planned study (~9,000 calls
    per generator) would take ~7 hours. Latency, not compute, is the cost, and it parallelises.

    **Reproducibility is untouched, by construction.** This only FILLS THE CACHE. Adjudication
    then runs exactly as before -- sequential, in the frames' fixed order, every judgement served
    from the cache -- so verdicts cannot depend on the order calls happened to finish. Each call
    is independent (one claim, one sentence), so running them concurrently changes nothing a
    sequential run would not also be exposed to (judge non-determinism, documented elsewhere).

    Duplicate (claim, sentence) keys are asked once. Failures are not cached, exactly as in
    `adjudicate_claim`, so an outage is retried on the next run rather than made permanent.
    `on_result(key, verdict)` is called as each answer arrives, so a caller can persist it at
    once and an interrupted run loses nothing it paid for. All cache writes happen on the
    calling thread."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    todo: dict = {}
    for f in frames:
        if not assess(f, has_pair_record=_has_pair_record(f, store, label_store)).adjudicable:
            continue
        r = retrieve(f, store, top_k=top_k, profile_store=profile_store, label_store=label_store)
        for s in r.sentences:
            k = _cache_key(f, s.record_id, s.sentence, s.tier)
            if k not in judge_cache and k not in todo:
                todo[k] = (f, s)
    stats = {"requested": len(todo), "answered": 0, "failed": 0}
    if not todo:
        return stats

    def work(key, frame, sentence):
        return key, judge_sentence(frame, sentence, call_fn=call_fn)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futures = [ex.submit(work, k, f, s) for k, (f, s) in todo.items()]
        for fut in as_completed(futures):
            k, v = fut.result()
            if v.failed:
                stats["failed"] += 1
                continue
            judge_cache[k] = v
            stats["answered"] += 1
            if on_result is not None:
                on_result(k, v)
    return stats


def estimate_judge_calls(frames: list[ClaimFrame], store: EvidenceStore,
                         top_k: int = DEFAULT_TOP_K, profile_store=None,
                         label_store=None) -> dict:
    """Exact model-call count, computed with ZERO calls.

    Runs every deterministic stage and stops before the judge, so the spend is known before it
    is committed rather than extrapolated -- the same discipline the vertical slice used."""
    n_calls = adjudicable = reached = 0
    by_tier: dict[str, int] = {}
    for f in frames:
        if not assess(f, has_pair_record=_has_pair_record(f, store, label_store)).adjudicable:
            continue
        adjudicable += 1
        r = retrieve(f, store, top_k=top_k, profile_store=profile_store,
                     label_store=label_store)
        by_tier[r.tier] = by_tier.get(r.tier, 0) + 1
        if r.found:
            reached += 1
            n_calls += len(r.sentences)
    return {"frames": len(frames), "adjudicable": adjudicable, "reached_text_evidence": reached,
            "judge_calls": n_calls, "by_tier": by_tier}
