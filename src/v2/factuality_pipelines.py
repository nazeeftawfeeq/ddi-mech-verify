"""Phase 3 claim-level factuality pipelines: FActScore, MedScore, VeriScore, SAFE (v2).

All four published paradigms use OpenAI `gpt-4o-mini` (`temperature=0.0`, `$0.15/$0.60` per 1M
tokens) for controlled comparison against Phase 2's `gpt4o_mini_holistic`:
  1. `factscore_binary` (Min et al., EMNLP 2023)
  2. `medscore_grounded`, `medscore_internal`, `medscore_decompose` (Huang et al., ACL 2026)
  3. `veriscore_filter`, `veriscore_verify`, `veriscore_decompose` (Song et al., EMNLP 2024)
  4. `safe_iterative` (Wei et al., NeurIPS 2024; offline-first local pool + cached PubMed fallback)

Design guarantees:
  - Append-only JSONL caching (`phase3_pipelines_cache.jsonl` & `phase3_safe_search_cache.jsonl`).
  - Failed/malformed calls are retried and NEVER cached.
  - Hard `estimate_only=True` guarantee: zero OpenAI client instantiation and zero API/HTTP calls.
  - SAFE applies Phase 2's exact anti-contamination filter (`is_contaminated_article`) and replays
    cached PubMed queries offline with zero HTTP calls.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.adjudication.evidence_store import split_sentences
from src.extraction.atomic.json_utils import parse_json_object
from src.v2.checkers import _CORE_METRIC_COLUMNS, CheckerTask
from src.v2.pubmed_retrieval import (
    MAX_PUBMED_SENT_LEN,
    MIN_PUBMED_SENT_LEN,
    PubMedEPMCClient,
    PubMedFetchConfig,
    PubMedRawCache,
    is_contaminated_article,
)
from src.v2.retrieval import bm25_scores, normalize_sentence_key, tokenize

PIPELINE_MODEL = "gpt-4o-mini"
GPT4O_MINI_PRICE_IN_PER_1M = 0.15
GPT4O_MINI_PRICE_OUT_PER_1M = 0.60

CLOSED_BOOK_SHA256 = "closed_book_none"
FILTER_SHA256 = "verifiability_filter"
SAFE_DYNAMIC_SHA256 = "safe_dynamic_search"

PROMPT_VERSION_FACTSCORE = "fs_v1"
PROMPT_VERSION_MEDSCORE_GROUNDED = "ms_g_v1"
PROMPT_VERSION_MEDSCORE_INTERNAL = "ms_int_v1"
PROMPT_VERSION_MEDSCORE_DECOMPOSE = "ms_dec_v1"
PROMPT_VERSION_VERISCORE_FILTER = "vs_filt_v1"
PROMPT_VERSION_VERISCORE_VERIFY = "vs_ver_v1"
PROMPT_VERSION_VERISCORE_DECOMPOSE = "vs_dec_v1"
PROMPT_VERSION_SAFE = "safe_v1"

SAFE_MAX_STEPS = 3
SAFE_MAX_COLLECTED_SENTS = 12
SAFE_TOP_SENTS_PER_STEP = 4
SAFE_MIN_LOCAL_HITS_BEFORE_LIVE = 2
SAFE_LIVE_RETMAX = 8

_WS_RE = re.compile(r"\s+")

PIPELINES_EVAL_COLUMNS: tuple[str, ...] = (
    "experiment",
    "pipeline_id",
    "model_name",
    "evidence_regime",
    "eval_split",
    "weight_col",
    *_CORE_METRIC_COLUMNS,
    "delta_cov_vs_gpt61_k1",
    "mcnemar_p_vs_gpt61_k1",
    "delta_prec_vs_gpt61_k1",
    "verifiable_filter_f1",
    "mean_safe_steps",
    "checker_sec_per_claim",
    "cost_usd_per_1k",
)

EXPLANATION_LEVEL_COLUMNS: tuple[str, ...] = (
    "pipeline_id",
    "pair_id",
    "generator",
    "stratum",
    "n_claims_extracted",
    "n_claims_verifiable",
    "verifiable_rate",
    "n_claims_supported",
    "n_claims_contradicted",
    "explanation_support_rate",
    "explanation_contradiction_rate",
    "cost_usd",
    "latency_sec",
)


def make_pipeline_cache_key(
    pipeline_id: str,
    prompt_version: str,
    item_id: str,
    evidence_sha256: str,
) -> str:
    payload = f"{pipeline_id}|{prompt_version}|{item_id}|{evidence_sha256}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


@dataclass(frozen=True)
class PipelineRecord:
    """Generic persisted output record for Phase 3 factuality pipelines."""

    cache_key: str
    pipeline_id: str
    prompt_version: str
    item_id: str
    evidence_sha256: str
    verdict: str = "INSUFFICIENT"  # "SUPPORTED", "CONTRADICTED", "INSUFFICIENT", or ""
    verifiable: bool | None = None
    claims: tuple[str, ...] = ()
    reasoning: str = ""
    extra: dict[str, Any] = field(default_factory=dict)
    latency_sec: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    timestamp: str = ""
    failed: bool = False

    def to_cache_dict(self) -> dict[str, Any]:
        return {
            "cache_key": self.cache_key,
            "pipeline_id": self.pipeline_id,
            "prompt_version": self.prompt_version,
            "item_id": self.item_id,
            "evidence_sha256": self.evidence_sha256,
            "verdict": self.verdict,
            "verifiable": self.verifiable,
            "claims": list(self.claims),
            "reasoning": self.reasoning,
            "extra": dict(self.extra),
            "latency_sec": float(self.latency_sec),
            "input_tokens": int(self.input_tokens),
            "output_tokens": int(self.output_tokens),
            "cost_usd": float(self.cost_usd),
            "timestamp": self.timestamp or dt.datetime.now(dt.timezone.utc).isoformat(),
        }

    @classmethod
    def from_cache_dict(cls, rec: dict[str, Any]) -> "PipelineRecord":
        return cls(
            cache_key=str(rec["cache_key"]),
            pipeline_id=str(rec["pipeline_id"]),
            prompt_version=str(rec["prompt_version"]),
            item_id=str(rec["item_id"]),
            evidence_sha256=str(rec["evidence_sha256"]),
            verdict=str(rec.get("verdict", "")),
            verifiable=(None if rec.get("verifiable") is None else bool(rec["verifiable"])),
            claims=tuple(str(c) for c in (rec.get("claims") or ())),
            reasoning=str(rec.get("reasoning", "")),
            extra=dict(rec.get("extra") or {}),
            latency_sec=float(rec.get("latency_sec", 0.0)),
            input_tokens=int(rec.get("input_tokens", 0)),
            output_tokens=int(rec.get("output_tokens", 0)),
            cost_usd=float(rec.get("cost_usd", 0.0)),
            timestamp=str(rec.get("timestamp", "")),
            failed=False,
        )


class PipelineCache:
    """Thread-safe append-only JSONL cache for Phase 3 factuality pipelines; never caches failures."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._store: dict[str, PipelineRecord] = {}
        if self.path.exists():
            with self.path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    rec = PipelineRecord.from_cache_dict(json.loads(line))
                    self._store[rec.cache_key] = rec

    def get(self, cache_key: str) -> PipelineRecord | None:
        with self._lock:
            return self._store.get(cache_key)

    def put(self, record: PipelineRecord) -> None:
        if record.failed:
            return
        with self._lock:
            self._store[record.cache_key] = record
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record.to_cache_dict(), ensure_ascii=False) + "\n")
                fh.flush()

    def __len__(self) -> int:
        with self._lock:
            return len(self._store)


# ---------------------------------------------------------------------------
# Prompt Builders & Strict Parsers (§7.1–7.4)
# ---------------------------------------------------------------------------


def _numbered_context(sentences: Sequence[str]) -> str:
    return "\n".join(f"[{i}] {s}" for i, s in enumerate(sentences, start=1))


def build_factscore_messages(claim_text: str, sentences: Sequence[str]) -> list[dict[str, str]]:
    prompt = (
        "Answer the question about drug interactions based ONLY on the given context. "
        f"Context:\n{_numbered_context(sentences)}\n\n"
        f"Input: {claim_text} True or False?\n"
        'Return ONLY JSON: {"label": "True"|"False", "reasoning": "<one sentence>"}'
    )
    return [{"role": "user", "content": prompt}]


def build_medscore_grounded_messages(claim_text: str, sentences: Sequence[str]) -> list[dict[str, str]]:
    system = (
        "You are a medical expert verifying whether a claim from a medical response is True "
        "based on the given medical evidence. If there is not enough evidence or you cannot "
        "verify the claim, output False. "
        'Return ONLY JSON: {"label": "True"|"False", "reasoning": "<one sentence>"}'
    )
    user = f"Medical Evidence:\n{_numbered_context(sentences)}\n\nClaim: {claim_text}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def build_medscore_internal_messages(claim_text: str) -> list[dict[str, str]]:
    system = (
        "You are a medical expert verifying a pharmacological claim. Rely exclusively on your "
        "own medical knowledge. If the claim is medically true, output True. If it is false "
        "or you are unable to verify it, output False. "
        'Return ONLY JSON: {"label": "True"|"False", "reasoning": "<one sentence>"}'
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": f"Claim: {claim_text}"}]


def build_medscore_decompose_messages(
    explanation_text: str,
    drug_a: str = "",
    drug_b: str = "",
) -> list[dict[str, str]]:
    system = (
        "You are a medical factuality decomposer (MedScore). Break the drug-interaction explanation "
        "into self-contained, condition-preserving atomic medical claims. Resolve pronouns using the "
        "drug names and preserve pharmacological qualifiers (such as inhibition, induction, substrate, "
        "or dosage conditions). Return ONLY JSON: {\"claims\": [\"<atomic claim 1>\", ...]}"
    )
    header = f"Drug pair: {drug_a} and {drug_b}\n" if (drug_a or drug_b) else ""
    user = f"{header}Explanation:\n{explanation_text}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def build_veriscore_filter_messages(claim_text: str) -> list[dict[str, str]]:
    system = (
        "You are a claim verifiability classifier (VeriScore). Classify whether the given "
        "drug-interaction claim is an objective, concrete, verifiable factual assertion checkable "
        "against biomedical references (`verifiable: true`), or whether it is vague, hedged, "
        "subjective, advice-only, or lacks a concrete factual predicate (`verifiable: false`). "
        'Return ONLY JSON: {"verifiable": true|false, "reasoning": "<one sentence>"}'
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": f"Claim: {claim_text}"}]


def build_veriscore_verify_messages(claim_text: str, sentences: Sequence[str]) -> list[dict[str, str]]:
    system = (
        "You are a biomedical fact verifier (VeriScore). Based ONLY on the provided evidence "
        "sentences, decide whether the claim is:\n"
        '  "supported"       - directly confirmed by the evidence\n'
        '  "contradicted"    - directly refuted or incompatible with the evidence\n'
        '  "not_enough_info" - not settled by the evidence\n'
        'Return ONLY JSON: {"verdict": "supported|contradicted|not_enough_info", "reasoning": "<one sentence>"}'
    )
    user = f"Evidence:\n{_numbered_context(sentences)}\n\nClaim: {claim_text}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def build_veriscore_decompose_messages(
    explanation_text: str,
    drug_a: str = "",
    drug_b: str = "",
) -> list[dict[str, str]]:
    system = (
        "You are a verifiable claim extractor (VeriScore). Extract ONLY verifiable, self-contained "
        "factual claims from the drug-interaction explanation. Resolve pronouns using context and "
        "omit vague, subjective, hedged monitoring advice, or non-verifiable remarks. "
        'Return ONLY JSON: {"verifiable_claims": ["<verifiable claim 1>", ...]}'
    )
    header = f"Drug pair: {drug_a} and {drug_b}\n" if (drug_a or drug_b) else ""
    user = f"{header}Explanation:\n{explanation_text}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def build_safe_step_messages(
    claim_text: str,
    queries_issued: Sequence[str],
    collected_sentences: Sequence[str],
    step: int,
    max_steps: int = SAFE_MAX_STEPS,
) -> list[dict[str, str]]:
    must_conclude = step >= max_steps
    action_rule = (
        'This is the final step: you MUST set "action" to "conclude" and give your final verdict.'
        if must_conclude
        else (
            'If the collected evidence already settles the claim (supported or contradicted) or no '
            'further search will help, set "action": "conclude". Otherwise set "action": "search" '
            'and provide ONE concise biomedical search query (not repeating earlier queries).'
        )
    )
    system = (
        "You are SAFE (Search-Augmented Factuality Evaluator) checking one drug-interaction claim "
        "against biomedical evidence. Judge strictly from the collected evidence sentences.\n"
        f"{action_rule}\n"
        'Verdict options: "supported", "contradicted", or "insufficient".\n'
        'Return ONLY JSON: {"action": "search"|"conclude", "search_query": "<concise query or empty>", '
        '"verdict": "supported|contradicted|insufficient", "reasoning": "<one sentence>"}'
    )
    user = json.dumps(
        {
            "claim": claim_text,
            "step": step,
            "max_steps": max_steps,
            "queries_issued": list(queries_issued),
            "collected_evidence": list(collected_sentences),
        },
        ensure_ascii=False,
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def parse_binary_true_false(raw_text: str) -> tuple[bool, str] | None:
    parsed = parse_json_object(raw_text)
    if not parsed or "label" not in parsed:
        return None
    val = parsed.get("label")
    if isinstance(val, bool):
        is_true = val
    else:
        s = str(val).strip().lower()
        if s in ("true", "yes", "supported", "1"):
            is_true = True
        elif s in ("false", "no", "not_supported", "unsupported", "insufficient", "0"):
            is_true = False
        else:
            return None
    return (is_true, str(parsed.get("reasoning", "") or ""))


def parse_verifiability_response(raw_text: str) -> tuple[bool, str] | None:
    parsed = parse_json_object(raw_text)
    if not parsed:
        return None
    if "verifiable" in parsed:
        val = parsed.get("verifiable")
    elif "label" in parsed:
        val = parsed.get("label")
    else:
        return None
    if isinstance(val, bool):
        verifiable = val
    else:
        s = str(val).strip().lower()
        if s in ("true", "verifiable", "yes", "1"):
            verifiable = True
        elif s in ("false", "unverifiable", "not_verifiable", "no", "0"):
            verifiable = False
        else:
            return None
    return (verifiable, str(parsed.get("reasoning", "") or ""))


def parse_veriscore_verify_response(raw_text: str) -> tuple[str, str] | None:
    parsed = parse_json_object(raw_text)
    if not parsed:
        return None
    v = str(parsed.get("verdict", "") or parsed.get("label", "")).strip().lower()
    if v == "supported":
        return ("SUPPORTED", str(parsed.get("reasoning", "") or ""))
    if v == "contradicted":
        return ("CONTRADICTED", str(parsed.get("reasoning", "") or ""))
    if v in ("not_enough_info", "insufficient", "neutral", "unverifiable"):
        return ("INSUFFICIENT", str(parsed.get("reasoning", "") or ""))
    return None


def parse_decomposed_claims(raw_text: str, preferred_key: str = "claims") -> list[str] | None:
    text = str(raw_text or "").strip()
    if not text:
        return None
    parsed = parse_json_object(text)
    raw_list: Any = None
    if parsed is not None:
        for k in (preferred_key, "claims", "verifiable_claims", "facts", "atomic_claims"):
            if k in parsed and isinstance(parsed[k], list):
                raw_list = parsed[k]
                break
    elif text.startswith("["):
        try:
            cand = json.loads(text)
            if isinstance(cand, list):
                raw_list = cand
        except json.JSONDecodeError:
            raw_list = None
    if raw_list is None:
        return None
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in raw_list:
        s = _WS_RE.sub(" ", str(item or "").strip())
        if not s:
            continue
        k = s.lower()
        if k not in seen:
            seen.add(k)
            cleaned.append(s)
    return cleaned


def parse_safe_step_response(raw_text: str) -> tuple[str, str, str, str] | None:
    parsed = parse_json_object(raw_text)
    if not parsed:
        return None
    action = str(parsed.get("action", "")).strip().lower()
    if action not in ("search", "conclude"):
        return None
    query = _WS_RE.sub(" ", str(parsed.get("search_query", "") or "")).strip()
    v_raw = str(parsed.get("verdict", "insufficient") or "insufficient").strip().lower()
    if v_raw == "supported":
        verdict = "SUPPORTED"
    elif v_raw == "contradicted":
        verdict = "CONTRADICTED"
    elif v_raw in ("insufficient", "not_enough_info", "unknown", ""):
        verdict = "INSUFFICIENT"
    else:
        return None
    reasoning = str(parsed.get("reasoning", "") or "")
    return (action, query, verdict, reasoning)


# ---------------------------------------------------------------------------
# OpenAI gpt-4o-mini Low-Level Helper
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LLMCallResult:
    raw_text: str
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_sec: float = 0.0
    failed: bool = False
    error: str = ""


LLMCallable = Callable[[list[dict[str, str]], int], LLMCallResult]


def make_openai_4o_mini_caller(client: Any) -> LLMCallable:
    """Create a retry-safe `gpt-4o-mini` (`temperature=0.0`) callable around an OpenAI client."""

    def _call(messages: list[dict[str, str]], max_tokens: int = 300) -> LLMCallResult:
        last_err = ""
        for attempt in range(3):
            t0 = time.perf_counter()
            try:
                resp = client.chat.completions.create(
                    model=PIPELINE_MODEL,
                    messages=messages,
                    max_completion_tokens=int(max_tokens),
                    temperature=0.0,
                )
                lat = time.perf_counter() - t0
                raw_text = (resp.choices[0].message.content or "").strip()
                usage = getattr(resp, "usage", None)
                in_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
                out_tok = int(getattr(usage, "completion_tokens", 0) or 0)
                cost = (
                    in_tok * GPT4O_MINI_PRICE_IN_PER_1M + out_tok * GPT4O_MINI_PRICE_OUT_PER_1M
                ) / 1_000_000.0
                return LLMCallResult(
                    raw_text=raw_text,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    cost_usd=float(cost),
                    latency_sec=lat,
                    failed=False,
                )
            except Exception as exc:
                last_err = str(exc)[:200]
                if attempt < 2:
                    time.sleep(1.5 * (attempt + 1))
        return LLMCallResult(raw_text="", failed=True, error=last_err)

    return _call


def _estimate_tokens(messages: Sequence[dict[str, str]]) -> int:
    return max(1, len(json.dumps(list(messages), ensure_ascii=False)) // 4)


def _usd_4o_mini(in_tokens: int, out_tokens: int) -> float:
    return float(
        (in_tokens * GPT4O_MINI_PRICE_IN_PER_1M + out_tokens * GPT4O_MINI_PRICE_OUT_PER_1M)
        / 1_000_000.0
    )


# ---------------------------------------------------------------------------
# Hybrid Offline-First SAFE Search Tool (§7.4)
# ---------------------------------------------------------------------------


class SafeSearchTool:
    """Offline-first local pool BM25 search + rate-limited cached PubMed fallback for SAFE."""

    def __init__(
        self,
        search_cache_path: Path | str,
        *,
        pubmed_client: PubMedEPMCClient | None = None,
        offline_only: bool = False,
        retmax: int = SAFE_LIVE_RETMAX,
    ):
        self.search_cache = PubMedRawCache(search_cache_path)
        self.pubmed_client = pubmed_client or PubMedEPMCClient(
            cache=self.search_cache, config=PubMedFetchConfig()
        )
        self.offline_only = offline_only
        self.retmax = int(retmax)

    @property
    def http_requests_made(self) -> int:
        return int(self.pubmed_client.http_requests_made)

    def _rank_sentences(
        self,
        query: str,
        candidates: Sequence[str],
        exclude_keys: set[str],
        top_k: int,
    ) -> list[str]:
        novel: list[str] = []
        seen_local: set[str] = set()
        for sent in candidates:
            clean = _WS_RE.sub(" ", str(sent or "").strip())
            if not clean:
                continue
            nk = normalize_sentence_key(clean)
            if nk in exclude_keys or nk in seen_local:
                continue
            seen_local.add(nk)
            novel.append(clean)
        if not novel:
            return []
        q_toks = tokenize(query)
        if not q_toks:
            return novel[:top_k]
        docs = [tokenize(s) for s in novel]
        scores = bm25_scores(q_toks, docs)
        order = sorted(range(len(novel)), key=lambda i: (-scores[i], i))
        positive = [novel[i] for i in order if scores[i] > 0.0][:top_k]
        if positive:
            return positive
        return [novel[i] for i in order[:top_k]]

    def _search_pubmed_cached(
        self,
        query: str,
        exclude_keys: set[str],
        top_k: int,
    ) -> tuple[list[str], int]:
        """Search PubMed using `search_cache` (0 HTTP on cache hit) with anti-contamination."""
        from src.v2.pubmed_retrieval import compute_query_hash

        norm_q = _WS_RE.sub(" ", query.strip())
        qh = compute_query_hash("pubmed", "safe", norm_q)
        rec = self.search_cache.get(qh)
        if rec is None:
            if self.offline_only:
                return [], 0
            rec = self.pubmed_client.search_pubmed(norm_q, "safe", retmax=self.retmax)

        sents: list[str] = []
        contam_dropped = 0
        for art in rec.get("articles", []):
            title = str(art.get("title", "") or "")
            abstract = str(art.get("abstract", "") or "")
            if is_contaminated_article(title, abstract):
                contam_dropped += 1
                continue
            for sent_text, _, _ in split_sentences(abstract):
                clean = _WS_RE.sub(" ", sent_text.strip())
                if MIN_PUBMED_SENT_LEN <= len(clean) <= MAX_PUBMED_SENT_LEN:
                    sents.append(clean)
        ranked = self._rank_sentences(norm_q, sents, exclude_keys, top_k=top_k)
        return ranked, contam_dropped

    def search(
        self,
        query: str,
        local_pool: Sequence[str],
        exclude_keys: set[str],
        *,
        allow_live_pubmed: bool = True,
        top_k: int = SAFE_TOP_SENTS_PER_STEP,
    ) -> dict[str, Any]:
        """Run local BM25 search first; supplement with cached PubMed if `< 2` local hits."""
        local_hits: list[str] = []
        if local_pool:
            novel = []
            seen: set[str] = set()
            for s in local_pool:
                c = _WS_RE.sub(" ", str(s or "").strip())
                nk = normalize_sentence_key(c)
                if c and nk not in exclude_keys and nk not in seen:
                    seen.add(nk)
                    novel.append(c)
            if novel:
                q_toks = tokenize(query)
                docs = [tokenize(s) for s in novel]
                scores = bm25_scores(q_toks, docs) if q_toks else [0.0] * len(novel)
                order = sorted(range(len(novel)), key=lambda i: (-scores[i], i))
                local_hits = [novel[i] for i in order if scores[i] > 0.0][:top_k]

        live_hits: list[str] = []
        contam_dropped = 0
        if allow_live_pubmed and len(local_hits) < SAFE_MIN_LOCAL_HITS_BEFORE_LIVE:
            local_keys = {normalize_sentence_key(s) for s in local_hits}
            live_hits, contam_dropped = self._search_pubmed_cached(
                query,
                exclude_keys=exclude_keys | local_keys,
                top_k=max(1, top_k - len(local_hits)),
            )

        return {
            "local_hits": local_hits,
            "live_hits": live_hits,
            "combined": local_hits + live_hits,
            "contamination_filtered": contam_dropped,
        }


# ---------------------------------------------------------------------------
# Pipeline Runners (With Strict `--estimate-only` Zero-Call Guarantee)
# ---------------------------------------------------------------------------


def _empty_pipeline_record(
    pipeline_id: str,
    prompt_version: str,
    item_id: str,
    evidence_sha256: str,
    verifiable: bool | None = None,
) -> PipelineRecord:
    return PipelineRecord(
        cache_key=make_pipeline_cache_key(pipeline_id, prompt_version, item_id, evidence_sha256),
        pipeline_id=pipeline_id,
        prompt_version=prompt_version,
        item_id=item_id,
        evidence_sha256=evidence_sha256,
        verdict="INSUFFICIENT",
        verifiable=verifiable,
        reasoning="no_evidence",
        latency_sec=0.0,
        cost_usd=0.0,
        timestamp=dt.datetime.now(dt.timezone.utc).isoformat(),
        failed=False,
    )


def _resolve_llm_caller(custom_llm_fn: LLMCallable | None) -> LLMCallable:
    if custom_llm_fn is not None:
        return custom_llm_fn
    from dotenv import load_dotenv
    from openai import OpenAI

    load_dotenv()
    return make_openai_4o_mini_caller(OpenAI())


def _run_simple_llm_tasks(
    pipeline_id: str,
    prompt_version: str,
    items: Sequence[tuple[str, str, list[dict[str, str]], int]],  # (item_id, sha, msgs, max_tok)
    cache: PipelineCache,
    parser_fn: Callable[[str], tuple[str, bool | None, tuple[str, ...], str] | None],
    *,
    estimate_only: bool = False,
    est_out_tokens: int = 60,
    max_workers: int = 8,
    custom_llm_fn: LLMCallable | None = None,
) -> tuple[dict[str, PipelineRecord], dict[str, Any]]:
    """Shared cache-deduplicated executor for single-call pipeline stages."""
    unique_misses: dict[str, tuple[str, str, list[dict[str, str]], int]] = {}
    n_hits = 0
    for item_id, sha, msgs, max_tok in items:
        ck = make_pipeline_cache_key(pipeline_id, prompt_version, item_id, sha)
        if cache.get(ck) is not None:
            n_hits += 1
        elif ck not in unique_misses:
            unique_misses[ck] = (item_id, sha, msgs, max_tok)

    est_in = sum(_estimate_tokens(msgs) for _, _, msgs, _ in unique_misses.values())
    est_out = len(unique_misses) * int(est_out_tokens)
    est = {
        "pipeline_id": pipeline_id,
        "n_items": len(items),
        "n_cache_hits": n_hits,
        "n_unique_api_calls": len(unique_misses),
        "est_input_tokens": int(est_in),
        "est_output_tokens": int(est_out),
        "est_cost_usd": _usd_4o_mini(est_in, est_out),
    }
    if estimate_only:
        return {}, est

    failed_map: dict[str, PipelineRecord] = {}
    if unique_misses:
        llm_fn = _resolve_llm_caller(custom_llm_fn)

        def _work(ck: str, item_id: str, sha: str, msgs: list[dict[str, str]], max_tok: int) -> PipelineRecord:
            last_err = ""
            total_in = 0
            total_out = 0
            total_cost = 0.0
            total_lat = 0.0
            for attempt in range(2):
                res = llm_fn(msgs, max_tok)
                total_in += res.input_tokens
                total_out += res.output_tokens
                total_cost += res.cost_usd
                total_lat += res.latency_sec
                if res.failed:
                    last_err = res.error
                    continue
                parsed = parser_fn(res.raw_text)
                if parsed is not None:
                    verdict, verifiable, claims, reasoning = parsed
                    return PipelineRecord(
                        cache_key=ck,
                        pipeline_id=pipeline_id,
                        prompt_version=prompt_version,
                        item_id=item_id,
                        evidence_sha256=sha,
                        verdict=verdict,
                        verifiable=verifiable,
                        claims=claims,
                        reasoning=reasoning,
                        latency_sec=total_lat,
                        input_tokens=total_in,
                        output_tokens=total_out,
                        cost_usd=total_cost,
                        timestamp=dt.datetime.now(dt.timezone.utc).isoformat(),
                        failed=False,
                    )
                last_err = f"malformed_json: {res.raw_text[:120]}"
            return PipelineRecord(
                cache_key=ck,
                pipeline_id=pipeline_id,
                prompt_version=prompt_version,
                item_id=item_id,
                evidence_sha256=sha,
                verdict="",
                reasoning=f"pipeline_error: {last_err}",
                latency_sec=total_lat,
                input_tokens=total_in,
                output_tokens=total_out,
                cost_usd=total_cost,
                timestamp=dt.datetime.now(dt.timezone.utc).isoformat(),
                failed=True,
            )

        if custom_llm_fn is not None or max_workers <= 1:
            for ck, (item_id, sha, msgs, max_tok) in unique_misses.items():
                rec = _work(ck, item_id, sha, msgs, max_tok)
                if rec.failed:
                    failed_map[ck] = rec
                else:
                    cache.put(rec)
        else:
            completed = 0
            running_cost = 0.0
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futs = {
                    pool.submit(_work, ck, item_id, sha, msgs, max_tok): ck
                    for ck, (item_id, sha, msgs, max_tok) in unique_misses.items()
                }
                for fut in as_completed(futs):
                    rec = fut.result()
                    if rec.failed:
                        failed_map[rec.cache_key] = rec
                    else:
                        cache.put(rec)
                    completed += 1
                    running_cost += rec.cost_usd
                    if completed % 100 == 0 or completed == len(unique_misses):
                        print(
                            f"  [{pipeline_id}] {completed}/{len(unique_misses)} "
                            f"(cum_cost=${running_cost:.3f})",
                            flush=True,
                        )

    out_map: dict[str, PipelineRecord] = {}
    for item_id, sha, _, _ in items:
        ck = make_pipeline_cache_key(pipeline_id, prompt_version, item_id, sha)
        hit = cache.get(ck)
        if hit is not None:
            out_map[ck] = hit
        elif ck in failed_map:
            out_map[ck] = failed_map[ck]
    return out_map, est


def run_factscore_binary(
    tasks: Sequence[CheckerTask],
    cache: PipelineCache,
    *,
    estimate_only: bool = False,
    max_workers: int = 8,
    custom_llm_fn: LLMCallable | None = None,
) -> tuple[list[PipelineRecord], dict[str, Any]]:
    """Run FActScore-style binary verification over retrieved passages (empty packs abstain)."""
    items: list[tuple[str, str, list[dict[str, str]], int]] = []
    for task in tasks:
        if not task.sentences:
            continue
        sha = task.resolved_sha256()
        items.append((task.claim_id, sha, build_factscore_messages(task.claim_text, task.sentences), 160))

    def _parse(raw: str) -> tuple[str, bool | None, tuple[str, ...], str] | None:
        res = parse_binary_true_false(raw)
        if res is None:
            return None
        is_true, reasoning = res
        return ("SUPPORTED" if is_true else "INSUFFICIENT", None, (), reasoning)

    rec_map, est = _run_simple_llm_tasks(
        "factscore_binary",
        PROMPT_VERSION_FACTSCORE,
        items,
        cache,
        _parse,
        estimate_only=estimate_only,
        est_out_tokens=55,
        max_workers=max_workers,
        custom_llm_fn=custom_llm_fn,
    )
    if estimate_only:
        return [], est

    aligned: list[PipelineRecord] = []
    for task in tasks:
        sha = task.resolved_sha256()
        if not task.sentences:
            aligned.append(_empty_pipeline_record("factscore_binary", PROMPT_VERSION_FACTSCORE, task.claim_id, sha))
            continue
        ck = make_pipeline_cache_key("factscore_binary", PROMPT_VERSION_FACTSCORE, task.claim_id, sha)
        aligned.append(rec_map[ck])
    return aligned, est


def run_medscore_grounded(
    tasks: Sequence[CheckerTask],
    cache: PipelineCache,
    *,
    estimate_only: bool = False,
    max_workers: int = 8,
    custom_llm_fn: LLMCallable | None = None,
) -> tuple[list[PipelineRecord], dict[str, Any]]:
    """Run MedScore context-grounded binary medical verification (empty packs abstain)."""
    items: list[tuple[str, str, list[dict[str, str]], int]] = []
    for task in tasks:
        if not task.sentences:
            continue
        sha = task.resolved_sha256()
        items.append(
            (task.claim_id, sha, build_medscore_grounded_messages(task.claim_text, task.sentences), 160)
        )

    def _parse(raw: str) -> tuple[str, bool | None, tuple[str, ...], str] | None:
        res = parse_binary_true_false(raw)
        if res is None:
            return None
        is_true, reasoning = res
        return ("SUPPORTED" if is_true else "INSUFFICIENT", None, (), reasoning)

    rec_map, est = _run_simple_llm_tasks(
        "medscore_grounded",
        PROMPT_VERSION_MEDSCORE_GROUNDED,
        items,
        cache,
        _parse,
        estimate_only=estimate_only,
        est_out_tokens=55,
        max_workers=max_workers,
        custom_llm_fn=custom_llm_fn,
    )
    if estimate_only:
        return [], est

    aligned: list[PipelineRecord] = []
    for task in tasks:
        sha = task.resolved_sha256()
        if not task.sentences:
            aligned.append(
                _empty_pipeline_record("medscore_grounded", PROMPT_VERSION_MEDSCORE_GROUNDED, task.claim_id, sha)
            )
            continue
        ck = make_pipeline_cache_key("medscore_grounded", PROMPT_VERSION_MEDSCORE_GROUNDED, task.claim_id, sha)
        aligned.append(rec_map[ck])
    return aligned, est


def run_medscore_internal(
    tasks: Sequence[CheckerTask],
    cache: PipelineCache,
    *,
    estimate_only: bool = False,
    max_workers: int = 8,
    custom_llm_fn: LLMCallable | None = None,
) -> tuple[list[PipelineRecord], dict[str, Any]]:
    """Run MedScore internal-knowledge (closed-book) verification on all claims."""
    items = [
        (task.claim_id, CLOSED_BOOK_SHA256, build_medscore_internal_messages(task.claim_text), 160)
        for task in tasks
    ]

    def _parse(raw: str) -> tuple[str, bool | None, tuple[str, ...], str] | None:
        res = parse_binary_true_false(raw)
        if res is None:
            return None
        is_true, reasoning = res
        return ("SUPPORTED" if is_true else "INSUFFICIENT", None, (), reasoning)

    rec_map, est = _run_simple_llm_tasks(
        "medscore_internal",
        PROMPT_VERSION_MEDSCORE_INTERNAL,
        items,
        cache,
        _parse,
        estimate_only=estimate_only,
        est_out_tokens=55,
        max_workers=max_workers,
        custom_llm_fn=custom_llm_fn,
    )
    if estimate_only:
        return [], est

    return [
        rec_map[
            make_pipeline_cache_key(
                "medscore_internal", PROMPT_VERSION_MEDSCORE_INTERNAL, task.claim_id, CLOSED_BOOK_SHA256
            )
        ]
        for task in tasks
    ], est


def run_veriscore_filter_and_verify(
    tasks: Sequence[CheckerTask],
    cache: PipelineCache,
    *,
    estimate_only: bool = False,
    max_workers: int = 8,
    custom_llm_fn: LLMCallable | None = None,
) -> tuple[list[PipelineRecord], list[PipelineRecord], dict[str, Any]]:
    """Run VeriScore Stage-1 verifiability filter + Stage-2 3-way verifier.

    Claims classified `unverifiable` abstain immediately WITHOUT invoking Stage-2 verification.
    Returns `(filter_records, verify_records, combined_estimate)`.
    """
    filter_items = [
        (task.claim_id, FILTER_SHA256, build_veriscore_filter_messages(task.claim_text), 140)
        for task in tasks
    ]

    def _parse_filter(raw: str) -> tuple[str, bool | None, tuple[str, ...], str] | None:
        res = parse_verifiability_response(raw)
        if res is None:
            return None
        verifiable, reasoning = res
        return ("VERIFIABLE" if verifiable else "UNVERIFIABLE", verifiable, (), reasoning)

    filt_map, filt_est = _run_simple_llm_tasks(
        "veriscore_filter",
        PROMPT_VERSION_VERISCORE_FILTER,
        filter_items,
        cache,
        _parse_filter,
        estimate_only=estimate_only,
        est_out_tokens=45,
        max_workers=max_workers,
        custom_llm_fn=custom_llm_fn,
    )

    if estimate_only:
        # Upper-bound stage-2 estimate over all non-empty tasks not yet cached as unverifiable.
        ver_items_est: list[tuple[str, str, list[dict[str, str]], int]] = []
        for task in tasks:
            if not task.sentences:
                continue
            f_ck = make_pipeline_cache_key(
                "veriscore_filter", PROMPT_VERSION_VERISCORE_FILTER, task.claim_id, FILTER_SHA256
            )
            f_hit = cache.get(f_ck)
            if f_hit is not None and f_hit.verifiable is False:
                continue
            sha = task.resolved_sha256()
            ver_items_est.append(
                (task.claim_id, sha, build_veriscore_verify_messages(task.claim_text, task.sentences), 160)
            )
        _, ver_est = _run_simple_llm_tasks(
            "veriscore_verify",
            PROMPT_VERSION_VERISCORE_VERIFY,
            ver_items_est,
            cache,
            lambda _: None,
            estimate_only=True,
            est_out_tokens=55,
            max_workers=max_workers,
        )
        return [], [], {
            "pipeline_id": "veriscore_filter_verify",
            "n_unique_api_calls": filt_est["n_unique_api_calls"] + ver_est["n_unique_api_calls"],
            "est_input_tokens": filt_est["est_input_tokens"] + ver_est["est_input_tokens"],
            "est_output_tokens": filt_est["est_output_tokens"] + ver_est["est_output_tokens"],
            "est_cost_usd": filt_est["est_cost_usd"] + ver_est["est_cost_usd"],
            "filter_est": filt_est,
            "verify_est": ver_est,
        }

    filter_aligned = [
        filt_map[
            make_pipeline_cache_key(
                "veriscore_filter", PROMPT_VERSION_VERISCORE_FILTER, task.claim_id, FILTER_SHA256
            )
        ]
        for task in tasks
    ]

    # Stage 2 runs ONLY on tasks that passed verifiability gate AND have evidence sentences.
    ver_items: list[tuple[str, str, list[dict[str, str]], int]] = []
    for task, f_rec in zip(tasks, filter_aligned):
        if f_rec.verifiable is True and task.sentences:
            sha = task.resolved_sha256()
            ver_items.append(
                (task.claim_id, sha, build_veriscore_verify_messages(task.claim_text, task.sentences), 160)
            )

    def _parse_verify(raw: str) -> tuple[str, bool | None, tuple[str, ...], str] | None:
        res = parse_veriscore_verify_response(raw)
        if res is None:
            return None
        verdict, reasoning = res
        return (verdict, True, (), reasoning)

    ver_map, ver_est = _run_simple_llm_tasks(
        "veriscore_verify",
        PROMPT_VERSION_VERISCORE_VERIFY,
        ver_items,
        cache,
        _parse_verify,
        estimate_only=False,
        est_out_tokens=55,
        max_workers=max_workers,
        custom_llm_fn=custom_llm_fn,
    )

    verify_aligned: list[PipelineRecord] = []
    for task, f_rec in zip(tasks, filter_aligned):
        sha = task.resolved_sha256()
        if f_rec.verifiable is not True:
            verify_aligned.append(
                PipelineRecord(
                    cache_key=make_pipeline_cache_key(
                        "veriscore_verify", PROMPT_VERSION_VERISCORE_VERIFY, task.claim_id, sha
                    ),
                    pipeline_id="veriscore_verify",
                    prompt_version=PROMPT_VERSION_VERISCORE_VERIFY,
                    item_id=task.claim_id,
                    evidence_sha256=sha,
                    verdict="INSUFFICIENT",
                    verifiable=False,
                    reasoning="filtered_unverifiable",
                    latency_sec=f_rec.latency_sec,
                    cost_usd=f_rec.cost_usd,
                    timestamp=f_rec.timestamp,
                    failed=f_rec.failed,
                )
            )
            continue
        if not task.sentences:
            empty = _empty_pipeline_record(
                "veriscore_verify", PROMPT_VERSION_VERISCORE_VERIFY, task.claim_id, sha, verifiable=True
            )
            verify_aligned.append(
                PipelineRecord(
                    **{
                        **empty.__dict__,
                        "latency_sec": f_rec.latency_sec,
                        "cost_usd": f_rec.cost_usd,
                    }
                )
            )
            continue
        ck = make_pipeline_cache_key("veriscore_verify", PROMPT_VERSION_VERISCORE_VERIFY, task.claim_id, sha)
        v_rec = ver_map[ck]
        verify_aligned.append(
            PipelineRecord(
                cache_key=v_rec.cache_key,
                pipeline_id=v_rec.pipeline_id,
                prompt_version=v_rec.prompt_version,
                item_id=v_rec.item_id,
                evidence_sha256=v_rec.evidence_sha256,
                verdict=v_rec.verdict,
                verifiable=True,
                reasoning=v_rec.reasoning,
                latency_sec=v_rec.latency_sec + f_rec.latency_sec,
                input_tokens=v_rec.input_tokens + f_rec.input_tokens,
                output_tokens=v_rec.output_tokens + f_rec.output_tokens,
                cost_usd=v_rec.cost_usd + f_rec.cost_usd,
                timestamp=v_rec.timestamp,
                failed=v_rec.failed or f_rec.failed,
            )
        )

    combined_est = {
        "pipeline_id": "veriscore_filter_verify",
        "n_unique_api_calls": filt_est["n_unique_api_calls"] + ver_est["n_unique_api_calls"],
        "est_input_tokens": filt_est["est_input_tokens"] + ver_est["est_input_tokens"],
        "est_output_tokens": filt_est["est_output_tokens"] + ver_est["est_output_tokens"],
        "est_cost_usd": filt_est["est_cost_usd"] + ver_est["est_cost_usd"],
        "filter_est": filt_est,
        "verify_est": ver_est,
    }
    return filter_aligned, verify_aligned, combined_est


def run_explanation_decomposer(
    mode: str,  # "medscore" or "veriscore"
    explanations: Sequence[dict[str, str]],  # {"doc_id", "raw_text", "drug_a", "drug_b"}
    cache: PipelineCache,
    *,
    estimate_only: bool = False,
    max_workers: int = 8,
    custom_llm_fn: LLMCallable | None = None,
) -> tuple[list[PipelineRecord], dict[str, Any]]:
    """Decompose explanations into atomic claims via MedScore or VeriScore prompts."""
    if mode == "medscore":
        pid = "medscore_decompose"
        pv = PROMPT_VERSION_MEDSCORE_DECOMPOSE
        pref_key = "claims"
        build_fn = build_medscore_decompose_messages
    elif mode == "veriscore":
        pid = "veriscore_decompose"
        pv = PROMPT_VERSION_VERISCORE_DECOMPOSE
        pref_key = "verifiable_claims"
        build_fn = build_veriscore_decompose_messages
    else:
        raise ValueError(f"Unsupported decomposer mode: {mode!r}")

    items: list[tuple[str, str, list[dict[str, str]], int]] = []
    keys_order: list[tuple[str, str]] = []
    for ex in explanations:
        doc_id = str(ex["doc_id"])
        raw_text = str(ex["raw_text"])
        text_sha = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()[:24]
        msgs = build_fn(raw_text, str(ex.get("drug_a", "")), str(ex.get("drug_b", "")))
        items.append((doc_id, text_sha, msgs, 600))
        keys_order.append((doc_id, text_sha))

    def _parse(raw: str) -> tuple[str, bool | None, tuple[str, ...], str] | None:
        claims = parse_decomposed_claims(raw, preferred_key=pref_key)
        if claims is None:
            return None
        return ("DECOMPOSED", None, tuple(claims), "")

    rec_map, est = _run_simple_llm_tasks(
        pid,
        pv,
        items,
        cache,
        _parse,
        estimate_only=estimate_only,
        est_out_tokens=220,
        max_workers=max_workers,
        custom_llm_fn=custom_llm_fn,
    )
    if estimate_only:
        return [], est

    return [rec_map[make_pipeline_cache_key(pid, pv, doc_id, sha)] for doc_id, sha in keys_order], est


def run_safe_iterative(
    tasks: Sequence[CheckerTask],
    local_pools_by_claim: dict[str, Sequence[str]],
    cache: PipelineCache,
    search_tool: SafeSearchTool,
    *,
    allow_live_pubmed: bool = True,
    max_steps: int = SAFE_MAX_STEPS,
    estimate_only: bool = False,
    max_workers: int = 6,
    custom_llm_fn: LLMCallable | None = None,
) -> tuple[list[PipelineRecord], dict[str, Any]]:
    """Run SAFE-style iterative search-and-verify loop (`max_steps=3`) over local+PubMed search."""
    regime_sha = SAFE_DYNAMIC_SHA256 if allow_live_pubmed else "safe_frozen_local"
    unique_misses: dict[str, tuple[CheckerTask, str]] = {}
    n_hits = 0
    for task in tasks:
        sha = regime_sha if allow_live_pubmed else task.resolved_sha256()
        ck = make_pipeline_cache_key("safe_iterative", PROMPT_VERSION_SAFE, task.claim_id, sha)
        if cache.get(ck) is not None:
            n_hits += 1
        elif ck not in unique_misses:
            unique_misses[ck] = (task, sha)

    # Conservative expected calls: average ~2.3 steps/claim at ~550 input tokens and ~75 output tokens.
    avg_steps_est = 2.3
    est_calls = int(round(len(unique_misses) * avg_steps_est))
    est_in = int(est_calls * 550)
    est_out = int(est_calls * 75)
    est = {
        "pipeline_id": "safe_iterative",
        "n_items": len(tasks),
        "n_cache_hits": n_hits,
        "n_unique_claims_to_run": len(unique_misses),
        "n_unique_api_calls": est_calls,
        "est_input_tokens": est_in,
        "est_output_tokens": est_out,
        "est_cost_usd": _usd_4o_mini(est_in, est_out),
    }
    if estimate_only:
        return [], est

    failed_map: dict[str, PipelineRecord] = {}
    if unique_misses:
        llm_fn = _resolve_llm_caller(custom_llm_fn)

        def _run_one(ck: str, task: CheckerTask, sha: str) -> PipelineRecord:
            pool = list(local_pools_by_claim.get(task.claim_id, task.sentences))
            collected: list[str] = []
            collected_keys: set[str] = set()
            queries_issued: list[str] = []
            seen_queries: set[str] = set()
            n_local_hits = 0
            n_live_hits = 0
            contam_filtered = 0
            total_in = 0
            total_out = 0
            total_cost = 0.0
            total_lat = 0.0
            final_verdict = "INSUFFICIENT"
            final_reasoning = ""
            steps_used = 0
            had_failure = False

            for step in range(1, max_steps + 1):
                steps_used = step
                msgs = build_safe_step_messages(
                    task.claim_text, queries_issued, collected, step=step, max_steps=max_steps
                )
                parsed: tuple[str, str, str, str] | None = None
                last_err = ""
                for _attempt in range(2):
                    res = llm_fn(msgs, 220)
                    total_in += res.input_tokens
                    total_out += res.output_tokens
                    total_cost += res.cost_usd
                    total_lat += res.latency_sec
                    if res.failed:
                        last_err = res.error
                        continue
                    parsed = parse_safe_step_response(res.raw_text)
                    if parsed is not None:
                        break
                    last_err = f"malformed_json: {res.raw_text[:120]}"

                if parsed is None:
                    had_failure = True
                    final_reasoning = f"safe_step_error: {last_err}"
                    break

                action, query, verdict, reasoning = parsed
                final_verdict = verdict
                final_reasoning = reasoning

                if action == "conclude" or step >= max_steps:
                    break
                norm_q = query.strip().lower()
                if not norm_q or norm_q in seen_queries:
                    break

                seen_queries.add(norm_q)
                queries_issued.append(query)
                try:
                    sr = search_tool.search(
                        query,
                        local_pool=pool,
                        exclude_keys=collected_keys,
                        allow_live_pubmed=allow_live_pubmed,
                        top_k=SAFE_TOP_SENTS_PER_STEP,
                    )
                except Exception as exc:
                    had_failure = True
                    final_reasoning = f"safe_search_error: {str(exc)[:160]}"
                    break
                n_local_hits += len(sr["local_hits"])
                n_live_hits += len(sr["live_hits"])
                contam_filtered += int(sr["contamination_filtered"])
                for sent in sr["combined"]:
                    if len(collected) >= SAFE_MAX_COLLECTED_SENTS:
                        break
                    nk = normalize_sentence_key(sent)
                    if nk not in collected_keys:
                        collected_keys.add(nk)
                        collected.append(sent)

            return PipelineRecord(
                cache_key=ck,
                pipeline_id="safe_iterative",
                prompt_version=PROMPT_VERSION_SAFE,
                item_id=task.claim_id,
                evidence_sha256=sha,
                verdict=("" if had_failure else final_verdict),
                reasoning=final_reasoning,
                extra={
                    "n_steps_used": steps_used,
                    "n_queries_issued": len(queries_issued),
                    "queries_issued": queries_issued,
                    "n_local_hits": n_local_hits,
                    "n_live_pubmed_hits": n_live_hits,
                    "n_collected_sentences": len(collected),
                    "contamination_filtered": contam_filtered,
                },
                latency_sec=total_lat,
                input_tokens=total_in,
                output_tokens=total_out,
                cost_usd=total_cost,
                timestamp=dt.datetime.now(dt.timezone.utc).isoformat(),
                failed=had_failure,
            )

        if custom_llm_fn is not None or max_workers <= 1:
            for ck, (task, sha) in unique_misses.items():
                rec = _run_one(ck, task, sha)
                if rec.failed:
                    failed_map[ck] = rec
                else:
                    cache.put(rec)
        else:
            completed = 0
            running_cost = 0.0
            with ThreadPoolExecutor(max_workers=max_workers) as pool_exec:
                futs = {
                    pool_exec.submit(_run_one, ck, task, sha): ck
                    for ck, (task, sha) in unique_misses.items()
                }
                for fut in as_completed(futs):
                    rec = fut.result()
                    if rec.failed:
                        failed_map[rec.cache_key] = rec
                    else:
                        cache.put(rec)
                    completed += 1
                    running_cost += rec.cost_usd
                    if completed % 50 == 0 or completed == len(unique_misses):
                        print(
                            f"  [safe_iterative] {completed}/{len(unique_misses)} "
                            f"(cum_cost=${running_cost:.3f}, live_http={search_tool.http_requests_made})",
                            flush=True,
                        )

    aligned: list[PipelineRecord] = []
    for task in tasks:
        sha = regime_sha if allow_live_pubmed else task.resolved_sha256()
        ck = make_pipeline_cache_key("safe_iterative", PROMPT_VERSION_SAFE, task.claim_id, sha)
        hit = cache.get(ck)
        aligned.append(hit if hit is not None else failed_map[ck])
    return aligned, est
