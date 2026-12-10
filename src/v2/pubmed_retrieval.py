"""Task 8 — Free PubMed (NCBI E-utilities) & Europe PMC hybrid retrieval vs. curated sources (v2).

Design guarantees:
  - Strictly label-blind query construction using only `(drug_a, drug_b, subject, relation, object,
    claim_type, canonical_target)`.
  - Polite rate limiting (`<= 3 req/s` NCBI or `<= 8 req/s` with `NCBI_API_KEY`; `<= 5 req/s` EPMC)
    with exponential backoff on HTTP 429 / 5xx.
  - Safe XML parsing via `defusedxml.ElementTree` (never stdlib `xml.etree`).
  - Append-only JSONL raw cache (`pubmed_pmc_raw_cache.jsonl`) enabling 100% offline replay.
  - Anti-contamination filter removing benchmark self-references and logging filtered counts.
  - Four top-k regimes: `curated_only`, `pubmed_only`, `curated_plus_pubmed_joint`,
    `curated_fallback_pubmed`.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import defusedxml.ElementTree as ET
import pandas as pd
import requests

from src.adjudication.evidence_store import split_sentences
from src.adjudication.label_store import norm as norm_drug_name
from src.adjudication.label_store import strip_salt
from src.adjudication.normalisation import TargetKey, resolve as resolve_target
from src.v2.retrieval import (
    CandidateSentence,
    ClaimQueryInput,
    CuratedPool,
    EvidencePack,
    MedCPTBiEncoder,
    MedCPTCrossEncoder,
    RankedSentence,
    RetrievalConfig,
    bm25_query_tokens,
    bm25_scores,
    compute_evidence_sha256,
    normalize_sentence_key,
    rank_candidates_by_scores,
    rrf_fuse,
    tokenize,
)

NCBI_ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
NCBI_EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
EPMC_SEARCH_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
EPMC_FULLTEXT_URL_TMPL = "https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML"

PUBMED_REGIMES: tuple[str, ...] = (
    "curated_only",
    "pubmed_only",
    "curated_plus_pubmed_joint",
    "curated_fallback_pubmed",
)

MIN_PUBMED_SENT_LEN = 20
MAX_PUBMED_SENT_LEN = 1200
MAX_OA_ARTICLES_PER_PAIR = 5
MAX_OA_SENTS_PER_PMCID = 40
SALT_FALLBACK_MIN_HITS = 3
CLAIM_SUPP_POOL_THRESHOLD = 5

_CONTAMINATION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bddi[-\s]?faithfulness\b", re.IGNORECASE),
    re.compile(r"\bprimekg\b", re.IGNORECASE),
    re.compile(r"\bddinter\b", re.IGNORECASE),
)

_TARGET_SYNONYM_MAP: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("ABCB1", ("ABCB1", "P-gp", "P-glycoprotein", "MDR1")),
    ("ABCG2", ("ABCG2", "BCRP", "breast cancer resistance protein")),
    ("SLCO1B1", ("SLCO1B1", "OATP1B1")),
    ("SLCO1B3", ("SLCO1B3", "OATP1B3")),
    ("PTGS1", ("PTGS1", "COX-1", "cyclooxygenase-1")),
    ("PTGS2", ("PTGS2", "COX-2", "cyclooxygenase-2")),
    ("MAOA", ("MAOA", "MAO-A", "monoamine oxidase A")),
    ("MAOB", ("MAOB", "MAO-B", "monoamine oxidase B")),
    ("SLC47A1", ("SLC47A1", "MATE1")),
    ("SLC47A2", ("SLC47A2", "MATE2-K", "MATE2")),
    ("SLC6A2", ("SLC6A2", "norepinephrine transporter")),
    ("SLC6A4", ("SLC6A4", "SERT", "serotonin transporter")),
    ("SLC6A3", ("SLC6A3", "DAT", "dopamine transporter")),
)

_RETRY_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})
_WS_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class PubMedFetchConfig:
    """Immutable configuration for free PubMed + Europe PMC fetching."""

    pair_retmax: int = 25
    claim_retmax: int = 15
    max_oa_articles_per_pair: int = MAX_OA_ARTICLES_PER_PAIR
    max_oa_sents_per_pmcid: int = MAX_OA_SENTS_PER_PMCID
    ncbi_rps_no_key: float = 3.0
    ncbi_rps_with_key: float = 8.0
    epmc_rps: float = 5.0
    timeout_sec: float = 60.0
    max_retries: int = 4
    backoff_base_sec: float = 2.0
    ncbi_tool: str = "ddi-faithfulness-v2"
    ncbi_email: str = "ddi-faithfulness-v2@research.local"


@dataclass(frozen=True)
class PubMedEvidencePack:
    """Top-k ranked pack for Task 8 (`pubmed_evidence_packs.jsonl`)."""

    claim_id: str
    regime_id: str
    config_hash: str
    top_k: int
    pool_size_pubmed: int
    pool_size_curated: int
    n_oa_fulltext_sents: int
    evidence_sha256: str
    latency_ms: float
    sentences: tuple[RankedSentence, ...]

    def to_record(self) -> dict[str, Any]:
        return {
            "claim_id": self.claim_id,
            "regime_id": self.regime_id,
            "config_hash": self.config_hash,
            "top_k": int(self.top_k),
            "pool_size_pubmed": int(self.pool_size_pubmed),
            "pool_size_curated": int(self.pool_size_curated),
            "n_oa_fulltext_sents": int(self.n_oa_fulltext_sents),
            "evidence_sha256": self.evidence_sha256,
            "latency_ms": float(self.latency_ms),
            "sentences": [s.to_pubmed_dict() for s in self.sentences],
        }

    @classmethod
    def from_record(cls, rec: dict[str, Any]) -> "PubMedEvidencePack":
        sents = tuple(
            RankedSentence(
                rank=int(s["rank"]),
                record_id=str(s["record_id"]),
                sentence=str(s["sentence"]),
                score=float(s["score"]),
                stage1_score=None,
                stage2_score=None,
                tier=str(s.get("source_tier", "")),
                source_tier=str(s.get("source_tier", "")),
                pmid=str(s.get("pmid", "")),
                pmcid=str(s.get("pmcid", "")),
            )
            for s in rec.get("sentences", ())
        )
        return cls(
            claim_id=str(rec["claim_id"]),
            regime_id=str(rec["regime_id"]),
            config_hash=str(rec["config_hash"]),
            top_k=int(rec["top_k"]),
            pool_size_pubmed=int(rec.get("pool_size_pubmed", 0)),
            pool_size_curated=int(rec.get("pool_size_curated", 0)),
            n_oa_fulltext_sents=int(rec.get("n_oa_fulltext_sents", 0)),
            evidence_sha256=str(rec["evidence_sha256"]),
            latency_ms=float(rec.get("latency_ms", 0.0)),
            sentences=sents,
        )


@dataclass(frozen=True)
class PubMedClaimPool:
    """Deduplicated PubMed/PMC candidate sentences and fetch diagnostics for one claim."""

    claim_id: str
    candidates: tuple[CandidateSentence, ...]
    pubmed_articles_fetched: int
    epmc_articles_fetched: int
    epmc_oa_fulltext_articles: int
    n_oa_fulltext_sents: int
    contamination_filtered: int


class RateLimiter:
    """Simple monotonic rate limiter enforcing `>= 1 / max_per_second` between requests."""

    def __init__(
        self,
        max_per_second: float,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
    ):
        if max_per_second <= 0:
            raise ValueError("max_per_second must be positive")
        self.min_interval = 1.0 / float(max_per_second)
        self._clock = clock
        self._sleeper = sleeper
        self._last_ts: float | None = None
        self._lock = threading.Lock()

    def wait(self) -> float:
        """Sleep if needed to satisfy the minimum interval; returns slept seconds."""
        with self._lock:
            now = self._clock()
            slept = 0.0
            if self._last_ts is not None:
                elapsed = now - self._last_ts
                remaining = self.min_interval - elapsed
                if remaining > 0.0:
                    self._sleeper(remaining)
                    slept = remaining
                    now = self._clock()
            self._last_ts = now
            return slept


def compute_query_hash(source: str, query_kind: str, query_text: str) -> str:
    payload = f"{source}|{query_kind}|{query_text}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def is_contaminated_article(title: str, abstract: str) -> bool:
    """Return True if an article references benchmark/audit self-reference markers."""
    blob = f"{title or ''} {abstract or ''}"
    return any(pat.search(blob) is not None for pat in _CONTAMINATION_PATTERNS)


def _target_synonyms(target: TargetKey) -> list[str]:
    lookup = dict(_TARGET_SYNONYM_MAP)
    if target.canonical in lookup:
        return list(lookup[target.canonical])
    if target.family == "CYP" and target.specificity == "specific":
        iso = target.canonical[3:]
        return [target.canonical, f"CYP450 {iso}", f"cytochrome P450 {iso}"]
    if target.family == "CYP":
        return ["cytochrome P450", "CYP450"]
    terms = [target.canonical]
    if target.surface and target.surface.lower() != target.canonical.lower():
        terms.append(target.surface)
    return terms


def _clean_term(term: str) -> str:
    cleaned = _WS_RE.sub(" ", str(term or "").replace('"', "").strip())
    return cleaned


def _maybe_strip(name: str, use_salt_stripped: bool) -> str:
    cleaned = _clean_term(name)
    if not use_salt_stripped:
        return cleaned
    return _clean_term(strip_salt(cleaned)) or cleaned


def build_pair_queries(
    drug_a: str,
    drug_b: str,
    use_salt_stripped: bool = False,
) -> tuple[str, str]:
    """Build deterministic `(pubmed_query, epmc_query)` for a drug pair (alphabetized)."""
    a = _maybe_strip(drug_a, use_salt_stripped)
    b = _maybe_strip(drug_b, use_salt_stripped)
    first, second = sorted((a, b), key=lambda x: x.lower())
    pubmed_q = f'("{first}"[Title/Abstract] AND "{second}"[Title/Abstract])'
    epmc_q = f'TITLE_ABS:"{first}" AND TITLE_ABS:"{second}"'
    return pubmed_q, epmc_q


def build_claim_supplementary_queries(
    item: ClaimQueryInput,
    use_salt_stripped: bool = False,
) -> tuple[str, str, str] | None:
    """Build deterministic label-free supplementary `(query_kind, pubmed_query, epmc_query)`.

    Returns `None` for `pair_interaction` and `not_framed` claims so single-drug articles can
    never fabricate ungrounded pair claims.
    """
    ctype = str(item.claim_type or "not_framed")
    if ctype in ("pair_interaction", "not_framed"):
        return None

    if ctype == "metabolism_transport":
        obj_target = resolve_target(item.object)
        subj_target = resolve_target(item.subject)
        target = obj_target or subj_target
        if target is None:
            return None
        raw_drug = item.object if (subj_target is not None and obj_target is None) else item.subject
        drug = _maybe_strip(raw_drug or item.drug_a, use_salt_stripped)
        if not drug:
            return None
        syns = [_clean_term(s) for s in _target_synonyms(target) if _clean_term(s)]
        pm_or = " OR ".join(f'"{s}"[Title/Abstract]' for s in syns)
        epmc_or = " OR ".join(f'TITLE_ABS:"{s}"' for s in syns)
        pubmed_q = f'("{drug}"[Title/Abstract] AND ({pm_or}))'
        epmc_q = f'TITLE_ABS:"{drug}" AND ({epmc_or})'
        return ("claim_mt", pubmed_q, epmc_q)

    if ctype == "single_drug":
        drug = _maybe_strip(item.subject or item.drug_a, use_salt_stripped)
        if not drug:
            return None
        obj_tokens = tokenize(item.object or item.relation)
        salient = " ".join(obj_tokens[:4]).strip()
        if salient:
            pubmed_q = (
                f'("{drug}"[Title/Abstract] AND ("mechanism of action"[Title/Abstract] '
                f'OR "pharmacology"[Title/Abstract] OR "{salient}"[Title/Abstract]))'
            )
            epmc_q = (
                f'TITLE_ABS:"{drug}" AND (TITLE_ABS:"mechanism of action" '
                f'OR TITLE_ABS:"pharmacology" OR TITLE_ABS:"{salient}")'
            )
        else:
            pubmed_q = (
                f'("{drug}"[Title/Abstract] AND ("mechanism of action"[Title/Abstract] '
                f'OR "pharmacology"[Title/Abstract]))'
            )
            epmc_q = (
                f'TITLE_ABS:"{drug}" AND (TITLE_ABS:"mechanism of action" '
                f'OR TITLE_ABS:"pharmacology")'
            )
        return ("claim_sd", pubmed_q, epmc_q)

    return None


def parse_ncbi_efetch_xml(xml_text: str) -> list[dict[str, Any]]:
    """Safely parse NCBI `efetch.fcgi` XML via `defusedxml` into normalized article dicts."""
    if not xml_text or not xml_text.strip():
        return []
    root = ET.fromstring(xml_text)
    articles: list[dict[str, Any]] = []
    for art in root.findall(".//PubmedArticle"):
        pmid = "".join(art.findtext(".//MedlineCitation/PMID", default="")).strip()
        pmcid = ""
        doi = ""
        for aid in art.findall(".//PubmedData/ArticleIdList/ArticleId"):
            id_type = (aid.attrib.get("IdType") or "").lower()
            val = (aid.text or "").strip()
            if id_type == "pmc" and val:
                pmcid = val
            elif id_type == "doi" and val:
                doi = val

        title_el = art.find(".//Article/ArticleTitle")
        title = _WS_RE.sub(" ", "".join(title_el.itertext())).strip() if title_el is not None else ""

        year = (art.findtext(".//Article/Journal/JournalIssue/PubDate/Year") or "").strip()
        if not year:
            medline_date = (art.findtext(".//Article/Journal/JournalIssue/PubDate/MedlineDate") or "").strip()
            m = re.search(r"\b(19|20)\d{2}\b", medline_date)
            year = m.group(0) if m else ""

        abs_parts: list[str] = []
        for ab in art.findall(".//Article/Abstract/AbstractText"):
            txt = _WS_RE.sub(" ", "".join(ab.itertext())).strip()
            if txt:
                abs_parts.append(txt)
        abstract = " ".join(abs_parts).strip()

        articles.append(
            {
                "pmid": pmid,
                "pmcid": pmcid,
                "doi": doi,
                "title": title,
                "pub_year": year,
                "abstract": abstract,
                "is_open_access": bool(pmcid),
                "oa_sentences": [],
            }
        )
    return articles


def parse_epmc_search_json(payload: dict[str, Any]) -> tuple[int, list[dict[str, Any]]]:
    """Parse Europe PMC `/search?format=json&resultType=core` JSON into normalized articles."""
    hit_count = int(payload.get("hitCount", 0) or 0)
    raw_list = payload.get("resultList", {}).get("result", []) or []
    articles: list[dict[str, Any]] = []
    for rec in raw_list:
        abstract = _WS_RE.sub(" ", str(rec.get("abstractText", "") or "")).strip()
        abstract = re.sub(r"<[^>]+>", " ", abstract)
        abstract = _WS_RE.sub(" ", abstract).strip()
        title = _WS_RE.sub(" ", str(rec.get("title", "") or "")).strip()
        articles.append(
            {
                "pmid": str(rec.get("pmid", "") or "").strip(),
                "pmcid": str(rec.get("pmcid", "") or "").strip(),
                "doi": str(rec.get("doi", "") or "").strip(),
                "title": title,
                "pub_year": str(rec.get("pubYear", "") or "").strip(),
                "abstract": abstract,
                "is_open_access": str(rec.get("isOpenAccess", "")).upper() == "Y",
                "oa_sentences": [],
            }
        )
    return hit_count, articles


def _drug_mention_patterns(drug_names: Sequence[str]) -> list[re.Pattern[str]]:
    terms: set[str] = set()
    for name in drug_names:
        for variant in (norm_drug_name(name), strip_salt(name)):
            v = variant.strip()
            if len(v) >= 3:
                terms.add(v)
    return [re.compile(rf"(?<![a-z0-9]){re.escape(t)}(?![a-z0-9])", re.IGNORECASE) for t in sorted(terms)]


def parse_epmc_fulltext_xml(
    xml_text: str,
    drug_names: Sequence[str],
    max_sentences: int = MAX_OA_SENTS_PER_PMCID,
) -> list[dict[str, Any]]:
    """Parse Europe PMC `<body/sec>` XML via `defusedxml`, keeping drug-mentioning sentences.

    Applies abbreviation-safe `split_sentences`, length bounds `[20, 1200]`, drug-mention filter
    (original or salt-stripped name), and hard cap `max_sentences` (default 40 per PMCID).
    """
    if not xml_text or not xml_text.strip():
        return []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return []

    body = root.find(".//body")
    if body is None:
        return []

    patterns = _drug_mention_patterns(drug_names)
    if not patterns:
        return []

    sections = body.findall("./sec")
    if not sections:
        sections = [body]

    kept: list[dict[str, Any]] = []
    for sec_idx, sec in enumerate(sections):
        # Extract section paragraphs cleanly without merging titles directly into sentences.
        p_texts = [_WS_RE.sub(" ", "".join(p.itertext())).strip() for p in sec.findall(".//p")]
        sec_text = " ".join(t for t in p_texts if t)
        if not sec_text:
            continue
        for sent_idx, (sent, start, end) in enumerate(split_sentences(sec_text)):
            if not (MIN_PUBMED_SENT_LEN <= len(sent) <= MAX_PUBMED_SENT_LEN):
                continue
            if not any(pat.search(sent) for pat in patterns):
                continue
            kept.append(
                {
                    "sec_idx": sec_idx,
                    "sent_idx": sent_idx,
                    "sentence": sent,
                    "char_start": int(start),
                    "char_end": int(end),
                }
            )
            if len(kept) >= max_sentences:
                return kept
    return kept


class PubMedRawCache:
    """Append-only UTF-8 JSONL cache for PubMed & Europe PMC raw API responses."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self._records: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()
        if self.path.exists():
            with self.path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    self._records[str(rec["query_hash"])] = rec

    def get(self, query_hash: str) -> dict[str, Any] | None:
        with self._lock:
            return self._records.get(query_hash)

    def put(self, record: dict[str, Any]) -> None:
        qh = str(record["query_hash"])
        with self._lock:
            self._records[qh] = record
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                fh.flush()

    def __len__(self) -> int:
        with self._lock:
            return len(self._records)


class PubMedEPMCClient:
    """Rate-limited, cached client for NCBI E-utilities (PubMed) + Europe PMC REST API."""

    def __init__(
        self,
        cache: PubMedRawCache,
        config: PubMedFetchConfig | None = None,
        session: requests.Session | None = None,
        ncbi_api_key: str | None = None,
        sleeper: Callable[[float], None] = time.sleep,
    ):
        self.cache = cache
        self.config = config or PubMedFetchConfig()
        self._shared_session = session
        self._thread_local = threading.local()
        self.session = session or self._get_session()
        self.ncbi_api_key = (
            ncbi_api_key if ncbi_api_key is not None else os.environ.get("NCBI_API_KEY", "").strip()
        )
        self.ncbi_email = os.environ.get("NCBI_EMAIL", self.config.ncbi_email).strip() or self.config.ncbi_email
        self._sleeper = sleeper
        ncbi_rps = self.config.ncbi_rps_with_key if self.ncbi_api_key else self.config.ncbi_rps_no_key
        self._ncbi_limiter = RateLimiter(ncbi_rps, sleeper=sleeper)
        self._epmc_limiter = RateLimiter(self.config.epmc_rps, sleeper=sleeper)
        self._stats_lock = threading.Lock()
        self._inflight_guard = threading.Lock()
        self._inflight_locks: dict[str, threading.Lock] = {}
        self.http_requests_made: int = 0

    def _get_session(self) -> requests.Session:
        if self._shared_session is not None:
            return self._shared_session
        sess = getattr(self._thread_local, "session", None)
        if sess is None:
            sess = requests.Session()
            sess.headers.setdefault("User-Agent", "ddi-faithfulness-v2/1.0")
            self._thread_local.session = sess
        return sess

    def _query_lock(self, query_hash: str) -> threading.Lock:
        with self._inflight_guard:
            lk = self._inflight_locks.get(query_hash)
            if lk is None:
                lk = threading.Lock()
                self._inflight_locks[query_hash] = lk
            return lk

    def _get_with_retries(
        self,
        url: str,
        params: dict[str, Any] | None,
        limiter: RateLimiter,
    ) -> requests.Response:
        last_exc: Exception | None = None
        sess = self._get_session()
        for attempt in range(self.config.max_retries):
            limiter.wait()
            try:
                with self._stats_lock:
                    self.http_requests_made += 1
                resp = sess.get(url, params=params, timeout=self.config.timeout_sec)
                if resp.status_code in _RETRY_STATUS_CODES:
                    if attempt + 1 < self.config.max_retries:
                        self._sleeper(self.config.backoff_base_sec * (2 ** attempt))
                        continue
                resp.raise_for_status()
                return resp
            except requests.RequestException as exc:
                last_exc = exc
                if attempt + 1 < self.config.max_retries:
                    self._sleeper(self.config.backoff_base_sec * (2 ** attempt))
                    continue
                raise
        assert last_exc is not None
        raise last_exc

    def search_pubmed(self, query_text: str, query_kind: str, retmax: int) -> dict[str, Any]:
        """Run cached PubMed `esearch` + batched `efetch` (up to 25 PMIDs per call)."""
        qh = compute_query_hash("pubmed", query_kind, query_text)
        cached = self.cache.get(qh)
        if cached is not None:
            return cached
        with self._query_lock(qh):
            cached = self.cache.get(qh)
            if cached is not None:
                return cached

            params: dict[str, Any] = {
                "db": "pubmed",
                "term": query_text,
                "retmode": "json",
                "retmax": int(retmax),
                "sort": "relevance",
                "tool": self.config.ncbi_tool,
                "email": self.ncbi_email,
            }
            if self.ncbi_api_key:
                params["api_key"] = self.ncbi_api_key
            resp = self._get_with_retries(NCBI_ESEARCH_URL, params, self._ncbi_limiter)
            data = resp.json().get("esearchresult", {})
            pmids = [str(x) for x in data.get("idlist", [])]
            n_hits = int(data.get("count", len(pmids)) or 0)

            articles: list[dict[str, Any]] = []
            for i in range(0, len(pmids), 25):
                batch = pmids[i : i + 25]
                ef_params: dict[str, Any] = {
                    "db": "pubmed",
                    "id": ",".join(batch),
                    "retmode": "xml",
                    "tool": self.config.ncbi_tool,
                    "email": self.ncbi_email,
                }
                if self.ncbi_api_key:
                    ef_params["api_key"] = self.ncbi_api_key
                ef_resp = self._get_with_retries(NCBI_EFETCH_URL, ef_params, self._ncbi_limiter)
                articles.extend(parse_ncbi_efetch_xml(ef_resp.text))

            rec = {
                "query_hash": qh,
                "query_kind": query_kind,
                "source": "pubmed",
                "query_text": query_text,
                "fetched_at": dt.datetime.now(dt.timezone.utc).isoformat(),
                "n_hits_total": n_hits,
                "articles": articles,
            }
            self.cache.put(rec)
            return rec

    def search_epmc(self, query_text: str, query_kind: str, page_size: int) -> dict[str, Any]:
        """Run cached Europe PMC core search."""
        qh = compute_query_hash("epmc", query_kind, query_text)
        cached = self.cache.get(qh)
        if cached is not None:
            return cached
        with self._query_lock(qh):
            cached = self.cache.get(qh)
            if cached is not None:
                return cached

            # Europe PMC defaults to relevance ranking when `sort` is omitted; passing an explicit
            # `sort=RELEVANCE` causes EPMC's REST API to return HTTP 503.
            params = {
                "query": query_text,
                "format": "json",
                "resultType": "core",
                "pageSize": int(page_size),
            }
            resp = self._get_with_retries(EPMC_SEARCH_URL, params, self._epmc_limiter)
            n_hits, articles = parse_epmc_search_json(resp.json())
            rec = {
                "query_hash": qh,
                "query_kind": query_kind,
                "source": "epmc",
                "query_text": query_text,
                "fetched_at": dt.datetime.now(dt.timezone.utc).isoformat(),
                "n_hits_total": n_hits,
                "articles": articles,
            }
            self.cache.put(rec)
            return rec

    def fetch_epmc_fulltext(
        self,
        pmcid: str,
        pmid: str,
        doi: str,
        title: str,
        pub_year: str,
        drug_names: Sequence[str],
    ) -> dict[str, Any]:
        """Fetch and cache drug-filtered OA full-text sentences (max 40/PMCID) for one PMCID."""
        norm_pair = "|".join(sorted({norm_drug_name(d) for d in drug_names if d}))
        q_text = f"{pmcid}|{norm_pair}"
        qh = compute_query_hash("epmc_fulltext", "pair", q_text)
        cached = self.cache.get(qh)
        if cached is not None:
            return cached
        with self._query_lock(qh):
            cached = self.cache.get(qh)
            if cached is not None:
                return cached

            url = EPMC_FULLTEXT_URL_TMPL.format(pmcid=pmcid)
            oa_sents: list[dict[str, Any]] = []
            try:
                resp = self._get_with_retries(url, None, self._epmc_limiter)
                oa_sents = parse_epmc_fulltext_xml(
                    resp.text,
                    drug_names=drug_names,
                    max_sentences=self.config.max_oa_sents_per_pmcid,
                )
            except requests.RequestException as exc:
                # Non-200 or unavailable full-text XML should not crash a batch fetch; cache empty list
                # only on explicit 404 (permanent not-found), never on transient outages.
                rec = {
                    "query_hash": qh,
                    "query_kind": "pair",
                    "source": "epmc_fulltext",
                    "query_text": q_text,
                    "fetched_at": dt.datetime.now(dt.timezone.utc).isoformat(),
                    "n_hits_total": 0,
                    "articles": [],
                }
                if isinstance(exc, requests.HTTPError) and exc.response is not None and exc.response.status_code == 404:
                    self.cache.put(rec)
                return rec

            rec = {
                "query_hash": qh,
                "query_kind": "pair",
                "source": "epmc_fulltext",
                "query_text": q_text,
                "fetched_at": dt.datetime.now(dt.timezone.utc).isoformat(),
                "n_hits_total": len(oa_sents),
                "articles": [
                    {
                        "pmid": pmid,
                        "pmcid": pmcid,
                        "doi": doi,
                        "title": title,
                        "pub_year": pub_year,
                        "abstract": "",
                        "oa_sentences": oa_sents,
                    }
                ],
            }
            self.cache.put(rec)
            return rec

    def fetch_for_claim(self, item: ClaimQueryInput) -> PubMedClaimPool:
        """Fetch/replay PubMed + Europe PMC abstracts & OA full text for one claim."""
        # 1. Pair-level queries (with salt-stripped fallback if < 3 hits)
        pm_q, epmc_q = build_pair_queries(item.drug_a, item.drug_b, use_salt_stripped=False)
        pm_rec = self.search_pubmed(pm_q, "pair", retmax=self.config.pair_retmax)
        epmc_rec = self.search_epmc(epmc_q, "pair", page_size=self.config.pair_retmax)

        pm_articles = list(pm_rec.get("articles", []))
        epmc_articles = list(epmc_rec.get("articles", []))

        if len(pm_articles) < SALT_FALLBACK_MIN_HITS:
            pm_q_fb, _ = build_pair_queries(item.drug_a, item.drug_b, use_salt_stripped=True)
            if pm_q_fb.lower() != pm_q.lower():
                pm_fb = self.search_pubmed(pm_q_fb, "pair", retmax=self.config.pair_retmax)
                pm_articles.extend(pm_fb.get("articles", []))

        if len(epmc_articles) < SALT_FALLBACK_MIN_HITS:
            _, epmc_q_fb = build_pair_queries(item.drug_a, item.drug_b, use_salt_stripped=True)
            if epmc_q_fb.lower() != epmc_q.lower():
                epmc_fb = self.search_epmc(epmc_q_fb, "pair", page_size=self.config.pair_retmax)
                epmc_articles.extend(epmc_fb.get("articles", []))

        # 2. OA full-text for up to top 5 open-access EPMC articles for the pair
        oa_records: list[dict[str, Any]] = []
        seen_pmcids: set[str] = set()
        for art in epmc_articles:
            if len(seen_pmcids) >= self.config.max_oa_articles_per_pair:
                break
            pmcid = str(art.get("pmcid", "") or "").strip()
            if not pmcid or not art.get("is_open_access") or pmcid in seen_pmcids:
                continue
            if is_contaminated_article(str(art.get("title", "")), str(art.get("abstract", ""))):
                continue
            seen_pmcids.add(pmcid)
            ft_rec = self.fetch_epmc_fulltext(
                pmcid=pmcid,
                pmid=str(art.get("pmid", "")),
                doi=str(art.get("doi", "")),
                title=str(art.get("title", "")),
                pub_year=str(art.get("pub_year", "")),
                drug_names=(item.drug_a, item.drug_b),
            )
            oa_records.extend(ft_rec.get("articles", []))

        # 3. Supplementary claim-specific queries for metabolism_transport and single_drug
        supp = build_claim_supplementary_queries(item, use_salt_stripped=False)
        if supp is not None:
            q_kind, s_pm_q, s_epmc_q = supp
            s_pm = self.search_pubmed(s_pm_q, q_kind, retmax=self.config.claim_retmax)
            s_epmc = self.search_epmc(s_epmc_q, q_kind, page_size=self.config.claim_retmax)
            s_pm_arts = list(s_pm.get("articles", []))
            s_epmc_arts = list(s_epmc.get("articles", []))
            if len(s_pm_arts) < SALT_FALLBACK_MIN_HITS:
                supp_fb = build_claim_supplementary_queries(item, use_salt_stripped=True)
                if supp_fb is not None and supp_fb[1].lower() != s_pm_q.lower():
                    s_pm_arts.extend(
                        self.search_pubmed(supp_fb[1], q_kind, retmax=self.config.claim_retmax).get("articles", [])
                    )
            if len(s_epmc_arts) < SALT_FALLBACK_MIN_HITS:
                supp_fb = build_claim_supplementary_queries(item, use_salt_stripped=True)
                if supp_fb is not None and supp_fb[2].lower() != s_epmc_q.lower():
                    s_epmc_arts.extend(
                        self.search_epmc(supp_fb[2], q_kind, page_size=self.config.claim_retmax).get("articles", [])
                    )
            pm_articles.extend(s_pm_arts)
            epmc_articles.extend(s_epmc_arts)

        return build_pubmed_candidate_pool(
            claim_id=item.claim_id,
            drug_a=item.drug_a,
            drug_b=item.drug_b,
            pubmed_articles=pm_articles,
            epmc_articles=epmc_articles,
            oa_fulltext_articles=oa_records,
        )


def build_pubmed_candidate_pool(
    claim_id: str,
    drug_a: str,
    drug_b: str,
    pubmed_articles: Sequence[dict[str, Any]],
    epmc_articles: Sequence[dict[str, Any]],
    oa_fulltext_articles: Sequence[dict[str, Any]],
) -> PubMedClaimPool:
    """Convert raw articles into a deduplicated, contamination-filtered `PubMedClaimPool`."""
    contamination_filtered = 0
    seen_pmids: set[str] = set()
    seen_epmc_keys: set[str] = set()
    raw_cands: list[CandidateSentence] = []
    n_pm_clean = 0
    n_epmc_clean = 0
    n_oa_clean_articles = 0
    n_oa_sents = 0

    # 1. PubMed abstracts first (dedup by PMID)
    for art in pubmed_articles:
        title = str(art.get("title", ""))
        abstract = str(art.get("abstract", ""))
        if is_contaminated_article(title, abstract):
            contamination_filtered += 1
            continue
        pmid = str(art.get("pmid", "")).strip()
        if pmid:
            if pmid in seen_pmids:
                continue
            seen_pmids.add(pmid)
        n_pm_clean += 1
        if not abstract:
            continue
        for sent_idx, (sent, start, end) in enumerate(split_sentences(abstract)):
            if not (MIN_PUBMED_SENT_LEN <= len(sent) <= MAX_PUBMED_SENT_LEN):
                continue
            raw_cands.append(
                CandidateSentence(
                    record_id=f"pubmed:{pmid or 'nopmid'}:abstract:{sent_idx}",
                    sentence=sent,
                    tier="pubmed_abstract",
                    section="abstract",
                    drug_1=drug_a,
                    drug_2=drug_b,
                    char_start=int(start),
                    char_end=int(end),
                    source_tier="pubmed_abstract",
                    pmid=pmid,
                    pmcid=str(art.get("pmcid", "")),
                    doi=str(art.get("doi", "")),
                    pub_year=str(art.get("pub_year", "")),
                )
            )

    # 2. Europe PMC abstracts (dedup against PubMed by PMID first)
    for art in epmc_articles:
        title = str(art.get("title", ""))
        abstract = str(art.get("abstract", ""))
        if is_contaminated_article(title, abstract):
            contamination_filtered += 1
            continue
        pmid = str(art.get("pmid", "")).strip()
        pmcid = str(art.get("pmcid", "")).strip()
        if pmid and pmid in seen_pmids:
            continue
        ekey = pmid or pmcid or hashlib.sha256(f"{title}|{abstract}".encode("utf-8")).hexdigest()[:12]
        if ekey in seen_epmc_keys:
            continue
        seen_epmc_keys.add(ekey)
        if pmid:
            seen_pmids.add(pmid)
        n_epmc_clean += 1
        if not abstract:
            continue
        id_part = pmid or pmcid or ekey
        for sent_idx, (sent, start, end) in enumerate(split_sentences(abstract)):
            if not (MIN_PUBMED_SENT_LEN <= len(sent) <= MAX_PUBMED_SENT_LEN):
                continue
            raw_cands.append(
                CandidateSentence(
                    record_id=f"epmc:{id_part}:abstract:{sent_idx}",
                    sentence=sent,
                    tier="epmc_abstract",
                    section="abstract",
                    drug_1=drug_a,
                    drug_2=drug_b,
                    char_start=int(start),
                    char_end=int(end),
                    source_tier="epmc_abstract",
                    pmid=pmid,
                    pmcid=pmcid,
                    doi=str(art.get("doi", "")),
                    pub_year=str(art.get("pub_year", "")),
                )
            )

    # 3. Europe PMC OA full-text sentences
    seen_oa_pmcids: set[str] = set()
    for art in oa_fulltext_articles:
        title = str(art.get("title", ""))
        abstract = str(art.get("abstract", ""))
        if is_contaminated_article(title, abstract):
            contamination_filtered += 1
            continue
        pmcid = str(art.get("pmcid", "")).strip()
        if not pmcid or pmcid in seen_oa_pmcids:
            continue
        seen_oa_pmcids.add(pmcid)
        oa_list = art.get("oa_sentences", []) or []
        if oa_list:
            n_oa_clean_articles += 1
        for srec in oa_list:
            sent = str(srec.get("sentence", ""))
            if not (MIN_PUBMED_SENT_LEN <= len(sent) <= MAX_PUBMED_SENT_LEN):
                continue
            n_oa_sents += 1
            raw_cands.append(
                CandidateSentence(
                    record_id=f"epmc:{pmcid}:fulltext:{int(srec['sec_idx'])}:{int(srec['sent_idx'])}",
                    sentence=sent,
                    tier="epmc_fulltext",
                    section="fulltext",
                    drug_1=drug_a,
                    drug_2=drug_b,
                    char_start=int(srec.get("char_start", 0)),
                    char_end=int(srec.get("char_end", len(sent))),
                    source_tier="epmc_fulltext",
                    pmid=str(art.get("pmid", "")),
                    pmcid=pmcid,
                    doi=str(art.get("doi", "")),
                    pub_year=str(art.get("pub_year", "")),
                )
            )

    # Deduplicate sentences by normalized text (deterministic tie-break by record_id ascending)
    ordered = sorted(raw_cands, key=lambda c: c.record_id)
    seen_text: set[str] = set()
    deduped: list[CandidateSentence] = []
    for c in ordered:
        k = normalize_sentence_key(c.sentence)
        if not k or k in seen_text:
            continue
        seen_text.add(k)
        deduped.append(c)

    return PubMedClaimPool(
        claim_id=claim_id,
        candidates=tuple(deduped),
        pubmed_articles_fetched=n_pm_clean,
        epmc_articles_fetched=n_epmc_clean,
        epmc_oa_fulltext_articles=n_oa_clean_articles,
        n_oa_fulltext_sents=n_oa_sents,
        contamination_filtered=contamination_filtered,
    )


def merge_curated_and_pubmed_candidates(
    curated_candidates: Sequence[CandidateSentence],
    pubmed_candidates: Sequence[CandidateSentence],
) -> list[CandidateSentence]:
    """Union curated + PubMed/PMC pools, preferring curated on normalized text duplicates."""
    seen: set[str] = set()
    merged: list[CandidateSentence] = []
    for c in sorted(curated_candidates, key=lambda x: x.record_id):
        k = normalize_sentence_key(c.sentence)
        if not k or k in seen:
            continue
        seen.add(k)
        merged.append(c)
    for c in sorted(pubmed_candidates, key=lambda x: x.record_id):
        k = normalize_sentence_key(c.sentence)
        if not k or k in seen:
            continue
        seen.add(k)
        merged.append(c)
    return merged


def build_curated_fallback_pack(
    claim_id: str,
    curated_pack: EvidencePack,
    pubmed_pack: PubMedEvidencePack,
    config_hash: str,
) -> PubMedEvidencePack:
    """Apply `curated_fallback_pubmed`: keep curated whenever non-empty; else use PubMed."""
    if curated_pack.sentences:
        sents = tuple(
            RankedSentence(
                rank=s.rank,
                record_id=s.record_id,
                sentence=s.sentence,
                score=s.score,
                stage1_score=s.stage1_score,
                stage2_score=s.stage2_score,
                tier=s.tier,
                source_tier=s.source_tier or s.tier,
                pmid="",
                pmcid="",
            )
            for s in curated_pack.sentences
        )
        return PubMedEvidencePack(
            claim_id=claim_id,
            regime_id="curated_fallback_pubmed",
            config_hash=config_hash,
            top_k=curated_pack.top_k,
            pool_size_pubmed=pubmed_pack.pool_size_pubmed,
            pool_size_curated=curated_pack.pool_size_dedup,
            n_oa_fulltext_sents=pubmed_pack.n_oa_fulltext_sents,
            evidence_sha256=curated_pack.evidence_sha256,
            latency_ms=curated_pack.latency_ms,
            sentences=sents,
        )
    return PubMedEvidencePack(
        claim_id=claim_id,
        regime_id="curated_fallback_pubmed",
        config_hash=config_hash,
        top_k=pubmed_pack.top_k,
        pool_size_pubmed=pubmed_pack.pool_size_pubmed,
        pool_size_curated=0,
        n_oa_fulltext_sents=pubmed_pack.n_oa_fulltext_sents,
        evidence_sha256=pubmed_pack.evidence_sha256,
        latency_ms=pubmed_pack.latency_ms,
        sentences=pubmed_pack.sentences,
    )


def rank_candidate_pool_hybrid(
    claim_id: str,
    claim_text: str,
    action: str,
    candidates: Sequence[CandidateSentence],
    config: RetrievalConfig,
    medcpt_score_fn: Callable[[str, Sequence[str]], list[float]],
    cross_encoder_score_fn: Callable[[str, Sequence[str]], list[float]],
) -> tuple[tuple[RankedSentence, ...], float]:
    """Rank arbitrary candidates via `BM25 + MedCPT (RRF) -> MedCPT-Cross-Encoder` top-k."""
    t0 = time.perf_counter()
    if not candidates:
        return (), (time.perf_counter() - t0) * 1000.0

    # Stage 1: BM25 + MedCPT RRF
    q_toks = bm25_query_tokens(claim_text, action=action)
    docs = [tokenize(c.sentence) for c in candidates]
    b_scores = bm25_scores(q_toks, docs)
    b_ranked = rank_candidates_by_scores(candidates, b_scores, top_k=len(candidates))
    bm25_order = [s.record_id for s in b_ranked]

    m_scores = medcpt_score_fn(claim_text, [c.sentence for c in candidates])
    m_ranked = rank_candidates_by_scores(candidates, m_scores, top_k=len(candidates))
    medcpt_order = [s.record_id for s in m_ranked]

    by_id = {c.record_id: c for c in candidates}
    fused = rrf_fuse(bm25_order, medcpt_order, rrf_k=config.rrf_k)
    rrf_ids = sorted(fused.keys(), key=lambda rid: (-fused[rid], rid))
    stage1_ids = rrf_ids[: min(len(rrf_ids), config.rerank_top_n)]
    stage1_cands = [by_id[rid] for rid in stage1_ids]
    stage1_scores = [fused[rid] for rid in stage1_ids]

    # Stage 2: Cross-Encoder reranking
    ce_scores = cross_encoder_score_fn(claim_text, [c.sentence for c in stage1_cands])
    idxs = sorted(
        range(len(stage1_cands)),
        key=lambda i: (-float(ce_scores[i]), -float(stage1_scores[i]), stage1_cands[i].record_id),
    )
    topk: list[RankedSentence] = []
    for rank, i in enumerate(idxs[: config.top_k], start=1):
        c = stage1_cands[i]
        topk.append(
            RankedSentence(
                rank=rank,
                record_id=c.record_id,
                sentence=c.sentence,
                score=float(ce_scores[i]),
                stage1_score=float(stage1_scores[i]),
                stage2_score=float(ce_scores[i]),
                tier=c.tier,
                source_tier=c.source_tier or c.tier,
                pmid=c.pmid,
                pmcid=c.pmcid,
            )
        )
    return tuple(topk), (time.perf_counter() - t0) * 1000.0


def load_pubmed_packs_index(path: Path | str) -> dict[tuple[str, str, str], PubMedEvidencePack]:
    p = Path(path)
    out: dict[tuple[str, str, str], PubMedEvidencePack] = {}
    if not p.exists():
        return out
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            pack = PubMedEvidencePack.from_record(json.loads(line))
            out[(pack.claim_id, pack.regime_id, pack.config_hash)] = pack
    return out


def load_pubmed_packs_by_claim_regime(path: Path | str) -> dict[tuple[str, str], PubMedEvidencePack]:
    """Load `pubmed_evidence_packs.jsonl` indexed by `(claim_id, regime_id)` (latest config)."""
    raw = load_pubmed_packs_index(path)
    return {(cid, reg): pack for (cid, reg, _cfg), pack in raw.items()}


def append_pubmed_pack(path: Path | str, pack: PubMedEvidencePack) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(pack.to_record(), ensure_ascii=False) + "\n")
        fh.flush()


def rank_pubmed_regimes_sequential(
    curated_pools: dict[str, CuratedPool],
    curated_best_packs: dict[str, EvidencePack],
    pubmed_pools: dict[str, PubMedClaimPool],
    claim_ids: Sequence[str],
    config: RetrievalConfig,
    regimes: Sequence[str] = PUBMED_REGIMES,
    existing_packs: dict[tuple[str, str, str], PubMedEvidencePack] | None = None,
    out_jsonl_path: Path | str | None = None,
) -> dict[tuple[str, str], PubMedEvidencePack]:
    """Rank all requested Task 8 regimes with strictly sequential GPU models."""
    unknown = [r for r in regimes if r not in PUBMED_REGIMES]
    if unknown:
        raise ValueError(f"Unknown PubMed regimes: {unknown}")

    cfg_hash = config.config_hash()
    cache = existing_packs or {}
    results: dict[tuple[str, str], PubMedEvidencePack] = {}

    def _record(pack: PubMedEvidencePack) -> None:
        results[(pack.claim_id, pack.regime_id)] = pack
        if out_jsonl_path is not None and (pack.claim_id, pack.regime_id, pack.config_hash) not in cache:
            append_pubmed_pack(out_jsonl_path, pack)
            cache[(pack.claim_id, pack.regime_id, pack.config_hash)] = pack

    # 1. curated_only (direct conversion of Dev-best curated packs; 0 GPU work)
    if "curated_only" in regimes:
        for cid in claim_ids:
            cached = cache.get((cid, "curated_only", cfg_hash))
            if cached is not None:
                results[(cid, "curated_only")] = cached
                continue
            cp = curated_best_packs[cid]
            pp = pubmed_pools[cid]
            sents = tuple(
                RankedSentence(
                    rank=s.rank,
                    record_id=s.record_id,
                    sentence=s.sentence,
                    score=s.score,
                    stage1_score=s.stage1_score,
                    stage2_score=s.stage2_score,
                    tier=s.tier,
                    source_tier=s.source_tier or s.tier,
                )
                for s in cp.sentences
            )
            _record(
                PubMedEvidencePack(
                    claim_id=cid,
                    regime_id="curated_only",
                    config_hash=cfg_hash,
                    top_k=cp.top_k,
                    pool_size_pubmed=len(pp.candidates),
                    pool_size_curated=cp.pool_size_dedup,
                    n_oa_fulltext_sents=pp.n_oa_fulltext_sents,
                    evidence_sha256=cp.evidence_sha256,
                    latency_ms=cp.latency_ms,
                    sentences=sents,
                )
            )

    # Prepare candidate pools for neural hybrid regimes (`pubmed_only`, `curated_plus_pubmed_joint`)
    need_pubmed = [
        cid
        for cid in claim_ids
        if ("pubmed_only" in regimes or "curated_fallback_pubmed" in regimes)
        and (cid, "pubmed_only", cfg_hash) not in cache
    ]
    need_joint = [
        cid
        for cid in claim_ids
        if "curated_plus_pubmed_joint" in regimes
        and (cid, "curated_plus_pubmed_joint", cfg_hash) not in cache
    ]

    # Stage 1 (BM25 + MedCPT bi-encoder) for uncached claims, then unload MedCPT completely
    stage1_cache: dict[tuple[str, str], tuple[list[CandidateSentence], list[float], float]] = {}
    if need_pubmed or need_joint:
        with MedCPTBiEncoder(config) as enc:
            for regime_id, todo_ids in (("pubmed_only", need_pubmed), ("curated_plus_pubmed_joint", need_joint)):
                for cid in todo_ids:
                    t0 = time.perf_counter()
                    cpool = curated_pools[cid]
                    ppool = pubmed_pools[cid]
                    if regime_id == "pubmed_only":
                        cands = list(ppool.candidates)
                    else:
                        cands = merge_curated_and_pubmed_candidates(cpool.candidates, ppool.candidates)
                    if not cands:
                        stage1_cache[(cid, regime_id)] = ([], [], (time.perf_counter() - t0) * 1000.0)
                        continue
                    q_toks = bm25_query_tokens(cpool.claim_text, action=cpool.action)
                    b_scores = bm25_scores(q_toks, [tokenize(c.sentence) for c in cands])
                    b_order = [s.record_id for s in rank_candidates_by_scores(cands, b_scores, top_k=len(cands))]
                    m_scores = enc.score_pool(cpool.claim_text, [c.sentence for c in cands])
                    m_order = [s.record_id for s in rank_candidates_by_scores(cands, m_scores, top_k=len(cands))]
                    fused = rrf_fuse(b_order, m_order, rrf_k=config.rrf_k)
                    by_id = {c.record_id: c for c in cands}
                    rrf_ids = sorted(fused.keys(), key=lambda rid: (-fused[rid], rid))[: min(len(fused), config.rerank_top_n)]
                    s1_cands = [by_id[rid] for rid in rrf_ids]
                    s1_scores = [fused[rid] for rid in rrf_ids]
                    stage1_cache[(cid, regime_id)] = (s1_cands, s1_scores, (time.perf_counter() - t0) * 1000.0)

        # Stage 2 (MedCPT-Cross-Encoder) strictly after MedCPT bi-encoder is unloaded
        with MedCPTCrossEncoder(config) as ce:
            for regime_id, todo_ids in (("pubmed_only", need_pubmed), ("curated_plus_pubmed_joint", need_joint)):
                for cid in todo_ids:
                    t0 = time.perf_counter()
                    cpool = curated_pools[cid]
                    ppool = pubmed_pools[cid]
                    s1_cands, s1_scores, s1_lat = stage1_cache[(cid, regime_id)]
                    if not s1_cands:
                        pack = PubMedEvidencePack(
                            claim_id=cid,
                            regime_id=regime_id,
                            config_hash=cfg_hash,
                            top_k=config.top_k,
                            pool_size_pubmed=len(ppool.candidates),
                            pool_size_curated=cpool.pool_size_dedup,
                            n_oa_fulltext_sents=ppool.n_oa_fulltext_sents,
                            evidence_sha256=compute_evidence_sha256(()),
                            latency_ms=s1_lat + (time.perf_counter() - t0) * 1000.0,
                            sentences=(),
                        )
                        _record(pack)
                        continue
                    ce_scores = ce.score_pairs(cpool.claim_text, [c.sentence for c in s1_cands])
                    idxs = sorted(
                        range(len(s1_cands)),
                        key=lambda i: (-float(ce_scores[i]), -float(s1_scores[i]), s1_cands[i].record_id),
                    )
                    topk: list[RankedSentence] = []
                    for rank, i in enumerate(idxs[: config.top_k], start=1):
                        c = s1_cands[i]
                        topk.append(
                            RankedSentence(
                                rank=rank,
                                record_id=c.record_id,
                                sentence=c.sentence,
                                score=float(ce_scores[i]),
                                stage1_score=float(s1_scores[i]),
                                stage2_score=float(ce_scores[i]),
                                tier=c.tier,
                                source_tier=c.source_tier or c.tier,
                                pmid=c.pmid,
                                pmcid=c.pmcid,
                            )
                        )
                    pack = PubMedEvidencePack(
                        claim_id=cid,
                        regime_id=regime_id,
                        config_hash=cfg_hash,
                        top_k=config.top_k,
                        pool_size_pubmed=len(ppool.candidates),
                        pool_size_curated=cpool.pool_size_dedup,
                        n_oa_fulltext_sents=ppool.n_oa_fulltext_sents,
                        evidence_sha256=compute_evidence_sha256([s.sentence for s in topk]),
                        latency_ms=s1_lat + (time.perf_counter() - t0) * 1000.0,
                        sentences=tuple(topk),
                    )
                    _record(pack)

    # Fill already-cached packs for pubmed_only / curated_plus_pubmed_joint
    for regime_id in ("pubmed_only", "curated_plus_pubmed_joint"):
        if regime_id in regimes:
            for cid in claim_ids:
                if (cid, regime_id) not in results and (cid, regime_id, cfg_hash) in cache:
                    results[(cid, regime_id)] = cache[(cid, regime_id, cfg_hash)]

    # 4. curated_fallback_pubmed
    if "curated_fallback_pubmed" in regimes:
        for cid in claim_ids:
            cached = cache.get((cid, "curated_fallback_pubmed", cfg_hash))
            if cached is not None:
                results[(cid, "curated_fallback_pubmed")] = cached
                continue
            ppack = results.get((cid, "pubmed_only")) or cache[(cid, "pubmed_only", cfg_hash)]
            fb_pack = build_curated_fallback_pack(cid, curated_best_packs[cid], ppack, cfg_hash)
            _record(fb_pack)

    return results


def build_pubmed_diagnostics_df(
    claims_meta_df: pd.DataFrame,
    curated_pools: dict[str, CuratedPool],
    pubmed_pools: dict[str, PubMedClaimPool],
    packs: dict[tuple[str, str], PubMedEvidencePack],
    regimes: Sequence[str] = PUBMED_REGIMES,
) -> pd.DataFrame:
    """Build `pubmed_retrieval_diagnostics.csv` matching Phase 2 Spec §10.2."""
    rows: list[dict[str, Any]] = []
    for r in claims_meta_df.itertuples(index=False):
        cid = str(r.claim_id)
        cpool = curated_pools[cid]
        ppool = pubmed_pools[cid]
        for reg_id in regimes:
            pack = packs.get((cid, reg_id))
            if pack is None:
                continue
            n_cur = sum(1 for s in pack.sentences if s.source_tier not in ("pubmed_abstract", "epmc_abstract", "epmc_fulltext"))
            n_pm_abs = sum(1 for s in pack.sentences if s.source_tier == "pubmed_abstract")
            n_epmc_abs = sum(1 for s in pack.sentences if s.source_tier == "epmc_abstract")
            n_epmc_ft = sum(1 for s in pack.sentences if s.source_tier == "epmc_fulltext")
            rows.append(
                {
                    "claim_id": cid,
                    "split": str(r.split),
                    "super_split": str(r.super_split),
                    "claim_type": str(r.claim_type),
                    "regime_id": reg_id,
                    "curated_tier": cpool.tier,
                    "curated_pool_size": int(cpool.pool_size_dedup),
                    "pubmed_articles_fetched": int(ppool.pubmed_articles_fetched),
                    "epmc_articles_fetched": int(ppool.epmc_articles_fetched),
                    "epmc_oa_fulltext_articles": int(ppool.epmc_oa_fulltext_articles),
                    "pubmed_pool_size_dedup": int(len(ppool.candidates)),
                    "n_topk_total": len(pack.sentences),
                    "n_topk_curated": n_cur,
                    "n_topk_pubmed_abs": n_pm_abs,
                    "n_topk_epmc_abs": n_epmc_abs,
                    "n_topk_epmc_fulltext": n_epmc_ft,
                    "contamination_filtered": int(ppool.contamination_filtered),
                    "evidence_sha256": pack.evidence_sha256,
                    "latency_ms": float(pack.latency_ms),
                }
            )
    return pd.DataFrame(rows)
