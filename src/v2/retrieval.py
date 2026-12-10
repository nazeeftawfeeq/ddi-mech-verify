"""Task 9 — Domain-specific dense, hybrid, and cross-encoder retrieval over curated pools (v2).

Design guarantees:
  - Zero module-level mutable globals (no global rule sets or flags; explicit frozen `RetrievalConfig`).
  - Strictly label-blind: no function accepts or reads `label`, `split`, `super_split`,
    `design_stratum`, or `weight`.
  - Tier isolation: `E5_drug_profile -> E1_pair -> E1b_label -> E2_candidate -> none`, never mixing
    tiers inside a single curated pool.
  - Deduplication before ranking with deterministic tie-breaking (`record_id` ascending).
  - Sequential, context-managed GPU model lifecycles to stay well within 16 GB system RAM and
    16 GB VRAM on Windows.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import re
import time
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil

from src.adjudication.claim_frame import (
    ACTION_UNKNOWN,
    KIND_PAIR_INTERACTION,
    SINGLE_DRUG_KINDS,
    ClaimFrame,
    build_frame,
)
from src.adjudication.drug_property_store import DrugPropertyStore
from src.adjudication.evidence_store import EvidenceStore
from src.adjudication.normalisation import surface_patterns

_CONVERSE_ACTIONS: tuple[tuple[str, str], ...] = (
    ("metabolises", "metabolised_by"),
    ("transports", "transported_by"),
)

TIER_E5_DRUG_PROFILE = "E5_drug_profile"
TIER_E1_PAIR = "E1_pair"
TIER_E1B_LABEL = "E1b_label"
TIER_E2_CANDIDATE = "E2_candidate"
TIER_NONE = "none"

PRIMARY_RETRIEVERS: tuple[str, ...] = ("bm25", "medcpt", "bge_m3", "hybrid_rerank")
ALL_RETRIEVERS: tuple[str, ...] = ("bm25", "medcpt", "bge_m3", "hybrid_rerank", "bm25_drug_first")

MEDCPT_QUERY_MODEL = "ncbi/MedCPT-Query-Encoder"
MEDCPT_ARTICLE_MODEL = "ncbi/MedCPT-Article-Encoder"
BGE_M3_MODEL = "BAAI/bge-m3"
MEDCPT_CROSS_ENCODER_MODEL = "ncbi/MedCPT-Cross-Encoder"

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_DOMAIN_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "a", "an", "of", "and", "or", "to", "in", "with", "for", "by", "on", "is", "are",
        "be", "been", "may", "can", "could", "that", "this", "these", "those", "as", "at", "from",
        "it", "its", "which", "when", "if", "not", "other", "such", "also", "have", "has", "had",
    }
)
_LABEL_BLIND_FORBIDDEN_COLS: frozenset[str] = frozenset(
    {"label", "split", "super_split", "design_stratum", "weight", "native_weight", "combined_test_weight"}
)


@dataclass(frozen=True)
class RetrievalConfig:
    """Immutable configuration controlling curated and hybrid retrieval."""

    top_k: int = 8
    rerank_top_n: int = 50
    rrf_k: int = 60
    max_tokens_biencoder: int = 256
    max_tokens_cross_encoder: int = 512
    e2_drug_first: bool = False
    batch_size_medcpt: int = 64
    batch_size_bge_m3: int = 32
    batch_size_cross_encoder: int = 64
    fp16: bool = True

    def config_hash(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class ClaimQueryInput:
    """Strictly label-blind claim metadata used by retrieval."""

    claim_id: str
    doc_id: str
    drug_a: str
    drug_b: str
    claim_text: str
    subject: str
    relation: str
    object: str
    subject_id: str | None = None
    subject_type: str | None = None
    subject_tier: str | None = None
    object_id: str | None = None
    object_type: str | None = None
    object_tier: str | None = None
    claim_type: str = "not_framed"


@dataclass(frozen=True)
class CandidateSentence:
    """One deduplicated candidate sentence inside a claim's pool."""

    record_id: str
    sentence: str
    tier: str
    section: str
    drug_1: str
    drug_2: str
    char_start: int
    char_end: int
    source_tier: str = ""
    pmid: str = ""
    pmcid: str = ""
    doi: str = ""
    pub_year: str = ""

    def to_curated_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "sentence": self.sentence,
            "tier": self.tier,
            "section": self.section,
            "drug_1": self.drug_1,
            "drug_2": self.drug_2,
            "char_start": int(self.char_start),
            "char_end": int(self.char_end),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CandidateSentence":
        return cls(
            record_id=str(data["record_id"]),
            sentence=str(data["sentence"]),
            tier=str(data.get("tier", TIER_NONE)),
            section=str(data.get("section", "")),
            drug_1=str(data.get("drug_1", "")),
            drug_2=str(data.get("drug_2", "")),
            char_start=int(data.get("char_start", 0)),
            char_end=int(data.get("char_end", 0)),
            source_tier=str(data.get("source_tier", "")),
            pmid=str(data.get("pmid", "")),
            pmcid=str(data.get("pmcid", "")),
            doi=str(data.get("doi", "")),
            pub_year=str(data.get("pub_year", "")),
        )


@dataclass(frozen=True)
class CuratedPool:
    """Frozen deduplicated curated candidate pool for a single claim."""

    claim_id: str
    claim_text: str
    tier: str
    pool_size_raw: int
    pool_size_dedup: int
    curated_source_silent: bool
    store_versions: tuple[tuple[str, str], ...]
    candidates: tuple[CandidateSentence, ...]
    action: str = ACTION_UNKNOWN
    e2_drug: str = ""

    def to_record(self) -> dict[str, Any]:
        return {
            "claim_id": self.claim_id,
            "claim_text": self.claim_text,
            "tier": self.tier,
            "pool_size_raw": int(self.pool_size_raw),
            "pool_size_dedup": int(self.pool_size_dedup),
            "curated_source_silent": bool(self.curated_source_silent),
            "store_versions": dict(self.store_versions),
            "action": self.action,
            "e2_drug": self.e2_drug,
            "candidates": [c.to_curated_dict() for c in self.candidates],
        }

    @classmethod
    def from_record(cls, rec: dict[str, Any]) -> "CuratedPool":
        sv = rec.get("store_versions", {}) or {}
        return cls(
            claim_id=str(rec["claim_id"]),
            claim_text=str(rec.get("claim_text", "")),
            tier=str(rec["tier"]),
            pool_size_raw=int(rec["pool_size_raw"]),
            pool_size_dedup=int(rec["pool_size_dedup"]),
            curated_source_silent=bool(rec.get("curated_source_silent", False)),
            store_versions=tuple(sorted((str(k), str(v)) for k, v in sv.items())),
            candidates=tuple(CandidateSentence.from_dict(c) for c in rec.get("candidates", ())),
            action=str(rec.get("action", ACTION_UNKNOWN)),
            e2_drug=str(rec.get("e2_drug", "")),
        )


@dataclass(frozen=True)
class RankedSentence:
    """One ranked evidence sentence inside an evidence pack."""

    rank: int
    record_id: str
    sentence: str
    score: float
    stage1_score: float | None
    stage2_score: float | None
    tier: str
    source_tier: str = ""
    pmid: str = ""
    pmcid: str = ""

    def to_curated_dict(self) -> dict[str, Any]:
        return {
            "rank": int(self.rank),
            "record_id": self.record_id,
            "sentence": self.sentence,
            "score": float(self.score),
            "stage1_score": None if self.stage1_score is None else float(self.stage1_score),
            "stage2_score": None if self.stage2_score is None else float(self.stage2_score),
            "tier": self.tier,
        }

    def to_pubmed_dict(self) -> dict[str, Any]:
        return {
            "rank": int(self.rank),
            "record_id": self.record_id,
            "source_tier": self.source_tier or self.tier,
            "pmid": self.pmid,
            "pmcid": self.pmcid,
            "sentence": self.sentence,
            "score": float(self.score),
        }


@dataclass(frozen=True)
class EvidencePack:
    """Top-k ranked evidence sentences for `(claim_id, retriever_id, config_hash)`."""

    claim_id: str
    retriever_id: str
    config_hash: str
    top_k: int
    tier: str
    pool_size_dedup: int
    evidence_sha256: str
    latency_ms: float
    sentences: tuple[RankedSentence, ...]

    def to_record(self) -> dict[str, Any]:
        return {
            "claim_id": self.claim_id,
            "retriever_id": self.retriever_id,
            "config_hash": self.config_hash,
            "top_k": int(self.top_k),
            "tier": self.tier,
            "pool_size_dedup": int(self.pool_size_dedup),
            "evidence_sha256": self.evidence_sha256,
            "latency_ms": float(self.latency_ms),
            "sentences": [s.to_curated_dict() for s in self.sentences],
        }

    @classmethod
    def from_record(cls, rec: dict[str, Any]) -> "EvidencePack":
        sents = tuple(
            RankedSentence(
                rank=int(s["rank"]),
                record_id=str(s["record_id"]),
                sentence=str(s["sentence"]),
                score=float(s["score"]),
                stage1_score=(None if s.get("stage1_score") is None else float(s["stage1_score"])),
                stage2_score=(None if s.get("stage2_score") is None else float(s["stage2_score"])),
                tier=str(s.get("tier", rec.get("tier", TIER_NONE))),
                source_tier=str(s.get("source_tier", "")),
                pmid=str(s.get("pmid", "")),
                pmcid=str(s.get("pmcid", "")),
            )
            for s in rec.get("sentences", ())
        )
        return cls(
            claim_id=str(rec["claim_id"]),
            retriever_id=str(rec["retriever_id"]),
            config_hash=str(rec["config_hash"]),
            top_k=int(rec["top_k"]),
            tier=str(rec["tier"]),
            pool_size_dedup=int(rec["pool_size_dedup"]),
            evidence_sha256=str(rec["evidence_sha256"]),
            latency_ms=float(rec.get("latency_ms", 0.0)),
            sentences=sents,
        )


def compute_evidence_sha256(ordered_sentences: Sequence[str]) -> str:
    """Order-sensitive 24-hex SHA-256 fingerprint of an ordered list of evidence sentences."""
    payload = json.dumps([str(s) for s in ordered_sentences], ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def normalize_sentence_key(sentence: str) -> str:
    """Whitespace-collapsed lowercase key used for pre-ranking deduplication."""
    return " ".join(str(sentence).split()).lower()


def tokenize(text: str) -> list[str]:
    """Domain-filtered lowercase alphanumeric tokens matching the curated BM25 baseline."""
    return [t for t in _TOKEN_RE.findall(str(text).lower()) if t not in _DOMAIN_STOPWORDS and len(t) > 1]


def bm25_query_tokens(claim_text: str, action: str = ACTION_UNKNOWN) -> list[str]:
    """Expand BM25 query with action and converse-voice terms when framed."""
    parts = [str(claim_text)]
    if action and action != ACTION_UNKNOWN:
        parts.append(action.replace("_", " "))
        converse = dict(_CONVERSE_ACTIONS).get(action)
        if converse:
            parts.append(converse.replace("_", " "))
    return tokenize(" ".join(parts))


def bm25_scores(
    query_tokens: Sequence[str],
    docs: Sequence[Sequence[str]],
    k1: float = 1.5,
    b: float = 0.75,
) -> list[float]:
    """Pool-local Okapi BM25 scores (`k1=1.5, b=0.75`)."""
    n = len(docs)
    if n == 0:
        return []
    avg_len = sum(len(d) for d in docs) / n
    if avg_len <= 0.0:
        return [0.0] * n
    df: Counter[str] = Counter()
    for d in docs:
        df.update(set(d))
    scores: list[float] = []
    for d in docs:
        tf = Counter(d)
        dl = len(d) or 1
        s = 0.0
        for q in query_tokens:
            f = tf.get(q, 0)
            if not f:
                continue
            idf = math.log(1.0 + (n - df[q] + 0.5) / (df[q] + 0.5))
            s += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / avg_len))
        scores.append(float(s))
    return scores


def rrf_fuse(*rank_lists: Sequence[str], rrf_k: int = 60) -> dict[str, float]:
    """Reciprocal Rank Fusion (Cormack et al., 2009) across arbitrary ranked record_id lists."""
    fused: dict[str, float] = {}
    for ranks in rank_lists:
        for pos, record_id in enumerate(ranks, start=1):
            fused[record_id] = fused.get(record_id, 0.0) + 1.0 / (float(rrf_k) + float(pos))
    return fused


def deduplicate_candidates(candidates: Sequence[CandidateSentence]) -> list[CandidateSentence]:
    """Deduplicate identical normalized sentence texts with deterministic `record_id` tie-breaking."""
    ordered = sorted(candidates, key=lambda c: c.record_id)
    seen: set[str] = set()
    kept: list[CandidateSentence] = []
    for cand in ordered:
        key = normalize_sentence_key(cand.sentence)
        if not key or key in seen:
            continue
        seen.add(key)
        kept.append(cand)
    return kept


def _drug_name_pattern(drug: str) -> re.Pattern[str]:
    first = (str(drug or "").lower().split() or [""])[0]
    if len(first) < 4:
        return re.compile(r"(?!x)x")
    return re.compile(r"\b" + re.escape(first), re.IGNORECASE)


def _assert_label_blind_columns(columns: Iterable[str]) -> None:
    leaked = set(columns) & _LABEL_BLIND_FORBIDDEN_COLS
    if leaked:
        raise ValueError(
            f"Anti-leakage violation: retrieval received forbidden gold/split columns {sorted(leaked)}"
        )


def build_claim_inputs_from_tables(
    claims_df: pd.DataFrame,
    triples_df: pd.DataFrame,
) -> list[ClaimQueryInput]:
    """Construct strictly label-blind `ClaimQueryInput` objects by joining arm-B triples.

    Explicitly strips any gold/split columns before returning so downstream retrieval never sees
    labels, splits, strata, or weights.
    """
    t = triples_df.copy()
    if "arm" in t.columns:
        t = t[t["arm"] == "B"].copy()
    t["claim_id"] = t["doc_id"].astype(str) + ":" + t["triple_index"].astype(str)
    t = t.drop_duplicates("claim_id").set_index("claim_id")

    out: list[ClaimQueryInput] = []
    for r in claims_df.itertuples(index=False):
        cid = str(r.claim_id)
        if cid in t.index:
            tr = t.loc[cid]
            doc_id = str(tr["doc_id"])
            drug_a = str(tr["drug_a"])
            drug_b = str(tr["drug_b"])
            subj = "" if pd.isna(tr["subject"]) else str(tr["subject"])
            rel = "" if pd.isna(tr["relation"]) else str(tr["relation"])
            obj = "" if pd.isna(tr["object"]) else str(tr["object"])
            s_id = None if pd.isna(tr["subject_id"]) else str(tr["subject_id"])
            s_type = None if pd.isna(tr["subject_type"]) else str(tr["subject_type"])
            s_tier = None if pd.isna(tr["subject_tier"]) else str(tr["subject_tier"])
            o_id = None if pd.isna(tr["object_id"]) else str(tr["object_id"])
            o_type = None if pd.isna(tr["object_type"]) else str(tr["object_type"])
            o_tier = None if pd.isna(tr["object_tier"]) else str(tr["object_tier"])
        else:
            doc_id = str(getattr(r, "doc_id", ""))
            drug_a = str(getattr(r, "drug_a", ""))
            drug_b = str(getattr(r, "drug_b", ""))
            subj = str(getattr(r, "subject", ""))
            rel = str(getattr(r, "relation", ""))
            obj = str(getattr(r, "object", ""))
            s_id = getattr(r, "subject_id", None) or None
            s_type = None
            s_tier = None
            o_id = getattr(r, "object_id", None) or None
            o_type = None
            o_tier = None

        claim_text = str(getattr(r, "claim_text", "") or f"{subj} {rel} {obj}".strip())
        claim_type = str(getattr(r, "claim_type", "not_framed") or "not_framed")
        out.append(
            ClaimQueryInput(
                claim_id=cid,
                doc_id=doc_id,
                drug_a=drug_a,
                drug_b=drug_b,
                claim_text=claim_text,
                subject=subj,
                relation=rel,
                object=obj,
                subject_id=s_id,
                subject_type=s_type,
                subject_tier=s_tier,
                object_id=o_id,
                object_type=o_type,
                object_tier=o_tier,
                claim_type=claim_type,
            )
        )
    return out


def build_claim_frame(item: ClaimQueryInput) -> ClaimFrame:
    """Reconstruct a deterministic `ClaimFrame` from label-blind triple metadata."""
    return build_frame(
        item.claim_id,
        item.doc_id,
        item.drug_a,
        item.drug_b,
        item.subject,
        item.relation,
        item.object,
        subject_link={
            "primekg_id": item.subject_id,
            "entity_type": item.subject_type,
            "tier": item.subject_tier,
        },
        object_link={
            "primekg_id": item.object_id,
            "entity_type": item.object_type,
            "tier": item.object_tier,
        },
    )


def _rows_to_candidates(
    rows: pd.DataFrame,
    tier: str,
    is_profile: bool = False,
) -> list[CandidateSentence]:
    out: list[CandidateSentence] = []
    for r in rows.itertuples(index=False):
        if is_profile:
            out.append(
                CandidateSentence(
                    record_id=str(r.record_id),
                    sentence=str(r.sentence),
                    tier=tier,
                    section=str(getattr(r, "field", "")),
                    drug_1=str(getattr(r, "drug_name", "")),
                    drug_2="",
                    char_start=int(getattr(r, "char_start", 0)),
                    char_end=int(getattr(r, "char_end", 0)),
                    source_tier=tier,
                )
            )
        else:
            out.append(
                CandidateSentence(
                    record_id=str(r.record_id),
                    sentence=str(r.sentence),
                    tier=tier,
                    section=str(getattr(r, "section", "")),
                    drug_1=str(getattr(r, "drug_1", "")),
                    drug_2=str(getattr(r, "drug_2", "")),
                    char_start=int(getattr(r, "char_start", 0)),
                    char_end=int(getattr(r, "char_end", 0)),
                    source_tier=tier,
                )
            )
    return out


def extract_curated_pool(
    item: ClaimQueryInput,
    ddinter_store: EvidenceStore,
    profile_store: DrugPropertyStore | None = None,
    label_store: EvidenceStore | None = None,
) -> CuratedPool:
    """Extract the strictly tier-isolated, deduplicated curated candidate pool for one claim.

    Tier hierarchy (never crossed):
      1. `E5_drug_profile` (`DrugPropertyStore`, for `SINGLE_DRUG_KINDS`)
      2. `E1_pair` (`EvidenceStore` DDInter pair records)
      3. `E1b_label` (`EvidenceStore` FDA DailyMed pair records, only if `E1_pair` is empty)
      4. `E2_candidate` (`EvidenceStore` drug records naming `surface_patterns(target)`)
      5. `none`
    """
    frame = build_claim_frame(item)
    store_versions = (
        ("ddinter", str(getattr(ddinter_store, "version", ""))),
        ("label", str(getattr(label_store, "version", "")) if label_store is not None else ""),
        ("profile", str(getattr(profile_store, "version", "")) if profile_store is not None else ""),
    )

    # 1. E5_drug_profile
    if profile_store is not None and frame.assertion_kind in SINGLE_DRUG_KINDS:
        pool_df = profile_store.records_for_drug(frame.subject_id)
        if not pool_df.empty:
            raw_cands = _rows_to_candidates(pool_df, TIER_E5_DRUG_PROFILE, is_profile=True)
            dedup = deduplicate_candidates(raw_cands)
            return CuratedPool(
                claim_id=item.claim_id,
                claim_text=item.claim_text,
                tier=TIER_E5_DRUG_PROFILE,
                pool_size_raw=len(raw_cands),
                pool_size_dedup=len(dedup),
                curated_source_silent=False,
                store_versions=store_versions,
                candidates=tuple(dedup),
                action=frame.action,
                e2_drug="",
            )

    pair_rows = ddinter_store.records_for_pair(frame.drug_a, frame.drug_b)
    both_curated = ddinter_store.knows_drug(frame.drug_a) and ddinter_store.knows_drug(frame.drug_b)
    silent = bool(both_curated and pair_rows.empty)

    # 2. E1_pair
    if not pair_rows.empty:
        raw_cands = _rows_to_candidates(pair_rows, TIER_E1_PAIR, is_profile=False)
        dedup = deduplicate_candidates(raw_cands)
        return CuratedPool(
            claim_id=item.claim_id,
            claim_text=item.claim_text,
            tier=TIER_E1_PAIR,
            pool_size_raw=len(raw_cands),
            pool_size_dedup=len(dedup),
            curated_source_silent=False,
            store_versions=store_versions,
            candidates=tuple(dedup),
            action=frame.action,
            e2_drug="",
        )

    # 3. E1b_label
    if label_store is not None:
        label_rows = label_store.records_for_pair(frame.drug_a, frame.drug_b)
        if not label_rows.empty:
            raw_cands = _rows_to_candidates(label_rows, TIER_E1B_LABEL, is_profile=False)
            dedup = deduplicate_candidates(raw_cands)
            return CuratedPool(
                claim_id=item.claim_id,
                claim_text=item.claim_text,
                tier=TIER_E1B_LABEL,
                pool_size_raw=len(raw_cands),
                pool_size_dedup=len(dedup),
                curated_source_silent=False,
                store_versions=store_versions,
                candidates=tuple(dedup),
                action=frame.action,
                e2_drug="",
            )

    # 4. E2_candidate (never used for pair_interaction claims)
    if frame.assertion_kind != KIND_PAIR_INTERACTION:
        target = frame.object_target or frame.subject_target
        if target is not None:
            drug = frame.object_mention if frame.subject_target is target else frame.subject_mention
            pool_df = ddinter_store.records_for_drug(drug)
            if not pool_df.empty:
                pats = surface_patterns(target)
                mask = pd.Series(False, index=pool_df.index)
                for p in pats:
                    mask = mask | pool_df["sentence"].str.contains(p, case=False, regex=True, na=False)
                named = pool_df[mask]
                if not named.empty:
                    raw_cands = _rows_to_candidates(named, TIER_E2_CANDIDATE, is_profile=False)
                    dedup = deduplicate_candidates(raw_cands)
                    return CuratedPool(
                        claim_id=item.claim_id,
                        claim_text=item.claim_text,
                        tier=TIER_E2_CANDIDATE,
                        pool_size_raw=len(raw_cands),
                        pool_size_dedup=len(dedup),
                        curated_source_silent=silent,
                        store_versions=store_versions,
                        candidates=tuple(dedup),
                        action=frame.action,
                        e2_drug=str(drug),
                    )

    # 5. none
    return CuratedPool(
        claim_id=item.claim_id,
        claim_text=item.claim_text,
        tier=TIER_NONE,
        pool_size_raw=0,
        pool_size_dedup=0,
        curated_source_silent=silent,
        store_versions=store_versions,
        candidates=(),
        action=frame.action,
        e2_drug="",
    )


def save_curated_pools(pools: Sequence[CuratedPool], out_path: Path | str) -> None:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for pool in pools:
            fh.write(json.dumps(pool.to_record(), ensure_ascii=False) + "\n")
            fh.flush()


def load_curated_pools(path: Path | str) -> list[CuratedPool]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Curated pools file not found: {p}")
    pools: list[CuratedPool] = []
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                pools.append(CuratedPool.from_record(json.loads(line)))
    return pools


def load_evidence_packs_index(path: Path | str) -> dict[tuple[str, str, str], EvidencePack]:
    p = Path(path)
    out: dict[tuple[str, str, str], EvidencePack] = {}
    if not p.exists():
        return out
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            pack = EvidencePack.from_record(json.loads(line))
            out[(pack.claim_id, pack.retriever_id, pack.config_hash)] = pack
    return out


def append_evidence_pack(path: Path | str, pack: EvidencePack) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(pack.to_record(), ensure_ascii=False) + "\n")
        fh.flush()


def log_memory_telemetry(label: str) -> dict[str, float]:
    """Snapshot system RAM and CUDA VRAM availability/usage (safe on CPU-only machines)."""
    vm = psutil.virtual_memory()
    avail_ram_gb = vm.available / (1024.0 ** 3)
    used_ram_gb = vm.used / (1024.0 ** 3)
    vram_alloc_gb = 0.0
    vram_reserved_gb = 0.0
    try:
        import torch

        if torch.cuda.is_available():
            vram_alloc_gb = torch.cuda.memory_allocated() / (1024.0 ** 3)
            vram_reserved_gb = torch.cuda.memory_reserved() / (1024.0 ** 3)
    except Exception:
        pass
    print(
        f"[mem:{label}] RAM avail={avail_ram_gb:.2f} GiB (used={used_ram_gb:.2f} GiB) | "
        f"VRAM alloc={vram_alloc_gb:.2f} GiB (reserved={vram_reserved_gb:.2f} GiB)",
        flush=True,
    )
    return {
        "ram_avail_gb": avail_ram_gb,
        "ram_used_gb": used_ram_gb,
        "vram_alloc_gb": vram_alloc_gb,
        "vram_reserved_gb": vram_reserved_gb,
    }


def cleanup_cuda() -> None:
    """Release Python and CUDA cached memory between sequential model lifecycles."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass


def _l2_normalize(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return arr / norms


class MedCPTBiEncoder:
    """Context-managed MedCPT Query + Article bi-encoder (CLS pooling, L2 cosine)."""

    def __init__(self, config: RetrievalConfig):
        self.config = config
        self._device: Any = None
        self._q_tok: Any = None
        self._q_mod: Any = None
        self._a_tok: Any = None
        self._a_mod: Any = None

    def __enter__(self) -> "MedCPTBiEncoder":
        import torch
        from transformers import AutoModel, AutoTokenizer

        log_memory_telemetry("medcpt_before_load")
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if (self.config.fp16 and self._device.type == "cuda") else torch.float32
        self._q_tok = AutoTokenizer.from_pretrained(MEDCPT_QUERY_MODEL)
        self._q_mod = AutoModel.from_pretrained(
            MEDCPT_QUERY_MODEL, torch_dtype=dtype, low_cpu_mem_usage=True
        ).to(self._device).eval()
        self._a_tok = AutoTokenizer.from_pretrained(MEDCPT_ARTICLE_MODEL)
        self._a_mod = AutoModel.from_pretrained(
            MEDCPT_ARTICLE_MODEL, torch_dtype=dtype, low_cpu_mem_usage=True
        ).to(self._device).eval()
        log_memory_telemetry("medcpt_after_load")
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        del self._q_mod, self._a_mod, self._q_tok, self._a_tok
        self._q_mod = self._a_mod = self._q_tok = self._a_tok = None
        cleanup_cuda()
        log_memory_telemetry("medcpt_after_unload")

    def _encode(self, texts: Sequence[str], tok: Any, mod: Any) -> np.ndarray:
        import torch

        if not texts:
            return np.zeros((0, 768), dtype=np.float32)
        out: list[np.ndarray] = []
        bs = max(1, self.config.batch_size_medcpt)
        for i in range(0, len(texts), bs):
            batch = list(texts[i : i + bs])
            with torch.no_grad():
                enc = tok(
                    batch,
                    truncation=True,
                    padding=True,
                    return_tensors="pt",
                    max_length=self.config.max_tokens_biencoder,
                )
                enc = {k: v.to(self._device) for k, v in enc.items()}
                cls = mod(**enc).last_hidden_state[:, 0, :].float().cpu().numpy()
            out.append(cls)
        return _l2_normalize(np.vstack(out))

    def score_pool(self, query: str, sentences: Sequence[str]) -> list[float]:
        if not sentences:
            return []
        q_vec = self._encode([query], self._q_tok, self._q_mod)[0]
        d_mat = self._encode(sentences, self._a_tok, self._a_mod)
        sims = d_mat @ q_vec
        return [float(x) for x in sims]


class BGEM3Encoder:
    """Context-managed BAAI/bge-m3 dense encoder (fp16, CLS pooling, L2 cosine)."""

    def __init__(self, config: RetrievalConfig):
        self.config = config
        self._device: Any = None
        self._tok: Any = None
        self._mod: Any = None

    def __enter__(self) -> "BGEM3Encoder":
        import torch
        from transformers import AutoModel, AutoTokenizer

        log_memory_telemetry("bge_m3_before_load")
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if (self.config.fp16 and self._device.type == "cuda") else torch.float32
        self._tok = AutoTokenizer.from_pretrained(BGE_M3_MODEL)
        self._mod = AutoModel.from_pretrained(
            BGE_M3_MODEL, torch_dtype=dtype, low_cpu_mem_usage=True
        ).to(self._device).eval()
        log_memory_telemetry("bge_m3_after_load")
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        del self._mod, self._tok
        self._mod = self._tok = None
        cleanup_cuda()
        log_memory_telemetry("bge_m3_after_unload")

    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        import torch

        if not texts:
            return np.zeros((0, 1024), dtype=np.float32)
        out: list[np.ndarray] = []
        bs = max(1, self.config.batch_size_bge_m3)
        for i in range(0, len(texts), bs):
            batch = list(texts[i : i + bs])
            with torch.no_grad():
                enc = self._tok(
                    batch,
                    truncation=True,
                    padding=True,
                    return_tensors="pt",
                    max_length=self.config.max_tokens_biencoder,
                )
                enc = {k: v.to(self._device) for k, v in enc.items()}
                cls = self._mod(**enc).last_hidden_state[:, 0, :].float().cpu().numpy()
            out.append(cls)
        return _l2_normalize(np.vstack(out))

    def score_pool(self, query: str, sentences: Sequence[str]) -> list[float]:
        if not sentences:
            return []
        vecs = self._encode([query, *sentences])
        sims = vecs[1:] @ vecs[0]
        return [float(x) for x in sims]


class MedCPTCrossEncoder:
    """Context-managed ncbi/MedCPT-Cross-Encoder reranker (`logits[:, 0]`, fp16)."""

    def __init__(self, config: RetrievalConfig):
        self.config = config
        self._device: Any = None
        self._tok: Any = None
        self._mod: Any = None

    def __enter__(self) -> "MedCPTCrossEncoder":
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        log_memory_telemetry("cross_encoder_before_load")
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if (self.config.fp16 and self._device.type == "cuda") else torch.float32
        self._tok = AutoTokenizer.from_pretrained(MEDCPT_CROSS_ENCODER_MODEL)
        self._mod = AutoModelForSequenceClassification.from_pretrained(
            MEDCPT_CROSS_ENCODER_MODEL, torch_dtype=dtype, low_cpu_mem_usage=True
        ).to(self._device).eval()
        log_memory_telemetry("cross_encoder_after_load")
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        del self._mod, self._tok
        self._mod = self._tok = None
        cleanup_cuda()
        log_memory_telemetry("cross_encoder_after_unload")

    def score_pairs(self, query: str, sentences: Sequence[str]) -> list[float]:
        import torch

        if not sentences:
            return []
        scores: list[float] = []
        bs = max(1, self.config.batch_size_cross_encoder)
        for i in range(0, len(sentences), bs):
            batch_s = list(sentences[i : i + bs])
            batch_q = [query] * len(batch_s)
            with torch.no_grad():
                enc = self._tok(
                    batch_q,
                    batch_s,
                    truncation=True,
                    padding=True,
                    return_tensors="pt",
                    max_length=self.config.max_tokens_cross_encoder,
                )
                enc = {k: v.to(self._device) for k, v in enc.items()}
                logits = self._mod(**enc).logits.float()
                vals = logits[:, 0].cpu().tolist() if logits.ndim == 2 else logits.squeeze(-1).cpu().tolist()
                if isinstance(vals, float):
                    vals = [vals]
                scores.extend(float(v) for v in vals)
        return scores


def rank_candidates_by_scores(
    candidates: Sequence[CandidateSentence],
    scores: Sequence[float],
    top_k: int,
    stage1_scores: Sequence[float | None] | None = None,
    stage2_scores: Sequence[float | None] | None = None,
    priority_flags: Sequence[bool] | None = None,
) -> list[RankedSentence]:
    """Sort candidates deterministically by `(-priority, -score, record_id)` and slice `top_k`."""
    if len(candidates) != len(scores):
        raise ValueError("candidates and scores must have equal length")
    if not candidates:
        return []
    idxs = list(range(len(candidates)))
    if priority_flags is not None:
        idxs.sort(key=lambda i: (not bool(priority_flags[i]), -float(scores[i]), candidates[i].record_id))
    else:
        idxs.sort(key=lambda i: (-float(scores[i]), candidates[i].record_id))
    out: list[RankedSentence] = []
    for rank, i in enumerate(idxs[:top_k], start=1):
        c = candidates[i]
        out.append(
            RankedSentence(
                rank=rank,
                record_id=c.record_id,
                sentence=c.sentence,
                score=float(scores[i]),
                stage1_score=None if stage1_scores is None else stage1_scores[i],
                stage2_score=None if stage2_scores is None else stage2_scores[i],
                tier=c.tier,
                source_tier=c.source_tier or c.tier,
                pmid=c.pmid,
                pmcid=c.pmcid,
            )
        )
    return out


def rank_pool_bm25(
    pool: CuratedPool,
    config: RetrievalConfig,
    e2_drug_first: bool = False,
) -> tuple[EvidencePack, list[str]]:
    """Rank one curated pool with pool-local BM25 (and optional legacy E2 drug-first tie priority)."""
    t0 = time.perf_counter()
    retriever_id = "bm25_drug_first" if e2_drug_first else "bm25"
    cfg_hash = config.config_hash()
    if not pool.candidates:
        pack = EvidencePack(
            claim_id=pool.claim_id,
            retriever_id=retriever_id,
            config_hash=cfg_hash,
            top_k=config.top_k,
            tier=pool.tier,
            pool_size_dedup=0,
            evidence_sha256=compute_evidence_sha256(()),
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            sentences=(),
        )
        return pack, []

    q_toks = bm25_query_tokens(pool.claim_text, action=pool.action)
    docs = [tokenize(c.sentence) for c in pool.candidates]
    scores = bm25_scores(q_toks, docs)
    priority: list[bool] | None = None
    if e2_drug_first and pool.tier == TIER_E2_CANDIDATE and pool.e2_drug:
        pat = _drug_name_pattern(pool.e2_drug)
        priority = [bool(pat.search(c.sentence)) for c in pool.candidates]

    full_ranked = rank_candidates_by_scores(
        pool.candidates,
        scores,
        top_k=len(pool.candidates),
        stage1_scores=scores,
        priority_flags=priority,
    )
    topk = tuple(full_ranked[: config.top_k])
    latency_ms = (time.perf_counter() - t0) * 1000.0
    pack = EvidencePack(
        claim_id=pool.claim_id,
        retriever_id=retriever_id,
        config_hash=cfg_hash,
        top_k=config.top_k,
        tier=pool.tier,
        pool_size_dedup=pool.pool_size_dedup,
        evidence_sha256=compute_evidence_sha256([s.sentence for s in topk]),
        latency_ms=latency_ms,
        sentences=topk,
    )
    return pack, [s.record_id for s in full_ranked]


def rank_pool_hybrid_rerank(
    pool: CuratedPool,
    config: RetrievalConfig,
    bm25_order: Sequence[str],
    medcpt_order: Sequence[str],
    cross_encoder_score_fn: Callable[[str, Sequence[str]], list[float]],
    stage1_latency_ms: float = 0.0,
) -> EvidencePack:
    """Fuse BM25 + MedCPT orders via RRF, then rerank top `rerank_top_n` with cross-encoder."""
    t0 = time.perf_counter()
    cfg_hash = config.config_hash()
    if not pool.candidates:
        return EvidencePack(
            claim_id=pool.claim_id,
            retriever_id="hybrid_rerank",
            config_hash=cfg_hash,
            top_k=config.top_k,
            tier=pool.tier,
            pool_size_dedup=0,
            evidence_sha256=compute_evidence_sha256(()),
            latency_ms=stage1_latency_ms + (time.perf_counter() - t0) * 1000.0,
            sentences=(),
        )

    by_id = {c.record_id: c for c in pool.candidates}
    fused = rrf_fuse(bm25_order, medcpt_order, rrf_k=config.rrf_k)
    rrf_sorted_ids = sorted(fused.keys(), key=lambda rid: (-fused[rid], rid))
    stage1_ids = rrf_sorted_ids[: min(len(rrf_sorted_ids), config.rerank_top_n)]
    stage1_cands = [by_id[rid] for rid in stage1_ids]
    stage1_scores = [fused[rid] for rid in stage1_ids]

    ce_scores = cross_encoder_score_fn(pool.claim_text, [c.sentence for c in stage1_cands])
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
    latency_ms = stage1_latency_ms + (time.perf_counter() - t0) * 1000.0
    return EvidencePack(
        claim_id=pool.claim_id,
        retriever_id="hybrid_rerank",
        config_hash=cfg_hash,
        top_k=config.top_k,
        tier=pool.tier,
        pool_size_dedup=pool.pool_size_dedup,
        evidence_sha256=compute_evidence_sha256([s.sentence for s in topk]),
        latency_ms=latency_ms,
        sentences=tuple(topk),
    )


def rank_curated_pools_sequential(
    pools: Sequence[CuratedPool],
    config: RetrievalConfig,
    retrievers: Sequence[str] = ALL_RETRIEVERS,
    existing_packs: dict[tuple[str, str, str], EvidencePack] | None = None,
    out_jsonl_path: Path | str | None = None,
) -> dict[tuple[str, str], EvidencePack]:
    """Rank all curated pools across requested retrievers with strictly sequential GPU models.

    Returns a mapping `(claim_id, retriever_id) -> EvidencePack`. Any pack already in
    `existing_packs` for `(claim_id, retriever_id, config.config_hash())` is reused cleanly.
    """
    unknown = [r for r in retrievers if r not in ALL_RETRIEVERS]
    if unknown:
        raise ValueError(f"Unknown curated retrievers: {unknown}")

    cfg_hash = config.config_hash()
    cache = existing_packs or {}
    results: dict[tuple[str, str], EvidencePack] = {}

    def _record(pack: EvidencePack) -> None:
        results[(pack.claim_id, pack.retriever_id)] = pack
        if out_jsonl_path is not None and (pack.claim_id, pack.retriever_id, pack.config_hash) not in cache:
            append_evidence_pack(out_jsonl_path, pack)
            cache[(pack.claim_id, pack.retriever_id, pack.config_hash)] = pack

    # Always compute BM25 full orders in memory (CPU, ~0.5s total) if bm25 or hybrid_rerank requested.
    bm25_orders: dict[str, list[str]] = {}
    bm25_lat_ms: dict[str, float] = {}
    need_bm25_order = ("bm25" in retrievers) or ("hybrid_rerank" in retrievers)
    if need_bm25_order:
        for pool in pools:
            cached = cache.get((pool.claim_id, "bm25", cfg_hash))
            pack, full_order = rank_pool_bm25(pool, config, e2_drug_first=False)
            bm25_orders[pool.claim_id] = full_order
            bm25_lat_ms[pool.claim_id] = pack.latency_ms
            if "bm25" in retrievers:
                _record(cached if cached is not None else pack)

    if "bm25_drug_first" in retrievers:
        for pool in pools:
            cached = cache.get((pool.claim_id, "bm25_drug_first", cfg_hash))
            if cached is not None:
                results[(pool.claim_id, "bm25_drug_first")] = cached
                continue
            pack, _ = rank_pool_bm25(pool, config, e2_drug_first=True)
            _record(pack)

    # MedCPT dense (needed if medcpt or hybrid_rerank has uncached claims)
    need_medcpt_claims = [
        p
        for p in pools
        if (
            ("medcpt" in retrievers and (p.claim_id, "medcpt", cfg_hash) not in cache)
            or ("hybrid_rerank" in retrievers and (p.claim_id, "hybrid_rerank", cfg_hash) not in cache)
        )
    ]
    medcpt_orders: dict[str, list[str]] = {}
    medcpt_lat_ms: dict[str, float] = {}
    if need_medcpt_claims:
        with MedCPTBiEncoder(config) as enc:
            for pool in need_medcpt_claims:
                t0 = time.perf_counter()
                if not pool.candidates:
                    medcpt_orders[pool.claim_id] = []
                    lat = (time.perf_counter() - t0) * 1000.0
                    medcpt_lat_ms[pool.claim_id] = lat
                    if "medcpt" in retrievers and (pool.claim_id, "medcpt", cfg_hash) not in cache:
                        _record(
                            EvidencePack(
                                claim_id=pool.claim_id,
                                retriever_id="medcpt",
                                config_hash=cfg_hash,
                                top_k=config.top_k,
                                tier=pool.tier,
                                pool_size_dedup=0,
                                evidence_sha256=compute_evidence_sha256(()),
                                latency_ms=lat,
                                sentences=(),
                            )
                        )
                    continue
                scores = enc.score_pool(pool.claim_text, [c.sentence for c in pool.candidates])
                full_ranked = rank_candidates_by_scores(
                    pool.candidates, scores, top_k=len(pool.candidates), stage1_scores=scores
                )
                lat = (time.perf_counter() - t0) * 1000.0
                medcpt_orders[pool.claim_id] = [s.record_id for s in full_ranked]
                medcpt_lat_ms[pool.claim_id] = lat
                if "medcpt" in retrievers and (pool.claim_id, "medcpt", cfg_hash) not in cache:
                    topk = tuple(full_ranked[: config.top_k])
                    _record(
                        EvidencePack(
                            claim_id=pool.claim_id,
                            retriever_id="medcpt",
                            config_hash=cfg_hash,
                            top_k=config.top_k,
                            tier=pool.tier,
                            pool_size_dedup=pool.pool_size_dedup,
                            evidence_sha256=compute_evidence_sha256([s.sentence for s in topk]),
                            latency_ms=lat,
                            sentences=topk,
                        )
                    )
    # Fill already-cached medcpt results
    if "medcpt" in retrievers:
        for pool in pools:
            if (pool.claim_id, "medcpt") not in results and (pool.claim_id, "medcpt", cfg_hash) in cache:
                results[(pool.claim_id, "medcpt")] = cache[(pool.claim_id, "medcpt", cfg_hash)]

    # BGE-M3 dense (sequential GPU lifecycle)
    if "bge_m3" in retrievers:
        need_bge = [p for p in pools if (p.claim_id, "bge_m3", cfg_hash) not in cache]
        if need_bge:
            with BGEM3Encoder(config) as enc:
                for pool in need_bge:
                    t0 = time.perf_counter()
                    if not pool.candidates:
                        lat = (time.perf_counter() - t0) * 1000.0
                        _record(
                            EvidencePack(
                                claim_id=pool.claim_id,
                                retriever_id="bge_m3",
                                config_hash=cfg_hash,
                                top_k=config.top_k,
                                tier=pool.tier,
                                pool_size_dedup=0,
                                evidence_sha256=compute_evidence_sha256(()),
                                latency_ms=lat,
                                sentences=(),
                            )
                        )
                        continue
                    scores = enc.score_pool(pool.claim_text, [c.sentence for c in pool.candidates])
                    topk = tuple(
                        rank_candidates_by_scores(
                            pool.candidates, scores, top_k=config.top_k, stage1_scores=scores
                        )
                    )
                    lat = (time.perf_counter() - t0) * 1000.0
                    _record(
                        EvidencePack(
                            claim_id=pool.claim_id,
                            retriever_id="bge_m3",
                            config_hash=cfg_hash,
                            top_k=config.top_k,
                            tier=pool.tier,
                            pool_size_dedup=pool.pool_size_dedup,
                            evidence_sha256=compute_evidence_sha256([s.sentence for s in topk]),
                            latency_ms=lat,
                            sentences=topk,
                        )
                    )
        for pool in pools:
            if (pool.claim_id, "bge_m3") not in results and (pool.claim_id, "bge_m3", cfg_hash) in cache:
                results[(pool.claim_id, "bge_m3")] = cache[(pool.claim_id, "bge_m3", cfg_hash)]

    # Hybrid RRF + MedCPT-Cross-Encoder reranking (sequential GPU lifecycle)
    if "hybrid_rerank" in retrievers:
        need_hybrid = [p for p in pools if (p.claim_id, "hybrid_rerank", cfg_hash) not in cache]
        if need_hybrid:
            with MedCPTCrossEncoder(config) as ce:
                for pool in need_hybrid:
                    stage1_lat = bm25_lat_ms.get(pool.claim_id, 0.0) + medcpt_lat_ms.get(pool.claim_id, 0.0)
                    pack = rank_pool_hybrid_rerank(
                        pool=pool,
                        config=config,
                        bm25_order=bm25_orders.get(pool.claim_id, []),
                        medcpt_order=medcpt_orders.get(pool.claim_id, []),
                        cross_encoder_score_fn=ce.score_pairs,
                        stage1_latency_ms=stage1_lat,
                    )
                    _record(pack)
        for pool in pools:
            if (pool.claim_id, "hybrid_rerank") not in results and (
                pool.claim_id,
                "hybrid_rerank",
                cfg_hash,
            ) in cache:
                results[(pool.claim_id, "hybrid_rerank")] = cache[(pool.claim_id, "hybrid_rerank", cfg_hash)]

    return results


def build_curated_diagnostics_df(
    claims_meta_df: pd.DataFrame,
    pools_by_id: dict[str, CuratedPool],
    packs: dict[tuple[str, str], EvidencePack],
    retrievers: Sequence[str] = ALL_RETRIEVERS,
) -> pd.DataFrame:
    """Build `curated_retrieval_diagnostics.csv` matching Phase 2 Spec §10.2."""
    rows: list[dict[str, Any]] = []
    for r in claims_meta_df.itertuples(index=False):
        cid = str(r.claim_id)
        pool = pools_by_id[cid]
        bm25_pack = packs.get((cid, "bm25"))
        bm25_ids = [s.record_id for s in bm25_pack.sentences] if bm25_pack else []
        bm25_set = set(bm25_ids)
        bm25_top1 = bm25_ids[0] if bm25_ids else ""

        for ret_id in retrievers:
            pack = packs.get((cid, ret_id))
            if pack is None:
                continue
            ids = [s.record_id for s in pack.sentences]
            id_set = set(ids)
            union = bm25_set | id_set
            jaccard = (len(bm25_set & id_set) / len(union)) if union else 1.0
            top1 = ids[0] if ids else ""
            rows.append(
                {
                    "claim_id": cid,
                    "split": str(r.split),
                    "super_split": str(r.super_split),
                    "claim_type": str(r.claim_type),
                    "tier": pool.tier,
                    "retriever_id": ret_id,
                    "top_k": int(pack.top_k),
                    "pool_size_raw": int(pool.pool_size_raw),
                    "pool_size_dedup": int(pool.pool_size_dedup),
                    "truncated": bool(pool.pool_size_dedup > pack.top_k),
                    "topk_set_changed_vs_bm25": bool(id_set != bm25_set),
                    "topk_order_changed_vs_bm25": bool(ids != bm25_ids),
                    "topk_jaccard_vs_bm25": float(jaccard),
                    "top1_changed_vs_bm25": bool(top1 != bm25_top1),
                    "evidence_sha256": pack.evidence_sha256,
                    "latency_ms": float(pack.latency_ms),
                }
            )
    return pd.DataFrame(rows)
