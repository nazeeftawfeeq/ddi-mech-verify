"""Pluggable Phase 2/3 verification checkers, JSONL caching, Dev calibration, and statistics (v2).

Design guarantees:
  - Evidence-decoupled caching keyed by `sha256(checker_id|prompt_version|claim_id|evidence_sha256)[:24]`.
  - Failures and malformed LLM outputs are NEVER cached.
  - Sequential, context-managed local GPU lifecycles with RAM/VRAM telemetry and `< 2.5 GiB` RAM
    warnings before 7B streaming NF4 loads (`src/generation/local_4bit.py`).
  - Hard `--estimate-only` OpenAI spend preview before billed calls.
  - Strict anti-leakage Dev-only threshold calibration (`bench.assert_no_test_drug_leakage()`),
    fold-isolated 5-fold drug-disjoint CV, paired drug-pair cluster bootstrap (10k resamples,
    seed 42), and two-sided McNemar test.
"""

from __future__ import annotations

import datetime as dt
import functools
import hashlib
import json
import re
import threading
import time
import warnings
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from src.extraction.atomic.json_utils import parse_json_object
from src.v2.benchmark import UnifiedBenchmark, evaluate_predictions
from src.v2.retrieval import cleanup_cuda, compute_evidence_sha256, log_memory_telemetry

B1_HOLISTIC_PROMPT = """You are checking one claim from an AI-generated drug-interaction explanation against curated evidence.

You see the claim and every evidence sentence retrieved for it. Judge ONLY from these sentences, not from your own knowledge. Decide, reading them together:
  "supported"    - the sentences state the claim: its drug(s), its target or effect, and its action or direction
  "contradicted" - the sentences state something incompatible with the claim
  "insufficient" - the sentences do not settle the claim

Return ONLY JSON:
{"verdict": "supported|contradicted|insufficient", "quote": "<the exact words from the sentences your decision rests on, or empty>", "reasoning": "<one sentence>"}"""

FACTCG_TEMPLATE = (
    "{text_a}\n\nChoose your answer: based on the paragraph above can we conclude "
    'that "{text_b}"?\n\nOPTIONS:\n- Yes\n- No\nI think the answer is '
)

THRESHOLD_GRID: tuple[float, ...] = tuple(round(0.10 + 0.05 * i, 2) for i in range(18))
VALID_HOLISTIC_VERDICTS: frozenset[str] = frozenset({"supported", "contradicted", "insufficient"})
MIN_RAM_GB_FOR_7B = 2.5
DEFAULT_MAX_INPUT_TOKENS_7B = 3072
DEFAULT_FACTCG_MAX_LENGTH = 2048

# --- Output CSV Schema Constants (Phase 2 Spec §10) -------------------------------------
_CORE_METRIC_COLUMNS: tuple[str, ...] = (
    "n_claims",
    "n_true",
    "n_false",
    "n_decided",
    "n_accepted",
    "n_flagged",
    "false_flagged_raw",
    "false_accepted_raw",
    "true_flagged_raw",
    "coverage",
    "coverage_ci_low",
    "coverage_ci_high",
    "precision",
    "precision_ci_low",
    "precision_ci_high",
    "base_rate",
    "precision_over_base",
    "false_sensitivity",
    "false_sensitivity_ci_low",
    "false_sensitivity_ci_high",
    "false_sensitivity_raw",
    "false_flag_rate",
    "false_flag_rate_ci_low",
    "false_flag_rate_ci_high",
    "contradiction_precision",
    "contradiction_precision_ci_low",
    "contradiction_precision_ci_high",
    "coverage_single_drug",
    "coverage_metabolism_transport",
    "coverage_pair_interaction",
    "coverage_not_framed",
)

CURATED_ABLATION_COLUMNS: tuple[str, ...] = (
    "experiment",
    "retriever_id",
    "top_k",
    "checker_id",
    "threshold_mode",
    "threshold_value",
    "dev_rule_used",
    "eval_split",
    "weight_col",
    *_CORE_METRIC_COLUMNS,
    "delta_cov_vs_bm25",
    "delta_cov_ci_low",
    "delta_cov_ci_high",
    "mcnemar_p_vs_bm25",
    "delta_prec_vs_bm25",
    "delta_prec_ci_low",
    "delta_prec_ci_high",
    "retrieval_ms_per_claim",
    "checker_sec_per_claim",
    "cost_usd_per_1k",
)

PUBMED_COMPARISON_COLUMNS: tuple[str, ...] = (
    "experiment",
    "regime_id",
    "top_k",
    "checker_id",
    "threshold_mode",
    "threshold_value",
    "dev_rule_used",
    "eval_split",
    "weight_col",
    *_CORE_METRIC_COLUMNS,
    "delta_cov_vs_curated",
    "delta_cov_ci_low",
    "delta_cov_ci_high",
    "mcnemar_p_vs_curated",
    "delta_prec_vs_curated",
    "delta_prec_ci_low",
    "delta_prec_ci_high",
    "mean_pubmed_sents_in_topk",
    "mean_curated_sents_in_topk",
    "pct_claims_with_evidence",
    "pct_pair_claims_with_evidence",
    "retrieval_ms_per_claim",
    "checker_sec_per_claim",
    "cost_usd_per_1k",
)

CURATED_DIAGNOSTICS_COLUMNS: tuple[str, ...] = (
    "claim_id",
    "split",
    "super_split",
    "claim_type",
    "tier",
    "retriever_id",
    "top_k",
    "pool_size_raw",
    "pool_size_dedup",
    "truncated",
    "topk_set_changed_vs_bm25",
    "topk_order_changed_vs_bm25",
    "topk_jaccard_vs_bm25",
    "top1_changed_vs_bm25",
    "evidence_sha256",
    "latency_ms",
)

PUBMED_DIAGNOSTICS_COLUMNS: tuple[str, ...] = (
    "claim_id",
    "split",
    "super_split",
    "claim_type",
    "regime_id",
    "curated_tier",
    "curated_pool_size",
    "pubmed_articles_fetched",
    "epmc_articles_fetched",
    "epmc_oa_fulltext_articles",
    "pubmed_pool_size_dedup",
    "n_topk_total",
    "n_topk_curated",
    "n_topk_pubmed_abs",
    "n_topk_epmc_abs",
    "n_topk_epmc_fulltext",
    "contamination_filtered",
    "evidence_sha256",
    "latency_ms",
)

PREDICTIONS_COLUMNS: tuple[str, ...] = (
    "claim_id",
    "split",
    "super_split",
    "claim_type",
    "label",
    "retriever_or_regime_id",
    "checker_id",
    "threshold_mode",
    "threshold_value",
    "evidence_sha256",
    "n_sentences",
    "raw_prob",
    "verdict",
    "accepted",
    "flagged",
    "latency_sec",
    "cost_usd",
)

CV_SUMMARY_COLUMNS: tuple[str, ...] = (
    "experiment",
    "retriever_or_regime_id",
    "checker_id",
    "threshold_mode",
    "mean_fold_threshold",
    "std_fold_threshold",
    *_CORE_METRIC_COLUMNS,
    "fold_cov_min",
    "fold_cov_max",
    "fold_cov_std",
    "fold_prec_min",
    "fold_prec_max",
    "fold_prec_std",
)


@dataclass(frozen=True)
class CheckerSpec:
    """Immutable metadata describing one pluggable checker."""

    checker_id: str
    model_name: str
    kind: str  # "binary" or "discrete_3class"
    prompt_version: str
    is_api: bool
    is_7b_local: bool = False
    is_closed_book: bool = False
    price_in_per_1m: float = 0.0
    price_out_per_1m: float = 0.0
    est_out_tokens: int = 80
    phase: int = 2


CHECKER_SPECS: tuple[CheckerSpec, ...] = (
    CheckerSpec("minicheck", "lytang/MiniCheck-Flan-T5-Large", "binary", "mc_v1", is_api=False),
    CheckerSpec("factcg", "yaxili96/FactCG-DeBERTa-v3-Large", "binary", "fcg_v1", is_api=False),
    CheckerSpec(
        "bespoke_7b",
        "bespokelabs/Bespoke-MiniCheck-7B",
        "binary",
        "bespoke_v1",
        is_api=False,
        is_7b_local=True,
    ),
    CheckerSpec(
        "qwen25_7b_holistic",
        "Qwen/Qwen2.5-7B-Instruct",
        "discrete_3class",
        "b1_h1_json",
        is_api=False,
        is_7b_local=True,
    ),
    CheckerSpec(
        "gpt4o_mini_holistic",
        "gpt-4o-mini",
        "discrete_3class",
        "b1_h1",
        is_api=True,
        price_in_per_1m=0.15,
        price_out_per_1m=0.60,
        est_out_tokens=80,
    ),
    CheckerSpec(
        "gpt61_sol_holistic",
        "openai:gpt-6.1-sol",
        "discrete_3class",
        "b1_h1",
        is_api=True,
        price_in_per_1m=2.00,
        price_out_per_1m=10.00,
        est_out_tokens=101,
    ),
    CheckerSpec(
        "gpt4o_holistic",
        "gpt-4o",
        "discrete_3class",
        "b1_h1",
        is_api=True,
        price_in_per_1m=2.50,
        price_out_per_1m=10.00,
        est_out_tokens=80,
    ),
    CheckerSpec("alignscore", "AlignScore-large", "binary", "align_v1", is_api=False, phase=3),
    CheckerSpec(
        "medgemma_4b_holistic",
        "google/medgemma-4b-it",
        "discrete_3class",
        "b1_h1",
        is_api=False,
        phase=3,
    ),
    CheckerSpec(
        "medgemma_4b_closed_book",
        "google/medgemma-4b-it",
        "discrete_3class",
        "b2_cb_v1",
        is_api=False,
        is_closed_book=True,
        phase=3,
    ),
)

PHASE2_LOCAL_CHECKERS: tuple[str, ...] = ("minicheck", "factcg", "bespoke_7b", "qwen25_7b_holistic")
PHASE2_OPENAI_CHECKERS: tuple[str, ...] = ("gpt4o_mini_holistic", "gpt61_sol_holistic")
PHASE2_ALL_CHECKERS: tuple[str, ...] = (*PHASE2_LOCAL_CHECKERS, *PHASE2_OPENAI_CHECKERS)


def get_checker_spec(checker_id: str) -> CheckerSpec:
    for spec in CHECKER_SPECS:
        if spec.checker_id == checker_id:
            return spec
    raise ValueError(f"Unknown checker_id: {checker_id!r}")


@dataclass(frozen=True)
class CheckerTask:
    """One `(claim_id, claim_text, sentences)` verification request."""

    claim_id: str
    claim_text: str
    sentences: tuple[str, ...]
    evidence_sha256: str = ""

    def resolved_sha256(self) -> str:
        return self.evidence_sha256 or compute_evidence_sha256(self.sentences)


@dataclass(frozen=True)
class CheckerResult:
    """One checker output record (also persisted in `phase2_checker_cache.jsonl`)."""

    cache_key: str
    checker_id: str
    prompt_version: str
    claim_id: str
    evidence_sha256: str
    raw_prob: float | None
    verdict: str  # "SUPPORTED", "CONTRADICTED", "INSUFFICIENT", or ""
    quote: str = ""
    reasoning: str = ""
    latency_sec: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    timestamp: str = ""
    failed: bool = False

    def to_cache_dict(self) -> dict[str, Any]:
        return {
            "cache_key": self.cache_key,
            "checker_id": self.checker_id,
            "prompt_version": self.prompt_version,
            "claim_id": self.claim_id,
            "evidence_sha256": self.evidence_sha256,
            "raw_prob": None if self.raw_prob is None else float(self.raw_prob),
            "verdict": self.verdict,
            "quote": self.quote,
            "reasoning": self.reasoning,
            "latency_sec": float(self.latency_sec),
            "input_tokens": int(self.input_tokens),
            "output_tokens": int(self.output_tokens),
            "cost_usd": float(self.cost_usd),
            "timestamp": self.timestamp or dt.datetime.now(dt.timezone.utc).isoformat(),
        }

    @classmethod
    def from_cache_dict(cls, rec: dict[str, Any]) -> "CheckerResult":
        return cls(
            cache_key=str(rec["cache_key"]),
            checker_id=str(rec["checker_id"]),
            prompt_version=str(rec["prompt_version"]),
            claim_id=str(rec["claim_id"]),
            evidence_sha256=str(rec["evidence_sha256"]),
            raw_prob=(None if rec.get("raw_prob") is None else float(rec["raw_prob"])),
            verdict=str(rec.get("verdict", "")),
            quote=str(rec.get("quote", "")),
            reasoning=str(rec.get("reasoning", "")),
            latency_sec=float(rec.get("latency_sec", 0.0)),
            input_tokens=int(rec.get("input_tokens", 0)),
            output_tokens=int(rec.get("output_tokens", 0)),
            cost_usd=float(rec.get("cost_usd", 0.0)),
            timestamp=str(rec.get("timestamp", "")),
            failed=False,
        )


def make_checker_cache_key(
    checker_id: str,
    prompt_version: str,
    claim_id: str,
    evidence_sha256: str,
) -> str:
    payload = f"{checker_id}|{prompt_version}|{claim_id}|{evidence_sha256}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


class CheckerCache:
    """Append-only JSONL cache for checker results; failures are never persisted."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self._store: dict[str, CheckerResult] = {}
        if self.path.exists():
            with self.path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    res = CheckerResult.from_cache_dict(json.loads(line))
                    self._store[res.cache_key] = res

    def get(self, cache_key: str) -> CheckerResult | None:
        return self._store.get(cache_key)

    def put(self, result: CheckerResult) -> None:
        if result.failed or result.cache_key in self._store:
            return
        self._store[result.cache_key] = result
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(result.to_cache_dict(), ensure_ascii=False) + "\n")
            fh.flush()

    def __len__(self) -> int:
        return len(self._store)


def empty_pack_result(spec: CheckerSpec, task: CheckerTask) -> CheckerResult:
    """Immediate deterministic output for 0-sentence evidence packs (no model/API call)."""
    sha = task.resolved_sha256()
    return CheckerResult(
        cache_key=make_checker_cache_key(spec.checker_id, spec.prompt_version, task.claim_id, sha),
        checker_id=spec.checker_id,
        prompt_version=spec.prompt_version,
        claim_id=task.claim_id,
        evidence_sha256=sha,
        raw_prob=0.0,
        verdict="INSUFFICIENT",
        quote="",
        reasoning="no_evidence",
        latency_sec=0.0,
        input_tokens=0,
        output_tokens=0,
        cost_usd=0.0,
        timestamp=dt.datetime.now(dt.timezone.utc).isoformat(),
        failed=False,
    )


def build_holistic_messages(claim_text: str, sentences: Sequence[str]) -> list[dict[str, str]]:
    user_payload = json.dumps(
        {"claim": str(claim_text), "evidence_sentences": list(sentences)},
        ensure_ascii=False,
    )
    return [
        {"role": "system", "content": B1_HOLISTIC_PROMPT},
        {"role": "user", "content": user_payload},
    ]


def parse_holistic_response(raw_text: str) -> tuple[str, str, str] | None:
    """Parse B1 holistic JSON response into `(VERDICT_UPPER, quote, reasoning)` or None if invalid."""
    parsed = parse_json_object(raw_text)
    if not parsed:
        return None
    verdict = str(parsed.get("verdict", "")).strip().lower()
    if verdict not in VALID_HOLISTIC_VERDICTS:
        return None
    return (
        verdict.upper(),
        str(parsed.get("quote", "") or ""),
        str(parsed.get("reasoning", "") or ""),
    )


def _check_7b_ram_guard(checker_id: str) -> None:
    tel = log_memory_telemetry(f"{checker_id}_before_load")
    if tel["ram_avail_gb"] < MIN_RAM_GB_FOR_7B:
        msg = (
            f"Low system RAM before loading 7B model {checker_id}: "
            f"{tel['ram_avail_gb']:.2f} GiB available (< {MIN_RAM_GB_FOR_7B:.1f} GiB threshold)."
        )
        warnings.warn(msg, ResourceWarning, stacklevel=2)
        print(f"[WARNING] {msg}", flush=True)


# --- Sequential Context-Managed Local GPU Checkers --------------------------------------


class MiniCheckRunner:
    """Context-managed `lytang/MiniCheck-Flan-T5-Large` runner (`batch_size=8`)."""

    def __init__(self, batch_size: int = 8):
        self.batch_size = batch_size
        self._scorer: Any = None

    def __enter__(self) -> "MiniCheckRunner":
        from minicheck.minicheck import MiniCheck

        log_memory_telemetry("minicheck_before_load")
        self._scorer = MiniCheck(model_name="flan-t5-large", batch_size=self.batch_size)
        log_memory_telemetry("minicheck_after_load")
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        del self._scorer
        self._scorer = None
        cleanup_cuda()
        log_memory_telemetry("minicheck_after_unload")

    def score_batch(self, tasks: Sequence[CheckerTask]) -> list[CheckerResult]:
        spec = get_checker_spec("minicheck")
        if not tasks:
            return []
        t0 = time.perf_counter()
        docs = ["\n".join(t.sentences) for t in tasks]
        claims = [t.claim_text for t in tasks]
        _, probs, _, _ = self._scorer.score(docs=docs, claims=claims)
        per_lat = (time.perf_counter() - t0) / max(len(tasks), 1)
        now = dt.datetime.now(dt.timezone.utc).isoformat()
        out: list[CheckerResult] = []
        for task, p in zip(tasks, probs):
            sha = task.resolved_sha256()
            prob = float(p)
            out.append(
                CheckerResult(
                    cache_key=make_checker_cache_key(spec.checker_id, spec.prompt_version, task.claim_id, sha),
                    checker_id=spec.checker_id,
                    prompt_version=spec.prompt_version,
                    claim_id=task.claim_id,
                    evidence_sha256=sha,
                    raw_prob=prob,
                    verdict="SUPPORTED" if prob >= 0.5 else "INSUFFICIENT",
                    latency_sec=per_lat,
                    timestamp=now,
                )
            )
        return out


def _factcg_chunks(src: str, max_chunk_words: int = 550) -> list[str]:
    import nltk

    chunks: list[str] = []
    chunk = ""
    size = 0
    for s in nltk.sent_tokenize(src):
        n = len(nltk.word_tokenize(s))
        if size + n <= max_chunk_words:
            chunk = "\n".join([chunk, s]).strip("\n")
            size += n
        else:
            if chunk:
                chunks.append(chunk.strip("\n"))
            chunk, size = s, n
    if size > 0:
        chunks.append(chunk.replace(" \n ", "\n").strip("\n").strip())
    return chunks or [""]


class FactCGRunner:
    """Context-managed `yaxili96/FactCG-DeBERTa-v3-Large` runner (`max_length=2048`)."""

    def __init__(self, batch_size: int = 8, max_length: int = DEFAULT_FACTCG_MAX_LENGTH):
        self.batch_size = batch_size
        self.max_length = max_length
        self._tok: Any = None
        self._model: Any = None
        self._device: Any = None

    def __enter__(self) -> "FactCGRunner":
        import torch
        from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

        log_memory_telemetry("factcg_before_load")
        name = get_checker_spec("factcg").model_name
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        config = AutoConfig.from_pretrained(name, num_labels=2, finetuning_task="text-classification")
        config.problem_type = "single_label_classification"
        self._tok = AutoTokenizer.from_pretrained(name, use_fast=True)
        if self._tok.pad_token is None:
            self._tok.pad_token = self._tok.eos_token
        self._model = AutoModelForSequenceClassification.from_pretrained(
            name, config=config, low_cpu_mem_usage=True
        ).to(self._device).eval()
        log_memory_telemetry("factcg_after_load")
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        del self._model, self._tok
        self._model = self._tok = None
        cleanup_cuda()
        log_memory_telemetry("factcg_after_unload")

    def score_batch(self, tasks: Sequence[CheckerTask]) -> list[CheckerResult]:
        import torch

        spec = get_checker_spec("factcg")
        if not tasks:
            return []
        t0 = time.perf_counter()
        pairs: list[str] = []
        owners: list[int] = []
        for idx, task in enumerate(tasks):
            doc = "\n".join(task.sentences)
            for ch in _factcg_chunks(doc):
                pairs.append(FACTCG_TEMPLATE.format(text_a=ch, text_b=task.claim_text))
                owners.append(idx)

        probs: list[float] = []
        for b in range(0, len(pairs), self.batch_size):
            enc = self._tok(
                pairs[b : b + self.batch_size],
                max_length=self.max_length,
                truncation=True,
                padding="longest",
                return_tensors="pt",
            ).to(self._device)
            with torch.no_grad():
                logits = self._model(**enc).logits.float()
                probs.extend(torch.softmax(logits, dim=-1)[:, 1].cpu().tolist())

        best = [0.0] * len(tasks)
        for idx, p in zip(owners, probs):
            best[idx] = max(best[idx], float(p))
        per_lat = (time.perf_counter() - t0) / max(len(tasks), 1)
        now = dt.datetime.now(dt.timezone.utc).isoformat()
        out: list[CheckerResult] = []
        for task, prob in zip(tasks, best):
            sha = task.resolved_sha256()
            out.append(
                CheckerResult(
                    cache_key=make_checker_cache_key(spec.checker_id, spec.prompt_version, task.claim_id, sha),
                    checker_id=spec.checker_id,
                    prompt_version=spec.prompt_version,
                    claim_id=task.claim_id,
                    evidence_sha256=sha,
                    raw_prob=prob,
                    verdict="SUPPORTED" if prob >= 0.5 else "INSUFFICIENT",
                    latency_sec=per_lat,
                    timestamp=now,
                )
            )
        return out


class Bespoke7BRunner:
    """Context-managed `bespokelabs/Bespoke-MiniCheck-7B` in streaming 4-bit NF4."""

    def __init__(self, max_input_tokens: int = DEFAULT_MAX_INPUT_TOKENS_7B):
        self.max_input_tokens = max_input_tokens
        self._tmpl: Any = None
        self._enc_tok: Any = None
        self._model: Any = None

    def __enter__(self) -> "Bespoke7BRunner":
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer
        from transformers import AutoTokenizer

        from src.generation.local_4bit import load_4bit

        _check_7b_ram_guard("bespoke_7b")
        name = get_checker_spec("bespoke_7b").model_name
        self._tmpl = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
        self._enc_tok = Tokenizer.from_file(hf_hub_download(name, "tokenizer.json"))
        self._model = load_4bit(name, trust_remote_code=True)
        log_memory_telemetry("bespoke_7b_after_load")
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        del self._model, self._tmpl, self._enc_tok
        self._model = self._tmpl = self._enc_tok = None
        cleanup_cuda()
        log_memory_telemetry("bespoke_7b_after_unload")

    def score_batch(
        self,
        tasks: Sequence[CheckerTask],
        on_result: Callable[[CheckerResult], None] | None = None,
    ) -> list[CheckerResult]:
        import torch
        from minicheck.utils import SYSTEM_PROMPT, USER_PROMPT

        spec = get_checker_spec("bespoke_7b")
        out: list[CheckerResult] = []
        for idx, task in enumerate(tasks, start=1):
            t0 = time.perf_counter()
            doc = "\n".join(task.sentences)
            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": USER_PROMPT.replace("[DOCUMENT]", doc).replace("[CLAIM]", task.claim_text)},
            ]
            text = self._tmpl.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
            raw_ids = self._enc_tok.encode(text, add_special_tokens=False).ids
            if len(raw_ids) > self.max_input_tokens:
                # Preserve tail containing the claim and assistant prompt prefix.
                head_len = self.max_input_tokens - 512
                raw_ids = raw_ids[: max(head_len, 256)] + raw_ids[-512:]
            ids = torch.tensor([raw_ids], device="cuda")
            with torch.no_grad():
                logits = self._model(input_ids=ids, use_cache=False).logits[0, -1].float()
            top = torch.topk(torch.softmax(logits, dim=-1), 5)
            prob = float(
                sum(
                    p
                    for p, tok_id in zip(top.values.tolist(), top.indices.tolist())
                    if self._enc_tok.decode([tok_id]).strip().lower() == "yes"
                )
            )
            sha = task.resolved_sha256()
            res = CheckerResult(
                cache_key=make_checker_cache_key(spec.checker_id, spec.prompt_version, task.claim_id, sha),
                checker_id=spec.checker_id,
                prompt_version=spec.prompt_version,
                claim_id=task.claim_id,
                evidence_sha256=sha,
                raw_prob=prob,
                verdict="SUPPORTED" if prob >= 0.5 else "INSUFFICIENT",
                latency_sec=time.perf_counter() - t0,
                input_tokens=len(raw_ids),
                output_tokens=1,
                timestamp=dt.datetime.now(dt.timezone.utc).isoformat(),
            )
            out.append(res)
            if on_result is not None:
                on_result(res)
            if idx % 50 == 0 or idx == len(tasks):
                print(f"  [bespoke_7b] {idx}/{len(tasks)}", flush=True)
        return out


class Qwen25HolisticRunner:
    """Context-managed `Qwen/Qwen2.5-7B-Instruct` 4-bit NF4 + `#json` constrained holistic judge."""

    def __init__(self, batch_size: int = 8, max_input_tokens: int = DEFAULT_MAX_INPUT_TOKENS_7B):
        self.batch_size = batch_size
        self.max_input_tokens = max_input_tokens
        self._tok: Any = None
        self._model: Any = None
        self._tok_data: Any = None

    def __enter__(self) -> "Qwen25HolisticRunner":
        from transformers import AutoTokenizer

        from src.generation.local_4bit import load_4bit

        _check_7b_ram_guard("qwen25_7b_holistic")
        name = get_checker_spec("qwen25_7b_holistic").model_name
        self._tok = AutoTokenizer.from_pretrained(name)
        self._tok.padding_side = "left"
        if self._tok.pad_token is None:
            self._tok.pad_token = self._tok.eos_token
        self._model = load_4bit(name)
        log_memory_telemetry("qwen25_7b_holistic_after_load")
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        del self._model, self._tok, self._tok_data
        self._model = self._tok = self._tok_data = None
        cleanup_cuda()
        log_memory_telemetry("qwen25_7b_holistic_after_unload")

    def _tokenizer_data(self) -> Any:
        if self._tok_data is None:
            from lmformatenforcer import TokenEnforcerTokenizerData

            tok = self._tok
            zero = tok.encode("0")[-1]
            special = set(tok.all_special_ids)
            regular = []
            for i in range(len(tok)):
                if i not in special:
                    after_zero = tok.decode([zero, i])[1:]
                    regular.append((i, after_zero, len(after_zero) > len(tok.decode([i]))))
            eos = self._model.generation_config.eos_token_id
            eos_ids = sorted({tok.eos_token_id, *(eos if isinstance(eos, list) else [eos])} - {None})
            decode = functools.partial(lambda t, ids: t.decode(ids).rstrip("\ufffd"), tok)
            self._tok_data = TokenEnforcerTokenizerData(regular, decode, eos_ids, False, len(tok))
        return self._tok_data

    def _allowed_tokens_fn(self, batch_size: int) -> Callable[..., list[int]]:
        from lmformatenforcer import JsonSchemaParser, TokenEnforcer

        schema = {
            "type": "object",
            "additionalProperties": False,
            "required": ["verdict", "quote", "reasoning"],
            "properties": {
                "verdict": {"type": "string", "enum": ["supported", "contradicted", "insufficient"]},
                "quote": {"type": "string", "maxLength": 400},
                "reasoning": {"type": "string", "maxLength": 400},
            },
        }
        data = self._tokenizer_data()
        enforcers = [TokenEnforcer(data, JsonSchemaParser(schema)) for _ in range(batch_size)]
        for enf in enforcers:
            enf.root_parser.config.max_consecutive_whitespaces = 2

        def allowed(batch_id: int, sent: Any) -> list[int]:
            return enforcers[batch_id].get_allowed_tokens(sent.tolist()).allowed_tokens

        return allowed

    def _truncate_sentences_for_budget(self, task: CheckerTask) -> list[str]:
        # Keep concatenated prompt safely within `max_input_tokens`.
        sents = list(task.sentences)
        while len(sents) > 1:
            msgs = build_holistic_messages(task.claim_text, sents)
            prompt = self._tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
            n_toks = len(self._tok(prompt, add_special_tokens=False)["input_ids"])
            if n_toks <= self.max_input_tokens:
                return sents
            sents.pop()
        return sents

    def score_batch(
        self,
        tasks: Sequence[CheckerTask],
        on_result: Callable[[CheckerResult], None] | None = None,
    ) -> list[CheckerResult]:
        import torch

        spec = get_checker_spec("qwen25_7b_holistic")
        if not tasks:
            return []
        # Sort by prompt length for efficient GPU batching, restore original order on return.
        indexed = list(enumerate(tasks))
        indexed.sort(key=lambda kv: sum(len(s) for s in kv[1].sentences) + len(kv[1].claim_text))
        results_by_idx: dict[int, CheckerResult] = {}

        def _run_chunk(sub_chunk: list[tuple[int, CheckerTask]], use_enforcer: bool = False) -> None:
            t0 = time.perf_counter()
            prompts = [
                self._tok.apply_chat_template(
                    build_holistic_messages(t.claim_text, self._truncate_sentences_for_budget(t)),
                    add_generation_prompt=True,
                    tokenize=False,
                )
                for _, t in sub_chunk
            ]
            enc = self._tok(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.max_input_tokens,
                add_special_tokens=False,
            ).to("cuda")
            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": 768 if use_enforcer else 300,
                "do_sample": False,
                "temperature": None,
                "top_p": None,
                "top_k": None,
                "pad_token_id": self._tok.pad_token_id,
            }
            if use_enforcer:
                gen_kwargs["prefix_allowed_tokens_fn"] = self._allowed_tokens_fn(len(sub_chunk))
            try:
                with torch.no_grad():
                    out = self._model.generate(**enc, **gen_kwargs)
            except torch.cuda.OutOfMemoryError:
                del enc
                cleanup_cuda()
                if len(sub_chunk) <= 1:
                    raise
                mid = len(sub_chunk) // 2
                _run_chunk(sub_chunk[:mid], use_enforcer=use_enforcer)
                _run_chunk(sub_chunk[mid:], use_enforcer=use_enforcer)
                return

            gen_ids = out[:, enc["input_ids"].shape[1] :]
            per_lat = (time.perf_counter() - t0) / max(len(sub_chunk), 1)
            now = dt.datetime.now(dt.timezone.utc).isoformat()
            malformed_items: list[tuple[int, CheckerTask]] = []
            for row_i, (orig_idx, task) in enumerate(sub_chunk):
                raw_text = self._tok.decode(gen_ids[row_i], skip_special_tokens=True).strip()
                parsed = parse_holistic_response(raw_text)
                if parsed is None and not use_enforcer:
                    malformed_items.append((orig_idx, task))
                    continue
                sha = task.resolved_sha256()
                ck = make_checker_cache_key(spec.checker_id, spec.prompt_version, task.claim_id, sha)
                if parsed is None:
                    res = CheckerResult(
                        cache_key=ck,
                        checker_id=spec.checker_id,
                        prompt_version=spec.prompt_version,
                        claim_id=task.claim_id,
                        evidence_sha256=sha,
                        raw_prob=None,
                        verdict="",
                        reasoning=f"malformed_json: {raw_text[:120]}",
                        latency_sec=per_lat,
                        timestamp=now,
                        failed=True,
                    )
                else:
                    verdict, quote, reasoning = parsed
                    res = CheckerResult(
                        cache_key=ck,
                        checker_id=spec.checker_id,
                        prompt_version=spec.prompt_version,
                        claim_id=task.claim_id,
                        evidence_sha256=sha,
                        raw_prob=None,
                        verdict=verdict,
                        quote=quote,
                        reasoning=reasoning,
                        latency_sec=per_lat,
                        input_tokens=int(enc["input_ids"].shape[1]),
                        output_tokens=int(gen_ids.shape[1]),
                        timestamp=now,
                        failed=False,
                    )
                results_by_idx[orig_idx] = res
                if on_result is not None:
                    on_result(res)
            for item in malformed_items:
                _run_chunk([item], use_enforcer=True)

        for start in range(0, len(indexed), self.batch_size):
            chunk = indexed[start : start + self.batch_size]
            _run_chunk(chunk)
            done = start + len(chunk)
            if done % 40 < self.batch_size or done == len(indexed):
                print(f"  [qwen25_7b_holistic] {done}/{len(indexed)}", flush=True)

        return [results_by_idx[i] for i in range(len(tasks))]


# --- OpenAI Holistic Judge Runner & Cost Estimator --------------------------------------


def estimate_checker_cost(
    checker_id: str,
    tasks: Sequence[CheckerTask],
    cache: CheckerCache,
) -> dict[str, Any]:
    """Compute exact cache-deduplicated call count and USD cost estimate with ZERO API calls."""
    spec = get_checker_spec(checker_id)
    n_total = len(tasks)
    n_empty = 0
    n_cached = 0
    unique_misses: dict[str, CheckerTask] = {}

    for task in tasks:
        if not spec.is_closed_book and not task.sentences:
            n_empty += 1
            continue
        sha = (
            (task.evidence_sha256 or "closed_book_none")
            if spec.is_closed_book
            else task.resolved_sha256()
        )
        ck = make_checker_cache_key(spec.checker_id, spec.prompt_version, task.claim_id, sha)
        if cache.get(ck) is not None:
            n_cached += 1
            continue
        unique_misses.setdefault(ck, task)

    est_in_tokens = 0
    for task in unique_misses.values():
        msgs = build_holistic_messages(task.claim_text, task.sentences)
        est_in_tokens += max(1, len(json.dumps(msgs, ensure_ascii=False)) // 4)
    est_out_tokens = len(unique_misses) * spec.est_out_tokens
    est_cost_usd = (
        est_in_tokens * spec.price_in_per_1m + est_out_tokens * spec.price_out_per_1m
    ) / 1_000_000.0

    return {
        "checker_id": checker_id,
        "model_name": spec.model_name,
        "n_tasks_total": n_total,
        "n_empty_packs": n_empty,
        "n_cache_hits": n_cached,
        "n_unique_misses": len(unique_misses),
        "est_input_tokens": int(est_in_tokens),
        "est_output_tokens": int(est_out_tokens),
        "est_cost_usd": float(est_cost_usd),
    }


def _call_openai_holistic_once(
    spec: CheckerSpec,
    task: CheckerTask,
    client: Any,
) -> CheckerResult:
    """Call OpenAI Chat Completions once; returns `failed=True` on exception or malformed JSON."""
    sha = task.resolved_sha256()
    ck = make_checker_cache_key(spec.checker_id, spec.prompt_version, task.claim_id, sha)
    msgs = build_holistic_messages(task.claim_text, task.sentences)
    model_id = spec.model_name.partition(":")[2] if ":" in spec.model_name else spec.model_name
    is_reasoning = bool(re.match(r"^(gpt-5|gpt-6|o\d)", model_id))

    last_err = ""
    for attempt in range(3):
        t0 = time.perf_counter()
        try:
            if is_reasoning:
                resp = client.chat.completions.create(
                    model=model_id,
                    messages=msgs,
                    max_completion_tokens=6000,
                    reasoning_effort="medium",
                )
            else:
                resp = client.chat.completions.create(
                    model=model_id,
                    messages=msgs,
                    max_completion_tokens=300,
                    temperature=0.0,
                )
            lat = time.perf_counter() - t0
            raw_text = (resp.choices[0].message.content or "").strip()
            parsed = parse_holistic_response(raw_text)
            if parsed is None:
                last_err = f"malformed_json: {raw_text[:120]}"
                if attempt < 2:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                break
            verdict, quote, reasoning = parsed
            usage = getattr(resp, "usage", None)
            in_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
            out_tok = int(getattr(usage, "completion_tokens", 0) or 0)
            cost = (in_tok * spec.price_in_per_1m + out_tok * spec.price_out_per_1m) / 1_000_000.0
            return CheckerResult(
                cache_key=ck,
                checker_id=spec.checker_id,
                prompt_version=spec.prompt_version,
                claim_id=task.claim_id,
                evidence_sha256=sha,
                raw_prob=None,
                verdict=verdict,
                quote=quote,
                reasoning=reasoning,
                latency_sec=lat,
                input_tokens=in_tok,
                output_tokens=out_tok,
                cost_usd=float(cost),
                timestamp=dt.datetime.now(dt.timezone.utc).isoformat(),
                failed=False,
            )
        except Exception as exc:
            last_err = str(exc)[:200]
            if attempt < 2:
                time.sleep(2.0 * (attempt + 1))
                continue
    return CheckerResult(
        cache_key=ck,
        checker_id=spec.checker_id,
        prompt_version=spec.prompt_version,
        claim_id=task.claim_id,
        evidence_sha256=sha,
        raw_prob=None,
        verdict="",
        reasoning=f"api_error: {last_err}",
        latency_sec=0.0,
        timestamp=dt.datetime.now(dt.timezone.utc).isoformat(),
        failed=True,
    )


def score_tasks_with_checker(
    checker_id: str,
    tasks: Sequence[CheckerTask],
    cache: CheckerCache,
    estimate_only: bool = False,
    max_workers: int = 6,
    custom_runner: Callable[[Sequence[CheckerTask]], list[CheckerResult]] | None = None,
) -> tuple[list[CheckerResult], dict[str, Any]]:
    """Score tasks with cache deduplication by `(checker_id, prompt_version, claim_id, evidence_sha256)`.

    Never caches failed calls. Empty evidence packs immediately return `INSUFFICIENT` (`0.0`).
    When `estimate_only=True`, makes ZERO model/API calls and returns `([], estimate_dict)`.
    """
    spec = get_checker_spec(checker_id)
    est = estimate_checker_cost(checker_id, tasks, cache)
    if estimate_only:
        return [], est

    # Deduplicate non-empty misses (or all tasks for closed-book checkers) by cache_key.
    unique_misses: dict[str, CheckerTask] = {}
    for task in tasks:
        if not spec.is_closed_book and not task.sentences:
            continue
        sha = (
            (task.evidence_sha256 or "closed_book_none")
            if spec.is_closed_book
            else task.resolved_sha256()
        )
        ck = make_checker_cache_key(spec.checker_id, spec.prompt_version, task.claim_id, sha)
        if cache.get(ck) is None and ck not in unique_misses:
            unique_misses[ck] = task

    miss_list = list(unique_misses.values())
    failed_results: dict[str, CheckerResult] = {}

    if miss_list:
        cache_lock = threading.Lock()
        streamed = False

        def _persist(res: CheckerResult) -> None:
            with cache_lock:
                if res.failed:
                    failed_results[res.cache_key] = res
                else:
                    cache.put(res)

        if custom_runner is not None:
            new_results = custom_runner(miss_list)
        elif checker_id == "minicheck":
            with MiniCheckRunner(batch_size=8) as runner:
                new_results = runner.score_batch(miss_list)
        elif checker_id == "factcg":
            with FactCGRunner(batch_size=8) as runner:
                new_results = runner.score_batch(miss_list)
        elif checker_id == "bespoke_7b":
            streamed = True
            with Bespoke7BRunner() as runner:
                new_results = runner.score_batch(miss_list, on_result=_persist)
        elif checker_id == "qwen25_7b_holistic":
            streamed = True
            with Qwen25HolisticRunner(batch_size=8) as runner:
                new_results = runner.score_batch(miss_list, on_result=_persist)
        elif spec.is_api:
            from dotenv import load_dotenv
            from openai import OpenAI

            streamed = True
            load_dotenv()
            client = OpenAI()
            new_results = []
            completed = 0
            running_cost = 0.0
            with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
                futures = [pool.submit(_call_openai_holistic_once, spec, t, client) for t in miss_list]
                for fut in as_completed(futures):
                    res = fut.result()
                    new_results.append(res)
                    _persist(res)
                    completed += 1
                    running_cost += res.cost_usd
                    if completed % 50 == 0 or completed == len(miss_list):
                        print(
                            f"  [{checker_id}] {completed}/{len(miss_list)} (cum_cost=${running_cost:.3f})",
                            flush=True,
                        )
        elif checker_id == "alignscore":
            from src.v2.phase3_models import AlignScoreRunner

            streamed = True
            with AlignScoreRunner(batch_size=32) as runner:
                new_results = runner.score_batch(miss_list, on_result=_persist)
        elif checker_id == "medgemma_4b_holistic":
            from src.v2.phase3_models import MedGemmaRunner

            streamed = True
            with MedGemmaRunner(mode="grounded", backend="auto") as runner:
                new_results = runner.score_batch(miss_list, on_result=_persist)
        elif checker_id == "medgemma_4b_closed_book":
            from src.v2.phase3_models import MedGemmaRunner

            streamed = True
            with MedGemmaRunner(mode="closed_book", backend="auto") as runner:
                new_results = runner.score_batch(miss_list, on_result=_persist)
        else:
            raise ValueError(f"No runner implemented for checker_id={checker_id!r}")

        if not streamed:
            for res in new_results:
                _persist(res)

    # Assemble results aligned 1-to-1 with input `tasks`.
    aligned: list[CheckerResult] = []
    for task in tasks:
        if not spec.is_closed_book and not task.sentences:
            aligned.append(empty_pack_result(spec, task))
            continue
        sha = (
            (task.evidence_sha256 or "closed_book_none")
            if spec.is_closed_book
            else task.resolved_sha256()
        )
        ck = make_checker_cache_key(spec.checker_id, spec.prompt_version, task.claim_id, sha)
        hit = cache.get(ck)
        if hit is not None:
            aligned.append(hit)
        elif ck in failed_results:
            aligned.append(failed_results[ck])
        else:
            aligned.append(
                CheckerResult(
                    cache_key=ck,
                    checker_id=spec.checker_id,
                    prompt_version=spec.prompt_version,
                    claim_id=task.claim_id,
                    evidence_sha256=sha,
                    raw_prob=None,
                    verdict="",
                    reasoning="missing_result",
                    failed=True,
                )
            )
    return aligned, est


# --- Dev-Only Threshold Calibration, 5-Fold CV & Paired Statistics (§8) -----------------


@dataclass(frozen=True)
class ThresholdCalibration:
    """Result of deterministic Dev-only binary threshold tuning."""

    threshold: float
    rule_used: str  # "precision_constrained" or "f05_fallback"
    dev_coverage: float
    dev_precision: float | None
    dev_f05: float
    base_rate_dev: float
    precision_floor: float


def _weighted_f05_on_decided(
    df: pd.DataFrame,
    accepted_mask: np.ndarray,
    weight_col: str | None = None,
) -> float:
    w = np.ones(len(df), dtype=float) if weight_col is None else df[weight_col].to_numpy(dtype=float)
    labels = df["label"].to_numpy()
    is_true = labels == "TRUE"
    is_decided = is_true | (labels == "FALSE")
    acc = np.asarray(accepted_mask, dtype=bool)

    den_prec = float(w[acc & is_decided].sum())
    den_rec = float(w[is_true].sum())
    if den_prec <= 0.0 or den_rec <= 0.0:
        return 0.0
    tp = float(w[acc & is_true].sum())
    prec = tp / den_prec
    rec = tp / den_rec
    denom = 0.25 * prec + rec
    return float((1.25 * prec * rec) / denom) if denom > 0.0 else 0.0


def calibrate_binary_threshold_on_dev(
    dev_df: pd.DataFrame,
    raw_probs: Sequence[float | None],
    has_evidence: Sequence[bool],
    bench: UnifiedBenchmark | None = None,
    weight_col: str | None = "native_weight",
    grid: Sequence[float] = THRESHOLD_GRID,
) -> ThresholdCalibration:
    """Tune binary checker threshold strictly on Dev (or a CV train fold) with hard leakage guard."""
    if bench is not None:
        dev_drugs = set(dev_df["drug_a_id"].dropna()) | set(dev_df["drug_b_id"].dropna())
        bench.assert_no_test_drug_leakage(dev_drugs)

    probs = np.array([0.0 if (p is None or np.isnan(p)) else float(p) for p in raw_probs], dtype=float)
    ev = np.asarray(has_evidence, dtype=bool)
    labels = dev_df["label"].to_numpy()
    is_decided = (labels == "TRUE") | (labels == "FALSE")

    base_metrics = evaluate_predictions(dev_df, np.ones(len(dev_df), dtype=bool), weight_col=weight_col)
    base_rate = float(base_metrics["base_rate"] or 0.0)
    prec_floor = max(base_rate + 0.05, 0.90)

    candidates: list[dict[str, Any]] = []
    for tau in grid:
        acc = (probs >= float(tau)) & ev
        metrics = evaluate_predictions(dev_df, acc, weight_col=weight_col)
        n_acc_dec = int((acc & is_decided).sum())
        f05 = _weighted_f05_on_decided(dev_df, acc, weight_col=weight_col)
        candidates.append(
            {
                "tau": float(tau),
                "cov": float(metrics["coverage"] or 0.0),
                "prec": metrics["precision"],
                "n_acc_dec": n_acc_dec,
                "f05": f05,
            }
        )

    eligible = [
        c
        for c in candidates
        if c["prec"] is not None and float(c["prec"]) >= prec_floor and c["n_acc_dec"] >= 10
    ]
    if eligible:
        best = max(
            eligible,
            key=lambda c: (c["cov"], float(c["prec"]), -abs(c["tau"] - 0.50), -c["tau"]),
        )
        return ThresholdCalibration(
            threshold=best["tau"],
            rule_used="precision_constrained",
            dev_coverage=best["cov"],
            dev_precision=float(best["prec"]),
            dev_f05=best["f05"],
            base_rate_dev=base_rate,
            precision_floor=prec_floor,
        )

    best = max(
        candidates,
        key=lambda c: (c["f05"], float(c["prec"] or 0.0), -abs(c["tau"] - 0.50), -c["tau"]),
    )
    return ThresholdCalibration(
        threshold=best["tau"],
        rule_used="f05_fallback",
        dev_coverage=best["cov"],
        dev_precision=(None if best["prec"] is None else float(best["prec"])),
        dev_f05=best["f05"],
        base_rate_dev=base_rate,
        precision_floor=prec_floor,
    )


def results_to_masks(
    spec: CheckerSpec,
    results: Sequence[CheckerResult],
    n_sentences: Sequence[int],
    threshold: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Map checker results into boolean `(accepted_mask, flagged_mask)` arrays."""
    n = len(results)
    acc = np.zeros(n, dtype=bool)
    flg = np.zeros(n, dtype=bool)
    for i, (res, ns) in enumerate(zip(results, n_sentences)):
        if (not spec.is_closed_book and ns <= 0) or res.failed:
            continue
        if spec.kind == "binary":
            p = 0.0 if res.raw_prob is None else float(res.raw_prob)
            acc[i] = p >= threshold
            flg[i] = False
        else:
            v = str(res.verdict).strip().upper()
            acc[i] = v == "SUPPORTED"
            flg[i] = v == "CONTRADICTED"
    return acc, flg


def mcnemar_two_sided_p(mask_ref: Sequence[bool] | np.ndarray, mask_alt: Sequence[bool] | np.ndarray) -> float:
    """Exact two-sided McNemar test p-value on paired binary indicators."""
    a = np.asarray(mask_ref, dtype=bool)
    b = np.asarray(mask_alt, dtype=bool)
    if len(a) != len(b):
        raise ValueError("Paired masks must have equal length")
    n01 = int((~a & b).sum())
    n10 = int((a & ~b).sum())
    disc = n01 + n10
    if disc == 0:
        return 1.0
    return float(binomtest(min(n01, n10), disc, 0.5, alternative="two-sided").pvalue)


def paired_cluster_bootstrap(
    df: pd.DataFrame,
    acc_ref: Sequence[bool] | np.ndarray,
    acc_alt: Sequence[bool] | np.ndarray,
    weight_col: str | None = None,
    n_resamples: int = 10_000,
    seed: int = 42,
) -> dict[str, float | None]:
    """Drug-pair cluster bootstrap (10k resamples, seed 42) for delta coverage & delta precision."""
    n = len(df)
    a = np.asarray(acc_ref, dtype=bool)
    b = np.asarray(acc_alt, dtype=bool)
    if n == 0:
        return {
            "delta_cov": None,
            "delta_cov_ci_low": None,
            "delta_cov_ci_high": None,
            "delta_prec": None,
            "delta_prec_ci_low": None,
            "delta_prec_ci_high": None,
            "mcnemar_p": 1.0,
        }

    w = np.ones(n, dtype=float) if weight_col is None else df[weight_col].to_numpy(dtype=float)
    labels = df["label"].to_numpy()
    is_true = labels == "TRUE"
    is_decided = is_true | (labels == "FALSE")

    # Point estimates
    w_sum = float(w.sum())
    cov_a = float(w[a].sum() / w_sum) if w_sum > 0 else 0.0
    cov_b = float(w[b].sum() / w_sum) if w_sum > 0 else 0.0
    delta_cov = cov_b - cov_a

    den_pa = float(w[a & is_decided].sum())
    den_pb = float(w[b & is_decided].sum())
    prec_a = float(w[a & is_true].sum() / den_pa) if den_pa > 0 else None
    prec_b = float(w[b & is_true].sum() / den_pb) if den_pb > 0 else None
    delta_prec = None if (prec_a is None or prec_b is None) else (prec_b - prec_a)

    # Aggregate statistics per drug-pair cluster for fast vectorized multinomial resampling.
    pair_ids = df["pair_id"].astype(str).to_numpy()
    unique_pairs = sorted(set(pair_ids))
    n_clusters = len(unique_pairs)
    pair_to_idx = {pid: i for i, pid in enumerate(unique_pairs)}
    c_idx = np.array([pair_to_idx[p] for p in pair_ids], dtype=int)

    w_tot = np.bincount(c_idx, weights=w, minlength=n_clusters)
    w_a = np.bincount(c_idx, weights=w * a, minlength=n_clusters)
    w_b = np.bincount(c_idx, weights=w * b, minlength=n_clusters)
    w_ad = np.bincount(c_idx, weights=w * (a & is_decided), minlength=n_clusters)
    w_at = np.bincount(c_idx, weights=w * (a & is_true), minlength=n_clusters)
    w_bd = np.bincount(c_idx, weights=w * (b & is_decided), minlength=n_clusters)
    w_bt = np.bincount(c_idx, weights=w * (b & is_true), minlength=n_clusters)

    rng = np.random.default_rng(seed)
    probs = np.full(n_clusters, 1.0 / n_clusters, dtype=float)
    counts = rng.multinomial(n_clusters, probs, size=n_resamples).astype(float)

    bt_tot = counts @ w_tot
    bt_cov_diff = (counts @ w_b) / bt_tot - (counts @ w_a) / bt_tot
    cov_lo, cov_hi = np.percentile(bt_cov_diff, [2.5, 97.5])

    bt_ad = counts @ w_ad
    bt_bd = counts @ w_bd
    valid = (bt_ad > 0) & (bt_bd > 0)
    if valid.any():
        bt_prec_diff = (counts[valid] @ w_bt) / bt_bd[valid] - (counts[valid] @ w_at) / bt_ad[valid]
        prec_lo, prec_hi = (float(x) for x in np.percentile(bt_prec_diff, [2.5, 97.5]))
    else:
        prec_lo, prec_hi = (None, None)

    return {
        "delta_cov": float(delta_cov),
        "delta_cov_ci_low": float(cov_lo),
        "delta_cov_ci_high": float(cov_hi),
        "delta_prec": None if delta_prec is None else float(delta_prec),
        "delta_prec_ci_low": prec_lo,
        "delta_prec_ci_high": prec_hi,
        "mcnemar_p": mcnemar_two_sided_p(a, b),
    }


def evaluate_five_fold_cv(
    bench: UnifiedBenchmark,
    experiment: str,
    retriever_or_regime_id: str,
    checker_id: str,
    results_by_claim: dict[str, CheckerResult],
    n_sents_by_claim: dict[str, int],
    threshold_mode: str,
    n_folds: int = 5,
    use_weights: bool = True,
    folds: Sequence[Any] | None = None,
) -> tuple[dict[str, Any], list[float]]:
    """Run strictly fold-isolated 5-fold drug-disjoint CV over the 429 probability-sampled items.

    Inside each fold, asserts `len(train_drugs & test_drugs) == 0`, calibrates threshold strictly
    on `fold.train_df` (when `threshold_mode == "dev_tuned"`), predicts on `fold.test_df`, and
    computes full metrics on concatenated out-of-fold predictions.
    """
    spec = get_checker_spec(checker_id)
    fold_list = list(folds) if folds is not None else bench.cv_folds(n_folds=n_folds)

    fold_thresholds: list[float] = []
    fold_covs: list[float] = []
    fold_precs: list[float] = []
    oof_dfs: list[pd.DataFrame] = []
    oof_acc: list[np.ndarray] = []
    oof_flg: list[np.ndarray] = []

    def _add_cv_weight(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["cv_weight"] = np.where(
            out["super_split"].to_numpy() == "dev",
            out["native_weight"].to_numpy(dtype=float),
            out["combined_test_weight"].to_numpy(dtype=float),
        )
        return out

    w_col = "cv_weight" if use_weights else None

    for fold in fold_list:
        if fold.train_drugs & fold.test_drugs:
            raise AssertionError(f"Fold {fold.fold_index} violated drug disjointness")

        tr_df = _add_cv_weight(fold.train_df)
        te_df = _add_cv_weight(fold.test_df)

        if spec.kind == "binary" and threshold_mode == "dev_tuned":
            tr_probs = [results_by_claim[str(c)].raw_prob for c in tr_df["claim_id"]]
            tr_ev = [n_sents_by_claim[str(c)] > 0 for c in tr_df["claim_id"]]
            cal = calibrate_binary_threshold_on_dev(
                tr_df, tr_probs, tr_ev, bench=None, weight_col=w_col
            )
            tau = cal.threshold
        elif spec.kind == "binary":
            tau = 0.50
        else:
            tau = float("nan")
        fold_thresholds.append(tau)

        te_res = [results_by_claim[str(c)] for c in te_df["claim_id"]]
        te_ns = [n_sents_by_claim[str(c)] for c in te_df["claim_id"]]
        acc_f, flg_f = results_to_masks(spec, te_res, te_ns, threshold=(0.50 if np.isnan(tau) else tau))
        m_f = evaluate_predictions(te_df, acc_f, flg_f, weight_col=w_col)
        if m_f["coverage"] is not None:
            fold_covs.append(float(m_f["coverage"]))
        if m_f["precision"] is not None:
            fold_precs.append(float(m_f["precision"]))

        oof_dfs.append(te_df)
        oof_acc.append(acc_f)
        oof_flg.append(flg_f)

    all_oof_df = pd.concat(oof_dfs, ignore_index=True)
    all_acc = np.concatenate(oof_acc)
    all_flg = np.concatenate(oof_flg)
    oof_metrics = evaluate_predictions(all_oof_df, all_acc, all_flg, weight_col=w_col)

    finite_taus = [t for t in fold_thresholds if not np.isnan(t)]
    row = {
        "experiment": experiment,
        "retriever_or_regime_id": retriever_or_regime_id,
        "checker_id": checker_id,
        "threshold_mode": threshold_mode,
        "mean_fold_threshold": (float(np.mean(finite_taus)) if finite_taus else None),
        "std_fold_threshold": (float(np.std(finite_taus)) if finite_taus else None),
        **oof_metrics,
        "fold_cov_min": (float(min(fold_covs)) if fold_covs else None),
        "fold_cov_max": (float(max(fold_covs)) if fold_covs else None),
        "fold_cov_std": (float(np.std(fold_covs)) if fold_covs else None),
        "fold_prec_min": (float(min(fold_precs)) if fold_precs else None),
        "fold_prec_max": (float(max(fold_precs)) if fold_precs else None),
        "fold_prec_std": (float(np.std(fold_precs)) if fold_precs else None),
    }
    return row, fold_thresholds
